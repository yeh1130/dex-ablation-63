"""Paired closed-loop evaluation of Hand 2 cube-reorientation checkpoints."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_error_magnitude

from dex_supermimic.tasks.dex_reorient.config.task import checkpoint_task, make_env_cfg

from .networks import Actor
from .snapshot import WarpTaskSnapshot


def load_actors(entries, device, task="hand2-reorient", reference_signature=None):
    actors = {}
    for label, path in entries:
        state = torch.load(path, map_location="cpu", weights_only=False)
        config = state["config"]
        if (
            state["format_version"] != 3
            or checkpoint_task(config) != task
            or config["control_hz"] != 50
        ):
            raise ValueError(f"{label} needs a format-3 {task} checkpoint at 50 Hz")
        if reference_signature is not None and state.get("reference_signature") != reference_signature:
            raise ValueError(f"{label} was trained with a different pen reference")
        weights = state["modules"]["actor"]
        actor = Actor(weights["norm.mean"].numel()).to(device).eval().requires_grad_(False)
        actor.load_state_dict(weights)
        actors[label] = actor
    return actors


def configure_cases(env, steps, seed):
    """Preserve the task's success-triggered goal timing with a fixed goal order."""
    command = env.command_manager.get_term("reorient_command")
    generator = torch.Generator(device=env.device).manual_seed(seed)
    max_goals = steps // command.cfg.success_hold_steps + 2
    # A normalized isotropic four-vector is a uniform quaternion.
    tape = torch.nn.functional.normalize(
        torch.randn(env.num_envs, max_goals, 4, generator=generator, device=env.device), dim=-1
    )
    tape[:, 0] = command.goal_quat_w

    def sample_goal(env_ids):
        index = command.goal_reach_count[env_ids].long()
        command.goal_quat_w[env_ids] = tape[env_ids, index]

    command._sample_goal_in_world = sample_goal
    return command, tape


def read_start(env, command, observation):
    return (env.sim.data.qpos, env.sim.data.qvel, command.goal_quat_w, observation)


@torch.no_grad()
def score(env, command, actor, observation, steps):
    obj = env.scene["object"]
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    dropped = torch.zeros_like(active)
    numerical_failure = torch.zeros_like(active)
    timeouts = torch.zeros_like(active)
    elapsed = torch.zeros(env.num_envs, device=env.device, dtype=torch.int32)
    goals = torch.zeros_like(elapsed)
    goals_issued = torch.ones_like(elapsed)
    first_goal = torch.zeros_like(elapsed)
    tracked_steps = torch.zeros_like(elapsed)
    returns = torch.zeros_like(elapsed, dtype=torch.float32)
    angle_sum = torch.zeros_like(returns)
    angle_squared_sum = torch.zeros_like(returns)

    beyond = torch.zeros_like(returns)
    near_limit = torch.zeros_like(returns)
    for step in range(1, steps + 1):
        goal = command.goal_quat_w.clone()
        raw = actor.raw(observation)
        action = raw.tanh()
        beyond += torch.where(active, (raw.abs() > 1).float().mean(-1), 0.)
        near_limit += torch.where(active, (action.abs() > 0.95).float().mean(-1), 0.)
        obs, reward, terminated, truncated, _ = env.step(action)
        valid = active & ~(terminated | truncated)
        dropped |= active & env.termination_manager.get_term("cage_drop")
        numerical_failure |= active & env.termination_manager.get_term("nan_guard")
        timeouts |= active & truncated
        elapsed += active
        returns += torch.where(active, reward, 0)
        angle = quat_error_magnitude(obj.data.root_link_quat_w, goal)
        angle_sum += torch.where(valid, angle, 0)
        angle_squared_sum += torch.where(valid, angle.square(), 0)
        tracked_steps += valid
        succeeded = valid & command.success_achieved
        first_goal = torch.where(succeeded & (first_goal == 0), step, first_goal)
        goals += succeeded
        goals_issued += valid & command.goal_switched
        active = valid
        observation = obs["policy"]
        done = terminated | truncated
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel():
            # Retire the completed trial from scoring. MJLab still needs a reset
            # for its vectorized simulation, with other histories kept intact.
            if not active.any():
                break
            reset, _ = env.reset(env_ids=ids)
            observation = torch.where(done[:, None], reset["policy"], observation)

    if timeouts.any():
        raise RuntimeError("The requested benchmark horizon reached the environment timeout")
    track_score = (tracked_steps - angle_sum / math.pi) / steps
    if not (returns.isfinite() & track_score.isfinite()).all():
        raise FloatingPointError("Nonfinite return or tracking score in scored trials")
    tensors = {
        "return": returns,
        "raw_above_one_fraction": beyond / elapsed.clamp_min(1),
        "action_near_limit_fraction": near_limit / elapsed.clamp_min(1),
        "goals": goals,
        "goals_issued": goals_issued,
        "first_goal_step": first_goal,
        "dropped": dropped,
        "numerical_failure": numerical_failure,
        "completed_horizon": active,
        "elapsed_steps": elapsed,
        "tracked_steps": tracked_steps,
        "orientation_error_sum_rad": angle_sum,
        "orientation_squared_error_sum_rad2": angle_squared_sum,
        "tracking_score": track_score,
    }
    return {key: value.cpu().tolist() for key, value in tensors.items()}


@torch.no_grad()
def benchmark(args, entries):
    wp.set_device(args.device)
    torch.manual_seed(args.seed)
    task = getattr(args, "task", "hand2-reorient")
    cfg = make_env_cfg(args.num_envs, 50, play=True, task=task)
    cfg.seed = args.seed
    cfg.auto_reset = False
    env = ManagerBasedRlEnv(cfg, device=args.device)
    env.max_common_steps = args.steps
    try:
        obs = env.reset(seed=args.seed)[0]["policy"]
        command, tape = configure_cases(env, args.steps, args.seed)
        start = [value.clone() for value in read_start(env, command, obs)]
        bank_hash = sha256()
        for value in (*start, tape):
            bank_hash.update(value.contiguous().cpu().numpy().tobytes())
        initial_angle = quat_error_magnitude(env.scene["object"].data.root_link_quat_w, tape[:, 0]).cpu().tolist()
        snapshot = WarpTaskSnapshot(SimpleNamespace(env=env, reader=None))
        actors = load_actors(entries, args.device, task=task)

        results = {}
        paths = dict(entries)
        for label, actor in actors.items():
            snapshot.restore()
            current = read_start(env, command, env.obs_buf["policy"])
            if not all(torch.equal(value, expected) for value, expected in zip(current, start)):
                raise RuntimeError(f"Paired start restoration failed for {label}")
            metrics = score(env, command, actor, start[-1].clone(), args.steps)
            results[label] = {"checkpoint": paths[label], "trials": metrics}
            print(
                f"{label}: {sum(metrics['goals'])} goals, {sum(metrics['dropped'])} drops, "
                f"{sum(metrics['completed_horizon'])}/{args.num_envs} completed",
                flush=True,
            )

        dr = [(k, v.mode) for k, v in cfg.events.items()]
        return {
            "task": task,
            "seed": args.seed,
            "play_configuration": True,
            "events": dr,
            "observation_corruption": cfg.observations["policy"].enable_corruption,
            "num_envs": args.num_envs,
            "steps": args.steps,
            "control_hz": 50,
            "success_threshold_rad": command.cfg.success_threshold,
            "success_hold_steps": command.cfg.success_hold_steps,
            "goal_switch_delay_steps": command.cfg.goal_switch_delay,
            "initial_cases_sha256": bank_hash.hexdigest(),
            "initial_goal_error_rad": initial_angle,
            "case_id": list(range(args.num_envs)),
            "policies": results,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", metavar="LABEL=PATH", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--task", choices=("hand1-reorient", "hand2-reorient"), default="hand2-reorient")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=1000)
    args = parser.parse_args()
    entries = [value.split("=", 1) for value in args.checkpoints]
    if any(len(entry) != 2 or not all(entry) for entry in entries):
        parser.error("--checkpoints entries must be LABEL=PATH")
    if len({entry[0] for entry in entries}) != len(entries):
        parser.error("Checkpoint labels must be distinct")
    if args.num_envs < 1 or not 1 <= args.steps < 3000:
        parser.error("Use a positive environment count and a horizon of 1–2999 steps at 50 Hz")

    result = benchmark(args, entries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False) + "\n")
    temporary.replace(args.out)
