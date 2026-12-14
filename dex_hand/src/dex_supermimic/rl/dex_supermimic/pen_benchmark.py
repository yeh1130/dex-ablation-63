"""Paired policy evaluation on all reference clips of a Hand 2 pen-spin recipe."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import torch
import warp as wp
from mjlab.envs import ManagerBasedRlEnv

from dex_supermimic.tasks.dex_reorient.config.task import make_env_cfg
from dex_supermimic.tasks.pen_spin.mdp.metrics import (
    object_ori_tracking_error_deg,
    object_pos_tracking_error_cm,
)

from .benchmark import load_actors
from .snapshot import WarpTaskSnapshot


def reference_signature(motion):
    digest = sha256()
    for field in ("joint_pos", "object_pose", "link_pos"):
        digest.update(motion._frames[field].cpu().numpy().tobytes())
    digest.update(motion.group.trajectory_end.cpu().numpy().tobytes())
    return digest.hexdigest()


def read_start(env, motion, obs):
    return env.sim.data.qpos, env.sim.data.qvel, motion.trajectory_ids, motion.time_steps, obs


@torch.no_grad()
def score(env, observation, actor, steps):
    active = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
    completed = torch.zeros_like(active)
    lost_pen = torch.zeros_like(active)
    unstable = torch.zeros_like(active)
    elapsed = torch.zeros_like(active, dtype=torch.int32)
    error_steps = torch.zeros_like(elapsed)
    returns = torch.zeros_like(active, dtype=torch.float32)
    position_error = torch.zeros_like(returns)
    shaft_error = torch.zeros_like(returns)

    robot_cfg = env.termination_manager.get_term_cfg("object_position_error").params["robot_cfg"]
    beyond = torch.zeros_like(returns)
    near_limit = torch.zeros_like(returns)
    for _ in range(steps):
        raw = actor.raw(observation)
        action = raw.tanh()
        beyond += torch.where(active, (raw.abs() > 1).float().mean(-1), 0.)
        near_limit += torch.where(active, (action.abs() > 0.95).float().mean(-1), 0.)
        obs, reward, terminated, truncated, _ = env.step(action)
        manager = env.termination_manager
        completed |= active & ~terminated & manager.get_term("reference_end")
        numerical = manager.get_term("unstable")
        lost_pen |= active & ~numerical & manager.get_term("object_position_error")
        unstable |= active & numerical
        elapsed += active
        returns += torch.where(active, reward.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        pos = object_pos_tracking_error_cm(env, robot_cfg=robot_cfg)
        angle = object_ori_tracking_error_deg(env, robot_cfg=robot_cfg)
        measured = active & ~numerical & pos.isfinite() & angle.isfinite()
        error_steps += measured
        position_error += torch.where(measured, pos, 0.0)
        shaft_error += torch.where(measured, angle, 0.0)
        done = terminated | truncated
        active &= ~done
        if not active.any():
            break
        observation = obs["policy"]
        ids = done.nonzero(as_tuple=True)[0]
        if ids.numel():
            reset, _ = env.reset(env_ids=ids)
            observation = torch.where(done[:, None], reset["policy"], observation)

    if active.any() or not (completed | lost_pen | unstable).all():
        raise RuntimeError("Pen benchmark reached a timeout without a task outcome")
    return {
        "completed": completed.cpu().tolist(),
        "lost_pen": lost_pen.cpu().tolist(),
        "numerical_failure": unstable.cpu().tolist(),
        "steps": elapsed.cpu().tolist(),
        "measured_steps": error_steps.cpu().tolist(),
        "return": returns.cpu().tolist(),
        "raw_above_one_fraction": (beyond / elapsed.clamp_min(1)).cpu().tolist(),
        "action_near_limit_fraction": (near_limit / elapsed.clamp_min(1)).cpu().tolist(),
        "mean_position_error_cm": [
            value / count if count else None
            for value, count in zip(position_error.cpu().tolist(), error_steps.cpu().tolist(), strict=True)
        ],
        "mean_shaft_error_deg": [
            value / count if count else None
            for value, count in zip(shaft_error.cpu().tolist(), error_steps.cpu().tolist(), strict=True)
        ],
    }


@torch.no_grad()
def benchmark(args, entries):
    task = "hand2-pen-spin"
    wp.set_device(args.device)
    torch.manual_seed(args.seed)
    cfg = make_env_cfg(
        args.num_envs, 50, play=True, task=task, recipe_path=args.recipe_path, clips_root=args.clips_root,
    )
    cfg.seed = args.seed
    cfg.auto_reset = False
    env = ManagerBasedRlEnv(cfg, device=args.device)
    try:
        motion = env.command_manager.get_term("motion")
        prepare = motion.prepare_reset
        n_refs = motion.group.num_trajectories
        if args.num_envs != n_refs:
            raise ValueError(f"One environment per reference is required, got {args.num_envs} for {n_refs}")

        def prepare_paired(ids):
            prepare(ids)
            motion.trajectory_ids[ids] = ids

        motion.prepare_reset = prepare_paired
        obs = env.reset(seed=args.seed)[0]["policy"]
        start = [value.clone() for value in read_start(env, motion, obs)]
        signature = reference_signature(motion)
        actors = load_actors(entries, args.device, task=task, reference_signature=signature)
        steps = int((motion.trajectory_lengths - motion.time_steps).max()) + 2
        if steps >= env.max_episode_length:
            raise ValueError("A reference clip exceeds the configured episode time")
        env.max_common_steps = steps
        snapshot = WarpTaskSnapshot(SimpleNamespace(env=env, reader=None))
        digest = sha256()
        for value in start:
            digest.update(value.contiguous().cpu().numpy().tobytes())

        paths = dict(entries)
        results = {}
        for label, actor in actors.items():
            snapshot.restore()
            if not all(torch.equal(a, b) for a, b in zip(start, read_start(env, motion, env.obs_buf["policy"]))):
                raise RuntimeError(f"Pen paired start restoration failed for {label}")
            trials = score(env, start[-1].clone(), actor, steps)
            results[label] = {"checkpoint": paths[label], "trials": trials}
            print(f"{label}: {sum(trials['completed'])}/{n_refs} references completed", flush=True)
        return {
            "task": task,
            "seed": args.seed,
            "control_hz": 50,
            "loss_position_threshold_cm": 100 * cfg.terminations["object_position_error"].params["threshold"],
            "first_frame_hold_seconds": cfg.commands["motion"].first_frame_hold_s[0],
            "reference_signature": signature,
            "reference_ids": start[2].cpu().tolist(),
            "reference_steps": motion.group.trajectory_end.diff(prepend=motion.group.trajectory_end.new_zeros(1)).cpu().tolist(),
            "initial_cases_sha256": digest.hexdigest(),
            "policies": results,
        }
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, metavar="LABEL=PATH")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clips-root")
    parser.add_argument("--recipe-path")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=71)
    parser.add_argument("--num-envs", type=int, default=9)
    args = parser.parse_args()
    entries = [item.split("=", 1) for item in args.checkpoints]
    if any(len(item) != 2 or not all(item) for item in entries):
        parser.error("Use LABEL=PATH for each checkpoint")
    if len({label for label, _ in entries}) != len(entries):
        parser.error("Checkpoint labels must be distinct")
    result = benchmark(args, entries)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
    temporary.replace(args.out)


if __name__ == "__main__":
    main()
