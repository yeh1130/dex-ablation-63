"""Score hand world models on identical held-out real-simulator windows."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from dex_supermimic.tasks.dex_reorient.config.task import checkpoint_task, make_env_cfg

from .config import DexSuperMimicCfg
from .ode_world import make_world_model
from .runner import DexSuperMimicRunner
from .state import NUM_J, difference


ERROR_TERMS = {
    "joint_position_rad": slice(0, NUM_J),
    "joint_velocity_rad_s": slice(NUM_J, 2 * NUM_J),
    "object_position_m": slice(2 * NUM_J, 2 * NUM_J + 3),
    "object_rotation_rad": slice(2 * NUM_J + 3, 2 * NUM_J + 6),
    "object_velocity_m_s": slice(2 * NUM_J + 6, 2 * NUM_J + 9),
    "object_angular_velocity_rad_s": slice(2 * NUM_J + 9, 2 * NUM_J + 12),
}


def rmse(error):
    # Rotations use the SO(3) geodesic angle. Other errors are per component.
    result = {}
    for name, part in ERROR_TERMS.items():
        squared = error[:, part].square()
        per_step = squared.sum(-1) if name == "object_rotation_rad" else squared.mean(-1)
        result[name] = float(per_step.mean().sqrt())
    return result


def score(model, runner, window, nominal_error):
    simulator = runner.reader.xi[window["env"]]
    batch, steps = window["u"].shape[:2]
    controls = window["u"]
    context_steps = simulator[:, None].expand(-1, steps, -1).flatten(0, 1)
    aux = window["aux"].flatten(0, 1)
    disturbance = runner.observations.disturbance(aux)
    rotation = aux[:, 3:12].unflatten(-1, (3, 3))
    states = window["x"].flatten(0, 1)
    teacher, contact = model(
        states, controls.flatten(0, 1),
        runner.observations.dynamics(states, context_steps, disturbance),
        rotation,
    )
    errors = difference(teacher, window["x1"].flatten(0, 1)).reshape(batch, steps, -1)
    valid = window["mask"].bool()
    complete = valid[:, -1]
    if not complete.any():
        raise ValueError("No valid full-length evaluation windows")
    horizon_steps = {1, 4, 8, 16, steps}
    rollout_metrics = {}
    normalized_errors = []
    state = window["x"][complete, 0]
    phys_context = simulator[complete]
    logged_aux = window["aux"][complete]
    logged_next = window["x1"][complete]
    logged_controls = controls[complete]
    logged_push = window["push"][complete]
    for step in range(steps):
        aux = runner.observations.disturbance(logged_aux[:, step])
        predicted, _ = model(
            state, logged_controls[:, step], runner.observations.dynamics(state, phys_context, aux),
            logged_aux[:, step, 3:12].unflatten(-1, (3, 3)),
        )
        state = predicted + logged_push[:, step]
        h = step + 1
        if h <= 8 or h in horizon_steps:
            error = difference(predicted, logged_next[:, step])
            if h <= 8:
                normalized_errors.append((error / nominal_error).square().mean())
            if h in horizon_steps:
                rollout_metrics[str(h)] = rmse(error)
    changed = (window["contact"][:, 1:] != window["contact"][:, :-1]).any(-1)
    rotation = errors[:, 1:, ERROR_TERMS["object_rotation_rad"]].square().sum(-1)
    regimes = {}
    for name, selection in (("changed", changed), ("stable", ~changed)):
        mask = valid[:, 1:] & selection
        regimes[name] = {
            "count": int(mask.sum()),
            "rotation_rmse_rad": float(rotation[mask].mean().sqrt()) if mask.any() else None,
        }
    return {
        "one_step_rmse": rmse(errors[valid]),
        "open_loop_rmse": rollout_metrics[str(steps)],
        "rollout_rmse_by_step": rollout_metrics,
        "normalized_state_mse_first_steps": float(torch.stack(normalized_errors).mean()),
        "normalized_state_mse_horizon": len(normalized_errors),
        "valid_one_step": int(valid.sum()),
        "valid_full_windows": int(valid[:, -1].sum()),
        "one_step_contact_bce": float(
            F.binary_cross_entropy_with_logits(
                contact[valid.flatten()], window["contact"].flatten(0, 1)[valid.flatten()],
            )
        ),
        "contact_regimes": regimes,
    }


@torch.no_grad()
def evaluate(args):
    import warp as wp
    from mjlab.envs import ManagerBasedRlEnv

    if args.window < 2:
        raise ValueError("Contact-change evaluation needs a window of at least two steps")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    wp.set_device(args.device)
    source = torch.load(args.actor_checkpoint, map_location="cpu", weights_only=False)
    config = source["config"]
    nominal_error = source["modules"]["wm"]["error_floor"].to(args.device)
    cfg = DexSuperMimicCfg(
        task=checkpoint_task(config), seed=args.seed, control_hz=config["control_hz"],
        device=args.device, num_envs=args.num_envs, buffer_steps=args.collect_steps,
        warmup_steps=args.collect_steps, wm_window=args.window, horizon=args.window,
        max_horizon=args.window, transfer_checkpoint=args.actor_checkpoint,
        clips_root=args.clips_root or config.get("clips_root"), recipe_path=config.get("recipe_path"),
        logger="none", compile=False, compile_policy=False, action_noise=0, holdout_fraction=0.25,
        wm_hidden=tuple(config["wm_hidden"]), world_model=config.get("world_model", "delta"),
        ode_solver=config.get("ode_solver", "semi-implicit"), ode_fk=config.get("ode_fk", True),
        ode_velocity_frame=config.get("ode_velocity_frame", "palm"),
    )
    env_cfg = make_env_cfg(
        cfg.num_envs, cfg.control_hz, task=cfg.task, clips_root=cfg.clips_root, recipe_path=cfg.recipe_path
    )
    env_cfg.seed = cfg.seed
    env_cfg.auto_reset = False
    env = ManagerBasedRlEnv(env_cfg, device=cfg.device)
    runner = None
    result = {}
    try:
        runner = DexSuperMimicRunner(env, cfg, args.out.parent / (args.out.stem + "_collection"))
        runner.collect(args.collect_steps)
        rng = torch.Generator(device=cfg.device).manual_seed(args.seed)
        windows = runner.buffer.sample(args.batch, args.window, holdout=True, generator=rng)
        for spec in args.checkpoints:
            label, path = spec.split("=", 1)
            state = torch.load(path, map_location="cpu", weights_only=False)
            settings = state["config"]
            if (
                checkpoint_task(settings) != cfg.task
                or settings["control_hz"] != cfg.control_hz
                or state["joint_names"] != source["joint_names"]
                or state["context_names"] != source["context_names"]
                or state["contact_dim"] != source["contact_dim"]
                or state.get("reference_signature") != source.get("reference_signature")
            ):
                raise ValueError(f"Incompatible task or layout for {label}")
            model = make_world_model(
                settings.get("world_model", "delta"), runner.dynamics_dim, runner.contact_dim,
                tuple(settings["wm_hidden"]), amp=False, reader=runner.reader,
                solver=settings.get("ode_solver", "semi-implicit"),
                use_fk=settings.get("ode_fk", True),
                velocity_frame=settings.get("ode_velocity_frame", "palm"),
            ).to(cfg.device)
            model.load_state_dict(state["modules"]["wm"])
            result[label] = {"checkpoint": path, **score(model.eval(), runner, windows, nominal_error)}
    finally:
        if runner is not None:
            runner.close()
        env.close()
    return {
        "task": cfg.task, "seed": cfg.seed, "collection_actor": args.actor_checkpoint,
        "collection_envs": args.num_envs, "collection_steps": args.collect_steps,
        "window": args.window, "batch": args.batch, "models": result,
        "common_nominal_error_scales": nominal_error.cpu().tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actor-checkpoint", required=True)
    parser.add_argument("--checkpoints", nargs="+", metavar="LABEL=PATH", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, default=64)
    parser.add_argument("--collect-steps", type=int, default=128)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--clips-root")
    args = parser.parse_args()
    for spec in args.checkpoints:
        if "=" not in spec or not all(spec.split("=", 1)):
            parser.error("--checkpoints entries must have the form LABEL=PATH")
    result = evaluate(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.out)
