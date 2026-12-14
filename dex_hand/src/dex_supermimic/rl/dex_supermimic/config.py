"""Configuration shared by the runner and its CLI."""

import math
from dataclasses import dataclass, asdict
from typing import Literal

from dex_supermimic.tasks.dex_reorient.config.task import DEFAULT_TASK, TaskName


@dataclass(kw_only=True)
class DexSuperMimicCfg:
    task: TaskName = DEFAULT_TASK
    """Robot/task to train. Existing checkpoints default to Hand 2."""
    recipe_path: str | None = None
    """Pen-spin motion recipe (defaults to continuous multi-axis)."""
    clips_root: str | None = None
    """External pen-spin clip catalog directory."""
    seed: int = 42
    logger: str = "tensorboard"
    """Metric backend: wandb, tensorboard, or none (default tensorboard)."""
    wandb_project: str = "dex-supermimic"
    """W&B project for Dex SuperMimic runs."""
    wandb_entity: str = "cumulusalpha"
    """W&B entity/team for Dex SuperMimic runs."""
    wandb_mode: str | None = None
    """Optional W&B mode passed as WANDB_MODE, e.g. offline or disabled."""
    device: str = "cuda:0"
    num_envs: int = 1024
    """Number of parallel simulator environments; shared by every supported task."""
    control_hz: int = 50
    max_iterations: int = 8_000
    """Total training iterations; shared by every supported task."""
    buffer_steps: int = 1000
    warmup_steps: int = 64
    utd: float = 0.4
    """Training iterations per vectorized simulator step."""
    wm_only_iters: int = 500
    wm_window: int = 8
    """Fixed multi-step world-model supervision window, matching SuperMimic."""
    wm_failure_frac: float = 0.25
    wm_failure_horizon: int = 16
    final_state_weight: float = 1.0
    contact_weight: float = 0.1
    model_checkpoint: str | None = None
    transfer_checkpoint: str | None = None
    """Initialize all modules from a same-task Dex checkpoint with fresh optimizers."""
    layout_checkpoint: str | None = None
    """Use checkpoint context and critic dimensions for a fresh run with random network weights."""
    world_model: Literal["delta", "ode"] = "delta"
    """State-increment baseline or a differentiable hand/object ODE."""
    ode_solver: Literal["euler", "semi-implicit", "midpoint", "gencoord"] = "semi-implicit"
    """Integrator for the hand ODE world model."""
    ode_velocity_frame: Literal["palm", "mujoco"] = "palm"
    """Use palm-frame velocities or MuJoCo free-joint velocities with explicit Euler."""
    ode_fk: bool = True
    """Append hand-link FK features to ODE inputs. Disable to match Delta inputs."""
    saturation_weight: float = 0.0
    """Weight on squared raw tanh-output excess at real replay starts."""
    saturation_threshold: float = 1.0
    actor_anchor_weight: float = 0.0
    """Weight on action MSE against the frozen starting actor during fine-tuning."""
    actor_lr_scale: float = 1.0
    """Scale the actor learning rate independently of model and critic updates."""
    reset_model_statistics: bool = False
    variant: str = "fixed"
    wm_batches: int = 10
    wm_batch: int = 2048
    wm_hidden: tuple[int, ...] = (2048, 2048, 2048)
    pi_batch: int = 1024
    horizon: int = 32
    max_horizon: int = 32
    horizon_ramp_iters: int = 1000
    critic_epochs: int = 5
    critic_minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 2e-4
    lr_decay_iters: int = 250_000
    lr_final_ratio: float = 0.03
    action_noise: float = 0.1
    failure_warmup_iters: int = 300
    failure_head: bool = True
    failure_clip: float = 0.1
    amp: bool = True
    compile: bool = True
    compile_policy: bool = True
    """Compile imagination-side task functions. Set false if startup compilation is too slow."""
    compile_policy_dynamic: bool = False
    """Use dynamic shapes for imagination compilation (lower startup cost, less specialization)."""
    profile: bool = False
    """Log cumulative collect/world-model/policy wall time and phase fractions."""
    save_interval: int = 1000
    log_interval: int = 50
    holdout_fraction: float = 0.1
    log_dir: str = "logs/dex_supermimic"
    checkpoint: str | None = None
    algorithm: str = "world_model"
    """Training objective: world_model or ppo."""
    ppo_rollout_steps: int = 100
    """On-policy simulator transitions collected before each PPO update."""
    ppo_epochs: int = 4
    ppo_minibatches: int = 32
    ppo_clip: float = 0.2
    ppo_entropy: float = 0.001
    ppo_value_coef: float = 0.5
    ppo_max_grad_norm: float = 1.0
    ppo_normalize_advantage: bool = True
    ppo_lr: float = 1.0e-4
    """Fixed PPO learning rate, matching the upstream Wuji-MJLab recipe."""
    ppo_init_std: float = 0.5
    ppo_std_min: float = 0.2
    ppo_std_max: float = 50.0
    ppo_gamma: float = 0.996
    """Discount matching WujiHand2_Reorient_50Hz."""

    def __post_init__(self):
        if self.task not in ("hand1-reorient", "hand2-reorient", "hand2-pen-spin"):
            raise ValueError(f"Unknown task: {self.task!r}")
        if self.task == "hand2-pen-spin" and self.control_hz != 50:
            raise ValueError("Pen spin requires 50 Hz reference playback")
        if self.logger not in ("wandb", "tensorboard", "none"):
            raise ValueError("logger must be wandb, tensorboard, or none")
        if self.logger != "wandb" and self.wandb_mode is not None:
            raise ValueError("wandb_mode requires logger=wandb")
        if any(
            v < 0 for v in (self.final_state_weight, self.contact_weight)
        ):
            raise ValueError("Loss weights must be nonnegative")
        if self.variant not in ("fixed", "legacy"):
            raise ValueError("variant must be fixed or legacy")
        initialization = (self.checkpoint, self.model_checkpoint, self.transfer_checkpoint, self.layout_checkpoint)
        if sum(bool(path) for path in initialization) > 1:
            raise ValueError("Choose one checkpoint for resume, model-only, transfer, or layout")
        if self.world_model not in ("delta", "ode"):
            raise ValueError("world_model must be delta or ode")
        if self.ode_solver not in ("euler", "semi-implicit", "midpoint", "gencoord"):
            raise ValueError("Unknown ODE solver")
        if self.ode_velocity_frame not in ("palm", "mujoco"):
            raise ValueError("Unknown ODE velocity frame")
        if self.ode_velocity_frame == "mujoco" and (
            self.world_model != "ode" or self.ode_solver != "euler"
        ):
            raise ValueError("MuJoCo free-joint velocities require explicit Euler ODE")
        for name in ("saturation_weight", "saturation_threshold", "actor_anchor_weight"):
            value = getattr(self, name)
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        if not math.isfinite(self.actor_lr_scale) or self.actor_lr_scale <= 0:
            raise ValueError("actor_lr_scale must be finite and positive")
        if self.actor_anchor_weight and not (self.transfer_checkpoint or self.checkpoint):
            raise ValueError("actor_anchor_weight requires a transfer or resume checkpoint")
        if not 0 <= self.wm_failure_frac < 1:
            raise ValueError("Invalid failure sampling mixture")
        if not math.isfinite(self.utd) or not 0 < self.utd <= 1:
            raise ValueError("utd must be in (0, 1]")
        if self.lr <= 0 or not 0 < self.lr_final_ratio <= 1:
            raise ValueError("Invalid learning-rate schedule")
        if self.control_hz not in (20, 50):
            raise ValueError("control_hz must be 20 or 50")
        if not (0 <= self.holdout_fraction < 1):
            raise ValueError("holdout_fraction must be in [0, 1)")
        if self.num_envs < 2 or self.buffer_steps < self.wm_window or self.warmup_steps < max(self.horizon, self.wm_window):
            raise ValueError("Need >=2 envs, buffer >= wm_window and warmup >= max(horizon, wm_window)")
        for value in (
            self.wm_window,
            self.wm_failure_horizon,
            self.lr_decay_iters,
            self.wm_batches,
            self.wm_batch,
            self.pi_batch,
            self.horizon,
            self.max_horizon,
            self.critic_epochs,
            self.critic_minibatches,
            self.save_interval,
            self.log_interval,
        ):
            if value < 1:
                raise ValueError("Batch sizes, horizons and intervals must be positive")
        if self.max_horizon < self.horizon:
            raise ValueError("max_horizon must be >= horizon")
        if self.critic_minibatches > self.horizon * self.pi_batch:
            raise ValueError("critic_minibatches exceeds the imagined transition count")
        if self.failure_clip <= 0 or self.failure_clip > 1:
            raise ValueError("failure_clip must be in (0, 1]")
        if self.algorithm not in ("world_model", "ppo"):
            raise ValueError("algorithm must be world_model or ppo")
        if self.algorithm == "ppo":
            if self.task != "hand2-reorient":
                raise ValueError("PPO is currently restricted to hand2-reorient")
            if self.control_hz != 50:
                raise ValueError("PPO exactly matches WujiHand2_Reorient_50Hz, not the 20Hz task")
            if self.checkpoint:
                raise ValueError("PPO checkpoints require a format_version=4 PPO checkpoint")
            if self.model_checkpoint or self.transfer_checkpoint or self.layout_checkpoint:
                raise ValueError("World-model checkpoint initialization is incompatible with PPO")
            if self.world_model != "delta" or self.saturation_weight or self.actor_anchor_weight or self.actor_lr_scale != 1:
                raise ValueError("ODE and tanh-actor options require world_model training")
            for name in ("ppo_rollout_steps", "ppo_epochs", "ppo_minibatches"):
                if getattr(self, name) < 1:
                    raise ValueError("PPO rollout, epoch, and minibatch counts must be positive")
            if not 0 < self.ppo_clip:
                raise ValueError("ppo_clip must be positive")
            if self.ppo_value_coef < 0 or self.ppo_entropy < 0:
                raise ValueError("PPO loss coefficients must be nonnegative")
            if self.ppo_max_grad_norm <= 0:
                raise ValueError("ppo_max_grad_norm must be positive")
            if self.ppo_minibatches > self.num_envs * self.ppo_rollout_steps:
                raise ValueError("ppo_minibatches exceeds PPO transitions per update")
            if self.ppo_lr <= 0:
                raise ValueError("ppo_lr must be positive")
            if not 0 < self.ppo_gamma < 1:
                raise ValueError("ppo_gamma must be in (0, 1)")
            if not 0 < self.ppo_std_min < self.ppo_std_max:
                raise ValueError("Require 0 < ppo_std_min < ppo_std_max")
            if not self.ppo_std_min <= self.ppo_init_std <= self.ppo_std_max:
                raise ValueError("ppo_init_std must lie within the std range")

    def to_dict(self):
        return asdict(self)
