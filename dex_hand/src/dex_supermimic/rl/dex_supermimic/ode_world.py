"""Hand adaptation of the LocoMuJoCo full-state acceleration world model."""

import torch
from torch.nn import functional as F

from .common import RunningNorm
from .networks import WorldModel
from .rotations import mm, mv, so3_exp
from .state import DELTA_DIM, NUM_J, STATE_DIM, pack, unpack

VELOCITY_DIM = NUM_J + 6
VELOCITY_ROWS = (*range(NUM_J, 2 * NUM_J), *range(DELTA_DIM - 6, DELTA_DIM))
ODE_SOLVERS = ("euler", "semi-implicit", "midpoint", "gencoord")


def pack_velocity(state):
    _, qd, _, _, v, w = unpack(state)
    return torch.cat((qd, v, w), -1)


def mujoco_velocity(state, palm_rotation):
    """Convert stored palm-frame velocities to MuJoCo free-joint coordinates."""
    _, qd, _, cube_rotation, v, w = unpack(state)
    return torch.cat(
        (qd, mv(palm_rotation, v), mv(cube_rotation.transpose(-1, -2), w)), -1
    )


def with_cube_velocity(dynamics, velocity):
    """Replace just the six object-velocity channels in the dynamics input."""
    return torch.cat(
        (dynamics[..., :STATE_DIM - 6], velocity[..., -6:], dynamics[..., STATE_DIM:]), -1
    )


def integrate_mujoco_euler(state, velocity, acceleration, dt, palm_rotation):
    """Advance poses with the old qvel and return the successor in the task frame."""
    q, _, p, cube_rotation, _, _ = unpack(state)
    qd, v_world, w_cube = velocity.split((NUM_J, 3, 3), -1)
    qd_next, v_world_next, w_cube_next = (velocity + dt * acceleration).split((NUM_J, 3, 3), -1)
    world_to_palm = palm_rotation.transpose(-1, -2)
    cube_next = mm(cube_rotation, so3_exp(dt * w_cube))
    return pack(
        q + dt * qd,
        qd_next,
        p + mv(world_to_palm, dt * v_world),
        cube_next,
        mv(world_to_palm, v_world_next),
        mv(cube_next, w_cube_next),
    )


def integrate_step(state, pose_velocity, velocity_delta, dt):
    """Integrate poses with palm-frame velocities and add the velocity increment."""
    q, qd, p, r, v, w = unpack(state)
    qd_pose, v_pose, w_pose = pose_velocity.split((NUM_J, 3, 3), -1)
    dqd, dv, dw = velocity_delta.split((NUM_J, 3, 3), -1)
    return pack(
        q + dt * qd_pose,
        qd + dqd,
        p + dt * v_pose,
        mm(so3_exp(dt * w_pose), r),
        v + dv,
        w + dw,
    )


class HandODEWorldModel(WorldModel):
    """Predict dt-scaled accelerations and interval contact logits."""

    transition_dim = VELOCITY_DIM

    def __init__(
        self, dynamics_dim, contact_dim, hidden, amp, *, kin, dt, solver, use_fk=True, velocity_frame="palm", substeps=None
    ):
        if solver not in ODE_SOLVERS:
            raise ValueError(f"Unknown hand ODE solver: {solver!r}")
        if velocity_frame not in ("palm", "mujoco") or (velocity_frame == "mujoco" and solver != "euler"):
            raise ValueError("MuJoCo free-joint velocities require the explicit Euler solver")
        fk_dim = 15 * len(kin.body_ids) if use_fk else 0
        super().__init__(dynamics_dim, contact_dim, hidden, amp, extra_input_dim=fk_dim)
        self.kin = kin
        self.dt = float(dt)
        self.solver = solver
        if solver == "gencoord" and (type(substeps) is not int or substeps < 1):
            raise ValueError("GenCoord requires the environment's positive integer decimation")
        self.gencoord_c = (substeps + 1) / (2 * substeps) if solver == "gencoord" else None
        self.fk_norm = RunningNorm(fk_dim) if use_fk else None
        self.velocity_delta_norm = RunningNorm(VELOCITY_DIM, eps=1e-4) if velocity_frame == "mujoco" else None
        self.register_buffer("velocity_rows", torch.tensor(VELOCITY_ROWS), persistent=False)

    def fk_inputs(self, dynamics):
        q, qd, *_ = unpack(dynamics[..., :STATE_DIM])
        return self.kin.features(q, qd)

    def update_input_statistics(self, dynamics, u, palm_rotation=None):
        if self.velocity_delta_norm is not None:
            velocity = mujoco_velocity(dynamics[..., :STATE_DIM], palm_rotation)
            dynamics = with_cube_velocity(dynamics, velocity)
        super().update_input_statistics(dynamics, u)
        if self.fk_norm is not None and dynamics.shape[0]:
            self.fk_norm.update(self.fk_inputs(dynamics))

    def update_transition_statistics(self, x, target, palm_rotation=None):
        # Keep the common palm-frame state error scaling used by the 52-D loss.
        super().update_transition_statistics(x, target)
        if self.velocity_delta_norm is not None:
            before = mujoco_velocity(x, palm_rotation)
            after = mujoco_velocity(target, palm_rotation)
            self.velocity_delta_norm.update(after - before)

    def normalized_inputs(self, dynamics, u):
        base = super().normalized_inputs(dynamics, u)
        if self.fk_norm is None:
            return base
        return torch.cat((base, self.fk_norm(self.fk_inputs(dynamics))), -1)

    def forward(self, x, u, dynamics, palm_rotation=None):
        if self.velocity_delta_norm is not None:
            velocity = mujoco_velocity(x, palm_rotation)
            output, contact = self.predict(with_cube_velocity(dynamics, velocity), u)
            delta = output * self.velocity_delta_norm.std() + self.velocity_delta_norm.mean
            acceleration = delta / self.dt
            return integrate_mujoco_euler(x, velocity, acceleration, self.dt, palm_rotation), contact

        # The head is normalized in units of delta-v. For a fixed control
        # step, applying delta-v is equivalent to integrating a = delta-v / dt.
        rows = self.velocity_rows
        mean = self.delta_norm.mean.index_select(0, rows)
        scale = self.delta_norm.std().index_select(0, rows)
        output, contact = self.predict(dynamics, u)
        delta = output * scale + mean
        pose_velocity = pack_velocity(x)
        if self.solver == "gencoord":
            # Average the d substep endpoint velocities for a constant acceleration.
            pose_velocity = pose_velocity + self.gencoord_c * delta
        elif self.solver == "semi-implicit":
            pose_velocity = pose_velocity + delta
        elif self.solver == "midpoint":
            mid = integrate_step(x, pose_velocity, 0.5 * delta, 0.5 * self.dt)
            mid_features = torch.cat((mid, dynamics[..., STATE_DIM:]), -1)
            mid_output, _ = self.predict(mid_features, u)
            delta = mid_output * scale + mean
            pose_velocity = pack_velocity(mid)
        return integrate_step(x, pose_velocity, delta, self.dt), contact

    def load_delta_initialization(self, weights):
        """Copy shared layers and select the source velocity/contact output rows."""
        if self.velocity_delta_norm is not None:
            raise ValueError("Palm-frame delta weights cannot initialize MuJoCo velocity channels")
        mapped = dict(weights)
        output = f"net.{len(self.net) - 1}"
        if (
            output + ".bias" not in weights
            or weights["net.0.weight"].shape[1] != self.norm.mean.numel()
            or weights[output + ".bias"].numel() != DELTA_DIM + self.contact_dim
        ):
            raise ValueError("Delta world-model depth, input, or contact layout differs from this ODE")
        if self.fk_norm is not None:
            mapped["net.0.weight"] = F.pad(weights["net.0.weight"], (0, self.fk_norm.mean.numel()))
            mapped.update({f"fk_norm.{name}": value for name, value in self.fk_norm.state_dict().items()})
        rows = list(VELOCITY_ROWS) + list(range(DELTA_DIM, DELTA_DIM + self.contact_dim))
        mapped[output + ".weight"] = weights[output + ".weight"][rows]
        mapped[output + ".bias"] = weights[output + ".bias"][rows]
        self.load_state_dict(mapped)


def make_world_model(
    method, dynamics_dim, contact_dim, hidden, amp, *, reader, solver, use_fk=True, velocity_frame="palm"
):
    if method == "delta":
        return WorldModel(dynamics_dim, contact_dim, hidden, amp)
    if method == "ode":
        return HandODEWorldModel(
            dynamics_dim, contact_dim, hidden, amp, kin=reader.kin, dt=reader.mdp.dt,
            solver=solver, use_fk=use_fk, velocity_frame=velocity_frame,
            substeps=reader.env.cfg.decimation if solver == "gencoord" else None,
        )
    raise ValueError(f"Unknown hand world model: {method!r}")
