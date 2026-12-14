"""Integrators, frame conventions, and pretrained delta projection."""

import unittest

import mujoco
import numpy as np
import torch

from dex_supermimic.rl.dex_supermimic.networks import WorldModel
from dex_supermimic.rl.dex_supermimic.ode_world import (
    ODE_SOLVERS,
    VELOCITY_ROWS,
    HandODEWorldModel,
    mujoco_velocity,
    pack_velocity,
)
from dex_supermimic.rl.dex_supermimic.rotations import mv, quat_to_mat, so3_exp
from dex_supermimic.rl.dex_supermimic.state import DELTA_DIM, STATE_DIM, pack, unpack


class OneBodyKinematics:
    body_ids = [0]

    def __init__(self):
        self.positions = []

    def features(self, q, qd):
        self.positions.append(q.detach().clone())
        return q[..., :15] + qd[..., :15]


def fixture():
    q = torch.zeros(2, 20)
    zero = torch.zeros(2, 3)
    qd = q.clone()
    qd[:, 0] = 1
    rotation = so3_exp(zero + torch.tensor([0.4, 0.0, 0.0]))
    x = pack(q, qd, zero, rotation, zero, zero)
    u = q.clone()
    dynamics = torch.cat((x, zero), -1)
    return x, u, dynamics


class HandODETest(unittest.TestCase):
    def test_integrators_and_palm_frame_rotation(self):
        x, u, dynamics = fixture()
        for solver, joint_position, angular_step in (
            ("gencoord", 0.25, 0.15), ("euler", 0.1, 0.0), ("semi-implicit", 0.3, 0.2), ("midpoint", 0.2, 0.1)
        ):
            with self.subTest(solver=solver):
                kin = OneBodyKinematics()
                model = HandODEWorldModel(STATE_DIM + 3, 5, (16,), False, kin=kin, dt=0.1, solver=solver, substeps=2)
                with torch.no_grad():
                    model.delta_norm.var.fill_(4.0)
                    model.net[-1].bias[0] = 1.0
                    model.net[-1].bias[25] = 1.0
                next_state, contact = model(x, u, dynamics)
                q, qd, _, rotation, _, omega = unpack(next_state)
                expected = so3_exp(torch.tensor([0.0, 0.0, angular_step])) @ unpack(x)[3]
                torch.testing.assert_close(q[:, 0], torch.full((2,), joint_position))
                torch.testing.assert_close(qd[:, 0], torch.full((2,), 3.0))
                torch.testing.assert_close(omega[:, 2], torch.full((2,), 2.0))
                torch.testing.assert_close(rotation, expected)
                self.assertEqual(contact.shape, (2, 5))
                self.assertEqual(len(kin.positions), 2 if solver == "midpoint" else 1)
                if solver == "midpoint":
                    torch.testing.assert_close(kin.positions[1][:, 0], torch.full((2,), 0.05))

    def test_mujoco_velocity_euler_matches_native_free_joint(self):
        palm = so3_exp(torch.tensor([[0.29, -0.16, 0.42]]))
        cube = so3_exp(torch.tensor([[0.23, 0.37, -0.51]]))
        position = torch.tensor([[0.04, -0.02, 0.01]])
        linear = torch.tensor([[0.39, -0.12, 0.27]])
        angular = torch.tensor([[0.4, -0.2, 0.9]])
        q = torch.zeros(1, 20)
        qd = torch.linspace(-0.6, 0.8, 20)[None]
        x = pack(q, qd, position, cube, mv(palm.transpose(-1, -2), linear), mv(cube, angular))
        dynamics = torch.cat((x, torch.zeros(1, 3)), -1)
        dt = 0.02
        model = HandODEWorldModel(
            STATE_DIM + 3, 5, (16,), False, kin=OneBodyKinematics(),
            dt=dt, solver="euler", use_fk=False, velocity_frame="mujoco",
        )
        with torch.no_grad():
            model.update_input_statistics(dynamics, q, palm)
            expected_velocity = torch.cat((linear, angular), -1)
            torch.testing.assert_close(model.norm.mean[STATE_DIM - 6:STATE_DIM], expected_velocity[0])
            velocity_before = mujoco_velocity(x, palm)
            raw_delta = torch.linspace(-0.31, 0.21, 26)[None]
            model.velocity_delta_norm.mean.copy_(raw_delta[0] * 0.4)
            model.velocity_delta_norm.var.fill_(4)
            model.net[-1].bias[:26].copy_((raw_delta[0] * 0.6) / model.velocity_delta_norm.std())

        prediction, contact = model(x, q, dynamics, palm)
        self.assertEqual(contact.shape, (1, 5))
        joint_position, joint_velocity, pos, rot, _, _ = unpack(prediction)
        torch.testing.assert_close(joint_position, q + dt * qd)
        torch.testing.assert_close(joint_velocity, qd + raw_delta[..., :20])
        expected_qvel = velocity_before + raw_delta
        torch.testing.assert_close(mujoco_velocity(prediction, palm), expected_qvel)

        # Check the actual MuJoCo convention with a tilted palm and a noncommuting rotation.
        mj_model = mujoco.MjModel.from_xml_string(
            '<mujoco><worldbody><body><freejoint/><geom size=".03"/></body></worldbody></mujoco>'
        )
        world_pos = mv(palm, position)[0].numpy()
        world_rot = (palm @ cube)[0].numpy()
        quaternion = np.empty(4, dtype=np.float64)
        mujoco.mju_mat2Quat(quaternion, world_rot.astype(np.float64).reshape(-1))
        qpos = np.concatenate((world_pos, quaternion))
        qvel = expected_velocity[0].numpy().astype(np.float64)
        mujoco.mj_integratePos(mj_model, qpos, qvel, dt)
        expected_rot = quat_to_mat(torch.from_numpy(qpos[3:]).float())
        torch.testing.assert_close(mv(palm, pos)[0], torch.from_numpy(qpos[:3]).float())
        torch.testing.assert_close((palm @ rot)[0], expected_rot)

        with torch.no_grad():
            model.velocity_delta_norm.mean.zero_()
            model.velocity_delta_norm.count.zero_()
            model.update_transition_statistics(x, prediction, palm)
            torch.testing.assert_close(model.velocity_delta_norm.mean, raw_delta[0], atol=2e-6, rtol=1e-5)


    def test_delta_projection_and_gradients(self):
        torch.manual_seed(42)
        x, u, dynamics = fixture()
        delta = WorldModel(STATE_DIM + 3, 5, (16, 16), amp=False)
        with torch.no_grad():
            delta.net[-1].weight.normal_(std=0.02)
            delta.net[-1].bias[:DELTA_DIM].normal_(std=0.01)
            delta.norm.update(torch.randn(64, STATE_DIM + 23))
            delta.delta_norm.update(torch.randn(64, DELTA_DIM))
        raw_delta, delta_contact = delta.predict(dynamics, u)
        expected = (raw_delta * delta.delta_norm.std() + delta.delta_norm.mean)[:, list(VELOCITY_ROWS)]
        for solver in ODE_SOLVERS:
            with self.subTest(solver=solver):
                ode = HandODEWorldModel(
                    STATE_DIM + 3, 5, (16, 16), False, kin=OneBodyKinematics(), dt=0.02, solver=solver, substeps=4
                )
                ode.load_delta_initialization(delta.state_dict())
                control = u.clone().requires_grad_(True)
                prediction, contact = ode(x, control, dynamics)
                if solver != "midpoint":
                    torch.testing.assert_close(pack_velocity(prediction) - pack_velocity(x), expected)
                torch.testing.assert_close(contact, delta_contact)
                prediction.square().sum().backward()
                self.assertTrue(torch.isfinite(control.grad).all())
                self.assertGreater(control.grad.abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
