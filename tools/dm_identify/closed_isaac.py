"""Batched Isaac Lab 3 DM joints for the offline paired ball comparison.

Use one Arm per process. Angles are physical coordinates. The common caller
handles the policy and calibration. PhysX handles the arm and ball. Each step holds one 200 Hz command.
"""
from __future__ import annotations

import atexit

import numpy as np
import torch

from dm_usd import USD_DIR, checked_usd, scene_cfg, spec
from rebot_lab.compat import set_joint_position_target, t, write_joint_state, write_root_state
from rebot_lab.dm_two_mass import TwoMass, configure, link_parameters


class Arm:
    h = .0005
    substeps = 10

    def _check(self, kp, kd, params):
        if (not self.arm.is_fixed_base or tuple(self.arm.joint_names) != spec.JOINT_NAMES
                or (params is not None and not self.arm._can_write_effort)):
            raise RuntimeError("Unexpected Isaac DM articulation")
        z = np.zeros(6)
        link = (link_parameters(params) if params is not None else
                dict(armature=spec.ARMATURE, friction=z, dynamic_friction=z, viscous_friction=z))
        fields = dict(joint_stiffness=kp if params is None else z,
                      joint_damping=kd if params is None else z,
                      joint_armature=link["armature"], joint_friction_coeff=link["friction"],
                      joint_dynamic_friction_coeff=link["dynamic_friction"],
                      joint_viscous_friction_coeff=link["viscous_friction"],
                      joint_effort_limits=spec.EFFORT_LIMIT, joint_vel_limits=spec.VELOCITY_LIMIT_SIM)
        for name, value in fields.items():
            actual = t(getattr(self.data, name)).cpu().numpy()
            np.testing.assert_allclose(actual, np.broadcast_to(value, self.shape),
                                       atol=1.e-6, err_msg=name)

    def _tensor(self, values):
        return torch.as_tensor(np.ascontiguousarray(values, dtype=np.float32), device=self.sim.device)

    def _record(self):
        q, v = t(self.data.joint_pos), t(self.data.joint_vel)
        motor = (q, v) if self.drive is None else self.drive.feedback(q, v)
        self._state = torch.cat((*motor, q, v), dim=1)

    def state(self):
        """Motor angles and rates, then link angles and rates, each (N, 6)."""
        return tuple(np.split(self._state.cpu().numpy().astype(float), 4, axis=1))

    @torch.inference_mode()
    def step(self, target):
        """Apply one 5 ms target. Return the ten link samples at substep ends."""
        if np.shape(target) != self.shape:
            raise ValueError("Target shape differs from initial state")
        command = self._tensor(target)
        previous = command if self.previous is None else self.previous
        if self.drive is None:
            set_joint_position_target(self.arm, command)
        for k in range(self.substeps):
            if self.drive is not None:
                tau, _ = self.drive.advance(t(self.data.joint_pos), t(self.data.joint_vel),
                                            command, previous, k*self.h, self.h)
                self.arm.actuators.target_command.set_effort_index(value=tau)
            self.scene.write_data_to_sim()
            self.sim.step(render=False)
            self.scene.update(dt=self.h)
            self.history[:, k].copy_(t(self.data.joint_pos))
            self.ball_history[:, k, :3].copy_(t(self.sphere.data.root_pos_w) - self.origins)
            self.ball_history[:, k, 3:].copy_(t(self.sphere.data.root_lin_vel_w))
        self.previous = command
        self._record()
        self.ball = self.ball_history.cpu().numpy().astype(float)
        self.ticks += 1
        return self.history.cpu().numpy().astype(float)

    def close(self):
        if self._stack is None:
            return
        atexit.unregister(self.close)
        with self._stack:
            self._stack = None
            elapsed = self.sim.physics_manager.get_simulation_time() - self.start_time
            if abs(elapsed - self.ticks * self.substeps * self.h) > 1.e-8:
                raise RuntimeError(f"Isaac clock mismatch, {self.ticks} commands in {elapsed} s")
