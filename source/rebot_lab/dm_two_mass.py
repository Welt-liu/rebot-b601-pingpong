"""Explicit B601-DM motor model for Isaac Lab, in joint units.

No device interface. PhysX owns the links, gravity, contacts, joint limits and
passive friction. Only J2/J3 have a second coordinate for rotor feedback.
Call advance() once per physics substep, not once per policy decision.
"""
from __future__ import annotations

import torch

from . import spec

DRIVE = slice(1, 3)


def link_parameters(p):
    # Native friction efforts approximate the bounded MuJoCo friction loss.
    armature = spec.ARMATURE.tolist()
    armature[1:4] = [0., 0., p['J4_armature']]
    friction, viscous = [0.3]*6, [0.]*6
    for j in (2, 3, 4):
        friction[j-1] = p[f'J{j}_friction_Nm']
        viscous[j-1] = p[f'J{j}_damping']
    return {'armature': armature, 'friction': friction,
            'dynamic_friction': friction.copy(), 'viscous_friction': viscous}


def configure(robot, p):
    """Opt in on one fresh DM scene config before constructing the articulation."""
    if spec.ARM != 'dm':
        raise ValueError('DM scene required')
    fields = link_parameters(p)
    for group in robot.actuators.values():
        names = list(group.stiffness)
        # The complete MIT effort is computed below. Do not add an implicit PD.
        for field, values in fields.items():
            setattr(group, field, {n: values[spec.JOINT_NAMES.index(n)] for n in names})
        group.stiffness = {n: 0. for n in names}
        group.damping = {n: 0. for n in names}


class TwoMass:
    """Batched six-axis integrator. Inputs have shape (environments, 6)."""
    def __init__(self, p, kp, kd, limit, *, device, dtype=torch.float32):
        def tensor(values):
            return torch.as_tensor(values, device=device, dtype=dtype)
        def pair(key):
            return tensor([p[f'J{j}_{key}'] for j in (2, 3)])
        self.kp, self.kd, self.limit = map(tensor, (kp, kd, limit))
        self.inertia = pair('armature')
        self.stiffness = pair('stiffness')
        self.damping = pair('coupling_damping')
        self.delay = p['delay_ms']*.001

    def reset(self, q, v, gravity):
        """Initialize from encoder-space angles. Return the preloaded link pose."""
        self.theta = q[:, DRIVE].clone()
        self.omega = v[:, DRIVE].clone()
        link = q.clone()
        link[:, DRIVE] -= gravity[:, DRIVE] / self.stiffness
        return link

    def feedback(self, q, v):
        angle, velocity = q.clone(), v.clone()
        angle[:, DRIVE] = self.theta
        velocity[:, DRIVE] = self.omega
        return angle, velocity

    def advance(self, q, v, target, previous, elapsed, h):
        """Return (link input, clipped motor PD). Target velocity and feed-forward are zero.

        elapsed is time within the current command. Every replay command is
        longer than the delay, so a single previous target suffices. Blend
        saturated efforts, not raw setpoints, at the fractional delay boundary.
        """
        angle, velocity = self.feedback(q, v)
        def effort(u):
            tau = self.kp*(u-angle) - self.kd*velocity
            return torch.clamp(tau, -self.limit, self.limit)
        motor = effort(target)
        if elapsed < self.delay:
            fraction = min(1., (self.delay-elapsed)/h)
            motor[:, 1:4] = torch.lerp(motor[:, 1:4], effort(previous)[:, 1:4], fraction)
        reaction = (self.stiffness*(self.theta-q[:, DRIVE])
                    + self.damping*(self.omega-v[:, DRIVE]))
        self.omega += h*(motor[:, DRIVE]-reaction)/self.inertia
        self.theta += h*self.omega
        link_input = motor.clone()
        link_input[:, DRIVE] = reaction
        return link_input, motor
