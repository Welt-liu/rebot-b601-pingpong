"""Shared policy helpers for the Scratch/Transfer comparison."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec
from rebot_lab.policy_io import NumpyMLPPolicy
from rebot_lab.urdf_fk import UrdfChain

CHAIN = UrdfChain(spec.bounce_urdf("dm"), spec.PADDLE_LINK)
BASE = ROOT / "deploy/policies/bounce_dm_v1_it9995.pt"


def _critic_obs(obs):
    """Reconstruct the critic's extra six columns from measured q only.

    The original privileged critic saw true paddle pose. For 24-D deployment
    inputs the pose here is an encoder-FK proxy, not hidden link ground truth.
    """
    q = obs[..., :6].reshape(-1, 6) + spec.BOUNCE.DEFAULT_JOINT_POS
    transform = np.eye(4)
    i = 0
    for joint in CHAIN.chain:
        transform = transform @ joint.origin
        if joint.type == "fixed":
            continue
        if joint.type != "revolute" or tuple(abs(joint.axis)) != (0., 0., 1.):
            raise ValueError("Unexpected axis in DM URDF")
        angle = q[:, i] * joint.axis[2]
        c, s = np.cos(angle), np.sin(angle)
        rotation = np.tile(np.eye(4), (len(q), 1, 1))
        rotation[:, 0, 0] = rotation[:, 1, 1] = c
        rotation[:, 1, 0], rotation[:, 0, 1] = s, -s
        transform = transform @ rotation
        i += 1
    flat = obs.reshape(-1, 24)
    return np.column_stack((flat[:, :18], transform[:, :3, 3], transform[:, :3, 2], flat[:, 18:]))


class Trainer:
    def _tensor(self, x):
        return torch.as_tensor(x, device=self.device, dtype=torch.float32)

    def _weights(self):
        return {f"{name}{i}": getattr(self.actor[2*i], field).detach().cpu().numpy()
                for name, field in (("W", "weight"), ("b", "bias")) for i in range(4)}

    @torch.no_grad()
    def _verify(self, path):
        with np.load(path, allow_pickle=False) as z:
            for key, weight in self._weights().items():
                np.testing.assert_array_equal(z[key], weight)
        obs = np.random.default_rng(32719).normal(0, .35, (32, 24)).astype(np.float32)
        deployed = NumpyMLPPolicy(path)
        expected = np.stack([deployed(row) for row in obs])
        actual = self.actor(self._tensor(obs)).cpu().numpy()
        np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
        return float(np.max(np.abs(actual - expected)))

    def _logp(self, actions, mean):
        return (-.5 * ((actions - mean) / self.std).square()
                - self.std.log() - .5 * np.log(2 * np.pi)).sum(-1)

    @torch.no_grad()
    def act(self, obs, sample=True):
        mean = self.actor(self._tensor(obs))
        actions = mean
        if sample:
            actions = mean + self.std * torch.randn(mean.shape, generator=self.rng, device=self.device)
        value = self.critic(self._tensor(_critic_obs(obs))).squeeze(-1)
        return tuple(x.cpu().numpy() for x in (actions, self._logp(actions, mean), value))
