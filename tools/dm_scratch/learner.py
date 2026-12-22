"""Offline CPU PPO for paired DM runs. No robot or simulator imports.

Both initializations use the DM network format and a fresh optimizer and
exploration distribution. KL compares to this rollout's behavior policy only.
Actions here are the unclipped draws, before joint mapping and servo limits.
"""
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dm_ppo.ppo import BASE, Trainer, _critic_obs

GAMMA, LAMBDA = .99, .95
CLIP, ENTROPY, TARGET_KL = .2, .005, .01
EPOCHS, MINIBATCHES = 5, 4
START_STD, START_LR = .38, 5e-4


def _net(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ELU(), nn.Linear(256, 128), nn.ELU(),
                         nn.Linear(128, 64), nn.ELU(), nn.Linear(64, outputs))


def _gae(values, rewards, done, last, valid, timeout_values):
    """Bootstrap a timeout once from the final state, never from the new episode."""
    advantages = torch.zeros_like(values)
    tail = torch.zeros_like(last)
    for i in reversed(range(len(values))):
        # Invalid transitions are pre-action samples. Neither return nor
        # advantage can cross them. Timeouts and failures are both done.
        bootstrap = torch.where(done[i], timeout_values[i], last + LAMBDA * tail)
        tail = torch.where(valid[i], rewards[i] + GAMMA * bootstrap - values[i], 0.)
        advantages[i] = tail
        last = torch.where(valid[i], values[i], 0.)
    return advantages


def _kl(mean0, std0, mean1, std1):
    """Mean KL(old || new) for diagonal Gaussians, summed over the joints."""
    return ((std1 / std0).log() + .5 * (
        (std0.square() + (mean0 - mean1).square()) / std1.square() - 1.)).sum(-1).mean()


class Learner(Trainer):
    """Reuse act, encoder-FK critic inputs, and deployment export checks only."""

    def __init__(self, init, seed):
        if init not in ('scratch', 'transfer'):
            raise ValueError(init)
        self.init = init
        self.device = torch.device('cpu')
        self.rng = torch.Generator(device='cpu').manual_seed(int(seed))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(int(seed))
            self.actor, self.critic = _net(24, 6), _net(30, 1)
        self.npz_error = None
        if init == 'transfer':
            self._load(torch.load(BASE, map_location='cpu', weights_only=True))
            self.npz_error = self._verify(BASE.with_suffix('.npz'))
        self.log_std = nn.Parameter(torch.full((6,), math.log(START_STD)))
        self.iteration = 0
        self.parameters = [*self.actor.parameters(), self.log_std, *self.critic.parameters()]
        self.opt = torch.optim.Adam(self.parameters, lr=START_LR)

    @property
    def std(self):
        return self.log_std.exp()

    def _load(self, state):
        for name, net in [('actor', self.actor), ('critic', self.critic)]:
            net.load_state_dict({k.removeprefix('mlp.'): x
                                 for k, x in state[f'{name}_state_dict'].items()
                                 if k.startswith('mlp.')})

    @torch.no_grad()
    def value(self, obs):
        return self.critic(self._tensor(_critic_obs(obs))).squeeze(-1).numpy()

    def update(self, obs, actions, logp, values, rewards, done, next_obs, valid, timeout_values):
        t, n = rewards.shape
        if (obs.shape != (t,n,24) or actions.shape != (t,n,6) or next_obs.shape != (n,24)
                or any(y.shape != (t,n) for y in (logp, values, done, valid, timeout_values))
                or valid.dtype != bool or done.dtype != bool or not valid.any()):
            raise ValueError("Invalid time-major rollout or empty valid mask")
        if np.any((timeout_values != 0) & ~done):
            raise ValueError("Timeout values must be zero on continuing transitions")
        x, a, lp, v = (self._tensor(y[valid]) for y in (obs, actions, logp, values))
        cx = self._tensor(_critic_obs(obs[valid]))
        with torch.no_grad():
            adv = _gae(self._tensor(values), self._tensor(rewards), torch.as_tensor(done),
                       self._tensor(self.value(next_obs)), torch.as_tensor(valid),
                       self._tensor(timeout_values))[valid]
            target = v + adv
            if not all(torch.isfinite(y).all() for y in (x, a, lp, target)):
                raise ValueError('Nonfinite PPO training batch')
            advantage = (adv - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
            old_mean, old_std = self.actor(x), self.std

        losses = []
        for _ in range(EPOCHS):
            for ids in torch.randperm(len(x), generator=self.rng).chunk(MINIBATCHES):
                mu = self.actor(x[ids])
                pred = self.critic(cx[ids]).squeeze(-1)
                with torch.no_grad():
                    kl = _kl(old_mean[ids], old_std, mu, self.std).item()
                    group = self.opt.param_groups[0]
                    if kl > 2 * TARGET_KL:
                        group['lr'] = max(1.e-5, group['lr'] / 1.5)
                    elif 0 < kl < TARGET_KL / 2:
                        group['lr'] = min(.002, group['lr'] * 1.5)
                ratio = (self._logp(a[ids], mu) - lp[ids]).exp()
                pg = -torch.minimum(advantage[ids] * ratio,
                                    advantage[ids] * ratio.clamp(1-CLIP, 1+CLIP)).mean()
                clipped_v = v[ids] + (pred - v[ids]).clamp(-CLIP, CLIP)
                vf = torch.maximum((pred-target[ids]).square(), (clipped_v-target[ids]).square()).mean()
                # Gaussian entropy up to a constant.
                loss = pg + vf - ENTROPY * self.log_std.sum()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters, 1., error_if_nonfinite=True)
                self.opt.step()
                with torch.no_grad():
                    self.log_std.clamp_(math.log(.01), math.log(1.))
                losses.append((pg.item(), vf.item()))

        self.iteration += 1
        with torch.no_grad():
            mu = self.actor(x)
            ratio = (self._logp(a, mu) - lp).exp()
            return dict(iteration=self.iteration, actor_steps=len(losses), valid_steps=len(x),
                        kl=_kl(old_mean, old_std, mu, self.std).item(), lr=group['lr'],
                        std=self.std.mean().item(), clip_fraction=((ratio-1).abs()>CLIP).float().mean().item(),
                        action_rms_change=(mu-old_mean).square().mean().sqrt().item(),
                        policy_loss=float(np.mean(losses, axis=0)[0]), value_loss=float(np.mean(losses, axis=0)[1]),
                        reward_mean=float(np.mean(rewards[valid])), return_mean=target.mean().item())

    def save(self, stem):
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        pt, npz = stem.with_suffix('.pt'), stem.with_suffix('.npz')
        if pt.exists() or npz.exists():
            raise FileExistsError(stem)
        state = dict(actor_state_dict={'distribution.std_param': self.std.detach(),
                                       **self.actor.state_dict(prefix='mlp.')},
                     critic_state_dict=self.critic.state_dict(prefix='mlp.'),
                     iter=self.iteration, infos=None, optimizer_state_dict=self.opt.state_dict(),
                     dm_scratch=dict(init=self.init, rng=self.rng.get_state(), log_std=self.log_std.detach()))
        with npz.open('xb') as f:
            np.savez(f, **self._weights())
        self.npz_error = self._verify(npz)
        with pt.open('xb') as f:
            torch.save(state, f)

    def restore(self, pt_path):
        """Restore PPO state. The simulator handles its own episode initialization."""
        state = torch.load(pt_path, map_location='cpu', weights_only=True)
        extra = state['dm_scratch']
        if extra['init'] != self.init:
            raise ValueError("Wrong checkpoint branch")
        self._load(state)
        with torch.no_grad():
            self.log_std.copy_(extra['log_std'])
        self.opt.load_state_dict(state['optimizer_state_dict'])
        self.rng.set_state(extra['rng'])
        self.iteration = int(state['iter'])
