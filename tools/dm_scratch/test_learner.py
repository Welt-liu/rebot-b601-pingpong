"""CPU regression tests on synthetic state/action tuples only."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from learner import Learner, GAMMA, LAMBDA, START_STD, _gae, _kl


class Checks(unittest.TestCase):
    def test_returns(self):
        # Three lanes: failure at 1, timeout at 1, continuation through the edge.
        v = torch.tensor([[1.,1.,1.], [2.,2.,2.], [3.,3.,3.]])
        r = torch.tensor([[0.,0.,0.], [1.,1.,1.], [9000.,9000.,0.]])
        done = torch.zeros_like(v, dtype=torch.bool)
        done[1,:2] = True
        timeout = torch.zeros_like(v)
        timeout[1,1] = 4.
        valid = torch.ones_like(done)
        valid[2,1] = False
        adv = _gae(v, r, done, torch.full((3,),9.), valid, timeout)
        np.testing.assert_allclose(adv[1,:2], [-1., -1.+GAMMA*4.])
        self.assertEqual(adv[2,1], 0.)
        self.assertAlmostEqual(adv[2,2].item(), 9.*GAMMA-3., places=5)
        np.testing.assert_allclose(adv[0], GAMMA*(2.+LAMBDA*adv[1])-1.)
        # Reset padding is never bootstrapped across, even with arbitrary large values.
        valid[1,0] = False
        self.assertEqual(_gae(v, r, done, torch.zeros(3), valid, timeout)[0,0], -1.)

    def test_kl(self):
        x = torch.linspace(-.4,.5,30).reshape(5,6)
        a = torch.linspace(.2,.4,6)
        b = torch.linspace(.4,.8,6)
        dist = torch.distributions
        expected = dist.kl_divergence(dist.Normal(x, a), dist.Normal(-x, b)).sum(-1).mean()
        torch.testing.assert_close(_kl(x,a,-x,b), expected)

    def test_branches(self):
        with patch('torch.load', side_effect=AssertionError("Scratch tried to read a checkpoint")):
            scratch = Learner("scratch", 406)
        transfer = Learner("transfer", 406)
        self.assertLess(transfer.npz_error, 1e-5)
        self.assertFalse(torch.equal(scratch.actor[0].weight, transfer.actor[0].weight))
        torch.testing.assert_close(scratch.std, torch.full((6,),START_STD))
        torch.testing.assert_close(scratch.std, transfer.std)
        for model in [scratch, transfer]:
            obs = np.random.default_rng(157).normal(0,.1,(10,16,24)).astype(np.float32)
            a, lp, v = map(np.stack, zip(*(model.act(x) for x in obs[:-1])))
            np.testing.assert_allclose(model.value(obs[0]), v[0])
            valid = np.ones_like(v, dtype=bool)
            valid[3:5,:4] = False
            terminal = np.zeros_like(valid)
            terminal[2,:4] = True
            timeout = np.zeros_like(v)
            timeout[2,2:4] = model.value(obs[3,2:4])
            rew = -np.mean(a*a, axis=-1)
            rew[~valid] = 9000.
            def update(m):
                return m.update(obs[:-1], a, lp, v, rew, terminal, obs[-1], valid, timeout)
            info = update(model)
            json.dumps(info, allow_nan=False)
            self.assertEqual(info['valid_steps'], int(valid.sum()))
            self.assertLess(info['reward_mean'], 0.)
            self.assertGreater(info['action_rms_change'],0.)
            self.assertNotEqual(info['std'], START_STD)
            with TemporaryDirectory() as d:
                stem = Path(d)/model.init
                model.save(stem)
                self.assertLess(model.npz_error, 1e-5)
                other = Learner(model.init, 235)
                other.restore(stem.with_suffix('.pt'))
                for x,y in zip(model.act(obs[-1]), other.act(obs[-1])):
                    np.testing.assert_array_equal(x,y)
                self.assertEqual(update(model), update(other))
                with self.assertRaises(FileExistsError):
                    model.save(stem)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
