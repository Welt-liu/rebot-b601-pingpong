"""Offline parity check on nine 24-D real observations, three per session."""
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.policy_io import NumpyMLPPolicy


class Scratch120Test(unittest.TestCase):
    def test_frozen_actor(self):
        weights = ROOT / "deploy/policies/scratch120_20261220/scratch.npz"
        self.assertEqual(hashlib.sha256(weights.read_bytes()).hexdigest(),
                         "04bdcab8292799063f3b91d1dd638b8df3f731de4a6ec3ee909bebc71fcc443f")
        actor = NumpyMLPPolicy(weights)
        rows = json.loads(Path(__file__).with_name("dm_scratch120_vectors.json").read_text())
        self.assertEqual(len(rows), 9)
        for i, row in enumerate(rows):
            with self.subTest(sample=i):
                self.assertEqual(len(row["obs"]), 24)
                self.assertEqual(len(row["raw"]), 6)
                np.testing.assert_allclose(actor(row["obs"]), row["raw"], atol=2e-5, rtol=2e-5)


if __name__ == "__main__":
    unittest.main()
