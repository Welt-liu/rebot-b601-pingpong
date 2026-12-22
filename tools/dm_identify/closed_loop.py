"""Frozen DM simulation inputs. No device, run logs or deployed calibration required."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'source'))
from rebot_lab import spec

PARAM = ROOT / 'deploy/policies/scratch120_20261220/parameters.json'
PARAM_SHA = '5943e8c69cf6bde0bfa342e4e13526cbb1c83281622e30219b979dbe2f26e092'


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


from rebot_lab.policy_io import EmaJointTargets, FiniteDiffVelocity, NumpyMLPPolicy
from rebot_lab.urdf_fk import UrdfChain

WEIGHTS = spec.PROJECT_ROOT / 'deploy/policies/bounce_dm_v1_it9995.npz'
ACTOR_SHA = '9a26023a65e3a7ca0fabfdaae9d45d4cf7563318e25f16ebe99c93c4c77e4b72'
B = spec.BOUNCE_V10
HOME = B.DEFAULT_JOINT_POS
DT, SUB, DEC = spec.SIM_DT, 10, spec.DECIMATION
H = DT/SUB
CHAIN = UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK)
CENTER = CHAIN.fk(HOME)[:3, 3]
SETTLE, FALL = 100, 12  # 500 ms holding home, then 60 ms of free fall before PPO starts


def face(q):
    """Batch FK for the DM URDF. Leading axes can represent lanes or substeps."""
    shape = q.shape[:-1] + (3,)
    mat = np.eye(4)
    j = 0
    for joint in CHAIN.chain:
        mat = mat @ joint.origin
        if joint.type == 'fixed':
            continue
        if joint.type != 'revolute' or tuple(abs(joint.axis)) != (0., 0., 1.):
            raise ValueError('Unexpected DM joint axis')
        a = q[..., j].reshape(-1) * joint.axis[2]
        c, s = np.cos(a), np.sin(a)
        r = np.tile(np.eye(4), (len(a), 1, 1))
        r[:, 0, 0] = r[:, 1, 1] = c
        r[:, 0, 1], r[:, 1, 0] = -s, s
        mat = mat @ r
        j += 1
    return mat[:, :3, 3].reshape(shape), mat[:, :3, 2].reshape(shape)


def conditions(n, seed):
    if sha256(PARAM) != PARAM_SHA:
        raise ValueError("Identified parameters changed")
    saved = json.loads(PARAM.read_text())
    if sha256(spec.BOUNCE_URDF) != saved["model_sha256"]:
        raise ValueError("DM URDF mismatch")
    params = saved["parameters"]
    # Mean settled start and fixed simulated encoder bias in radians.
    # These are simulation constants, never install them as a calibration.
    q = np.array([-0.01049041748046875, 0.8478298187255859, 0.5434122085571289, 0.15525402922605305, 0.00057220458984375, 0.003714421831119967])
    off = np.array([0.0, 0.0, 0.0, -0.07038912873293132, 0.0, 0.018401006303776217])
    meta = dict(kp=[50.0, 150.0, 150.0, 30.0, 40.0, 40.0], kd=[3.0, 5.0, 5.0, 2.0, 3.0, 3.0])
    ref = CHAIN.fk(q)[:3, 3]
    rng = np.random.Generator(np.random.PCG64(seed))
    delta = rng.uniform([-.03, -.03, .15], [.03, .03, .30], (n, 3))
    pos = ref + [0., 0., B.BALL_RADIUS] + delta
    return dict(q0=np.tile(q, (n, 1)), kp=np.array(meta['kp']), kd=np.array(meta['kd']),
                params=params, drop=pos, reference=ref, offset=off)


class Policy:
    """Batched NumpyMLPPolicy and EmaJointTargets with the deployment input order."""
    def __init__(self, q):
        if sha256(WEIGHTS) != ACTOR_SHA:
            raise ValueError('DM v1 actor changed')
        self.net = NumpyMLPPolicy(WEIGHTS)
        self.ema = EmaJointTargets(B.JOINT_LIMITS, B.EMA_ALPHA)
        self.ema.reset(q)
        self.prev = np.zeros_like(q, dtype=np.float32)

    def step(self, q, dq, ball):
        obs = np.column_stack((q-HOME, dq, ball, self.prev)).astype(np.float32)
        x = obs.astype(float)
        for k, (w, b) in enumerate(zip(self.net.W, self.net.b)):
            x = x @ w.T + b
            if k+1 < len(self.net.W):
                x = np.where(x > 0., x, np.expm1(np.minimum(x, 0.)))
        self.prev = x.astype(np.float32)
        e = self.ema
        goal = e.lower + (1.+np.clip(self.prev.astype(float), -1., 1.))*.5*(e.upper-e.lower)
        e.prev_target = np.clip(e.alpha*goal+(1.-e.alpha)*e.prev_target, e.lower, e.upper)
        return obs, self.prev, e.prev_target
