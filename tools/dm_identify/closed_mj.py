"""MuJoCo arm for the paired closed-loop comparison. No hardware interface.

All angles are radians in model coordinates. The native MuJoCo ball and links
interact at 2 kHz. Policy inputs instead use motor coordinates.
"""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np

from rebot_lab import spec
from mujoco_bounce_scene import build_model

BASE = np.array([.02,.02,.005, .3,.3,.3, 0.,0.,0., 0., 0.,0.,0.,0.])
NAMES = [f'J{j}_{k}' for k in ('armature','friction_Nm','damping') for j in (2,3,4)] + ['delay_ms','J2_stiffness','J2_coupling_damping','J3_stiffness','J3_coupling_damping']


@lru_cache(maxsize=1)
def _kernel():
    root = Path(mj.__file__).parent
    source = Path(__file__).with_suffix('.cc')
    with tempfile.TemporaryDirectory() as directory:
        lib = Path(directory)/'closed_mj.so'
        subprocess.run(['g++', '-std=c++17', '-O3', '-fPIC', '-shared', '-fopenmp',
                        str(source), '-I'+str(root/'include'),
                        str(root/f'libmujoco.so.{mj.__version__}'),
                        '-Wl,-rpath,'+str(root), '-o', str(lib)], check=True)
        step = ct.CDLL(str(lib)).advance
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    step.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.c_int] + [array]*9
    step.restype = ct.c_int
    return step


class Arm:
    """Advance one shared 200 Hz command interval per call to step()."""
    def __init__(self, corrected: bool, q0, kp, kd, params):
        q0 = np.asarray(q0, dtype=float)
        if q0.ndim != 2 or q0.shape[1] != 6 or not len(q0) or not np.isfinite(q0).all():
            raise ValueError('Expected finite initial poses (N, 6)')
        self.kp, self.kd = (np.array(gain, dtype=float, order='C') for gain in (kp, kd))
        self.limit = np.array(spec.EFFORT_LIMIT, dtype=float)
        if any(a.shape != (6,) or not np.isfinite(a).all() for a in (self.kp, self.kd, self.limit)):
            raise ValueError('Invalid six-axis gains or limits')
        self.p = p = (np.array([params[key] for key in NAMES], dtype=float)
                      if corrected else BASE.copy())
        if p.shape != (14,) or not np.isfinite(p).all() or not (p >= 0).all() or p[9] >= 5:
            raise ValueError('Invalid parameters or delay outside one servo interval')
        if corrected and min(p[0], p[1], p[10], p[12]) <= 0:
            raise ValueError('Both corrected drive inertias and stiffnesses must be positive')
        self.m = m = build_model(with_ball=True)
        bid = m.body("ball").id
        bj = m.body_jntadr[bid]
        if (spec.ARM != 'dm' or m.opt.timestep != .0005 or m.nu != 6 or
                m.nq != 13 or m.nv != 12 or m.jnt_dofadr[bj] != 6 or m.jnt_qposadr[bj] != 6):
            raise ValueError('Expected six DM axes and a free ball with 0.5 ms physics')
        for j, name in enumerate(spec.JOINT_NAMES):
            if not (m.joint(name).dofadr[0] == m.joint(name).qposadr[0] ==
                    m.actuator(name+"_motor").id == j):
                raise ValueError(f'Unexpected DM joint order for {name}')
        np.testing.assert_allclose(m.opt.gravity, [0., 0., -9.81])
        np.testing.assert_allclose(m.dof_damping[6:9], m.body_mass[bid]*.25)
        # Keep the original scene's contact masks on both variants. The
        # visual mesh and cylinder can both generate a contact. Scoring
        # groups consecutive impulse samples into a single impact.
        # SimRig uses thin-shell inertia and clips the combined PD effort.
        m.body_inertia[bid] = 2./3. * m.body_mass[bid] * spec.BOUNCE.BALL_RADIUS**2
        m.jnt_actfrclimited[:6] = 0
        m.actuator_ctrllimited[:] = 0
        m.dof_frictionloss[:6] = .3
        # Same settings as dynamics.Engine. Kd is implicit for rigid axes.
        m.dof_armature[1:4] = p[:3]
        m.dof_frictionloss[1:4] = p[3:6]
        m.dof_damping[:6] = self.kd
        m.dof_damping[1:4] += p[6:9]
        if corrected:
            m.dof_armature[1:3] = 0.
            m.dof_damping[1:3] = p[6:8]
        self.data = [mj.MjData(m) for _ in q0]
        self.ptrs = (ct.c_void_p * len(q0))(*(d._address for d in self.data))
        self.x = np.zeros((len(q0), 24))
        self.x[:, :6] = q0
        for i, d in enumerate(self.data):
            d.qpos[:6] = q0[i]
            d.qpos[6:9] = [0., -3., 5.]
            mj.mj_forward(m, d)
            if corrected:
                d.qpos[1:3] -= d.qfrc_bias[1:3] / p[[10, 12]]
            self.x[i, 12:18] = d.qpos[:6]
        self.ball = None
        self.previous = None
        self._advance = _kernel()

    def drop(self, pos):
        """Release the ball from rest at world positions (N, 3)."""
        pos = np.asarray(pos, dtype=float)
        if pos.shape != (len(self.data), 3) or not np.isfinite(pos).all():
            raise ValueError('Expected finite ball positions (N, 3)')
        for i, d in enumerate(self.data):
            d.qpos[6:9] = pos[i]
            d.qpos[9:13] = [1., 0., 0., 0.]
            d.qvel[6:] = 0.
            d.qacc_warmstart[6:] = 0.
            mj.mj_forward(self.m, d)
        self.ball = None

    def state(self):
        """Motor angles, motor velocities, link angles, link velocities."""
        return tuple(np.split(self.x.copy(), 4, axis=1))

    def step(self, target):
        """Return (N, 10, 6) link angles, starting 0.5 ms after the last state."""
        u = np.ascontiguousarray(target, dtype=float)
        n = len(self.data)
        if u.shape != (n, 6) or not np.isfinite(u).all():
            raise ValueError('Expected finite joint targets (N, 6)')
        prev = self.previous if self.previous is not None else u
        path = np.empty((n, 10, 6))
        self.ball = np.empty_like(path)  # world xyz and linear velocities
        rc = self._advance(self.m._address, self.ptrs, n, self.x, u, prev,
                           self.kp, self.kd, self.limit, self.p, path, self.ball)
        if rc or not np.isfinite(self.ball).all() or not np.isfinite(path).all() or not np.isfinite(self.x).all():
            raise RuntimeError(f'Invalid MuJoCo batch step (rc={rc})')
        self.previous = u.copy()
        return path
