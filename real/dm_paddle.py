"""D: estimate the DM paddle using only completed motor snapshots.

The 50 Hz foreground drains the trace's small in-memory ring. No bus access,
imports, file reads or model steps on the 200 Hz callback. The offline frozen
reference in tools/dm_identify/paddle_estimator.py imports experiment scripts
from logs/, so the deployed adapter uses a preloaded, resettable model.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from rebot_lab import spec
from rebot_lab.urdf_fk import UrdfChain

CONFIG = Path(__file__).resolve().parents[1]/'config/dm_paddle_observer.json'
FLEX = slice(1, 3)
DELAYED = slice(1, 4)


class PaddleUnavailable(RuntimeError):
    """Observer computation failed. Leave the session via the existing cleanup."""


class LinkObserver:
    def __init__(self, kp, kd, config=CONFIG):
        # Called before opening the serial port or enabling the motors.
        import mujoco as mj
        from mujoco_bounce_scene import build_model
        self.mj = mj
        blob = config.read_bytes()
        cfg = json.loads(blob)
        self.digest = hashlib.sha256(blob).hexdigest()
        if spec.ARM != 'dm' or hashlib.sha256(spec.BOUNCE_URDF.read_bytes()).hexdigest() != cfg['model_sha256']:
            raise ValueError('D 组参数与 DM 球拍 URDF 不匹配')
        m = self.m = build_model(with_ball=False)
        if (m.nq, m.nv, m.nu, m.opt.timestep, spec.SIM_DT) != (6,6,6,.0005,.005):
            raise ValueError('D 组要求六轴、0.5 ms 子步、5 ms 伺服周期')
        for j,name in enumerate(spec.JOINT_NAMES):
            if not (m.joint(name).qposadr[0] == m.joint(name).dofadr[0] == m.actuator(name+'_motor').id == j):
                raise ValueError('D 组关节与执行器顺序不匹配')
        self.kp, self.kd = np.array(kp,float), np.array(kd,float)
        self.limit = np.asarray(spec.EFFORT_LIMIT,float)
        p = cfg['parameters']
        def values(name, axes=(2,3)):
            return np.array([p[f'J{j}_{name}'] for j in axes],float)
        self.inertia = values('armature')
        self.spring = values('stiffness')
        self.damper = values('coupling_damping')
        self.h = m.opt.timestep
        if not (np.all(np.isfinite(list(p.values()))) and min(p.values())>=0
                and min(self.inertia)>0 and min(self.spring)>0 and p['delay_ms']<5):
            raise ValueError('无效的双惯量参数')
        self.fractions = np.clip((p['delay_ms']*.001-np.arange(10)*self.h)/self.h,0.,1.)
        # Only the internal no-ball estimator. Combined PD is clipped below.
        m.jnt_actfrclimited[:] = 0
        m.actuator_ctrllimited[:] = 0
        m.dof_frictionloss[:] = .3
        m.dof_frictionloss[DELAYED] = values('friction_Nm',(2,3,4))
        m.dof_armature[DELAYED] = [0.,0.,p['J4_armature']]
        m.dof_damping[:] = self.kd
        m.dof_damping[FLEX] = 0.
        m.dof_damping[DELAYED] += values('damping',(2,3,4))
        self.data = mj.MjData(m)
        self.chain = UrdfChain(spec.BOUNCE_URDF,spec.PADDLE_LINK)
        self.joints = [j for j in self.chain.chain if j.type in ('revolute', 'continuous')]
        # Warm up MuJoCo and FK before connecting. The real initial state is
        # always taken from a feedback snapshot, never from this warmup.
        home = spec.BOUNCE.DEFAULT_JOINT_POS
        self.reset(home,np.zeros(6))
        self.update(home,home,np.zeros(6))
        self.face()
        self.begin()

    def begin(self):
        self.seq = self.time = self.sent = self.pose = None

    def reset(self, q, v):
        d = self.data
        self.mj.mj_resetData(self.m,d)
        self.q,self.v = q.copy(),v.copy()
        d.qpos[:] = q
        self.mj.mj_forward(self.m,d)
        d.qpos[FLEX] -= d.qfrc_bias[FLEX]/self.spring
        d.qvel[:] = v
        self.previous = None

    def update(self, u, q1, v1):
        # Endpoint measurements are injected only after the preceding interval.
        q,v,d = self.q,self.v,self.data
        prev = u if self.previous is None else self.previous
        for fraction in self.fractions:
            visc = self.kd*v
            tau = np.clip(self.kp*(u-q)-visc,-self.limit,self.limit)
            if fraction:
                old = np.clip(self.kp*(prev-q)-visc,-self.limit,self.limit)
                tau[DELAYED] += fraction*(old[DELAYED]-tau[DELAYED])
            load = self.spring*(q[FLEX]-d.qpos[FLEX]) + self.damper*(v[FLEX]-d.qvel[FLEX])
            v[FLEX] += self.h*(tau[FLEX]-load)/self.inertia
            q[FLEX] += self.h*v[FLEX]
            d.ctrl[:] = tau + visc
            d.ctrl[FLEX] = load
            self.mj.mj_step(self.m,d)
            q[0],v[0] = d.qpos[0],d.qvel[0]
            q[3:],v[3:] = d.qpos[3:],d.qvel[3:]
        self.q,self.v,self.previous = q1.copy(),v1.copy(),u.copy()
        d.qpos[0],d.qvel[0] = q1[0],v1[0]
        d.qpos[3:],d.qvel[3:] = q1[3:],v1[3:]

    def face(self):
        d = self.data
        frames = self.chain.fk_all(d.qpos)
        tip = frames[self.chain.link_names[-1]]
        c = tip[:3,3]
        axes = np.array([frames[j.child][:3,:3]@j.axis for j in self.joints])
        radii = np.array([c-frames[j.child][:3,3] for j in self.joints])
        return c,tip[:3,2],d.qvel@np.cross(axes,radii)

    def sample(self, trace, until, offset):
        """Only process rows at or before the committed arm.state() timestamp."""
        try:
            rows = tuple(trace.paddle_rows)
            # Reset at the loaded work pose, without replaying the entry motion.
            if self.seq is None:
                rows = [r for r in rows if r[0]<=until][-1:]
            steps = 0
            for r in rows:
                t,seq = r[0],int(r[68])
                if t>until or (self.seq is not None and seq<=self.seq):
                    continue
                if self.seq is not None and (seq!=self.seq+1 or t<=self.time):
                    raise PaddleUnavailable('观测器反馈序号或时间不连续')
                if (not np.isfinite(r[1:13]).all() or not np.isfinite(r[43:49]).all() or any(x!=1 for x in r[55:61])
                        or any(x!=0 for x in r[31:43])):
                    raise PaddleUnavailable('D 组需要已使能、零速度目标与零前馈的完整 MIT 记录')
                q,v = np.array(r[7:13])+offset,np.array(r[43:49])
                if self.seq is None:
                    self.reset(q,v)
                else:
                    self.update(self.sent,q,v)
                self.sent = np.array(r[1:7])+offset
                self.seq,self.time = seq,t
                steps += 1
            if self.time!=until:
                raise PaddleUnavailable('找不到与当前关节状态对应的观测器反馈')
            if steps:
                self.pose = self.face()
                if not np.isfinite(self.pose).all():
                    raise PaddleUnavailable('拍面估计出现非有限值')
            wall = self.time + (trace.meta['started']-trace.meta['monotonic'])
            return (wall,*self.pose)
        except PaddleUnavailable:
            raise
        except Exception as exc:
            raise PaddleUnavailable(str(exc)) from exc
