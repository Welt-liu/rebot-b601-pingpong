#!/usr/bin/env python3
"""Run a bounce policy on the real arm, or in MuJoCo through EXACTLY the same code path (sim2sim before the robot).

    # MuJoCo (simulated D435i with latency / noise, joint zero errors, friction): watch it, or measure 10 balls
    python real/deploy_bounce.py --backend mujoco --policy deploy/policies/X.npz --viewer
    python real/deploy_bounce.py --backend mujoco --policy deploy/policies/X.npz --episodes 10

    # real arm (--cams calib, the default): tools/ball_stream.py running in another terminal (D435i
    # infrared stereo -> ball in the BASE frame using the camera process's extrinsics)
    python real/deploy_bounce.py --backend real --policy deploy/policies/X.npz --mode shadow --no-wrist
    python real/deploy_bounce.py --backend real --policy deploy/policies/X.npz --no-wrist     # bounce
    # --cams tracker: tools/d435_ball_tracker.py --udp 127.0.0.1:9870 (sees the white paddle face, the
    # camera -> base transform is measured here with 9 paddle points)

Chain (50 Hz): D435i ball points (camera gravity frame, exposure time stamps) -> camera-to-base transform (measured
here with the paddle: tracker paddle centers vs forward kinematics) -> BallEKF in the base frame (flight with drag,
impacts on the paddle from the encoders' FK) -> latency-compensated ball state "now" -> 24-dim observation ->
policy -> EMA joint targets (same as Isaac Lab) -> driver (spline playback, friction feed-forward, rate cap).

Leveling: the real paddle's orientation differs from the model's by the joint zero errors and the mounting (the
camera measured 8.9 deg at home where the model with gravity sag says ~6). That difference is measured once at home
and turned into a joint offset d on joints 4 / 6: the policy sees q + d and the motors get target - d, so the policy
lives in the model's world. (The gravity sag itself is not compensated: the policy was trained with it.)

Safety: the policy's joint window (spec.BOUNCE.JOINT_LIMITS), target rate cap (= training), the ball must be seen
(lost > 0.3 s, below the paddle or > 25 cm away -> back to home). Only after authorized entry does shutdown
attempt to return via home to the folded pose and disable the motors.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "real"))
sys.path.insert(0, str(ROOT / "source"))

import balance_ball as bb  # noqa: E402
from dm_cli import ZhArgumentParser  # noqa: E402
from bounce_session import BounceSession, StartupStop, quit_key  # noqa: E402
from dm_recorder import Recorder  # noqa: E402
from dm_paddle import LinkObserver, PaddleUnavailable  # noqa: E402

from rebot_lab import spec  # noqa: E402
from rebot_lab.carry import PaddleIK, frame_from_normal  # noqa: E402
from rebot_lab.perception.ekf import BallEKF, Paddle  # noqa: E402
from rebot_lab.policy_io import EmaJointTargets, NumpyMLPPolicy  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

V = spec.BOUNCE_V5
HOME = spec.BOUNCE.DEFAULT_JOINT_POS.copy()
CAL_FILE = ROOT / "logs" / "bounce" / "camera_to_base.json"
J4, J5, J6 = 3, 4, 5
COMPARE_SLICE_S = 0.0005  # cooperative scheduling only, not a control or feedback timeout

# Translate only at display time. Analysis tools consume the original event codes.
MODE_LABEL = {"run": "主动颠球", "shadow": "影子模式", "relay": "平衡转颠球", "relay-shadow": "平衡转影子模式"}
END_LABEL = {
    "time": "达到单球时限",
    "operator q": "已按 q 结束",
    "ball lost (camera)": "视觉跟踪中断",
    "ball lost (cameras)": "视觉跟踪中断",
    "ball below the paddle": "球已低于拍面",
    "ball out of reach": "球已超出可达范围",
    "ball at rest on the face": "球已停在拍面上",
}


def end_label(reason):
    return END_LABEL.get(reason, reason)


def falling_start(rel, velocity, max_vxy=None):
    """Only classify a drop during WAIT. The low-ball path and active tracking are separate."""
    return (np.linalg.norm(rel[:2]) < 0.06 and 0.02 < rel[2] < 0.6 and velocity[2] < -0.4
            and (max_vxy is None or np.hypot(velocity[0], velocity[1]) <= max_vxy))


def dm_experiment_gains(*, j56_p40_d3: bool) -> tuple[np.ndarray, np.ndarray]:
    """J4 baseline and optional wrist comparison, shared by both backends."""
    kp, kd = spec.MIT_KP.copy(), spec.MIT_KD.copy()
    kp[J4], kd[J4] = 30., 2.
    if j56_p40_d3:
        kp[[J5, J6]], kd[[J5, J6]] = 40., 3.
    return kp, kd


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Model:
    """Forward kinematics of the paddle face (center, normal) from joint angles."""

    def __init__(self):
        self.chain = UrdfChain(spec.BOUNCE_URDF, tip_link=spec.PADDLE_LINK)
        self.ik = PaddleIK(self.chain, spec.URDF_JOINT_LIMITS)

    def paddle(self, q):
        T = self.chain.fk(np.asarray(q, float))
        return T[:3, 3].copy(), T[:3, 2].copy()

    def level_offset(self, q, n_true_b, iters: int = 3) -> np.ndarray:
        """d (joints 4, 6 only) such that FK(q + d) has the face normal n_true_b."""
        d = np.zeros(6)
        for _ in range(iters):
            n0 = self.paddle(q + d)[1]
            J = np.zeros((2, 2))
            for k, j in enumerate((J4, J6)):
                dq = np.zeros(6)
                dq[j] = 1e-3
                J[:, k] = (self.paddle(q + d + dq)[1] - n0)[:2] / 1e-3
            step = np.linalg.solve(J, (n_true_b - n0)[:2])
            d[J4] += step[0]
            d[J6] += step[1]
        return d


# camera -> robot base, and paddle leveling
def move_and_hold(arm, src, now_fn, q_to, seconds: float, q_from=None):
    """Minimum-jerk move to q_to, hold, and collect (tracker pad_c, pad_n, measured q) over the last 60 %."""
    q_from = np.asarray(arm._target if q_from is None else q_from, float).copy()
    T_move = max(0.4, 1.875 * float(np.max(np.abs(q_to - q_from))) / 0.3)
    t0 = now_fn()
    rows = []
    while now_fn() - t0 < T_move + seconds:
        u = min(1.0, (now_fn() - t0) / T_move)
        arm.command(q_from + (q_to - q_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
        arm.tick()
        for m in src.messages(now_fn()):
            if now_fn() - t0 > T_move + 0.4 * seconds and "pad_c" in m:
                rows.append((np.array(m["pad_c"]), np.array(m["pad_n"]), arm.state()[1].copy()))
    return rows


def calibrate(arm, src, now_fn, model: Model, level_bias_cam=np.zeros(2)):
    """Paddle at 9 points around home (face kept level by IK): tracker centers (camera gravity frame) vs FK centers
    (base frame) -> yaw + translation (both frames have z up: the camera's from its IMU). Then the leveling offset."""
    p_home, n_home = model.paddle(HOME)
    R_level = frame_from_normal(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
    offsets = [(0, 0, 0), (0.06, 0, 0), (-0.05, 0, 0), (0, 0.07, 0), (0, -0.07, 0), (0, 0, 0.05), (0, 0, -0.04),
               (0.04, 0.05, 0.03), (-0.04, -0.05, -0.02)]
    C, P, N, Q = [], [], [], []
    q_prev = HOME.copy()
    for k, off in enumerate(offsets):
        q_goal, err = model.ik.solve(q_prev, p_home + np.array(off), R_level, iters=30)
        if np.linalg.norm(err[:3]) > 0.003:
            print(f"  标定点 {k + 1} 超出可达范围，已跳过")
            continue
        rows = move_and_hold(arm, src, now_fn, q_goal, 1.5)
        if len(rows) < 10:
            print(f"  标定点 {k + 1} 只识别到 {len(rows)} 帧球拍，已跳过")
            q_prev = q_goal
            continue
        c = np.median([r[0] for r in rows], 0)
        n = np.mean([r[1] for r in rows], 0)
        q = np.mean([r[2] for r in rows], 0)
        C.append(c)
        N.append(n / np.linalg.norm(n))
        Q.append(q)
        P.append(model.paddle(q)[0])
        q_prev = q_goal
        print(f"  标定点 {k + 1}/{len(offsets)}，采集 {len(rows)} 帧", flush=True)
    if len(C) < 5:
        raise RuntimeError("有效标定点不足，请检查跟踪程序是否运行，以及球拍是否在相机视野内。")
    C, P, N, Q = map(np.array, (C, P, N, Q))
    d = np.zeros(6)
    for _ in range(3):  # (yaw, t) with the current leveling offset, then the offset with the new yaw
        Pm = np.array([model.paddle(q + d)[0] for q in Q])
        cc, pc = C - C.mean(0), Pm - Pm.mean(0)
        yaw = np.arctan2(np.sum(cc[:, 0] * pc[:, 1] - cc[:, 1] * pc[:, 0]), np.sum(cc[:, 0] * pc[:, 0] + cc[:, 1] * pc[:, 1]))
        R = rot_z(yaw)
        t = Pm.mean(0) - R @ C.mean(0)
        # leveling at home (point 0): true face normal in the base frame vs the model's
        n_cam = N[0].copy()
        n_cam[:2] -= level_bias_cam  # camera IMU 'level' vs true level (learned by the balancing task)
        n_b = R @ (n_cam / np.linalg.norm(n_cam))
        d = model.level_offset(Q[0], n_b)
    res = np.linalg.norm((C @ R.T + t) - np.array([model.paddle(q + d)[0] for q in Q]), axis=1)
    tilt_model = np.degrees(np.arccos(np.clip(model.paddle(Q[0])[1][2], -1, 1)))
    tilt_true = np.degrees(np.arccos(np.clip(n_b[2], -1, 1)))
    cal = {"yaw_deg": float(np.degrees(yaw)), "t": t.tolist(), "level_offset_deg": np.degrees(d).tolist(),
           "rms_mm": float(1000 * np.sqrt(np.mean(res ** 2))), "max_mm": float(1000 * res.max()), "n_points": len(C),
           "tilt_at_home_model_deg": float(tilt_model), "tilt_at_home_camera_deg": float(tilt_true),
           "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    print(f"相机到基座的偏航角 {cal['yaw_deg']:.1f}°，平移 {np.round(t, 3)} m，拟合均方根误差 {cal['rms_mm']:.1f} mm "
          f"（最大 {cal['max_mm']:.1f} mm，共 {len(C)} 个点）")
    print(f"工作位拍面倾角，相机测得 {tilt_true:.2f}°，根据关节反馈计算为 {tilt_model:.2f}°。"
          f"调平偏移 J4 {np.degrees(d[J4]):+.2f}°，J6 {np.degrees(d[J6]):+.2f}°")
    move_and_hold(arm, src, now_fn, HOME, 0.3)
    return cal


def load_cal(cal):
    return rot_z(np.radians(cal["yaw_deg"])), np.array(cal["t"]), np.radians(np.array(cal["level_offset_deg"]))


def read_level_deg():
    """The calibrated camera sends base coordinates. This file only supplies joint leveling."""
    if not CAL_FILE.exists():
        print(f"未找到 {CAL_FILE}，按原版使用零调平偏移。")
        return np.zeros(6)
    offsets = np.asarray(json.loads(CAL_FILE.read_text())["level_offset_deg"], float)
    if offsets.shape != (6,) or not np.all(np.isfinite(offsets)):
        raise ValueError(f"{CAL_FILE} 中的 level_offset_deg 调平偏移无效")
    print(f"调平文件 {CAL_FILE}，J4 / J6 偏移 {offsets[J4]:+.4f}° / {offsets[J6]:+.4f}°")
    return offsets


# the bounce loop
def exposure_angles(history, stamp):
    """Interpolate encoder angles at exposure. Clamp outside the available snapshots."""
    if stamp >= history[-1][0]:
        return history[-1]
    for k in range(len(history) - 1, 0, -1):
        t0, q0 = history[k - 1]
        if t0 <= stamp:
            t1, q1 = history[k]
            return stamp, q0 + (q1 - q0) * ((stamp - t0) / (t1 - t0))
    return history[0]


VISION_COLUMNS = ("episode", "phase", "frame", "t_exposure", "t_rx", "t_sense", "result",
                  "t_pose", "radius_mm", "center_height_mm", "read_radius_mm", "read_center_height_mm",
                  "gap_ms", "prior_dx_mm", "prior_dy_mm", "prior_dz_mm")


class Bouncer:
    def __init__(self, arm, src, now_fn, policy, model: Model, cal, a, log=None):
        self.arm, self.src, self.now, self.policy, self.model, self.a, self.log = arm, src, now_fn, policy, model, a, log
        self.Rcb, self.tcb, self.d = load_cal(cal)
        self.ema = EmaJointTargets(spec.BOUNCE.JOINT_LIMITS, spec.BOUNCE.EMA_ALPHA)
        # A policy trained on another arm (the shipped ones: B601-RS) on this one: same joint convention, but the
        # paddle sits elsewhere at the same joint angles. The ball goes into the policy relative to where ITS arm's
        # paddle would be (B601-DM: the DM paddle home is 37 mm behind and 8 mm below the RS one).
        pol_arm = getattr(a, "policy_arm", "rs")
        p_pol = UrdfChain(spec.bounce_urdf(pol_arm), tip_link=spec.PADDLE_LINK).fk(HOME)[:3, 3]
        self.ball_shift = model.paddle(HOME)[0] - p_pol
        if pol_arm != spec.ARM:
            print(f"策略训练机型为 B601-{pol_arm.upper()}，当前机型为 {spec.ARM_NAME}。"
                  f"球观测位置平移 {np.round(-1000 * self.ball_shift, 1).tolist()} mm", flush=True)
        self.ekf = self.new_filter()
        self.meas_sigma = a.meas_sigma_mm / 1000.0
        self.pad_prev = None
        self.link_observer = None
        self.paddle_log = None
        self.compare_ekf = self.new_filter() if getattr(a, "paddle_state", None) == "compare" else None
        self._compare_yield_at = 0.0
        self._feedback_t = None
        self.n_meas = 0
        self.last_meas = -1e9
        self.log_err = [] if (getattr(a, "sim_truth_ball", False) or getattr(a, "sim_err_log", None)) else None
        self.black_pf: list[np.ndarray] = []  # static false detections, paddle frame (move with the arm: mount, gripper)
        self.black_b: list[np.ndarray] = []  # ... and base frame (scene objects)
        self.raw_log = None  # csv writer: every ball measurement and what was done with it
        self.vision_log = None  # optional DM frame join; keep the legacy _meas.csv layout
        self.policy_log = None
        self.vision_samples = None
        self.episode_number = 0
        self.relay_log = None  # csv writer: relay balance / wait steps (wrist offset, filter state, integral, tilt)
        self.lam = float(cal.get("stereo_scale", 1.0))  # stereo distance factor (learned with the ball on the face)
        self.wr = None  # wrist camera (balance_ball.WristPrimary): ball offset in the paddle frame
        self.wrist_new: list = []
        self.last_wrist = -1e9
        from collections import deque

        self.q_hist: deque = deque(maxlen=60)  # (time, virtual q): paddle pose at a measurement's time
        self.pad_hist: deque = deque(maxlen=40)  # (time, center, normal, velocity) for BallEKF (paddle_fn)
        self.link_hist = deque(maxlen=40)
        self.phase = "wait"
        self.recent: list[float] = []  # times of accepted measurements (start condition)
        self.session = None
        self.ready_since = -np.inf

    def new_filter(self):
        return BallEKF(ball_radius=spec.BOUNCE.BALL_RADIUS, restitution=self.a.ekf_restitution,
                       gravity=self.a.ekf_gravity, require_overlap=spec.ARM == "dm")

    def observation(self, qv, dq, p, v) -> np.ndarray:
        """Policy input: joint pos (rel. home), joint vel, ball pos / vel in the base frame (the policy's arm), last action."""
        return np.concatenate([qv - HOME, dq, p - self.ball_shift, v, self.ema.last_raw]).astype(np.float32)

    def to_base(self, m):
        """(base-frame ball point, unit camera->ball ray in the base frame) of a message, or None.
        'ball_base' (tools/ball_stream.py): already in the base frame; 'ball' (old tracker): camera gravity frame."""
        if "ball_base" in m:
            return np.asarray(m["ball_base"], float), np.asarray(m.get("ray", (0.0, 1.0, 0.0)), float)
        if "ball" in m:
            b = np.asarray(m["ball"], float)
            return self.Rcb @ (self.lam * b) + self.tcb, self.Rcb @ (b / max(np.linalg.norm(b), 1e-6))
        return None

    def flush(self) -> None:
        """Drop what the tracker sent while nobody listened (arm moves, yes/no prompts): seconds-old data."""
        self.src.messages(self.now())

    def pad_frame(self, q_virtual):
        T = self.model.chain.fk(q_virtual)
        return T[:3, 3].copy(), T[:3, :3].copy()

    def learn_static(self, seconds: float) -> None:
        """Paddle EMPTY at home: whatever the tracker reports as a ball now is a static spot (bright metal on the mount
        or gripper, a screw hole, ...). Remember it in the paddle frame and the base frame and never use it."""
        pts_pf, pts_b = [], []
        self.flush()
        t_end = self.now() + seconds
        while self.now() < t_end:
            self.send(HOME, True)
            self.arm.tick()
            qv, _ = self.state_q()
            c, Rp = self.pad_frame(qv)
            for m in self.src.messages(self.now()):
                zr = self.to_base(m)
                if zr is not None and self.now() - float(m["t"]) < 0.15:
                    z = zr[0]
                    pts_pf.append(Rp.T @ (z - c))
                    pts_b.append(z)
                    if self.raw_log is not None:
                        self.raw_log.writerow([f"{m['t']:.4f}", f"{self.now():.4f}", "learn", *np.round(z, 4), "static"])
        if getattr(self.a, "no_blacklist", False):
            pts_pf, pts_b = [], []
        for pts, out in ((pts_pf, self.black_pf), (pts_b, self.black_b)):
            pts = list(pts)
            while pts:  # greedy clusters of 2 cm; keep the ones seen in >= 5 frames
                c0 = pts[0]
                near = [x for x in pts if np.linalg.norm(x - c0) < 0.02]
                pts = [x for x in pts if np.linalg.norm(x - c0) >= 0.02]
                if len(near) >= 5:
                    out.append(np.mean(near, 0))
        if self.black_pf:
            print(f"将忽略以下静态误检点，位置以球拍为参考（cm）"
                  f"{[np.round(100 * x, 1).tolist() for x in self.black_pf]}", flush=True)
        else:
            print("未发现静态误检点。", flush=True)

    def level_pose(self) -> np.ndarray:
        """Model-world joint target (virtual q) that holds the face TRULY level at the home position: IK for a level
        face, then closed on the MEASURED joint angles (the PD sags under gravity; FK of q + d = the true face).
        Moves the arm there; computed once and cached."""
        if getattr(self, "_q_level", None) is not None:
            move_and_hold(self.arm, self.src, self.now, self._q_level - self.d, 0.3)
            return self._q_level
        p_home = self.model.paddle(HOME)[0]
        R_level = frame_from_normal(np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]))
        q_lev, _ = self.model.ik.solve(HOME, p_home, R_level, iters=30)
        move_and_hold(self.arm, self.src, self.now, q_lev - self.d, 0.3)
        for _ in range(4):
            qv, _ = self.state_q()
            n_meas = self.model.paddle(qv)[1]
            corr = self.model.level_offset(qv, np.array([0.0, 0.0, 1.0])) if abs(n_meas[2]) < 0.99999 else np.zeros(6)
            q_lev = q_lev + corr
            move_and_hold(self.arm, self.src, self.now, q_lev - self.d, 0.4)
        n_meas = self.model.paddle(self.state_q()[0])[1]
        print(f"  调平后拍面倾角 {np.degrees(np.arccos(np.clip(n_meas[2], -1, 1))):.2f}°", flush=True)
        self._q_level = q_lev
        return q_lev

    def learn_scale(self, seconds: float) -> bool:
        """Ball lying on the face: its stereo point and its 'ball_plane' point should be the same, so the stereo
        distance factor is |ball_plane| / |ball| (camera frame, origin at the camera)."""
        ratios = []
        print("  正在调平球拍，需要几秒钟，请先不要放球……", flush=True)
        q_lev = self.level_pose()  # at home the face hangs ~6-7 deg: the ball would roll off at once
        print(f"  >>> 现在将球放到拍面中心附近并移开手，采集持续 {seconds:.0f} 秒。",
              flush=True)
        if getattr(self, "on_level", None) is not None:
            self.on_level()
        self.flush()
        n_msg = n_pad = n_ball = n_bp = 0
        t_end = self.now() + seconds
        next_cd = self.now() + 2.0
        while self.now() < t_end:
            if self.now() >= next_cd:
                print(f"     还剩 {t_end - self.now():.0f} 秒", flush=True)
                next_cd += 2.0
            self.arm.command(q_lev - self.d)
            self.arm.tick()
            qv, _ = self.state_q()
            c, Rp = self.pad_frame(qv)
            for m in self.src.messages(self.now()):
                n_msg += 1
                n_pad += "pad_c" in m
                n_ball += "ball" in m
                n_bp += "ball_plane" in m
                if "ball" in m and "ball_plane" in m:
                    b, bp = np.asarray(m["ball"], float), np.asarray(m["ball_plane"], float)
                    rel = Rp.T @ (self.Rcb @ bp + self.tcb - c)
                    if np.hypot(rel[0], rel[1]) < 0.07:
                        ratios.append(np.linalg.norm(bp) / max(np.linalg.norm(b), 1e-6))
        print(f"  相机共 {n_msg} 帧，检出球拍 {n_pad} 帧，检出球 {n_ball} 帧，有拍面投影 {n_bp} 帧，"
              f"落在拍面范围内 {len(ratios)} 帧", flush=True)
        move_and_hold(self.arm, self.src, self.now, HOME - self.d, 0.2)
        if len(ratios) < 40:
            print(f"  拍面上的球仅有 {len(ratios)} 帧，双目距离系数保持 {self.lam:.3f}")
            return False
        lam = float(np.median(ratios))
        spread = float(np.percentile(ratios, 84) - np.percentile(ratios, 16)) / 2
        if not 0.85 < lam < 1.15:
            print(f"  双目距离系数 {lam:.3f} 超出预期，未采用")
            return False
        self.lam = lam
        print(f"  双目距离系数 {lam:.3f} ± {spread:.3f}（距离 0.76 m 时约 ±{1000 * spread * 0.76:.0f} mm），"
              f"共 {len(ratios)} 帧", flush=True)
        return True

    def plausible(self, z, c, Rp) -> str | None:
        """None if z can be the ball in play, else the reason."""
        rel = Rp.T @ (z - c)  # paddle frame: x, y on the face, z up from it
        if any(np.linalg.norm(rel - x) < 0.03 for x in self.black_pf) or any(np.linalg.norm(z - x) < 0.03 for x in self.black_b):
            return "static"
        if np.hypot(rel[0], rel[1]) > 0.35 or rel[2] < -0.10:
            return "far"
        if rel[2] < 0.05 and np.hypot(rel[0], rel[1]) > 0.085:
            return "beside the face"  # at paddle height but not over the face: mount, gripper, hand
        return None

    def paddle_now(self, q_virtual, now):
        c, n = self.model.paddle(q_virtual)
        v = np.zeros(3) if self.pad_prev is None or now <= self.pad_prev[0] else (c - self.pad_prev[1]) / (now - self.pad_prev[0])
        self.pad_prev = (now, c, v)
        if self.link_observer is None or self.compare_ekf is not None:
            self.pad_hist.append((now, c, n, v))
        if self.link_observer is not None:
            # Only the EKF uses the estimated links. Keep the encoder pose for
            # start/stop gates, static/geometry checks and the original logs.
            start = time.perf_counter()
            sample = self.link_observer.sample(self.arm.trace, self._feedback_t, self.d)
            history = self.link_hist if self.compare_ekf is not None else self.pad_hist
            if not history or sample[0] > history[-1][0]:
                history.append(sample)
            if self.paddle_log is not None:
                self.paddle_log.emit("paddle_estimate", episode=self.episode_number, phase=self.phase,
                                     sample=self.link_observer.seq, t_feedback=sample[0],
                                     elapsed_ms=(time.perf_counter()-start)*1000, t_read=now,
                                     center_m=sample[1], normal=sample[2], velocity_m_s=sample[3],
                                     encoder_center_m=c, encoder_normal=n, encoder_velocity_m_s=v)
        return Paddle(center=c, normal=n, velocity=v)

    def paddle_fn(self, t: float) -> Paddle:
        """The face at a past time t: linear interpolation of the recorded poses (BallEKF propagates measurement-to-
        measurement against where the paddle WAS, not where it is now)."""
        instant = self.link_observer is not None and self.compare_ekf is None
        return self._interpolate(self.pad_hist, t, instant)

    def compare_fn(self, t):
        return self._interpolate(self.link_hist, t, True)

    def _interpolate(self, H, t, instant):
        # In compare mode both EKFs look up the paddle at every integration
        # step, including when a new packet follows a long gap. Give the
        # servo thread a turn during long batches, without advancing filter
        # time or dropping either prediction. No sleeps in single-filter modes.
        if self.compare_ekf is not None and time.perf_counter() >= self._compare_yield_at:
            time.sleep(0)
            self._compare_yield_at = time.perf_counter() + COMPARE_SLICE_S
        if t >= H[-1][0]:
            tq, c, n, v = H[-1]
            return Paddle(center=c + v * max(0.0, t - tq), normal=n, velocity=v)
        if t <= H[0][0]:
            return Paddle(center=H[0][1], normal=H[0][2], velocity=H[0][3])
        k = len(H) - 1
        while k > 0 and H[k - 1][0] > t:
            k -= 1
        (t0, c0, n0, v0), (t1, c1, n1, v1) = H[k - 1], H[k]
        w = (t - t0) / max(t1 - t0, 1e-6)
        n = (1 - w) * n0 + w * n1
        if spec.ARM == "dm" and not instant:
            # A finite difference describes the interval midpoint. Interpolate between
            # adjacent midpoints, using only snapshots already present at this query.
            a = k if w > .5 else k - 1
            v = v1
            if 1 <= a < len(H) - 1:
                ta, tb, tc = H[a-1][0], H[a][0], H[a+1][0]
                u = (2*t - ta - tb) / max(tc - ta, 1e-6)
                v = H[a][3] + u * (H[a+1][3] - H[a][3])
        else:
            v = (1 - w) * v0 + w * v1
        return Paddle(center=(1 - w) * c0 + w * c1, normal=n / np.linalg.norm(n), velocity=v)

    def measurement(self, m, c, Rp):
        """(base-frame point, covariance, kind) from one tracker message.
        Near the face: 'ball_plane' (camera ray through the ball center meets the plane one radius above the face):
        precise, and from the same paddle pose the calibration used. In the air: the stereo point, scaled by the
        learned distance factor, with a large error ALONG the camera ray (one pixel of disparity ~ 2.7 cm at 0.76 m)."""
        z_st, u = self.to_base(m)
        rel_st = Rp.T @ (z_st - c)
        if "ball_plane" in m and "ball" in m:
            z_bp = self.Rcb @ np.asarray(m["ball_plane"], float) + self.tcb
            rel_bp = Rp.T @ (z_bp - c)
            # only for a ball LYING / ROLLING on the face: for a ball in the air (also 2-6 cm above the face, just
            # before / after a bounce) the ray-plane point is wrong, and that broke the estimate at every bounce
            on_face = np.hypot(rel_bp[0], rel_bp[1]) < 0.08 and rel_st[2] < 0.06
            if on_face:
                if self.ekf.x is None:
                    on_face = True  # nothing better known: a ball seen low at the face for the first time
                else:
                    h = float(Rp[:, 2] @ (self.ekf.x[:3] - c))
                    v_rel = self.ekf.x[3:] - (self.pad_prev[2] if self.pad_prev is not None else 0.0)
                    on_face = bool(self.ekf.on_paddle) or (h < 0.03 and float(np.linalg.norm(v_rel)) < 0.3)
            if on_face:
                return z_bp, np.eye(3) * 0.003 ** 2, "plane"
        R = np.eye(3) * self.meas_sigma ** 2 + np.outer(u, u) * (self.a.ray_sigma_mm / 1000.0) ** 2
        return z_st, R, "stereo"

    def log_vision(self, now, msg, result, pose_time="", geometry=(), prior=()):
        if self.vision_log is not None:
            self.vision_log.writerow([self.episode_number, self.phase, msg.get("n", ""), msg.get("t", ""),
                                      msg.get("_rx_time", ""), now, result, pose_time,
                                      *(geometry or ("", "", "", "")), *(prior or ("", "", "", ""))])

    def sense(self, now, pad: Paddle, q_virtual):
        if self.compare_ekf is not None:
            self._compare_yield_at = time.perf_counter() + COMPARE_SLICE_S
        c, Rp = self.pad_frame(q_virtual)
        history = None
        for m in self.src.messages(now):
            if "ball" not in m and "ball_base" not in m:
                continue
            stamp = float(m["t"])
            if now - stamp > 0.15 or (self.session and (stamp < self.ready_since or stamp <= self.last_meas)):
                # Only count new exposures from the current ball after READY.
                if self.raw_log is not None:
                    self.raw_log.writerow([f"{m['t']:.4f}", f"{now:.4f}", self.phase, "", "", "", "stale"])
                self.log_vision(now, m, "stale")
                continue
            # Only DM base-frame stereo uses this gate. The tracker and wrist retain their own frames.
            cm, Rm, pose_time = c, Rp, now
            if spec.ARM == "dm" and "ball_base" in m:
                if history is None:
                    history = self.vision_samples() if self.vision_samples else ()
                if history or self.q_hist:
                    pose_time, q = exposure_angles(history or self.q_hist, stamp)
                    cm, Rm = self.pad_frame(q + self.d if history else q)
            z, R, kind = self.measurement(m, cm, Rm)
            why = self.plausible(z, cm, Rm)
            prior = ()
            if why is None:
                # Same eligible stereo measurements. The auxiliary EKF has
                # its own innovations and may reject a different subset.
                if self.compare_ekf is not None:
                    self.compare_ekf.update(stamp, z, R, self.compare_fn)
                previous = self.ekf.last_meas_t
                why = kind if self.ekf.update(float(m["t"]), z, R, self.paddle_fn) else "ekf outlier"
                # Reuse the EKF innovation. No second prediction in the control loop.
                if self.vision_log is not None and previous is not None and self.ekf.last_innovation is not None:
                    prior = ((stamp - previous) * 1000, *(-1000 * self.ekf.last_innovation))
                if why != "ekf outlier":
                    self.n_meas += 1
                    self.last_meas = max(self.last_meas, float(m["t"]))
                    self.recent.append(now)
            if self.raw_log is not None:
                self.raw_log.writerow([f"{m['t']:.4f}", f"{now:.4f}", self.phase, *np.round(z, 4), why])
            if self.vision_log is not None:
                used, read = Rm.T @ (z - cm) * 1000, Rp.T @ (z - c) * 1000
                self.log_vision(now, m, why, pose_time,
                                (np.hypot(*used[:2]), used[2], np.hypot(*read[:2]), read[2]), prior)
        self.wrist_new = []
        if self.wr is not None:
            for t, e in self.wr.poll():
                if self.session and (t < self.ready_since or t <= self.last_wrist):
                    continue
                if np.linalg.norm(e) > 0.08:
                    continue
                self.wrist_new.append((t, e))
                self.last_wrist = max(self.last_wrist, t)
                # into the ball filter only for a ball low over the face and slow: the wrist offset assumes the ball
                # ON the face (scale from its own size), and it is ~60 ms late (fused as if it were in order)
                use = self.ekf.x is None
                if not use:
                    h = float(Rp[:, 2] @ (self.ekf.x[:3] - c))
                    use = h < 0.04 and float(np.linalg.norm(self.ekf.x[3:] - pad.velocity)) < 0.5
                if not use:
                    continue
                c_t, Rp_t = self.pad_at(t)
                z = c_t + Rp_t @ np.array([e[0], e[1], spec.BOUNCE.BALL_RADIUS])
                Rw = Rp_t @ np.diag([0.005 ** 2, 0.005 ** 2, 0.004 ** 2]) @ Rp_t.T
                ok = self.ekf.update(max(float(t), self.ekf.t if self.ekf.x is not None else float(t)), z, Rw, self.paddle_fn)
                if ok:
                    self.n_meas += 1
                    self.last_meas = max(self.last_meas, float(t))
                    self.recent.append(now)
                if self.raw_log is not None:
                    self.raw_log.writerow([f"{t:.4f}", f"{now:.4f}", self.phase, *np.round(z, 4),
                                           "wrist" if ok else "wrist outlier"])
        self.recent = [x for x in self.recent if now - x < 0.25]
        estimate = self.ekf.query(now, self.paddle_fn)
        if self.compare_ekf is not None:
            other = self.compare_ekf.query(now, self.compare_fn)
            self.paddle_log.emit("compare", episode=self.episode_number, phase=self.phase,
                                 sample=self.link_observer.seq, t_sense=now,
                                 encoder=estimate, observer=other,
                                 encoder_last=self.ekf.last_meas_t, observer_last=self.compare_ekf.last_meas_t)
        return estimate

    def pad_at(self, t: float):
        """Paddle face (center, rotation) at a past time t, from the recorded joint angles."""
        q = self.q_hist[-1][1] if self.q_hist else HOME
        for tq, qq in reversed(self.q_hist):
            q = qq
            if tq <= t:
                break
        return self.pad_frame(q)

    def state_q(self):
        self._feedback_t, q, dq = self.arm.state()
        self.q_hist.append((self.now(), q + self.d))
        return q + self.d, dq  # model-world joint angles (leveling offset), velocities

    def send(self, q_target_virtual, shadow: bool):
        self.arm.command(HOME - self.d if shadow else q_target_virtual - self.d)

    def _phase(self, phase):
        self.phase = phase
        if self.session or (getattr(self.a, "j4_p30_d2", False) and self.a.backend == "real"):
            self.arm.mark(phase)

    def episode(self, max_s: float | None, shadow: bool, wait_s: float, sim=None):
        """Wait for a ball over the paddle, then run the policy until the ball is lost. Returns stats."""
        now = self.now
        t_wait_end = now() + wait_s
        self.flush()
        self.n_meas = 0
        self._phase("wait")
        self.episode_number += 1
        session = self.session
        if self.link_observer is not None:
            self.link_observer.begin()
            self.pad_hist.clear()
            self.link_hist.clear()
            if self.compare_ekf is not None:
                self.compare_ekf = self.new_filter()
        if session:
            self.ready_since = now()
            self.recent.clear()
            self.last_meas = self.last_wrist = -1e9
            self.pad_prev = None
            self.pad_hist.clear()
            self.q_hist.clear()
            if self.wr is not None:
                self.wr.poll()
            hint = "影子模式保持工作位，不主动击球" if shadow else "请一次送一球"
            print(f"[READY] 第 {session.number} 球，工作位已稳定。{hint}，按 q 结束。", flush=True)
        self.ekf = self.new_filter()
        # ---- wait: hold home until the ball is seen in play: over the face (not beside it), tracked steadily
        t_low = None
        while True:
            if session and session.poll():
                return None
            if now() > t_wait_end:
                if not session:
                    return None
                print(f"[READY] 仍在等第 {session.number} 球，已接纳 {self.n_meas} 个观测，"
                      "未满足启动条件。电机仍使能，按 q 结束。", flush=True)
                t_wait_end = now() + wait_s
            qv, _ = self.state_q()
            pad = self.paddle_now(qv, now())
            est = self.sense(now(), pad, qv)
            self.send(HOME, True)
            self.arm.tick()
            if session and session.poll():
                return None
            # 4 detections in the last 0.25 s: at 45 fps a dropped ball is on the paddle ~0.25 s after it is first
            # seen; waiting for 8 started the policy too late (first hit missed) or never
            if est is not None and len(self.recent) >= 4 and now() - self.last_meas < 0.1:
                p, v = est
                rel = p - pad.center
                falling = falling_start(rel, v, getattr(self.a, "drop_vxy_max", None))
                low = (-0.005 < rel[2] < 0.05 and np.linalg.norm(rel[:2]) < 0.06
                       and float(np.linalg.norm(v - pad.velocity)) < 0.3)
                t_low = (t_low or now()) if low else None
                if falling or (t_low is not None and now() - t_low > 0.25):
                    break
        self._phase("run")
        if session:
            action = "影子模式仅计算动作，机械臂保持工作位" if shadow else "开始主动颠球"
            print(f"[RUN] 第 {session.number} 球，{action}。按 q 结束。", flush=True)
        # ---- run
        qv, _ = self.state_q()
        self.ema.reset(qv)
        t0 = now()
        self.log_vision(t0, {}, "run_start")
        hits, apex, prev_vz, top = 0, [], None, -1e9
        reason = "time"
        while max_s is None or now() - t0 < max_s:
            if session and session.poll():
                reason = "operator q"
                break
            qv, dq = self.state_q()
            pad = self.paddle_now(qv, now())
            t_sense = now()
            est = self.sense(t_sense, pad, qv)
            if est is None or now() - self.last_meas > 0.3:
                reason = "ball lost (camera)"
                break
            p, v = est
            if sim is not None and self.log_err is not None:  # debug: estimate vs truth (and optionally use the truth)
                p_true, v_true = sim.d.qpos[sim.bq:sim.bq + 3].copy(), sim.d.qvel[sim.bv:sim.bv + 3].copy()
                h_true = float((p_true - pad.center) @ pad.normal) - spec.BOUNCE.BALL_RADIUS
                self.log_err.append((now(), h_true, *(p - p_true), *(v - v_true), v_true[2]))
                if self.a.sim_truth_ball:
                    p, v = p_true, v_true
            rel = p - pad.center
            if rel[2] < -0.05:
                reason = "ball below the paddle"
                break
            if np.linalg.norm(p[:2] - self.model.paddle(HOME)[0][:2]) > 0.25:
                reason = "ball out of reach"
                break
            obs = self.observation(qv, dq, p, v)
            raw = self.policy(obs)
            target = self.ema(raw)
            self.send(target, shadow)
            if self.policy_log is not None:
                self.policy_log.emit(
                    "policy", episode=self.episode_number, shadow=shadow, t_sense=t_sense,
                    last_meas=self.last_meas, obs=obs.copy(), raw=raw.copy(), target_rad=target.copy(),
                    ball_m=p.copy(), ball_m_s=v.copy(), paddle_center_m=pad.center.copy(),
                    paddle_normal=pad.normal.copy(), paddle_velocity_m_s=pad.velocity.copy())
            # stats: impacts (vz flips up near the paddle), apex heights above the face
            top = max(top, rel[2])
            if prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 and rel[2] < 0.06:
                hits += 1
            if prev_vz is not None and prev_vz > 0 >= v[2] and rel[2] > 0.03:
                apex.append(rel[2] - spec.BOUNCE.BALL_RADIUS)
            prev_vz = v[2]
            if self.log is not None:
                self.log.writerow([f"{now():.4f}", int(shadow), *np.round(qv, 4), *np.round(target, 4),
                                   *np.round(p, 4), *np.round(v, 3), *np.round(raw, 3)])
            self.arm.tick()
        dur = now() - t0
        self.log_vision(t0 + dur, {}, reason)
        # back to home smoothly (EMA from the last target)
        q_from = self.arm._target.copy()
        self._phase("home")
        if session:
            recovery = "保持工作位" if shadow else "返回工作位"
            print(f"[RECOVER] {end_label(reason)}，{recovery}。按 q 结束。", flush=True)
        for i in range(1, 51):
            if session:
                session.poll()  # finish this return, never start another ball after q
            u = i / 50
            self.arm.command(q_from + (HOME - self.d - q_from) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5))
            self.arm.tick()
            if session:
                # No policy while recovering. Drain packets without extrapolating a lost ball.
                self.flush()
            else:
                qv, _ = self.state_q()
                self.sense(now(), self.paddle_now(qv, now()), qv)
        return {"seconds": dur, "hits": hits, "apex_mean": float(np.mean(apex)) if apex else 0.0,
                "apex_std": float(np.std(apex)) if apex else 0.0, "reason": reason}


    def relay(self, total_s: float, shadow: bool, sim=None) -> dict:
        """Catch -> center -> launch -> bounce -> (ball back on the paddle) -> catch ... for total_s seconds.

        wait     paddle held truly level; the wrist camera has not seen a ball yet
        balance  the wrist-camera ball-on-plate controller (real/balance_ball.py, the one that already catches a
                 dropped ball and settles it) brings the ball to the face center
        bounce   ball centered and still for 0.6 s -> the bounce policy takes over from that resting state (= the
                 training's "ball put on the paddle" start); it ends when the ball comes back to rest on the face
                 (the policy did not launch / stopped), or is lost -> balance again (if the wrist sees the ball)
        shadow: the bounce policy only computes; the arm keeps balancing (balance and wait are real motion)."""
        from rebot_lab.balance import BalanceGains, BallPlateController

        now = self.now
        q_level = self.level_pose()
        Jp = bb.tilt_jacobian(self.model.ik, q_level)
        a = self.a
        # i_max 0.25 (balance_ball: 0.17 = 2.5 deg with ki 1.5): a ball that came to rest in the texture of the printed
        # face needs ~2.5-6 deg to roll out of it (observed: stuck 2.3 cm off-center at 1.8 deg for 48 s)
        gains = BalanceGains(kp=4.0, kd=3.5, ki=1.5, i_max=0.25, max_tilt=np.radians(8.0), act_delay=0.04)
        ctrl = BallPlateController(gains, sigma_meas=0.006, q_acc=0.3)
        self.flush()
        if self.wr is not None:
            self.wr.poll()
        self.ekf = self.new_filter()
        state, t_state, t_still = "wait", now(), None
        from collections import deque

        wrist_hist: deque = deque(maxlen=60)  # (time, raw wrist offset): the hand-over test
        blend = None  # (q_from, t0): smooth hand-over to the balance pose after a bounce
        stats = {"launches": 0, "hits": 0, "bounce_s": 0.0, "longest_s": 0.0, "catches": 0, "ends": []}
        hits_now, prev_vz, t_rest = 0, None, None
        t_end = now() + total_s
        last_print = 0.0
        print("请将球放到拍面上或松手落球。机械臂先平衡球，球回到中心后进入颠球阶段。", flush=True)
        while now() < t_end:
            qv, dq = self.state_q()
            pad = self.paddle_now(qv, now())
            self.phase = state
            est = self.sense(now(), pad, qv)
            for t, e in self.wrist_new:
                ctrl.measure(t, e)
                wrist_hist.append((t, np.asarray(e, float)))
            wrist_seen = now() - self.last_wrist < 0.15
            if state == "wait":
                if wrist_seen:
                    state, t_state, t_still = "balance", now(), None
                    ctrl.reset(keep_integral=True)
                    stats["catches"] += 1
                    print(f"[{now() - t_end + total_s:6.1f} s] 检测到拍面上的球，开始平衡", flush=True)
            elif state == "balance":
                if now() - self.last_wrist > 0.5:
                    state, t_state = "wait", now()
                    print(f"[{now() - t_end + total_s:6.1f} s] 球已丢失，重新等球", flush=True)
                else:
                    # hand over a ball RESTING within 3 cm of the center (the policy was trained to launch a resting ball
                    # anywhere within +-4 cm). "Resting" from the RAW wrist positions (spread < 6 mm over 0.5 s): the
                    # filter's velocity is fooled when the ball sticks in the face texture (it expects the tilt to
                    # move it: showed 4.8 cm/s for a ball that did not move at all), and a resting ball is often not
                    # closer than ~2 cm (it settles where the texture holds it)
                    recent_w = [e for t_, e in wrist_hist if self.last_wrist - t_ < 0.5]
                    still = False
                    if len(recent_w) >= 8:
                        E = np.array(recent_w)
                        mean_e = E.mean(0)
                        still = float(np.linalg.norm(mean_e)) < 0.03 and float(np.max(np.linalg.norm(E - mean_e, axis=1))) < 0.006
                    if still and now() - t_state > 1.0:
                        state, t_state = "bounce", now()
                        self.ema.reset(qv)
                        hits_now, prev_vz, t_rest = 0, None, None
                        stats["launches"] += 1
                        print(f"[{now() - t_end + total_s:6.1f} s] 球已回到中心，开始计算颠球动作", flush=True)
            if state in ("wait", "balance"):
                delta = ctrl.command(now()) if state == "balance" else ctrl.idle(now())
                st = ctrl.state
                # the face as the joints really hold it (FK of the measured angles + d; level_pose made this ~0 at
                # level: the COMMANDED level pose itself is not level in the model, it pre-compensates the sag)
                tilt_meas = bb.paddle_tilt(self.model.ik, qv)
                if self.relay_log is not None:
                    we = self.wrist_new[-1][1] if self.wrist_new else (np.nan, np.nan)
                    self.relay_log.writerow([f"{now():.4f}", state, f"{we[0]:.4f}", f"{we[1]:.4f}",
                                             *(["", "", "", ""] if st is None else
                                               [f"{st[0][0]:.4f}", f"{st[0][1]:.4f}", f"{st[1][0]:.4f}", f"{st[1][1]:.4f}"]),
                                             f"{ctrl.integ[0]:.4f}", f"{ctrl.integ[1]:.4f}",
                                             f"{np.degrees(delta[0]):.3f}", f"{np.degrees(delta[1]):.3f}",
                                             f"{np.degrees(tilt_meas[0]):.3f}", f"{np.degrees(tilt_meas[1]):.3f}"])
                if now() - last_print > 1.0:
                    last_print = now()
                    if state == "balance" and st is not None:
                        rw = [e for t_, e in wrist_hist if self.last_wrist - t_ < 0.5]
                        raw = (np.mean(rw, 0), np.max(np.linalg.norm(np.array(rw) - np.mean(rw, 0), axis=1))) if rw else None
                        raw_s = "" if raw is None else (f"原始位置 ({100 * raw[0][0]:+5.1f}, {100 * raw[0][1]:+5.1f}) cm "
                                                        f"近 0.5 秒最大偏移 {1000 * raw[1]:3.0f} mm，")
                        print(f"   [{now() - t_end + total_s:6.1f} s] 平衡中，{raw_s}滤波位置 ({100 * st[0][0]:+5.1f}, "
                              f"{100 * st[0][1]:+5.1f}) cm {100 * np.linalg.norm(st[1]):4.1f} cm/s，目标倾角 "
                              f"({np.degrees(delta[0]):+4.1f}, {np.degrees(delta[1]):+4.1f})，实测 "
                              f"({np.degrees(tilt_meas[0]):+4.1f}, {np.degrees(tilt_meas[1]):+4.1f})°，腕部相机检出率 "
                              f"{100 * self.wr.n_found / max(self.wr.n_msgs, 1):.0f}%", flush=True)
                    elif state == "wait":
                        print(f"   [{now() - t_end + total_s:6.1f} s] 等待腕部相机检测到拍面上的球",
                              flush=True)
                dqt = np.linalg.solve(Jp, delta)
                q_cmd = q_level.copy()
                q_cmd[J4] += dqt[0]
                q_cmd[J6] += dqt[1]
                if blend is not None:
                    u = min(1.0, (now() - blend[1]) / 0.4)
                    q_cmd = blend[0] + (q_cmd - blend[0]) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)
                    if u >= 1.0:
                        blend = None
                self.arm.command(q_cmd - self.d)
            else:  # bounce
                end = None
                if est is None or now() - self.last_meas > 0.3:
                    end = "ball lost (cameras)"
                else:
                    p, v = est
                    rel = p - pad.center
                    if rel[2] < -0.05:
                        end = "ball below the paddle"
                    elif np.linalg.norm(p[:2] - self.model.paddle(HOME)[0][:2]) > 0.25:
                        end = "ball out of reach"
                    resting = rel[2] < 0.03 and float(np.linalg.norm(v - pad.velocity)) < 0.15
                    t_rest = (t_rest or now()) if resting else None
                    if t_rest is not None and now() - t_rest > 1.0:
                        end = "ball at rest on the face"
                if end is None:
                    obs = self.observation(qv, dq, p, v)
                    target = self.ema(self.policy(obs))
                    if prev_vz is not None and prev_vz < -0.3 and v[2] > 0.3 and rel[2] < 0.06:
                        hits_now += 1
                    prev_vz = v[2]
                    if shadow:  # the arm keeps balancing
                        delta = ctrl.command(now())
                        dqt = np.linalg.solve(Jp, delta)
                        q_cmd = q_level.copy()
                        q_cmd[J4] += dqt[0]
                        q_cmd[J6] += dqt[1]
                        self.arm.command(q_cmd - self.d)
                    else:
                        self.arm.command(target - self.d)
                    if self.log is not None:
                        self.log.writerow([f"{now():.4f}", int(shadow), *np.round(qv, 4), *np.round(target, 4),
                                           *np.round(p, 4), *np.round(v, 3), *np.round(self.policy(obs), 3)])
                else:
                    dur = now() - t_state
                    stats["hits"] += hits_now
                    stats["bounce_s"] += dur
                    stats["longest_s"] = max(stats["longest_s"], dur)
                    stats["ends"].append(end)
                    print(f"[{now() - t_end + total_s:6.1f} s] 颠球阶段持续 {dur:.1f} 秒，估计反弹 {hits_now} 次，{end_label(end)}",
                          flush=True)
                    blend = (self.arm._target + self.d, now())
                    ctrl.reset(keep_integral=True)
                    state, t_state, t_still = ("balance" if wrist_seen else "wait"), now(), None
            self.arm.tick()
        if state == "bounce":
            dur = now() - t_state
            stats["hits"] += hits_now
            stats["bounce_s"] += dur
            stats["longest_s"] = max(stats["longest_s"], dur)
            stats["ends"].append("time")
        return stats


def run_relay(bouncer: Bouncer, a, sim, shadow: bool) -> dict:
    """Real arm: one relay run. MuJoCo: the ball is put back onto the paddle whenever it is gone (like a person)."""
    if sim is None:
        return bouncer.relay(a.relay_s, shadow)
    total = {"launches": 0, "hits": 0, "bounce_s": 0.0, "longest_s": 0.0, "catches": 0, "ends": []}
    rng = sim.relay_rng
    for k in range(a.episodes):
        bouncer.level_pose()
        drop = a.start == "drop" or (a.start == "mix" and rng.random() < 0.5)
        c = sim.d.xpos[sim.pid].copy()
        h = rng.uniform(*a.drop_height) if drop else 0.002
        pos = c + np.r_[rng.uniform(-0.04, 0.04, 2), spec.BOUNCE.BALL_RADIUS + h]
        sim.d.qpos[sim.bq:sim.bq + 7] = [*pos, 1, 0, 0, 0]
        sim.d.qvel[sim.bv:sim.bv + 6] = 0.0
        print(f"\n第 {k + 1} 球，{'从 %.0f cm 高处落下' % (100 * h) if drop else '放在拍面上'}", flush=True)
        st = bouncer.relay(a.max_s, shadow, sim)
        for key in ("launches", "hits", "bounce_s", "catches"):
            total[key] += st[key]
        total["longest_s"] = max(total["longest_s"], st["longest_s"])
        total["ends"] += st["ends"]
        sim.park_ball()
    return total


def run_continuous(bouncer, a, shadow, logs):
    """Every normal end-of-ball returns to the loaded work pose within one enable cycle."""
    session = bouncer.session
    while session.wait_ready(bouncer, HOME):
        if session.number and getattr(a, "single_ball", False):
            # Recovery and settling have finished. Do not arm a second episode.
            bouncer._phase("wait")
            print("[保持] 单球验证结束，电机仍使能，不再接球。按 q 请求回程。", flush=True)
            while not session.poll():
                bouncer.send(HOME, True)
                bouncer.arm.tick()
                bouncer.flush()
            return
        session.number += 1
        result = bouncer.episode(a.max_s, shadow, a.wait_s)
        if result is None:  # operator stopped while waiting
            break
        for stream in logs:
            stream.flush()
        count_label = "估计反弹" if shadow else "估计击球"
        print(f"  第 {session.number} 球持续 {result['seconds']:.2f} s，{count_label} {result['hits']} 次，"
              f"平均顶点 {100 * result['apex_mean']:.1f} cm，{end_label(result['reason'])}。", flush=True)


def main() -> None:
    ap = ZhArgumentParser(description="B601 乒乓球颠球。实机进场前需人工确认。影子模式也会使能电机并移动到工作位。",
                          formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["mujoco", "real"], default="mujoco", help="选择 mujoco 仿真或 real 实机，默认仿真")
    ap.add_argument("--policy", type=Path, required=True, help="策略文件 .npz，或旁边有同名 .npz 的 .onnx。可用 tools/onnx_to_npz.py 转换")
    ap.add_argument("--policy-arm", choices=["rs", "dm"], default="rs",
                    help="训练时使用的机械臂。bounce_dm_v1_it9995 选 dm。实际机型由 REBOT_ARM 指定")
    ap.add_argument("--mode", choices=["run", "shadow", "relay", "relay-shadow"], default="run",
                    help="run 主动颠球，shadow 保持工作位并计算动作。DM 实机这两种模式均使用纯 MIT 加缺失轴按需补查。"
                         "relay 使用腕部相机先平衡再颠球，relay-shadow 只执行平衡动作")
    ap.add_argument("--relay-s", type=float, default=120.0, help="平衡与颠球切换模式的运行时长（秒）")
    ap.add_argument("--wrist-udp-port", type=int, default=9873, help="腕部相机 UDP 端口")
    ap.add_argument("--paddle-state", choices=("encoder", "compare", "observer"), default="encoder",
                    help="DM 颠球 EKF 拍面来源。encoder 沿用编码器 FK，compare 旁路记录 D，observer 用 D 驱动策略观测")
    ap.add_argument("--j4-p30-d2", action="store_true",
                    help="DM 的 run 和 shadow 模式下设置 J4 为 Kp=30、Kd=2，记录进场至退出的反馈")
    ap.add_argument("--j56-p40-d3", action="store_true",
                    help="DM 的 run 和 shadow 模式下保持 J4 为 30/2，设置 J5、J6 为 40/3，自动记录伺服反馈")
    ap.add_argument("--no-wrist", action="store_true", help="不使用腕部相机")
    ap.add_argument("--empty-paddle", action="store_true",
                    help="DM 实机连续 shadow 空拍验证。只进场、保持、按 q 回程，关闭相机输入和击球")
    ap.add_argument("--single-ball", action="store_true",
                    help="DM 实机 --continuous --mode run 只接一球，回工作位后保持使能，按 q 请求回程")
    ap.add_argument("--drop-vxy-max", type=float, metavar="M/S",
                    help="仅在等球时限制下落球的水平速度（m/s），默认不限制。起拍后不再使用")
    length = ap.add_mutually_exclusive_group()
    length.add_argument("--episodes", type=int, default=5, help="固定测试球数，默认 5 球")
    length.add_argument("--continuous", action="store_true",
                        help="实机 run 或 shadow 连续等球，默认不限球数和单球时长，在机械臂终端按 q 正常结束")
    ap.add_argument("--max-s", type=float,
                    help="单球时限（秒）。连续模式默认不限时，固定球数模式默认 30 秒")
    ap.add_argument("--wait-s", type=float, default=60.0, help="实机等球时限（秒）。连续模式下仅控制等球提示间隔")
    ap.add_argument("--max-joint-speed", type=float, default=V.MAX_TARGET_RATE, help="目标关节角速度上限（rad/s），默认与训练一致")
    ap.add_argument("--friction-ff", type=float, default=0.7, help="关节摩擦前馈系数")
    ap.add_argument("--servo", choices=["train", "spline"], default="train",
                    help="train 按训练方式限制 50 Hz 阶跃目标的变化速度，目标速度为零。spline 使用样条插值和速度前馈，动力学与训练时不同")
    ap.add_argument("--spline-delay-ms", type=float, default=25.0, help="样条插值延迟（毫秒）")
    ap.add_argument("--servo-log", action="store_true",
                    help="保存 200 Hz 目标和实测关节角到 *_servo.npz，实机还记录力矩和转子温度。用 tools/servo_report.py 分析")
    ap.add_argument("--cams", choices=["calib", "tracker"], default="calib",
                    help="默认 calib 由 tools/ball_stream.py 使用外参发送基座坐标，从 logs/bounce/camera_to_base.json 读取调平偏移。tracker 为旧版 D435i 跟踪和九点标定")
    ap.add_argument("--recalibrate", action="store_true", help="tracker 模式下重新标定相机到基座的变换和拍面水平")
    ap.add_argument("--level-file", type=Path, default=ROOT / "logs" / "balance" / "level_correction.json",
                    help="仅用于 tracker 模式下的平衡偏移 bias_deg。calib 使用 logs/bounce/camera_to_base.json")
    ap.add_argument("--ekf-restitution", type=float, default=0.82, help="EKF 碰撞恢复系数")
    ap.add_argument("--ekf-gravity", type=float, default=None,
                    help="滤波器中的有效重力加速度（m/s²）。实机默认 9.59，仿真取 --sim-ball-geff")
    ap.add_argument("--meas-sigma-mm", type=float, default=4.0, help="位置测量标准差（毫米）")
    ap.add_argument("--ray-sigma-mm", type=float, default=20.0, help="沿相机视线方向的双目误差（毫米）")
    ap.add_argument("--learn-scale", action="store_true",
                    help="用静置在拍面上的球重新估计双目距离修正系数")
    ap.add_argument("--udp-port", type=int, default=9870, help="接收球坐标的 UDP 端口")
    ap.add_argument("--zero-tol", type=float, default=0.15, help="进入工作位前的关节零位容差（rad）")
    ap.add_argument("--yes", action="store_true", help="仅限 MuJoCo 仿真，跳过交互确认")
    g = ap.add_argument_group("MuJoCo 仿真")
    g.add_argument("--start", choices=["drop", "launch", "mix"], default="mix",
                   help="drop 从指定高度落球，launch 将球放在拍面，mix 以 3 比 1 混合两种方式")
    g.add_argument("--drop-height", type=float, nargs=2, default=(0.15, 0.40), help="落球高度范围（米）")
    g.add_argument("--sim-latency-ms", type=float, default=15.0, help="相机延迟（毫秒）")
    g.add_argument("--sim-cmd-delay-ms", type=float, default=5.0, help="控制指令延迟（毫秒）")
    g.add_argument("--sim-ball-noise-mm", type=float, default=3.0, help="球位置噪声（毫米）")
    g.add_argument("--sim-camera-yaw-deg", type=float, default=-149.0, help="相机偏航角（度）")
    g.add_argument("--sim-zero-error-deg", type=float, default=3.0, help="关节零位误差（度）")
    g.add_argument("--sim-joint-friction", type=float, default=0.3, help="关节摩擦参数")
    g.add_argument("--sim-imu-error-deg", type=float, default=0.0, help="惯性测量单元角度误差（度）")
    g.add_argument("--seed", type=int, default=0, help="随机种子")
    g.add_argument("--viewer", action="store_true", help="显示仿真窗口")
    g.add_argument("--sim-truth-ball", action="store_true", help="调试时将球的仿真真值传给策略")
    g.add_argument("--sim-err-log", type=Path, default=None, help="保存估计值与仿真真值的误差（.npy）")
    g.add_argument("--sim-mount-phantom", action="store_true",
                   help="模拟将支架上的静态点误识别为球")
    g.add_argument("--no-blacklist", action="store_true", help="测试时关闭静态误检点学习和过滤")
    g.add_argument("--sim-ball-damping", type=float, default=90.0,
                   help="球接触阻尼 25、90、140、200 对应恢复系数约 0.89、0.81、0.75、0.68")
    g.add_argument("--sim-drop", type=float, default=0.02, help="相机未检出球的帧所占比例")
    g.add_argument("--sim-stereo-scale", type=float, default=1.0, help="模拟 D435i 双目距离比例误差")
    g.add_argument("--sim-ray-noise-mm", type=float, default=0.0, help="沿相机视线方向的双目噪声（毫米）")
    g.add_argument("--sim-gravity-tilt-deg", type=float, nargs=2, default=(0.0, 0.0), metavar=("TX", "TY"),
                   help="重力向基座 +X、+Y 倾斜的角度（度），模拟底座或桌面倾斜")
    g.add_argument("--sim-ball-geff", type=float, default=9.81,
                   help="仿真球的有效重力加速度（m/s²），实测空气中乒乓球约为 9.59")
    g.add_argument("--sim-level-error-deg", type=float, default=0.0,
                   help="模拟 calib 中 J4 的调平偏差（度）")
    g.add_argument("--sim-cam-pos", type=float, nargs=3, default=None, metavar=("X", "Y", "Z"),
                   help="D435i 在基座坐标系中的位置（米）。默认俯视 0.2 -0.6 0.9，侧视布局为 0.466 -0.565 0.488")
    a = ap.parse_args()
    if a.single_ball and not (a.continuous and a.mode == "run"):
        ap.error("--single-ball 需要 --continuous --mode run")
    if a.drop_vxy_max is not None:
        if not 0 < a.drop_vxy_max < np.inf or a.mode not in ("run", "shadow") or a.empty_paddle:
            ap.error("--drop-vxy-max 需要有球 run 或 shadow 和有限正数")
        print(f"[等球] 下落球水平速度上限 {a.drop_vxy_max:.2f} m/s，仅用于起拍判断。", flush=True)
    if a.empty_paddle and not (a.continuous and a.mode == "shadow" and a.cams == "calib"):
        ap.error("--empty-paddle 只用于 --continuous --mode shadow 和默认的 --cams calib")
    if a.continuous:
        if spec.ARM != "dm" or a.backend != "real" or a.mode not in ("run", "shadow"):
            ap.error("--continuous 需要 REBOT_ARM=dm、--backend real 和 --mode run 或 shadow")
        if not sys.stdin.isatty():
            ap.error("--continuous 需要交互式机械臂终端，以便按 q 结束")
        if not 0 < a.wait_s < np.inf or (a.max_s is not None and not 0 < a.max_s < np.inf):
            ap.error("使用 --continuous 时，--wait-s 和指定的 --max-s 必须是有限正数")
    elif a.max_s is None:
        a.max_s = 30.0
    if a.j56_p40_d3:
        a.j4_p30_d2 = True
    if a.j4_p30_d2:
        if spec.ARM != "dm" or a.mode not in ("run", "shadow"):
            ap.error("--j4-p30-d2 和 --j56-p40-d3 适用于 REBOT_ARM=dm 的 run 和 shadow 模式")
        kp, kd = dm_experiment_gains(j56_p40_d3=a.j56_p40_d3)
        a.servo_log = True
        label = "J4+J5+J6" if a.j56_p40_d3 else "J4"
        print(f"[{label}] MIT Kp={kp.tolist()} Kd={kd.tolist()}，自动记录伺服反馈。", flush=True)
    else:
        kp, kd = spec.MIT_KP.copy(), spec.MIT_KD.copy()
    # DM bounce always uses the same MIT feedback path, independent of gains and ball count.
    monitored = a.backend == "real" and spec.ARM == "dm" and a.mode in ("run", "shadow")
    link_observer = None
    if a.paddle_state != "encoder":
        if not monitored or a.empty_paddle or a.servo != "train" or a.cams != "calib":
            ap.error("D 组需要 DM 实机颠球 run 或 shadow、--servo train 和 --cams calib")
        # Load and warm up before opening a camera socket, motor SDK or serial port.
        link_observer = LinkObserver(kp, kd)
        if a.paddle_state == "compare" and not a.no_wrist:
            ap.error("A/D 同步比较使用同一双目输入，请加 --no-wrist")
        source = "编码器驱动策略，D 组仅旁路记录" if a.paddle_state == "compare" else "D 组驱动策略观测"
        print(f"[EKF] {source}。双惯量参数 {link_observer.digest[:12]}")
    session = None
    entered = False
    if a.ekf_gravity is None:
        a.ekf_gravity = 9.59 if a.backend == "real" else a.sim_ball_geff

    pol_path = a.policy if a.policy.suffix == ".npz" else a.policy.with_suffix(".npz")
    if not pol_path.exists():
        raise SystemExit(f"缺少策略文件 {pol_path}，请先在 Isaac Lab 的 Python 环境中运行 tools/onnx_to_npz.py {a.policy}")
    policy = NumpyMLPPolicy(pol_path)

    def ask(prompt: str) -> bool:
        if a.backend == "mujoco" and a.yes:
            return True
        try:
            if monitored and entered:
                return arm.confirm(prompt)
            return input(f"{prompt} [请输入 yes 确认] ").strip().lower() == "yes"
        except EOFError:
            return False

    sim = None
    if a.backend == "mujoco":
        a.max_joint_speed = a.max_joint_speed
        a.sim_phantom, a.sim_wrist_latency_ms, a.sim_wrist_flip_x = False, 60.0, False
        sim = bb.SimRig(a)
        if a.j4_p30_d2:
            sim.kp = kp.copy()
            sim.set_kd(kd)
        sim.ball_view = 0.6
        if a.sim_mount_phantom:
            sim.mount_phantom = (-0.13, 0.0, 0.03)
        sim.stereo_scale, sim.ray_noise = a.sim_stereo_scale, a.sim_ray_noise_mm / 1000.0
        if a.sim_cam_pos is not None:
            sim.cam_pos = np.array(a.sim_cam_pos, float)
        sim.base_frame_msgs = a.cams == "calib"  # like tools/ball_stream.py: the ball in the base frame, no paddle
        tx, ty = np.radians(a.sim_gravity_tilt_deg)
        gdir = np.array([np.tan(tx), np.tan(ty), -1.0])
        sim.m.opt.gravity[:] = 9.81 * gdir / np.linalg.norm(gdir)
        bid = sim.m.body("ball").id
        # buoyancy + added mass: the ball falls at sim_ball_geff (constant force against gravity on the ball only)
        sim.d.xfrc_applied[bid, :3] = -float(sim.m.body_mass[bid]) * (9.81 - a.sim_ball_geff) * gdir / np.linalg.norm(gdir)
        sim.drop_prob = a.sim_drop
        sim.fric_scale = a.friction_ff
        arm, src, now_fn = sim, sim, (lambda: sim.d.time)
    else:
        from drivers import RealRebotDriver

        if a.cams == "calib":
            d_deg = read_level_deg()
        if monitored:
            os.environ.setdefault("MOTORBRIDGE_LIB", str(ROOT / ".local/dm_pair/libmotor_abi.so"))
            from dm_monitored import MonitoredDM
            arm = MonitoredDM(hw_yaml=str(bb.ARM_ONLY_YAML), max_joint_speed=a.max_joint_speed,
                              kp=kp, kd=kd, supervised_link_stop=True)
            print("[通信] 失联终止颠球，不承诺悬停。反馈恢复并确认 HOME 才可能回程，"
                  "请保持独立防坠、急停就绪。", flush=True)
        else:
            arm = RealRebotDriver(hw_yaml=str(bb.ARM_ONLY_YAML), max_joint_speed=a.max_joint_speed)
        arm.fric_scale = a.friction_ff
        src, now_fn = (None if a.empty_paddle else bb.VisionUDP(a.udp_port)), time.time
        inputs = "空拍，关闭视觉和策略推理" if a.empty_paddle else f"UDP {a.udp_port} | PPO {1/spec.CONTROL_DT:g} Hz"
        print(f"{spec.ARM_NAME} | {pol_path.name} ({a.policy_arm}) | {MODE_LABEL[a.mode]} ({a.mode}) | {inputs} | "
              f"MIT {arm.loop_hz:g} Hz | 目标限速 {a.max_joint_speed:g} rad/s")
    model = Model()
    log_path = ROOT / "logs" / "bounce" / f"bounce_{a.backend}_{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    if a.j4_p30_d2:
        suffix = "_j4p30d2_j56p40d3" if a.j56_p40_d3 else "_j4p30d2"
        log_path = log_path.with_stem(log_path.stem + suffix)
    if a.empty_paddle:
        log_path = log_path.with_stem(log_path.stem + "_empty")
    elif a.single_ball:
        log_path = log_path.with_stem(log_path.stem + "_trial")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if monitored and log_path.exists():
        log_path = log_path.with_stem(f"{log_path.stem}_{time.time_ns()}")
    cleanup = ExitStack()
    # Keep the monitored stop independent of file handles opened later in the session.
    # CSV close can block while flushing buffered samples.
    motor_cleanup = ExitStack()
    flog = cleanup.enter_context(log_path.open("x" if monitored else "w", newline=""))
    log = csv.writer(flog)
    log.writerow(["t", "shadow", *[f"q{i}" for i in range(1, 7)], *[f"target{i}" for i in range(1, 7)],
                  "bx", "by", "bz", "bvx", "bvy", "bvz", *[f"raw{i}" for i in range(1, 7)]])
    clock = getattr(arm, "clock", time.perf_counter)
    servo_marks = {}
    try:
        if sim is not None:
            arm.start()
            cleanup.callback(arm.shutdown)
            if a.j4_p30_d2:
                arm.start_servo_log()
                servo_marks["entry"] = clock()
        else:
            if a.empty_paddle:
                print("[空拍] 全程不送球。确认进场后，机械臂终端按 q 结束并请求回程。", flush=True)
            elif a.single_ball:
                print("[单球] 等 [READY] 后只送一球。回工作位后仍使能，机械臂终端按 q 请求回程。", flush=True)
            elif a.continuous:
                duration = "单球不限时" if a.max_s is None else f"每球最多 {a.max_s:g} 秒"
                recovery = "影子模式保持工作位" if a.mode == "shadow" else "普通丢球后返回工作位"
                print(f"[CONTINUOUS] 不限球数，{duration}，{recovery}。请等 [READY] 再送球。"
                      "进场后在机械臂终端按 q 正常结束，无需回车。", flush=True)
            if monitored:
                # Close this recorder after finish() and the motor trace, never from the servo callback.
                if not a.empty_paddle:
                    policy_log = cleanup.enter_context(Recorder(log_path.parent, log_path.stem + "_policy"))
                if link_observer is not None:
                    paddle_log = cleanup.enter_context(Recorder(log_path.parent, log_path.stem + "_paddle"))
                arm.open_trace(log_path.with_name(log_path.stem + "_live.bin"),
                               policy=str(pol_path), mode=a.mode, servo=a.servo,
                               policy_sha256=hashlib.sha256(pol_path.read_bytes()).hexdigest(),
                               ekf_restitution=a.ekf_restitution, ekf_gravity=a.ekf_gravity,
                               continuous=a.continuous, max_s=a.max_s, empty_paddle=a.empty_paddle,
                               single_ball=a.single_ball, paddle_state=a.paddle_state, drop_vxy_max=a.drop_vxy_max,
                               observer_sha256=link_observer.digest if link_observer else None,
                               level_offset_deg=d_deg.tolist() if a.cams == "calib" else None)
                cleanup.callback(arm.close_trace, log_path.with_name(log_path.stem + "_servo.npz"))
            q0 = arm.prepare()
            if monitored and (a.empty_paddle or a.mode == "run" or a.paddle_state == "compare"):
                # Process-wide counters, one controller per process. Snapshot after finish
                # (including disable confirmation) and before closing the trace.
                cleanup.callback(arm._log_rx_delta, "session_rx", (0,) * 9)
            print(f"起始关节角（只读） {np.round(q0, 4)} rad")
            if np.any(np.abs(q0) > a.zero_tol):
                print(f"关节角偏离零位超过 {a.zero_tol} rad，已取消进场，机械臂未移动。")
                return
        prompt = ("将使能 J1–J6，以 0.3 rad/s 的目标限速进入颠球工作位。退出时若反馈正常，将尝试回程折叠。\n"
                  "请清空工作区，准备好防坠支撑，手放在急停按钮上。确认进场和正常退出时的回程吗？" if sim is None
                  else "是否将仿真机械臂移到颠球工作位？")
        if not ask(prompt):
            print("已取消进场，机械臂未移动。")
            return
        if sim is None:
            if monitored:
                arm.note_entry_confirmation()
                if a.continuous:
                    session = BounceSession(cleanup.enter_context(quit_key()))
                    arm.session = session
                arm.mark("before_enable")
                # Link-fault return has a separate confirmation. Close the log last.
                motor_cleanup.callback(arm.finish, HOME)
            arm.start(zero_tol=a.zero_tol)
            entered = True
            if not monitored:
                cleanup.callback(arm.shutdown)
                cleanup.callback(arm.ramp_to, HOME, max_vel=0.3)
        arm.ramp_to(HOME, max_vel=0.3)
        if monitored:
            arm.mark("setup")
        # calibration moves: smooth playback; the bounce itself: --servo
        bb.apply_servo(arm, False, kd, smooth=True)
        # ---- calibration (camera -> base, leveling)
        bias = np.zeros(2)
        if a.cams == "tracker" and a.backend == "real" and a.level_file.exists():
            bias = np.radians(np.asarray(json.loads(a.level_file.read_text())["bias_deg"], float))
        if a.cams == "calib":
            # The ball arrives in the base frame (tools/ball_stream.py): no second camera transform.
            # d = the joint leveling offset measured earlier (joint space: still
            # valid as long as the motors were not re-zeroed); in MuJoCo the true zero error (+ --sim-level-error-deg)
            if sim is not None:
                d_deg = np.degrees(sim.q_off)
                d_deg[J4] += a.sim_level_error_deg
            cal = {"yaw_deg": 0.0, "t": [0.0, 0.0, 0.0], "level_offset_deg": [float(x) for x in d_deg],
                   "stereo_scale": 1.0, "rms_mm": 0.0, "when": "cams_to_base"}
            if not a.empty_paddle:
                print(f"相机通过 tools/ball_stream.py 提供基座坐标系中的球位置。关节调平偏移（°）"
                      f"{np.round(d_deg, 2).tolist()}", flush=True)
        elif a.backend == "real" and CAL_FILE.exists() and not a.recalibrate:
            cal = json.loads(CAL_FILE.read_text())
            print(f"从 {CAL_FILE.name} 读取相机外参（{cal['when']}，均方根误差 {cal['rms_mm']:.1f} mm）。"
                  "相机或球拍安装位置变化后，请用 --recalibrate 重新标定。")

        else:
            if not ask("标定时球拍将保持水平，在工作位附近移动几厘米，依次到达 9 个点。请保持空拍。确认开始吗？"):
                return
            if sim is not None:
                sim.park_ball()
            else:  # the paddle is empty now: the tracker learns its static round spots (screw holes) as "not a ball"
                bb.tell_tracker({"cmd": "learn_empty", "on": True})
            try:
                cal = calibrate(arm, src, now_fn, model, bias)
            finally:
                if sim is None:
                    bb.tell_tracker({"cmd": "learn_empty", "on": False})
            if cal["rms_mm"] > 15:
                print("标定均方根误差超过 15 mm，未采用本次标定。请检查相机能否清晰识别球拍。")
                return
            if a.backend == "real":
                CAL_FILE.write_text(json.dumps(cal, indent=1))
        bb.apply_servo(arm, a.servo == "spline", kd, smooth=a.servo == "spline")
        arm._player.delay = a.spline_delay_ms / 1000.0
        bouncer = Bouncer(arm, src, now_fn, policy, model, cal, a, log)
        bouncer.link_observer = link_observer
        if link_observer is not None:
            bouncer.paddle_log = paddle_log
        if a.empty_paddle:
            # Use the same leveled shadow target and the existing finish(HOME) cleanup.
            arm.mark("wait")
            baseline = arm._rx_counts()
            print("[保持] 空拍工作位，电机仍使能。保持拍面无球，按 q 请求回程，无需回车。", flush=True)
            try:
                while not session.poll():
                    bouncer.send(HOME, True)
                    arm.tick()
                arm.stop_log["empty_q_mono"] = time.perf_counter()
            finally:
                arm._log_rx_delta("hold_rx", baseline)
            return
        if a.servo_log and not monitored and hasattr(arm, "start_servo_log"):
            arm.log_torque = True
            if not servo_marks:
                arm.start_servo_log()
            servo_marks["setup"] = clock()
        relay = a.mode.startswith("relay")
        if relay:
            flog_relay = cleanup.enter_context(log_path.with_name(log_path.stem + "_relay.csv").open("w", newline=""))
            bouncer.relay_log = csv.writer(flog_relay)
            bouncer.relay_log.writerow(["t", "state", "wrist_ex", "wrist_ey", "kf_ex", "kf_ey", "kf_vx", "kf_vy",
                                        "integ_x", "integ_y", "tilt_x_deg", "tilt_y_deg", "real_tilt_x_deg", "real_tilt_y_deg"])
        if relay or not a.no_wrist:
            if sim is not None:
                bouncer.wr = bb.WristPrimary(sim, None, ref_px=bb.SimRig.SIM_REF)
            elif not a.no_wrist:
                bouncer.wr = bb.WristPrimary(bb.VisionUDP(a.wrist_udp_port), ROOT / "logs" / "camera" / "wrist_face.json")
        if relay and bouncer.wr is None:
            raise SystemExit("平衡转颠球模式需要腕部相机")
        flog_raw = cleanup.enter_context(log_path.with_name(log_path.stem + "_meas.csv").open("w", newline=""))
        bouncer.raw_log = csv.writer(flog_raw)
        bouncer.raw_log.writerow(["t_meas", "t_now", "phase", "x", "y", "z", "what"])
        if monitored:
            bouncer.policy_log = policy_log
            flog_vision = cleanup.enter_context(log_path.with_name(log_path.stem + "_vision.csv").open("w", newline=""))
            bouncer.vision_samples = arm.vision_samples
            bouncer.vision_log = csv.writer(flog_vision)
            bouncer.vision_log.writerow(VISION_COLUMNS)
        print("正在识别静态误检点，请保持拍面无球 3 秒……", flush=True)
        if sim is not None:
            sim.park_ball()
        else:
            bb.tell_tracker({"cmd": "learn_empty", "on": True})
        try:
            bouncer.learn_static(3.0)
        finally:
            if sim is None:
                bb.tell_tracker({"cmd": "learn_empty", "on": False})
        if "stereo_scale" not in cal or a.learn_scale:
            if sim is not None:
                bouncer.on_level = lambda: sim.place_ball(np.array([0.01, -0.01]))
                ok_scale = True
            else:
                ok_scale = ask("标定双目距离系数时，请将球放在拍面中心附近并移开手。确认开始吗？")
            if ok_scale:
                print("正在估计双目距离系数……", flush=True)
                if bouncer.learn_scale(8.0):
                    cal["stereo_scale"] = bouncer.lam
                    if a.backend == "real":
                        CAL_FILE.write_text(json.dumps(cal, indent=1))
                if sim is None:
                    print("  >>> 现在请将球从拍面上取下。", flush=True)
            if sim is not None:
                sim.park_ball()
        shadow = a.mode in ("shadow", "relay-shadow")
        if a.backend == "real":
            what = {
                "shadow": "影子模式下，机械臂保持在工作位，策略仅计算动作，不主动击球。",
                "run": "主动颠球时，机械臂将在训练范围内快速运动。",
                "relay": "机械臂将先平衡球，再切换到主动颠球，期间会快速运动。",
                "relay-shadow": "机械臂会主动平衡球，颠球策略仅计算动作，不主动击球。",
            }[a.mode]
            if not ask(f"{what}确认开始吗？"):
                return
        rng = np.random.default_rng(a.seed)
        if monitored:
            if session:
                bouncer.session = session
                run_continuous(bouncer, a, shadow, (flog, flog_raw, flog_vision))
                return
            arm.mark("wait")
        if servo_marks:
            servo_marks["bounce"] = clock()
        results = []
        if relay:
            if sim is not None:  # MuJoCo: ball put on (or dropped onto) the leveled paddle at random spots, again and again
                sim.relay_rng = rng
            st = run_relay(bouncer, a, sim, shadow)
            print(f"\n共接球 {st['catches']} 次，起球 {st['launches']} 次，估计反弹 {st['hits']} 次，"
                  f"累计颠球 {st['bounce_s']:.1f} 秒（最长 {st['longest_s']:.1f} 秒）。结束原因及次数 "
                  f"{dict((end_label(e), st['ends'].count(e)) for e in set(st['ends']))}")
            return
        for ep in range(a.episodes):
            if sim is not None:
                launch = a.start == "launch" or (a.start == "mix" and rng.random() < 0.25)
                c = sim.d.xpos[sim.pid].copy()
                h = rng.uniform(0.03, 0.05) if launch else rng.uniform(*a.drop_height)
                p = c + np.r_[rng.uniform(-0.03, 0.03, 2), spec.BOUNCE.BALL_RADIUS + h]
                sim.d.qpos[sim.bq:sim.bq + 7] = [*p, 1, 0, 0, 0]
                sim.d.qvel[sim.bv:sim.bv + 6] = 0.0
                print(f"\n第 {ep + 1} 球，{'放在拍面上' if launch else f'从 {100 * h:.0f} cm 高处落下'}。", flush=True)
            else:
                print(f"\n第 {ep + 1} 球，请在拍面中心上方 15–30 cm 处松手，或将球放在拍面上。", flush=True)
            r = bouncer.episode(a.max_s, shadow, a.wait_s if sim is None else 3.0, sim)
            if r is None:
                if sim is not None:
                    print("  未在拍面上方稳定识别到球，本球未启动。")
                    sim.park_ball()
                    continue
                print("  等待超时，未检测到符合条件的球，结束会话。")
                break
            results.append(r)
            count_label = "估计反弹" if shadow else "估计击球"
            print(f"  持续 {r['seconds']:.1f} s，{count_label} {r['hits']} 次，顶点 {100 * r['apex_mean']:.1f} ± "
                  f"{100 * r['apex_std']:.1f} cm，{end_label(r['reason'])}。", flush=True)
            if sim is not None:
                sim.park_ball()
        if results:
            T = np.array([r["seconds"] for r in results])
            H = np.array([r["hits"] for r in results])
            print(f"\n共 {len(results)} 球，{np.mean(T >= a.max_s - 0.05):.0%} 持续满 {a.max_s:.0f} s，"
                  f"平均每球 {T.mean():.1f} s，{count_label} {H.mean():.1f} 次。")
    except PaddleUnavailable as exc:
        # An observer error stops new policy decisions. The existing driver
        # retains ownership of all hardware checks, faults and return handling.
        arm.stop_log["paddle_error"] = str(exc)
        raise SystemExit(f"[EKF] 拍面观测中止，结束本次会话。{exc}") from exc
    except StartupStop:
        pass  # q before the first READY, finish() owns the return
    except KeyboardInterrupt:
        if monitored:
            cleanup.callback(print, "\n收到 Ctrl+C，已停止会话。")
        else:
            print("\n收到 Ctrl+C，正在结束会话。")
    except Exception as exc:
        if monitored:
            arm.fail(exc)
        raise
    finally:
        try:
            motor_cleanup.close()
            if sim is not None and a.sim_err_log is not None and "bouncer" in locals() and bouncer.log_err:
                np.save(a.sim_err_log, np.array(bouncer.log_err))
            if a.servo_log and locals().get("servo_marks") and hasattr(arm, "save_servo_log"):
                servo_marks["end"] = clock()
                servo_path = log_path.with_name(log_path.stem + "_servo.npz")
                arm.save_servo_log(servo_path, servo_marks)
                print(f"伺服日志 {servo_path}  （分析命令 python3 tools/servo_report.py {servo_path.relative_to(ROOT)}）")
            print("颠球日志", log_path)
        finally:
            cleanup.close()


if __name__ == "__main__":
    main()
