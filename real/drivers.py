"""Two interchangeable "robot drivers" with the same interface:

  RealRebotDriver  - the real arm through Seeed's reBotArm_control_py SDK (MIT mode): B601-RS (RobStride, SocketCAN)
                     or, with REBOT_ARM=dm, B601-DM (Damiao, USB-CAN serial bridge; joint angles sign-flipped here so
                     everything above the driver uses the same joint convention, spec.JOINT_SIGN)
  MujocoDriver     - the official RS MuJoCo model (B601-DM: the bounce URDF), actuated exactly like a MIT-mode motor

Every real-robot script (deploy, sysid) runs on both. Always run a script with `--backend mujoco`
first: if it misbehaves there, it will misbehave on the arm.

Interface
    prepare() -> q          real arm only, read six angles and close the bus before asking for consent
    start()                 connect, enable, hold the current pose
    state() -> (t, q, dq)   latest joint angles (rad) and finite-difference velocities (rad/s)
    command(q_target)       new joint position target (clamped to limits, rate limited)
    tick()                  wait for the next 50 Hz control period
    ramp_to(q, max_vel)     smooth minimum-jerk move (blocking)
    start_recording() / stop_recording() -> rows (t, sent_target x6, q x6) at the inner-loop rate
    shutdown()              go to the folded rest pose, disable motors, disconnect
"""

from __future__ import annotations

import importlib.util
import sys
import threading
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))

from rebot_lab import spec  # noqa: E402
from rebot_lab.policy_io import FiniteDiffVelocity  # noqa: E402


# Joint friction identified on the real arm (tools/servo_report.py data): MIT torque needed beyond kp/kd
# tracking = Fc tanh(v / 0.03) + Fv v. Without compensation the joints stick until the position error
# builds up enough spring torque, then slip (j3/j4: ~0.2 deg steps at ~3 Hz; j1: stuck ~0.3 s at each
# direction reversal).
FRICTION_C = spec.JOINT_FRICTION_C  # Nm (Coulomb)
FRICTION_V = spec.JOINT_FRICTION_V  # Nm s/rad (viscous, beyond the kd feed-forward)
FRICTION_V_EPS = 0.03  # rad/s: smooth sign change (no torque jump at a reversal)
FRICTION_MAX = 1.0  # Nm per joint: safety cap


def friction_ff(v_des: np.ndarray, scale: float) -> np.ndarray:
    """Friction compensation torque for the DESIRED joint velocity (MIT tau feed-forward)."""
    if scale <= 0.0:
        return np.zeros(len(FRICTION_C))
    v = np.asarray(v_des, float)
    tau = scale * (FRICTION_C * np.tanh(v / FRICTION_V_EPS) + FRICTION_V * v)
    return np.clip(tau, -FRICTION_MAX, FRICTION_MAX)


def _ramp_velocity(sent: np.ndarray, goal: np.ndarray, max_speed: float) -> np.ndarray:
    """Velocity of a linear ramp from the current setpoint to the new goal over one control period (capped)."""
    return np.clip((goal - sent) / spec.CONTROL_DT, -max_speed, max_speed)


def _ramp_step(sent: np.ndarray, goal: np.ndarray, v: np.ndarray, dt: float):
    """Advance the setpoint along the ramp; returns (new setpoint, feed-forward velocity)."""
    rem = goal - sent
    step = v * dt
    done = (np.abs(step) >= np.abs(rem)) | (np.sign(step) != np.sign(rem))
    new = np.where(done, goal, sent + step)
    return new, np.where(done, 0.0, v)


class SplinePlayer:
    """Smooth playback of 50 Hz joint targets on the 200 Hz motor loop.

    Straight ramps make the velocity jump every 20 ms (and stop when a command is a few ms late); with MIT kd = 10
    on the big joints that is a torque step and the arm jerks. Instead the targets form a C1 curve (non-uniform
    Catmull-Rom), played back `delay` behind real time. A late command continues the curve at its last velocity
    for a moment. The velocity feed-forward is the curve's derivative."""

    def __init__(self, n: int, delay: float = 0.03, max_speed: float = 1.5):
        from collections import deque

        self.buf: deque = deque(maxlen=8)
        self.delay, self.vmax = delay, max_speed
        self.n = n

    def push(self, t: float, q: np.ndarray) -> None:
        q = np.asarray(q, float).copy()
        if self.buf and t - self.buf[-1][0] > 0.1:
            # first command after a pause: start the curve from rest at the last point (not a long, slow segment)
            self.buf.append((t - 0.02, self.buf[-1][1].copy()))
        if self.buf and t <= self.buf[-1][0] + 1e-4:
            self.buf[-1] = (self.buf[-1][0], q)  # same instant: replace
        else:
            self.buf.append((t, q))

    def sample(self, t_now: float):
        b = list(self.buf)
        if not b:
            return None, np.zeros(self.n)
        tp = t_now - self.delay
        if len(b) == 1 or tp <= b[0][0]:
            return b[0][1].copy(), np.zeros(self.n)
        if tp >= b[-1][0]:  # late command: continue with the last velocity for up to 40 ms, decaying
            (t1, q1), (t2, q2) = b[-2], b[-1]
            v = (q2 - q1) / max(t2 - t1, 1e-3)
            tau = min(tp - t2, 0.04)
            decay = max(0.0, 1.0 - tau / 0.04)
            return q2 + v * tau * (0.5 + 0.5 * decay), v * decay
        i = max(k for k in range(len(b) - 1) if b[k][0] <= tp)
        (t1, q1), (t2, q2) = b[i], b[i + 1]
        t0, q0 = b[i - 1] if i > 0 else (t1, q1)
        t3, q3 = b[i + 2] if i + 2 < len(b) else (t2, q2)
        m1 = (q2 - q0) / max(t2 - t0, 1e-3)
        m2 = (q3 - q1) / max(t3 - t1, 1e-3)
        h = max(t2 - t1, 1e-3)
        s = (tp - t1) / h
        h00, h10, h01, h11 = 2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2
        q = h00 * q1 + h10 * h * m1 + h01 * q2 + h11 * h * m2
        d00, d10, d01, d11 = 6 * s**2 - 6 * s, 3 * s**2 - 4 * s + 1, -6 * s**2 + 6 * s, 3 * s**2 - 2 * s
        v = (d00 * q1 + d10 * h * m1 + d01 * q2 + d11 * h * m2) / h
        return q, np.clip(v, -self.vmax, self.vmax)


class BaseDriver:
    def __init__(self, joint_limits: np.ndarray, max_joint_speed: float):
        self.joint_limits = np.asarray(joint_limits, dtype=float)
        self.max_joint_speed = float(max_joint_speed)
        self._next_tick: float | None = None
        self.overruns = 0

    # to implement
    def start(self) -> None: ...
    def state(self) -> tuple[float, np.ndarray, np.ndarray]: ...
    def command(self, q_target: np.ndarray) -> None: ...
    def tick(self) -> None: ...
    def start_recording(self) -> None: ...
    def stop_recording(self) -> list[tuple]: ...
    def shutdown(self) -> None: ...

    # shared
    def _clamp(self, q: np.ndarray) -> np.ndarray:
        return np.clip(np.asarray(q, dtype=float), self.joint_limits[:, 0], self.joint_limits[:, 1])

    def ramp_to(self, q_goal: np.ndarray, max_vel: float = 0.4) -> None:
        """Minimum-jerk move from the last commanded pose to q_goal; peak joint speed = max_vel.

        Starts from the commanded pose, not the measured one: under gravity the arm sags a few degrees,
        and starting there would jump the setpoint at the start of every move."""
        q0 = getattr(self, "_target", None)
        if q0 is None:
            _, q0, _ = self.state()
        q0 = np.asarray(q0, float).copy()
        q_goal = self._clamp(q_goal)
        dq = q_goal - q0
        duration = max(0.5, 1.875 * float(np.max(np.abs(dq))) / max_vel)
        n = int(np.ceil(duration / spec.CONTROL_DT))
        for i in range(1, n + 1):
            s = i / n
            self.command(q0 + dq * (10 * s**3 - 15 * s**4 + 6 * s**5))
            self.tick()
        for _ in range(int(0.5 / spec.CONTROL_DT)):  # let it settle
            self.command(q_goal)
            self.tick()


# Real robot
KD_MAX = 5.0 if spec.ARM == "dm" else np.inf  # Damiao MIT frames carry kd in 0..5


def _load_sdk_rebotarm_class(sdk_root: Path):
    """Load RebotArm from the SDK *file* instead of the package.

    `import reBotArm_control_py` also imports its kinematics/dynamics modules, which need Pinocchio.
    The actuator module itself only needs motorbridge + numpy + pyyaml, so we load just that file.
    """
    path = sdk_root / "reBotArm_control_py" / "actuator" / "rebotarm.py"
    mod_spec = importlib.util.spec_from_file_location("_rebotarm_sdk_actuator", path)
    module = importlib.util.module_from_spec(mod_spec)
    sys.modules[mod_spec.name] = module  # dataclasses need the module registered
    mod_spec.loader.exec_module(module)
    return module.RebotArm


def read_motor_angles(r, tries: int = 5) -> tuple[np.ndarray, list[str]]:
    """Every arm motor's angle (rad, this project's joint convention), read without enabling or moving anything.
    RobStride: a parameter read (mechPos). Damiao: a feedback request. A motor that does not answer gives nan and an
    entry in the second list: without feedback the SDK falls back to 0.0 rad, which looks exactly like the zero pose."""
    vendor = {jc.name: jc.vendor for jc in r._all_joints}
    q, bad = [], []
    for name in spec.JOINT_NAMES:
        m = r._motor_map[name]
        try:
            if vendor[name] == "robstride":
                q.append(float(m.robstride_get_param_f32(0x7019)))
                continue
            st = None
            for _ in range(tries):
                m.request_feedback()
                time.sleep(0.005)
                r._ctrl_map[vendor[name]].poll_feedback_once()
                st = m.get_state()
                if st is not None:
                    break
            if st is None:
                raise RuntimeError("no feedback")
            q.append(float(st.pos))
        except Exception as e:  # noqa: BLE001
            bad.append(f"{name} ({str(e)[:60]})")
            q.append(np.nan)
    return spec.JOINT_SIGN * np.array(q), bad


def close_readonly(r) -> None:
    """Release the SDK connection without issuing shutdown or disable commands."""
    # MotorBridge motor handles also own the serial port. Dropping the Python
    # dict or closing only the controller leaves the next connect() with EBUSY.
    # ExitStack runs in reverse: close buses, free all motors, free controllers.
    with ExitStack() as cleanup:
        for ctrl in r._ctrl_map.values():
            cleanup.callback(ctrl.close)
        for motor in r._motor_map.values():
            cleanup.callback(motor.close)
        for ctrl in r._ctrl_map.values():
            cleanup.callback(ctrl.close_bus)
        r._motor_map.clear()
        r._ctrl_map.clear()
        r._connected = False


BUS_HINT = {
    "rs": "Check the motor power / e-stop / CAN cable; if the bus is stuck ('No buffer space'): sudo ip link set can0 "
          "down, then up again.",
    "dm": "Check the motor power / e-stop / CAN cable and the USB-CAN adapter (the channel in "
          "real/config/rebotarm_dm_arm_only.yaml, /dev/ttyACM0 by default: is it there and readable?).",
}[spec.ARM]


class RealRebotDriver(BaseDriver):
    """MIT mode: the motor itself runs tau = kp*(q_des - q) + kd*(0 - dq) at a high rate, which is what
    the ImplicitActuator in Isaac Lab simulates. Only q_des is streamed, from a background thread."""

    def __init__(
        self,
        hw_yaml: str = str(spec.HW_YAML),
        sdk_root: Path = spec.SDK_ROOT,
        kp: np.ndarray = spec.MIT_KP,
        kd: np.ndarray = spec.MIT_KD,
        joint_limits: np.ndarray = spec.URDF_JOINT_LIMITS,
        max_joint_speed: float = spec.REACH.MAX_JOINT_SPEED,
        loop_hz: float = 200.0,
    ):
        super().__init__(joint_limits, max_joint_speed)
        RebotArm = _load_sdk_rebotarm_class(Path(sdk_root))
        self.robot = RebotArm(hw_yaml)
        # enable_all affects every motor registered with the controller.
        joints = self.robot._all_joints
        if (self.robot.has_gripper or tuple(j.name for j in joints) != spec.JOINT_NAMES
                or any(j.motor_id == 7 for j in joints)):
            raise ValueError("Use the arm-only hardware config with J1-J6 and no gripper")
        self.kp = np.asarray(kp, dtype=float)
        self.kd = np.asarray(kd, dtype=float)
        self.loop_hz = float(loop_hz)
        self._lock = threading.Lock()
        self._target: np.ndarray | None = None
        self._sent: np.ndarray | None = None
        self._q: np.ndarray | None = None
        self._dq = np.zeros(spec.NUM_JOINTS)
        self._t = 0.0
        self._vel = FiniteDiffVelocity(spec.NUM_JOINTS)
        self._rows: list[tuple] | None = None
        self.glitches = 0
        self._started = False
        # Velocity feed-forward: each new target is reached by a linear ramp over one control period and the ramp's
        # velocity is sent with it (MIT: tau = kp (q_d - q) + kd (dq_d - dq)). With dq_d = 0 the kd term
        # brakes every motion: with the SDK gains (kd / kp ~ 0.1 s on the wrist) the joint lags ~0.1 s.
        self.vel_ff = False
        self._v = np.zeros(spec.NUM_JOINTS)
        # Spline playback of the 50 Hz targets (see SplinePlayer), on by default. Without it each move reaches
        # the new target within one 5 ms loop step and then stands still for 15 ms (visible 50 Hz stepping).
        self.smooth = True
        self.cmd_log: list | None = None  # (time, target) of every command() while recording
        self.log_torque = False  # servo log rows also carry each motor's torque (Nm) and rotor temperature (C)
        self.fric_scale = 0.0  # friction compensation (x the identified FRICTION_C / FRICTION_V); set by the scripts
        self._player = SplinePlayer(spec.NUM_JOINTS, max_speed=max_joint_speed)

    def check_motors(self, *, zero_tol: float | None = None) -> np.ndarray:
        """Read every arm motor's position (no motion). Raises if ANY motor does not answer:
        without feedback the SDK falls back to 0.0 rad, which looks exactly like the zero pose (unsafe)."""
        q, bad = read_motor_angles(self.robot)
        if bad:
            raise RuntimeError("motor(s) not answering: " + "; ".join(bad) + ". " + BUS_HINT)
        return self._validate_start(q, zero_tol)

    def _validate_start(self, q, zero_tol):
        if q.shape != (spec.NUM_JOINTS,) or not np.isfinite(q).all():
            raise RuntimeError("Invalid joint feedback, expected six finite angles")
        lo, hi = spec.URDF_JOINT_LIMITS[:, 0] - 0.2, spec.URDF_JOINT_LIMITS[:, 1] + 0.2
        if np.any(q < lo) or np.any(q > hi):
            raise RuntimeError(f"Measured angles {q.round(3)} outside the {spec.ARM_NAME} startup limits")
        if zero_tol is not None:
            if not np.isfinite(zero_tol) or zero_tol < 0:
                raise ValueError("Invalid zero tolerance")
            if np.any(np.abs(q) > zero_tol):
                raise RuntimeError(f"Arm outside zero pose before enable ({zero_tol} rad), q = {q.round(3)}")
        return q

    def prepare(self) -> np.ndarray:
        """Read the current pose without changing mode or enabling the arm."""
        if self._started:
            raise RuntimeError("Arm already started")
        try:
            self.robot.connect()
            return self.check_motors()
        finally:
            close_readonly(self.robot)

    def start(self, *, zero_tol: float | None = None) -> None:
        """After operator approval, recheck the pose and start holding it."""
        if self._started:
            raise RuntimeError("Arm already started")
        r = self.robot
        enabling = False
        try:
            r.connect()
            self.check_motors(zero_tol=zero_tol)
            if not r.arm.mode_mit():
                raise RuntimeError("Could not verify MIT mode on all six joints")
            # Mode selection takes time. Use explicit feedback again, since
            # SDK get_positions() can substitute zero for missing feedback.
            q0 = self.check_motors(zero_tol=zero_tol)
            print(f"[driver] 已连接 {spec.ARM_NAME}，初始关节角 q0 = {q0.round(3)} rad")
            self._target = q0.copy()
            self._sent = q0.copy()
            self._q = q0.copy()
            self._t = time.perf_counter()
            self._vel.update(q0, self._t)
            enabling = True
            self._enable_motors()
            r.start_control_loop(self._loop, rate=self.loop_hz)
            self._next_tick = time.perf_counter()
            self._started = True
        except BaseException:
            if enabling:
                self._stop_and_disconnect()
            else:
                close_readonly(r)
            raise

    def _enable_motors(self):
        self.robot.enable_all()

    def _sample_target(self, dt: float):
        """Common target interpolation and rate limiting for the real drivers."""
        with self._lock:
            goal = self._target.copy()
            v = self._v.copy()
        zeros = np.zeros(spec.NUM_JOINTS)
        if self.smooth:
            with self._lock:
                qd, vd = self._player.sample(time.perf_counter())
            if qd is None:
                qd, vd = goal, zeros
            step = self.max_joint_speed * dt  # safety: never faster than the cap, whatever the curve says
            self._sent = self._sent + np.clip(self._clamp(qd) - self._sent, -step, step)
            vel = vd
        elif self.vel_ff:
            self._sent, vel = _ramp_step(self._sent, goal, v, dt)
        else:
            step = self.max_joint_speed * dt
            self._sent = self._sent + np.clip(goal - self._sent, -step, step)
            vel = zeros
        return goal, vel, friction_ff(vel, self.fric_scale)

    def _loop(self, r, dt: float) -> None:  # SDK background thread
        _, vel, tau = self._sample_target(dt)
        S = spec.JOINT_SIGN  # this project's joint convention -> the motors' (B601-DM: every joint flipped)
        r.arm.send_mit(S * self._sent, vel=S * vel, kp=self.kp, kd=np.minimum(self.kd, KD_MAX), tau=S * tau)
        q = S * np.asarray(r.arm.get_positions(), dtype=float)[: spec.NUM_JOINTS]
        t = time.perf_counter()
        if np.any(np.abs(q - self._q) > 0.25):  # > 0.25 rad in one loop = bad reading, not motion
            self.glitches += 1
            q = self._q
        dq = self._vel.update(q, t)
        if self._rows is not None and self.log_torque:  # the motors' own feedback (MIT reply), already cached: no CAN
            tq, tr = [], []
            for name, sgn in zip(spec.JOINT_NAMES, S):
                st = r._motor_map[name].get_state()
                tq.append(sgn * st.torq if st is not None else np.nan)
                tr.append(st.t_rotor if st is not None else np.nan)
        with self._lock:
            self._q, self._dq, self._t = q, dq, t
            if self._rows is not None:
                # (t, sent q x6, measured q x6) [+ motor torque x6, rotor temperature x6 with log_torque]
                self._rows.append((t, *self._sent, *q, *tq, *tr) if self.log_torque else (t, *self._sent, *q))

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        with self._lock:
            return self._t, self._q.copy(), self._dq.copy()

    def command(self, q_target: np.ndarray) -> None:
        with self._lock:
            self._target = self._clamp(q_target)
            self._v = _ramp_velocity(self._sent, self._target, self.max_joint_speed)
            self._player.push(time.perf_counter(), self._target)
            if self.cmd_log is not None:
                self.cmd_log.append((time.perf_counter(), *self._target))

    def tick(self) -> None:
        self._next_tick += spec.CONTROL_DT
        delay = self._next_tick - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            self.overruns += 1
            if delay < -spec.CONTROL_DT:
                self._next_tick = time.perf_counter()

    def start_recording(self) -> None:
        with self._lock:
            self._rows = []

    def stop_recording(self) -> list[tuple]:
        with self._lock:
            rows, self._rows = self._rows or [], None
        return rows

    def start_servo_log(self) -> None:
        """Record every 200 Hz loop step (time, sent q, measured q) and every command, for tools/servo_report.py."""
        with self._lock:
            self._rows, self.cmd_log = [], []

    def save_servo_log(self, path, marks: dict | None = None) -> None:
        with self._lock:
            rows, cmds = self._rows or [], self.cmd_log or []
            self._rows, self.cmd_log = None, None
        np.savez_compressed(path, loop=np.array(rows), cmd=np.array(cmds),
                            marks=np.array(sorted((marks or {}).items(), key=lambda kv: kv[1]), dtype=object),
                            kp=self.kp, kd=self.kd, fric_scale=self.fric_scale)

    def _stop_and_disconnect(self) -> None:
        self._started = False
        with ExitStack() as cleanup:
            cleanup.callback(self.robot.disconnect)
            cleanup.callback(self.robot.disable_all)
            self.robot.stop_control_loop()

    def shutdown(self) -> None:
        if not self._started:
            return
        try:
            print("[driver] 正在返回折叠姿态……")
            self.ramp_to(spec.REST_JOINT_POS, max_vel=0.3)
        finally:
            self._stop_and_disconnect()
            print(f"[driver] 已请求失能。控制循环延迟 {self.overruns} 次，反馈异常 {self.glitches} 次。")


# MuJoCo stand-in
class MujocoDriver(BaseDriver):
    """Official RS MuJoCo model driven like a MIT motor: tau = kp*(q_des - q) - kd*dq, clipped at the
    motor peak torque. kd is applied as joint damping so MuJoCo integrates it implicitly (stable)."""

    def __init__(
        self,
        xml: Path = spec.MUJOCO_XML,
        kp: np.ndarray = spec.MIT_KP,
        kd: np.ndarray = spec.MIT_KD,
        joint_limits: np.ndarray = spec.URDF_JOINT_LIMITS,
        max_joint_speed: float = spec.REACH.MAX_JOINT_SPEED,
        physics_dt: float = 0.001,
        loop_hz: float = 200.0,
        realtime: bool = False,
        viewer: bool = False,
        q_init: np.ndarray = spec.REST_JOINT_POS,
    ):
        super().__init__(joint_limits, max_joint_speed)
        import mujoco
        import mujoco.viewer

        self.mj = mujoco
        if xml is None:  # B601-DM: no official MuJoCo model here -> the arm of the bounce scene (training URDF + paddle)
            sys.path.insert(0, str(ROOT / "tools"))
            from mujoco_bounce_scene import build_model

            self.m = build_model(with_ball=False)
            for n, lim in zip(spec.JOINT_NAMES, spec.URDF_JOINT_LIMITS):  # the URDF has only the policy's window
                self.m.jnt_range[self.m.joint(n).id] = lim
            self.m.dof_damping[:] = 0.0  # build_model added the MIT kd; it is added again below
            self.model_name = spec.BOUNCE_URDF.name
        else:
            self.m = mujoco.MjModel.from_xml_path(str(xml))
            self.model_name = Path(xml).name
        self.m.opt.timestep = physics_dt
        # The official rs_arm.xml lets base_link and link1 collide: MuJoCo only skips parent-child contacts when
        # the parent is not welded to the world, and base_link is. Those contacts lock joint 1 completely.
        # A dry run of arm motions needs no contacts at all, so switch contact handling off.
        self.m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
        self.d = mujoco.MjData(self.m)
        self.kp = np.asarray(kp, dtype=float)
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in spec.JOINT_NAMES])
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in spec.JOINT_NAMES])
        self.act = np.array([self.m.actuator(f"{n}_motor").id for n in spec.JOINT_NAMES])
        self.m.dof_damping[self.vadr] += np.asarray(kd, dtype=float)
        self.m.dof_armature[self.vadr] = spec.ARMATURE
        # gripper motor (joint7) just holds still
        self._grip = None
        try:
            self._grip = (self.m.joint("joint7").qposadr[0], self.m.joint("joint7").dofadr[0], self.m.actuator("joint7_motor").id)
        except Exception:  # model without the gripper motor
            pass
        self.d.qpos[self.qadr] = q_init
        mujoco.mj_forward(self.m, self.d)

        self.loop_dt = 1.0 / loop_hz
        self.substeps = max(1, int(round(self.loop_dt / physics_dt)))
        self.realtime = realtime
        self.viewer = mujoco.viewer.launch_passive(self.m, self.d) if viewer else None
        self._target = self.d.qpos[self.qadr].copy()
        self._sent = self._target.copy()
        self._vel = FiniteDiffVelocity(spec.NUM_JOINTS)
        self._q = self._target.copy()
        self._dq = np.zeros(spec.NUM_JOINTS)
        self._rows: list[tuple] | None = None
        self._wall = time.perf_counter()

    def start(self) -> None:
        self._vel.update(self._q, self.d.time)
        print(f"[mujoco] 仿真模型 {self.model_name}，初始关节角 q0 = {np.round(self._q, 3)} rad")

    def _inner_loop(self) -> None:  # one "SDK loop" period
        step = self.max_joint_speed * self.loop_dt
        self._sent = self._sent + np.clip(self._target - self._sent, -step, step)
        for _ in range(self.substeps):
            q = self.d.qpos[self.qadr]
            tau = np.clip(self.kp * (self._sent - q), -spec.EFFORT_LIMIT, spec.EFFORT_LIMIT)
            self.d.ctrl[self.act] = tau
            if self._grip is not None:
                qa, va, aid = self._grip
                self.d.ctrl[aid] = -2000.0 * self.d.qpos[qa] - 50.0 * self.d.qvel[va]
            self.mj.mj_step(self.m, self.d)
        self._q = self.d.qpos[self.qadr].copy()
        self._dq = self._vel.update(self._q, self.d.time)
        if self._rows is not None:
            self._rows.append((self.d.time, *self._sent, *self._q))

    def state(self) -> tuple[float, np.ndarray, np.ndarray]:
        return self.d.time, self._q.copy(), self._dq.copy()

    def command(self, q_target: np.ndarray) -> None:
        self._target = self._clamp(q_target)

    def tick(self) -> None:
        n = int(round(spec.CONTROL_DT / self.loop_dt))
        for _ in range(n):
            self._inner_loop()
        if self.viewer is not None:
            self.viewer.sync()
        if self.realtime or self.viewer is not None:
            self._wall += spec.CONTROL_DT
            delay = self._wall - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                self._wall = time.perf_counter()

    def start_recording(self) -> None:
        self._rows = []

    def stop_recording(self) -> list[tuple]:
        rows, self._rows = self._rows or [], None
        return rows

    def shutdown(self) -> None:
        self.ramp_to(spec.REST_JOINT_POS, max_vel=0.3)
        if self.viewer is not None:
            self.viewer.close()


def make_driver(args) -> BaseDriver:
    """Build a driver from the common command line options (see add_driver_args)."""
    if args.backend == "real":
        return RealRebotDriver(hw_yaml=args.hw_config, loop_hz=args.loop_hz, max_joint_speed=args.max_joint_speed)
    return MujocoDriver(
        realtime=args.realtime, viewer=args.viewer, loop_hz=args.loop_hz, max_joint_speed=args.max_joint_speed
    )


def add_driver_args(parser) -> None:
    g = parser.add_argument_group("robot")
    g.add_argument("--backend", choices=["mujoco", "real"], default="mujoco",
                   help="mujoco = dry run on the official MuJoCo model (default), real = the arm")
    g.add_argument("--hw-config", default=str(spec.HW_YAML),
                   help="SDK hardware yaml (default: the arm-only copy, the gripper motor is never connected)")
    g.add_argument("--loop-hz", type=float, default=200.0, help="rate of the MIT command/feedback loop")
    g.add_argument("--max-joint-speed", type=float, default=spec.REACH.MAX_JOINT_SPEED,
                   help="safety cap on how fast the commanded target may move (rad/s)")
    g.add_argument("--viewer", action="store_true", help="mujoco: open the viewer (runs in real time)")
    g.add_argument("--realtime", action="store_true", help="mujoco: run at wall-clock speed")
