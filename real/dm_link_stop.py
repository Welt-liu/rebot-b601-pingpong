"""Single-owner, operator-confirmed return after a DM bounce feedback outage.

The original driver stays faulted. No enable, control-loop restart, ball
processing, or recovery attempt after a failure of this procedure.
"""
import os
import select
import sys
import termios
import time

import numpy as np

from drivers import KD_MAX, close_readonly, spec


def _confirm(word, prompt):
    """Do not reuse the original entry confirmation or buffered terminal input."""
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        return False
    fd = sys.stdin.fileno()
    termios.tcflush(fd, termios.TCIFLUSH)
    print(prompt, flush=True)
    deadline = time.perf_counter() + 10
    answer = b""
    while time.perf_counter() < deadline:
        if not select.select([fd], [], [], max(0., deadline-time.perf_counter()))[0]:
            return False
        c = os.read(fd, 1)
        if c in (b"\n", b"\r"):
            return answer == word and time.perf_counter() < deadline
        if not c or not word.startswith(answer+c):
            return False
        answer += c
    return False


def confirm_home():
    return _confirm(b"HOME", "[FAULT] 六轴已重新反馈，仍使能。仅在独立防坠正常、运动及回程路径清空、"
                    "手在急停旁时，10 秒内输入 HOME 回车确认慢速回程。其他输入取消。")


def confirm_supported():
    return _confirm(b"OFF", "[FAULT] 指令已折叠，角度有残差，仍可能带力。仅在确认实际已折叠、"
                    "独立支撑已承托时，10 秒内输入 OFF 回车请求失能。其他输入取消。")


class FaultReturn:
    """A one-shot, foreground-only path. The SDK worker has already exited."""

    def __init__(self, arm, max_age, interval):
        self.arm = arm
        self.reader, self.bus = arm.reader, arm._bus
        self.max_age, self.interval = max_age, interval
        self.period = 1. / arm.loop_hz
        self.last_q = arm._q.copy()
        self.target = arm.link_last_sent.copy()
        self.last_counts = None
        self.last = None

    def accept(self, sample, sent=None):
        a = self.arm
        a._check_trace()
        states, ages = self.reader.validate(sample, self.max_age, enabled=True)
        q = spec.JOINT_SIGN*np.array([s.pos for s in states])
        v = spec.JOINT_SIGN*np.array([s.vel for s in states])
        now = time.perf_counter()
        if self.last is not None and now-self.last >= self.interval:
            raise RuntimeError("回程检查周期超时")
        self.last = now
        self.expires = sample.age_at - ages + self.max_age
        if now >= min(self.expires) or np.any(abs(q-self.last_q) > .25):
            raise RuntimeError("反馈过期或位置不连续")
        a._validate_start(q, zero_tol=None)
        if (np.any(q < a.joint_limits[:, 0]-.01) or np.any(q > a.joint_limits[:, 1]+.01)
                or not np.isfinite(v).all() or np.any(abs(v) > a.max_joint_speed)):
            raise RuntimeError("关节位置或速度不可信")
        self.last_q, self.v = q, v
        if sent is None:
            a._record(states, ages, phase='fault')
        else:
            a._record(states, ages, phase=a.phase, sent=sent, goal=sent,
                      vel=np.zeros(6), tau=np.zeros(6))

    def verify_still(self):
        # Require distinct complete query responses. Do not credit a single
        # late MIT reply or a cached status as proof of recovery.
        anchor = None
        start = time.perf_counter()
        self.last = None
        while True:
            tick = time.perf_counter()
            before = tuple(self.reader.serial_snapshot())
            if self.last_counts is not None and self.last_counts != before:
                raise RuntimeError("核验期间收到额外数据")
            sample = self.reader.refresh(self.bus, self.max_age, enabled=True)
            counts = tuple(self.reader.serial_snapshot())
            if tuple(b-a for a, b in zip(before, counts)) != (96, 0, 0, 1, 1, 1, 1, 1, 1):
                raise RuntimeError("核验帧数异常")
            self.last_counts = counts
            self.accept(sample)
            if anchor is None:
                anchor = self.last_q.copy()
            if (np.max(abs(self.last_q-anchor)) > np.deg2rad(.2)
                    or np.max(abs(self.v)) > np.deg2rad(3)):
                raise RuntimeError("关节未停稳")
            if self.last-start >= .2:
                return
            time.sleep(max(0., tick+self.period-time.perf_counter()))

    def send(self, target):
        a = self.arm
        a._check_trace()
        tick = time.perf_counter()
        if not np.isfinite(target).all() or not np.allclose(a._clamp(target), target, rtol=0, atol=1e-9):
            raise RuntimeError("回程目标越界")
        # Training window is not the motor effort rating. Check unclipped MIT demand.
        kd = np.minimum(a.kd, KD_MAX)
        demand = a.kp*(target-self.last_q) - kd*self.v
        if not np.isfinite(demand).all() or np.any(abs(demand) > spec.EFFORT_LIMIT):
            raise RuntimeError("回程名义力矩超过模型参考值")
        before = tuple(self.reader.serial_snapshot())
        if before != self.last_counts:
            raise RuntimeError("回程前有额外数据")
        deadline = self.last + self.interval
        until = min(deadline, min(self.expires))
        since, queries = [], {}
        for i, name in enumerate(spec.JOINT_NAMES):
            now = time.perf_counter()
            if now >= until:
                raise RuntimeError("回程发令期限已到")
            since.append(now)
            a.robot._motor_map[name].send_mit(float(spec.JOINT_SIGN[i]*target[i]), 0.,
                                               float(a.kp[i]), float(kd[i]), 0.)
            a.mit_calls_returned += 1
        try:
            sample, counts = self.reader.wait_mit(
                self.bus, since, self.max_age, deadline, stopping=lambda: False,
                tick=tick, before=before, expires=self.expires, queries=queries)
        finally:
            for i in queries:
                a.mit_queries_by_axis[i] += 1
        if np.any(sample.age_at-sample[1] >= self.expires):
            raise RuntimeError("回程收到迟到反馈")
        self.last_counts = counts
        self.accept(sample, target)
        a.mit_rounds_complete += 1
        a.mit_queries_recovered += len(queries)
        time.sleep(max(0., tick+self.period-time.perf_counter()))

    def ramp(self, end, phase):
        # Same minimum-jerk curve and speed cap as BaseDriver.ramp_to.
        self.arm.mark(phase)
        delta = end-self.target
        speed = min(.3, self.arm.max_joint_speed)
        steps = int(np.ceil(max(.5, 1.875*max(abs(delta))/speed)/self.period))
        for i in range(1, steps+1):
            s = i/steps
            self.send(self.target + delta*(10*s**3 - 15*s**4 + 6*s**5))
        for _ in range(round(.5/self.period)):
            self.send(end)
        self.target = end.copy()

    def safe_home(self, home):
        a = self.arm
        self.verify_still()
        if not confirm_home():
            raise RuntimeError("未取得本次故障回程确认")
        a.stop_log['fault_home_confirm_mono'] = time.perf_counter()
        q = self.last_q.copy()
        self.verify_still()
        if np.max(abs(q-self.last_q)) > np.deg2rad(.2):
            raise RuntimeError("确认期间姿态改变")
        if np.max(abs(self.target-self.last_q)) > .15:
            raise RuntimeError("最后一次整批目标与当前反馈差距过大")
        a.stop_log['safe_home'] = 'confirmed_fault_return'
        if a.phase != 'entry':
            self.ramp(home, 'exit_home')
        self.ramp(spec.REST_JOINT_POS, 'fold')
        self.verify_still()
        offset = np.max(abs(self.last_q-spec.REST_JOINT_POS))
        a.stop_log['fold_q_rad'] = self.last_q.tolist()
        if offset >= .01:
            # my_test uses .01 rad for automatic release. Ten historical DM
            # folds ended at .0105-.0177 rad. Never auto-release in that band.
            if offset > .02 or not confirm_supported():
                raise RuntimeError("尚未确认六轴折叠及承托到位")
            a.stop_log['supported_off_mono'] = time.perf_counter()
            q = self.last_q.copy()
            self.verify_still()
            if (np.max(abs(q-self.last_q)) > np.deg2rad(.2)
                    or np.max(abs(self.last_q-spec.REST_JOINT_POS)) > .02):
                raise RuntimeError("确认承托期间姿态改变")
        a.stop_log['safe_home'] = 'fault_return_verified'


def stop_on_link_loss(a, home, max_age, interval):
    """The foreground already requested worker shutdown. Never join or retry here."""
    log = a.stop_log
    log.update(safe_home='link_stop', disable_requested=False)
    joined = False
    try:
        if not a.stopping or a.robot.control_loop_active or a._round_lock.locked():
            raise RuntimeError("原控制线程未退出，禁止接管总线")
        joined = True
        print(f"[FAULT] {a.fault}。已终止颠球，未主动失能，仍可能带力或下落。"
              "如有异常运动立即使用独立急停。", flush=True)
        if (home is None or a.phase in ('exit_home', 'fold', 'before_enable', 'after_enable')
                or 'entry_and_return_yes_mono' not in log or a.smooth or a.vel_ff
                or a.link_batch_pending or a.link_last_sent is None
                or not a.mit_rounds_complete or a.link_transport_error):
            raise RuntimeError("当前状态不允许故障回程")
        FaultReturn(a, max_age, interval).safe_home(home)
        a.mark('disable')
        log.update(disable_requested=True, disable_call_mono=time.perf_counter())
        a._bus.disable_all()
        log['disable_return_mono'] = time.perf_counter()
        states, ages = a.reader.refresh(a._bus, max_age, enabled=False)
        a._record(states, ages, phase="disable")
        a.disabled_confirmed = True
        print("[STOP] 故障回程后已确认六轴失能。原故障保留，本场结束。", flush=True)
    except (Exception, KeyboardInterrupt) as exc:
        log['link_stop_error'] = str(exc) or type(exc).__name__
        if log['disable_requested']:
            a.disabled_confirmed = False
        elif log['safe_home'] == 'confirmed_fault_return':
            log['safe_home'] = 'fault_return_interrupted'
        status = "失能未确认" if log['disable_requested'] else "程序未发失能"
        print(f"[FAULT] {log['link_stop_error']}。{status}，电机状态未知。"
              "请立即按现场独立急停与防坠流程处置，勿靠近或重启。", flush=True)
    finally:
        if joined:
            close_readonly(a.robot)
