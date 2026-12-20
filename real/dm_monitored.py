"""DM bounce driver. Six MIT commands per cycle, one bus owner and one trace writer."""
import os
import select
import sys
import threading
import time
from collections import deque
from contextlib import ExitStack

import numpy as np

from dm_feedback import DMFeedback, FeedbackFault, FeedbackLoss, LinkIntegrityFault, MissingDMState
from dm_link_stop import stop_on_link_loss
from dm_telemetry import COLUMNS, LiveTrace, PHASES, ROW
from drivers import KD_MAX, RealRebotDriver, spec

# Each motor's deadline starts at SDK decode. A longer host watchdog never
# extends it. Keep the original watchdog for probes, older replays and fault return.
MAX_AGE_S = .020
LOOP_TIMEOUT_S = .025
SUPERVISED_LOOP_TIMEOUT_S = .045
NAN6 = (float("nan"),) * 6


def _fault_message(detail):
    """Explain common SDK diagnostics on the console without changing raw trace values."""
    raw = str(detail)
    for marker, message in (
        ("stale DM feedback", "关节反馈超时"),
        ("servo callback overdue", "伺服回调超时"),
        ("servo loop stopped or overdue", "伺服循环已停止或超时"),
        ("servo interval", "伺服周期间隔过长"),
        ("feedback jump", "关节角反馈突跳"),
        ("missing DM status", "未收到关节状态"),
        ("status 0x", "电机状态与预期不符"),
        ("telemetry unavailable", "伺服日志记录异常"),
        ("operator terminal closed", "操作终端已关闭"),
    ):
        if marker in raw:
            return f"{message}（{raw}）"
    return raw


def require_age_abi(*, pairs=False):
    from motorbridge import __version__, abi_version
    from motorbridge.abi import get_abi

    lib = get_abi().lib
    if __version__ != "0.5.0" or abi_version() != "0.5.0" or not hasattr(lib, "rebot_dm_state_age"):
        raise RuntimeError("DM 颠球需要带 rebot_dm_state_age 的 MotorBridge 0.5.0。"
                           "请检查本次命令的 MOTORBRIDGE_LIB。尚未打开串口。")
    if pairs and not all(hasattr(lib, name) for name in ("rebot_dm_serial_counts", "rebot_dm_frame_pair_v2")):
        raise RuntimeError("补查需项目内的 .local/dm_pair/libmotor_abi.so。"
                           "请核对 MOTORBRIDGE_LIB，缺库时运行 bash tools/build_dm_pair.sh。尚未打开串口。")
    return str(lib._name)


class MonitoredDM(RealRebotDriver):
    def __init__(self, *, supervised_link_stop=False, **kwargs):
        if spec.ARM != "dm":
            raise ValueError("DM bounce requires REBOT_ARM=dm")
        self.abi_path = require_age_abi(pairs=True)
        super().__init__(**kwargs)
        self.trace = None
        self.phase = "initial"
        self.fault = None
        self.disabled_confirmed = None
        self.stop_log = {"safe_home": "not_requested"}
        self.mit_calls_returned = 0
        self.mit_rounds_complete = 0
        self.mit_queries_by_axis = [0] * 6
        self.mit_queries_recovered = 0
        self._last_rx = None
        self._round_lock = threading.Lock()
        self._fault_lock = threading.Lock()
        self.marks = {}
        self.cmd_log = []
        self._vision_q = deque(maxlen=64)  # recent validated snapshots, no extra bus reads
        self.supervised_link_stop = supervised_link_stop
        self.link_loss = False
        self.link_transport_error = False
        self.link_batch_pending = False
        self.link_last_sent = None
        self.stopping = False
        self.session = None

    @property
    def loop_timeout_s(self):
        return SUPERVISED_LOOP_TIMEOUT_S if self.supervised_link_stop else LOOP_TIMEOUT_S

    def open_trace(self, path, **metadata):
        # The SDK reads this setting when it opens a bus. It is not measured wire timing.
        tx_gap = os.environ.get("MOTORBRIDGE_TX_GAP_US")
        self.trace = LiveTrace(path, dict(metadata, abi=self.abi_path, kp=self.kp.tolist(), kd=self.kd.tolist(),
                                         tx_gap_us_env=tx_gap, servo_feedback="mit_demand", frame_pair_version=2,
                                         mit_per_cycle=6, queries_per_cycle=0, max_queries_per_missing_axis=1,
                                         loop_hz=self.loop_hz, max_target_rate=self.max_joint_speed,
                                         max_age_s=MAX_AGE_S, loop_timeout_s=self.loop_timeout_s,
                                         supervised_link_stop=self.supervised_link_stop,
                                         fault_return_loop_timeout_s=LOOP_TIMEOUT_S if self.supervised_link_stop else None,
                                         fric_scale=self.fric_scale, joint_sign=spec.JOINT_SIGN.tolist()))
        print("[MIT] 每轮 6 条 MIT，缺反馈的轴仅补查一次，原期限内核对双帧。", flush=True)
        print(f"[TRACE] 全程六轴记录 {path}，每轴反馈时限 {MAX_AGE_S*1000:g} ms，"
              f"伺服周期超时 {self.loop_timeout_s*1000:g} ms。"
              f" MOTORBRIDGE_TX_GAP_US={tx_gap if tx_gap else '未设置，SDK 默认'}", flush=True)
        if self.supervised_link_stop:
            print(f"[超时] 停止运动发令，重新核验六轴。仅在提示后输入 HOME 才尝试慢速回程，"
                  f"故障回程周期时限 {LOOP_TIMEOUT_S*1000:g} ms。", flush=True)

    def mark(self, phase):
        if phase == self.phase:
            return
        self.phase = phase
        name, i = phase, 1
        while name in self.marks:
            i += 1
            name = f"{phase}_{i}"
        self.marks[name] = time.perf_counter()

    def fail(self, reason):
        # The SDK worker and foreground watchdog can trip on the same round.
        with self._fault_lock:
            if isinstance(reason, LinkIntegrityFault) or type(reason).__module__ == "motorbridge.errors":
                self.link_transport_error = True
            if self.fault:
                return
            self.stop_log["fault_mono"] = time.perf_counter()
            self.link_loss = isinstance(reason, (FeedbackLoss, MissingDMState)) or self.link_transport_error
            self.fault = f"{self.phase} / {str(reason) or type(reason).__name__}"
            if self.trace is not None:
                if isinstance(reason, FeedbackFault) and reason.sample is not None:
                    self._record(*reason.sample, phase="fault")
                else:
                    self.trace.push("fault", (time.perf_counter(), *([np.nan] * 66)), NAN6)

    @property
    def _bus(self):
        return self.robot._ctrl_map["damiao"]

    def _record(self, states, ages, *, phase, sent=NAN6, goal=NAN6, vel=NAN6, tau=NAN6):
        now = time.perf_counter()
        sign = spec.JOINT_SIGN
        encoder = np.array([s.pos for s in states])
        q = sign * encoder
        torque = sign * np.array([s.torq for s in states])
        motor_vel = sign * np.array([s.vel for s in states])
        rotor = [s.t_rotor for s in states]
        mos = [s.t_mos for s in states]
        status = [s.status_code for s in states]
        self.trace.push(phase, (now, *sent, *q, *torque, *rotor, *goal, *vel, *tau,
                                *motor_vel, *mos, *status, *encoder), ages)
        return now, q

    def check_motors(self, *, zero_tol=None):
        # prepare() closes the read-only connection. Bind only the current SDK handles.
        try:
            self.reader = DMFeedback(self.robot)
            states, ages = self.reader.refresh(self._bus, MAX_AGE_S, enabled=False)
            _, q = self._record(states, ages, phase=self.phase)
            q = self._validate_start(q, zero_tol)
        except Exception as exc:
            self.fail(exc)
            raise
        if self.session:
            self.session.check_startup()
        return q

    def _check_trace(self):
        if self.trace.error or self.trace.dropped:
            raise RuntimeError(f"telemetry unavailable: {self.trace.error}, dropped={self.trace.dropped}")

    def _enable_motors(self):
        try:
            # Single DM controller. Match JointGroup.enable's 50 ms settling
            # interval, but sample feedback during it, before any MIT target.
            self._check_trace()
            self._bus.enable_all()
            self.mark("after_enable")
            settled = time.perf_counter() + .05
            while True:
                sample = self.reader.refresh(self._bus, MAX_AGE_S, enabled=True)
                self._t, q = self._record(*sample, phase=self.phase)
                self._check_jump(q, sample)
                if self._t >= settled:
                    self._last_rx = tuple(self.reader.serial_snapshot())
                    break
                time.sleep(min(1. / self.loop_hz, settled - self._t))
            self.mark("entry")
        except BaseException as exc:
            if isinstance(exc, OSError):
                self.link_transport_error = True
            self.fail(exc)
            raise

    def _check_jump(self, q, sample):
        jump = np.abs(q - self._q)
        if np.any(jump > .25):
            self.glitches += 1
            raise FeedbackFault(f"J{1 + jump.argmax()} feedback jump {jump.max():.3f} rad", sample)

    def _rx_counts(self):
        # Optional diagnostics must not prevent the disable request or its confirmation.
        try:
            return self.reader.serial_snapshot()
        except Exception as exc:
            self.stop_log["counter_error"] = str(exc) or type(exc).__name__
            return None

    def _log_rx_delta(self, key, before):
        """Host serial diagnostics only. Never request another status on a fault."""
        if before is None:
            return
        after = self._rx_counts()
        if after is not None:
            rx, invalid, errors, *parsed = [b - a for a, b in zip(before, after)]
            self.stop_log[key] = dict(rx_bytes=rx, bad_candidates=invalid,
                                      read_errors=errors, parsed_j1_j6=parsed)

    def _loop(self, r, dt):
        # This callback must never join itself. The foreground owns shutdown.
        with self._round_lock:
            self._mit_round(r, dt)

    def _mit_round(self, r, dt):
        if self.fault or self.stopping:
            return
        since, baseline, returned = [], None, 0
        queries = {}
        try:
            tick = time.perf_counter()
            deadline = self._t + self.loop_timeout_s
            if tick >= deadline:
                raise FeedbackLoss("servo callback overdue", None)
            self._check_trace()
            phase = self.phase
            goal, vel, tau = self._sample_target(dt)
            checked = time.perf_counter()
            sample = self.reader.check(MAX_AGE_S)
            # snapshot ages already include the six-axis read. Reconstruct
            # the original decode times using that exact clock, not the start
            # of check() nor a later clock after validation. Unstamped legacy
            # readers retain the conservative pre-read bound.
            age_at = getattr(sample, "age_at", checked)
            expires = age_at - np.asarray(sample[1]) + MAX_AGE_S
            send_until = min(float(expires.min()), deadline)
            self._check_jump(spec.JOINT_SIGN * np.array([s.pos for s in sample[0]]), sample)
            if self.fault or self.stopping:
                return
            # Same order and MIT arguments as JointGroup.send_mit. Propagate CallError.
            sign = spec.JOINT_SIGN
            baseline = tuple(self.reader.serial_snapshot())
            if self._last_rx is not None and baseline != self._last_rx:
                raise LinkIntegrityFault("轮间出现迟到帧或额外串口数据，不发下一轮 MIT", sample)
            for i, name in enumerate(spec.JOINT_NAMES):
                if self.fault or self.stopping:
                    return
                now = time.perf_counter()
                if now >= send_until:
                    fault = LinkIntegrityFault if i else FeedbackLoss
                    raise fault(f"J{i+1} 发送前已超过本轮反馈或伺服期限",
                                (sample[0], sample[1] + (now - age_at)))
                self.link_batch_pending = True
                since.append(now)
                r._motor_map[name].send_mit(float(sign[i]*self._sent[i]), float(sign[i]*vel[i]),
                                            float(self.kp[i]), float(min(self.kd[i], KD_MAX)),
                                            float(sign[i]*tau[i]))
                returned += 1
                self.mit_calls_returned += 1
            if self.fault or self.stopping:
                return
            # _sample_target can advance _sent before a single write. Only a
            # complete target may be considered at the later operator handoff.
            if self.supervised_link_stop:
                self.link_last_sent = self._sent.copy()
            self.link_batch_pending = False
            result = self.reader.wait_mit(self._bus, since, MAX_AGE_S, deadline,
                                          stopping=lambda: self.stopping or self.fault, tick=tick,
                                          before=baseline, expires=expires, queries=queries)
            if result is None or self.fault or self.stopping:
                return
            sample, self._last_rx = result
            states, ages = sample
            # A late decode may overwrite the stale entry while poll() is blocked.
            now = time.perf_counter()
            decoded = getattr(sample, "age_at", now) - ages
            late = decoded >= expires
            if np.any(late):
                raise FeedbackLoss(f"J{1+np.argmax(late)} 新反馈到达时上一帧已过期", sample)
            if now >= deadline:
                raise FeedbackLoss(f"servo interval {(now-self._t)*1000:.1f} ms", sample)
            ages = now - decoded
            if np.any(ages >= MAX_AGE_S):
                raise FeedbackLoss("stale DM feedback during MIT verification", (states, ages))
            t, q = self._record(states, ages, phase=phase, sent=self._sent, goal=goal, vel=vel, tau=tau)
            self._check_jump(q, (states, ages))
            dq = self._vel.update(q, t)
            with self._lock:
                if self.fault or self.stopping:
                    return
                publish = time.perf_counter()
                if publish >= deadline:
                    raise FeedbackLoss(f"servo interval {(publish-self._t)*1000:.1f} ms", (states, publish-decoded))
                if publish >= decoded.min() + MAX_AGE_S:
                    raise FeedbackLoss("stale DM feedback before publish", (states, publish-decoded))
                self._q, self._dq, self._t = q, dq, t
                self._vision_q.append((t, q))
            self.mit_rounds_complete += 1
            self.mit_queries_recovered += len(queries)
        except Exception as exc:
            # Only transport exceptions in the servo callback count as serial loss.
            if isinstance(exc, OSError) or type(exc).__module__ == "motorbridge.errors":
                self.link_transport_error = True
                self.link_loss = True
            self.fail(exc)
            if since:
                self.stop_log.update(mit_call_mono=since, mit_fault_calls_returned=returned)
                self.stop_log["mit_query_mono"] = {f"J{i+1}": t for i, t in queries.items()}
                self.stop_log["mit_fault_cmd"] = dict(q_rad=self._sent.tolist(), dq_rad_s=vel.tolist(),
                                                       feedforward_Nm=tau.tolist())
                self._log_rx_delta("mit_fault_rx", baseline)
        finally:
            for i in queries:
                self.mit_queries_by_axis[i] += 1

    def vision_samples(self):
        """Expose the same monotonic feedback times as live.bin in the camera's wall clock."""
        with self._lock:
            samples = tuple(self._vision_q)
        offset = self.trace.meta["started"] - self.trace.meta["monotonic"]
        return [(t + offset, q) for t, q in samples]

    def check(self):
        if not self.fault and self._started:
            if not self.robot.control_loop_active or time.perf_counter() >= self._t + self.loop_timeout_s:
                detail = " during MIT" if self._round_lock.locked() else ""
                self.fail(FeedbackLoss("servo loop stopped or overdue" + detail, None))
        if self.fault:
            self.stop_log.setdefault("foreground_fault_mono", time.perf_counter())
            raise RuntimeError(f"DM 反馈监测中止，{self.fault}")

    def command(self, target):
        self.check()
        if self.session and self.phase in ("entry", "setup", "confirm"):
            self.session.check_startup()
        super().command(target)

    def state(self):
        self.check()
        return super().state()

    def tick(self):
        self.check()
        super().tick()
        self.check()

    def confirm(self, prompt):
        """Check the servo even while waiting on the operator's second prompt."""
        self.mark("confirm")
        if self.session:
            self.session.check_startup()
            return self.session.confirm(prompt, self.check)
        print(f"{prompt} [请输入 yes 确认] ", end="", flush=True)
        while True:
            self.check()
            if select.select([sys.stdin], [], [], .01)[0]:
                line = sys.stdin.readline()
                self.check()
                return line.strip().lower() == "yes"

    def _stop_worker(self):
        self.stop_log["loop_stop_call_mono"] = time.perf_counter()
        try:
            self.robot.stop_control_loop()
        finally:
            self.stop_log["loop_stop_end_mono"] = time.perf_counter()

    def _stop_and_disconnect(self, home=None):
        self._started = False
        self.stopping = True
        if self.supervised_link_stop:
            # Decide only AFTER join. The final callback can still report a
            # timeout. SDK disconnect() itself sends disable commands.
            try:
                self._stop_worker()
                if self.robot.control_loop_active or self._round_lock.locked():
                    raise RuntimeError("伺服线程未退出")
            except (Exception, KeyboardInterrupt) as exc:
                self.fail(LinkIntegrityFault(f"停止伺服线程失败 {exc!r}", None))
                stop_on_link_loss(self, None, MAX_AGE_S, LOOP_TIMEOUT_S)
                return
            if self.link_loss:
                # start() passes no home if enabling was interrupted.
                stop_on_link_loss(self, home, MAX_AGE_S, LOOP_TIMEOUT_S)
                return
        with ExitStack() as cleanup:
            cleanup.callback(self.robot.disconnect)
            try:
                if not self.supervised_link_stop:
                    self._stop_worker()
            finally:
                self.mark("disable")
                before_disable = self._rx_counts()
                self.stop_log["disable_call_mono"] = time.perf_counter()
                try:
                    self.robot.disable_all()
                except BaseException as exc:
                    self.disabled_confirmed = False
                    self.stop_log["disable_error"] = str(exc) or type(exc).__name__
                    raise
                self.stop_log["disable_return_mono"] = time.perf_counter()
                self._log_rx_delta("disable_rx", before_disable)
            try:
                if self.robot.control_loop_active:
                    raise RuntimeError("控制线程未结束，无法确认失能")
                baseline = self._rx_counts()
                self.stop_log["confirm_start_mono"] = time.perf_counter()
                states, ages = self.reader.refresh(self._bus, MAX_AGE_S, enabled=False)
                self._record(states, ages, phase="disable")
                self.disabled_confirmed = True
                result = "[STOP] 六轴均已反馈失能状态。"
            except Exception as exc:
                self.disabled_confirmed = False
                self.stop_log["confirm_error"] = str(exc) or type(exc).__name__
                self.fail(exc)
                # Read the existing cache only. Do not send queries or retry a command.
                if "confirm_start_mono" in self.stop_log:
                    try:
                        states, ages = self.reader.snapshot()
                        self.stop_log.update(cache_mono=time.perf_counter(),
                                             cache_age_s=[float(age) for age in ages],
                                             cache_status=[int(s.status_code) for s in states])
                    except Exception as err:
                        self.stop_log["cache_error"] = str(err) or type(err).__name__
                result = f"[FAULT] 已请求失能，未能确认六轴状态。{_fault_message(exc)}"
            finally:
                self.stop_log["confirm_end_mono"] = time.perf_counter()
                if "confirm_start_mono" in self.stop_log:
                    self._log_rx_delta("confirm_rx", baseline)
        print(result, flush=True)

    def note_entry_confirmation(self):
        """Record the operator's approval of entry and healthy normal return only."""
        if self._started or self.stopping or self.fault:
            raise RuntimeError("不能为已开始或故障会话补授权")
        self.stop_log["entry_and_return_yes_mono"] = time.perf_counter()

    def _check_return_pose(self, *, final=False):
        """Compare the current six enabled states to the last complete control sample."""
        self.check()
        # Do not authorize a return on a partial batch or during a supplemental query.
        remaining = max(0., self._t + self.loop_timeout_s - time.perf_counter())
        if not self._round_lock.acquire(timeout=remaining):
            raise FeedbackLoss("回程前未在原伺服期限内收齐整轮反馈", None)
        try:
            self.check()
            checked = time.perf_counter()
            sample = self.reader.check(MAX_AGE_S)
            if self._last_rx is not None and tuple(self.reader.serial_snapshot()) != self._last_rx:
                raise LinkIntegrityFault("回程前出现额外串口数据", sample)
            measured = spec.JOINT_SIGN * np.array([s.pos for s in sample[0]])
            self._validate_start(measured, zero_tol=None)
            with self._lock:
                self._validate_start(self._q, zero_tol=None)
                self._check_jump(measured, sample)
            self.check()
            ages = sample[1] + (time.perf_counter() - getattr(sample, "age_at", checked))
            if np.any(ages >= MAX_AGE_S):
                raise FeedbackLoss("stale DM feedback during return check", (sample[0], ages))
            if final and self.supervised_link_stop:
                # Leave no window for a new partial MIT batch before shutdown.
                self.stopping = True
        finally:
            self._round_lock.release()

    def safe_home(self, home):
        """Use the running six-axis loop for a controlled return, before disconnect."""
        if not self._started or self.stopping:
            raise RuntimeError("无法回程，伺服未运行或正在停止")
        if "entry_and_return_yes_mono" not in self.stop_log:
            raise RuntimeError("未取得操作者的正常回程确认")
        self._check_return_pose()
        self.stop_log["safe_home"] = "started"
        if self.session and self.phase == "entry":
            # Reverse the partial approach without extending further.
            print("[RETURN] 进场中止，从当前指令位置尝试折叠。", flush=True)
        else:
            self.mark("exit_home")
            print("[RETURN] 反馈正常，尝试经工作位折叠。", flush=True)
            self.ramp_to(home, max_vel=.3)
            self._check_return_pose()
        self.mark("fold")
        self.ramp_to(spec.REST_JOINT_POS, max_vel=.3)
        self._check_return_pose(final=True)
        # Completion of the ramp is not independent confirmation of the physical pose.
        self.stop_log["safe_home"] = "ramp_finished"

    def finish(self, home):
        if not self._started:
            return
        self.stop_log["finish_mono"] = time.perf_counter()
        try:
            if self.fault:
                self.stop_log["safe_home"] = "skipped_fault"
            else:
                self.safe_home(home)
        except KeyboardInterrupt:
            self.stop_log["safe_home"] = "interrupted"
        except Exception as exc:
            self.stop_log["safe_home"] = "aborted"
            self.fail(exc)
            raise
        finally:
            self._finish_stop(home)
        if self.disabled_confirmed is False and sys.exc_info()[0] is None:
            raise RuntimeError("六轴失能状态未确认")

    def _finish_stop(self, home):
        fault = self.fault
        try:
            self._stop_and_disconnect(home)
        finally:
            if fault and not (self.supervised_link_stop and self.link_loss):
                print(f"[FAULT] {_fault_message(fault)}，取消后续回程。", flush=True)
            elif self.stop_log["safe_home"] == "interrupted":
                print("[STOP] 回程被中断，已停止后续运动。", flush=True)

    def close_trace(self, path):
        """Only compress after the control loop has stopped. Preserve the live trace on failure."""
        self.marks["end"] = time.perf_counter()
        self.trace.meta.update(disabled_confirmed=self.disabled_confirmed, marks=self.marks, stop=self.stop_log,
                               mit_calls_returned=self.mit_calls_returned, mit_rounds_complete=self.mit_rounds_complete,
                               mit_queries_returned=sum(self.mit_queries_by_axis),
                               mit_queries_by_axis=self.mit_queries_by_axis,
                               mit_queries_recovered=self.mit_queries_recovered,
                               overruns=self.overruns, glitches=self.glitches)
        self.trace.close(self.fault)
        count = self.trace.path.stat().st_size // ROW.size
        if not count or self.trace.thread.is_alive():
            return
        rows = np.fromfile(self.trace.path, dtype="<f8", count=count * len(COLUMNS)).reshape(count, -1)
        # Keep legacy loop columns compatible with tools/servo_report.py. Non-command snapshots
        # (incl. final disabled status) remain available in the full trace.
        sent = np.isfinite(rows[:, 1])
        if not sent.any():
            print("[TRACE] 无完整的伺服指令帧，已保留全程记录。", flush=True)
            return
        np.savez_compressed(path, loop=rows[sent, :25], cmd=np.array(self.cmd_log).reshape(-1, 7),
                            events=rows[~sent], event_columns=COLUMNS, fault=self.fault or "",
                            marks=np.array(list(self.marks.items()), dtype=object),
                            kp=self.kp, kd=self.kd, fric_scale=self.fric_scale,
                            phase=rows[sent, 67].astype(int), phase_names=PHASES,
                            age_s=rows[sent, 69:75], status=rows[sent, 55:61],
                            velocity=rows[sent, 43:49], mos_C=rows[sent, 49:55],
                            velocity_target=rows[sent, 31:37], feedforward=rows[sent, 37:43])
        print(f"[TRACE] 伺服日志已保存至 {path}", flush=True)
