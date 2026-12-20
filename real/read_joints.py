#!/usr/bin/env python3
"""READ-ONLY live joint readout (motors are never enabled or commanded): to put the arm back to the zero pose by hand.

    python real/read_joints.py          # Ctrl+C to quit
    python real/read_joints.py --check-reopen  # read, close, reopen and read again, then exit
    python real/read_joints.py --feedback-test-s 120  # DM only, six disabled joints, one connection
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "real"))

from drivers import RealRebotDriver, _load_sdk_rebotarm_class, close_readonly, read_motor_angles  # noqa: E402
from dm_feedback import DMFeedback  # noqa: E402

from rebot_lab import spec  # noqa: E402

TOL = 0.15  # rad, the zero-pose tolerance of goto_pose.py / balance_ball.py
PROBE_WINDOW_S = .060  # One read-only request. Never used by the motion controller.


class FeedbackProbe(DMFeedback):
    """Only for the disabled-state test. A returned SDK call is not an acknowledgement."""

    def __init__(self, robot, *, j6_first=False):
        super().__init__(robot)
        # Swap the endpoints only. All logs and freshness tests stay in joint order.
        self.order = (5, 1, 2, 3, 4, 0) if j6_first else tuple(range(6))
        self.order_label = " ".join(f"J{i+1}" for i in self.order)

    def query_log(self, start):
        # Counters are process-wide. Sample differences only on this single bus.
        after = self.serial_snapshot()
        counts = [""]*9 if after is None or self.baseline is None else [
            end - begin for begin, end in zip(self.baseline, after)]
        starts = ["" if t is None else (t-start)*1000 for t in self.since]
        return [self.order_label, *counts, *starts]

    def request(self, controller, *, since):
        self.since = since
        since.extend([None]*6)
        self.tx = [""]*6
        self.baseline = self.serial_snapshot()
        for i in self.order:
            self.stage = f"J{i+1} request_feedback"
            self.tx[i] = 0
            since[i] = time.perf_counter()
            self._motors[i].request_feedback()
            self.tx[i] = 1
        self.stage = "poll_feedback_once"
        controller.poll_feedback_once()
        self.stage = "wait_feedback"

    def error_snapshot(self, deadline):
        """Inspect each cached decode independently, including when the first axis has no state."""
        fresh, codes = [], []
        for j, motor, sent in zip(self._joints, self._motors, self.since):
            if sent is None:
                fresh.append("")
                codes.append("")
                continue
            state, age = self._state(), ctypes.c_double()
            before = time.perf_counter()
            rc = self._read(motor._require_open(), ctypes.byref(state), ctypes.byref(age))
            valid = (rc == 1 and state.has_value == 1 and state.can_id == j.motor_id
                     and state.arbitration_id == j.feedback_id and age.value >= 0
                     and sent <= before - age.value <= deadline)
            fresh.append(int(valid))
            codes.append(state.status_code if valid else "")
        return fresh, codes


def feedback_test(seconds: float, path: Path, *, j6_first=False) -> None:
    """Observe complete six-axis replies on one disabled DM connection. No automatic reconnect."""
    from dm_monitored import MAX_AGE_S, require_age_abi

    if spec.ARM != "dm" or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("需要 REBOT_ARM=dm 和正数测试时长")
    abi = require_age_abi()
    driver = RealRebotDriver()
    robot = driver.robot
    period = 1 / driver.loop_hz
    print(f"[只读] J1–J6 目标 {driver.loop_hz:g} Hz，要求状态 0。只查询反馈，Ctrl+C 结束。\n"
          f"单次等齐六轴最多 {PROBE_WINDOW_S*1000:g} ms，运动保护未改。\n{abi}\n{path}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ("tx_ok", "fresh", "status", "age_ms", "gap_ms", "q_rad", "vel_rad_s", "torque_Nm", "mos_C", "rotor_C")
    n = late = 0
    worst = 0.
    longest_interval_ms = 0.
    tx_gap = os.environ.get("MOTORBRIDGE_TX_GAP_US", "")
    # Time after a successful refresh is logged on the NEXT row, alongside interval_ms.
    timing_fields = ("prev_csv_ms", "prev_progress_ms", "prev_sleep_requested_ms", "prev_sleep_ms")
    timing = [""] * len(timing_fields)
    with path.open("x", newline="") as log:
        rows = csv.writer(log)
        rows.writerow(["wall_s", "elapsed_s", "interval_ms", "wait_ms", "result",
                       *(f"J{i}_{key}" for key in fields for i in range(1, 7)),
                       "query_order", "rx_bytes", "bad_candidates", "read_errors",
                       *(f"J{i}_parsed" for i in range(1, 7)), *(f"J{i}_query_ms" for i in range(1, 7)),
                       "tx_gap_us_env", *timing_fields])
        previous = decoded = None
        try:
            robot.connect()
            reader = FeedbackProbe(robot, j6_first=j6_first)
            counts = "开启" if reader.serial_snapshot() is not None else "当前库不可用，留空"
            print(f"[只读] 查询顺序 {reader.order_label}，串口计数 {counts}，"
                  f"发包间隔环境设置 {tx_gap + ' µs' if tx_gap else 'SDK 默认'}", flush=True)
            start = time.perf_counter()
            progress = start + 5
            while True:
                tick = time.perf_counter()
                if n and tick >= start + seconds:
                    break
                interval = "" if previous is None else (tick - previous)*1000
                if previous is not None:
                    longest_interval_ms = max(longest_interval_ms, interval)
                try:
                    states, ages = reader.refresh(robot._ctrl_map["damiao"], PROBE_WINDOW_S, enabled=False)
                except Exception as exc:
                    end = time.perf_counter()
                    detail = reader.query_log(tick)
                    try:
                        fresh, codes = reader.error_snapshot(min(end, tick + PROBE_WINDOW_S))
                    except Exception as diagnostic_error:
                        print(f"[只读] 无法检查接收缓存，{diagnostic_error}")
                        fresh = codes = [""]*6
                    rows.writerow([time.time(), tick-start, interval, (end-tick)*1000,
                                   f"{reader.stage} / {type(exc).__name__}: {exc}", *reader.tx, *fresh, *codes,
                                   *([""] * (6*(len(fields)-3))), *detail, tx_gap, *timing])
                    print(f"[只读] {reader.stage}，主机查询调用成功 {reader.tx.count(1)}/6，"
                          f"J1–J6 缓存有本轮新反馈 {fresh}（1 有，0 无，空白未知）。", flush=True)
                    if detail[1] != "":
                        print(f"[串口] 收到 {detail[1]} 字节，无效候选 {detail[2]}，读取错误 {detail[3]}，"
                              f"J1–J6 解析帧数 {detail[4:10]}", flush=True)
                    raise
                now = time.perf_counter()
                duration = now - tick
                stamps = now - ages
                gaps = [""] * 6 if decoded is None else (stamps - decoded)*1000
                previous, decoded = tick, stamps
                slow = duration > MAX_AGE_S
                rows.writerow([time.time(), tick-start, interval, duration*1000, "late" if slow else "ok",
                               *([1]*12), *(s.status_code for s in states), *(ages*1000), *gaps,
                               *(sign*getattr(s, key) for key in ("pos", "vel", "torq")
                                 for sign, s in zip(spec.JOINT_SIGN, states)),
                               *(s.t_mos for s in states), *(s.t_rotor for s in states), *reader.query_log(tick),
                               tx_gap, *timing])
                written = time.perf_counter()
                n += 1
                late += int(slow)
                worst = max(worst, duration)
                if now >= progress or slow:
                    log.flush()
                    print(f"[只读] {now-start:.1f} s，{n} 轮，等齐超过 20 ms 共 {late} 轮，"
                          f"等齐最长 {worst*1000:.2f} ms，查询起点间隔最长 {longest_interval_ms:.2f} ms", flush=True)
                    progress = now + 5
                before_sleep = time.perf_counter()
                delay = max(0., min(tick + period, start + seconds) - before_sleep)
                if delay > 0:
                    time.sleep(delay)
                timing = [(written-now)*1000, (before_sleep-written)*1000, delay*1000,
                          (time.perf_counter()-before_sleep)*1000]
        finally:
            close_readonly(robot)
    print(f"[只读结束] {n} 轮，等齐超过 20 ms 共 {late} 轮，等齐最长 {worst*1000:.2f} ms，"
          f"查询起点间隔最长 {longest_interval_ms:.2f} ms。"
          "仅反映静态查询，未验证运动中通信。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--check-reopen", action="store_true", help="test the two read-only connections used at entry")
    group.add_argument("--feedback-test-s", type=float, metavar="SECONDS",
                       help="DM 失能状态下只读六轴，记录每轮反馈时间，单次观察窗口 60 ms")
    parser.add_argument("--j6-first", action="store_true", help="仅用于只读通信测试，互换 J6 与 J1 的查询位置")
    args = parser.parse_args()
    if args.j6_first and args.feedback_test_s is None:
        parser.error("--j6-first 只适用于 --feedback-test-s")
    if args.feedback_test_s is not None:
        path = ROOT / "logs/bounce" / f"feedback_readonly_{datetime.now():%Y%m%d_%H%M%S_%f}.csv"
        try:
            feedback_test(args.feedback_test_s, path, j6_first=args.j6_first)
        except KeyboardInterrupt:
            raise SystemExit(130)
        except Exception as exc:
            raise SystemExit(f"[只读中止] {exc}，未自动重试。") from exc
        return
    if args.check_reopen:
        driver = RealRebotDriver()
        print(f"{spec.ARM_NAME} 只读检查 J1–J6，不使能。", flush=True)
        for phase in ("首次打开", "再次打开"):
            print(f"{phase} ...", flush=True)
            q = driver.prepare()
            print(f"角度 {np.round(q, 4)} rad，已释放连接。", flush=True)
        print("REOPEN OK")
        return

    r = _load_sdk_rebotarm_class(spec.SDK_ROOT)(str(spec.HW_YAML))
    try:
        r.connect()
        print(f"{spec.ARM_NAME} (REBOT_ARM={spec.ARM}), read only: no enable commands. "
              "Ctrl+C to quit and release the port.")
        while True:
            q, _ = read_motor_angles(r)  # this project's joint convention (B601-DM: sign-flipped SDK angles)
            cells = [f"{n[-1]}:{np.degrees(x):+6.1f}{'' if abs(x) <= TOL else '!'}" for n, x in zip(spec.JOINT_NAMES, q)]
            ok = np.all(np.abs(q) <= TOL)
            print("\r deg  " + "  ".join(cells) + ("   -> ZERO POSE OK " if ok else "   -> not at zero  "), end="",
                  flush=True)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print()
    finally:
        close_readonly(r)


if __name__ == "__main__":
    main()
