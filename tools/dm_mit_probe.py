"""Disabled-drive MIT experiment for dm_usb_probe. No enable, mode switch or motion loop."""
from __future__ import annotations

import csv
import time

import numpy as np

AXES = range(1, 7)
MODES = ("pure", "tail", "demand")


def _delta(reader, before):
    now = reader.serial_snapshot()
    if now is None or before is None:
        raise RuntimeError("串口计数不可用")
    return tuple(b - a for a, b in zip(before, now))


def _compare_wait(reader, bus, row, tick, since, before, max_age, deadline, expires):
    """One bounded observation window. A queried joint owes two distinct frames.

    Counters guard against carrying a second reply across a cycle boundary. They
    cannot date a sample on CAN. No motion is authorized from this evidence.
    """
    from dm_feedback import MissingDMState, FeedbackFault
    mode = row["phase"]
    if mode == "demand":
        sample, _ = reader.wait_mit(bus, since, max_age, deadline, tick=tick, before=before,
                                    expires=expires, queries={}, stopping=lambda: False,
                                    enabled=False, probe_row=row)
        return sample
    expected = [1] * 6
    queried = [None] * 6

    def query(i):
        now = time.perf_counter()
        if now >= min(deadline, expires[i]):
            raise FeedbackFault("原期限已到，不再查询", None)
        row[f"J{i+1}_query_ms"] = (now-tick)*1000
        queried[i] = now
        expected[i] += 1
        reader._motors[i].request_feedback()

    if mode == "tail":
        query(0)  # J1 is distinguishable from the preceding J6.
    while True:
        bus.poll_feedback_once()
        rx, invalid, errors, *counts = _delta(reader, before)
        if invalid or errors or any(n < 0 or n > k for n, k in zip(counts, expected)):
            raise RuntimeError(f"串口异常或跨轮多帧，逐轴计数 {counts}")
        sampled = time.perf_counter()
        try:
            sample = reader.snapshot(since=since)
            complete = True
        except MissingDMState as exc:
            if exc.sample is None:
                raise
            sample, complete = exc.sample, False
        states, ages = reader.validate(sample, max_age, enabled=False)
        now = time.perf_counter()
        for i, n in enumerate(counts):
            row.setdefault(f"J{i+1}_immediate", int(n > 0))
            if n:
                row.setdefault(f"J{i+1}_first_ms", (now-tick)*1000)
        if now >= deadline or any(now >= expires[i] and
                                  (n < expected[i] or now-ages[i] >= expires[i])
                                  for i, n in enumerate(counts)):
            raise FeedbackFault(f"{mode} 原期限内未收齐，逐轴 {counts}，期望 {expected}", sample)
        if complete and all(counts):
            row.setdefault("first_six_ms", (now-tick)*1000)
            if (counts == expected and rx == sum(expected)*16 and
                    all(q is None or sampled-ages[i] >= q for i, q in enumerate(queried))):
                return states, ages
        time.sleep(.0001)


def _isolated_precheck(reader, bus, row, before, tick, max_age):
    """J6 first and J1 last. Quarantine a J1 preceding its only query."""
    from dm_feedback import MissingDMState
    reader.since = [None] * 6
    for i in reader.order:
        if i == 0:
            bus.poll_feedback_once()
            early = _delta(reader, before)[3]
            row["early_J1"] = early
            if early:
                # Observe, never count this as the reply to our explicit J1 query.
                reader.since[0] = tick
                fresh, code = reader.error_snapshot(tick + max_age)
                if early != 1 or fresh[0] != 1 or code[0] != 0:
                    raise RuntimeError("预检发现无法确认的旧 J1 反馈")
        now = time.perf_counter()
        if now >= tick + max_age:
            raise RuntimeError("预检发送超时")
        reader.since[i] = now
        row[f"J{i+1}_call_ms"] = (now-tick)*1000
        reader._motors[i].request_feedback()
    while time.perf_counter() < tick + max_age:
        bus.poll_feedback_once()
        try:
            sample = reader.snapshot(since=reader.since)
        except MissingDMState:
            time.sleep(.0001)
            continue
        return reader.validate(sample, max_age, enabled=False)
    raise RuntimeError("预检没有收到全部六轴的新回复")


def disabled_mit_test(seconds, path, *, compare=False, demand_only=False):
    """One startup query per motor. Optional interleaved three-mode comparison."""
    import read_joints
    from dm_feedback import FeedbackFault, MissingDMState
    from dm_monitored import MAX_AGE_S, LOOP_TIMEOUT_S

    compare = compare or demand_only
    driver = read_joints.RealRebotDriver()
    robot = driver.robot
    if (read_joints.spec.ARM != "dm" or driver.loop_hz != 200 or
            [j.feedback_id for j in robot._all_joints] != list(range(17, 23))):
        raise ValueError("需要当前 DM 六轴配置及 200 Hz 循环")
    period = 1 / driver.loop_hz
    counters = ["rx_bytes", "bad_candidates", "read_errors", *(f"J{j}_parsed" for j in AXES)]
    fields = ["phase", "result", "wall_s", "elapsed_s", "interval_ms", "wait_ms", *counters]
    fields += [f"J{j}_{key}" for key in ("call_ms", "immediate", "age_ms", "status") for j in AXES]
    if compare:
        fields += ["first_six_ms", *(f"J{j}_{k}_ms" for k in ("query", "first") for j in AXES)]
    if demand_only:
        fields += ["early_J1"]
    # Keep filesystem flushes out of the 5 ms loop. Raw USB is captured independently.
    rows = []
    with path.open("x", newline="") as log:
        writer = csv.DictWriter(log, fields)
        writer.writeheader()
        try:
            robot.connect()
            bus = robot._ctrl_map["damiao"]
            reader = read_joints.FeedbackProbe(robot, j6_first=demand_only)
            if reader.serial_snapshot() is None:
                raise RuntimeError("需要带串口计数的 MotorBridge")
            phase = "precheck"
            start = previous = None
            n = 0
            while True:
                tick = time.perf_counter()
                if start is not None and tick >= start + seconds:
                    break
                if compare and start is not None:
                    phase = "demand" if demand_only else MODES[n % len(MODES)]
                elapsed = tick-start if start is not None else 0.
                interval = tick-previous if previous is not None else 0.
                row = dict(phase=phase, result="ok", wall_s=time.time(), elapsed_s=elapsed,
                           interval_ms=interval*1000)
                before = reader.serial_snapshot()
                try:
                    if phase == "precheck":
                        if demand_only:
                            states, ages = _isolated_precheck(reader, bus, row, before, tick, MAX_AGE_S)
                        else:
                            states, ages = reader.refresh(bus, MAX_AGE_S, enabled=False)
                        early = row.get("early_J1", 0)
                        if compare and _delta(reader, before) != (96+16*early, 0, 0, 1+early, 1, 1, 1, 1, 1):
                            raise RuntimeError("预检回复数量异常，可能有跨场残帧，不发 MIT")
                    else:
                        if interval > LOOP_TIMEOUT_S:
                            raise RuntimeError(f"轮间隔 {interval*1000:.2f} ms 超时")
                        checked = time.perf_counter()
                        states, previous_ages = reader.check(MAX_AGE_S, enabled=False)
                        if compare:
                            if tuple(before) != previous_counts:
                                raise RuntimeError("轮间多出反馈，不发下一轮 MIT")
                            deadline = min(tick+MAX_AGE_S, completed+LOOP_TIMEOUT_S)
                            expires = checked + MAX_AGE_S - np.asarray(previous_ages)
                        since = []
                        for j, motor, state in zip(AXES, reader._motors, states):
                            now = time.perf_counter()
                            if now-tick > MAX_AGE_S or (compare and now >= min(deadline, min(expires))):
                                raise RuntimeError(f"发送 J{j} 前本轮已超时")
                            since.append(now)
                            row[f"J{j}_call_ms"] = (now-tick)*1000
                            # Encoder coordinates. No position or velocity gain, zero requested feedforward.
                            motor.send_mit(state.pos, 0., 0., 0., 0.)
                        if compare:
                            states, ages = _compare_wait(reader, bus, row, tick, since, before,
                                                         MAX_AGE_S, deadline, expires)
                        else:
                            bus.poll_feedback_once()
                    if phase == "mit":
                        # Measure what a single nonblocking poll would expose, then wait
                        # for a newer decode on EVERY axis. No extra queries or retries.
                        reader.since = since
                        fresh, codes = reader.error_snapshot(tick + MAX_AGE_S)
                        for j, current, code in zip(AXES, fresh, codes):
                            row[f"J{j}_immediate"] = current
                            if current and code != 0:
                                row[f"J{j}_status"] = code
                                raise RuntimeError(f"J{j} 状态码 {code}，停止纯 MIT 测试")
                        while True:
                            try:
                                sample = reader.snapshot(since=since)
                            except MissingDMState as exc:
                                if time.perf_counter()-tick >= MAX_AGE_S:
                                    raise FeedbackFault(f"纯 MIT 未等齐，{exc}", None) from exc
                                time.sleep(.0001)
                                bus.poll_feedback_once()
                            else:
                                states, ages = reader.validate(sample, MAX_AGE_S, enabled=False)
                                break
                    for j, age, state in zip(AXES, ages, states):
                        row[f"J{j}_age_ms"] = age*1000
                        row[f"J{j}_status"] = state.status_code
                    if time.perf_counter()-tick > MAX_AGE_S:
                        raise RuntimeError("本轮六轴回复超时")
                    if compare:
                        completed = time.perf_counter()
                        previous_counts = tuple(reader.serial_snapshot())
                        wanted = [1 + int(f"J{j}_query_ms" in row) for j in AXES]
                        wanted[0] += row.get("early_J1", 0)
                        if tuple(b-a for a, b in zip(before, previous_counts)) != (16*sum(wanted), 0, 0, *wanted):
                            raise RuntimeError("本轮结尾检测到多余回复或串口异常，停止对照")
                except BaseException as exc:
                    row["result"] = f"{type(exc).__name__} {exc}"
                    raise
                finally:
                    row["wait_ms"] = (time.perf_counter()-tick)*1000
                    after = reader.serial_snapshot()
                    if before is not None and after is not None:
                        row.update(zip(counters, (b-a for a, b in zip(before, after))))
                    rows.append(row)
                if phase == "precheck":
                    label = "开始三方式轮换" if compare else "开始仅发 MIT"
                    if demand_only:
                        label = f"预检已隔离 {early} 条提前到达的 J1，开始单独观察按需查询"
                    print(f"[MIT] 六轴均反馈失能。{label}，按 Ctrl+C 中止。", flush=True)
                    phase = "mit"
                    start = time.perf_counter()
                    continue
                previous = tick
                n += 1
                if n % 1000 == 0:
                    print(f"[MIT] {elapsed:.1f} 秒，已等齐 {n} 轮。", flush=True)
                time.sleep(max(0., min(tick+period, start+seconds) - time.perf_counter()))
        finally:
            try:
                read_joints.close_readonly(robot)
            finally:
                writer.writerows(rows)
    path.with_name("mit_complete").touch(exist_ok=False)
    print(f"[MIT] 完成 {n} 轮，已关闭连接。正在核对 USB 数据。", flush=True)


def review_mit(folder, usb, commands, replied, bad_status, unclassified):
    """Require one status per axis in each round, including the last and the separate precheck."""
    with (folder/"feedback.csv").open() as log:
        rows = list(csv.DictReader(log))
    rounds = [r for r in rows if r["phase"] == "mit" and r["result"] == "ok"]
    n = len(rounds)
    complete = (folder/"mit_complete").is_file() and n >= 2
    sdk_ok = (len(rows) == n+1 and rows[0]["phase"] == "precheck" and
              all(r["result"] == "ok" and r["rx_bytes"] == "96" and
                  r["bad_candidates"] == r["read_errors"] == "0" and
                  all(r[f"J{j}_parsed"] == "1" and r[f"J{j}_status"] == "0" for j in AXES)
                  for r in rows))
    # Even when the SDK times out on the last exchange, keep the USB evidence
    # for that exchange and distinguish missing replies from unordered writes.
    groups, tail = divmod(len(commands), 6)
    order_ok = all(j == i%6+1 and kind == ("query" if i < 6 else "mit")
                   for i, (kind, j, _) in enumerate(commands))
    usb_ok = (order_ok and groups > 0 and not (tail or bad_status or unclassified or usb["other_tx"] or usb["tx_trailing"]
              or usb["out_pending"] or usb["unmatched"] or usb["short_writes"] or usb["rx_discarded"]
              or usb["rx_trailing"]) and usb["captured_drops"] == 0
              and sum(usb["errors"].values()) == usb["trailing_in_cancellations"]
              and usb["usb_states"] == [groups]*6)
    # Each round must be complete before the next J1 submission. A missing response
    # and a duplicate in another round must not cancel out just because totals agree.
    missing, extra, early = [0]*6, [0]*6, [0]*6
    latencies = []
    windows = order_ok and groups > 0
    if windows:
        sent = np.array([stamp for _, _, stamp in commands[:groups*6]]).reshape(-1, 6)
        usb_ok &= bool(np.all(np.diff(sent.ravel()) >= 0))
        for j in AXES:
            times = np.asarray(replied[j])
            if tail:
                times = times[times < commands[groups*6][2]]
            usb_ok &= bool(np.all(np.diff(times) >= 0))
            k = j-1
            indices = np.searchsorted(times, sent[:, 0])
            counts = np.diff(indices, append=len(times))
            missing[k] = int(np.sum(counts == 0))
            extra[k] = int(indices[0] + np.maximum(counts-1, 0).sum())
            if not missing[k] and not extra[k]:
                early[k] = int(np.sum(times <= sent[:, k]))
                latencies.append(times[1:]-sent[1:, 0])
        usb_ok &= not any(missing + extra + early)

    def stats(values):
        return np.percentile(values, [50, 99, 100]).round(4).tolist() if len(values) else []

    waits = np.array([float(r["wait_ms"]) for r in rounds])
    intervals = np.array([float(r["interval_ms"]) for r in rounds[1:]])
    immediate = [sum(r[f"J{j}_immediate"] == "1" for r in rounds) for j in AXES]
    span = float(rounds[-1]["elapsed_s"]) if n else 0.
    duration = usb["device"].get("seconds")
    # First and last samples must cover the requested interval to within a
    # cycle on either side. Report actual rate and deadline misses separately.
    covered = bool(duration is None or (n >= 2 and float(rounds[0]["elapsed_s"]) < .005 and
                                        span + max(.005, waits[-1]/1000) + .005 >= duration))
    sdk_verified = complete and covered and sdk_ok
    verified = sdk_verified and usb_ok and groups == n+1
    immediate_all = sum(all(r[f"J{j}_immediate"] == "1" for j in AXES) for r in rounds)
    report = dict(complete=complete, verified=verified, sdk_ok=sdk_ok, span_s=span, covered=covered,
                  sdk_verified=sdk_verified, sdk_mit_states=6*n if sdk_verified else None,
                  immediate_all=immediate_all,
                  usb_ok=usb_ok, order_ok=order_ok, rounds=n, tx_frames=sum(k=="mit" for k, _, _ in commands),
                  full_groups_including_precheck=groups, partial_tx=tail,
                  nonzero_status=bad_status, unclassified_rx=unclassified, immediate_fresh=immediate,
                  empty=missing if windows else None, extra=extra if windows else None,
                  not_after_send=early if windows else None,
                  hz=round(1000/intervals.mean(), 3) if intervals.size and intervals.mean() > 0 else None,
                  wait_ms=stats(waits), interval_ms=stats(intervals), over_5ms=int(np.sum(waits > 5)),
                  usb_all_ms=stats(np.max(latencies, axis=0)/1000) if usb_ok and groups > 1 else [])
    print(f"[MIT] SDK {'逐轮收齐' if sdk_verified else '未通过或未完成'}，"
          f"预检后等齐 {n} 轮，实际 {report['hz']} Hz，发完立即读齐六轴 {immediate_all} 轮。")
    if usb["captured_drops"]:
        print(f"[MIT] USB 抓包漏记事件，文件中可见 {report['tx_frames']} 条 MIT。"
              "无法完整核对发送顺序和回包，不能据此认定电机丢帧。")
    else:
        print(f"[MIT] USB 文件记录 {report['tx_frames']} 条 MIT，文件内顺序匹配 {order_ok}，"
              f"尾组不足六帧的条数 {tail}，完整收发核对{'通过' if verified else '未通过'}。")
    if windows and not usb_ok and usb["captured_drops"] == 0:
        print(f"[MIT] 完整发送组中 J1–J6 缺回复 {missing}，额外回复 {extra}。")
    print(f"[MIT] 发完立即取样时 J1–J6 已更新轮数 {immediate}，"
          f"等齐耗时中位/P99/最大 {report['wait_ms']} ms，超过 5 ms 共 {report['over_5ms']} 轮。")
    return report
