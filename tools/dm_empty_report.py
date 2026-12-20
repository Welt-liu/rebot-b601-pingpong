"""Match an MIT servo trace with passive USB and optional stereo logs. Files only."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from dm_empty_usb import summarize_usb
from dm_usb_probe import records
from dm_vibration_report import COLUMNS, PHASES, read_live

LOGS = Path(__file__).resolve().parents[1] / "logs/bounce"
sys.path.insert(0, str(LOGS.parents[1] / "source"))


def stats(x):
    if not x.size or not np.isfinite(x).all():
        return None
    return np.round(np.percentile(x, [50, 99, 100]), 4).tolist()


def matching_usb(path, start, end):
    # device.json precedes capture startup. A file from a previous experiment
    # cannot cover this session if its final write predates the trace.
    folders = [p for p in path.parent.glob("passive_usb_*") if (p/"device.json").is_file()
               and (p/"usb.pcap").is_file() and (p/"device.json").stat().st_mtime <= end
               and (p/"usb.pcap").stat().st_mtime >= start]
    if len(folders) != 1:
        raise ValueError(f"匹配到 {len(folders)} 个抓包目录。等旁路结束后可用 --usb 指定同场目录")
    return folders[0]


def demand_usb(folder, m, *, packets=None):
    """Count envelopes by round, excluding handshake and disable traffic.

    USB order can rule out a clean recovery but cannot identify a request on CAN.
    A reply can reach USB between the SDK's missing-axis check and query
    submission. Two equal states are plausible on a stationary joint when
    delivered independently. A duplicate inside the same IN is ambiguous.
    """
    dev = json.loads((folder/"device.json").read_text())
    offset = m["started"] - m["monotonic"]
    start = offset + m["marks"]["entry"]
    end = offset + m["stop"]["disable_call_mono"]
    tx, rx = bytearray(), bytearray()
    queries = [0]*6
    before_query, equal_separate = [0]*6, [0]*6
    rounds = sent = 0
    pending, queried, first = [0]*6, set(), {}
    rx_start = None
    with (folder/"usb.pcap").open("rb") as stream:
        for event, (us, _, _, incoming, status, _, payload) in enumerate(records(stream, dev)):
            if not payload or not start <= us/1e6 < end:
                continue
            buf, width = (rx, 16) if incoming else (tx, 30)
            if incoming and not rx:
                rx_start = event
            buf.extend(payload)
            while len(buf) >= width:
                f = buf[:width]
                del buf[:width]
                if incoming:
                    i = int.from_bytes(f[3:7], "little") - 17
                    if (status or f[:3] != b"\xaa\x11\x08" or f[-1] != 85 or
                            i not in range(6) or f[7] != 17+i or not pending[i]):
                        raise ValueError(f"第 {rounds} 轮出现未匹配、重复或异常状态反馈")
                    if packets is not None:
                        packets.append((rounds, i+1, "reply", us, f.hex()))
                    if i not in first:
                        first[i] = (event, f[7:15])
                    elif first[i][1] == f[7:15]:
                        if rx_start <= first[i][0]:
                            raise ValueError(f"第 {rounds} 轮 J{i+1} 同包两条状态相同，无法排除重复帧")
                        equal_separate[i] += 1
                    rx_start = event  # any following frame starts in this IN
                    pending[i] -= 1
                    continue
                axis = int.from_bytes(f[13:17], "little")
                if f[:4] != b"\x55\xaa\x1e\x03" or f[18] != 8:
                    raise ValueError("伺服段串口封装异常")
                if axis == 2047:
                    i = int.from_bytes(f[21:23], "little") - 1
                    if (f[23:29] != b"\xcc"+bytes(5) or i not in range(6) or
                            sent != 6 or i in queried):
                        raise ValueError(f"第 {rounds} 轮补查时序异常或重复补查")
                    queries[i] += 1
                    if packets is not None:
                        packets.append((rounds, i+1, "query", us, f.hex()))
                    before_query[i] += int(i in first)
                    queried.add(i)
                    pending[i] += 1
                    continue
                if axis == 1:
                    if rounds and (sent != 6 or any(pending) or rx):
                        raise ValueError(f"第 {rounds} 轮尚未收齐就开始下一轮")
                    sent = 0
                    rounds += 1
                    queried.clear()
                    first.clear()
                if axis != sent+1 or sent >= 6 or f[21:28] == b"\xff"*7:
                    raise ValueError(f"第 {rounds} 轮 MIT 指令顺序异常")
                pending[sent] += 1
                if packets is not None:
                    packets.append((rounds, axis, "mit", us, f.hex()))
                sent += 1
    if sent != 6 or any(pending) or tx or rx:
        raise ValueError("伺服末轮收发不全或有未解析字节")
    return dict(rounds=rounds, queries_by_axis=queries, reply_before_query_by_axis=before_query,
                equal_separate_in_by_axis=equal_separate)


def active_summary(path, stage, m, ir, issues):
    from dm_mit_effort import export_effort

    effort = export_effort(path)
    flips = effort["j3_flip_candidates"]
    if flips:
        issues.append(f"J3 力矩反号突跳候选 {len(flips)} 次，请核对原反馈")
    if effort["valid_cycles"] != effort["command_cycles"]:
        issues.append("有指令周期缺少有效反馈，名义力矩留空")
    print("六轴 MIT 名义力矩与反馈", effort["csv"])
    print("J3 反号突跳候选", len(flips), "击球段最低合计机械功率对应样本", effort["min_run_power"])
    if effort["fault"]:
        print("故障时六轴反馈与停机前最后有效样本", effort["fault"])
    extra = dict(stage=stage, effort=effort)
    try:
        from dm_ball_vision import summarize
        if ir is None:
            folders = [p for p in (path.parent.parent / "camera").glob(f"white_{stage}_*")
                       if (p/"config.json").is_file() and (p/"timing.jsonl").is_file()
                       and (p/"config.json").stat().st_mtime <= m["ended"]
                       and (p/"timing.jsonl").stat().st_mtime >= m["started"]]
            if len(folders) != 1:
                raise ValueError(f"匹配到 {len(folders)} 场相机记录，可用 --ir 指定同场目录")
            ir = folders[0]
        vision = path.with_name(path.name.removesuffix("_live.bin") + "_vision.csv")
        extra["ir_folder"] = str(ir)
        ball = extra["ball"] = summarize(ir, vision)
        print("近碰撞时段", ball["near_face"])
        print("逐球结果", ball["per_ball"])
        if (ball["vision"]["missing_images"] or ball["timing_drops"] or ball["sequence_gaps"]
                or ball["missing_pairs"] or ball["queue_drops"]):
            issues.append("双目图像或时序有缺口")
        if ball["vision"]["arc_sent"] or ball["differing_in_volume"]:
            issues.append("请核对 arc 发送记录和常规检测重建一致性")
        expected = {"trial": 1, "A": 10}.get(stage)
        if expected is not None and ball["episodes"] != expected:
            issues.append("记录的回合数与本组计划不符")
        if ball["actual_hits"] is None:
            print("真实击球待独立计数，轨迹支持的击球数仅供参考。")
    except (ValueError, OSError, KeyError, ImportError, RuntimeError, csv.Error) as exc:
        issues.append(f"双目数据暂无法核对，{exc}")
    return extra


def is_shadow_compare(m):
    return (m.get("mode") == "shadow" and m.get("paddle_state") == "compare"
            and m.get("continuous") is True and m.get("empty_paddle") is False)


def shadow_summary(path, rows, m, ir, issues):
    """Verify paired estimates and held targets, independent of offline arc processing."""
    from dm_mit_effort import export_effort
    from rebot_lab import spec

    result = dict(effort=export_effort(path))
    effort = result["effort"]
    if effort["valid_cycles"] != effort["command_cycles"] or effort["j3_flip_candidates"]:
        issues.append("影子记录存在无效 MIT 反馈或 J3 力矩反号候选")
    # Exclude setup, settle, and exit_home. They may legitimately transition
    # between raw HOME and the offset-corrected working pose.
    held = rows[np.isin(rows[:, COLUMNS.index("phase")], [PHASES.index(p) for p in ("wait","run","home")])
                & np.isfinite(rows[:, COLUMNS.index("J1_sent_rad")])]
    home = spec.BOUNCE.DEFAULT_JOINT_POS - np.radians(m["level_offset_deg"])
    if home.shape != (6,) or not np.isfinite(home).all():
        raise ValueError("调平工作位无效")
    for key in ("goal_rad", "sent_rad"):
        actual = held[:, [COLUMNS.index(f"J{i}_{key}") for i in range(1, 7)]]
        bad = ~np.isclose(actual, home, rtol=0, atol=1e-8).all(axis=1)
        result[key+"_mismatches"] = int(bad.sum())
        if np.any(bad):
            issues.append(f"影子等球、计算或恢复阶段 {key} 偏离调平工作位 {bad.sum()} 轮")
    if np.any(held[:, [COLUMNS.index(f"J{i}_{k}") for k in ("sent_vel_rad_s","feedforward_Nm")
                       for i in range(1, 7)]] != 0):
        issues.append("影子保持阶段存在非零目标速度或前馈力矩")

    stem = path.name.removesuffix("_live.bin")

    def events(name):
        base = path.parent / f"{stem}_{name}"
        info = json.loads(base.with_suffix(".summary.json").read_text())
        with base.with_suffix(".jsonl").open() as f:
            data = [json.loads(line) for line in f]
        if (info.get("queue_drops") != 0 or info.get("error") or info.get("events") != len(data)
                or any(r["seq"] != i for i, r in enumerate(data, 1))):
            issues.append(f"{name} 记录丢失或写入错误")
        return data

    def key(r):
        return int(r["episode"]), float(r["t_sense"])

    policy = events("policy")
    paddle = events("paddle")
    pairs = {key(r):r for r in paddle if r["kind"] == "compare"}
    poses = [r for r in paddle if r["kind"] == "paddle_estimate"]
    elapsed = np.array([float(r["elapsed_ms"]) for r in poses])
    result["observer_ms_p50_p99_max"] = stats(elapsed)
    if not result["observer_ms_p50_p99_max"] or np.any(elapsed < 0):
        issues.append("缺少有效的拍面观测器计时")
    offset = m["started"] - m["monotonic"]
    feedback = {s: t+offset for s,t in zip(rows[:, COLUMNS.index("sample")], rows[:,0])}
    if len(poses) != len(pairs) or len(pairs)*2 != len(paddle) or any(
            (p["episode"],p["phase"],p["sample"]) != (q["episode"],q["phase"],q["sample"])
            or abs(feedback.get(p["sample"], np.inf)-p["t_feedback"]) > 1e-6
            or not m["started"] <= p["t_feedback"] <= p["t_read"] <= q["t_sense"] <= m["ended"]
            for p,q in zip(poses,pairs.values())):
        issues.append("拍面记录与双路 EKF 的样本或时间不对应")
    with (path.parent / f"{stem}_vision.csv").open() as f:
        vision = list(csv.DictReader(f))
    frames = [r for r in vision if r["frame"]]
    starts = {int(r["episode"]) for r in vision if r["result"] == "run_start"}
    if (not frames or any(key(r) not in pairs for r in frames)
            or not {r["episode"] for r in policy}.issubset(starts)):
        issues.append("视觉记录未与同场影子决策对齐")
    if any(r["kind"] != "policy" or r["shadow"] is not True for r in policy):
        issues.append("策略记录不是影子模式")
    diff = []
    for r in policy:
        q = pairs.get(key(r))
        if not q or q["phase"] != "run" or q["encoder"] is None or q["observer"] is None:
            continue
        a,d = np.asarray(q["encoder"]),np.asarray(q["observer"])
        if (a.shape == d.shape == (2,3) and np.isfinite([a,d]).all()
                and np.array_equal(a,[r["ball_m"],r["ball_m_s"]])):
            diff.append(d-a)
    result.update(episodes=len(starts), policy_frames=len(policy), paired_frames=len(diff),
                  vision_frames=len(frames))
    if not policy or len(diff) != len(policy) or len({key(r) for r in policy}) != len(policy):
        issues.append("缺少影子决策或同步有效的 A/D 估计，或策略输入与 A 不符")
    if diff:
        result["abs_delta_vz_m_s_p50_p99_max"] = stats(np.abs(np.asarray(diff)[:,1,2]))
    print(f"影子决策同步 A/D {len(diff)}/{len(policy)} 帧，观测器耗时 ms 中位、P99、最大",
          result["observer_ms_p50_p99_max"])
    print("等球、影子计算及恢复阶段偏离工作位的目标和已发送位置轮数",
          result["goal_rad_mismatches"], result["sent_rad_mismatches"])
    if ir is None:
        folders = [p for p in (path.parent.parent/"camera").glob("white_shadow_*")
                   if (p/"config.json").is_file() and (p/"timing.jsonl").is_file()
                   and (p/"config.json").stat().st_mtime <= m["ended"]
                   and (p/"timing.jsonl").stat().st_mtime >= m["started"]]
        if len(folders) > 1:
            issues.append("多场白板影子相机记录重叠，请用 --ir 指定")
        ir = folders[0] if len(folders) == 1 else None
    if ir is not None:
        result["ir_folder"] = str(ir)
        with (ir/"timing.jsonl").open() as f:
            keys = {(r["frame_l"], r["t_meas"]) for r in map(json.loads,f)}
        if not all((int(r["frame"]),float(r["t_exposure"])) in keys for r in frames):
            issues.append("相机帧或曝光时间不匹配")
        if (ir/"summary.json").is_file():
            camera = result["camera"] = json.loads((ir/"summary.json").read_text())
            if (camera.get("error") or camera.get("timing_error") or camera.get("queue_drops")
                    or camera.get("timing_drops") or camera.get("missing")
                    or camera["saved"] != camera["received"]):
                issues.append("相机原图或时序记录有缺口")
        else:
            issues.append("相机尚无采集汇总，待核对写入缺口")
    else:
        print("未匹配相机目录，未检查原图写入情况。可用 --ir 指定。")
    return result


SCRATCH_COUNTS = {"scratch120": 6000, "scratch120short": 84}


def report(path, usb, *, stage=None, ir=None, scratch120=False, short=False):
    rows, m, trailing = read_live(path)
    if (scratch120 or short) and m.get("mode") != ("scratch120short" if short else "scratch120"):
        raise ValueError("所选记录不是匹配的 Scratch 120 空拍，请核对首段或全段")
    scratch = m.get("mode") in SCRATCH_COUNTS
    shadow = stage == "shadow"
    if shadow:
        if not m.get("ended") or not is_shadow_compare(m):
            raise ValueError("需要已结束的带相机 shadow compare 记录")
    elif stage:
        if (not m.get("ended") or m.get("mode") != "run" or not m.get("continuous")
                or m.get("single_ball") is not (stage == "trial")):
            raise ValueError(f"需要已结束的 {stage} 组主动颠球记录")
    elif not m.get("empty_paddle") or not m.get("ended"):
        raise ValueError("需要空拍验证的 *_live.bin 及结束后的同名 JSON")
    stop = m["stop"]
    phase = rows[:, COLUMNS.index("phase")].astype(int)
    sent = np.isfinite(rows[:, COLUMNS.index("J1_sent_rad")])
    t = rows[:, 0]
    period = np.full(len(t), np.nan)
    # Same feedback-completion clock as the servo watchdog. Never bridge startup
    # queries, disable confirmation or fault snapshots.
    pair = np.flatnonzero(sent[1:] & sent[:-1]) + 1
    period[pair] = np.diff(t)[pair-1] * 1000
    age = rows[:, -6:] * 1000
    status = rows[:, [COLUMNS.index(f"J{i}_status") for i in range(1, 7)]]
    dt = period[pair]
    cycles = int(sent.sum())
    demand = m.get("servo_feedback") == "mit_demand"
    queries = m.get("mit_queries_returned") if demand else 0
    axes = m.get("mit_queries_by_axis") if demand else [0]*6
    recovered = m.get("mit_queries_recovered") if demand else 0
    replay_count = {"ball23": 422, "optical19": 360, **SCRATCH_COUNTS}.get(m.get("mode"))
    replay = replay_count is not None
    names = ("entry", "wait", "exit_home", "fold") + (("run", "home") if stage or replay else ())
    phases = {name: int(np.sum(sent & (phase == PHASES.index(name)))) for name in names}
    q_time = stop.get("empty_q_mono")
    hold_start = m.get("marks", {}).get("wait_2" if replay else "wait")
    hold_s = round(q_time-hold_start, 3) if q_time and hold_start else None
    rate = round(1000 / dt.mean(), 3) if dt.size and np.all(dt > 0) else None
    ages = {f"J{i+1}": stats(age[sent, i]) for i in range(6)}
    calls = m["mit_calls_returned"]
    rx = stop.get("session_rx")
    issues = []
    if not m["complete"] or m["recorder_error"] or m["dropped"] or trailing or len(t) != m["samples"]:
        issues.append("伺服记录不完整")
    if (not all(phases.values()) or (not stage and (hold_s is None or hold_s <= 0))
            or stop["safe_home"] != "ramp_finished"):
        issues.append("未完整记录进场、影子计算、恢复和折叠" if shadow else
                      "未完整记录进场、击球、恢复和折叠" if stage else "未完整记录进场、保持、按 q、回程折叠")
    if m.get("feedback_fault") or PHASES.index("fault") in phase or not np.all(status[sent] == 1):
        issues.append("存在伺服或电机故障")
    if (not rate or not np.isfinite(age[sent]).all() or np.any(age[sent] < 0)
            or np.any(age[sent] > 1000*m["max_age_s"]) or np.any(dt > 1000*m["loop_timeout_s"])):
        issues.append("逐轴反馈年龄或控制周期异常")
    disable_requested = stop.get("disable_requested", True if "disable_call_mono" in stop else None)
    if disable_requested is False:
        issues.append("故障停发，程序未请求失能，电机状态未知")
    elif (m["disabled_confirmed"] is not True or not len(t) or phase[-1] != PHASES.index("disable")
            or not np.all(status[-1] == 0)):
        issues.append("缺少六轴失能确认")
    if (m.get("servo_feedback") not in ("mit_only", "mit_demand") or m["mit_rounds_complete"] != cycles
            or not 0 <= calls - cycles*6 <= 6):
        issues.append("MIT 轮数或主机发送调用数异常")
    # A fault may leave the last six MIT writes and query visible on USB
    # without the corresponding successful control sample.
    sent_rounds = calls // 6
    if (not isinstance(axes, list) or len(axes) != 6 or type(queries) is not int or
            any(type(n) is not int or not 0 <= n <= sent_rounds for n in axes) or sum(axes) != queries):
        issues.append("逐轴补查计数缺失或异常")
        axes, queries = [0]*6, 0  # still inspect the capture independently
    elif type(recovered) is not int or recovered != queries:
        issues.append("控制端补查未全部恢复或缺少恢复计数")
    # Historical traces did not log a separate fault-return deadline.
    supervised = m.get("supervised_link_stop") is True and "fault_return_loop_timeout_s" in m
    if (m["kp"] != [50, 150, 150, 30, 40, 40] or m["kd"] != [3, 5, 5, 2, 3, 3]
            or m["loop_hz"] != 200 or m["tx_gap_us_env"] != "250"
            or m["max_age_s"] != .020 or m["loop_timeout_s"] != (.045 if supervised else .025)
            or (supervised and m["fault_return_loop_timeout_s"] != .025)):
        issues.append("运行配置与冻结版本不符")
    if (not rx or rx["read_errors"] or rx["bad_candidates"] or len(rx["parsed_j1_j6"]) != 6
            or any(n < cycles+q for n, q in zip(rx["parsed_j1_j6"], axes))):
        issues.append("串口计数缺失或异常")

    capture = None
    try:
        if m.get("passive_usb"):
            name = m["passive_usb"]
            if not name.startswith("passive_usb_") or Path(name).name != name or (usb and usb.name != name):
                raise ValueError("指定抓包与进场时关联的场次不符")
            usb = usb or path.parent / name
        usb = usb or matching_usb(path, m["started"], m["ended"])
        capture = summarize_usb(usb, m["started"], m["ended"])
        if scratch:
            from dm_scratch_report import stop_evidence
            try:
                states = capture["drive_status"] = stop_evidence(usb, m)
                codes = [a["status_counts"].get(13, 0) for a in states]
                print("USB 记录的 J1–J6 状态码 0xD 帧数", codes)
                if any("first_fault" in a for a in states):
                    issues.append("USB 收到驱动异常状态，见 drive_status")
                if m["disabled_confirmed"] and any(
                        a["off_minus_disable_us"] is None or a["off_minus_disable_us"] < 0 for a in states):
                    issues.append("USB 未完整核对六轴失能请求与状态返回顺序")
                if disable_requested is False and any(a["first_disable_out_us"] for a in states):
                    issues.append("程序未请求失能，但 USB 出现失能报文")
            except (ImportError, OSError, ValueError) as exc:
                issues.append(f"无法核对原始状态帧，{exc}")
        offset = m["started"] - m["monotonic"]
        confirm = stop.get("confirm_start_mono", stop.get("disable_return_mono"))
        if (not capture["events"] or not len(t) or capture["first_wall"] > offset+t[0]
                or confirm is None or capture["last_wall"] < offset+confirm):
            issues.append("USB 记录未覆盖预检到失能确认")
        if (capture["captured_drops"] != 0 or capture["errors"] or capture["short_writes"]
                or capture["out_pending"] or capture["unmatched"] or capture["in_bytes"] == 0
                or capture["out_completed_bytes"] < (calls+queries)*30):
            issues.append("USB 记录缺失或传输异常，请核对抓包")
        elif demand and "disable_call_mono" in stop and "disable_requested" not in stop:
            # Fault-return probes aren't normal servo traffic. Keep their raw capture.
            packets = [] if scratch else None
            check = capture["demand"] = demand_usb(usb, m, packets=packets)
            if check["rounds"]*6 != calls or check["queries_by_axis"] != axes:
                issues.append("伺服段 USB 轮数或逐轴补查与主机记录不符")
            elif (packets and check["rounds"] == cycles == m["mit_rounds_complete"]
                  and m["complete"] and not m["dropped"] and not m["recorder_error"]
                  and not trailing and np.array_equal(rows[:, 68], np.arange(1, m["samples"]+1))):
                from dm_scratch_report import write_packets
                capture["packets_csv"] = write_packets(path, rows[sent], packets)
            if check["rounds"] != cycles and not m.get("feedback_fault"):
                issues.append("USB 已发轮数与控制端完成轮数不符")
    except (OSError, ValueError, KeyError) as exc:
        issues.append(f"USB 暂无法核对，{exc}")

    table = path.with_suffix(".cycles.csv")
    with table.open("w", newline="") as data:
        writer = csv.writer(data)
        writer.writerow(["sample", "phase", "monotonic_s", "period_ms",
                         *[f"J{i}_age_ms" for i in range(1, 7)], *[f"J{i}_status" for i in range(1, 7)]])
        for i in range(len(t)):
            writer.writerow([int(rows[i, COLUMNS.index("sample")]), PHASES[phase[i]], t[i],
                             period[i] if np.isfinite(period[i]) else "", *age[i], *status[i]])
    result = dict(trace=str(path), cycles_csv=str(table), usb_folder=str(usb) if usb else None, issues=issues,
                  command_cycles=cycles, phase_cycles=phases, hold_s=hold_s, actual_hz=rate,
                  period_ms_p50_p99_max=stats(dt), age_ms_p50_p99_max=ages,
                  mit_calls_returned=calls, mit_tx_bytes_est=calls*30, serial_rx=rx,
                  usb=capture, feedback_fault=m["feedback_fault"], stop=stop,
                  disable_requested=disable_requested, disabled_confirmed=m["disabled_confirmed"])
    out = path.with_suffix(".report.json")
    if demand:
        result.update({k: m.get(k) for k in ("mit_queries_returned", "mit_queries_by_axis",
                                             "mit_queries_recovered")})
        print("按需补查 J1–J6", m.get("mit_queries_by_axis"), "恢复轴次", recovered)
    if replay:
        from dm_mit_effort import export_effort
        result["effort"] = effort = export_effort(path)
        print("全程 MIT 名义力矩与反馈", effort["csv"])
        if effort["j3_flip_candidates"]:
            issues.append("J3 存在反馈反号突跳候选，见六轴力矩表")
        if effort["valid_cycles"] != cycles:
            issues.append("存在缺少有效反馈的指令周期")
        if (stop.get("replay_completed") != replay_count or phases["run"] != replay_count
                or "replay_yes_mono" not in stop or m.get("frame_pair_version") != 2):
            issues.append("回放中止、授权记录不完整或版本不符")
        if scratch:
            issues.append("本分支未附本机空拍参考轨迹，未计算锁定轨迹的跟踪评分")
    if shadow:
        result.update(stage="shadow", paddle_state="compare")
        try:
            result.update(shadow_summary(path, rows, m, ir, issues))
        except (ValueError, OSError, KeyError, TypeError, csv.Error) as exc:
            issues.append(f"影子对照记录暂无法核对，{exc}")
    elif stage:
        result.update(active_summary(path, stage, m, ir, issues))
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    label = f"{stage} 组记录 {path.name}" if stage else f"空拍记录 {path.name}，保持 {hold_s} s"
    print(f"{label}，{cycles} 轮，实测 {rate} Hz")
    print("周期与六轴反馈年龄，单位 ms，依次为中位数、P99、最大值")
    print("周期", stats(dt))
    for k, v in ages.items():
        print(k, v)
    print(f"MIT 调用成功 {calls} 次，按 30 B/次折算 {calls*30} B。全程串口接收", rx)
    if capture:
        print("USB OUT 提交、成功完成、IN 实收字节", capture["out_submitted_bytes"],
              capture["out_completed_bytes"], capture["in_bytes"], "内核漏记", capture["captured_drops"])
    print("回程", stop["safe_home"], "请求失能", disable_requested,
          "六轴失能确认", m["disabled_confirmed"], "故障", m["feedback_fault"])
    print("逐轮记录", table)
    print("报告", out)
    print("需核查　" + "、".join(issues) if issues else "日志核对通过。仍需核对现场动作和实际折叠情况。")
    return int(bool(issues))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="仅汇总已结束的 MIT 记录和同场 USB 抓包")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--stage", choices=("trial", "continuous", "A", "shadow"), help="白板单球、连续会话、A 组或影子对照，默认空拍")
    mode.add_argument("--scratch120", action="store_true", help="仅匹配 Scratch 120 第 7 球空拍")
    mode.add_argument("--scratch120-short", action="store_true", help="仅匹配 Scratch 120 首段空拍")
    parser.add_argument("--ir", type=Path, help="指定同场双目原图目录，默认按时间匹配")
    parser.add_argument("--file", type=Path, help="指定 *_live.bin，默认最近一场")
    parser.add_argument("--usb", type=Path, help="指定同场 passive_usb_* 目录，默认按时间匹配")
    args = parser.parse_args()
    pattern = {None: "bounce_real_shadow_*_empty*_live.bin",
               "shadow": "bounce_real_shadow_*_j56p40d3*_live.bin",
               "trial": "bounce_real_run_*_trial*_live.bin",
               "continuous": "bounce_real_run_*_j56p40d3*_live.bin",
               "A": "bounce_real_run_*_j56p40d3*_live.bin"}[args.stage]
    if args.scratch120:
        pattern = "bounce_real_scratch120_*_live.bin"
    if args.scratch120_short:
        pattern = "bounce_real_scratch120short_*_live.bin"
    paths = (p for p in LOGS.glob(pattern) if args.stage not in ("A", "continuous") or "_trial" not in p.name)
    if args.stage == "shadow":
        paths = (p for p in paths if p.with_suffix(".json").is_file()
                 and is_shadow_compare(json.loads(p.with_suffix(".json").read_text())))
    path = args.file or max(paths,
                            key=lambda p: p.stat().st_mtime_ns, default=None)
    if path is None:
        parser.error("还没有对应记录")
    try:
        raise SystemExit(report(path, args.usb, stage=args.stage, ir=args.ir, scratch120=args.scratch120,
                                short=args.scratch120_short))
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"无法汇总记录，{exc}")
