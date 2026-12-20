"""B601-DM USB diagnostics. Default is sysfs only. MIT testing is separate from read-only queries."""
from __future__ import annotations

import argparse
import bisect
import csv
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
TTY = "/dev/ttyACM0"
BRIDGE = ("2e88", "4603", os.environ.get("DM_USB_SERIAL", "").strip())
AXES = range(1, 7)


def device():
    """No serial open. Resolve the current USB address again after a port change."""
    node = (Path("/sys/class/tty") / Path(TTY).name / "device").resolve(strict=True).parent
    ids = tuple((node / key).read_text().strip() for key in ("idVendor", "idProduct", "serial"))
    if not BRIDGE[2]:
        raise RuntimeError("请先核对本机 USB2CAN 序列号并设置 DM_USB_SERIAL")
    if ids != BRIDGE:
        raise RuntimeError(f"{TTY} 不是本次记录的 HDSC 转接器，当前为 {ids}")
    bulk = {}
    for ep in node.glob("*:*/ep_*"):
        if (ep/"type").read_text().strip() == "Bulk":
            bulk[(ep/"direction").read_text().strip()] = int((ep/"bEndpointAddress").read_text(), 16)
    if set(bulk) != {"in", "out"}:
        raise RuntimeError("未找到两个批量传输端点")
    return dict(port=node.name, controller=next(x.parent.name for x in node.parents if x.name.startswith("usb")),
                bus=int((node/"busnum").read_text()), address=int((node/"devnum").read_text()),
                serial=ids[2], bulk=bulk)


def capture_filter(dev):
    return (f"link[9] = 3 and link[11] = {dev['address']} and "
            f"(link[10] = {dev['bulk']['out']} or link[10] = {dev['bulk']['in']})")


def check_capture_context():
    # On this Ubuntu host AppArmor denied both INT and KILL from vscode to tcpdump.
    label = Path("/proc/self/attr/apparmor/current")
    if label.exists() and label.read_text().strip().partition(" ")[0] == "vscode":
        raise RuntimeError("本机 AppArmor 拒绝 VS Code 终端停止 tcpdump。请用 Ctrl+Alt+T 打开系统终端运行。"
                           "没有启动抓包或打开串口。")


def kernel_drops(log):
    found = re.search(r"(\d+) packets? dropped by kernel", log)
    return int(found[1]) if found else None


def records(stream, dev):
    # tcpdump classic pcap on this little-endian Linux host. libpcap pcap/usb.h.
    header = stream.read(24)
    if len(header) != 24 or header[:4] not in (bytes.fromhex("d4c3b2a1"), bytes.fromhex("4d3cb2a1")):
        raise ValueError("没有完整的本机 tcpdump pcap 文件头")
    size = {189: 48, 220: 64}.get(struct.unpack_from("<I", header, 20)[0])
    if size is None:
        raise ValueError("需要 USB_LINUX 或 USB_LINUX_MMAPPED 抓包")
    while prefix := stream.read(16):
        if len(prefix) != 16:
            raise ValueError("pcap 尾部不完整")
        _, _, n, wire = struct.unpack("<4I", prefix)
        if not size <= n <= 1 << 20 or n != wire:
            raise ValueError("USB 记录长度异常或抓包被截短")
        data = stream.read(n)
        if len(data) != n:
            raise ValueError("USB 报文不完整")
        tag, event, kind, ep, addr, bus, _, flag, sec, us, status, length, saved = struct.unpack_from(
            "<QcBBBHBBqiiII", data)
        if (bus, addr, kind) != (dev["bus"], dev["address"], 3) or ep not in dev["bulk"].values():
            raise ValueError("抓包混入其他地址或端点，请检查过滤条件")
        incoming = ep == dev["bulk"]["in"]
        payload = (incoming and event == b"C") or (not incoming and event == b"S")
        if payload and length and (event == b"S" or status == 0) and (flag or n-size < length or saved != length):
            raise ValueError("USB 数据载荷被截短，不能计算缺帧")
        yield (sec*1000000+us, tag, event, incoming, status, length,
               data[size:size+saved] if payload and not flag else b"")


def analyze_passive(folder, dev):
    """Summarize USB events only. The capture may start or stop mid-session."""
    events, errors = Counter(), Counter()
    with (folder/"usb.pcap").open("rb") as stream:
        for _, _, event, incoming, status, _, _ in records(stream, dev):
            key = f"{'IN' if incoming else 'OUT'} {event.decode()}"
            events[key] += 1
            if event == b"E" or (event == b"C" and status):
                errors[f"{key} {status}"] += 1
    drops = kernel_drops((folder/"tcpdump.log").read_text(errors="replace"))
    summary = dict(device=dev, events=dict(events), errors=dict(errors), captured_drops=drops)
    (folder/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(f"[旁路] {dev['port']} USB 事件 {dict(events)}，非零完成状态或提交失败 {dict(errors)}。")
    print(f"[抓包] 内核漏记事件 {drops if drops is not None else '未知'}，仅统计 USB，不判定电机状态或动作。")
    if drops is None:
        print("[注意] 缺少 tcpdump 退出统计，抓包完整性未知。")
    elif drops or not events:
        print("[注意] 存在抓包丢包或记录为空，不能据此判断通信丢帧。")
    return summary


def analyze(folder):
    dev = json.loads((folder/"device.json").read_text())
    if dev.get("experiment") == "passive":
        return analyze_passive(folder, dev)
    # Reuse the earlier serial stream parser without starting its PTY proxy.
    from dm_usb_frames import FrameParser

    compare = dev.get("experiment") == "disabled_mit_compare"
    mit_test = compare or dev.get("experiment") == "disabled_mit"
    batches = {j: [] for j in AXES}
    commands = []
    bad_status = unclassified = 0
    rx = FrameParser()
    tx = bytearray()
    sizes, completions, errors = Counter(), Counter(), Counter()
    pending = {}
    sent, replied = {j: [] for j in AXES}, {j: [] for j in AXES}
    other = short = unknown = 0
    tail_cancel = 0
    with (folder/"usb.pcap").open("rb") as stream:
        for seq, (stamp, tag, event, incoming, status, length, payload) in enumerate(records(stream, dev), 1):
            # Keep raw errors even when the only cancellations follow the last complete reply.
            if incoming and event == b"C" and status == -2 and not length:
                tail_cancel += 1
            else:
                tail_cancel = 0
            side = "IN" if incoming else "OUT"
            if event == b"S":
                if incoming:
                    continue
                if tag in pending:
                    unknown += 1
                pending[tag] = length
                sizes[length] += 1
                split = bool(tx)
                tx.extend(payload)
                while len(tx) >= 30:
                    f = tx[:30]
                    del tx[:30]
                    j = int.from_bytes(f[21:23], "little")
                    motor_id = int.from_bytes(f[13:17], "little")
                    if (f[:4] == bytes.fromhex("55aa1e03") and f[13:17] == bytes.fromhex("ff070000")
                            and f[18] == 8 and j in AXES and f[23:29] == b"\xcc"+bytes(5)):
                        sent[j].append((stamp, "split" if split else str(length)))
                        if mit_test:
                            commands.append(("query", j, stamp))
                    elif (mit_test and motor_id in AXES and f[:4] == bytes.fromhex("55aa1e03")
                          and f[18] == 8 and f[23:29] == bytes.fromhex("7ff0000007ff")):
                        # Only the disabled probe's zero-gain, zero velocity/torque request.
                        commands.append(("mit", motor_id, stamp))
                    else:
                        other += 1
                    split = False
            elif event in (b"C", b"E"):
                if status or event == b"E":
                    errors[f"{side} {event.decode()} {status}"] += 1
                if not incoming:
                    expected = pending.pop(tag, None)
                    if expected is None:
                        unknown += 1
                    elif event == b"C" and not status:
                        completions[length] += 1
                        short += int(length != expected)
                elif event == b"C" and not status:
                    for f in rx.feed(payload, stamp*1000):
                        j = f.can_id-16
                        # The legacy parser uses this label for any matching motor/feedback ID pair.
                        if j in AXES and f.classification(j, j+16) == "j4_state":
                            replied[j].append(stamp)
                            if compare:
                                batches[j].append(seq)
                            bad_status += int(f.data[0] >> 4 != 0)
                        else:
                            unclassified += 1

    # No transaction sequence number. Skip the last window of each axis.
    windows, empty = Counter(), Counter()
    for j in AXES:
        for (t0, group), (t1, _) in zip(sent[j], sent[j][1:]):
            if t1 <= t0:
                continue
            windows[group] += 1
            if bisect.bisect_left(replied[j], t0) == bisect.bisect_left(replied[j], t1):
                empty[group] += 1
    with (folder/"feedback.csv").open() as f:
        parsed = [0]*6
        result = Counter()
        for row in csv.DictReader(f):
            result[row["result"]] += 1
            for j in AXES:
                value = row[f"J{j}_parsed"]
                if not value or parsed[j-1] is None:
                    parsed[j-1] = None
                else:
                    parsed[j-1] += int(value)
    if not result:
        parsed = [None]*6
    log = (folder/"tcpdump.log").read_text(errors="replace")
    summary = dict(device=dev, out_lengths=dict(sizes), out_completed=dict(completions),
                   out_pending=len(pending), unmatched=unknown, short_writes=short, errors=dict(errors),
                   trailing_in_cancellations=tail_cancel, captured_drops=kernel_drops(log),
                   queries=[len(sent[j]) for j in AXES], other_tx=other, tx_trailing=len(tx),
                   usb_states=[len(replied[j]) for j in AXES], rx_discarded=rx.discarded,
                   rx_trailing=len(rx.buffer), sdk_parsed=parsed, rounds=dict(result),
                   windows=dict(windows), empty_windows=dict(empty))
    if compare:
        from dm_tail_report import review_tail
        summary["compare"] = review_tail(folder, summary, commands, replied, bad_status, unclassified, batches)
    elif mit_test:
        from dm_mit_probe import review_mit
        summary["mit"] = review_mit(folder, summary, commands, replied, bad_status, unclassified)
    (folder/"summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False)+"\n")
    print(f"[USB] 路径 {dev['port']}，OUT 提交长度和次数 {dict(sizes)}，完成 {dict(completions)}")
    print(f"[逐轴] 查询 {summary['queries']}，USB 状态 {summary['usb_states']}，SDK 解析 {parsed}")
    if not mit_test:
        print(f"[间隔] 同轴两次查询间无回复，按提交块长度统计 {dict(empty)}，窗口数 {dict(windows)}")
    print(f"[抓包] 非零完成状态或提交失败 {dict(errors)}，其中末尾取消 IN {tail_cancel} 次，"
          f"内核漏记抓包事件 {summary['captured_drops']}，明细 {folder/'summary.json'}")
    if (not sizes or summary["captured_drops"] != 0 or sum(errors.values()) != tail_cancel or
            pending or short or unknown or not result or
            other or tx or rx.discarded or rx.buffer):
        print("[注意] 抓包为空、完整性未确认或含预期之外的载荷，不能据此判断丢帧。")
    return summary


def record(seconds, dev, *, disabled_mit=False, passive=False, compare=False, demand_only=False):
    if os.geteuid() == 0:
        raise RuntimeError("请以普通用户运行，仅加载 usbmon 和抓包需要 sudo")
    check_capture_context()
    if passive:
        return capture(seconds, dev, "passive_usb", dict(dev, experiment="passive", seconds=seconds),
                       f"[旁路] 仅记录 USB {seconds} 秒，不打开串口，不发送指令。", None)
    os.environ.update(REBOT_ARM="dm", OPENBLAS_NUM_THREADS="1", MOTORBRIDGE_TX_GAP_US="250",
                      MOTORBRIDGE_LIB=str(ROOT/".local/dm_pair/libmotor_abi.so"))
    sys.path.insert(0, str(ROOT/"real"))
    from read_joints import feedback_test, spec
    from dm_monitored import require_age_abi
    import yaml

    abi = require_age_abi(pairs=compare or demand_only)
    cfg = yaml.safe_load(spec.HW_YAML.read_text())
    if cfg["channel"] != TTY or [j["motor_id"] for j in cfg["joints"]] != list(AXES):
        raise RuntimeError("当前 DM 配置与本次六轴通信测试不匹配")
    run_test = feedback_test
    prefix = "usb"
    compare = compare or demand_only
    disabled_mit = disabled_mit or compare
    if disabled_mit:
        from dm_mit_probe import disabled_mit_test
        from dm_feedback import PROBE_AFTER_S, LAST_TX_OBSERVE_S
        if (not sys.stdin.isatty() or spec.ARM != "dm" or cfg["arm_control_mode"] != "mit" or
                [str(j["model"]) for j in cfg["joints"]] != ["4340P"]*3 + ["4310"]*3):
            raise RuntimeError("需要交互终端和本机 DM 六轴 MIT 配置")
        print(f"[失能 MIT 测试] {seconds} 秒，200 Hz，间隔 250 µs。此项会发送控制帧。"
              "开头查询六轴，确认状态 0 后发送零增益、零给定前馈 MIT。不发使能、切模式或回零。")
        if compare:
            plan = "预检 J6 在前、J1 最后，正式段仅按需查询。" if demand_only else "轮换纯 MIT、末尾查 J1、按需查询。"
            print(f"[末帧对照] {plan}按需组在轮首 {PROBE_AFTER_S*1000:g} ms 后且末轴发送返回至少 "
                  f"{LAST_TX_OBSERVE_S*1000:g} ms 后各缺失轴仅查一次。"
                  "补查须收齐两条回复。原反馈期限不变，故障即止，不重试。")
        if input("已稳固支撑，确认六轴失能、工作区清空且急停可用？[输入 yes] ").strip() != "yes":
            print("已取消，未打开串口。")
            return
        prefix = "mit_usb"
        run_test = disabled_mit_test
    metadata = dict(dev, experiment="disabled_mit", seconds=seconds, loop_hz=200,
                    tx_gap_us=250, abi=abi) if disabled_mit else dev
    if compare:
        from functools import partial
        prefix = "mit_demand_usb" if demand_only else "mit_compare_usb"
        run_test = partial(disabled_mit_test, compare=True, demand_only=demand_only)
        metadata.update(experiment="disabled_mit_compare", probe_after_ms=PROBE_AFTER_S*1000,
                        last_tx_observe_ms=LAST_TX_OBSERVE_S*1000, demand_only=demand_only)
    label = "[失能 MIT]" if disabled_mit else "[只读] 仅查询失能的 J1–J6，目标 200 Hz，间隔 250 µs。"
    return capture(seconds, dev, prefix, metadata, label, run_test)


def active_passive(logs, minimum_s, *, expected=None):
    """Match a listening, time-limited passive capture without opening the serial port."""
    dev = device()
    matches = []
    for marker in logs.glob("passive_usb_*/.recording"):
        folder = marker.parent
        try:
            info = json.loads(marker.read_text())
            meta = json.loads((folder/"device.json").read_text())
            remaining = info["until"] - time.monotonic()
            owner = Path("/proc")/str(info["pid"])/"fd"/str(info["fd"])
            log = (folder/"tcpdump.log").read_text(errors="replace")
            if (meta.get("experiment") == "passive" and all(meta.get(k) == v for k, v in dev.items())
                    and owner.samefile(folder/"usb.pcap") and "listening on" in log
                    and kernel_drops(log) is None and 0 < remaining <= meta["seconds"]):
                matches.append((folder.name, remaining))
        except (OSError, ValueError, KeyError, TypeError):
            continue  # capture ended, or a stale marker from an interrupted process
    if len(matches) != 1:
        raise ValueError(f"找到 {len(matches)} 个本转接器的在录 USB 旁路，需要唯一一场。请核对抓包终端。")
    name, remaining = matches[0]
    if expected is not None and name != expected:
        raise ValueError("进场前 USB 记录场次已改变")
    if remaining < minimum_s:
        raise ValueError(f"USB 旁路仅余 {remaining:.0f} 秒，无法覆盖本次空拍计划")
    print(f"[USB] {name} 正在记录，剩余约 {int(remaining)} 秒。", flush=True)
    return name


def capture(seconds, dev, prefix, metadata, label, run_test):
    passive = run_test is None
    folder = ROOT/"logs/bounce"/datetime.now().strftime(f"{prefix}_{dev['port']}_%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    (folder/"device.json").write_text(json.dumps(metadata, indent=2)+"\n")
    print(f"{label} 记录 {folder}", flush=True)
    print("[USB] sudo 只用于加载 usbmon 和运行限时抓包。", flush=True)
    subprocess.run(["sudo", "/usr/sbin/modprobe", "usbmon"], check=True)
    # Only read the pcap after tcpdump exits. Buffer disk writes instead of flushing
    # once per USB submission/completion, about 4,800 writes/s at the target rate.
    command = ["sudo", "-n", "/usr/bin/timeout", "-s", "INT", "-k", "4", str(seconds+15),
               "/usr/bin/tcpdump", "-i", f"usbmon{dev['bus']}", "-nn", "-s", "0",
               "-B", "4096", "-w", "-", capture_filter(dev)]
    err = folder/"tcpdump.log"
    summary = None
    with (folder/"usb.pcap").open("xb") as pcap, err.open("xb") as log:
        proc = subprocess.Popen(command, stdout=pcap, stderr=log, env={**os.environ, "LC_ALL":"C"})
        try:
            start = time.monotonic()
            while b"listening on" not in err.read_bytes():
                if proc.poll() is not None or time.monotonic()-start > 8:
                    raise RuntimeError(f"未开始抓包，没有打开串口。{err.read_text(errors='replace')}")
                time.sleep(.05)
            if proc.poll() is not None or device() != dev:
                raise RuntimeError("设备地址变化或抓包已退出，没有打开串口")
            if passive:
                (folder/".recording").write_text(json.dumps(dict(
                    pid=os.getpid(), fd=pcap.fileno(), until=time.monotonic()+seconds)))
            print("[USB] 已开始记录转接器收发。", flush=True)
            if passive:
                try:
                    proc.wait(timeout=seconds)
                except subprocess.TimeoutExpired:
                    pass
                else:
                    raise RuntimeError(f"抓包提前退出，日志 {err}")
                finally:
                    (folder/".recording").unlink(missing_ok=True)
            else:
                run_test(seconds, folder/"feedback.csv")
        finally:
            time.sleep(.25)
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                rc = proc.wait(timeout=6) if passive else proc.wait()
            except subprocess.TimeoutExpired as exc:
                raise RuntimeError(f"抓包进程未按时退出，日志 {err}") from exc
            # sudo/timeout may exit while tcpdump is still alive. Only its own
            # final statistics establish that it reached normal termination.
            drops = kernel_drops(err.read_text(errors="replace"))
            finished = drops is not None
            if passive:
                clean_exit = finished and rc in (0, -signal.SIGINT, 128+signal.SIGINT)
                if not clean_exit:
                    print(f"[注意] 抓包正常退出未确认，退出码 {rc}，日志 {err}", flush=True)
                if drops:
                    print(f"[注意] 内核漏记 {drops} 个 USB 事件，抓包不完整，不能据此判断通信丢帧。", flush=True)
            elif (folder/"feedback.csv").exists():
                if not finished:
                    print("[抓包] 未收到 tcpdump 退出统计，可能仍在运行。"
                          "请在系统终端用 ps -C tcpdump -o pid,args 核对本次设备地址。", flush=True)
                try:
                    summary = analyze(folder)
                except Exception as exc:
                    print(f"[抓包分析失败] {exc}，请保留 {folder}")
        if not finished:
            raise RuntimeError(f"抓包退出未确认，设备地址 {dev['address']}，日志 {err}")
        if passive:
            if not clean_exit or drops:
                raise RuntimeError(f"旁路抓包异常或不完整，已保留 {folder}")
            if pcap.tell() <= 24:
                print("[注意] 本次未记录到 USB 事件。")
            print(f"[旁路结束] 内核漏记 0 个 USB 事件。可用 --analyze {folder} 统计。")
        elif metadata.get("experiment") == "disabled_mit_compare":
            if not summary or not summary["compare"]["verified"]:
                raise RuntimeError(f"末帧收发未完整核对，保留记录 {folder}，不重试")
        elif metadata.get("experiment") == "disabled_mit" and (summary is None or not summary["mit"]["verified"]):
            if summary and summary["mit"]["sdk_verified"] and summary["captured_drops"]:
                raise RuntimeError(f"SDK 逐轮收齐，USB 抓包漏记事件，无法完整复核。已保留 {folder}")
            raise RuntimeError(f"纯 MIT 收发未核对通过，已保留 {folder}")


def main():
    cli = argparse.ArgumentParser(description="默认只读 USB 设备信息，不打开串口", allow_abbrev=False)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--read-only-s", type=int, help="失能状态下进行一次只读查询和 USB 抓包，单位秒")
    mode.add_argument("--disabled-mit-s", type=int, help="六轴已失能时发送零增益 MIT 并抓包，单位秒，需现场确认")
    mode.add_argument("--compare-mit-s", type=int, help="六轴已失能，轮换纯 MIT、末尾查询和缺失轴按需查询。总秒数，需现场确认")
    mode.add_argument("--demand-mit-s", type=int, help="失能状态下隔离旧 J1，单测按需查询。总秒数，需现场确认")
    mode.add_argument("--passive-s", type=int, help="仅旁路抓取 HDSC 的 USB 收发，单位秒，不打开串口")
    mode.add_argument("--analyze", type=Path, help="仅复算已有抓包目录")
    args = cli.parse_args()
    if args.analyze:
        analyze(args.analyze)
    elif args.passive_s is not None:
        if args.passive_s <= 0:
            cli.error("请指定正整数秒数")
        record(args.passive_s, device(), passive=True)
    elif args.demand_mit_s is not None:
        if args.demand_mit_s <= 0:
            cli.error("请指定正整数秒数")
        record(args.demand_mit_s, device(), demand_only=True)
    elif args.compare_mit_s is not None:
        if args.compare_mit_s <= 0:
            cli.error("请指定正整数秒数")
        record(args.compare_mit_s, device(), compare=True)
    elif args.disabled_mit_s is not None:
        if args.disabled_mit_s <= 0:
            cli.error("请指定正整数秒数")
        record(args.disabled_mit_s, device(), disabled_mit=True)
    elif args.read_only_s is not None:
        if args.read_only_s <= 0:
            cli.error("请指定正整数秒数")
        record(args.read_only_s, device())
    else:
        print(json.dumps(device(), indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit(130)
    except Exception as exc:
        raise SystemExit(f"[中止] {exc}")
