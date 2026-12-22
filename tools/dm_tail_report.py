"""Correlate disabled MIT rounds and their optional tail queries with saved USB events."""
from bisect import bisect_left
from collections import Counter
import csv
import json

import numpy as np

AXES = range(1, 7)
MODES = ("pure", "tail", "demand")


def _stats(numbers):
    return np.percentile(numbers, [50, 99, 100]).round(4).tolist() if numbers else []


def _phase():
    return dict(rounds=0, query_rounds=0, queries=[0]*6, sdk_ok=0, matched=0,
                unresolved=0, sdk_missing=[0]*6, sdk_extra=[0]*6, usb_missing=[0]*6,
                usb_extra=[0]*6, query_without_pair=0, query_shared_in=0, over_5ms=0,
                first_six_ms=[], wait_ms=[], usb_first_six_ms=[])


def review_tail(folder, usb, commands, replied, bad_status, unclassified, batches) -> dict:
    """Check counts and causal order locally. No DM packet identifies its request uniquely."""
    with (folder/"feedback.csv").open() as f:
        rows = list(csv.DictReader(f))
    isolated = usb["device"].get("demand_only", False)
    modes = ("demand",) if isolated else MODES
    phases = {k: _phase() for k in ("precheck", *modes)}
    precheck = {}
    n = max(len(rows)-1, 0)
    complete = (folder/"mit_complete").is_file() and n >= len(modes)
    starts = [round(float(row["wall_s"])*1e6) for row in rows]
    tx_times = [t for _, _, t in commands]
    if any(b <= a for a, b in zip(starts, starts[1:])):
        raise ValueError("轮首时间未递增，无法逐轮核对 USB 报文")
    if any(len(replied[j]) != len(batches[j]) for j in AXES):
        raise ValueError("USB 回复与 IN 事件序号数量不一致")
    indexed = [tx_times, *[replied[j] for j in AXES]]
    if any(b < a for stamps in indexed for a, b in zip(stamps, stamps[1:])):
        raise ValueError("USB 事件时间倒退，无法逐轮核对")
    before = sum(bisect_left(stamps, starts[0]) for stamps in indexed) if starts else len(commands)
    order_ok = sdk_ok = bool(rows)
    usb_ok = not (before or bad_status or unclassified or usb["other_tx"] or usb["tx_trailing"]
                  or usb["out_pending"] or usb["unmatched"] or usb["short_writes"]
                  or usb["rx_discarded"] or usb["rx_trailing"] or usb["captured_drops"] != 0
                  or sum(usb["errors"].values()) != usb["trailing_in_cancellations"])
    evidence = folder/"tail_events.jsonl"
    with evidence.open("w") as out:
        for i, row in enumerate(rows):
            mode = row["phase"]
            expected = modes[(i-1) % len(modes)] if i else "precheck"
            if mode not in phases:
                raise ValueError(f"第 {i} 轮测试方式未知 {mode}")
            phase = phases[mode]
            phase["rounds"] += 1
            query_ms = {j: float(row[f"J{j}_query_ms"]) for j in AXES if row[f"J{j}_query_ms"]}
            query = list(query_ms)
            valid_plan = mode == expected and (
                (mode == "demand" and all(t >= 3 for t in query_ms.values()))
                or (mode == "tail" and query == [1]) or (mode in ("precheck", "pure") and not query))
            order = (6, 2, 3, 4, 5, 1) if isolated and not i else AXES
            plan = [("query" if not i else "mit", j) for j in order] + [("query", j) for j in query]
            start = starts[i]
            # Anchor every window independently, including the last, so a hole cannot shift later rounds.
            end = starts[i+1] if i+1 < len(starts) else float("inf")
            tx = commands[bisect_left(tx_times, start):bisect_left(tx_times, end)]
            ordered = valid_plan and [(kind, j) for kind, j, _ in tx] == plan
            sent = {j: [] for j in AXES}
            for _, j, t in tx:
                sent[j].append(t)
            rx = {}
            for j in AXES:
                left, right = bisect_left(replied[j], start), bisect_left(replied[j], end)
                rx[j] = list(zip(replied[j][left:right], batches[j][left:right]))

            wait = float(row["wait_ms"])
            first = float(row["first_six_ms"]) if row.get("first_six_ms") else None
            phase["query_rounds"] += int(bool(query))
            parsed = [int(row[f"J{j}_parsed"]) if row[f"J{j}_parsed"] else None for j in AXES]
            need = [1 + int(j in query) for j in AXES]
            early = 0
            if isolated and not i:
                early = int(row.get("early_J1") or 0)
                precheck = dict(early_J1=early, tx=tx, rx_us_and_in_event=rx)
                need[0] += early
                if early:
                    ordered = (early == 1 and ordered and len(rx[1]) == 2
                               and start <= rx[1][0][0] < sent[1][0])
            order_ok &= ordered
            host = (valid_plan and row["result"] == "ok" and parsed == need
                    and row["bad_candidates"] == row["read_errors"] == "0"
                    and row["rx_bytes"] == str(16*sum(need))
                    and all(row[f"J{j}_status"] == "0" for j in AXES))
            wire = ordered
            no_pair = []
            for j, count in zip(AXES, need):
                k = j-1
                phase["queries"][k] += int(j in query)
                if parsed[k] is not None:
                    phase["sdk_missing"][k] += max(0, count-parsed[k])
                    phase["sdk_extra"][k] += max(0, parsed[k]-count)
                phase["usb_missing"][k] += max(0, count-len(rx[j]))
                phase["usb_extra"][k] += max(0, len(rx[j])-count)
                # A second reply before its query cannot be attributed to that query.
                returned = rx[j][early:] if j == 1 else rx[j]
                good = (len(rx[j]) == count and len(sent[j]) == len(returned) and
                        all(t < r <= start + wait*1000 + 1 for (r, _), t in zip(returned, sent[j])))
                wire &= good
                if j in query and (not good or parsed[k] != 2):
                    no_pair.append(j)
            sdk_ok &= host
            usb_ok &= wire
            phase["sdk_ok"] += int(host)
            paired = host and wire
            phase["matched"] += int(paired)
            phase["unresolved"] += int(not paired)
            phase["query_without_pair"] += int(bool(no_pair))
            if host:
                phase["wait_ms"].append(wait)
                phase["over_5ms"] += int(wait > 5)
                if first is not None:
                    phase["first_six_ms"].append(first)
            # Same IN event, not just a coincident timestamp. This is evidence of batching,
            # not proof that the query caused any earlier motor reply to be released.
            shared = {}
            if paired:
                first_current = max(rx[j][early if j == 1 else 0][0] for j in AXES)
                phase["usb_first_six_ms"].append((first_current-start)/1000)
                for j in query:
                    batch = rx[j][-1][1]
                    axes = [a for a in AXES if rx[a][0][1] == batch]
                    if axes:
                        shared[j] = axes
                phase["query_shared_in"] += int(bool(shared))
            if not paired or shared or (mode == "demand" and query) or wait > 5:
                event = dict(round=i, phase=mode, wall_s=row["wall_s"], result=row["result"],
                             wait_ms=wait, first_six_ms=first, sdk_ok=host, parsed=parsed,
                             query_ms=query_ms, query_without_pair=no_pair, query_shared_in=shared,
                             ordered=ordered, usb_round_ok=wire, tx=tx, rx_us_and_in_event=rx)
                out.write(json.dumps(event, ensure_ascii=False)+"\n")

    for mode, phase in phases.items():
        for key in ("wait_ms", "first_six_ms", "usb_first_six_ms"):
            phase[key] = _stats(phase[key])
        if mode != "precheck":
            print(f"[{mode}] {phase['rounds']} 轮，SDK 等齐 {phase['sdk_ok']}，逐轮核对相符 {phase['matched']}，"
                  f"未决 {phase['unresolved']}，查询 {phase['query_rounds']} 轮，查询后合包 {phase['query_shared_in']} 轮，"
                  f"首齐 / 全齐 P50、P99、最大值（ms） {phase['first_six_ms']} / {phase['wait_ms']}")
    span = float(rows[-1]["elapsed_s"]) if n else 0.
    duration = usb["device"].get("seconds")
    covered = duration is None or (n >= 2 and float(rows[1]["elapsed_s"]) < .005 and
                                    span + max(.005, float(rows[-1]["wait_ms"])/1000) + .005 >= duration)
    sdk_verified = complete and covered and sdk_ok
    if precheck:
        print(f"[预检] 发出本次 J1 查询前隔离 {precheck['early_J1']} 帧 J1，详见 compare.precheck")
    if not phases["demand"]["query_rounds"]:
        print("[按需] 没有触发补查，不能判定按需查询有效。")
    if usb["captured_drops"] != 0:
        print("[抓包] 有漏记或缺少退出统计。局部匹配不代表全程核对通过，缺帧不能认定为设备丢包。")
    print(f"[逐轮证据] {evidence}")
    return dict(complete=complete, covered=covered, sdk_ok=sdk_ok, sdk_verified=sdk_verified,
                usb_ok=usb_ok, verified=sdk_verified and usb_ok, order_ok=order_ok,
                rounds=n, span_s=span, hz=round((n-1)/span, 3) if n > 1 and span > 0 else None, precheck=precheck,
                tx_frames=sum(kind == "mit" for kind, _, _ in commands), before_precheck=before,
                nonzero_status=bad_status, unclassified_rx=unclassified, phases=phases)
