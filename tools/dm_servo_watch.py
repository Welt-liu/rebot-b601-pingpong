#!/usr/bin/env python3
"""Read-only trace viewer. --file shows one snapshot. --folder follows the newest trace."""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from dm_vibration_report import FREEZE_S, MAX_GAP_S, phase_name, read_live, trace_notes

ROOT = Path(__file__).resolve().parents[1]


def _value(x, digits=0):
    return f"{x:.{digits}f}" if np.isfinite(x) else "—"


def snapshot(path):
    """A recently written file may contain old cached feedback, even while growing."""
    path = Path(path)
    rows, meta, trailing = read_live(path, limit=600)
    age = time.time() - path.stat().st_mtime
    delay = time.perf_counter() - rows[-1, 0] if len(rows) else None
    if meta.get("complete"):
        state = "记录已关闭，历史快照，完整性未知"
    elif not 0 <= age <= 1 or (delay is not None and not 0 <= delay <= 1):
        state = "记录已过期或时钟不匹配"
    else:
        state = "文件快照，未证实仍在更新"
    lines = [f"{path.name}  {state}  距文件修改 {age:.2f} s", *trace_notes(rows, meta)]
    if trailing:
        lines.append(f"忽略未写完的末行 {trailing} 字节")
    if not len(rows):
        return "\n".join(lines + ["暂无完整样本。"])
    x = rows[-1]
    lines.append(f"末阶段 {phase_name(x[67])}  样本 {_value(x[68])}  距采样 {delay:.3f} s")
    if not np.isfinite(x[7:25]).all():
        lines.append("末帧反馈不完整。")
    elif len(rows) > 1:
        dt = np.diff(rows[:, 0])
        breaks = (np.diff(rows[:, 7:25], axis=0) != 0).any(axis=1) | (dt > MAX_GAP_S) | (dt <= 0)
        last = np.flatnonzero(breaks)
        repeated = x[0] - rows[last[-1] + 1 if len(last) else 0, 0]
        if repeated >= FREEZE_S:
            decoded = ("max_age_s" in meta and len(x) == 75
                       and ((x[69:75] >= 0) & (x[69:75] < repeated)).all())
            detail = "期间六轴均有新解码。" if decoded else "不能据此判定稳定。"
            lines.append(f"全组反馈同值至少 {repeated:.3f} s，{detail}")
    ages = x[69:75] * 1000 if len(x) == 75 else np.full(6, np.nan)
    if not np.isfinite(ages).all() or (ages < 0).any():
        lines.append("有轴缺少有效 SDK 解码年龄。")
    limit = 1000 * float(meta.get("max_age_s", .15))
    if (ages > limit).any():
        lines.append(f"采样时有轴 SDK 解码年龄已超过 {limit:g} ms。")
    if "kp" in meta and "kd" in meta:
        gains = "，".join(f"J{i+1} Kp={p:g} Kd={d:g}"
                          for i, (p, d) in enumerate(zip(meta["kp"], meta["kd"])) if 3 <= i <= 5)
        lines.append(f"{gains}，逐轴反馈时限 {limit:g} ms。")
    # Display excursions so the 2 Hz terminal refresh does not hide fast oscillations.
    recent = rows[(rows[:, 0] >= x[0] - .5) & (rows[:, 67] == x[67])]
    if len(recent) >= 5 and np.isfinite(recent[:, [4, 10, 16]]).all():
        pp = np.ptp(recent[:, [4, 10, 16]], axis=0)
        lines.append(f"J4 近 {x[0]-recent[0,0]:.2f} s 峰峰值 目标 {np.degrees(pp[0]):.3f}°"
                     f" 反馈 {np.degrees(pp[1]):.3f}° 力矩 {pp[2]:.3f} Nm，包含正常动作。")
    lines.append("轴    目标°    反馈°    误差°   力矩Nm 转子°C  速度rad/s MOS°C 状态码 年龄ms")
    for i in range(6):
        target, q = np.degrees(x[1+i]), np.degrees(x[7+i])
        lines.append(f"J{i+1} {_value(target, 3):>8} {_value(q, 3):>8} {_value(target-q, 3):>8}"
                     f" {_value(x[13+i], 3):>8} {_value(x[19+i]):>6} {_value(x[43+i], 3):>10}"
                     f" {_value(x[49+i]):>5} {_value(x[55+i]):>6} {_value(ages[i], 1):>7}")
    lines.append("年龄为采样时距最近一次 SDK 解码的毫秒数。仅查看文件，无法确认当前电机状态。")
    return "\n".join(lines)


def watch(folder, seconds):
    deadline = time.monotonic() + seconds
    previous = None
    while time.monotonic() < deadline:
        try:
            path = max(folder.glob("*_live.bin"), key=lambda p: p.stat().st_mtime_ns, default=None)
            text = snapshot(path) if path else f"{folder}  等待 *_live.bin"
        except (OSError, ValueError) as exc:
            text = f"文件暂不可读，{exc}"
        if text != previous:
            if sys.stdout.isatty():
                print("\033[2J\033[H", end="")
            print(text, flush=True)
            previous = text
        time.sleep(0.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    where = ap.add_mutually_exclusive_group()
    where.add_argument("--file", type=Path, help="只显示该 *_live.bin 最新完整帧")
    where.add_argument("--folder", type=Path, default=ROOT / "logs/bounce")
    ap.add_argument("--seconds", type=float, default=7200, help="目录监测时长")
    args = ap.parse_args()
    try:
        if args.file:
            print(snapshot(args.file))
        else:
            watch(args.folder, args.seconds)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
