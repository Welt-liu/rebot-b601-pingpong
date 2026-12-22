#!/usr/bin/env python3
"""Offline J1–J6 analysis of *_servo.npz or a snapshot of *_live.bin.

    python tools/dm_vibration_report.py logs/bounce/bounce_real_*_servo.npz
    python tools/dm_vibration_report.py path/to/run_live.bin --json

Times are relative to the first saved servo sample. A constant sent target
can include settling. Peak-to-peak excursion includes that motion. Separate
sinusoidal fits identify periodic components during those holds. All cutoffs
are offline screening parameters. No motor library or control code is loaded.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "real"))
from dm_telemetry import COLUMNS, PHASES, ROW  # noqa: E402


PHASE = ("初始", "进场", "准备", "等确认", "稳定", "等球", "颠球", "恢复", "退至HOME", "折叠",
         "使能前", "使能后", "故障", "失能阶段")
FREEZE_S = 0.15
MAX_GAP_S = 0.05
MIN_PP_DEG = 0.08  # about four 0.022-degree encoder steps
MIN_FIT = 0.35


def read_live(path, limit=None):
    """Read complete rows from one snapshot. The watcher only needs a bounded tail."""
    path = Path(path)
    if path.suffix != ".bin":
        raise ValueError("请指定 *_live.bin 文件")
    try:
        meta = json.loads(path.with_suffix(".json").read_text())
        if not isinstance(meta, dict):
            raise ValueError("invalid trace metadata")
    except (OSError, ValueError):
        meta = {"header_error": "无有效 JSON，按当前格式读取，记录状态未知"}
    width = len(COLUMNS)
    fmt = meta.get("format", ROW.format)
    if fmt == "<69d":
        width = 69
    elif fmt != ROW.format:
        raise ValueError(f"不支持的记录格式 {fmt}")
    with path.open("rb") as stream:
        n, trailing = divmod(stream.seek(0, 2), width * 8)
        count = min(n, limit) if limit is not None else n
        stream.seek((n - count) * width * 8)
        rows = np.fromfile(stream, dtype="<f8", count=count * width)
    if len(rows) != count * width:
        raise ValueError("读取过程中记录文件被截断")
    return rows.reshape(count, width), meta, trailing


def trace_notes(rows, meta):
    notes = []
    if meta.get("header_error"):
        notes.append(meta["header_error"])
    if meta.get("feedback_fault"):
        notes.append(f"[FAULT] {meta['feedback_fault']}")
    if meta.get("disabled_confirmed") is False:
        notes.append("[FAULT] 未确认六轴失能状态。")
        stop = meta.get("stop", {})
        if stop.get("disable_error"):
            notes.append(f"[FAULT] 失能调用异常，{stop['disable_error']}")
        if stop.get("confirm_error"):
            notes.append(f"[FAULT] 失能确认失败，{stop['confirm_error']}")
    if meta.get("recorder_error") or meta.get("dropped"):
        notes.append(f"[TRACE] 记录异常 {meta.get('recorder_error') or ''} 丢帧 {meta.get('dropped', 0)}")
    if len(rows) and (rows[:, 67] == 12).any():
        notes.append("[FAULT] 记录中出现 fault 阶段")
    return notes


def phase_name(value):
    return PHASES[int(value)] if value in range(len(PHASES)) else "unknown"


def _runs(split):
    edges = np.r_[0, np.flatnonzero(split) + 1, len(split) + 1]
    return zip(edges[:-1], edges[1:])


def _fit(t, y, hz):
    """Sinusoid peak-to-peak amplitude and fraction of detrended variance explained."""
    angle = 2 * np.pi * hz * t
    trend = np.column_stack((np.ones_like(t), t))
    model = np.column_stack((trend, np.sin(angle), np.cos(angle)))
    coef = np.linalg.lstsq(model, y, rcond=None)[0]
    residual = y - model @ coef
    detrended = y - trend @ np.linalg.lstsq(trend, y, rcond=None)[0]
    power = detrended @ detrended
    score = max(0.0, 1 - (residual @ residual) / power) if power > 1e-16 else 0.0
    return float(2 * np.hypot(*coef[-2:])), float(score)


def _periodic(t, q, torque):
    """Short windows allow frequency drift. Longer windows resolve slower oscillation."""
    peaks = [None] * 6
    for width in (0.5, 2.0):
        # Include the last complete window even if the file ends mid-stride.
        last = t[-1] - width
        if last < t[0] - np.median(np.diff(t)) * 1.1:
            continue
        for start in np.r_[np.arange(t[0], last, width / 2), max(t[0], last)]:
            a, b = np.searchsorted(t, (start, start + width + 1e-9))
            if b - a < 24:
                continue
            tt = t[a:b] - t[a]
            yy = q[a:b]
            axes = np.flatnonzero(np.ptp(yy, axis=0) >= MIN_PP_DEG)
            if not len(axes):
                continue
            # Use a uniform grid only to locate spectral peaks. Fit original
            # timestamps and amplitudes so interpolation does not attenuate them.
            grid = np.linspace(0, tt[-1], len(tt))
            values = np.column_stack([np.interp(grid, tt, yy[:, j]) for j in axes])
            trend = np.column_stack((np.ones_like(grid), grid))
            values -= trend @ np.linalg.lstsq(trend, values, rcond=None)[0]
            nfft = 8 * len(tt)
            hz = np.fft.rfftfreq(nfft, grid[1])
            band = (hz >= 4 / width) & (hz <= min(80.0, 0.4 / grid[1]))
            if not band.any():
                continue
            spectrum = abs(np.fft.rfft(values * np.hanning(len(tt))[:, None], nfft, axis=0))
            freqs = hz[band][np.argmax(spectrum[band], axis=0)]
            for j, freq in zip(axes, freqs):
                pp, fit = _fit(tt, yy[:, j], freq)
                if fit < MIN_FIT or pp < MIN_PP_DEG:
                    continue
                if peaks[j] and pp * fit <= peaks[j]["pp_deg"] * peaks[j]["fit"]:
                    continue
                peak = dict(hz=float(freq), pp_deg=pp, fit=fit,
                            start_s=float(t[a]), end_s=float(t[b - 1]))
                if torque is not None:
                    peak["torque_pp_nm"], peak["torque_fit"] = _fit(tt, torque[a:b, j], freq)
                peaks[j] = peak
    return peaks


def analyze_loop(loop, phases=None, ages=None):
    """Analyze numeric [time, sent(6), q(6), optional torque(6), rotor(6)]."""
    loop = np.asarray(loop, dtype=float)
    if loop.ndim != 2 or loop.shape[1] < 13:
        raise ValueError("need a matrix with at least 13 columns")
    t = loop[:, 0] - (loop[0, 0] if len(loop) else 0)
    if not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError("servo timestamps must be finite and strictly increasing")
    sent, q = loop[:, 1:7], np.degrees(loop[:, 7:13])
    has_torque = loop.shape[1] >= 19
    cols = 25 if loop.shape[1] >= 25 else (19 if has_torque else 13)
    valid = np.isfinite(loop[:, 7:cols]).all(axis=1)
    commanded = np.isfinite(sent).all(axis=1)
    gaps = np.diff(t) > MAX_GAP_S
    split = gaps | ~valid[1:] | ~valid[:-1]

    def interval(a, b):
        span = dict(start_s=float(t[a]), end_s=float(t[b - 1]),
                    duration_s=float(t[b - 1] - t[a]), rows=int(b - a))
        span["last_error_deg"] = (np.degrees(sent[b - 1]) - q[b - 1]).tolist() if commanded[b - 1] else None
        if phases is not None:
            ids = dict.fromkeys(int(i) for i in phases[a:b] if np.isfinite(i))
            span["phases"] = [PHASE[i] if 0 <= i < len(PHASE) else str(i) for i in ids]
        return span

    freezes, holds = [], []
    frozen = np.zeros(len(t), dtype=bool)
    # Position alone can stay unchanged during a healthy hold. Repeated
    # feedback across all axes including torque is evidence of a stale cache.
    if has_torque and len(t):
        changed = (np.diff(loop[:, 7:cols], axis=0) != 0).any(axis=1)
        for a, b in _runs(split | changed):
            duration = t[b - 1] - t[a]
            if duration >= FREEZE_S:
                # Freshly decoded identical data must not be classed as a frozen SDK cache.
                if ages is not None and ((ages[b-1] >= 0) & (ages[b-1] < duration)).all():
                    continue
                freezes.append(interval(a, b))
                frozen[a:b] = True
    moving = (np.abs(np.diff(sent, axis=0)) > 1e-9).any(axis=1)
    moving |= ~commanded[:-1] | ~commanded[1:]
    for a, b in _runs(split | moving | frozen[1:] | frozen[:-1]):
        if b - a < 24 or t[b - 1] - t[a] < 0.48:
            continue
        item = interval(a, b)
        item["excursion_deg"] = np.ptp(q[a:b], axis=0).tolist()
        tau = loop[a:b, 13:19] if has_torque else None
        item["peaks"] = _periodic(t[a:b], q[a:b], tau)
        holds.append(item)
    return dict(rows=len(t), duration_s=float(t[-1]) if len(t) else 0.0,
                invalid_rows=int((~valid).sum()), no_command_rows=int((~commanded).sum()),
                gap_count=int(gaps.sum()), max_gap_ms=float(np.diff(t).max(initial=0) * 1000),
                freeze_check=has_torque, freezes=freezes, holds=holds)


def analyze_file(path):
    path = Path(path)
    trailing = 0
    if path.suffix == ".bin":
        data, meta, trailing = read_live(path)
        ages = data[:, 69:75] if data.shape[1] >= 75 and "max_age_s" in meta else None
        result = analyze_loop(data[:, :25], phases=data[:, 67], ages=ages)
        result.update(closed=meta.get("complete"), notes=trace_notes(data, meta),
                      last_phase=phase_name(data[-1, 67]) if len(data) else None)
        if data.shape[1] >= 75:
            ages = data[:, 69:75]
            result["age_missing_rows"] = int((~np.isfinite(ages) | (ages < 0)).any(axis=1).sum())
            limit = float(meta.get("max_age_s", .15))
            result["max_age_ms"] = 1000 * limit
            result["age_over_limit_rows"] = int((ages > limit).any(axis=1).sum())
    else:
        with np.load(path, allow_pickle=False) as data:
            result = analyze_loop(data["loop"], phases=data.get("phase"), ages=data.get("age_s"))
            if "fault" in data and str(data["fault"]):
                result["fault"] = str(data["fault"])
    return dict(file=str(path), trailing_bytes=trailing, **result)


def _label(span):
    phases = "/".join(span.get("phases", []))
    errors = span["last_error_deg"]
    if errors is None:
        return f"{phases} 末帧无目标"
    j = int(np.argmax(np.abs(errors)))
    return f"{phases} 末帧目标与反馈最大差 J{j + 1} {errors[j]:+.2f}°"


def summary(r):
    yield (f"{r['file']}  {r['rows']} 行 / {r['duration_s']:.3f} s  "
           f"间隔最大 {r['max_gap_ms']:.1f} ms，>50 ms 共 {r['gap_count']} 次，"
           f"无效反馈 {r['invalid_rows']} 行，无目标 {r['no_command_rows']} 行，忽略末尾 {r['trailing_bytes']} 字节")
    if "fault" in r:
        yield f"  [FAULT] {r['fault']}"
    if "closed" in r:
        yield f"  记录关闭标志 {r['closed']}，末阶段 {r['last_phase']}。关闭标志不能证明记录完整。"
        yield from r["notes"]
    if "age_missing_rows" in r:
        yield (f"  采样时至少一轴缺少有效解码年龄 {r['age_missing_rows']} 行，"
               f"超过 {r['max_age_ms']:g} ms {r['age_over_limit_rows']} 行。")
    if not r["freeze_check"]:
        yield "  缺少六轴反馈力矩，无法甄别整组反馈冻结。"
    for span in r["freezes"]:
        yield (f"  疑似反馈冻结 {span['start_s']:.3f}–{span['end_s']:.3f} s，"
               f"整组连续相同 {span['duration_s']:.3f} s / {span['rows']} 行，已排除。{_label(span)}")
    if not r["holds"]:
        yield "  没有足够的有效恒定目标数据，无法判断周期振动。"
    for h in r["holds"]:
        pp = " ".join(f"{v:.3f}" for v in h["excursion_deg"])
        yield f"  恒定目标 {h['start_s']:.3f}–{h['end_s']:.3f} s {_label(h)}"
        yield f"    J1–6 含收敛峰峰值 [°] {pp}"
        if not any(h["peaks"]):
            yield "    未筛出明显周期分量。"
        for j, p in enumerate(h["peaks"], 1):
            if p:
                tau = (f"，同频力矩峰峰值 {p['torque_pp_nm']:.3f} Nm，解释度 {p['torque_fit']:.0%}"
                       if "torque_pp_nm" in p else "")
                yield (f"    J{j} {p['start_s']:.3f}–{p['end_s']:.3f} s  {p['hz']:.1f} Hz，"
                       f"拟合峰峰值 {p['pp_deg']:.3f}°，解释度 {p['fit']:.0%}{tau}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        results = [analyze_file(path) for path in args.files]
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(results, ensure_ascii=False, allow_nan=False, indent=2))
    else:
        for result in results:
            print(*summary(result), sep="\n")
        print("时间从首行算起。筛查 0.5/2 s 窗内至少 4 周期，最高 80 Hz，"
              "拟合峰峰值 ≥0.08° 且解释去趋势方差 ≥35%。频峰不能单独确定振动原因。")


if __name__ == "__main__":
    main()
