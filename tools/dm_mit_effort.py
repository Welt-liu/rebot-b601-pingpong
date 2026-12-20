"""Offline export of six-axis MIT command snapshots. No control or device access.

Torque requests are same-row PD estimates in project joint coordinates. Feedback
is the drive's signed report. Neither the packet pairing nor shaft torque is
independently measured. Mechanical power cannot establish electrical regeneration.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

if __package__:
    from .dm_vibration_report import read_live
else:
    from dm_vibration_report import read_live


def valid_commands(data, m):
    """Same-round estimates require enabled axes with advancing SDK decode times."""
    age, status = data[:, 69:75], data[:, 55:61]
    valid = np.isfinite(np.column_stack((data[:, :19], data[:, 31:49]))).all(axis=1)
    valid &= ((status == 1) & (age >= 0) & (age <= m["max_age_s"])).all(axis=1)
    # Same 0.1 ms decode-time tolerance as compare_link.py. No interpolation.
    decoded = data[:, :1] - age
    valid[1:] &= (np.diff(decoded, axis=0) > .0001).all(axis=1)
    return valid, decoded


def export_effort(path: Path) -> dict:
    """Write *_live.mit.csv and return JSON-safe summary values ordered J1 through J6."""
    path = Path(path)
    data, m, trailing = read_live(path)
    if not m.get("ended") or m.get("format") != "<75d":
        raise ValueError("需要已结束且带六轴反馈年龄的 *_live.bin 和同名 JSON")
    col = dict(zip(m["columns"], data.T, strict=True))

    def axes(key):
        return np.column_stack([col[f"J{j}_{key}"] for j in range(1, 7)])

    t = col["monotonic_s"]
    sample = col["sample"].astype(int)
    phase = np.asarray(m["phases"])[col["phase"].astype(int)]
    q, measured = axes("sent_rad"), axes("measured_rad")
    v, velocity = axes("sent_vel_rad_s"), axes("motor_vel_rad_s")
    ff, torque = axes("feedforward_Nm"), axes("torque_Nm")
    age, status = axes("age_s"), axes("status")
    sent = np.isfinite(q).all(axis=1)
    valid, decoded = valid_commands(data, m)
    adjacent = sent[1:] & sent[:-1] & (np.diff(sample) == 1) & (np.diff(t) > 0)
    period = np.full(len(t), np.nan)
    period[1:] = np.where(adjacent, np.diff(t)*1000, np.nan)

    request = np.full_like(q, np.nan)
    request[valid] = (m["kp"] * (q[valid] - measured[valid]) +
                      np.minimum(m["kd"], 5.) * (v[valid] - velocity[valid]) + ff[valid])
    torque[~valid] = np.nan
    power = torque * velocity
    total = power.sum(axis=1)
    # Historical feedback.py screen only. Keep original values even at a suspected wrap.
    j3 = torque[:, 2]
    flip = np.zeros(len(t), dtype=bool)
    flip[1:] = (adjacent & (np.diff(t) <= m["loop_timeout_s"]) &
                (j3[1:] * j3[:-1] < 0) & (np.abs(np.diff(j3)) > 50.))

    def stamp(i):
        return dict(sample=int(sample[i]), phase=str(phase[i]), monotonic_s=float(t[i]))

    def at(i):
        return dict(**stamp(i), total_W=float(total[i]), axis_W=power[i].tolist(),
                    motor_vel_rad_s=velocity[i].tolist(), feedback_Nm=torque[i].tolist(),
                    nominal_request_Nm=request[i].tolist())

    def lowest(mask):
        indices = np.flatnonzero(mask)
        return at(indices[total[indices].argmin()]) if len(indices) else None

    def peaks(values):
        return np.max(np.abs(values[valid]), axis=0).tolist() if valid.any() else [None]*6

    fault = None
    faults = np.flatnonzero(phase == "fault")
    if len(faults):
        i = faults[0]
        before = np.flatnonzero(valid[:i])
        fault = dict(**stamp(i), last_valid=at(before[-1]) if len(before) else None,
                     rx=m.get("stop", {}).get("mit_fault_rx"),
                     age_ms=[round(a * 1000, 3) if np.isfinite(a) else None for a in age[i]])
        if i and valid[i-1] and adjacent[i-1] and np.isfinite(decoded[i]).all():
            # Estimated SDK decode times, not CAN timestamps. Compare consecutive records only.
            fault["decode_advance_ms"] = ((decoded[i] - decoded[i-1])*1000).round(3).tolist()

    table = path.with_suffix(".mit.csv")
    fields = dict(sent_rad=q, sent_vel_rad_s=v, feedforward_Nm=ff, measured_rad=measured,
                  motor_vel_rad_s=velocity, age_ms=age*1000, status=status,
                  nominal_request_Nm=request, feedback_Nm=torque, mechanical_W=power)
    values = np.column_stack((period, total, *fields.values()))
    with table.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "phase", "monotonic_s", "valid", "J3_flip_candidate",
                         "period_ms", "total_mechanical_W",
                         *(f"J{j}_{key}" for key in fields for j in range(1, 7))])
        for i in np.flatnonzero(sent):
            writer.writerow([sample[i], phase[i], t[i], int(valid[i]), int(flip[i]),
                             *(a if np.isfinite(a) else "" for a in values[i])])

    return dict(csv=str(table), command_cycles=int(sent.sum()), valid_cycles=int(valid.sum()),
                trace_complete=bool(m.get("complete") and not trailing and not m.get("dropped")
                                    and not m.get("recorder_error") and m.get("samples") == len(t)),
                max_abs_request_Nm=peaks(request), max_abs_feedback_Nm=peaks(torque),
                j3_flip_candidates=[dict(**stamp(i), before_Nm=float(j3[i-1]), after_Nm=float(j3[i]))
                                    for i in np.flatnonzero(flip)],
                min_power=lowest(valid), min_run_power=lowest(valid & (phase == "run")), fault=fault)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="离线导出六轴 MIT 名义力矩、驱动反馈和机械功率")
    parser.add_argument("path", type=Path, help="已结束的 *_live.bin")
    print(json.dumps(export_effort(parser.parse_args().path), indent=2, allow_nan=False))
