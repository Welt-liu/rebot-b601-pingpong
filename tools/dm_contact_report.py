"""Read-only contact estimates for DM stereo A/B runs after tools/dm_ir_join.py.

Use the same regular stereo observations in both arms of the experiment, including
camera points rejected by the controller. No EKF states or arc-only observations
are taken as reference. A contact supported by this fit still needs image review.
Positions/velocities are in the base frame (+X away, +Y left). The apex is ball
bottom Z relative to the instantaneous paddle centre at a bracketed ball Z peak.
All fit-quality thresholds below are offline diagnostics only.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("REBOT_ARM", "dm")
from bounce_impacts import CHAIN, G, ROOT, fit_v, spec
from dm_ir_join import events

R = spec.BOUNCE.BALL_RADIUS
AXES = "xyz"
CONTACT_COLUMNS = ("controller", "episode", "t_contact", "relative_s", "frame_before", "frame_after",
                   "t_before", "t_after",
                   "status", "reason", "gap_ms", "n_before", "n_after", "fit_max_rms_mm", "join_xy_mm",
                   "centre_distance_mm", "bottom_gap_mm", "radial_mm", "apex_mm", "t_apex")
VECTORS = ("ball_m", "contact_m", "normal", "vin", "vout", "surface_v", "center_v",
           "dv_normal", "dv_tangent", "sigma_dv")


def windows(path):
    """Only closed RUN windows. Never turn a truncated log into a completed ball."""
    start = None
    with path.open() as fp:
        for row in csv.DictReader(fp):
            if row["frame"]:
                continue
            if row["result"] == "run_start":
                start = float(row["t_sense"])
            elif start is not None:
                yield int(row["episode"]), start, float(row["t_sense"]), row["result"]
                start = None


def observations(folder):
    # Filter by original regular result. A fallback arc in group B must never label itself.
    keys, names = set(), set()
    with (folder / "joined.csv").open() as fp:
        for row in csv.DictReader(fp):
            if row["controller"]:
                names.add(row["controller"])
            # A dropped image can still have the original regular XYZ in the timing trace.
            if row["in_volume"] == "1" and row.get("sent_source") != "arc":
                keys.add((float(row["t_meas"]), int(row["frame_l"])))
    obs = {}
    for source, field in [("timing.jsonl", "sent_xyz_m"), ("frames.jsonl", "final_xyz_m")]:
        if len(obs) == len(keys):
            break
        if not (folder/source).is_file():
            continue
        for row in events(folder / source):
            k = (row["t_meas"], row["frame_l"])
            if k in keys and row.get(field) is not None:
                obs.setdefault(k, row[field])
    pts = np.array([[*key, *obs[key]] for key in sorted(obs)], dtype=float).reshape(-1, 5)
    if len(pts) and (np.any(np.diff(pts[:, 0]) <= 0) or not np.isfinite(pts).all()):
        raise ValueError("常规双目时间或坐标无效")
    return sorted(names), pts, len(keys) - len(obs)


def feedback(path):
    base = path.stem.removesuffix("_vision")
    meta = json.loads(path.with_name(base + "_live.json").read_text())
    columns = meta["columns"]
    raw = np.fromfile(path.with_name(base + "_live.bin"), dtype="<f8").reshape(-1, len(columns))
    q = raw[:, [columns.index(f"J{i}_measured_rad") for i in range(1, 7)]]
    t = raw[:, columns.index("monotonic_s")] + (meta["started"] - meta["monotonic"])
    ok = np.isfinite(q).all(1) & np.isfinite(t)
    t, q = t[ok], q[ok] + np.radians(meta["level_offset_deg"])
    if len(t) < 2 or np.any(np.diff(t) <= 0):
        raise ValueError(f"{base} 无法对齐电机时间")
    return t, q


def pose_at(feedback_data, t):
    times, angles = feedback_data
    j = min(len(times)-1, max(1, times.searchsorted(t)))
    a, b = times[j-1:j+1]
    if not a <= t <= b or b-a > .015:
        return None
    return CHAIN.fk(angles[j-1] + (t-a)/(b-a) * (angles[j]-angles[j-1]))


def vector(row, name, v):
    row.update({f"{name}_{k}": x for k, x in zip(AXES, v)})


def geometry(row, pose, p, vin, vout, reasons):
    t = row["t_contact"]
    before, face, after = [pose(t+d) for d in (-.01, 0., .01)]
    if any(T is None for T in (before, face, after)):
        reasons.append("feedback_gap")
        return
    n, c = face[:3, 2], face[:3, 3]
    local = face[:3, :3].T @ (p-c)
    r, gap = np.linalg.norm(local[:2]), local[2]-R
    # Differentiate the same material point on the paddle, including rotation.
    anchor = np.r_[local[:2], 0., 1.]
    surface_v = ((after-before) @ anchor)[:3] / .020
    center_v = (after-before)[:3, 3] / .020
    dv = vout-vin
    dvn = np.dot(n, dv)*n
    for name, vec in [("normal", n), ("surface_v", surface_v), ("center_v", center_v),
                      ("contact_m", (face @ anchor)[:3]), ("dv_normal", dvn), ("dv_tangent", dv-dvn)]:
        vector(row, name, vec)
    row.update(centre_distance_mm=1000*np.linalg.norm(p-c), bottom_gap_mm=1000*gap, radial_mm=1000*r,
               normal_in=np.dot(vin-surface_v, n), normal_out=np.dot(vout-surface_v, n),
               rotation_normal=np.dot(surface_v-center_v, n))
    if r > .075:
        reasons.append("near_or_beyond_edge")
    if abs(gap) > .020:
        reasons.append("height_mismatch")
    if row["normal_in"] >= 0 or row["normal_out"] <= 0:
        reasons.append("relative_speed")


def flight(t, xyz):
    """Reuse the bounce fit on each observed side, relative to the same origin."""
    v = fit_v(t, xyz, 0.)
    constant = xyz - t[:, None]*v - .5*t[:, None]**2*G
    p = constant.mean(axis=0)
    residual = constant-p
    rms = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
    se = np.linalg.norm(residual, axis=0) / np.sqrt((len(t)-2)*np.sum((t-t.mean())**2))
    return p, v, rms, se


def detect(pts, start, end, pose):
    # Search ALL regular-stereo split points. The two fitted Z parabolas share
    # gravity, so their difference is linear and gives a sub-frame contact time.
    t, frame, xyz = pts[:, 0], pts[:, 1], pts[:, 2:]
    candidates = []
    for j in range(4, len(t)-3):
        a, b = t[j-1], t[j]
        if b < start-.006 or b-a > .220:
            continue
        mid = (a+b)/2
        lo = slice(t.searchsorted(a-.080), j)
        hi = slice(j, t.searchsorted(b+.080, "right"))
        if min(len(t[lo]), len(t[hi])) < 4 or min(np.ptp(t[lo]), np.ptp(t[hi])) < .030:
            continue
        pin, vin, ei, si = flight(t[lo]-mid, xyz[lo])
        pout, vout, eo, so = flight(t[hi]-mid, xyz[hi])
        if vout[2]-vin[2] < .6:
            continue
        dt = (pin[2]-pout[2]) / (vout[2]-vin[2])
        tc = mid + dt
        if not (a-.006 <= tc <= b+.006 and start <= tc <= end):
            continue
        pi, po = pin+vin*dt+.5*G*dt**2, pout+vout*dt+.5*G*dt**2
        vi, vo = vin+G*dt, vout+G*dt
        if not (vi[2] < -.3 and vo[2] > .3):
            continue
        p = (pi+po)/2
        error = np.linalg.norm((pi-po)[:2])
        row = dict(t_contact=tc, relative_s=tc-start, t_before=a, t_after=b,
                   frame_before=int(frame[j-1]), frame_after=int(frame[j]),
                   gap_ms=(b-a)*1000, n_before=len(t[lo]), n_after=len(t[hi]),
                   fit_max_rms_mm=1000*max(ei, eo), join_xy_mm=1000*error)
        for name, vec in [("ball_m", p), ("vin", vi), ("vout", vo), ("sigma_dv", np.hypot(si, so))]:
            vector(row, name, vec)
        reasons = []
        if b-a > .100:
            reasons.append("long_gap")
        if max(ei, eo) > .016 or error > .035:
            reasons.append("poor_fit")
        geometry(row, pose, p, vi, vo, reasons)
        row.update(status="uncertain" if reasons else "supported", reason="+".join(reasons))
        candidates.append(row)
    # Adjacent splits can straddle the same contact. Prefer strongest evidence.
    best = []
    for row in sorted(candidates, key=lambda r:(r["status"], r["fit_max_rms_mm"]+r["join_xy_mm"])):
        if all(abs(row["t_contact"]-r["t_contact"]) > .08 for r in best):
            best.append(row)
    return sorted(best, key=lambda r:r["t_contact"])


def apex(row, pts, end, pose):
    """Require actual stereo samples on both sides of the Z maximum."""
    t0 = row["t_contact"]
    mask = (pts[:, 0] > t0) & (pts[:, 0] < min(end, t0+.45))
    t, xyz = pts[mask, 0], pts[mask, 2:]
    if len(t) < 5:
        return
    k = np.argmax(xyz[:, 2])
    use = abs(t-t[k]) <= .065
    if use.sum() < 5:
        return
    p, v, rms, _ = flight(t[use]-t[k], xyz[use])
    dt = -v[2]/G[2]
    top = t[k]+dt
    if rms > .016 or min((t[use]<top).sum(), (t[use]>top).sum()) < 2 or min(abs(t[use]-top)) > .020:
        return
    T = pose(top)
    if T is not None:
        row.update(t_apex=top, apex_mm=1000*(p[2]+v[2]*dt+.5*G[2]*dt**2-T[2, 3]-R))


def drift(row, pts, end, pose):
    """Split a change of ball-to-paddle offset into ball and arm motion."""
    tc = row["t_contact"]
    post = pts[(pts[:, 0] >= tc+.060) & (pts[:, 0] <= min(tc+.100, end))]
    if len(post) < 2:
        return
    T0 = pose(tc)
    frames = [pose(s) for s in post[:, 0]]
    if T0 is None or any(T is None for T in frames):
        return
    row["drift_dt_ms"] = 1000*(post[:, 0].mean()-tc)
    for i, axis in enumerate("xy"):
        db = post[:, 2+i].mean()-row["ball_m_"+axis]
        dc = np.mean([T[i, 3] for T in frames])-T0[i, 3]
        row["ball_shift_mm_"+axis] = 1000*db
        row["center_shift_mm_"+axis] = 1000*dc
        row["relative_shift_mm_"+axis] = 1000*(db-dc)


def summarise(rows, episodes, missing):
    supported = [r for r in rows if r["status"] == "supported"]
    peaks = [r["apex_mm"] for r in supported if "apex_mm" in r]
    summary = dict(episodes=len(episodes), supported_hits=len(supported), uncertain_hits=len(rows)-len(supported),
                   missing_xyz=missing, apex_count=len(peaks), median_apex_mm=np.median(peaks) if peaks else None)
    # Mean output = mean input + normal impulse contribution + tangential residual.
    # Residual includes spin, slip, model errors and stereo noise. It is not a causal attribution.
    if supported:
        for key in ("vin", "dv_normal", "dv_tangent", "vout", "normal", "surface_v", "sigma_dv"):
            summary[f"mean_{key}_xyz"] = [np.mean([r[f"{key}_{a}"] for r in supported]) for a in AXES]
        summary["outgoing_pos_x_neg_y"] = sum(int(r["vout_x"]>0 and r["vout_y"]<0) for r in supported)
    shifts = [r for r in supported if "drift_dt_ms" in r]
    summary["drift_count"] = len(shifts)
    if shifts:
        for key in ("ball", "center", "relative"):
            summary[f"mean_{key}_shift_mm_xy"] = [np.mean([r[f"{key}_shift_mm_{a}"] for r in shifts]) for a in "xy"]
        summary["relative_pos_x_neg_y"] = sum(int(r["relative_shift_mm_x"]>0 and r["relative_shift_mm_y"]<0)
                                             for r in shifts)
    return summary


def analyse_episode(pts, fb, name, episode, start, end, reason):
    part = pts[(pts[:, 0] >= start-.12) & (pts[:, 0] <= end)]

    def pose(t):
        return pose_at(fb, t)

    found = detect(part, start, end, pose)
    ident = dict(controller=name, episode=episode)
    peaks = []
    for i, r in enumerate(found):
        r.update(ident)
        if r["status"] == "supported":
            until = found[i+1]["t_contact"] if i+1<len(found) else end
            apex(r, part, until, pose)
            drift(r, part, until, pose)
        if "apex_mm" in r:
            peaks.append(r["apex_mm"])
    count = sum(r["status"]=="supported" for r in found)
    stats = dict(**ident, duration_s=end-start, end_reason=reason, regular_count=int((part[:, 0]>=start).sum()),
                 supported_hits=count, uncertain_hits=len(found)-count, apex_count=len(peaks),
                 median_apex_mm=np.median(peaks) if peaks else "")
    return found, stats


def save(folder, rows, episodes, missing):
    summary = summarise(rows, episodes, missing)
    cols = [*CONTACT_COLUMNS, *(f"{k}_{a}" for k in VECTORS for a in AXES),
            "normal_in", "normal_out", "rotation_normal", "drift_dt_ms",
            *(f"{k}_shift_mm_{a}" for k in ("ball", "center", "relative") for a in "xy")]
    for filename, table, fields in [("contacts.csv", rows, cols), ("contact_episodes.csv", episodes, list(episodes[0]))]:
        with (folder/filename).open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=fields)
            writer.writeheader()
            writer.writerows(table)
    (folder/"contact_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    return summary


def report(folder, log_root=ROOT/"logs/bounce"):
    names, pts, missing = observations(folder)
    if not names:
        raise ValueError("joined.csv 中无匹配的控制端记录")
    rows, episodes = [], []
    for name in names:
        path = log_root/(name+".csv")
        fb = feedback(path)
        for episode, start, end, reason in windows(path):
            found, stats = analyse_episode(pts, fb, name, episode, start, end, reason)
            rows.extend(found)
            episodes.append(stats)
    if not episodes:
        raise ValueError("未找到完整 RUN 窗口")
    return save(folder, rows, episodes, missing)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--log-root", type=Path, default=ROOT/"logs/bounce")
    args = ap.parse_args()
    if spec.ARM != "dm":
        ap.error("请使用 REBOT_ARM=dm")
    print(json.dumps(report(args.folder, args.log_root), indent=2))
    print("仅统计常规双目支持的反弹。缺测、拟合误差和偏心碰撞可能造成漏计或误计，请查看 contacts.csv 对应帧核实。")
