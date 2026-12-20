"""Report one recorded group or compare two completed DM runs. No device access."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from dm_arc_review import fraction, review, stats
from dm_contact_report import ROOT, report
from dm_ir_join import join


def table(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def metrics(frames):
    # Missing frames and image-writer drops have separate denominators. Do not count either
    # as a proven no-ball frame. Use only ordinary stereo as the reference in both groups.
    known = [r for r in frames if r["in_volume"] != ""]
    regular = [r for r in known if r["in_volume"] == "1"]
    prior = [r for r in regular if r["prior_dz_mm"] and r["phase"] == "run"
             and r["episode"] == r["run_at_exposure"]]
    gap = [r for r in prior if float(r["gap_ms"]) > 55]
    return dict(
        frames=len(frames), unreadable=len(frames)-len(known),
        sequence_gaps=sum(int(r["left_frame_gap"]) for r in frames),
        missing_images=sum(not r["image"] for r in frames),
        regular_no_unique=fraction(len(known)-len(regular), len(known)),
        no_sent_xyz=fraction(sum(not r["t_ball_sent"] for r in frames), len(frames)),
        arc_sent=sum(r["sent_source"]=="arc" for r in frames),
        arc_candidates=sum(r["arc_result"]=="arc_candidate" for r in frames),
        regular_compute_ms=stats(float(r["regular_ms"]) for r in frames if r["regular_ms"]),
        prior_abs_z_mm=stats(abs(float(r["prior_dz_mm"])) for r in prior),
        prior_xyz_norm_mm=stats(sum(float(r[f"prior_d{a}_mm"])**2 for a in "xyz")**.5 for r in prior),
        gap_abs_z_mm=stats(abs(float(r["prior_dz_mm"])) for r in gap),
    )


def actual(folder, controller, episodes):
    """Optional independently observed counts. A blank stays unknown, even with EKF hits."""
    path = folder/"actual_hits.csv"
    if not path.exists():
        with path.open("x", newline="") as f:
            w = csv.writer(f)
            w.writerow(["controller", "episode", "actual_hits", "evidence"])
            w.writerows((controller, k, "", "") for k in episodes)
    observed = {}
    for row in table(path):
        k = row["episode"]
        if k in observed or row["controller"] != controller or k not in episodes:
            raise ValueError(f"{path} 场次或球号重复或不匹配")
        v = row["actual_hits"].strip()
        if v and (not v.isdigit() or not row["evidence"].strip()):
            raise ValueError(f"{path} 第 {k} 球须填写非负整数及独立计数来源")
        observed[k] = int(v) if v else None
    return {k: observed.get(k) for k in episodes}


def group(folder, log_root=ROOT/"logs/bounce"):
    if not (folder/"joined.csv").exists():
        join(folder, sorted(log_root.glob("bounce_real_*_vision.csv")), folder/"joined.csv")
    summary = report(folder, log_root)
    arc = review(folder)
    name = arc["controller"]
    meta = json.loads((log_root / (name.removesuffix("_vision") + "_live.json")).read_text())
    cfg = json.loads((folder/"config.json").read_text())
    camera = json.loads((folder/"summary.json").read_text())
    frozen = {k:meta.get(k) for k in (
        "policy_sha256","mode","servo","continuous","level_offset_deg","kp","kd","max_s","max_age_s",
        "loop_timeout_s","loop_hz","max_target_rate","fric_scale","joint_sign","ekf_restitution","ekf_gravity")}
    frozen.update({k:cfg.get(k) for k in ("calibration_sha256","intrinsics","exposure_us","gain","box")})
    if meta.get("continuous") and "max_s" in meta and meta["max_s"] is None:
        frozen["max_s"] = "unlimited"
    episodes = table(folder/"contact_episodes.csv")
    if {e["controller"] for e in episodes} != {name}:
        raise ValueError("每个相机目录只对应一场控制记录")
    counts = actual(folder, name, [e["episode"] for e in episodes])
    frames = [r for r in table(folder/"joined.csv") if r["run_at_exposure"]]
    for e in episodes:
        key = e["episode"]
        e["actual_hits"] = counts[key]
        e["vision"] = metrics([r for r in frames if r["run_at_exposure"] == key])
    verified = [v for v in counts.values() if v is not None]
    summary.update(controller=name, arc_mode=cfg.get("arc_mode"), configuration=frozen,
                   feedback_fault=meta["feedback_fault"], disabled_confirmed=meta["disabled_confirmed"],
                   recording=camera, vision=metrics(frames), verified_episodes=len(verified),
                   actual_hits=sum(verified) if len(verified)==len(episodes) else None,
                   mean_duration_s=mean(float(e["duration_s"]) for e in episodes), per_ball=episodes)
    (folder/"group.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


def compare(a, b):
    if a["controller"] == b["controller"] or a["arc_mode"] != "observe" or b["arc_mode"] != "fallback":
        raise ValueError("需要独立的旁路组和已验证的备用组。不能将同一组重复比较")
    if any(g["episodes"] < 1 or g["configuration"]["mode"] != "run" for g in (a,b)):
        raise ValueError("两场主动实验各需至少一个完整 RUN 窗口，单组报告已保留")
    diff = [k for k,v in a["configuration"].items() if v is None or v!=b["configuration"].get(k)]
    if diff:
        raise ValueError(f"配置缺失或不同，不能作同条件比较 {diff}")
    def selected(g):
        return {k:g[k] for k in ("controller","episodes","feedback_fault","recording","verified_episodes",
                "actual_hits","supported_hits","mean_duration_s","apex_count","median_apex_mm","vision")}
    return {"A":selected(a), "B":selected(b)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("A", type=Path)
    p.add_argument("B", nargs="?", type=Path)
    args = p.parse_args()
    a = group(args.A)
    if args.B:
        result = compare(a, group(args.B))
        (args.B/"comparison.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    else:
        result = {k:v for k,v in a.items() if k not in ("configuration","per_ball")}
    print(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False))
