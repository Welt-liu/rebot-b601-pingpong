"""Compact offline review for one DM white-paddle recording and its controller."""
from bisect import bisect_left
from collections import defaultdict
import json
from pathlib import Path


def summarize(folder: Path, vision: Path) -> dict:
    """Use the regular A/B review tools, restricting the join to this session."""
    from dm_arc_review import fraction
    from dm_bounce_compare import group, metrics, table
    from dm_contact_report import windows
    from dm_ir_join import join

    folder, vision = Path(folder), Path(vision)
    if not vision.name.endswith("_vision.csv") or not vision.is_file():
        raise ValueError(f"请指定本场 *_vision.csv，未找到有效文件 {vision}")
    live = vision.with_name(vision.stem.removesuffix("_vision") + "_live.json")
    if not live.exists() or not json.loads(live.read_text()).get("complete"):
        raise ValueError("机械臂记录尚未完整关闭，请先核对本场 *_live.json")
    for name in ("summary.json", "diagnostics.summary.json", "frames.jsonl", "timing.jsonl", "config.json", "stereo.zst"):
        if not (folder / name).is_file():
            raise ValueError(f"缺少 {name}，请核对相机目录并等到离线完成。中断时可用 dm_ir_replay.py --postprocess")
    capture = json.loads((folder / "summary.json").read_text())
    diag = json.loads((folder / "diagnostics.summary.json").read_text())
    if capture.get("error") or capture.get("timing_error"):
        raise ValueError("相机原图或时序记录报错，请核对 summary.json")
    if not diag.get("offline") or diag.get("saved") != capture["saved"]:
        raise ValueError("已保存帧数与离线分析不一致，请核对相机记录")

    source = table(vision)
    runs = list(windows(vision))
    if not runs or len(runs) != sum(r["result"] == "run_start" for r in source):
        raise ValueError("缺少完整 RUN 记录或最后一球尚未结束")
    joined = folder / "joined.csv"
    if not joined.exists():
        join(folder, [vision], joined)
    rows = table(joined)
    keys = {(int(r["frame"]), float(r["t_exposure"])) for r in source if r["frame"]}
    # Camera-only rows also carry a detector result. Only control rows have receive/sense times.
    matched = {(int(r["frame_l"]), float(r["t_meas"])) for r in rows if r["t_sense"] or r["t_rx"]}
    frames = [r for r in rows if r["run_at_exposure"]]
    if ({r["controller"] for r in rows if r["controller"]} != {vision.stem}
            or not matched or not matched.issubset(keys)
            or {r["run_at_exposure"] for r in frames} != {str(k) for k, *_ in runs}):
        raise ValueError(f"相机帧、曝光时间或回合与 {vision.name} 不符，请核对本场 joined.csv")
    del rows, source, matched, keys
    data = group(folder, log_root=vision.parent)
    arc = json.loads((folder / "arc_review.json").read_text())

    # A frame inside two overlapping windows counts once, within its own episode.
    contacts = defaultdict(list)
    for r in table(folder / "contacts.csv"):
        if r["status"] == "supported":
            contacts[r["episode"]].append(float(r["t_contact"]))
    near = []
    for r in frames:
        times = contacts[r["run_at_exposure"]]
        t = float(r["t_meas"])
        i = bisect_left(times, t - .050)
        if i < len(times) and times[i] <= t + .050:
            near.append(r)

    def counts(frame_set, m):
        out = {k: m[k] for k in ("frames", "unreadable", "missing_images", "regular_no_unique",
                                 "no_sent_xyz", "arc_candidates", "arc_sent")}
        out["regular_zero"] = fraction(sum(r["in_volume"] == "0" for r in frame_set),
                                       m["frames"] - m["unreadable"])
        return out

    result = {k: data[k] for k in ("controller", "episodes", "actual_hits", "verified_episodes",
                                   "supported_hits", "uncertain_hits", "apex_count", "median_apex_mm")}
    result["per_ball"] = [
        dict(episode=int(e["episode"]), duration_s=float(e["duration_s"]), end_reason=e["end_reason"],
             actual_hits=e["actual_hits"], supported_hits=int(e["supported_hits"]),
             uncertain_hits=int(e["uncertain_hits"]), apex_count=int(e["apex_count"]),
             median_apex_mm=float(e["median_apex_mm"]) if e["median_apex_mm"] else None)
        for e in data["per_ball"]]
    result.update(vision=counts(frames, data["vision"]), near_face=counts(near, metrics(near)),
                  sequence_gaps=data["vision"]["sequence_gaps"], timing_drops=capture.get("timing_drops"),
                  missing_pairs=capture.get("missing"), queue_drops=capture.get("queue_drops"),
                  arc_precision=arc["precision"], differing_in_volume=diag.get("differing_in_volume"),
                  notes=["actual_hits 仅用独立计数，未核实为 null。supported_hits 是双目与拍面几何支持的估计。",
                         "反弹高度为顶点时球底相对同步拍心的竖直高度，单位毫米。缺测为 null。",
                         "近拍面按同球支持触拍前后各 50 ms 估计。常规零匹配率为漏检代理，分母仅含已知检测帧。",
                         "arc 候选未经独立标注时准确率未知。"])
    return result
