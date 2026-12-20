"""采集结束后用 --postprocess 离线重建轮廓、圆弧与拍面球心，按录像区分两套机位。"""
import csv
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

os.environ.setdefault("REBOT_ARM", "dm")
import ball_stream as stream
from dm_cli import ZhArgumentParser
from dm_ir_cache import Diagnostics, Frame
from dm_ir_storage import read_pair
from dm_recorder import encode


def _recorded_locator(cfg):
    # face is already the centre of the paddle, with the ball radius removed.
    ir = dict(R_cam_from_base=cfg["rotation"], t_cam_from_base=cfg["translation"])
    cal = {"d435": {"ir1": ir}, "points": [{"P": cfg["face"]}], "ball_radius_m": 0.0}
    loc = stream.IrBallLocator(cal, cfg["box"], *cfg["intrinsics"], shape=cfg["shape"],
                               volume=cfg.get("volume", "bounce"))
    loc.pose = (*loc.pose[:3], *map(tuple, cfg["roi"]))
    return loc


def _pairs(folder, source, loc):
    # Keep background identity stable so Diagnostics resets its filters at the
    # same background changes and sequence gaps as the original recorder.
    empty = None
    with (folder / source).open() as fp:
        for line in fp:
            row = json.loads(line)
            if row["empty"] != empty:
                empty = row["empty"]
                if empty:
                    loc.set_empty(*np.load(folder / f"empty_{empty}.npy", allow_pickle=False))
                else:
                    loc.empty_L = loc.empty_R = None
                    loc.background = (None, None)
            yield row, read_pair(folder, row["image"])


def _diagnose(folder, cfg, output):
    loc = _recorded_locator(cfg)
    diag = Diagnostics(loc, cfg["box"], record_board=cfg.get("board_mode") == "observe",
                       scale_arc=(cfg.get("calibration") == "joint"
                                  or (cfg.get("candidate") or {}).get("schema") == "dm_aruco_joint_candidate"
                                  or cfg.get("calibration_sha256") == stream.DM_JOINT_SHA))
    results, arc, board = Counter(), Counter(), Counter()
    saved = differing = 0
    for row, (left, right) in _pairs(folder, "live.jsonl", loc):
        # Use the original observations for arc history. inspect() independently
        # reconstructs both views and the stereo matches from the raw images.
        if "points" in row:
            points = [(np.asarray(p), u, v, r) for p, u, v, r in row["points"]]
        else:
            points, _, _ = loc.locate(left, right)
        frame = Frame(row["seq"], row["t_meas"], left, right, loc.background, points, row)
        detail = diag.inspect(frame)
        if "result" in row:
            row["live_result"] = row["result"]
        row.update(detail, offline=True)
        output.write(json.dumps(row, default=encode, allow_nan=False) + "\n")
        saved += 1
        if saved % 900 == 0:
            print(f"离线分析已处理 {saved} 对图像。", flush=True)
        differing += row["in_volume"] != row["reconstructed"]
        results[row["result"]] += 1
        arc[row["arc"]["reason"]] += 1
        if "board" in detail:
            board[row["board"].get("method") or row["board"]["reason"]] += 1
    return dict(offline=True, saved=saved, differing_in_volume=differing, arc_r_px=list(diag.arc.radius_range),
                results=results, arc=arc, board=board)


def postprocess(folder):
    """Stream a closed live recording into legacy diagnostics without modifying capture files."""
    folder = Path(folder)
    frames = folder / "frames.jsonl"
    summary = folder / "diagnostics.summary.json"
    capture = json.loads((folder / "summary.json").read_text())
    if frames.exists() and summary.exists():
        previous = json.loads(summary.read_text())
        if previous.get("offline") and previous["saved"] == capture["saved"]:
            return previous
    if frames.exists() or summary.exists():
        raise FileExistsError(f"{folder} 已有其他诊断记录，保留原文件。")
    cfg = json.loads((folder / "config.json").read_text())
    with TemporaryDirectory(dir=folder, prefix=".diagnostics-") as temp:
        tmp = Path(temp)
        with (tmp / frames.name).open("x") as output:
            report = _diagnose(folder, cfg, output)
        if report["saved"] != capture["saved"]:
            raise ValueError(f"原图记录应有 {capture['saved']} 对，实际读取 {report['saved']} 对。")
        (tmp / summary.name).write_text(json.dumps(report, indent=2))
        # Publish complete files only. link() cannot replace an existing archive.
        os.link(tmp / frames.name, frames)
        try:
            os.link(tmp / summary.name, summary)
        except OSError:
            frames.unlink()
            raise
    return report


def replay(folder):
    config = json.loads((folder / "config.json").read_text())
    joint = config["calibration_sha256"] != stream.DM_SHA
    if joint and config["calibration_sha256"] != stream.joint_digest():
        raise ValueError(f"{folder} 的外参校验值与两个已知机位均不符。")
    box = config["box"]
    cal = stream.joint_calibration() if joint else stream.wrist38_calibration()
    stream.check_ir_profile(cal, *config["intrinsics"])
    loc = stream.IrBallLocator(cal, box, *config["intrinsics"], shape=config["shape"],
                               volume=config.get("volume", "bounce"))
    if not (np.allclose(loc.pose[0], config["rotation"]) and np.allclose(loc.pose[1], config["translation"])):
        raise ValueError("相机位姿不一致")
    diag = Diagnostics(loc, box, scale_arc=joint)
    rows = []
    for r, (L, R) in _pairs(folder, "frames.jsonl", loc):
        pts, _, _ = loc.locate(L, R)
        f = Frame(r["seq"], r["t_meas"], L, R, loc.used_background, pts, {})
        d = diag.inspect(f)
        assert d["reconstructed"] == len(pts)
        arc = d["arc"]
        candidate = arc["reason"] == "arc_candidate"
        keys = Counter(pair["status"] for pair in d["pairs"])
        rows.append(dict(
            session=folder.parent.name + "/" + folder.name, seq=f.seq, frame=r["frame_l"],
            t_meas=f.t, image=r["image"], result=d["result"], left=d["n_left"], right=d["n_right"],
            vertical=keys["vertical"], disparity=keys["disparity"], outside=keys["outside_volume"],
            matched=d["matched"], in_volume=len(pts), recorded_in_volume=r["in_volume"],
            z_m=pts[0][0][2] if len(pts)==1 else None, arc=arc["reason"],
            arc_z_m=arc["xyz_m"][2] if candidate else None,
            left_gate="+".join(arc["left_blob"]["gate"]) if candidate else None,
            right_gate="+".join(arc["right_blob"]["gate"]) if candidate else None,
            near_gap=False, gap_s=None,
            gap_improvement_ms=None,
        ))
    # Restrict the comparison to bounded, completely recorded gaps. The lower endpoint
    # is near nominal HOME. This is not a measurement of distance to the moving face.
    ids = [i for i,r in enumerate(rows) if r["in_volume"] == 1]
    gaps = better = 0
    for a, b in zip(ids, ids[1:]):
        x, y = rows[a], rows[b]
        dt = y["t_meas"] - x["t_meas"]
        if not 0.055 < dt < 0.220 or min(x["z_m"], y["z_m"]) >= loc.c0[2]+.115:
            continue
        if y["frame"]-x["frame"] != b-a or y["seq"]-x["seq"] != b-a:
            continue
        gaps += 1
        fill = [r["t_meas"] for r in rows[a+1:b] if r["arc"] == "arc_candidate"]
        better += bool(fill)
        gain = (dt - np.diff([x["t_meas"], *fill, y["t_meas"]]).max())*1000
        for r in rows[a+1:b]:
            r.update(near_gap=True, gap_s=dt, gap_improvement_ms=round(gain, 2))
    subset = [r for r in rows if r["near_gap"]]
    print(folder, json.dumps(dict(
        pairs=len(rows), counts=Counter(r["result"] for r in rows),
        differing_in_volume=sum(r["in_volume"] != r["recorded_in_volume"] for r in rows),
        arc_candidates=sum(r["arc"]=="arc_candidate" for r in rows), near_gaps=gaps,
        gaps_with_arc_candidates=better, near_gap_frames=len(subset),
        near_interruption=Counter(r["result"] for r in subset), near_arc=Counter(r["arc"] for r in subset),
        near_arc_left_gate=Counter(r["left_gate"] for r in subset if r["left_gate"]),
        near_arc_right_gate=Counter(r["right_gate"] for r in subset if r["right_gate"]),
    )))
    return rows


def main():
    ap = ZhArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path, nargs="+", help="相机记录目录，可指定多个")
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--postprocess", action="store_true", help="从 live.jsonl 和原图生成 frames.jsonl")
    group.add_argument("--csv", type=Path, help="回放时逐帧导出到新的 CSV 文件")
    args = ap.parse_args()
    cv2.setNumThreads(1)
    if args.postprocess:
        for folder in args.folder:
            print(f"正在离线处理 {folder}", flush=True)
            report = postprocess(folder)
            print(f"已处理 {report['saved']} 对，圆弧候选 {report['arc'].get('arc_candidate', 0)} 个，"
                  f"常规检测数量不符 {report['differing_in_volume']} 对。详见 {folder / 'diagnostics.summary.json'}")
        return
    rows = [r for f in args.folder for r in replay(f)]
    if args.csv and rows:
        with args.csv.open("x", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
