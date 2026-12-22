"""Replay a closed free-fall recording. No paddle in the EKF and no point reinjection."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from dm_ir_replay import Diagnostics, Frame, _pairs, _recorded_locator
from dm_arc import Arc, near_face_radius_range
from dm_recorder import encode
from dm_static_ball import locator


def review(folder, output):
    cfg = json.loads((folder / "config.json").read_text())
    capture = json.loads((folder / "summary.json").read_text())
    if cfg["mode"] != "free_fall" or cfg["udp"]:
        raise ValueError("仅支持 dm_drop_check 录制的自然落球")
    loc = _recorded_locator(cfg)
    meta = cfg["candidate"]
    original = locator(meta, meta["T_ir1_from_base"], cfg["original_box"])
    diag = Diagnostics(loc, cfg["box"])
    bounds = near_face_radius_range(loc)
    result = dict(saved=0, frame_gaps=[0, 0], differing=0, arc_r_px=bounds, regular=Counter(),
                  original_single=0, arc=Counter(), arc_original_radius=Counter())
    previous = None
    for row, (left, right) in _pairs(folder, "live.jsonl", loc):
        frames = (row["frame_l"], row["frame_r"])
        if previous is not None:
            for eye, (new, old) in enumerate(zip(frames, previous)):
                result["frame_gaps"][eye] += max(0, new-old-1)
        # A gap in images or a new background invalidates the seed for both searches.
        if (previous is None or any(a != b+1 for a, b in zip(frames, previous))
                or diag.previous[0] is not loc.background or diag.previous[1]+1 != row["seq"]):
            diag.previous = None
            diag.arc = Arc(loc, radius_range=bounds)
            legacy = Arc(loc)
            diag.arc.face = legacy.face = None
            original.set_empty(*loc.background)
        previous = frames
        old_pts, _, _ = original.locate(left, right)
        points, _, _ = loc.locate(left, right)
        f = Frame(row["seq"], row["t_meas"], left, right, loc.background, points, row)
        detail = diag.inspect(f)
        legacy.detect(loc, f.t, left, right, points)
        result["saved"] += 1
        result["original_single"] += len(old_pts) == 1
        result["regular"][detail["result"]] += 1
        result["arc"][detail["arc"]["reason"]] += 1
        result["arc_original_radius"][legacy.status["reason"]] += 1
        same = len(row["points"]) == len(points) == detail["reconstructed"] and all(
            np.array_equal(p, saved[0]) and [u, v, r] == saved[1:]
            for (p, u, v, r), saved in zip(points, row["points"]))
        result["differing"] += not same
        row.update(detail, original_points=old_pts, arc_original_radius=legacy.status)
        output.write(json.dumps(row, default=encode, allow_nan=False) + "\n")
    if capture["saved"] != result["saved"]:
        raise ValueError("原图数与录像汇总不一致")
    return result


def main():
    parser = argparse.ArgumentParser(description="双目自然落球回放，比较常规检测和 arc。")
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=folder) as tmp:
        path = Path(tmp) / "drop_frames.jsonl"
        with path.open("x") as output:
            result = review(folder, output)
        summary = json.dumps(result, indent=2, default=encode)
        path.replace(folder / path.name)
        (folder / "drop_summary.json").write_text(summary)
        print(summary)


if __name__ == "__main__":
    main()
