"""Blind stereo review of additional arc detections. Reads an already joined DM recording.
Run with --label for the image viewer, or without it to recompute a partial or final report.
All labels come from the unmarked raw images. Nothing here affects detection or motion.
"""
import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("REBOT_ARM", "dm")
from ball_stream import IrBallLocator
from dm_ir_join import events
from dm_ir_storage import read_pair


def read_run(folder, controller=None):
    cfg = json.loads((folder / "config.json").read_text())
    ir = dict(R_cam_from_base=cfg["rotation"], t_cam_from_base=cfg["translation"])
    cal = {"d435": {"ir1": ir}, "points": [{"P": cfg["face"]}], "ball_radius_m": 0.0}
    loc = IrBallLocator(cal, cfg["box"], *cfg["intrinsics"], shape=cfg["shape"])
    with (folder / "joined.csv").open() as f:
        run = [r for r in csv.DictReader(f) if r["run_at_exposure"] and
               (not controller or r["controller"] == controller)]
    names = {r["controller"] for r in run}
    if len(names) != 1:
        raise ValueError(f"需要一次有完整 RUN 时间窗的记录。请检查 joined.csv 或用 --controller 指定一场 {names}")
    index = {r["image"]: r for r in run if r["image"]}
    rows = []
    for f in events(folder / "frames.jsonl"):
        name = f["image"]
        if name not in index:
            continue
        h = index.pop(name)
        if float(h["t_meas"]) != f["t_meas"] or int(h["frame_l"]) != f["frame_l"]:
            raise ValueError(f"{name} 的帧号或曝光时间与 joined.csv 不符")
        arc = f["arc"]
        done = f.get("t_arc_done")
        rows.append(dict(episode=h["run_at_exposure"], frame_l=f["frame_l"], frame_r=f["frame_r"],
                         t_meas=f["t_meas"], image=name, regular=f["result"], in_volume=f["in_volume"],
                         arc_reason=arc["reason"], searched="seed_uv" in arc,
                         candidate=arc["reason"] == "arc_candidate", arc_ms=f.get("arc_ms"),
                         exposure_to_arc_done_ms=1000*(done-f["t_meas"]) if done is not None else None,
                         left_uv=arc.get("left_uv"), right_uv=arc.get("right_uv"), xyz_m=arc.get("xyz_m")))
    if index:
        raise ValueError("joined.csv 列出的图像在 frames.jsonl 中缺失")
    return loc, rows, dict(controller=names.pop(), run_frames=len(run), saved=len(rows),
                           episodes=len({r["run_at_exposure"] for r in run}),
                           missing_images=len(run)-len(rows),
                           run_regular_zero=sum(h["in_volume"]=="0" for h in run),
                           missing_regular_zero=sum(h["in_volume"]=="0" and not h["image"] for h in run),
                           run_left_frame_gaps=sum(int(h["left_frame_gap"] or 0) for h in run))


def stereo(loc, uv):
    """Triangulate independent clicks with the same averaged vertical pixel as arc."""
    (ul, vl), (ur, vr) = uv
    if abs(vl-vr) >= 4:
        raise ValueError("vertical mismatch")
    vm = (vl+vr) / 2
    status, ref = loc.match(ul, vm, ur, vm, *loc.pose[:2])
    if ref is None:
        raise ValueError(status)
    return ref, status, .020 * (ul-ur) / loc.B


def label(folder, loc, targets, labels, path):
    """Each click opens or recentres a 6x view. No detections, track or seed on screen."""
    i = next((j for j, r in enumerate(targets) if r["image"] not in labels), 0)
    if not targets:
        return
    print("左右各点球心，放大后可再点微调。回车保存，空格恢复全幅。"
          "n 两眼均确认无球，u 遮挡、单眼或不确定，b 上一帧，q 暂停。")
    win = "DM stereo labels"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win, 1280, 430)
    try:
        while i < len(targets):
            r = targets[i]
            name = r["image"]
            pair = read_pair(folder, name)
            _, h, w = pair.shape
            centers = list(labels.get(name, {}).get("centers", [None, None]))

            def click(evt, x, y, flags, userdata):
                if evt != cv2.EVENT_LBUTTONDOWN or not (0 <= x < 2*w and 0 <= y < h):
                    return
                eye, u = divmod(x, w)
                p = centers[eye]
                uv = (u, y) if p is None else (p[0]+(u-w//2)/6, p[1]+(y-h//2)/6)
                if 0 <= uv[0] < w and 0 <= uv[1] < h:
                    centers[eye] = uv

            cv2.setMouseCallback(win, click)
            while True:
                view = []
                for img, p in zip(pair, centers):
                    if p is not None:
                        M = np.array([[6, 0, w//2-6*p[0]], [0, 6, h//2-6*p[1]]])
                        img = cv2.warpAffine(img, M, (w, h))
                    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
                    if p is not None:
                        cv2.drawMarker(rgb, (w//2, h//2), (0, 185, 255), markerSize=17)
                    view.append(rgb)
                canvas = cv2.copyMakeBorder(np.hstack(view), 0, 50, 0, 0, cv2.BORDER_CONSTANT)
                line = (f"{i+1}/{len(targets)}   CLICK L + R   ENTER save   SPACE reset   N absent   "
                        f"U unclear   B previous   Q pause    {labels.get(name, {}).get('label', '')}")
                cv2.putText(canvas, line, (8,h+33), cv2.FONT_HERSHEY_SIMPLEX, .8, (255,255,255), 1, cv2.LINE_AA)
                cv2.imshow(win, canvas)
                k = cv2.waitKey(35) & 255
                if k in (27, ord("q")) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                    return
                if k == ord("b"):
                    i = max(i-1, 0)
                    break
                if k == 32:
                    centers[:] = [None, None]
                if k in (10, 13) and None not in centers:
                    try:
                        stereo(loc, centers)
                    except ValueError:
                        print("双目标注的行差或视差无效，请重标或按 u")
                        continue
                    ann = dict(label="ball", centers=centers)
                elif k in (ord("n"), ord("u")):
                    ann = dict(label="absent" if k == ord("n") else "unclear")
                else:
                    continue
                labels[name] = dict(t_meas=r["t_meas"], **ann)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(labels, indent=1))
                tmp.replace(path)
                i += 1
                break
    finally:
        cv2.destroyAllWindows()


def stats(values):
    a = [x for x in values if x is not None]
    if not a:
        return {"n": 0}
    return dict(n=len(a), median=float(np.median(a)), p95=float(np.percentile(a, 95)), maximum=float(max(a)))


def fraction(n, d):
    return dict(numerator=n, denominator=d, fraction=n/d if d else None)


def score(loc, rows, labels):
    # All zero-match frames are shown, even when the arc predictor did not start a search.
    # No arc on ambiguous frames. No label inferred from regular detection, EKF, or the next ball.
    targets = [r for r in rows if r["in_volume"] == 0]
    for r in targets:
        ann = labels.get(r["image"], {})
        if ann and ann["t_meas"] != r["t_meas"]:
            raise ValueError("手标曝光时间不匹配")
        state = r["label"] = ann.get("label", "unlabeled")
        r["verdict"] = state
        if state == "absent":
            r["verdict"] = "false_alarm" if r["candidate"] else "true_negative"
        elif state == "ball":
            ref, status, radius = stereo(loc, ann["centers"])
            r.update(manual_uv=ann["centers"], manual_xyz_m=ref.tolist(), manual_volume=status,
                     radius_px=radius, verdict="missed")
            if r["candidate"]:
                d = np.array([r["left_uv"], r["right_uv"]])-ann["centers"]
                dl, dr = np.linalg.norm(d, axis=1)
                delta = 1000*(np.asarray(r["xyz_m"])-ref)
                r.update(left_error_px=dl, right_error_px=dr, dx_mm=delta[0], dy_mm=delta[1],
                         dz_mm=delta[2], error_mm=float(np.linalg.norm(delta)),
                         verdict="on_ball" if max(dl, dr) <= radius else "wrong_location")
    cs = [r for r in targets if r["candidate"]]
    c = Counter(r["verdict"] for r in targets)
    good = c["on_ball"]
    fp = c["wrong_location"] + c["false_alarm"]
    searched = [r for r in targets if r["searched"]]
    return dict(
        regular_zero=len(targets), searched=len(searched), candidates=len(cs), verdicts=dict(c),
        adjudicable=len(targets)-c["unlabeled"]-c["unclear"], unlabeled=c["unlabeled"],
        unclear=c["unclear"], candidates_unlabeled=sum(r["label"]=="unlabeled" for r in cs),
        candidates_manual_outside=sum(r.get("manual_volume")=="outside_volume" for r in cs),
        candidate_labels=dict(Counter(r["label"] for r in cs)),
        precision=fraction(good,good+fp), false_discovery=fraction(fp,good+fp),
        false_positive_absent=fraction(c["false_alarm"], c["false_alarm"]+c["true_negative"]),
        false_positive_searched_absent=fraction(sum(r["verdict"]=="false_alarm" for r in searched),
                                                sum(r["label"]=="absent" for r in searched)),
        labeled_candidate_coverage=fraction(good+fp,len(cs)),
        relative_to_manual_mm=stats(r.get("error_mm") for r in cs),
        on_ball_mm=stats(r.get("error_mm") for r in cs if r["verdict"]=="on_ball"),
        search_compute_ms=stats(r["arc_ms"] for r in searched),
        candidate_compute_ms=stats(r["arc_ms"] for r in cs),
        candidate_exposure_to_writer_done_ms=stats(r["exposure_to_arc_done_ms"] for r in cs),
        rule="Both arc centres inside the projected 20 mm radius of the independently marked ball. "
             "3D differences use the same calibration. Unclear and unlabeled frames are excluded. "
             "Writer delay includes queueing and offline diagnostics, not live fallback latency.")


def review(folder, interactive=False, controller=None):
    loc, rows, summary = read_run(folder, controller)
    path = folder/"arc_labels.json"
    labels = json.loads(path.read_text()) if path.exists() else {}
    targets = [r for r in rows if r["in_volume"] == 0]
    if interactive:
        print(f"本场 RUN 零匹配 {summary['run_regular_zero']} 帧，其中 {len(targets)} 帧有双目原图。"
              f"未审阅 {sum(r['image'] not in labels for r in targets)} 帧。")
        label(folder, loc, targets, labels, path)
    summary.update(score(loc, rows, labels))
    with (folder/"arc_review.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)) or ["image"])
        writer.writeheader()
        writer.writerows(rows)
    (folder/"arc_review.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--controller", help="joined.csv controller column if the recording contains multiple runs")
    p.add_argument("--label", action="store_true", help="label both eyes of every RUN frame without a regular pair")
    args = p.parse_args()
    print(json.dumps(review(args.folder, args.label, args.controller), indent=2))
