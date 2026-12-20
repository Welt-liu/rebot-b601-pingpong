"""Join an IR recording to the matching DM controller logs by left frame ID and exact exposure timestamp."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRA = ("episode", "phase", "result", "t_rx", "t_sense", "t_pose", "radius_mm", "center_height_mm",
         "read_radius_mm", "read_center_height_mm", "gap_ms", "prior_dx_mm", "prior_dy_mm", "prior_dz_mm")


def events(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def join(folder, logs, output):
    if (folder / "live.jsonl").exists() and not (folder / "frames.jsonl").exists():
        raise ValueError(f"请等相机采集和离线分析完成。分析中断后可运行 python tools/dm_ir_replay.py --postprocess {folder}")
    # timing includes frames dropped by a busy image writer. Never label these as camera dropouts.
    frames = {}
    for v in events(folder / "timing.jsonl"):
        frames[v["frame_seq"]] = {**v, "image": "", "detector": "not_saved", "arc_result": ""}
    for v in events(folder / "frames.jsonl"):
        # Avoid retaining full-resolution contours for an entire recording in memory.
        row = frames.setdefault(v["seq"], {k: v.get(k) for k in
                                ("frame_l", "frame_r", "t_meas", "t_ball_sent", "in_volume",
                                 "regular_ms", "sent_source")})
        row.update(image=v["image"], detector=v["result"], arc_result=v["arc"]["reason"],
                   arc_ms=v.get("arc_ms"), t_arc_done=v.get("t_arc_done"),
                   n_left=v.get("n_left"), n_right=v.get("n_right"), matched=v.get("matched"))
        board = v.get("board", {})
        row.update(board_reason=board.get("reason"), board_method=board.get("method"),
                   board_ms=board.get("ms"), t_board_done=v.get("t_board_done"))
        for axis, value in zip("xyz", board.get("arc_xyz_m", ())):
            row[f"board_{axis}_m"] = value
        for side in ("left", "right"):
            blob = v["arc"].get(side + "_blob", {})
            row[side + "_gate"] = "+".join(blob.get("gate", []))
            row[side + "_r_px"] = blob.get("r")
    by_key = {(v["frame_l"], v["t_meas"]): v for v in frames.values()}
    if len(frames) != len(by_key):
        raise ValueError("重复帧号和曝光时间，无法唯一关联。")
    ends = []
    counts = Counter()
    periods = []
    for path in logs:
        with path.open() as f:
            reader = csv.DictReader(f)
            if "t_exposure" not in (reader.fieldnames or ()):
                continue
            start = None
            matched = 0
            windows = []
            for row in reader:
                if row["frame"]:
                    key = int(row["frame"]), float(row["t_exposure"])
                    if key in by_key:
                        rec = by_key[key]
                        if "controller" in rec:
                            raise ValueError(f"多份控制日志重复匹配帧 {key}")
                        rec.update(controller=path.stem, **{k:row.get(k, "") for k in EXTRA})
                        matched += 1
                elif row["result"] == "run_start":
                    start = float(row["t_sense"])
                elif start is not None:
                    windows.append((start, float(row["t_sense"]), row["episode"], path.stem, row["result"]))
                    start = None
            if matched:
                print(path.name, "匹配", matched, "帧")
                periods.extend(windows)
                ends.extend(w[-1] for w in windows)
    if not any("controller" in f for f in frames.values()):
        raise ValueError("没有匹配的控制端帧号和曝光时间，请核对记录目录与 *_vision.csv。")
    periods.sort()
    columns = ["frame_l","frame_r","t_meas","t_ball_sent","image","detector","arc_result","controller",
               "n_left","n_right","matched","in_volume","left_gate","right_gate","left_r_px","right_r_px",
               *EXTRA,"run_at_exposure","end_reason","outcome","left_frame_gap","send_to_rx_ms","rx_to_sense_ms",
               "regular_ms","arc_ms","t_arc_done","sent_source",
               "board_reason","board_method","board_x_m","board_y_m","board_z_m","board_ms","t_board_done"]
    i = 0
    last = None
    arc_count = merged_count = 0
    with output.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        for _,v in sorted(frames.items()):
            while i < len(periods) and periods[i][1] < v["t_meas"]:
                i += 1
            if i < len(periods) and periods[i][0] <= v["t_meas"]:
                _,_,episode,run,reason = periods[i]
                v.update(run_at_exposure=episode, end_reason=reason)
                v.setdefault("controller",run)
                v["outcome"] = v.get("result") or ("sent_not_in_sense" if v["t_ball_sent"] else v["detector"])
                counts[v["outcome"]] += 1
                if v.get("arc_result") == "arc_candidate":
                    arc_count += 1
                    merged_count += any("outer_radius" in v[k] for k in ("left_gate", "right_gate"))
            if v.get("t_rx") and v["t_ball_sent"]:
                # t_ball_sent is sampled just after sendto and t_sense just before queue drain.
                v["send_to_rx_ms"] = round((float(v["t_rx"])-v["t_ball_sent"])*1000, 3)
                v["rx_to_sense_ms"] = round((float(v["t_sense"])-float(v["t_rx"]))*1000, 3)
            v["left_frame_gap"] = max(0, v["frame_l"]-last-1) if last is not None else 0
            last = v["frame_l"]
            w.writerow(v)
    print("已结束回合", dict(Counter(ends)), "按曝光落在这些回合内的帧", dict(counts))
    print("回合内圆弧候选", arc_count, "其中至少一眼轮廓外接圆半径超限", merged_count)
    print("sent_not_in_sense 包含回位时清空的消息，不能据此认定 UDP 丢包。")
    print(output)
    return counts


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--vision", type=Path, nargs="+", help="默认按帧号及曝光时间匹配本机记录")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    join(a.folder, a.vision or sorted((ROOT/"logs/bounce").glob("bounce_real_*_vision.csv")),
         a.output or a.folder/"joined.csv")
