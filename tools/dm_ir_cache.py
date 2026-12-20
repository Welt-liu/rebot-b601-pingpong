"""Record original stereo pairs and live detections. Diagnostics runs only in replay."""
import json
import os
import shutil
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from queue import Full, Queue
from threading import Thread

import cv2
import numpy as np
from dm_ir_storage import PairEncoder, STREAM
from dm_recorder import Recorder, encode
from two_camera_capture import GrayFinder, ir_candidates


# Translate for the operator only. JSON keeps the original detector and error codes.
_STORAGE_LIMIT = "IR capture storage limit reached"
_LABELS = {
    "valid": "单个候选", "ambiguous": "多个候选", "no_left": "左目无候选",
    "no_right": "右目无候选", "unmatched": "双目未匹配", "outside_volume": "工作区外",
}


@dataclass
class Frame:
    seq: int
    t: float
    left: np.ndarray
    right: np.ndarray
    background: tuple
    pts: list
    info: dict


class Diagnostics:
    """Use a separate filter for the old arc search. Its centre is a static HOME prior."""
    def __init__(self, loc, box, *, record_board=False, scale_arc=False):
        from dm_arc import Arc, near_face_radius_range
        from dm_board_check import BoardCheck

        self.loc = loc
        self.finder = GrayFinder(box["g_lo"], box["g_hi"], box.get("r_ref"))
        self.arc = Arc(loc, radius_range=near_face_radius_range(loc)) if scale_arc else Arc(loc)
        self.previous = None
        self.pose = loc.pose
        # Use the background selected at exposure time for each replayed pair.
        self.board_loc = copy(loc) if record_board else None
        self.board = BoardCheck() if record_board else None

    @staticmethod
    def contour_at(uv, accepted, stage):
        # Only the independently fitted arc centre provides a location to query.
        # A predicted seed alone cannot identify which observed contour was the ball.
        for c in accepted + stage["rejected"]:
            if cv2.pointPolygonTest(np.asarray(c["contour"], np.int32), tuple(uv), False) >= 0:
                return dict(gate=c.get("reasons", ["accepted"]), r=c["r"], rs=c["rs"], fill=c["fill"])
        return {"gate": ["no_retained_contour"]}

    def inspect(self, f):
        stages = [{}, {}]
        left, right = [
            ir_candidates(self.finder, img, bg, roi, diagnostics=diag)
            for img, bg, roi, diag in zip(
                (f.left, f.right), f.background, self.pose[3:], stages, strict=True
            )
        ]
        pairs = []
        board_pairs = []
        matched = in_volume = 0
        for i, l in enumerate(left):
            for j, r in enumerate(right):
                u, v = l["u"], l["v"]
                a, b = r["u"], r["v"]
                status, pt = self.loc.match(u, v, a, b, *self.pose[:2])
                row = dict(left=i, right=j, disp_px=u-a, dy_px=v-b, status=status)
                if pt is not None:
                    matched += 1
                    row["xyz_m"] = pt.tolist()
                    in_volume += status == "in_volume"
                    if self.board_loc is not None and self.board_loc.board_match(pt):
                        board_pairs.append((pt, u, v, l["rs"], u-a))
                pairs.append(row)
        if self.previous is not None and (
            self.previous[0] is not f.background or self.previous[1] + 1 != f.seq
        ):
            self.arc = type(self.arc)(self.loc, radius_range=self.arc.radius_range)
            if self.board is not None:
                self.board = type(self.board)()
        self.previous = f.background, f.seq
        start = time.perf_counter()
        hit = self.arc.detect(self.loc, f.t, f.left, f.right, f.pts)
        arc_ms = (time.perf_counter() - start) * 1000
        if hit is not None:
            for eye, uv, candidates, stage in zip(("left", "right"), hit[1], (left, right), stages, strict=True):
                self.arc.status[eye + "_blob"] = self.contour_at(uv, candidates, stage)
        result = ("valid" if len(f.pts) == 1 else "ambiguous" if f.pts else
                  "no_left" if not left else "no_right" if not right else
                  "unmatched" if not matched else "outside_volume")
        record = dict(result=result, left=left, right=right, n_left=len(left), n_right=len(right),
                      stages=stages, pairs=pairs, matched=matched, reconstructed=in_volume,
                      arc=self.arc.status, arc_ms=arc_ms)
        if self.board is not None:
            self.board_loc.used_background = f.background
            record["board"] = self.board.inspect(self.board_loc, f.t, f.left, f.right, board_pairs)
        return record


class IrCache:
    @property
    def error_message(self):
        return "红外原图存储空间不足或已达写入上限" if self.error == _STORAGE_LIMIT else self.error

    def __init__(self, folder, loc, box, metadata, *, max_bytes=None, capacity=96):
        shape = loc.empty_L.shape if loc.empty_L is not None else loc.shape
        self.encoder = PairEncoder(shape)
        self.folder = Path(folder)
        self.folder.mkdir(exist_ok=False, parents=True)
        if max_bytes is None:
            max_bytes = max(0, shutil.disk_usage(self.folder).free - 2 * 1024**3)
        self.remaining = max_bytes
        self.queue = Queue(maxsize=capacity)
        self.saved = self.dropped = self.received = self.peak_queue = 0
        self.error = None
        self.results = Counter()
        self.reference = None
        self.empty_index = 0
        config = dict(
            metadata, box=box, intrinsics=[loc.fx, loc.fy, loc.cx, loc.cy, loc.B],
            face=loc.c0.tolist(), rotation=loc.pose[0].tolist(), translation=loc.pose[1].tolist(),
            roi=loc.pose[3:], max_bytes=max_bytes, continuous=True, shape=shape, queue_capacity=capacity,
            storage="uint8-row-delta-zstd-v1", diagnostics="offline", volume=loc.volume,
        )
        (self.folder / "config.json").write_text(json.dumps(config, indent=2))
        self.trace = Recorder(self.folder, "timing")
        self.worker = Thread(target=self._run, daemon=True, name="dm-ir-writer")
        self.worker.start()

    def submit(self, seq, t, left, right, loc, pts, info):
        self.received += 1
        # IrPair.grab owns both arrays. The detector creates new points for each
        # frame, and learn_empty replaces the background instead of mutating it.
        result = ("valid" if len(pts) == 1 else "ambiguous" if pts else
                  "no_left" if not info.get("live_left") else "no_right" if not info.get("live_right")
                  else "outside_volume" if loc.matched else "unmatched")
        info = dict(info, points=pts, result=result, in_volume=len(pts), live_matched=loc.matched)
        queued = False
        if not self.error:
            try:
                self.queue.put_nowait(Frame(seq, t, left, right, loc.used_background, pts, info))
                self.peak_queue = max(self.peak_queue, self.queue.qsize())
                queued = True
            except Full:
                pass
        if not queued:
            self.dropped += 1
        self.trace.emit("ir", frame_seq=seq, t_meas=t, queued=queued,
                        sent_xyz_m=pts[0][0] if len(pts) == 1 and info.get("t_ball_sent") is not None else None,
                        **info)

    def _reserve(self, size):
        if self.remaining < size or (
            self.saved % 90 == 0 and shutil.disk_usage(self.folder).free < 1024**3
        ):
            raise OSError(_STORAGE_LIMIT)
        self.remaining -= size

    def _write(self, f, log):
        if self.reference is not f.background:
            if f.background[0] is not None:
                self.empty_index += 1
                self._reserve(sum(img.nbytes for img in f.background))
                np.save(self.folder / f"empty_{self.empty_index}.npy", np.stack(f.background), allow_pickle=False)
            self.reference = f.background
        data = self.encoder.encode(f.left, f.right)
        self._reserve(len(data))
        name = f"{STREAM}#{self.images.tell()}:{len(data)}"
        self.images.write(data)
        row = dict(f.info, seq=f.seq, t_meas=f.t, image=name,
                   empty=self.empty_index if f.background[0] is not None else 0)
        if len(f.pts) == 1:
            row["final_xyz_m"] = f.pts[0][0].tolist()
        log.write(json.dumps(row, default=encode, allow_nan=False) + "\n")
        self.results[row["result"]] += 1
        self.saved += 1

    def _run(self):
        try:
            with ((self.folder / "live.jsonl").open("x") as log,
                  (self.folder / STREAM).open("xb") as images,
                  ThreadPoolExecutor(max_workers=1, thread_name_prefix="dm-ir-sync") as disk):
                self.images = images
                # Linux can otherwise hold tens of seconds of dirty images in RAM.
                # At most one sync in flight. Never block capture or queue sync jobs.
                pending = None
                synced = 0
                while (cur := self.queue.get()) is not None:
                    self._write(cur, log)
                    if self.saved - synced >= 90 and (pending is None or pending.done()):
                        if pending is not None:
                            pending.result()
                        images.flush()
                        log.flush()
                        pending = disk.submit(os.fsync, images.fileno())
                        synced = self.saved
                if pending is not None:
                    pending.result()
                images.flush()
                os.fsync(images.fileno())
                log.flush()
                os.fsync(log.fileno())
        except Exception as exc:  # isolate disk errors from the capture loop
            self.error = str(exc) or type(exc).__name__
            print(f"\nDM IR 双目原图记录已停止，{self.error_message}。", file=sys.stderr, flush=True)

    def close(self):
        # Only after the camera has stopped. Never wait for disk from submit().
        self.trace.close()
        while self.worker.is_alive():
            try:
                self.queue.put(None, timeout=2)
                break
            except Full:
                print(f"相机已关闭，等待落盘，队列剩余 {self.queue.qsize()} 对。", flush=True)
        while self.worker.is_alive():
            self.worker.join(timeout=5)
            if self.worker.is_alive():
                print(f"相机已关闭，正在落盘，已保存 {self.saved}/{self.received} 对。", flush=True)
        summary = {
            "received": self.received, "saved": self.saved, "missing": self.received-self.saved,
            "queue_drops": self.dropped, "error": self.error, "timing_drops": self.trace.drops,
            "timing_error": self.trace.error, "results": self.results,
            "diagnostics": "offline", "peak_queue": self.peak_queue,
        }
        print(f"\nDM IR 双目记录汇总  接收 {self.received} 对，保存 {self.saved} 对，缺失 {summary['missing']} 对。"
              f"队列峰值 {self.peak_queue} 对，丢弃 {self.dropped} 对，时序丢失 {self.trace.drops} 条。"
              f"\n原图记录异常 {self.error_message or '无'}，时序记录异常 {self.trace.error or '无'}。", flush=True)
        if self.results:
            print("常规检测", "  ".join(f"{_LABELS.get(k, k)} {n}" for k, n in self.results.items()), flush=True)
        try:
            (self.folder / "summary.json").write_text(json.dumps(summary, indent=2))
        except OSError as exc:
            print(f"DM IR 无法保存双目记录汇总，{exc}", file=sys.stderr)
