"""Free fall at the new fixed camera pose. Independent of UDP and arm control."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import time
from uuid import uuid4

import cv2
import numpy as np

from dm_static_ball import DM_BOX, IrPair, grab, locator, spec
from dm_ir_cache import IrCache
from dm_recorder import metadata

TITLE = "DM | free fall | IR only | no UDP"
SECONDS = 30


def projected(loc, above):
    rot, tr = loc.pose[:2]
    x, y, z = rot @ (loc.c0 + [0, 0, above]) + tr
    if z <= 0:
        raise ValueError("工作位在相机后方，请核对外参")
    return (round(loc.cx + loc.fx*x/z), round(loc.cy + loc.fy*y/z)), float(
        loc.fx * spec.BOUNCE.BALL_RADIUS / z)


def setup(split):
    raw = (split / "joint_candidate.json").read_bytes()
    meta = json.loads(raw)
    if spec.ARM != "dm" or meta["schema"] != "dm_aruco_joint_candidate":
        raise ValueError("仅适用 DM 和新机位联合标定")
    box = json.loads(DM_BOX.read_text())
    loc = locator(meta, meta["T_ir1_from_base"], box)
    # Same grey, shape and stereo gates. Scale the reference size and ROI padding together.
    scaled = dict(box, r_ref=projected(loc, spec.BOUNCE.BALL_RADIUS)[1])
    loc = locator(meta, meta["T_ir1_from_base"], scaled)
    info = dict(candidate=meta, calibration_sha256=sha256(raw).hexdigest(),
                original_box=box, mode="free_fall", board_mode="off", arc_mode="offline",
                exposure_us=1400, gain=80, fps=90, udp=False)
    return loc, scaled, info


def alignment(loc, left, right):
    """Preview only. Compare the bright patch at the guide in both eyes, even while held."""
    (x, y), radius = projected(loc, .23)
    window = left[y-29:y+30, x-29:x+30]
    search = right[y-29:y+30, x-29-72:x+30-15]
    if window.shape != (59, 59) or search.shape != (59, 116):
        return None
    # A hand can merge with the contour. Do not use this coarse guide as a ball detection.
    if np.count_nonzero(window[12:47, 12:47] >= 145) < 40:
        return None
    corr = cv2.matchTemplate(search, window, cv2.TM_CCOEFF_NORMED)[0]
    if corr.max() < .8:
        return None
    disparity = 72 - int(corr.argmax())
    return loc.fx * (spec.BOUNCE.BALL_RADIUS / radius - loc.B / disparity)


def preview(loc, image, status, points=(), right=None):
    view = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    start, r = projected(loc, .23)
    end, _ = projected(loc, -.05)
    cv2.line(view, start, end, (255, 210, 40), 1, cv2.LINE_AA)
    color = (255, 210, 40)
    if right is not None:
        delta = alignment(loc, image, right)
        label = "CENTER BALL"
        if delta is not None:
            if abs(delta) < .045:
                label, color = "OK - DROP", (40, 255, 40)
            else:
                label = ("AWAY" if delta > 0 else "CLOSER") + f" ~{abs(delta)*100:.0f} cm"
                color = (40, 155, 255)
        cv2.putText(view, label, (start[0]+36, start[1]), 0, .7, color, 2, cv2.LINE_AA)
    cv2.circle(view, start, round(r+5), color, 2)
    for _, u, v, rs in points:
        cv2.circle(view, (round(u), round(v)), round(rs),
                   (0, 255, 0) if len(points) == 1 else (20, 90, 255), 2)
    cv2.rectangle(view, (0, 0), (847, 31), (0, 0, 0), -1)
    cv2.putText(view, status, (10, 22), 0, .58, (0, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(TITLE, view)


def record(cache, loc, times, left, right):
    t, fn, tr, nr = times
    wall, mono = time.time(), time.perf_counter()
    points, nl, nright = loc.locate(left, right)
    info = dict(frame_l=fn, frame_r=nr, t_right=tr, t_grab=wall, grab_mono=mono,
                regular_ms=1000*(time.perf_counter()-mono), t_located=time.time(),
                sent_source="", t_ball_sent=None, live_left=nl, live_right=nright if nl else None)
    cache.submit(cache.received+1, t, left, right, loc, points, info)
    return points


def run(split):
    import pyrealsense2 as rs

    loc, box, config = setup(split)
    cv2.setNumThreads(1)
    cache = None
    cam = IrPair(config["exposure_us"], config["gain"])
    try:
        device = cam.pipe.get_active_profile().get_device()
        k = cam.K
        meta = config["candidate"]
        if device.get_info(rs.camera_info.serial_number) != meta["serial"] or not np.allclose(
                [k.fx, k.fy, k.ppx, k.ppy, cam.B], meta["intrinsics"], atol=1e-6, rtol=0):
            raise ValueError("设备或内参与候选标定不符")
        cv2.namedWindow(TITLE, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(TITLE, 1100, 650)
        print(f"相机 {meta['serial']}，新联合外参，参考半径 {box['r_ref']:.2f} px。无 UDP，无电机控制。")
        print("预览中。保持灯光稳定，画面中无球、无人手时，在图像窗口按一次空格。"
              "对准圆圈，AWAY 远离相机，CLOSER 靠近，绿圈 OK 后松手。Q 提前结束。", flush=True)
        while True:
            times, left, right = grab(cam)
            if cache is None:
                preview(loc, left, "CLEAR VIEW   |   SPACE to learn background    Q to quit")
            else:
                points = record(cache, loc, times, left, right)
                remaining = SECONDS - (time.perf_counter() - start)
                if cache.error or remaining <= 0:
                    break
                if cache.received % 4:
                    continue
                preview(loc, left, f"READY   {remaining:4.1f}s  |  saved {cache.saved}"
                        f"  lost {cache.dropped}  |  Q to finish", points, right=right)
                if cache.received % 180 == 0:
                    print(f"剩余 {remaining:.1f} 秒，已保存 {cache.saved}，丢弃 {cache.dropped}", flush=True)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(TITLE, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == 32 and cache is None:
                preview(loc, left, "EMPTY BACKGROUND  |  Wait for READY")
                cv2.waitKey(1)
                samples = []
                for i in range(180):
                    frame = grab(cam)
                    if i % 3 == 0:
                        samples.append(frame[1:])
                loc.set_empty(*np.median(np.stack(samples), axis=0).astype(np.uint8))
                del samples
                name = datetime.now().strftime("drop_%Y%m%d_%H%M%S_") + uuid4().hex[:8]
                cache = IrCache(split.parent / name, loc, box, dict(**metadata(), **config, domain=cam.domain))
                print(f"可以自然落球，最多 {SECONDS} 秒。原图目录 {cache.folder}", flush=True)
                start = time.perf_counter()
    finally:
        try:
            cam.close()
            cv2.destroyAllWindows()
        finally:
            if cache is not None:
                cache.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="新机位双目自然落球，只开相机，离线分析，不发 UDP。")
    parser.add_argument("split", type=Path, help="包含 joint_candidate.json 的目录")
    run(parser.parse_args().split.resolve())
