#!/usr/bin/env python3
"""After moving the D435i: where is the bounce volume in the infrared image, and what is behind it?

No camera-to-robot calibration needed: the paddle is found in the image (the tracker's PaddleDetector gives its 3D
centre), "up" comes from the camera's own accelerometer, so the column of points 0-50 cm above the paddle centre can
be projected into the image. For each height: image position, ball radius in pixels, and the brightness of the
background there (the ball has to be brighter than the background in infrared, so a dark background is best).

Put the arm at the bounce start pose first (real/goto_pose.py --backend real) so the paddle is where it bounces.
Camera only; stop the infrared tracker first.

    python tools/view_check.py
    python tools/view_check.py --manual-center  # click a mark on the paddle in both IR views
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
sys.path.insert(0, str(ROOT / "tools"))
from d435_ball_tracker import measure_gravity, world_from_cam  # noqa: E402

from rebot_lab.perception.camera import StereoCamera  # noqa: E402
from rebot_lab.perception.paddle_detector import PaddleDetector  # noqa: E402


def pick_paddle_center(cam: StereoCamera, L: np.ndarray, R: np.ndarray) -> np.ndarray | None:
    window = "Paddle center - left IR | right IR"
    pair = cv2.cvtColor(np.hstack((L, R)), cv2.COLOR_GRAY2BGR)
    clicks: list[tuple[int, int] | None] = [None, None]

    def on_mouse(event, x, y, _flags, _param):
        if event == cv2.EVENT_LBUTTONDOWN:
            side = int(x >= cam.width)
            clicks[side] = (x - side * cam.width, y)

    print("Click the same mark at the paddle center in both IR views. Enter confirms, q quits.", flush=True)
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        cv2.setMouseCallback(window, on_mouse)
        while True:
            view = pair.copy()
            for side, point in enumerate(clicks):
                if point is not None:
                    x, y = point
                    cv2.drawMarker(view, (x + side * cam.width, y), (0, 255, 0))
            cv2.imshow(window, view)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                return None
            left, right = clicks
            if key in (10, 13) and left is not None and right is not None:
                uL, vL = left
                uR, vR = right
                center = cam.triangulate(uL, vL, uR, vR)
                if abs(vL - vR) <= 4 and center is not None:
                    print(f"paddle center selected: {np.linalg.norm(center):.2f} m from the camera")
                    return center
                print("The stereo points do not match. Click the same mark in both views again.", flush=True)
    finally:
        cv2.destroyWindow(window)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manual-center", action="store_true", help="click the paddle center in both IR images")
    args = parser.parse_args()
    out = ROOT / "logs" / "camera" / "view_check.png"
    up, g = measure_gravity(1.0)
    Rw = world_from_cam(up)
    tilt = np.degrees(np.arcsin(max(-1.0, min(1.0, -up[2]))))
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
    cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 90)
    prof = pipe.start(cfg)
    dev = prof.get_device().first_depth_sensor()
    dev.set_option(rs.option.emitter_enabled, 0.0)
    dev.set_option(rs.option.enable_auto_exposure, 0.0)
    dev.set_option(rs.option.exposure, 1000.0)
    dev.set_option(rs.option.gain, 64.0)
    Ls, Rs = [], []
    for k in range(70):
        fs = pipe.wait_for_frames(2000)
        if k >= 30:
            Ls.append(np.asanyarray(fs.get_infrared_frame(1).get_data()).copy())
            Rs.append(np.asanyarray(fs.get_infrared_frame(2).get_data()).copy())
    ir1 = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    K = ir1.get_intrinsics()
    base = abs(ir1.get_extrinsics_to(ir2).translation[0])
    pipe.stop()
    L = np.median(np.array(Ls), axis=0).astype(np.uint8)
    R = np.median(np.array(Rs), axis=0).astype(np.uint8)
    T = np.eye(4)
    T[:3, :3] = Rw
    cam = StereoCamera(width=848, height=480, fx=K.fx, fy=K.fy, cx=K.ppx, cy=K.ppy, baseline=base, T_base_cam=T)
    print(f"camera looks {tilt:.0f} deg below the horizon (accelerometer |a| = {g:.2f} m/s^2)")
    vis = cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)
    if args.manual_center:
        c = pick_paddle_center(cam, L, R)
    else:
        obs = PaddleDetector(cam, radius=0.0733).detect(L, R, acquire=True)
        c = obs.center if obs is not None else None
        if obs is None:
            print("paddle NOT found in the infrared image. If the center is visible, try --manual-center.")
        else:
            dist = float(np.linalg.norm(c))
            print(f"paddle found: {dist:.2f} m from the camera, face tilt {obs.tilt_deg:.1f} deg, image ellipse "
                  f"{np.round(obs.ellL[0], 0)} size {np.round(obs.ellL[1], 0)}")
            cv2.ellipse(vis, (tuple(int(x) for x in obs.ellL[0]), tuple(int(x / 2) for x in obs.ellL[1]), obs.ellL[2]),
                        (255, 128, 0), 1)
    if c is not None:
        print(f"{'above the face':>15s} {'image (u, v)':>14s} {'ball r px':>9s} {'background':>10s}")
        for h in np.arange(0.0, 0.501, 0.05):
            p = c + np.array([0.0, 0.0, h + 0.02])
            uL, v, _, _ = cam.project(p)
            r = cam.radius_px(p, 0.02)
            inside = 0 <= uL < 848 and 0 <= v < 480
            bg = None
            if inside:
                yy, xx = np.mgrid[0:480, 0:848]
                m = ((xx - uL) ** 2 + (yy - v) ** 2 < (2.5 * r) ** 2) & ((xx - uL) ** 2 + (yy - v) ** 2 > (1.2 * r) ** 2)
                bg = float(np.median(L[m]))
                cv2.circle(vis, (int(uL), int(v)), int(r), (0, 255, 0), 1)
                cv2.putText(vis, f"{int(round(100 * h))}", (int(uL + r + 3), int(v + 4)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.4, (0, 255, 0), 1)
            print(f"{100 * h:12.0f} cm {('(%4.0f, %4.0f)' % (uL, v)) if inside else 'outside':>14s} {r:9.1f} "
                  f"{('%10.0f' % bg) if bg is not None else '         -'}")
    out.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out), vis):
        raise OSError(f"Could not save infrared image to {out}")
    print("image:", out)


if __name__ == "__main__":
    main()
