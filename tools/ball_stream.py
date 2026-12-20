#!/usr/bin/env python3
"""使用 D435i 双目红外图像定位乒乓球（90 帧/秒），向本机 UDP 9870 发送球在机械臂基座坐标系中的位置。

常用命令
    REBOT_ARM=dm python tools/ball_stream.py --show --calibration joint --dm-ir-cache logs/camera/new_joint_run
    REBOT_ARM=dm python tools/ball_stream.py --show
    REBOT_ARM=dm python tools/ball_stream.py --show --dm-ir-cache logs/camera/new_run
    REBOT_ARM=dm python tools/ball_stream.py --board-check
    python tools/ball_stream.py --replay logs/camera/two_cam/20261206_213724

启动后保持拍面和画面内无球 3 秒。机械臂程序也可以通过 UDP 9871 发送 learn_empty 请求重拍背景。
根据灰度范围、背景变化、大小和圆度筛选轮廓，双目匹配后仅在工作区内有唯一候选时发送坐标。
默认颠球工作区为拍心前后、左右各 20 cm，拍面下方 5 cm 至上方 70 cm。
发送的 JSON 包含曝光时刻 t（主机秒）、球坐标 ball_base（米）、相机指向球的单位向量 ray 和帧号 n。
在相机窗口按 q 或 Esc 结束采集。无窗口时在相机终端按 Ctrl+C。
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import threading
import time
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402
from dm_cli import ZhArgumentParser  # noqa: E402
from drop_analysis import COLUMN_HALF, COLUMN_Z, column, in_column  # noqa: E402  (same work volume)

# lob rally (real/deploy_return.py): the corridor from the player to the paddle, robot base frame (m)
RETURN_BOX = ((0.25, 1.15), (-0.45, 0.65), (0.05, 1.30))  # player at 1.0-1.4 m: their hand / racket stays out
from two_camera_capture import GrayFinder, ir_candidates  # noqa: E402  (same ball rule)

CAL = ROOT / "logs" / "calib" / "cams_to_base.json"
DM_CAL = ROOT / "config" / "dm_wrist38_experiment.json"
DM_JOINT_CAL = ROOT / "config" / "dm_aruco_joint.json"
DM_BOX = ROOT / "config" / "dm_ir_box.json"
DM_SHA = "3edd05617f10ca0bc04d0916f6a63f58494db8a8738284b4e6836733cc7b1b06"
DM_JOINT_SHA = "b926dd0cc9969fa6bc30ef90b1d31852e27e4585dc356efcd4cc85909b9d9403"
DEPLOY = ("127.0.0.1", 9870)
CMD_PORT = 9871


def _dm_calibration(ir, **extra):
    """The work volume is centred on the DM paddle FK for either fixed camera pose."""
    from rebot_lab.urdf_fk import UrdfChain

    chain = UrdfChain(spec.bounce_urdf("dm"), tip_link=spec.PADDLE_LINK)
    center = chain.fk(spec.BOUNCE.DEFAULT_JOINT_POS)[:3, 3]
    radius = spec.BOUNCE.BALL_RADIUS
    return {"d435": {"ir1": ir}, "points": [{"P": center + [0., 0., radius]}],
            "ball_radius_m": radius, **extra}


def wrist38_calibration():
    if not DM_CAL.exists():
        raise SystemExit("没有本机历史 wrist38 外参。新机位请先按 docs/dm_calibration_port.md 标定并选 --calibration joint")
    content = DM_CAL.read_bytes()
    if sha256(content).hexdigest() != DM_SHA:
        raise SystemExit(f"38 点实验外参文件校验失败 {DM_CAL}")
    data = json.loads(content)
    pose = data["joint_solution"]
    ir = {"R_cam_from_base": pose["R_cam_from_base"], "t_cam_from_base": pose["t_cam_from_base_m"]}
    print(f"DM 38 点实验外参 {DM_CAL.name}，D435i {data['serial']}。原验收未通过，"
          "检查点中位 8.20 mm、最大 12.10 mm，Y 平均 +6.94 mm 未修正。"
          "没有机位参考图，须保持相机和基座位置不变。", flush=True)
    return _dm_calibration(ir, wrist38_intrinsics=data["intrinsics"])


def joint_digest():
    lock = DM_JOINT_CAL.with_suffix(".sha256")
    if not lock.exists() or not DM_JOINT_CAL.exists():
        raise SystemExit("联合外参校验失败，缺少本机外参或独立确认的 SHA-256。参见 docs/dm_calibration_port.md")
    return lock.read_text().strip()


def joint_calibration():
    """Use the locally pinned RGB + stereo solution and raw disparity."""
    digest = joint_digest()
    content = DM_JOINT_CAL.read_bytes()
    if sha256(content).hexdigest() != digest:
        raise SystemExit(f"新机位联合外参文件校验失败 {DM_JOINT_CAL}")
    data = json.loads(content)
    if data.get("schema") != "dm_aruco_joint_candidate":
        raise SystemExit("请使用本机 RGB 与双目联合标定结果")
    transform = np.asarray(data["T_ir1_from_base"])
    ir = {"R_cam_from_base": transform[:3, :3], "t_cam_from_base": transform[:3, 3]}
    print(f"DM 新机位联合外参候选 {DM_JOINT_CAL.name}，D435i {data['serial']}。"
          "白球绝对位置尚未独立验证。无自动机位修正，须保持相机和基座不动。", flush=True)
    return _dm_calibration(ir, joint_candidate=data, joint_sha=digest)


def joint_box(cal, box):
    """Scale both contour radius and ROI margin as in dm_drop_check.setup."""
    ir = cal["d435"]["ir1"]
    z = (ir["R_cam_from_base"] @ cal["points"][0]["P"] + ir["t_cam_from_base"])[2]
    fx = cal["joint_candidate"]["intrinsics"][0]
    return dict(box, r_ref=float(fx * cal["ball_radius_m"] / z))


def check_ir_profile(cal, fx, fy, cx, cy, baseline):
    expected = cal.get("wrist38_intrinsics")
    if "joint_candidate" in cal:
        expected = cal["joint_candidate"]["intrinsics"]
    if expected is not None and not np.allclose([fx, fy, cx, cy, baseline], expected, rtol=0, atol=1e-6):
        source = "新机位联合" if "joint_candidate" in cal else "38 点"
        raise ValueError(f"D435i 红外内参或基线与{source}标定不一致")


def newest_ir_summary():
    """Find the latest recording with a grey-level window from step 2."""
    for d in sorted((ROOT / "logs" / "camera" / "two_cam").glob("2*"), reverse=True):
        f = d / "summary.json"
        if not f.exists():
            continue
        try:
            S = json.loads(f.read_text())
        except ValueError:
            continue
        box = ((S.get("ref") or {}).get("d435") or {}).get("box")
        if S.get("d435_mode") == "ir" and box and "g_lo" in box:
            return f
    return None


class IrBallLocator:
    """Candidates in both infrared images -> base-frame points inside the work volume."""

    def __init__(self, cal: dict, box: dict, fx: float, fy: float, cx: float, cy: float, B: float, shape=(480, 848),
                 volume: str = "bounce"):
        ir = cal["d435"]["ir1"]
        self.R_cal, self.t_cal = np.array(ir["R_cam_from_base"]), np.array(ir["t_cam_from_base"])
        self.fx, self.fy, self.cx, self.cy, self.B = fx, fy, cx, cy, B
        self.shape = shape
        self.fin = GrayFinder(box["g_lo"], box["g_hi"], r_ref=box.get("r_ref"))
        self.margin = 2.5 * (box.get("r_ref") or 20.0)
        self.c0 = column(cal)
        self.volume = volume  # "bounce": +-20 cm around the paddle; "return": RETURN_BOX
        self.empty_L = self.empty_R = None
        self.background = (None, None)
        self.set_pose(self.R_cal, self.t_cal)

    def inside(self, p) -> bool:
        if self.volume == "return":
            return all(lo < x < hi for x, (lo, hi) in zip(p, RETURN_BOX))
        return in_column(p, self.c0)

    def _corners(self):
        if self.volume == "return":
            return [np.array([x, y, z]) for x in RETURN_BOX[0] for y in RETURN_BOX[1] for z in RETURN_BOX[2]]
        return [self.c0 + np.array([sx * COLUMN_HALF, sy * COLUMN_HALF, z])
                for sx in (-1, 1) for sy in (-1, 1) for z in COLUMN_Z]

    def set_pose(self, R, t):
        """Camera pose (base -> left infrared) + the regions of interest that follow from it; swapped in one go
        (the live loop may be reading it)."""
        R, t = np.asarray(R, float), np.asarray(t, float)
        H, W = self.shape
        uvL, uvR = [], []
        for p in self._corners():  # the work volume projected into each image (+ a ball radius of margin)
            pc = R @ p + t
            if pc[2] < 0.05:  # behind / beside the camera: clip to a near plane
                pc = pc * (0.05 / max(pc[2], 1e-6)) if pc[2] > 0 else np.array([np.sign(pc[0]) * 10, pc[1], 0.05])
            u, v = self.fx * pc[0] / pc[2] + self.cx, self.fy * pc[1] / pc[2] + self.cy
            uvL.append((u, v))
            uvR.append((u - self.fx * self.B / pc[2], v))
        m = self.margin

        def roi(uv):
            uv = np.array(uv)
            x0, y0 = int(max(0, uv[:, 0].min() - m)), int(max(0, uv[:, 1].min() - m))
            x1, y1 = int(min(W, uv[:, 0].max() + m)), int(min(H, uv[:, 1].max() + m))
            return x0, y0, x1, y1

        self.pose = (R, t, -R.T @ t, roi(uvL), roi(uvR))

    def pose_change_mm(self, R, t):
        """How far a point 15 cm above the paddle moves (camera coordinates) between the current pose and (R, t)."""
        Rc, tc = self.pose[0], self.pose[1]
        p = self.c0 + np.array([0.0, 0.0, 0.15])
        return float(1000 * np.linalg.norm((Rc @ p + tc) - (R @ p + t)))

    def set_empty(self, L, R):
        self.empty_L, self.empty_R = L.copy(), R.copy()
        self.background = (self.empty_L, self.empty_R)

    def _cands(self, img, empty, roi):
        return [(c["u"], c["v"], c["rs"]) for c in ir_candidates(self.fin, img, empty, roi)]

    def match(self, uL, vL, uR, vR, Rc, tc):
        """Identical geometry for live and diagnostic pairs, including rejected combinations."""
        disp = uL - uR
        if not abs(vL - vR) < 4:
            return "vertical", None
        if not 2.0 < disp < 150:
            return "disparity", None
        Z = self.fx * self.B / disp
        pc = np.array([(uL - self.cx) * Z / self.fx, (vL - self.cy) * Z / self.fy, Z])
        pb = Rc.T @ (pc - tc)
        return ("in_volume" if self.inside(pb) else "outside_volume"), pb

    def board_match(self, pb):
        """Include low stereo points for diagnostics, with the same XY and upper Z limits."""
        return (pb is not None and abs(pb[0]-self.c0[0]) < COLUMN_HALF
                and abs(pb[1]-self.c0[1]) < COLUMN_HALF and pb[2]-self.c0[2] < COLUMN_Z[1])

    def locate(self, L, R, *, board_pairs=None):
        """-> (list of (p_base, uL, vL, rs) inside the work volume, n_left, n_right)."""
        Rc, tc, _, roiL, roiR = self.pose
        self.used_background = self.background  # snapshot before a concurrent learn_empty refresh
        cl = self._cands(L, self.used_background[0], roiL)
        cr = self._cands(R, self.used_background[1], roiR) if cl else []
        pts = []
        self.matched = 0
        for uL, vL, rs in cl:
            for uR, vR, _ in cr:
                status, pb = self.match(uL, vL, uR, vR, Rc, tc)
                self.matched += pb is not None
                if board_pairs is not None and self.board_match(pb):
                    board_pairs.append((pb, uL, vL, rs, uL-uR))
                if status == "in_volume":
                    pts.append((pb, uL, vL, rs))
        return pts, len(cl), len(cr)

    def message(self, t, p, n):
        ray = p - self.pose[2]
        return {"t": float(t), "ball_base": [round(float(x), 5) for x in p],
                "ray": [round(float(x), 4) for x in ray / np.linalg.norm(ray)], "n": int(n)}


# ----------------------------------------------------------------------------------------------------------------
def replay(d: Path, cal: dict, box: dict) -> None:
    """Offline: the saved frame pairs of a recording through the live code, compared with the analysis."""
    S = json.loads((d / "summary.json").read_text())
    Ki = S["d435_intrinsics"]
    check_ir_profile(cal, Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"], S["baseline_m"])
    loc = IrBallLocator(cal, box, Ki["fx"], Ki["fy"], Ki["ppx"], Ki["ppy"], S["baseline_m"])
    eL, eR = cv2.imread(str(d / "d435_empty.jpg"), 0), cv2.imread(str(d / "d435R_empty.jpg"), 0)
    loc.set_empty(eL, eR)
    fL = {int(f.name.split("_")[0]): f for f in (d / "d435").glob("*.jpg")}
    fR = {int(f.name.split("_")[0]): f for f in (d / "d435R").glob("*.jpg")}
    both = sorted(set(fL) & set(fR))
    from drop_analysis import stereo_points_gated

    tl = np.array(S["d435"]["t"], float)
    ref = {int(np.argmin(np.abs(tl - x[0]))): x[1] for x in stereo_points_gated(S, cal)}  # by frame index
    n1 = namb = n0 = agree = 0
    err, ms = [], []
    for i in both:
        L, R = cv2.imread(str(fL[i]), 0), cv2.imread(str(fR[i]), 0)
        t0 = time.perf_counter()
        pts, _, _ = loc.locate(L, R)
        ms.append(1000 * (time.perf_counter() - t0))
        r = ref.get(i)
        if len(pts) == 1:
            n1 += 1
            if r is not None:
                agree += 1
                err.append(np.linalg.norm(pts[0][0] - r))
        elif pts:
            namb += 1
        else:
            n0 += 1
    print(f"{d.name} 共回放 {len(both)} 对 JPEG 图像，单个候选 {n1} 对，多个候选 {namb} 对，无候选 {n0} 对。"
          f"原始数据分析检出球 {sum(i in ref for i in both)} 对。")
    if err:
        print(f"  回放与原始数据均检出球 {agree} 对，三维位置偏差中位数 {1000 * np.median(err):.1f} mm，"
              f"第 90 百分位 {1000 * np.percentile(err, 90):.1f} mm。")
    print(f"  每对处理耗时中位数 {np.median(ms):.1f} ms，第 95 百分位 {np.percentile(ms, 95):.1f} ms。"
          f"90 帧/秒时每对可用 11.1 ms。检测区域左目 {loc.pose[3]}，右目 {loc.pose[4]}。")


# ----------------------------------------------------------------------------------------------------------------
class IrPair:
    """Both D435i infrared cameras, 848x480 @ 90, laser off, fixed exposure / gain (same as the recordings)."""

    def __init__(self, exposure: int, gain: int):
        import pyrealsense2 as rs

        self.pipe, cfg = rs.pipeline(), rs.config()
        cfg.enable_stream(rs.stream.infrared, 1, 848, 480, rs.format.y8, 90)
        cfg.enable_stream(rs.stream.infrared, 2, 848, 480, rs.format.y8, 90)
        prof = self.pipe.start(cfg)
        s = prof.get_device().first_depth_sensor()
        s.set_option(rs.option.emitter_enabled, 0)
        s.set_option(rs.option.enable_auto_exposure, 0)
        s.set_option(rs.option.exposure, exposure)
        s.set_option(rs.option.gain, gain)
        vp = prof.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
        vp2 = prof.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
        self.K = vp.get_intrinsics()
        self.B = float(abs(vp.get_extrinsics_to(vp2).translation[0]))
        for _ in range(20):
            self.pipe.wait_for_frames(2000)

    @property
    def serial(self):
        import pyrealsense2 as rs
        return self.pipe.get_active_profile().get_device().get_info(rs.camera_info.serial_number)

    def grab(self):
        fs = self.pipe.wait_for_frames(2000)
        fl, fr = fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        self.domain = str(fl.get_frame_timestamp_domain())
        self.right_frame = fr.get_frame_number()
        self.right_time = fr.get_timestamp() / 1000.0
        return (fl.get_timestamp() / 1000.0, fl.get_frame_number(), np.asanyarray(fl.get_data()).copy(),
                np.asanyarray(fr.get_data()).copy())

    def close(self):
        self.pipe.stop()


def live(a, cal: dict, box: dict) -> None:
    board = getattr(a, "board_check", False)
    if board:
        from dm_board_check import BoardCheck, draw
        check = BoardCheck()
    cam = IrPair(a.exposure, a.gain)
    K = cam.K
    candidate = cal.get("joint_candidate")
    fixed = candidate is not None or "wrist38_intrinsics" in cal
    try:
        check_ir_profile(cal, K.fx, K.fy, K.ppx, K.ppy, cam.B)
        if candidate is not None and cam.serial != candidate["serial"]:
            raise ValueError("D435i 序列号与新机位联合标定不一致")
    except (ValueError, RuntimeError):
        cam.close()
        raise
    loc = IrBallLocator(cal, box, K.fx, K.fy, K.ppx, K.ppy, cam.B, volume=a.volume)
    out = None if board else socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    from cam_motion import camera_motion, moved_pose

    ref_path = None if fixed else cal.get("ref_frames", {}).get("ir")
    ref_ir = cv2.imread(ref_path, 0) if ref_path else None
    Kir = np.array([[K.fx, 0, K.ppx], [0, K.fy, K.ppy], [0, 0, 1.0]])

    def measure_motion(L, R):
        """-> (corrected pose or None, result dict). The D435i's motion since the calibration, from the background."""
        if ref_ir is None:
            return None, {"ok": False, "reason": "缺少标定参考图"}
        r = camera_motion(Kir, cam.B, ref_ir, L, R)
        if not r["ok"]:
            return None, r
        return moved_pose(loc.R_cal, loc.t_cal, r["R"], r["t"]), r

    def motion_issue(result):
        reason = result.get("reason", "")
        if reason.startswith("too few textured tiles with depth"):
            return f"有纹理和深度的背景块过少，仅 {result['tiles']} 块"
        if reason.startswith("tiles disagree"):
            return f"仅 {result['inliers']}/{result['tiles']} 块背景吻合"
        if reason == "PnP failed":
            return "相机位姿求解失败"
        return reason

    # empty scene: now, and again on {"cmd": "learn_empty"} from the deploy (arm at home, paddle empty)
    learn = {"on": False, "frames": [], "done": 0}
    lock = threading.Lock()

    def take_empty(frames):
        L = np.median(np.array([f[0] for f in frames]), axis=0).astype(np.uint8)
        R = np.median(np.array([f[1] for f in frames]), axis=0).astype(np.uint8)
        loc.set_empty(L, R)

    stop_commands = threading.Event()
    receiver = None

    def cmd_rx():
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.settimeout(0.5)
            s.bind(("127.0.0.1", CMD_PORT))
            while not stop_commands.is_set():
                try:
                    m = json.loads(s.recvfrom(4096)[0])
                except (ValueError, OSError):
                    continue
                if m.get("cmd") == "learn_empty":
                    with lock:
                        if m.get("on"):
                            learn["on"], learn["frames"] = True, []
                        else:
                            learn["on"] = False
                            if len(learn["frames"]) >= 5:
                                take_empty(learn["frames"])
                                learn["done"] += 1
                                print(f"\n已重新采集工作位无球背景，共 {len(learn['frames'])} 帧。", flush=True)

    if not board:
        try:
            receiver = threading.Thread(target=cmd_rx, daemon=True)
            receiver.start()
        except OSError:
            pass
    print("正在采集无球背景，请让球和手离开拍面及相机画面，保持 3 秒。", flush=True)
    fr = []
    t_end = time.time() + 3.0
    while time.time() < t_end:
        _, _, L, R = cam.grab()
        fr.append((L, R))
    take_empty(fr[::3])
    del fr
    # has the D435i moved since the calibration? (a bump turns and shifts it; measured from the background)
    pose, r = measure_motion(loc.empty_L, loc.empty_R)
    if pose is None and not fixed:
        print(f"无法确认 D435i 与标定时的位置是否一致（{motion_issue(r)}），沿用原标定。"
              "如果相机被大幅挪动过，要重新标定（real/calibrate_cams.py）")
    elif pose is not None:
        ch = loc.pose_change_mm(*pose)
        if ch < 1.5:
            print(f"D435i 和标定时一致（转 {r['deg']:.2f}°、移 {r['mm']:.1f} mm，{r['inliers']}/{r['tiles']} 块背景吻合）")
        else:
            loc.set_pose(*pose)
            print(f"D435i 和标定时相比转了 {r['deg']:.2f}°、移了 {r['mm']:.1f} mm（{r['inliers']}/{r['tiles']} 块背景吻合），"
                  f"已自动修正（拍子上方的球位置变化 {ch:.0f} mm）")
        if r["deg"] > 5.0 or r["mm"] > 60:
            print("相机移动幅度较大，修正可能不准，建议重新标定（real/calibrate_cams.py）。")

    # every 5 s in the background: the same check on the newest frames; a new pose is taken only when two checks in a
    # row agree (a hand or the arm in front of the background must not move the calibration)
    latest = {"pair": None}
    watch = {"pending": None, "fails": 0}

    def watcher():
        while True:
            time.sleep(5.0)
            pair = latest["pair"]
            if pair is None:
                continue
            pose, r = measure_motion(*pair)
            if pose is None:
                watch["fails"] += 1
                if watch["fails"] == 3:
                    print(f"\n连续 3 次无法确认 D435i 的位置（{motion_issue(r)}），请检查画面是否被遮挡。", flush=True)
                continue
            watch["fails"] = 0
            ch = loc.pose_change_mm(*pose)
            if ch < 3.0:
                watch["pending"] = None
                continue
            prev = watch["pending"]
            if prev is not None and float(1000 * np.linalg.norm((prev[0] @ loc.c0 + prev[1]) - (pose[0] @ loc.c0 + pose[1]))) < 2.0:
                loc.set_pose(*pose)
                watch["pending"] = None
                print(f"\nD435i 相对标定位置旋转 {r['deg']:.2f}°、移动 {r['mm']:.1f} mm，已自动修正（球位置变化 {ch:.0f} mm）。"
                      "下次启动部署程序时会重新采集无球背景。", flush=True)
            else:
                watch["pending"] = pose

    if not fixed:
        threading.Thread(target=watcher, daemon=True).start()
    stop_hint = "在相机窗口按 q 或 Esc 结束。" if a.show else "在相机终端按 Ctrl+C 结束。"
    print(f"无球背景采集完成。灰度范围 {box['g_lo']}–{box['g_hi']}，球半径约 {box.get('r_ref', 0):.1f} 像素。"
          + (f"回球工作区为 x {RETURN_BOX[0]}、y {RETURN_BOX[1]}、z {RETURN_BOX[2]} m（从人到拍子的通道）"
             if a.volume == "return" else
             f"颠球工作区以拍心 {np.round(loc.c0, 3)} m 为中心，前后、左右各 {100 * COLUMN_HALF:.0f} cm，"
             f"拍面下方 {-100 * COLUMN_Z[0]:.0f} cm 至上方 {100 * COLUMN_Z[1]:.0f} cm。")
          + ("\n拍面测试，不收发 UDP。橙圈表示低于工作区，绿圈表示单点在工作区内，蓝十字为圆弧估计。"
             if board else f"\n工作区内只有一个候选时，发送球坐标到 UDP {DEPLOY[0]}:{DEPLOY[1]}。")
          + stop_hint, flush=True)

    if "global" not in getattr(cam, "domain", "global").lower():
        print(f"D435i 时间戳与主机时钟不一致（{cam.domain}），部署程序会将所有测量判为过期。")
    n = n1 = namb = 0
    ms, lat = [], []
    last_print = time.time()
    last_fn = None
    gaps = 0
    show_every = 9
    cache = None
    try:
        if a.dm_ir_cache:
            from dm_ir_cache import IrCache
            from dm_recorder import metadata
            if candidate is not None:
                calibration = dict(calibration="joint", calibration_sha256=cal["joint_sha"],
                                   candidate=candidate, arc_mode="offline", board_mode="off")
            else:
                calibration = dict(calibration="wrist38", calibration_sha256=DM_SHA,
                                   arc_mode="observe", board_mode="preview" if board else "observe")
            cache = IrCache(a.dm_ir_cache, loc, box, {
                **metadata(), **calibration, "mode": "blob", "diagnostic": "arc", "board_check": board,
                "exposure_us": a.exposure, "gain": a.gain, "domain": cam.domain,
            }, capacity=256)
            print(f"DM 双目记录 {a.dm_ir_cache}，无损保存原图、时间戳和检测结果。"
                  "结束采集后自动离线重建轮廓和圆弧。", flush=True)
        while True:
            t, fn, L, R = cam.grab()
            if cache:
                grabbed, mono = time.time(), time.perf_counter()
            if last_fn is not None and fn > last_fn + 1:
                gaps += fn - last_fn - 1
            last_fn = fn
            latest["pair"] = (L, R)
            with lock:
                if learn["on"] and len(learn["frames"]) < 60:
                    learn["frames"].append((L, R))
            t0 = time.perf_counter()
            pairs = [] if board else None
            pts, nl, nr = loc.locate(L, R, board_pairs=pairs)
            elapsed_ms = 1000 * (time.perf_counter() - t0)
            if cache:
                located = time.time()
            ms.append(elapsed_ms)
            n += 1
            sent = None
            if len(pts) == 1:
                n1 += 1
                if out is not None:
                    out.sendto(json.dumps(loc.message(t, pts[0][0], fn)).encode(), DEPLOY)
                    sent = time.time()
                    lat.append(1000 * (sent - t))
            elif pts:
                namb += 1
            if board:
                diagnosis = check.inspect(loc, t, L, R, pairs)
            if cache:
                cache.submit(n, t, L, R, loc, pts, {
                    "frame_l": fn, "frame_r": cam.right_frame, "t_right": cam.right_time,
                    "t_grab": grabbed, "grab_mono": mono, "t_located": located,
                    "regular_ms": elapsed_ms, "sent_source": "regular" if sent is not None else "",
                    "t_ball_sent": sent, **({"board": diagnosis} if board else {}),
                    "live_left": nl, "live_right": nr if nl else None, "in_volume": len(pts),
                })
            if a.show and n % show_every == 0:
                img = cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)
                x0, y0, x1, y1 = loc.pose[3]
                cv2.rectangle(img, (x0, y0), (x1 - 1, y1 - 1), (80, 80, 80), 1)
                if board:
                    draw(img, pairs, diagnosis, nl, nr)
                else:
                    for p, u, v, rs in pts:
                        cv2.circle(img, (int(u), int(v)), int(max(3, rs)), (0, 255, 0) if len(pts) == 1 else (0, 0, 255), 2)
                    txt = (f"ball {100 * (pts[0][0][2] - loc.c0[2]):.0f} cm above the face" if len(pts) == 1
                           else ("no ball" if not pts else f"{len(pts)} candidates: not used"))
                    cv2.putText(img, txt, (10, 25), 0, 0.7, (0, 255, 255), 2)
                cv2.imshow("ball_stream (left infrared)", img)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            if time.time() - last_print > 2.0:
                last_print = time.time()
                record_status = (f"  已保存 {cache.saved} 对，待写 {cache.queue.qsize()}，丢弃 {cache.dropped}，"
                                 f"记录异常 {cache.error_message or cache.trace.error or '无'}" if cache else "")
                if board:
                    print(f"\r拍面测试 {n} 帧，当前双目匹配 {len(pairs)} 个，工作区内 {len(pts)} 个，不发送{record_status}   ",
                          end="", flush=True)
                    continue
                latency = f"曝光到发送 {np.median(lat[-200:]):.0f} ms" if lat else "尚未发送球坐标"
                print(f"\r{n} 帧，单候选 {100 * n1 / n:.0f}%，多候选 {100 * namb / n:.0f}%。"
                      f"处理中位 {np.median(ms[-200:]):.1f} ms，P95 {np.percentile(ms[-200:], 95):.1f} ms。"
                      f"{latency}，相机丢帧 {gaps}{record_status}   ",
                      end="", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop_commands.set()
        cam.close()
        if out is not None:
            out.close()
        if cache:
            cache.close()
        if receiver is not None and receiver.is_alive():
            receiver.join(timeout=1)
        if a.show:
            cv2.destroyAllWindows()
        print(f"\n采集结束，共 {n} 帧。工作区内单个候选 {n1} 帧，多个候选 {namb} 帧，相机丢帧 {gaps}。")

    if cache and cache.saved and not cache.error:
        from dm_ir_replay import postprocess
        print(f"正在离线分析 {cache.saved} 对图像，中断后可重新运行 "
              f"python tools/dm_ir_replay.py --postprocess {cache.folder}", flush=True)
        try:
            report = postprocess(cache.folder)
        except KeyboardInterrupt:
            print("离线分析中断，已保留原图、时序和实时检测结果。")
        else:
            print(f"离线完成，处理 {report['saved']} 对，圆弧候选 {report['arc'].get('arc_candidate', 0)} 帧，"
                  f"与实时检测数量不符 {report['differing_in_volume']} 帧。详见 {cache.folder / 'diagnostics.summary.json'}")


def main() -> None:
    ap = ZhArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--show", action="store_true", help="在窗口显示左目红外图像和候选球，每秒刷新 10 次")
    ap.add_argument("--board-check", action="store_true",
                    help="用 wrist38 实时检查拍面，显示低位匹配和上圆弧，不收发 UDP")
    ap.add_argument("--dm-ir-cache", type=Path,
                    metavar="目录", help="无损记录 DM 双目原图、时序和常规检测，采集结束后离线重建轮廓与圆弧")
    ap.add_argument("--calibration", choices=("standard", "wrist38", "joint"),
                    help="DM 颠球默认用旧机位 wrist38，joint 使用新机位联合外参候选，standard 使用 logs/calib/cams_to_base.json")
    ap.add_argument("--box", type=Path, default=None,
                    metavar="文件", help="灰度窗口 JSON 或红外录球 summary.json。joint 默认用 dm_ir_box.json 并按新机位重算半径")
    ap.add_argument("--exposure", type=int, metavar="微秒", help="曝光时间。joint 默认 1400，wrist38 优先用录球参数，否则为 1400，标准模式为 1000")
    ap.add_argument("--gain", type=int, metavar="增益", help="wrist38 优先用录球增益，否则为 80")
    ap.add_argument("--replay", type=Path, default=None, metavar="目录", help="离线回放双目录球数据，不打开相机")
    ap.add_argument("--volume", choices=["bounce", "return"], default="bounce",
                    help="bounce 为颠球工作区，return 为从球员到球拍的回球工作区")
    a = ap.parse_args()
    dm_bounce = spec.ARM == "dm" and a.volume == "bounce"
    if a.calibration is None:
        a.calibration = "wrist38" if dm_bounce else "standard"
    if a.board_check:
        if not dm_bounce or a.calibration != "wrist38" or a.replay:
            ap.error("--board-check 仅适用于 DM 颠球的 wrist38 实时采集，不能与 --replay 同用")
        a.show = True
    if a.dm_ir_cache and (a.calibration not in ("wrist38", "joint") or a.replay):
        ap.error("--dm-ir-cache 仅适用于 DM 颠球的 wrist38 或 joint 实时采集，不能与 --replay 同用")
    if a.dm_ir_cache and a.dm_ir_cache.exists():
        ap.error(f"双目记录目录 {a.dm_ir_cache} 已存在，请指定新目录")
    if a.calibration in ("wrist38", "joint"):
        if not dm_bounce:
            ap.error(f"{a.calibration} 仅用于 REBOT_ARM=dm 的颠球")
        cal = joint_calibration() if a.calibration == "joint" else wrist38_calibration()
    else:
        if not CAL.exists():
            raise SystemExit("找不到外参文件 logs/calib/cams_to_base.json，请先运行 real/calibrate_cams.py")
        cal = json.loads(CAL.read_text())
        print(f"标准外参 {CAL}，标定时间 {cal.get('when', '未知')}", flush=True)
    if a.box is None and a.calibration == "joint":
        a.box = DM_BOX
    if a.box is None:
        a.box = a.replay / "summary.json" if a.replay else newest_ir_summary()
    if a.box is None and a.calibration == "wrist38":
        a.box = DM_BOX
    if a.box is None:
        raise SystemExit("找不到红外录球参数。可使用 --box 指定文件。")
    data = json.loads(a.box.read_text())
    a.box_src = str(a.box)
    if "d435_mode" in data:
        box = ((data.get("ref") or {}).get("d435") or {}).get("box")
        if data["d435_mode"] != "ir" or not box or "g_lo" not in box:
            raise SystemExit(f"{a.box} 缺少红外认球参数 ref.d435.box")
        if a.calibration == "wrist38":
            if a.exposure is None:
                a.exposure = round(1000 * data.get("exposure_ms", 1.0))
            if a.gain is None:
                a.gain = data.get("gain", 80)
    else:
        box = data
    if a.calibration == "joint":
        box = joint_box(cal, box)
        print(f"joint 按拍心上方静止球心重算参考半径 {box['r_ref']:.2f} px。", flush=True)
    if a.exposure is None:
        a.exposure = 1400 if a.calibration in ("wrist38", "joint") else 1000
    if a.gain is None:
        a.gain = 80
    if a.replay is not None:
        replay(a.replay, cal, box)
        return
    if a.dm_ir_cache:
        cv2.setNumThreads(1)
    print(f"双目灰度轮廓检测，参数来自 {a.box_src}，曝光 {a.exposure} μs，增益 {a.gain}", flush=True)
    live(a, cal, box)


if __name__ == "__main__":
    main()
