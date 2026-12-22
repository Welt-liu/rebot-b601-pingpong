"""Camera-only DM static ball check. No motor SDK and no UDP output."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from ball_stream import IrBallLocator, IrPair, DM_BOX, spec
from rebot_lab.urdf_fk import UrdfChain


def locator(meta, transform, box):
    T = np.asarray(transform)
    center = UrdfChain(spec.bounce_urdf("dm"), tip_link=spec.PADDLE_LINK).fk(
        spec.BOUNCE.DEFAULT_JOINT_POS)[:3, 3]
    radius = spec.BOUNCE.BALL_RADIUS
    ir = dict(R_cam_from_base=T[:3, :3], t_cam_from_base=T[:3, 3])
    cal = dict(d435=dict(ir1=ir), points=[dict(P=center + [0, 0, radius])], ball_radius_m=radius)
    return IrBallLocator(cal, box, *meta["intrinsics"])


def detect(loc, left, right):
    pairs = []
    hits, nl, nr = loc.locate(left, right, board_pairs=pairs)
    # Only paired contours used by the regular detector. Keep rejected frames, too.
    good = [p for p in pairs if loc.inside(p[0])]
    if len(hits) != 1 or len(good) != 1:
        return [nl, nr, len(hits)] + [np.nan]*7
    p, u, v, radius, disp = good[0]
    return [nl, nr, 1, u, v, radius, disp, *(p*1000)]


def grab(cam):
    t, n, l, r = cam.grab()
    return [t, n, cam.right_time, cam.right_frame], l, r


def snapshot(cam, loc, out, i):
    frames = [grab(cam) for _ in range(60)]
    values = np.array([detect(loc, l, r) for _, l, r in frames])
    name = out / f"point{i:02d}.npz"
    np.savez(name, times=np.array([t for t, _, _ in frames]),
             images=np.stack([(l, r) for _, l, r in frames]),
             background=np.stack(loc.background), measurements=values,
             columns="nl,nr,nhits,uL,vL,radius,disparity,Xmm,Ymm,Zmm")
    ok = values[:, 2] == 1
    print(f"第 {i} 点已保存，常规检测单一匹配 {ok.sum()}/{len(ok)}，文件 {name}", flush=True)
    if ok.any():
        print("球心中位数 XYZ mm", np.median(values[ok, -3:], axis=0).round(1), flush=True)
    return int(ok.sum())

def main():
    parser = argparse.ArgumentParser(description="静止球核对，仅双目红外，不发 UDP，不连接机械臂。")
    parser.add_argument("split", type=Path, help="包含 joint_candidate.json 的目录")
    d = parser.parse_args().split.resolve()
    meta = json.loads((d / "joint_candidate.json").read_text())
    if spec.ARM != "dm":
        parser.error("请设置 REBOT_ARM=dm")
    import pyrealsense2 as rs

    box = json.loads(DM_BOX.read_text())
    loc = locator(meta, meta["T_ir1_from_base"], box)
    cam = IrPair(1400, 80)
    title = "DM | static ball | IR only | no UDP"
    try:
        serial = cam.pipe.get_active_profile().get_device().get_info(rs.camera_info.serial_number)
        k = cam.K
        if serial != meta["serial"] or not np.allclose(
                [k.fx, k.fy, k.ppx, k.ppy, cam.B], meta["intrinsics"], atol=1e-6, rtol=0):
            raise ValueError("设备或内参与本次标定不符")
        out = Path(tempfile.mkdtemp(prefix=datetime.now().strftime("ball_%Y%m%d_%H%M%S_"), dir=d.parent))
        (out / "setup.json").write_text(json.dumps(
            dict(candidate=meta, box=box, exposure_us=1400, gain=80, fps=90), indent=2))
        print(f"双目采集 {out}\nB 采支架无球背景，空格保存约 0.67 秒双目图，Q 退出。移动支架后重新按 B。")
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(title, 1120, 675)
        i = 0
        status = "Remove ball, press B"
        while True:
            _, l, r = grab(cam)
            im = cv2.cvtColor(l, cv2.COLOR_GRAY2BGR)
            live = ""
            if loc.empty_L is not None:
                row = detect(loc, l, r)
                live = f"L/R {row[0]}/{row[1]}   matches {row[2]}"
                if row[2] == 1:
                    cv2.circle(im, (round(row[3]), round(row[4])), round(row[5]), (0, 255, 0), 2)
            cv2.rectangle(im, (0, 0), (847, 50), (0, 0, 0), -1)
            for n, line in enumerate(("B: empty   SPACE: capture   Q: quit    " + live, status)):
                cv2.putText(im, line, (6, 18+24*n), 0, .54, (0, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, im)
            key = cv2.waitKey(1) & 255
            if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("b"), ord("B")):
                stack = np.stack([grab(cam)[1:] for _ in range(36)])
                loc.set_empty(*np.median(stack, axis=0).astype(np.uint8))
                status = f"Background ready. Place ball, press SPACE for #{i+1}"
                print(f"背景已存，放好球，手离开后按空格采第 {i+1} 点。")
            if key == 32 and loc.empty_L is not None:
                i += 1
                ok = snapshot(cam, loc, out, i)
                status = f"Saved #{i},  {ok}/60 matches.  B: new empty or Q: quit"
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
