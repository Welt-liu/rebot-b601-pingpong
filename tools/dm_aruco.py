"""B601-DM fixed-camera calibration. This process never opens a motor bus."""
import argparse
from contextlib import nullcontext
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import time

import cv2
import numpy as np

from dm_eye_fit import project, similar_pose, solve, spread, square, transform

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / 'logs/calib'
WINDOW = 'DM | fixed camera | DICT_4X4_50'
BURST = 8
# Same physical marker as rebot_grasp/tools/aruco_servo/tracking.py.
TRACK_ID = 1
TRACK_MM = 37.5


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    tmp.replace(path)


def detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), params)


def find(det, image, marker_id=TRACK_ID):
    """Preview can discover one ID. Capture and held-out checks require the chosen ID."""
    corners, ids, _ = det.detectMarkers(image)
    if ids is None or not ids.size:
        return None, 'No DICT_4X4_50 marker'
    ids = ids.ravel()
    seen = ','.join(str(int(i)) for i in sorted(ids))
    if marker_id is None:
        if len(ids) != 1:
            return None, f'Multiple markers: {seen}'
        marker_id = int(ids[0])
    matches = np.flatnonzero(ids == marker_id)
    if len(matches) != 1:
        return None, f'Seen {seen} | need ID {marker_id}' if not len(matches) else f'Multiple ID {marker_id}'
    uv = corners[matches[0]].reshape(4, 2).astype(float)
    short = np.min(np.linalg.norm(uv - np.roll(uv, 1, 0), axis=1))
    return uv, f'ID {marker_id}  min edge {short:.1f}px'


def profile_info(rs, prof, side, marker_id):
    color = prof.get_stream(rs.stream.color).as_video_stream_profile()
    ir1, ir2 = [prof.get_stream(rs.stream.infrared, i).as_video_stream_profile() for i in (1, 2)]
    c, l = color.get_intrinsics(), ir1.get_intrinsics()
    if any(c.coeffs) and c.model != rs.distortion.brown_conrady:
        raise ValueError(f'当前 RGB 畸变模型尚不支持 {c.model}，不能直接套用 OpenCV')
    ex = color.get_extrinsics_to(ir1)
    T = transform(np.array(ex.rotation).reshape(3, 3, order='F'), ex.translation)
    return dict(serial=prof.get_device().get_info(rs.camera_info.serial_number),
                marker='DICT_4X4_50', marker_id=marker_id, side_mm=side,
                K=[[c.fx, 0., c.ppx], [0., c.fy, c.ppy], [0., 0., 1.]],
                dist=list(c.coeffs), distortion=str(c.model), rgb_size=[c.width, c.height],
                T_ir1_from_color=T.tolist(), ir_size=[l.width, l.height],
                intrinsics=[l.fx, l.fy, l.ppx, l.ppy, abs(ir1.get_extrinsics_to(ir2).translation[0])])


def sdk_digest():
    from dm_probe_drag import SDK_URDF
    return sha256(SDK_URDF.read_bytes()).hexdigest()


def check_samples(batch, history, previous):
    from dm_probe_drag import snapshot, JOINT_LIMITS, CHAIN
    if any(b['uv'] is None for b in batch):
        raise ValueError('目标码未连续可见或有重复编号，请确认只有一枚目标码清晰可见')
    if np.any(np.diff([b['frame'] for b in batch]) <= 0):
        raise ValueError('彩色帧重复或乱序')
    start, end = batch[0]['host_s'], batch[-1]['host_s']
    if end - start > .6 or end - start < .15:
        raise ValueError('取帧时间异常')
    ref = snapshot(history, start, end)
    q = np.asarray(ref['q_rad'])
    if np.any(q < JOINT_LIMITS[:, 0]-.01) or np.any(q > JOINT_LIMITS[:, 1]+.01):
        raise ValueError('原生角度不在 DM 手拖采样范围内')
    g = CHAIN.fk(q)
    if similar_pose(g, previous):
        raise ValueError('和已有姿态重复，请换位置或腕姿')
    uv = np.array([b['uv'] for b in batch])
    mid = np.median(uv, axis=0)
    jitter = np.max(np.linalg.norm(uv-mid, axis=2))
    if jitter > 1.5:
        raise ValueError(f'角点波动 {jitter:.2f} px，请稳住后重采')
    ref.update(tool='paddle_aruco', uv=mid.tolist(), jitter_px=float(jitter), frames=batch)
    return g, ref


def save_pose(folder, role, batch, images, drag, poses, fits):
    g, sample = check_samples(batch, drag.history.copy(), poses)
    name = f'pose{len(poses)+1:03d}'
    sample.update(role=role, saved_frame=batch[BURST//2]['frame'])
    for key, im in zip(('rgb', 'ir1', 'ir2'), images):
        if not cv2.imwrite(str(folder / f'{name}_{key}.png'), im):
            raise OSError('保存原图失败')
    write_json(folder / f'{name}.json', sample)
    poses.append(g)
    if role == 'fit':
        fits.append(g)
    print(f'已存 {name}，拟合 {len(fits)}，独立检查 {len(poses)-len(fits)}')
    if len(fits) >= 3:
        rot, pos = spread(np.array(fits))
        print(f'拟合姿态第二主方向转动 {rot[1]:.1f}°、平移 {pos[1]:.0f} mm。' +
              ('请增加不同方向的倾斜和平移。' if rot[1] < 4 or pos[1] < 20 else ''))


def acquire(a):
    import pyrealsense2 as rs
    serial = a.serial
    if not serial:
        raise ValueError("请用 --serial 指定本机 D435i 序列号")
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, a.width, 1080 if a.width == 1920 else 720, rs.format.bgr8, 30)
    for i in (1, 2):
        cfg.enable_stream(rs.stream.infrared, i, 848, 480, rs.format.y8, 30)
    prof = pipe.start(cfg)
    try:
        prof.get_device().first_depth_sensor().set_option(rs.option.emitter_enabled, 0)
        meta = profile_info(rs, prof, a.side_mm, a.id)
        print(f"D435i {meta['serial']}，彩色 {meta['rgb_size']}，双红外 848×480。"
              "DICT_4X4_50。")
        folder, listener = None, nullcontext()
        if a.mode == 'collect':
            print(f"本场只采 ID {a.id}，黑框外边长 {a.side_mm:g} mm。请核对实测尺寸。")
            # Reuse the original one-way monitor and native DM FK in a separate interpreter.
            from dm_probe_drag import Drag
            LOG.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(prefix=datetime.now().strftime('aruco_%Y%m%d_%H%M%S_'), dir=LOG))
            meta['urdf_sha256'] = sdk_digest()
            write_json(folder/'camera.json', meta)
            listener = Drag()
        with listener as drag:
            if drag:
                print(f'采集就绪 {folder}\n仅监听原手拖程序，等待 LOCKED。空格拟合，V 独立检查。'
                      'Q 只关相机，不能停止机械臂。')
            else:
                print('仅预览，不监听机械臂。绿框上方显示解出的 ID。Q 退出。')
            display(pipe, drag, folder, a.id)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()


def display(pipe, drag, folder, marker_id):
    det, poses, fits = detector(), [], []
    batch, pending, images = [], None, None
    status, logged = '', ''
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, 1120, 770)
    while True:
        fs = pipe.wait_for_frames(3000)
        now = time.perf_counter()
        cf, lf, rf = fs.get_color_frame(), fs.get_infrared_frame(1), fs.get_infrared_frame(2)
        if not cf or not lf or not rf:
            continue
        rgb, left, right = (np.asanyarray(f.get_data()) for f in (cf, lf, rf))
        uv, text = find(det, rgb, marker_id)
        state = 'PREVIEW'
        if drag:
            last = drag.history[-1] if drag.history else None
            state = ('NO JOINT DATA' if last is None or now-last[0] > .05
                     else 'LOCKED' if last[-1] else 'FOLLOW')
        identity = text.partition('  min edge')[0]
        key_state = (state, identity)
        if logged != key_state:
            print(state, f'检测到 {identity}' if uv is not None else text)
            logged = key_state
        if pending:
            if len(batch) == BURST//2:
                images = [im.copy() for im in (rgb, left, right)]
            batch.append(dict(host_s=now, frame=cf.get_frame_number(), device_ms=cf.get_timestamp(),
                              domain=str(cf.get_frame_timestamp_domain()), ir_frames=[lf.get_frame_number(),
                              rf.get_frame_number()], uv=None if uv is None else uv.tolist()))
            if len(batch) == BURST:
                try:
                    save_pose(folder, pending, batch, images, drag, poses, fits)
                    status = 'SAVED'
                except ValueError as e:
                    print('未采纳，', e)
                    status = 'NOT SAVED - see terminal'
                batch, pending, images = [], None, None
        panel = cv2.resize(rgb, (1120, 630))
        if uv is not None:
            cv2.polylines(panel, [np.rint(uv*1120/rgb.shape[1]).astype(np.int32)], True, (0, 255, 0), 2)
            x, y = np.rint(uv.min(axis=0)*1120/rgb.shape[1]).astype(int)
            cv2.putText(panel, identity, (int(x), max(62, int(y)-6)), cv2.FONT_HERSHEY_SIMPLEX,
                        .7, (0, 255, 0), 2)
        panel = np.vstack((panel, cv2.cvtColor(cv2.resize(np.hstack((left, right)), (1120, 317)),
                                               cv2.COLOR_GRAY2BGR)))
        label = f'{state}   {text}   fit {len(fits)}   check {len(poses)-len(fits)}   {pending or status}'
        cv2.rectangle(panel, (0, 0), (1120, 44), (0, 0, 0), -1)
        cv2.putText(panel, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .71, (40, 225, 255), 2)
        cv2.imshow(WINDOW, panel)
        key = cv2.waitKey(1) & 255
        if key in (ord('q'), ord('Q'), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if drag and not pending and key in (32, ord('v'), ord('V')):
            if uv is None or state != 'LOCKED':
                print(f'未采纳，请等待 LOCKED 和唯一 ID {marker_id} 绿框。')
            else:
                pending = 'fit' if key == 32 else 'check'


def check_ir(folder, files, rows, poses, result):
    """Compare the held-out projections to the raw IR pair, independent of RGB decoding."""
    fx, fy, cx, cy, baseline = result['intrinsics']
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    T = np.asarray(result['T_ir1_from_base']) @ poses @ result['T_end_from_tag']
    obj = square(result['side_mm']/1000)
    det = detector()
    for j, key in enumerate(('ir1', 'ir2')):
        uv = project(transform(np.eye(3), [-j*baseline, 0, 0]) @ T, obj, K, np.zeros(5))
        errors = []
        for path, row, stat, pred in zip(files, rows, result['poses'], uv):
            if row['role'] != 'check':
                continue
            image = path.with_name(f'{path.stem}_{key}.png')
            if not image.exists():
                continue
            raw = cv2.imread(str(image), cv2.IMREAD_GRAYSCALE)
            if raw is None:
                raise ValueError(f'原图不可读 {image}')
            found, _ = find(det, raw, result['marker_id'])
            preview = cv2.cvtColor(raw, cv2.COLOR_GRAY2BGR)
            cv2.polylines(preview, [np.rint(pred).astype(np.int32)], True, (0, 165, 255), 1)
            if found is not None:
                cv2.polylines(preview, [np.rint(found).astype(np.int32)], True, (0, 255, 0), 1)
                err = float(np.sqrt(np.mean(np.sum((pred-found)**2, axis=1))))
                stat[key+'_rms_px'] = err
                errors.append(err)
            if not cv2.imwrite(str(folder/f'{path.stem}_{key}_check.png'), preview):
                raise OSError('未能保存留出检查图')
        result[key+'_checks'] = len(errors)
        summary = f'角点 RMS 中位 {np.median(errors):.2f} px' if errors else '未解出码，需另行复核'
        print(f'{key} 留出姿态解出 {len(errors)} 个，{summary}')


def offline(folder):
    from dm_probe_drag import CHAIN
    meta = json.loads((folder/'camera.json').read_text())
    if meta['urdf_sha256'] != sdk_digest():
        raise ValueError('采集后 SDK URDF 发生变化')
    files = sorted(folder.glob('pose*.json'))
    rows = [json.loads(p.read_text()) for p in files]
    print(f"输入 {folder}，共 {len(rows)} 姿态")
    poses = np.array([CHAIN.fk(np.array(r['q_rad'])) for r in rows])
    result = solve(poses, [r['uv'] for r in rows], [r['role'] for r in rows], meta)
    result.update(urdf_sha256=meta['urdf_sha256'], marker_id=meta['marker_id'], marker=meta['marker'])
    check_ir(folder, files, rows, poses, result)
    path = folder / 'candidate.json'
    write_json(path, result)
    print('左红外中心在基座系 XYZ (m)', np.round(result['ir1_in_base_m'], 5))
    print('彩色拟合 / 留出角点 RMS %.3f / %.3f px，留出最大 %.3f px' %
          (result['fit_rms_px'], result['check_rms_px'], result['check_max_px']))
    print('单码 PnP 留出中心差中位 %.2f mm，最大 %.2f mm。受小码测深影响。' %
          (result['check_pnp_median_mm'], result['check_pnp_max_mm']))
    print(f'已写候选 {path}。仅供复核，未替换旧外参，仍需独立红外检查。')


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description='DM 眼在手外。只开相机或读文件。')
    subs = ap.add_subparsers(dest='mode', required=True)
    for mode in ('preview', 'collect'):
        p = subs.add_parser(mode)
        p.add_argument('--id', '--marker-id', type=int, default=None if mode == 'preview' else TRACK_ID,
                       metavar='编号', help='DICT_4X4_50 的码编号 0–49。预览默认自动读码，采集默认 ID 1')
        p.add_argument('--side-mm', '--marker-mm', type=float, default=TRACK_MM, metavar='毫米',
                       help='实测黑框外边长，默认沿用追踪程序的 37.5 mm')
        p.add_argument('--serial', help='本机 D435i 序列号')
        p.add_argument('--width', type=int, choices=[1920, 1280], default=1920)
    subs.add_parser('solve').add_argument('folder', type=Path)
    a = ap.parse_args(argv)
    if a.mode != 'solve':
        if a.id is not None and not 0 <= a.id < 50:
            ap.error('DICT_4X4_50 编号范围为 0–49')
        if not np.isfinite(a.side_mm) or a.side_mm <= 0:
            ap.error('黑框边长须为正数')
    return a


def main():
    a = parse_args()
    if a.mode == 'solve':
        offline(a.folder)
    else:
        acquire(a)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, OSError, RuntimeError, cv2.error) as err:
        raise SystemExit(f'未完成，{err}')
