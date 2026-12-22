"""Offline RGB and stereo joint solve. Only poses explicitly marked fit are fitted."""
import argparse
import json
from pathlib import Path

import numpy as np
import dm_aruco as ar
import dm_eye_fit as ef
from dm_probe_drag import CHAIN
import cv2


def load(file):
    return json.loads(file.read_text())


def write(file, payload):
    file.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')


def main(d):
    ar.offline(d)
    meta = load(d / 'camera.json')
    base = load(d / 'candidate.json')
    files = sorted(d.glob('pose*.json'))
    rows = [load(p) for p in files]
    G = np.array([CHAIN.fk(np.array(r['q_rad'])) for r in rows])
    fit = np.array([r['role'] == 'fit' for r in rows])
    uv = np.array([r['uv'] for r in rows])
    Kc, D = np.array(meta['K']), np.array(meta['dist'])
    fx, fy, cx, cy, b = meta['intrinsics']
    K = np.array([[fx, 0., cx], [0., fy, cy], [0., 0., 1.]])
    H = np.array(meta['T_ir1_from_color'])
    tag = ef.square(meta['side_mm'] / 1000)
    Zcam = np.stack([ef.marker_pose(tag, u, Kc, D) for u in uv])
    Ti = np.array(base['T_ir1_from_base'])
    Mt = np.array(base['T_end_from_tag'])
    det = ar.detector()
    obs = np.full((len(files), 2, 4, 2), np.nan)
    for i, path in enumerate(files):
        for j, key in enumerate(['ir1', 'ir2']):
            im = cv2.imread(str(d / f'{path.stem}_{key}.png'), cv2.IMREAD_GRAYSCALE)
            if im is None:
                raise ValueError(f"缺少 {path.stem} 的 {key} 原图")
            pix, _ = ar.find(det, im, meta['marker_id'])
            if pix is not None:
                obs[i, j] = pix
    available = np.isfinite(obs).all(axis=(2, 3))
    pair = available.all(axis=1)
    disp = obs[:, 0, :, 0] - obs[:, 1, :, 0]
    if not (disp[pair] > 0).all():
        raise ValueError("双目视差方向错误")
    if not (pair & fit).any() or not (pair & ~fit).any():
        raise ValueError("拟合和留出两组均需要能在双目解码的姿态")


    def stereo_center(offset_px=0.):
        # Reconstruct corners first so perspective does not bias the square center.
        left, right = obs[:, 0], obs[:, 1]
        z = fx * b / (disp + offset_px)
        x = (left[..., 0] - cx) * z / fx
        y = ((left[..., 1] + right[..., 1]) / 2 - cy) * z / fy
        return np.stack((x, y, z), axis=2).mean(axis=1)


    def project_ir(poses):
        return np.stack([ef.project(ef.transform(np.eye(3), [-j*b, 0, 0]) @ poses,
                                    tag, K, np.zeros(5)) for j in (0, 1)], axis=1)


    def joint_candidate():
        # Same 12 rigid degrees of freedom as the RGB solution. Fixed factory stereo.
        # Convert pixel loss to mm at the single-tag PnP depth; one stereo Z per pair.
        xyz = stereo_center()
        def residual(x):
            T, M = ef.unpack(x)
            q = T @ G[fit] @ M
            depth_mm = Zcam[fit, 2, 3] * 1000
            rgb = ef.project(np.linalg.inv(H) @ q, tag, Kc, D) - uv[fit]
            rgb *= depth_mm[:, None, None] / Kc[0, 0]
            ir = project_ir(q) - obs[fit]
            ir *= depth_mm[:, None, None, None] / fx
            z = (q[:, 2, 3] - xyz[fit, 2])[pair[fit]] * 1000
            return np.r_[rgb.ravel(), ir[available[fit]].ravel(), z]
        seed = np.r_[ef.rotation(Ti[:3, :3]).ravel(), Ti[:3, 3],
                     ef.rotation(Mt[:3, :3]).ravel(), Mt[:3, 3]]
        x, cond = ef.refine(seed, residual)
        T, M = ef.unpack(x)
        return T, M, cond


    def report(T, M, shift=0.):
        ir_poses = T @ G @ M
        rgb_poses = np.linalg.inv(H) @ ir_poses
        rgb = ef.project(rgb_poses, tag, Kc, D) - uv
        ir = project_ir(ir_poses) - obs
        pnp = (Zcam[:, :3, 3] - rgb_poses[:, :3, 3]) * 1000
        delta = (stereo_center(shift) - ir_poses[:, :3, 3]) @ T[:3, :3] * 1000
        norms = np.linalg.norm(delta, axis=1)
        stats = dict(disparity_added_px=float(shift))
        for key, mask in [('fit', fit), ('check', ~fit)]:
            selected = mask & pair
            stats[key] = dict(
                count=int(mask.sum()), stereo_count=int(selected.sum()),
                rgb_rms_px=float(np.sqrt(np.mean(np.sum(rgb[mask]**2, axis=-1)))),
                ir_raw_rms_px=np.sqrt(np.nanmean(np.sum(ir[mask]**2, axis=-1), axis=(0, 2))).tolist(),
                pnp_center_median_mm=float(np.median(np.linalg.norm(pnp[mask], axis=1))),
                pnp_z_positive=int(np.sum(pnp[mask, 2] > 0)),
                center_median_mm=float(np.median(norms[selected])),
                center_max_mm=float(np.max(norms[selected])),
                xyz_mean_mm=np.mean(delta[selected], axis=0).tolist())
        stats['samples'] = [
            dict(pose=f.stem, role=r['role'], rgb_rms_px=float(np.sqrt(np.mean(np.sum(rgb[i]**2, axis=1)))),
                 delta_xyz_mm=delta[i].tolist() if pair[i] else None,
                 norm_mm=float(norms[i]) if pair[i] else None)
            for i, (f, r) in enumerate(zip(files, rows))]
        return stats


    T, M, cond = joint_candidate()
    report_data = dict(holdout=[p.stem for p, use in zip(files, fit) if not use],
                       rgb_only=report(Ti, Mt), joint=report(T, M))
    write(d / 'stereo_report.json', report_data)
    write(d / 'joint_candidate.json', dict(
        schema='dm_aruco_joint_candidate', deployment_approved=False, serial=meta['serial'],
        urdf_sha256=meta['urdf_sha256'], side_mm=meta['side_mm'], marker_id=meta['marker_id'],
        intrinsics=meta['intrinsics'], T_ir1_from_base=T.tolist(), T_color_from_base=(np.linalg.inv(H) @ T).tolist(),
        T_end_from_tag=M.tolist(), ir1_in_base_m=np.linalg.inv(T)[:3, 3].tolist(),
        jacobian_condition=float(cond), holdout=report_data['holdout'], check=report_data['joint']['check']))
    for name in ('rgb_only', 'joint'):
        print(name, report_data[name]['check'])
    print("仅写本场 joint_candidate.json，需独立核验后手动选用。")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    main(parser.parse_args().folder)
