"""Fixed camera, tag rigidly attached to the DM end_link. Lengths in metres.

Every transform is destination_from_source. Only the fit poses are used
for initialization and joint reprojection refinement. No arm or SDK I/O.
"""
import cv2
import numpy as np


def transform(R, t):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, np.asarray(t).reshape(3)
    return T


def square(side):
    return .5 * side * np.array([[-1., 1., 0.], [1., 1., 0.],
                                 [1., -1., 0.], [-1., -1., 0.]])


def rotation(v):
    return cv2.Rodrigues(np.ascontiguousarray(v))[0]


def nearest_rotation(M):
    u, _, vt = np.linalg.svd(M)
    return u @ np.diag([1., 1., np.linalg.det(u @ vt)]) @ vt


def unpack(x):
    return transform(rotation(x[:3]), x[3:6]), transform(rotation(x[6:9]), x[9:])


def project(T, obj, K, dist):
    xyz = obj @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
    if not np.isfinite(xyz).all() or np.min(xyz[:, :, 2]) <= 0:
        raise ValueError("预测角点在相机后方，检查姿态跨度与角点顺序")
    uv = cv2.projectPoints(xyz.reshape(-1, 3).copy(), np.zeros(3), np.zeros(3), K, dist)[0]
    return uv.reshape(-1, 4, 2)


def marker_pose(obj, uv, K, dist):
    # Same clockwise corner convention as rebot_grasp/tools/aruco_servo/vision.py.
    _, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj, uv, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    options = []
    for r, t in zip(rvecs, tvecs):
        r, t = cv2.solvePnPRefineLM(obj, uv, K, dist, r, t)
        T = transform(rotation(r), t)
        if np.isfinite(T).all() and t[2, 0] > 0 and T[:3, 2] @ T[:3, 3] < 0:
            options.append((np.linalg.norm(project(T[None], obj, K, dist)[0] - uv), T))
    if not options:
        raise ValueError("码位姿无有效解，请检查是否正面、清晰、无遮挡")
    return min(options, key=lambda v: v[0])[1]


def spread(G):
    # Rotation about only one axis cannot disambiguate the translation along it.
    rv = np.array([rotation(T[:3, :3] @ G[0, :3, :3].T).ravel() for T in G])
    trans = G[:, :3, 3]
    def diversity(v):
        return np.linalg.svd(v - v.mean(0), compute_uv=False) / np.sqrt(len(v))
    return np.degrees(diversity(rv)), 1000 * diversity(trans)


def initial(G, Z):
    # Invert the arm poses for eye-to-hand. G=base_from_end, Z=color_from_tag.
    # inv(G) @ base_from_color @ Z is constant and equals end_from_tag.
    H = np.linalg.inv(G)
    R, t = cv2.calibrateHandEye(H[:, :3, :3].copy(), H[:, :3, 3].copy(),
                                Z[:, :3, :3].copy(), Z[:, :3, 3].copy(),
                                method=cv2.CALIB_HAND_EYE_PARK)
    if not np.isfinite(R).all() or not np.isfinite(t).all() or np.linalg.det(R) < .99:
        raise ValueError("初解退化，请增加不同方向的转动与平移")
    B = transform(R, t)
    mounts = H @ B @ Z
    Y = np.linalg.inv(B)
    Q = nearest_rotation(mounts[:, :3, :3].mean(0))
    return np.r_[rotation(Y[:3, :3]).ravel(), Y[:3, 3],
                 rotation(Q).ravel(), np.median(mounts[:, :3, 3], axis=0)]


def refine(x, residual):
    # Joint robust least squares, one pixel Huber transition per coordinate.
    def cost(v):
        a = np.abs(v)
        return np.where(a < 1., .5 * a*a, a - .5).sum()

    for _ in range(60):
        err = residual(x)
        J = np.column_stack([(residual(x+d)-residual(x-d))/2e-6 for d in 1e-6*np.eye(12)])
        w = 1 / np.sqrt(np.maximum(1., np.abs(err)))
        dx, _, rank, s = np.linalg.lstsq(w[:, None]*J, -w*err, rcond=None)
        if rank != 12 or s[0]/s[-1] > 1e4:
            raise ValueError("角点约束不足，请补充不同距离、不同方向的姿态")
        if np.max(np.abs(dx)) < 1e-9:
            return x, float(s[0]/s[-1])
        for step in 2. ** -np.arange(14):
            try:
                trial = residual(x + step*dx)
            except ValueError:
                continue
            if cost(trial) < cost(err):
                x += step*dx
                break
        else:
            if np.max(np.abs(J @ dx)) < 1e-5:
                return x, float(s[0]/s[-1])
            raise ValueError("角点联合优化停滞，请检查异常姿态")
    raise ValueError("角点联合优化未收敛")


def solve(G, uv, roles, meta):
    G, uv = np.asarray(G, float), np.asarray(uv, float)
    fit, check = np.asarray(roles) == 'fit', np.asarray(roles) == 'check'
    if fit.sum() < 12 or check.sum() < 5 or not (fit | check).all():
        raise ValueError("请至少采集 12 个拟合姿态和 5 个独立检查姿态")
    n = len(roles)
    if (G.shape != (n, 4, 4) or uv.shape != (n, 4, 2) or
            not np.isfinite(G).all() or not np.isfinite(uv).all()):
        raise ValueError("无效的 FK 位姿或角点")
    rot, pos = spread(G[fit])
    if rot[1] < 4 or pos[1] < 20:
        raise ValueError("姿态分布过窄，请在不同位置绕至少两条不平行的轴转动，勿只转 J6")
    for i, g in enumerate(G):
        if similar_pose(g, G[:i]):
            raise ValueError(f"第 {i+1} 个采样与旧姿态重复")
    K, D = np.array(meta['K'], float), np.array(meta['dist'], float)
    obj = square(meta['side_mm'] / 1000)
    Z = np.stack([marker_pose(obj, p, K, D) for p in uv])

    def residual(x):
        Y, X = unpack(x)
        return (project(Y @ G[fit] @ X, obj, K, D) - uv[fit]).ravel()

    optimum, cond = refine(initial(G[fit], Z[fit]), residual)
    Y, X = unpack(optimum)
    pred = Y @ G @ X
    if (np.sum(pred[:, :3, 2] * pred[:, :3, 3], axis=1) >= 0).any():
        raise ValueError("预测码面背向相机，检查码角点及姿态")
    IR = np.array(meta['T_ir1_from_color']) @ Y
    px = np.linalg.norm(project(pred, obj, K, D)-uv, axis=2)
    # PnP depth from a small monocular square is noisy. Report it separately.
    mm = 1000 * np.linalg.norm(pred[:, :3, 3]-Z[:, :3, 3], axis=1)
    def rms(p):
        return float(np.sqrt(np.mean(p*p)))
    return dict(schema="dm_fixed_aruco_v1", serial=meta['serial'], intrinsics=meta['intrinsics'],
                side_mm=meta['side_mm'], T_color_from_base=Y.tolist(), T_end_from_tag=X.tolist(),
                T_ir1_from_base=IR.tolist(), ir1_in_base_m=np.linalg.inv(IR)[:3, 3].tolist(),
                rotation_spread_deg=rot.tolist(), position_spread_mm=pos.tolist(),
                jacobian_condition=cond, fit_rms_px=rms(px[fit]), check_rms_px=rms(px[check]),
                check_max_px=float(px[check].max()), check_pnp_median_mm=float(np.median(mm[check])),
                check_pnp_max_mm=float(mm[check].max()),
                poses=[dict(role=r, rgb_rms_px=rms(p), rgb_max_px=float(max(p)), pnp_mm=float(d))
                       for r, p, d in zip(roles, px, mm)])


def similar_pose(g, others):
    return any(np.linalg.norm(g[:3, 3]-h[:3, 3]) < .01 and
               np.linalg.norm(rotation(g[:3, :3] @ h[:3, :3].T)) < np.radians(3)
               for h in others)
