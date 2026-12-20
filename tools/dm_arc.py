"""Near-face fallback. Prediction seeds the search only, never fills a gap."""

import cv2
import numpy as np
from rebot_lab.perception.ekf import BallEKF, Paddle


_XY_RADIUS_M = 0.105
_Z_RANGE_M = (-0.02, 0.115)
_BALL_RADIUS_M = 0.02


def near_face_radius_range(loc):
    """Projected ball radii in pixels over the original near-face search cylinder."""
    rot, tr = loc.pose[:2]
    axis = rot[2]
    z0 = axis @ loc.c0 + tr[2]
    lateral = _XY_RADIUS_M * np.linalg.norm(axis[:2])
    vertical = axis[2] * np.asarray(_Z_RANGE_M)
    near = z0 + vertical.min() - lateral
    far = z0 + vertical.max() + lateral
    if not 0 < near <= far:
        raise ValueError("Near-face search volume must be in front of the camera")
    scale = loc.fx * _BALL_RADIUS_M
    # Round outwards. The 3-D cylinder check still applies before each fit.
    return float(np.floor(scale / far)), float(np.ceil(scale / near))


def arc(im, u, v, r):
    # Use only the exposed upper arc and sides. Fit gradient normals to a
    # circle of the expected apparent radius, then refine its centre.
    # Keep the original template for the legacy radius gate. Larger projected
    # balls need room for the ±3 px radial probes, not a wider seed search.
    half = 13 if r < 12 else int(np.ceil(r)) + 3
    pad = half + 11
    side = 2 * pad + 1
    x, y = round(u) - pad, round(v) - pad
    if x < 0 or y < 0 or x + side > im.shape[1] or y + side > im.shape[0]:
        return
    crop = cv2.GaussianBlur(im[y : y + side, x : x + side], (3, 3), 0.7)
    gx = cv2.Sobel(crop, cv2.CV_32F, 1, 0, scale=0.125)
    gy = cv2.Sobel(crop, cv2.CV_32F, 0, 1, scale=0.125)
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1].astype("f")
    d = np.hypot(xx, yy)
    w = np.exp(-0.5 * ((d - r) / 1.2) ** 2) * (yy <= 0) / np.maximum(1, d)
    score = -cv2.matchTemplate(
        gx, (w * xx).astype("f"), cv2.TM_CCORR
    ) - cv2.matchTemplate(gy, (w * yy).astype("f"), cv2.TM_CCORR)
    _, _, _, peak = cv2.minMaxLoc(score)
    center = np.array(peak, float) + half
    a = np.linspace(-np.pi, 0, 39)
    dirs = np.stack((np.cos(a), np.sin(a)), axis=1)
    dr = np.arange(-3, 3.1, 0.25)
    for _ in range(3):
        xy = (center + dirs[:, None, :] * (r + dr[:, None])).astype("f")
        dx, dy = [cv2.remap(g, xy, None, cv2.INTER_LINEAR) for g in (gx, gy)]
        strength = -(dx * dirs[:, 0, None] + dy * dirs[:, 1, None])
        k = strength.argmax(axis=1)
        radial = dr[k]
        good = (strength.max(axis=1) > 9) & (abs(radial) < 2.75)
        if good.sum() < 24 or min(part.sum() for part in np.split(good, 3)) < 4:
            return
        delta = np.linalg.lstsq(dirs[good], radial[good], rcond=None)[0]
        center += delta
    if np.std(radial[good]) > 0.95 or np.linalg.norm(center - pad) > 11:
        return
    return center + [x, y]


class Arc:
    def __init__(self, loc, *, radius_range=(7.0, 12.0)):
        self.radius_range = radius_range
        self.filter = BallEKF(gravity=9.59)
        self.face = Paddle(np.asarray(loc.c0), np.array([0.0, 0.0, 1.0]), np.zeros(3))
        self.last = None

    def detect(self, loc, t, L, R, pts):
        # A prediction alone must never be reported as a detection.
        self.status = {"reason": "regular_detection" if len(pts) == 1 else "ambiguous"}
        f = self.filter
        rot, tr, cam = loc.pose[:3]
        if pts:
            if len(pts) == 1:
                p = pts[0][0]
                ray = p - cam
                ray = ray / np.linalg.norm(ray)
                if self.last is None or t - self.last > 0.1:
                    self.filter = f = BallEKF(gravity=9.59)
                if f.update(
                    t,
                    p,
                    np.eye(3) * 0.004**2 + np.outer(ray, ray) * 0.020**2,
                    self.face,
                ):
                    self.last = t
            return
        if self.last is None or not 0 < t - self.last < 0.100 or f.n_since_reset < 4:
            self.status["reason"] = "no_recent_track"
            return
        p, _ = f.query(t, self.face)
        self.status.update(reason="outside_search", seed_xyz_m=p.tolist())
        if (
            not _Z_RANGE_M[0] < p[2] - loc.c0[2] < _Z_RANGE_M[1]
            or np.linalg.norm(p[:2] - loc.c0[:2]) > _XY_RADIUS_M
        ):
            return
        x, y, z = rot @ p + tr
        r = loc.fx * _BALL_RADIUS_M / z
        if not self.radius_range[0] < r < self.radius_range[1]:
            self.status["reason"] = "radius"
            return
        u = loc.cx + loc.fx * x / z
        v = loc.cy + loc.fy * y / z
        disp = loc.fx * loc.B / z
        self.status.update(seed_uv=[u, v], radius_px=r, disp_px=disp)
        return fit(loc, L, R, u, v, r, disp, self.status)


def fit(loc, L, R, u, v, r, disp, status=None):
    if status is None:
        status = {}
    l = arc(L, u, v, r)
    if l is None:
        status["reason"] = "left_arc"
        return
    status["left_uv"] = l.tolist()
    right = arc(R, u - disp, v, r)
    if right is None:
        status["reason"] = "right_arc"
        return
    status["right_uv"] = right.tolist()
    if abs(l[1] - right[1]) > 1:
        status["reason"] = "vertical"
        return
    d = l[0] - right[0]
    if abs(d - disp) > 1.0 or d <= 2:
        status["reason"] = "disparity"
        return
    # Independently check similarity of the two observed interiors.
    a, b = [
        cv2.getRectSubPix(img, (11, 11), tuple(c)).astype(float)
        for img, c in ((L, l), (R, right))
    ]
    if min(a.std(), b.std()) < 7 or (a - b).std() > 10:
        status["reason"] = "interior"
        return
    z = loc.fx * loc.B / d
    pc = np.array(
        [
            (l[0] - loc.cx) * z / loc.fx,
            ((l[1] + right[1]) * 0.5 - loc.cy) * z / loc.fy,
            z,
        ]
    )
    rot, tr = loc.pose[:2]
    pb = rot.T @ (pc - tr)
    status["xyz_m"] = pb.tolist()
    if loc.inside(pb):
        status["reason"] = "arc_candidate"
        return pb, np.array([l, right])
    status["reason"] = "outside_volume"
