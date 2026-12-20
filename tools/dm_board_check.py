"""Fixed-light paddle inspection. Diagnostic geometry only, no tracking or UDP."""

import time

import cv2
import numpy as np

from dm_arc import fit
from drop_analysis import COLUMN_Z
from rebot_lab.spec import BOUNCE


class BoardCheck:
    """Use recent stereo disparity to retry a bad blob seed on a stationary board."""

    def __init__(self):
        self.seed = None

    def inspect(self, loc, t, L, R, pairs):
        recent = None
        if self.seed is not None and 0 < t - self.seed[0] < 0.100:
            recent = self.seed[1]
        result = inspect_pair(loc, L, R, pairs, recent)
        # Never chain retries or output the old location as a measurement.
        if result.get("method") in ("raw", "diff"):
            self.seed = (t, result["arc_left_uv"][0] - result["arc_right_uv"][0])
        if "retry_reason" in result:
            result["seed_age_ms"] = 1000 * (t - self.seed[0])
        return result


def inspect_pair(loc, L, R, pairs, recent_disp=None):
    start = time.perf_counter()
    result = {"pair_count": len(pairs), "min_z_mm": float(1000 * (loc.c0[2] + COLUMN_Z[0]))}
    if len(pairs) != 1:
        result["reason"] = "ambiguous" if pairs else "no_pair"
        return result
    p, u, v, _, disp = pairs[0]
    radius = disp * BOUNCE.BALL_RADIUS / loc.B
    result.update(xyz_m=p.tolist(), left_uv=[float(u), float(v)], disp_px=float(disp),
                  inside=bool(loc.inside(p)), radius_px=float(radius))
    if not 7 < radius < 12:
        result["reason"] = "radius"
        return result
    for method in ("raw", "diff"):
        left, right = L, R
        if method == "diff":
            empty_l, empty_r = loc.used_background
            if empty_l is None or empty_r is None:
                break
            left, right = cv2.absdiff(L, empty_l), cv2.absdiff(R, empty_r)
        status = {}
        fit(loc, left, right, u, v, radius, disp, status)
        result[method + "_reason"] = status["reason"]
        if method == "diff" and status["reason"] == "disparity" and recent_disp is not None:
            # The full contour may include a shadow. Refit both upper arcs in this
            # exposure using only the apparent radius and disparity from the last fit.
            r = recent_disp * BOUNCE.BALL_RADIUS / loc.B
            if 7 < r < 12:
                method = "retry"
                status = {}
                fit(loc, left, right, u, v, r, recent_disp, status)
                result.update(retry_reason=status["reason"], seed_disp_px=recent_disp)
        # fit records a stereo solution before the controller's volume check.
        # A low point is useful on a test stand, but never becomes a live detection.
        if "xyz_m" in status:
            result.update(method=method, arc_xyz_m=status["xyz_m"],
                          arc_left_uv=status["left_uv"], arc_right_uv=status["right_uv"])
            break
    result["reason"] = "arc_fit" if "method" in result else "no_arc"
    result["ms"] = 1000 * (time.perf_counter() - start)
    return result


def draw(img, pairs, result, nl, nr):
    """Annotate the left IR image and magnify the two centres for comparison."""
    white, blue = (255, 255, 255), (255, 140, 0)
    color = (0, 0, 255)
    line = "Multiple stereo matches" if pairs else "No stereo match"
    if len(pairs) == 1:
        color = (0, 255, 0) if result["inside"] else (0, 165, 255)
        state = "IN" if result["inside"] else "LOW"
        line = f"{state}  Z {1000 * result['xyz_m'][2]:.1f} mm   min {result['min_z_mm']:.1f} mm"
        if "method" in result:
            line += f"   ARC {1000 * result['arc_xyz_m'][2]:.1f} mm ({result['method']})"
        else:
            line += "   ARC --"
    for _, u, v, rs, _ in pairs:
        center = (round(u), round(v))
        cv2.circle(img, center, round(max(3, rs)), color, 1)
        cv2.circle(img, center, 1, color, -1)
    if "arc_left_uv" in result:
        uv = tuple(round(x) for x in result["arc_left_uv"])
        cv2.drawMarker(img, uv, blue, cv2.MARKER_CROSS, 7, 1)
    if len(pairs) == 1 and img.shape[0] >= 232 and img.shape[1] >= 168:
        crop = cv2.getRectSubPix(img, (56, 56), tuple(result["left_uv"]))
        img[64:232, -168:] = cv2.resize(crop, (168, 168), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(img, (0, 0), (img.shape[1], 62), (30, 30, 30), -1)
    header = f"BOARD ONLY   NO UDP     L/R {nl}/{nr if nl else '-'}     pairs {len(pairs)}     q quit"
    cv2.putText(img, header, (9, 23), 0, 0.6, white, 1, cv2.LINE_AA)
    cv2.putText(img, line, (9, 50), 0, 0.6, color if pairs else white, 1, cv2.LINE_AA)
