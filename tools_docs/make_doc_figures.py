#!/usr/bin/env python3
"""Make the figures in docs/images/: scene / camera layout, stereo ranging diagram, real-robot curves, demo GIFs.

    python tools_docs/make_doc_figures.py                 # only the figures that need no experiment data (layout, diagrams)
    python tools_docs/make_doc_figures.py --dev <dev dir>  # also draw the real-robot curves from <dev dir>/logs/
                                                          # and convert docs/media/*.mp4 to GIF

Needs numpy, matplotlib; GIFs also need imageio + imageio-ffmpeg.
Arm poses come from the URDF forward kinematics (source/rebot_lab/urdf_fk.py); camera poses are the extrinsic
calibration result (real/calibrate_cams.py -> logs/calib/cams_to_base.json).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, Polygon, Rectangle, Wedge  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402

OUT = ROOT / "docs" / "images"
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

# colors: camera / arm / zones, same in every figure
C_D435 = "#d9534f"
C_TOP = "#2a7ab9"
C_ARM = "#3b3b3b"
C_PAD = "#f0a030"
C_ZONE = "#2e8b57"
C_PLAYER = "#7a5bc4"
C_BALL = "#e07b00"

# ---------------------------------------------------------------------------------------------------------------------
# calibration results (robot base frame: x forward (toward the player), y left, z up; z = 0 is the table at the arm base)
# ---------------------------------------------------------------------------------------------------------------------
# D435i left infrared camera extrinsics (leave-one-out median error 0.48 mm)
D435 = dict(
    name="D435i (left IR)",
    K=np.array([[426.0906, 0.0, 420.8196], [0.0, 426.0906, 240.4719], [0.0, 0.0, 1.0]]),
    W=848, H=480,
    R=np.array([[0.9793676, -0.2014156, 0.0164559],
                [0.0123919, -0.0214217, -0.9996938],
                [0.2017064, 0.9792716, -0.0184838]]),
    t=np.array([-0.6860158, 0.4916262, 0.6540254]),
)
# top 5MP USB camera extrinsics (not re-calibrated since; position is indicative only)
TOP = dict(
    name="top camera",
    K=np.array([[758.408, 0.0, 634.031], [0.0, 760.532, 356.825], [0.0, 0.0, 1.0]]),
    W=1280, H=720,
    R=np.array([[-0.0182814, 0.9978175, 0.0634512],
                [0.9832911, 0.0294388, -0.1796440],
                [-0.1811199, 0.0591068, -0.9816832]]),
    t=np.array([-0.0355326, -0.2998696, 1.3578809]),
)

Q_BOUNCE = np.array([0.0, 0.8349, 0.6079, 0.2270, 0.0, 0.0])  # spec.BOUNCE.DEFAULT_JOINT_POS (bounce start pose)
Q_RETURN = np.array([0.0015, 1.2965, 1.511, -0.7383, 0.4094, 0.0008])  # spec.RETURN.DEFAULT_JOINT_POS (ready pose for returns)
LEVEL_D = np.radians([0, 0, 0, -3.41, 0, 0.68])  # real-robot joint leveling offset (docs/troubleshooting.md D): real paddle face = FK(q + d)

HIT_ZONE = dict(r=(0.40, 0.56), phi=45.0, z=(0.30, 0.35))  # hit zone for returns (paddle center)
ACT_ZONE = dict(r=(0.32, 0.64), phi=55.0, z=(0.20, 0.45))  # action zone
PLAYER = dict(x=(1.0, 1.4), y=(-0.30, 0.40))  # where the player stands (training distribution)


def cam_center(c):
    return -c["R"].T @ c["t"]


def pix_ray(c, u, v):
    d = c["R"].T @ (np.linalg.inv(c["K"]) @ np.array([u, v, 1.0]))
    return d / np.linalg.norm(d)


def corner_rays(c):
    W, H = c["W"], c["H"]
    return [pix_ray(c, u, v) for u, v in ((0, 0), (W, 0), (W, H), (0, H))]


def hit_plane(C, d, axis, value):
    """Intersection of the ray C + s d with the plane x[axis] = value (s > 0); None if there is none."""
    if abs(d[axis]) < 1e-9:
        return None
    s = (value - C[axis]) / d[axis]
    return C + s * d if s > 0 else None


def edge_rays(c, n=24):
    """Rays through the four image edges (in order), used to intersect the field of view with a plane."""
    W, H = c["W"], c["H"]
    pts = ([(u, 0) for u in np.linspace(0, W, n)] + [(W, v) for v in np.linspace(0, H, n)]
           + [(u, H) for u in np.linspace(W, 0, n)] + [(0, v) for v in np.linspace(H, 0, n)])
    return [pix_ray(c, u, v) for u, v in pts]


def arm_points(urdf, q):
    chain = UrdfChain(urdf, tip_link="paddle")
    T = chain.fk_all(q)
    pts = np.array([T[n][:3, 3] for n in chain.link_names])
    # drop coincident points (fixed joints)
    keep = [0] + [i for i in range(1, len(pts)) if np.linalg.norm(pts[i] - pts[i - 1]) > 1e-3]
    return pts[keep], T["paddle"]


def paddle_disk(Tp, r=0.075, n=48):
    a = np.linspace(0, 2 * np.pi, n)
    local = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(n), np.ones(n)])
    return (Tp @ local)[:3].T


def ring_sector(zone, z):
    r0, r1 = zone["r"]
    ph = np.radians(np.linspace(-zone["phi"], zone["phi"], 40))
    outer = np.stack([r1 * np.cos(ph), r1 * np.sin(ph), np.full_like(ph, z)], 1)
    inner = np.stack([r0 * np.cos(ph[::-1]), r0 * np.sin(ph[::-1]), np.full_like(ph, z)], 1)
    return np.vstack([outer, inner])


def lob(x0=1.2, z0=0.55, y0=0.15, x1=0.47, z1=0.37, y1=0.10, T=0.45, g=9.6, n=60):
    t = np.linspace(0, T, n)
    vz = (z1 - z0 + 0.5 * g * T * T) / T
    return np.stack([x0 + (x1 - x0) * t / T, y0 + (y1 - y0) * t / T, z0 + vz * t - 0.5 * g * t * t], 1)


# =====================================================================================================================
# figure 1: scene / camera layout (3D + top + side view)
# =====================================================================================================================
def fig_layout():
    urdf_b = ROOT / "assets/b601_rs/urdf/b601_rs_bounce.urdf"
    urdf_r = ROOT / "assets/b601_rs/urdf/b601_rs_return_v4.urdf"
    arm_b, Tp_b = arm_points(urdf_b, Q_BOUNCE)
    arm_r, Tp_r = arm_points(urdf_r, Q_RETURN)
    pad_b, pad_r = Tp_b[:3, 3], Tp_r[:3, 3]
    Cd, Ct = cam_center(D435), cam_center(TOP)
    ax_d = D435["R"][2]  # optical axis direction (base frame)
    ax_t = TOP["R"][2]
    dist_d = np.linalg.norm(pad_b - Cd)
    print(f"[layout] bounce face center {np.round(pad_b, 3)}, rally ready pose {np.round(pad_r, 3)}")
    print(f"[layout] D435i {np.round(Cd, 3)} optical axis {np.round(ax_d, 3)}, {dist_d:.2f} m to the face center; top camera {np.round(Ct, 3)}")

    fig = plt.figure(figsize=(18, 7.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1], wspace=0.18)

    # ---- (a) 3D overview ----
    ax = fig.add_subplot(gs[0], projection="3d")
    tbl = np.array([[-0.35, -0.95, 0], [1.0, -0.95, 0], [1.0, 0.75, 0], [-0.35, 0.75, 0]])
    ax.add_collection3d(Poly3DCollection([tbl], facecolor="#e9e4da", edgecolor="#b9b09c", alpha=0.5))
    ax.plot(*arm_b.T, "-o", color=C_ARM, lw=5, ms=4, solid_capstyle="round", label="arm (bounce / balance start pose)")
    ax.plot(*arm_r.T, "--", color="#8c8c8c", lw=2.5, label="arm (rally ready pose)")
    ax.add_collection3d(Poly3DCollection([paddle_disk(Tp_b)], facecolor=C_PAD, edgecolor="#a86a00", alpha=0.95))
    ax.add_collection3d(Poly3DCollection([paddle_disk(Tp_r)], facecolor=C_PAD, edgecolor="#a86a00", alpha=0.35))
    # bounce column: 0-50 cm above the paddle face
    ax.plot([pad_b[0]] * 2, [pad_b[1]] * 2, [pad_b[2] + 0.02, pad_b[2] + 0.5], ":", color=C_BALL, lw=2)
    ax.scatter(*(pad_b + [0, 0, 0.20]), color=C_BALL, s=60, label="ball (bounce target, 20 cm)")
    # returns: hit zone, player, lob
    for z in HIT_ZONE["z"]:
        ax.plot(*ring_sector(HIT_ZONE, z).T, color=C_ZONE, lw=1.5)
    lb = lob()
    ax.plot(*lb.T, color=C_PLAYER, lw=1.5, alpha=0.8, label="incoming rally ball (sketch)")
    px = np.array([[1.2, -0.05, 0.0], [1.2, 0.35, 0.0], [1.2, 0.35, 1.0], [1.2, -0.05, 1.0]])
    ax.add_collection3d(Poly3DCollection([px], facecolor=C_PLAYER, alpha=0.12, edgecolor=C_PLAYER))
    ax.text(1.2, 0.15, 1.05, "player (rally)", color=C_PLAYER)
    # camera + frustum
    for cam, col, depth in ((D435, C_D435, 1.15), (TOP, C_TOP, None)):
        C = cam_center(cam)
        ax.scatter(*C, color=col, s=90, marker="s", depthshade=False)
        ends = []
        for d in corner_rays(cam):
            e = hit_plane(C, d, 2, 0.0) if depth is None else C + depth * d
            ends.append(e)
            ax.plot(*np.stack([C, e]).T, color=col, lw=0.8, alpha=0.6)
        ax.add_collection3d(Poly3DCollection([np.array(ends)], facecolor=col, alpha=0.06, edgecolor=col))
    ax.text(*(Cd + [0, -0.05, 0.08]), "D435i", color=C_D435, weight="bold")
    ax.text(*(Ct + [0, 0, 0.06]), "top camera", color=C_TOP, weight="bold")
    ax.set_xlim(-0.3, 1.35)
    ax.set_ylim(-0.9, 0.65)
    ax.set_zlim(0, 1.35)
    ax.set_box_aspect((1.65, 1.55, 1.35))
    ax.view_init(elev=22, azim=-128)
    ax.set_xlabel("x (m, toward the player)")
    ax.set_ylabel("y (m, left)")
    ax.set_zlabel("")
    ax.set_title("(a) 3D overview (vertical = height above the table): positions from calibration + URDF FK", fontsize=12)
    ax.legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0.0, 1.0))

    # ---- (b) top view: horizontal axis = -y (image left = arm left), vertical axis = x ----
    ax = fig.add_subplot(gs[1])

    def P(p):  # base frame (x, y) -> image (-y, x)
        p = np.atleast_2d(p)
        return np.stack([-p[:, 1], p[:, 0]], 1)

    ax.add_patch(Rectangle((-0.75, -0.35), 1.7, 1.35, color="#efeae0", zorder=0))
    ax.text(-0.74, -0.33, "table (sketch)", color="#9b917c", fontsize=9)
    # D435i horizontal FOV: optical axis +- HFOV/2 projected on the horizontal plane
    fx = D435["K"][0, 0]
    hf = np.degrees(np.arctan(D435["W"] / 2 / fx))
    yaw = np.degrees(np.arctan2(ax_d[1], ax_d[0]))
    cp = P(Cd)[0]
    # angle in image coordinates: (-y, x) -> atan2(x, -y)
    ang = np.degrees(np.arctan2(ax_d[0], -ax_d[1]))
    ax.add_patch(Wedge(cp, 1.9, ang - hf, ang + hf, color=C_D435, alpha=0.10, zorder=1))
    ax.add_patch(Wedge(cp, 1.9, ang - hf, ang + hf, fill=False, ec=C_D435, lw=1, ls="--", zorder=1))
    ax.annotate("", xy=cp + 0.45 * np.array([-ax_d[1], ax_d[0]]) / np.hypot(ax_d[0], ax_d[1]), xytext=cp,
                arrowprops=dict(arrowstyle="-|>", color=C_D435, lw=2))
    # top camera: area seen at paddle-face height 0.36 m
    foot = [hit_plane(Ct, d, 2, 0.36) for d in edge_rays(TOP)]
    ax.add_patch(Polygon(P(np.array(foot))[:, :2], closed=True, color=C_TOP, alpha=0.10, zorder=1))
    ax.add_patch(Polygon(P(np.array(foot))[:, :2], closed=True, fill=False, ec=C_TOP, lw=1, ls="--", zorder=1))
    # returns: action zone / hit zone / player
    ax.add_patch(Polygon(P(ring_sector(ACT_ZONE, 0)), closed=True, fill=False, ec=C_ZONE, lw=1, ls=":", zorder=2))
    ax.add_patch(Polygon(P(ring_sector(HIT_ZONE, 0)), closed=True, color=C_ZONE, alpha=0.25, zorder=2))
    ax.add_patch(Rectangle((-PLAYER["y"][1], PLAYER["x"][0]), PLAYER["y"][1] - PLAYER["y"][0],
                           PLAYER["x"][1] - PLAYER["x"][0], color=C_PLAYER, alpha=0.15, zorder=2))
    ax.text(-0.05, 1.27, "player stands here (rally, 1.0–1.4 m)", color=C_PLAYER, ha="center", fontsize=9)
    ax.text(-0.42, 0.33, "hit zone", color=C_ZONE, ha="center", fontsize=9)
    ax.plot(*P(lob())[:, :2].T, color=C_PLAYER, lw=1.2, alpha=0.8)
    # arm, paddle
    ax.add_patch(Rectangle((-0.07, -0.07), 0.14, 0.14, color=C_ARM, zorder=4))
    ax.plot(*P(arm_b)[:, :2].T, "-o", color=C_ARM, lw=4, ms=3, zorder=5)
    ax.add_patch(Circle(P(pad_b)[0], 0.075, color=C_PAD, zorder=6))
    ax.add_patch(Circle(P(pad_r)[0], 0.075, fill=False, ec=C_PAD, ls="--", lw=1.5, zorder=6))
    ax.text(*(P(pad_b)[0] + [0.0, -0.13]), "face (bouncing)", ha="center", fontsize=9, color="#a86a00")
    # cameras
    ax.plot(*cp, "s", color=C_D435, ms=11, zorder=7)
    ax.plot(*P(Ct)[0], "s", color=C_TOP, ms=11, zorder=7)
    ax.annotate(f"D435i IR stereo\n({Cd[0]:.2f}, {Cd[1]:.2f}, {Cd[2]:.2f}) m\nlandscape, along +y,\nturned {yaw - 90:+.0f}° toward +x",
                cp, xytext=(0.22, -0.36), color=C_D435, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=C_D435, lw=0.8))
    ax.annotate(f"top camera, {Ct[2]:.2f} m above the table\n(dashed = its view at paddle height)", P(Ct)[0], xytext=(-0.76, 0.93),
                color=C_TOP, fontsize=9, arrowprops=dict(arrowstyle="-", color=C_TOP, lw=0.8))
    # distance labels
    pb = P(pad_b)[0]
    ax.add_patch(FancyArrowPatch(cp, pb, arrowstyle="<->", color="#555", lw=1, mutation_scale=10, zorder=8))
    mid = (cp + pb) / 2
    ax.text(mid[0] + 0.02, mid[1] - 0.06, f"{np.hypot(*(pad_b - Cd)[:2]):.2f} m", fontsize=9, color="#333")
    ax.set_xlim(-0.8, 0.95)
    ax.set_ylim(-0.4, 1.45)
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-0.8, 1.0, 0.2))
    ax.set_xticklabels([f"{-v:.1f}" for v in np.arange(-0.8, 1.0, 0.2)])
    ax.set_xlabel("y (m, left ← → right)")
    ax.set_ylabel("x (m, straight ahead of the arm)")
    ax.grid(alpha=0.25)
    ax.set_title("(b) Top view: the D435i sits front-right of the arm, its view crosses the workspace", fontsize=12)

    # ---- (c) side view from the arm's right (horizontal x, vertical z) ----
    ax = fig.add_subplot(gs[2])
    ax.axhline(0, color="#9b917c", lw=2)
    ax.text(1.12, 0.02, "table", color="#9b917c", fontsize=9)
    # D435i coverage in the arm mid-plane y = 0
    cov = [hit_plane(Cd, d, 1, 0.0) for d in edge_rays(D435)]
    cov = np.array([c for c in cov if c is not None])
    ax.add_patch(Polygon(cov[:, [0, 2]], closed=True, color=C_D435, alpha=0.10, zorder=1))
    ax.add_patch(Polygon(cov[:, [0, 2]], closed=True, fill=False, ec=C_D435, lw=1, ls="--", zorder=1))
    ax.text(0.95, 1.13, "D435i view in the arm's\ncenter plane (y = 0)", color=C_D435, fontsize=9)
    # top camera frustum (projected on x-z)
    foot0 = np.array([hit_plane(Ct, d, 2, 0.0) for d in edge_rays(TOP)])
    xs = foot0[:, 0]
    ax.add_patch(Polygon([[Ct[0], Ct[2]], [xs.min(), 0], [xs.max(), 0]], closed=True, color=C_TOP, alpha=0.07, zorder=1))
    ax.plot([Ct[0], xs.min()], [Ct[2], 0], "--", color=C_TOP, lw=1)
    ax.plot([Ct[0], xs.max()], [Ct[2], 0], "--", color=C_TOP, lw=1)
    # bounce column + paddle + arm
    ax.add_patch(Rectangle((pad_b[0] - 0.10, pad_b[2] + 0.02), 0.20, 0.48, color=C_BALL, alpha=0.12, zorder=2))
    ax.annotate("bounce volume: face ±10 cm, 0–50 cm above", (pad_b[0], pad_b[2] + 0.5), xytext=(-0.32, 1.02), color=C_BALL,
                fontsize=9, arrowprops=dict(arrowstyle="-", color=C_BALL, lw=0.8))
    ax.plot(pad_b[0], pad_b[2] + 0.20, "o", color=C_BALL, ms=9, zorder=6)
    ax.add_patch(Rectangle((-0.07, 0), 0.14, 0.06, color=C_ARM, zorder=4))
    ax.plot(arm_b[:, 0], arm_b[:, 2], "-o", color=C_ARM, lw=4, ms=3, zorder=5)
    ax.plot(arm_r[:, 0], arm_r[:, 2], "--", color="#8c8c8c", lw=2, zorder=4)
    for Tp, a in ((Tp_b, 1.0), (Tp_r, 0.5)):
        e = Tp[:3, 0] * 0.075
        c = Tp[:3, 3]
        ax.plot([c[0] - e[0], c[0] + e[0]], [c[2] - e[2], c[2] + e[2]], color=C_PAD, lw=5, alpha=a, zorder=6)
    # returns: hit zone height band + incoming ball
    ax.add_patch(Rectangle((HIT_ZONE["r"][0], HIT_ZONE["z"][0]), HIT_ZONE["r"][1] - HIT_ZONE["r"][0],
                           HIT_ZONE["z"][1] - HIT_ZONE["z"][0], color=C_ZONE, alpha=0.3, zorder=3))
    lb = lob()
    ax.plot(lb[:, 0], lb[:, 2], color=C_PLAYER, lw=1.5, zorder=3)
    ax.text(0.70, 0.80, "incoming rally ball\n(measured apex 0.58–0.79 m)", color=C_PLAYER, fontsize=9)
    # cameras
    ax.plot(Cd[0], Cd[2], "s", color=C_D435, ms=11, zorder=7)
    ax.plot(Ct[0], Ct[2], "s", color=C_TOP, ms=11, zorder=7)
    ax.annotate(f"D435i at {Cd[2]:.2f} m, {Cd[2] - pad_b[2]:.2f} m above the face\nalmost level, at y = {Cd[1]:.2f} (near side)", (Cd[0], Cd[2]),
                xytext=(0.35, 0.10), color=C_D435, fontsize=9, arrowprops=dict(arrowstyle="-", color=C_D435, lw=0.8))
    ax.annotate(f"top camera at {Ct[2]:.2f} m, looking down", (Ct[0], Ct[2]), xytext=(-0.33, 1.42), color=C_TOP, fontsize=9,
                arrowprops=dict(arrowstyle="-", color=C_TOP, lw=0.8))
    ax.plot([-0.33, pad_b[0] - 0.08], [pad_b[2], pad_b[2]], ":", color="#555", lw=1)
    ax.text(-0.33, pad_b[2] + 0.015, f"face at {pad_b[2]:.2f} m", fontsize=9, color="#333")
    ax.set_xlim(-0.35, 1.5)
    ax.set_ylim(-0.05, 1.6)
    ax.set_aspect("equal")
    ax.set_xlabel("x (m, straight ahead of the arm)")
    ax.set_ylabel("z (m, above the table)")
    ax.grid(alpha=0.25)
    ax.set_title("(c) Side view (from the arm's right): heights", fontsize=12)

    fig.suptitle("reBot B601-RS ping-pong scene layout: arm base frame (x forward, y left, z up), meters", fontsize=14, y=0.97)
    fig.savefig(OUT / "scene_layout.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


# =====================================================================================================================
# figure 2: stereo ranging principle + error vs distance
# =====================================================================================================================
def fig_stereo():
    f_px, B = D435["K"][0, 0], 0.0502
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[1, 1.15]))

    # left: geometry
    a1.set_xlim(-1.4, 1.6)
    a1.set_ylim(-0.6, 3.4)
    a1.set_aspect("equal")
    a1.axis("off")
    OL, OR, Pp = np.array([-0.5, 0]), np.array([0.5, 0]), np.array([0.15, 3.0])
    for O, lab in ((OL, "left IR"), (OR, "right IR")):
        a1.add_patch(Polygon([O, O + [-0.28, -0.4], O + [0.28, -0.4]], closed=True, color="#999", alpha=0.6))
        a1.text(O[0], -0.58, lab, ha="center", fontsize=10)
        a1.plot([O[0] - 0.35, O[0] + 0.35], [0.45, 0.45], color="#555", lw=2)  # image plane
        a1.plot(*np.stack([O, Pp]).T, color=C_BALL, lw=1.2)
        a1.plot(*np.stack([O, O + [0, 3.1]]).T, ":", color="#aaa", lw=1)
        s = 0.45 / (Pp[1] - O[1])
        hit = O + s * (Pp - O)
        a1.plot(*hit, "o", color=C_BALL, ms=5)
        a1.annotate("", xy=hit, xytext=(O[0], 0.45), arrowprops=dict(arrowstyle="<->", color=C_D435, lw=1.2))
    a1.text(-0.92, 0.6, "x_L", color=C_D435, fontsize=10)
    a1.text(0.58, 0.6, "x_R", color=C_D435, fontsize=10)
    a1.add_patch(Circle(Pp, 0.09, color=C_BALL))
    a1.text(Pp[0] + 0.15, Pp[1], "ball P", fontsize=11)
    a1.annotate("", xy=(0.5, -0.25), xytext=(-0.5, -0.25), arrowprops=dict(arrowstyle="<->", lw=1))
    a1.text(0, -0.2, "baseline B = 50 mm", ha="center", fontsize=10)
    a1.annotate("", xy=(1.15, 3.0), xytext=(1.15, 0), arrowprops=dict(arrowstyle="<->", lw=1))
    a1.text(1.2, 1.5, "depth Z", fontsize=11)
    a1.text(-1.35, 0.45, "image plane\n(focal length f)", fontsize=9, color="#555", va="center")
    a1.text(-1.8, 2.9, "disparity d = x_L − x_R\nZ = f·B / d\nσZ ≈ Z² / (f·B) · σd", fontsize=12,
            bbox=dict(fc="#fff8e8", ec="#e0c080"))
    a1.set_title("Stereo triangulation: two global-shutter IR cameras, the same ball on the same row", fontsize=12)

    # right: error
    Z = np.linspace(0.3, 1.6, 200)
    for sd, ls in ((0.25, "-"), (0.5, "--")):
        a2.plot(Z, 1000 * Z ** 2 / (f_px * B) * sd, ls, color=C_D435, lw=2, label=f"along the ray (depth), σd = {sd} px")
        a2.plot(Z, 1000 * Z / f_px * sd, ls, color=C_TOP, lw=2, label=f"across the ray (lateral), σu = {sd} px")
    for z, txt in ((0.67, "old spot 0.67 m"), (0.79, "now: 0.79 m to the face center"), (1.3, "moved to 1.3 m")):
        a2.axvline(z, color="#888", lw=0.8, ls=":")
        a2.text(z + 0.01, 33, txt, rotation=90, fontsize=9, color="#555", va="top")
    a2.set_xlabel("camera-to-ball distance Z (m)")
    a2.set_ylabel("single-frame 3D error (mm, 1σ)")
    a2.set_ylim(0, 35)
    a2.grid(alpha=0.3)
    a2.legend(fontsize=9, loc="lower right", bbox_to_anchor=(1.0, 0.2))
    a2.set_title("D435i (f = 426 px, B = 50 mm): depth error ∝ Z², lateral error ∝ Z", fontsize=12)
    a2.text(1.0, 4.0, "measured (ball in flight): lateral 1.6 mm, depth median 9.7 mm\n→ put the line of sight along the direction the task cares least about",
            fontsize=9.5, bbox=dict(fc="white", ec="#ccc"))
    fig.tight_layout()
    fig.savefig(OUT / "stereo_principle.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


# =====================================================================================================================
# real-robot curves (need logs/ from the dev directory)
# =====================================================================================================================
def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig_balance_real(dev: Path):
    rows = _read_csv(dev / "logs/balance/balance_real_20261205_164401.csv")
    t = np.array([float(r["t"]) for r in rows])
    t -= t[0]
    ex = np.array([float(r["ex"]) if r["ex"] else np.nan for r in rows]) * 1000
    ey = np.array([float(r["ey"]) if r["ey"] else np.nan for r in rows]) * 1000
    tx = np.array([float(r["tilt_cmd_x_deg"]) if r["tilt_cmd_x_deg"] else np.nan for r in rows])
    ty = np.array([float(r["tilt_cmd_y_deg"]) if r["tilt_cmd_y_deg"] else np.nan for r in rows])
    run = np.array([r["state"] == "run" for r in rows])
    # find one moment of "ball placed on the paddle / nudged": where |e| is largest
    e = np.hypot(ex, ey)
    e[~run] = 0
    i0 = int(np.nanargmax(np.where(t > 5, e, 0)))
    m = (t > t[i0] - 1.5) & (t < t[i0] + 10.5)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, gridspec_kw=dict(height_ratios=[1.4, 1]))
    tt = t[m] - t[i0]
    a1.plot(tt, ex[m], color=C_D435, label="ball relative to face center, x")
    a1.plot(tt, ey[m], color=C_TOP, label="ball relative to face center, y")
    a1.axhspan(-10, 10, color=C_ZONE, alpha=0.08)
    a1.text(9.5, 11, "±1 cm", color=C_ZONE, fontsize=9)
    a1.set_ylabel("offset (mm)")
    a1.legend(fontsize=9)
    a1.grid(alpha=0.3)
    a1.set_title("Balancing, real robot (2026-12-05): a ball placed off-center goes back to the face center", fontsize=12)
    a2.plot(tt, tx[m], color=C_D435, label="commanded face tilt (about x)")
    a2.plot(tt, ty[m], color=C_TOP, label="commanded face tilt (about y)")
    a2.set_ylabel("tilt (°)")
    a2.set_xlabel("time (s)")
    a2.legend(fontsize=9)
    a2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "balance_real.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def fig_bounce_real(dev: Path):
    run = dev / "logs/bounce/bounce_real_run_20261207_031527"
    meas = _read_csv(str(run) + "_meas.csv")
    rows = _read_csv(str(run) + ".csv")
    tm = np.array([float(r["t_meas"]) for r in meas])
    zb = np.array([float(r["z"]) for r in meas])
    ph = [r["phase"] for r in meas]
    tr = np.array([float(r["t"]) for r in rows])
    q = np.array([[float(r[f"q{i}"]) for i in range(1, 7)] for r in rows])
    chain = UrdfChain(ROOT / "assets/b601_rs/urdf/b601_rs_bounce.urdf", tip_link="paddle")
    zp = np.array([chain.fk(qi + LEVEL_D)[2, 3] for qi in q])
    t0 = tr[0]
    # take a 12 s stretch of the policy bouncing
    act = [i for i, p in enumerate(ph) if p not in ("wait",)]
    ts = tm[act[0]] if act else tm[0]
    w0, w1 = ts + 2.0, ts + 14.0
    mm = (tm > w0) & (tm < w1)
    mr = (tr > w0) & (tr < w1)
    fig, ax = plt.subplots(figsize=(12, 4.4))
    ax.plot(tm[mm] - w0, zb[mm] - 0.02, ".", color=C_BALL, ms=3.5, label="ball bottom (D435i IR stereo, 90 fps, base frame)")
    ax.plot(tr[mr] - w0, zp[mr], color=C_ARM, lw=1.6, label="face center (joint encoders → forward kinematics)")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("height z (m, above the table)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9, loc="upper right")
    n_hit = 0
    zz = zb[mm]
    for i in range(1, len(zz) - 1):
        if zz[i] < zz[i - 1] and zz[i] <= zz[i + 1] and zz[i] < np.nanmin(zz) + 0.05:
            n_hit += 1
    ax.set_title(f"Bouncing, real robot (2026-12-07, policy v10): 12 s clip, about {n_hit} hits", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "bounce_real.png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    print(f"[bounce_real] window {w0 - t0:.1f}–{w1 - t0:.1f} s, {mm.sum()} measurements, {n_hit} local minima")


def fig_return_real(dev: Path):
    base = dev / "logs/return/return_real_run_20261207_043253_179718"
    meas = _read_csv(str(base) + "_meas.csv")
    t = np.array([float(r["t_meas"]) for r in meas])
    P = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in meas])
    acc = np.array([r["accepted"] == "1" for r in meas])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw=dict(width_ratios=[1.35, 1]))
    # split into single balls by time gaps
    cut = np.r_[0, np.where(np.diff(t) > 0.3)[0] + 1, len(t)]
    cmap = plt.get_cmap("tab10")
    k = 0
    for i0, i1 in zip(cut[:-1], cut[1:]):
        s = slice(i0, i1)
        if acc[s].sum() < 5:
            continue
        a1.plot(P[s][acc[s], 0], P[s][acc[s], 2], ".-", color=cmap(k % 10), ms=4, lw=0.8)
        a2.plot(-P[s][acc[s], 1], P[s][acc[s], 0], ".-", color=cmap(k % 10), ms=4, lw=0.8)
        k += 1
    a1.plot(P[~acc, 0], P[~acc, 2], "x", color="#999", ms=5, label=f"measurements rejected by the filter ({(~acc).mean() * 100:.0f} %, mostly stereo mismatches)")
    a2.plot(-P[~acc, 1], P[~acc, 0], "x", color="#999", ms=5)
    a1.add_patch(Rectangle((HIT_ZONE["r"][0], HIT_ZONE["z"][0]), HIT_ZONE["r"][1] - HIT_ZONE["r"][0],
                           HIT_ZONE["z"][1] - HIT_ZONE["z"][0], color=C_ZONE, alpha=0.3, label="hit zone (paddle-center height band)"))
    a1.plot(0.45, 0.35, "s", color=C_PAD, ms=10, label="paddle ready position")
    a1.set_xlabel("x (m, toward the player)")
    a1.set_ylabel("z (m, above the table)")
    a1.set_xlim(0.2, 1.4)
    a1.set_aspect("equal")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=9, loc="upper left")
    a1.set_title(f"Rally, first real balls (2026-12-07): {k} ball tracks (mostly incoming, side view)", fontsize=12)
    a2.add_patch(Polygon(np.stack([-ring_sector(HIT_ZONE, 0)[:, 1], ring_sector(HIT_ZONE, 0)[:, 0]], 1),
                         closed=True, color=C_ZONE, alpha=0.3))
    a2.plot(-0.10, 0.45, "s", color=C_PAD, ms=10)
    a2.set_xlabel("y (m, left ← → right)")
    a2.set_ylabel("x (m, toward the player)")
    a2.set_xticks(np.arange(-0.6, 0.7, 0.2))
    a2.set_xticklabels([f"{-v:.1f}" for v in np.arange(-0.6, 0.7, 0.2)])
    a2.set_aspect("equal")
    a2.grid(alpha=0.3)
    a2.set_title("top view", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUT / "return_real.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def make_gifs(dev: Path):
    import imageio.v3 as iio
    from PIL import Image

    jobs = [  # (source video, output, start s, length s, width px, fps)
        ("docs/media/bounce_v4_mujoco.mp4", "demo_bounce_mujoco.gif", 0.0, 6.0, 560, 15),
        ("docs/media/bounce_v4_isaaclab3_rtx.mp4", "demo_bounce_isaac.gif", 0.0, 5.0, 520, 15),
        ("docs/media/return_lob_v3_final.mp4", "demo_return_mujoco.gif", 0.0, 9.0, 720, 12),
    ]
    for src, dst, t0, dur, width, fps in jobs:
        path = dev / src
        meta = iio.immeta(path)
        step = max(1, int(round(meta["fps"] / fps)))
        frames = []
        for i, fr in enumerate(iio.imiter(path)):
            tt = i / meta["fps"]
            if tt < t0 or i % step:
                continue
            if tt > t0 + dur:
                break
            im = Image.fromarray(fr)
            h = int(im.height * width / im.width)
            frames.append(im.resize((width, h), Image.LANCZOS).convert("P", palette=Image.ADAPTIVE, colors=128))
        frames[0].save(OUT / dst, save_all=True, append_images=frames[1:], duration=int(1000 / fps), loop=0,
                       optimize=True)
        print(f"[gif] {dst}: {len(frames)} frames, {(OUT / dst).stat().st_size / 1e6:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", type=Path, default=None, help="dev directory (with logs/ and docs/media/)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    fig_layout()
    fig_stereo()
    if a.dev:
        fig_balance_real(a.dev)
        fig_bounce_real(a.dev)
        fig_return_real(a.dev)
        make_gifs(a.dev)
    print("output:", OUT)


if __name__ == "__main__":
    main()
