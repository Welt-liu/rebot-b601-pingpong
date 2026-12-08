"""Preview of the printed paddle on the two TPU soft-gripper bases: two 3D views and three sections
(writes hardware/out/paddle_preview.png). Needs cadquery and trimesh, like make_tools.py:

    python hardware/render_preview.py [out.png]
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import cadquery as cq  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import trimesh  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Poly3DCollection  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_tools as mt  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Noto Sans", "DejaVu Sans"]  # first one found

OUT_PNG = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "out" / "paddle_preview.png"
TMP = Path(tempfile.mkdtemp())

pad = mt.paddle()
holders = mt.official_holders()
hw = list(mt.mount_fasteners().values())
screws = hw[0]
for s in hw[1:]:
    screws = screws.fuse(s)


def mesh(shape, tag, tol=0.08):
    p = TMP / f"_r_{tag}.stl"
    cq.exporters.export(cq.Workplane("XY").add(shape), str(p), tolerance=tol, angularTolerance=0.2)
    return trimesh.load(p)


parts = [("TPU base (left)", mesh(holders["holder_left"], "hl"), "#9aa3ad"),
         ("TPU base (right)", mesh(holders["holder_right"], "hr"), "#b7bec6"),
         ("paddle_tcp, one-piece paddle", mesh(pad, "p"), "#3f7fd0"),
         ("4 × M2.5×12 + nut + washer", mesh(screws, "s", 0.03), "#d23a3a")]
LIGHT = np.array([0.3, -0.5, 0.8]) / np.linalg.norm([0.3, -0.5, 0.8])


def view3d(rect, elev, azim, light, title, legend=False, alpha_blade=0.6):
    ax = fig.add_axes(rect, projection="3d")
    for label, m, c in parts:
        a = alpha_blade if "paddle" in label else 1.0
        shade = 0.5 + 0.5 * np.clip(m.face_normals @ light, 0, 1)
        rgb = np.array(matplotlib.colors.to_rgb(c))
        pc = Poly3DCollection(m.triangles, edgecolor="none")
        pc.set_facecolor(np.c_[np.clip(rgb[None] * shade[:, None], 0, 1), np.full(len(shade), a)])
        ax.add_collection3d(pc)
        ax.plot([], [], [], color=c, lw=8, label=label)
    ax.set_xlim(-5, 195); ax.set_ylim(-80, 80); ax.set_zlim(-40, 40)
    ax.set_box_aspect((200, 160, 80), zoom=1.3); ax.view_init(elev, azim); ax.set_axis_off()
    if legend:
        ax.legend(loc="upper left", fontsize=10.5, frameon=False, bbox_to_anchor=(0.02, 1.02))
    fig.text(rect[0] + 0.03, rect[1] + 0.02, title, fontsize=12.5)


def section(rect, plane_o, plane_n, proj, title, xlim, ylim, xlabel, ylabel):
    axs = fig.add_axes(rect)
    for label, m, c in parts:
        for s in trimesh.intersections.mesh_plane(m, plane_n, plane_o):
            axs.plot(s[:, proj[0]], s[:, proj[1]], color=c, lw=1.5)
    axs.set_aspect("equal"); axs.set_xlim(*xlim); axs.set_ylim(*ylim); axs.grid(alpha=0.25)
    axs.set_title(title, fontsize=12); axs.set_xlabel(xlabel); axs.set_ylabel(ylabel)
    return axs


fig = plt.figure(figsize=(18, 11))
view3d([0.0, 0.50, 0.40, 0.45], 28, -125, LIGHT, "From above: face up", legend=True)
view3d([0.36, 0.50, 0.36, 0.45], -32, -140, np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, 0.8]),
       "From below: mounting end → solid root → 3 ribs to the face center", alpha_blade=1.0)
section([0.73, 0.55, 0.25, 0.36], [60, 0, 0], [1, 0, 0], (1, 2), "Section X = 60: solid root 28.5 × 34.6",
        (-22, 22), (-20, 24), "Y (mm)", "Z (mm)")
a = section([0.04, 0.05, 0.56, 0.42], [0, 0, 0], [0, 1, 0], (0, 2),
            "Section Y = 0: the mounting end (between the base flanges) and the face are one part, ribs run to the face center",
            (-5, 125), (-22, 28), "X (mm, forward from the bases' rear plane)", "Z (mm)")
a.text(2, -21, "← printed face down, this part is about 6 mm off the bed and needs support", fontsize=10, color="#444")
a = section([0.64, 0.05, 0.32, 0.40], [mt.HOLE_X, 0, 0], [1, 0, 0], (1, 2),
            f"Section X = {mt.HOLE_X}: coaxial with the four TPU base holes, spacing {2 * mt.HOLE_Y:.2f}",
            (-24, 24), (-22, 22), "Y (mm)", "Z (mm)")
for y in (-mt.HOLE_Y, mt.HOLE_Y):
    a.axvline(y, color="#d23a3a", ls="--", lw=0.8)
fig.suptitle("One-piece paddle ↔ official TPU soft-gripper base (four-hole mount)", fontsize=18)
fig.savefig(OUT_PNG, dpi=105)
print("saved", OUT_PNG)
