#!/usr/bin/env python3
"""Ping-pong tools that mount on the TCP bases of the B601-RS gripper (the two official soft-gripper bases).

    python hardware/make_tools.py          # needs: pip install cadquery trimesh
    python hardware/make_tools.py --fwd    # only the forward-facing paddle (table tennis), conda env "cad"

The gripper stays on the arm. The two official soft-gripper bases ("TCP 底座", Soft_Gripper_Mount) stay on the
slider extensions, the gripper is locked closed (gap 0), and a tool is clamped between their upper/lower wings
with 4 x M2.5x12 + washer + nut, exactly like the user's already-installed V2 XYZ one-piece tool
(~/桌面/Rebot ARM RS/12-末端XYZ坐标轴/V2_TPU底座四孔支架, build.py: fixing_end()). The mounting end below is a
faithful copy of that verified interface: block 20 x 28.2 mm, holes Ø2.8 at X 9.5 / Y +-3.36 entering from
Z = +-17.25, bearing pads, 5.3 AF captive-nut pockets, side service window.

Parts (hardware/out/):
  paddle_tcp       the paddle, ONE printed piece: the XYZ V2 mounting end (X 6.1..40) grows into a solid root block
                   (X 40..74.25, 28.5 wide, 34.6 deep) with three tapered gussets under a Ø150 ribbed blade. No screws
                   besides the 4 x M2.5 of the mount. Print face down (flat face on the bed): the blade and root need
                   nothing, the mounting end hangs 6 mm above the bed and the nut window is a cantilever, so enable
                   supports (tree, also on the model) like the XYZ one-piece.
  ball_probe_tcp   rod + cup for a REAL 40 mm ball (glue it in): camera calibration / tracker validation tool.
  fit_sample       just the mounting end (same as the XYZ project's 06 sample) to check the fit first.
  soft_gripper_base_DM   replacement for a broken TCP base: the official Soft_Gripper_Mount, DM-repo version (the one
                   physically on the user's RS arm, with the triangular side ribs; the RS-repo file is a different
                   shape). Oriented with the wings flat on the bed (layers parallel to the clamped wings = strongest
                   against the paddle's bending load; needs supports under the upper wing). Print 1 (or 2 for a
                   matching pair) in PETG/ABS/ASA, not TPU, >= 6 walls or 100% infill.

Frames. Assembly frame (mm) = the XYZ project's frame: X forward from the bases' rear plane, Y across the two
bases (gripper finger direction), Z up/down (wing direction). It is the URDF `gripper_end` frame shifted by
-64.809 mm along X (same nominal transform the XYZ project uses: xyz_tcp = gripper_end + 5.191 mm).

Outputs: hardware/out/<part>.stl/.step (print orientation, mm), assets/b601_rs/meshes/tools/<part>.stl
(gripper_end frame, m) and hardware/out/tool_props.json (masses, centers of mass, inertias, frames; SI).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cadquery as cq
import numpy as np
import trimesh
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps
from OCP.gp import gp_Trsf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "out"
ASSET_OUT = ROOT / "assets" / "b601_rs" / "meshes" / "tools"
HOLDER_STEP = HERE / "vendor" / "Soft_Gripper_Mount.step"

# ---- mounting interface: identical to the installed XYZ V2 one-piece (parameters.json there) ----------
GAP = 0.0  # closed gripper: holders touch
HH = 14.1  # block half height
HW = 10.0  # block half width
PAD_CLEARANCE = 0.1
MOUNT_HOLE_D = 2.8
NUT_AF = 5.3
HOLE_X, HOLE_Y = 9.5, 3.36 + GAP / 2
REAR_IN_GRIPPER_END_MM = -64.809  # bases' rear plane in the gripper_end frame (XYZ project, nominal CAD)
HOLDER_FRONT_X = 37.40264

# ---- paddle -------------------------------------------------------------------------------------------
BLADE_BOTTOM_Z = HH  # rib bottoms flush with the arm top
BLADE_R = 75.0  # Ø150
BLADE_START_X = 40.0  # 2.6 mm in front of the bases
SKIN_T = 2.4
RIB_H = 4.0
FACE_Z = BLADE_BOTTOM_Z + RIB_H + SKIN_T  # playing face, 20.5 mm above the tool axis
RIB_W = 2.0
RIM_W = 3.0
HUB_D = 24.0
N_RIB_BARS = 4
# Blade root (one piece with the arm): a solid block in front of the bases plus three tapered gussets under the blade,
# so bending/torsion go through a ~28.5 x 34.6 mm section instead of the thin blade.
ROOT_X0 = BLADE_START_X
ROOT_END_X = 74.25
ROOT_HALF_Y = 14.25
GUSSET_T = 4.0
GUSSET_YS = (-(ROOT_HALF_Y - 2.0), 0.0, ROOT_HALF_Y - 2.0)  # in line with the root's sides + the center rib
GUSSET_END_X = BLADE_START_X + BLADE_R - HUB_D / 2  # 103: they run into the hub
ROOT_RIB_XS = (50.0, 66.0)  # extra ribs from the root block out to the rim
ROOT_RIB_W = 3.0
BLOCK_END_X = 44.0  # probe: full-height block ends here, then lofts into the rod
LOFT_END_X = 62.0

# ---- forward-facing paddle (table-tennis returns, 2026-12-06) -----------------------------------------
# The same O150 ribbed disc, but STANDING on the tool axis with the playing face toward +X (forward along the forearm):
# at the bounce home pose it faces the player. (The face-up paddle can only face forward in folded poses 12 deg from
# the wrist limits, with a one-sided hitting window; see docs/table_tennis_plan.md.)
FWD_FACE_X = 100.0  # playing face plane (tool X), its centre on the tool axis
FWD_BACK_X = FWD_FACE_X - SKIN_T - RIB_H  # 93.6: rib bottoms (the disc's back)
FWD_FLARE_X = 66.0  # the neck (same section as the mounting end) widens from here to the disc back
FWD_FLARE_HALF = 18.0  # half size of the neck's square section where it meets the disc
FWD_GUSSET_R = 58.0  # four gussets from the neck run out to this radius on the disc back

# ---- ball probe ---------------------------------------------------------------------------------------
PROBE_ROD = 10.0
PROBE_BALL_X = 150.0  # ball center (assembly X), on the tool axis
BALL_D = 40.0
SEAT_D = 40.4
CUP_D = 24.0

DENSITY = {"PLA": 1.24e3, "PETG": 1.27e3}
MATERIAL = "PLA"


# -------------------------------------------------------------------------------------------------------
def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0).translate(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)).val()


def cylinder(r, length, origin, direction):
    return cq.Solid.makeCylinder(r, length, cq.Vector(*origin), cq.Vector(*direction))


def hex_prism(x, y, z, af, depth):
    return (cq.Workplane("XY", origin=(x, y, z)).polygon(6, af / math.cos(math.pi / 6)).extrude(depth).val()
            .rotate((x, y, 0), (x, y, 1), 30))


def fixing_end(end_x: float):
    """Copy of the verified XYZ V2 mounting end: side-open window and four captive M2.5 nuts."""
    s = box(6.1, end_x, -HW, HW, -HH, HH)
    for ysign in (-1, 1):
        for zsign in (-1, 1):
            inner = 14.55 if ysign == zsign else 14.43730542874613  # official inner wing faces
            height = inner - PAD_CLEARANCE - HH
            s = s.fuse(cylinder(2.8, height + 0.02, (HOLE_X, ysign * HOLE_Y, zsign * (HH - 0.02)), (0, 0, zsign)))
    s = s.cut(box(6.0, 17, -HW - 0.1, HW + 0.1, -8, 8))
    for y in (-HOLE_Y, HOLE_Y):
        s = s.cut(cylinder(MOUNT_HOLE_D / 2, 30, (HOLE_X, y, -15), (0, 0, 1)))
        for z in (-10.3, 7.99):
            s = s.cut(hex_prism(HOLE_X, y, z, NUT_AF, 2.31))
    return s.clean()


def official_holders():
    """The two installed soft-gripper bases, placed exactly as in the XYZ project's build.py."""
    s = cq.importers.importStep(str(HOLDER_STEP)).val()
    t = gp_Trsf()
    t.SetValues(0, 0, -1, -55.8296286016899, 1, 0, 0, 7.65254399999945, 0, -1, 0, -6.134)
    s = s.transformShape(cq.Matrix(t))
    return {"holder_left": s.translate((0, GAP / 2, 0)),
            "holder_right": s.rotate((0, 0, 0), (1, 0, 0), 180).translate((0, -GAP / 2, 0))}


def mount_fasteners():
    out = {}
    for i, y in enumerate((-HOLE_Y, HOLE_Y)):
        for side in (-1, 1):
            out[f"m{i}{side}_shaft"] = cylinder(1.25, 12, (HOLE_X, y, side * 17.75), (0, 0, -side))
            out[f"m{i}{side}_head"] = cylinder(2.25, 2.5, (HOLE_X, y, side * 17.75), (0, 0, side))
            nut = hex_prism(HOLE_X, y, 8.3 if side == 1 else -10.3, 5, 2)
            out[f"m{i}{side}_nut"] = nut.cut(cylinder(1.25, 25, (HOLE_X, y, -12.5), (0, 0, 1)))
    return out


def loft_yz(x0, rect0, x1, rect1):
    """Loft between two axis-aligned rectangles in YZ planes; rect = (y_half, z_lo, z_hi)."""
    def wire(x, r):
        yh, zl, zh = r
        pts = [(x, -yh, zl), (x, yh, zl), (x, yh, zh), (x, -yh, zh)]
        return cq.Wire.makePolygon([cq.Vector(*p) for p in pts], close=True)
    return cq.Solid.makeLoft([wire(x0, rect0), wire(x1, rect1)], True)


def paddle():
    xc = BLADE_START_X + BLADE_R
    rib_z0 = BLADE_BOTTOM_Z
    skin_z0 = rib_z0 + RIB_H
    disc = lambda r, z0, t: cq.Workplane("XY", origin=(0, 0, z0)).center(xc, 0).circle(r).extrude(t).val()  # noqa: E731
    body = disc(BLADE_R, skin_z0, SKIN_T)
    body = body.fuse(disc(BLADE_R, rib_z0, RIB_H + 0.01).cut(disc(BLADE_R - RIM_W, rib_z0 - 1, RIB_H + 2)))
    body = body.fuse(disc(HUB_D / 2, rib_z0, RIB_H + 0.01))
    for i in range(N_RIB_BARS):
        bar = (cq.Workplane("XY", origin=(0, 0, rib_z0)).center(xc, 0)
               .transformed(rotate=(0, 0, 180.0 / N_RIB_BARS * i)).rect(2 * BLADE_R - 1.0, RIB_W).extrude(RIB_H + 0.01).val())
        body = body.fuse(bar)
    # extra root ribs from the socket out to the rim
    for x in ROOT_RIB_XS:
        rib = box(x - ROOT_RIB_W / 2, x + ROOT_RIB_W / 2, -BLADE_R, BLADE_R, rib_z0, skin_z0 + 0.01)
        body = body.fuse(rib.intersect(disc(BLADE_R, rib_z0 - 1, 20)))
    # root block + gussets. Everything below the skin is clipped to the disc outline and sits on solid material, so
    # the blade and root print face down without supports; only the mounting end (X < 40) hangs over the bed.
    root = box(ROOT_X0, ROOT_END_X, -ROOT_HALF_Y, ROOT_HALF_Y, -HH, skin_z0 + 0.01)
    for y in GUSSET_YS:
        pts = [(ROOT_END_X - 0.01, skin_z0 + 0.01), (GUSSET_END_X, skin_z0 + 0.01), (GUSSET_END_X, rib_z0), (ROOT_END_X - 0.01, -HH)]
        g = cq.Workplane("XZ", origin=(0, y + GUSSET_T / 2, 0)).polyline(pts).close().extrude(GUSSET_T).val()
        root = root.fuse(g)
    body = body.fuse(root.intersect(disc(BLADE_R, -HH - 1, 40)))
    body = body.fuse(fixing_end(ROOT_X0 + 2.0))  # the verified XYZ V2 mounting end, merging into the root
    return body.clean()


def paddle_fwd():
    """Forward-facing paddle: mounting end -> square neck -> flared root -> ribbed disc (face +X), one printed piece.
    Print face down: the disc and the neck need nothing, the mounting end ends up on TOP (its holes horizontal), so
    supports only for the nut window and the screw holes, as before."""
    xs, xb = FWD_FACE_X - SKIN_T, FWD_BACK_X
    discx = lambda r, x0, t: cq.Workplane("YZ", origin=(x0, 0, 0)).circle(r).extrude(t).val()  # noqa: E731
    body = discx(BLADE_R, xs, SKIN_T)  # skin, playing face at X = FWD_FACE_X
    body = body.fuse(discx(BLADE_R, xb, RIB_H + 0.01).cut(discx(BLADE_R - RIM_W, xb - 1, RIB_H + 2)))  # rim
    body = body.fuse(discx(HUB_D / 2, xb, RIB_H + 0.01))
    for i in range(N_RIB_BARS):
        bar = (cq.Workplane("YZ", origin=(xb, 0, 0)).transformed(rotate=(0, 0, 180.0 / N_RIB_BARS * i))
               .rect(2 * BLADE_R - 1.0, RIB_W).extrude(RIB_H + 0.01).val())
        body = body.fuse(bar.intersect(discx(BLADE_R, xb - 1, RIB_H + 2)))
    neck = box(ROOT_X0, FWD_FLARE_X + 0.01, -ROOT_HALF_Y, ROOT_HALF_Y, -HH, HH)
    neck = neck.fuse(loft_yz(FWD_FLARE_X, (ROOT_HALF_Y, -HH, HH), xb + 0.01, (FWD_FLARE_HALF, -FWD_FLARE_HALF, FWD_FLARE_HALF)))
    for sgn in (-1, 1):  # gussets in the XY and XZ planes, from the neck out to FWD_GUSSET_R on the disc back
        pts = [(ROOT_X0 + 6.0, sgn * (ROOT_HALF_Y - 0.5)), (xb + 0.01, sgn * (ROOT_HALF_Y - 0.5)), (xb + 0.01, sgn * FWD_GUSSET_R)]
        neck = neck.fuse(cq.Workplane("XY", origin=(0, 0, -GUSSET_T / 2)).polyline(pts).close().extrude(GUSSET_T).val())
        pts = [(ROOT_X0 + 6.0, sgn * (HH - 0.5)), (xb + 0.01, sgn * (HH - 0.5)), (xb + 0.01, sgn * FWD_GUSSET_R)]
        neck = neck.fuse(cq.Workplane("XZ", origin=(0, GUSSET_T / 2, 0)).polyline(pts).close().extrude(GUSSET_T).val())
    body = body.fuse(neck)
    body = body.fuse(fixing_end(ROOT_X0 + 2.0))  # the verified XYZ V2 mounting end, merging into the neck
    return body.clean()


def main_fwd():
    """Only the forward-facing paddle (hardware/out/paddle_fwd.*, assets mesh, tool_props.json["paddle_fwd"])."""
    rho = DENSITY[MATERIAL]
    print("building the forward-facing paddle ...")
    pad = paddle_fwd()
    assert pad.isValid() and len(pad.Solids()) == 1, "paddle_fwd is not one valid solid"
    holders, fasteners = official_holders(), mount_fasteners()
    inter = {k: pad.intersect(v).Volume() for k, v in {**holders, **fasteners}.items()}
    assert max(inter.values()) < 1e-3, {k: v for k, v in inter.items() if v > 1e-3}
    print(f"  no overlap with the two installed bases or the 4 x M2.5 fasteners (max {max(inter.values()):.1e} mm3)")
    pr = export("paddle_fwd", pad, ((0, 1, 0), 90.0))  # face (+X) down on the bed
    s = REAR_IN_GRIPPER_END_MM
    props = json.loads((OUT / "tool_props.json").read_text())
    props["paddle_fwd"] = mass_props(pad, rho, s)
    props["paddle_fwd_print_transform"] = pr
    fr = props["frames_gripper_end_m"]
    fr["paddle_fwd_face_center"] = [(FWD_FACE_X + s) * 1e-3, 0.0, 0.0]
    fr["paddle_fwd_face_normal"] = [1.0, 0.0, 0.0]
    fr["paddle_fwd_collision_thickness"] = (SKIN_T + RIB_H) * 1e-3
    (OUT / "tool_props.json").write_text(json.dumps(props, indent=2))
    m = props["paddle_fwd"]
    print(f"  paddle_fwd volume {m['volume_cm3']:.1f} cm3, solid {MATERIAL} {m['mass_kg_solid'] * 1e3:.1f} g, "
          f"COM (gripper_end) {np.round(np.array(m['com_m']) * 1e3, 1)} mm")
    print("  face centre in gripper_end:", np.round(fr["paddle_fwd_face_center"], 4), "m, normal +x")


def ball_probe():
    c = np.array([PROBE_BALL_X, 0.0, 0.0])
    body = fixing_end(BLOCK_END_X)
    body = body.fuse(loft_yz(BLOCK_END_X - 0.01, (HW, -HH, HH), LOFT_END_X, (PROBE_ROD / 2, -PROBE_ROD / 2, PROBE_ROD / 2)))
    cup_x0 = PROBE_BALL_X - 20.0
    body = body.fuse(box(LOFT_END_X - 0.01, cup_x0 + 0.01, -PROBE_ROD / 2, PROBE_ROD / 2, -PROBE_ROD / 2, PROBE_ROD / 2))
    body = body.fuse(cylinder(CUP_D / 2, 9.0, (cup_x0, 0, 0), (1, 0, 0)))
    body = body.cut(cq.Solid.makeSphere(SEAT_D / 2, cq.Vector(*c)))
    return body.clean(), c


def mass_props(shape, density, shift_x_mm):
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape.wrapped, props)
    vol = props.Mass()
    com = props.CentreOfMass()
    I = props.MatrixOfInertia()
    inertia = np.array([[I.Value(r, k) for k in (1, 2, 3)] for r in (1, 2, 3)]) * density * 1e-15
    return {"volume_cm3": vol / 1e3, "mass_kg_solid": vol * 1e-9 * density,
            "com_m": [(com.X() + shift_x_mm) * 1e-3, com.Y() * 1e-3, com.Z() * 1e-3],
            "inertia_com_kgm2_solid": inertia.round(12).tolist()}


def export(name, shape, print_rot=None):
    OUT.mkdir(parents=True, exist_ok=True)
    ASSET_OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / f"_{name}.stl"
    cq.exporters.export(cq.Workplane("XY").add(shape.translate(cq.Vector(REAR_IN_GRIPPER_END_MM, 0, 0))), str(tmp),
                        tolerance=0.05, angularTolerance=0.15)
    m = trimesh.load(tmp)
    m.apply_scale(1e-3)
    m.export(ASSET_OUT / f"{name}.stl")
    tmp.unlink()
    s = shape
    if print_rot is not None:
        s = s.rotate(cq.Vector(0, 0, 0), cq.Vector(*print_rot[0]), print_rot[1])
    bb = s.BoundingBox()
    shift = [-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin]
    s = s.translate(cq.Vector(*shift))
    cq.exporters.export(cq.Workplane("XY").add(s), str(OUT / f"{name}.stl"), tolerance=0.02, angularTolerance=0.1)
    cq.exporters.export(cq.Workplane("XY").add(s), str(OUT / f"{name}.step"))
    bb = s.BoundingBox()
    print(f"  {name:15s} print size {bb.xlen:6.1f} x {bb.ylen:6.1f} x {bb.zlen:6.1f} mm")
    # print STL coords = R(axis, deg) * assembly coords + shift (mm); used by hardware/print_props.py
    return {"rot_axis": list(print_rot[0]) if print_rot else [1, 0, 0], "rot_deg": print_rot[1] if print_rot else 0.0,
            "shift_mm": shift}


def main():
    rho = DENSITY[MATERIAL]
    print("building ...")
    pad = paddle()  # one printed piece (also the URDF visual and the CAD mass properties)
    probe, ball_c = ball_probe()
    sample = fixing_end(20.0)
    holders = official_holders()
    fasteners = mount_fasteners()
    checks = {}
    for pname, part in (("paddle_tcp", pad), ("ball_probe_tcp", probe)):
        assert part.isValid() and len(part.Solids()) == 1, pname
        inter = {k: part.intersect(v).Volume() for k, v in {**holders, **fasteners}.items()}
        checks[pname] = max(inter.values())
        assert checks[pname] < 1e-3, (pname, {k: v for k, v in inter.items() if v > 1e-3})
    print("  no overlap with the two installed bases or the 4 x M2.5 fasteners:", {k: f"{v:.1e} mm3" for k, v in checks.items()})

    paddle_print = export("paddle_tcp", pad, ((1, 0, 0), 180.0))  # THE printed paddle: face (+Z) down on the bed
    export("ball_probe_tcp", probe, ((1, 0, 0), 90.0))  # on its side, like the XYZ part (supports needed)
    export("fit_sample", sample, ((1, 0, 0), 90.0))
    # replacement base, wings flat on the bed: in the tool frame the lower wing's outer face is z = -17.25
    base = holders["holder_left"]
    bb = base.BoundingBox()
    base_print = base.translate(cq.Vector(-(bb.xmin + bb.xmax) / 2, -(bb.ymin + bb.ymax) / 2, -bb.zmin))
    cq.exporters.export(cq.Workplane("XY").add(base_print), str(OUT / "soft_gripper_base_DM.stl"), tolerance=0.02, angularTolerance=0.1)
    cq.exporters.export(cq.Workplane("XY").add(base_print), str(OUT / "soft_gripper_base_DM.step"))
    b2 = base_print.BoundingBox()
    print(f"  {'soft_gripper_base_DM':15s} print size {b2.xlen:6.1f} x {b2.ylen:6.1f} x {b2.zlen:6.1f} mm (replacement TCP base)")
    # the two bases themselves, only as a visual mesh for the URDF / renders (not printed)
    holders_shape = holders["holder_left"].fuse(holders["holder_right"])
    tmp = OUT / "_holders.stl"
    cq.exporters.export(cq.Workplane("XY").add(holders_shape.translate(cq.Vector(REAR_IN_GRIPPER_END_MM, 0, 0))), str(tmp),
                        tolerance=0.05, angularTolerance=0.15)
    m = trimesh.load(tmp)
    m.apply_scale(1e-3)
    m.export(ASSET_OUT / "tcp_bases.stl")
    tmp.unlink()

    s = REAR_IN_GRIPPER_END_MM
    xc = BLADE_START_X + BLADE_R
    props = {
        "material": MATERIAL,
        "density_kg_m3_solid": rho,
        "note": "masses assume 100% solid plastic; printed values: hardware/print_props.py -> paddle_print_props.json",
        "mount": "two official soft-gripper bases on the closed gripper, 4 x M2.5x12 + nuts (XYZ V2 interface)",
        "paddle_tcp": mass_props(pad, rho, s),
        "paddle_print_transform": paddle_print,
        "rear_in_gripper_end_mm": REAR_IN_GRIPPER_END_MM,
        "hardware": "4 x M2.5x12 + M2.5 nut + washer (same as XYZ tool); the paddle itself is one printed piece",
        "ball_probe_tcp": mass_props(probe, rho, s),
        "frames_gripper_end_m": {
            "paddle_face_center": [(xc + s) * 1e-3, 0.0, FACE_Z * 1e-3],
            "paddle_face_normal": [0.0, 0.0, 1.0],
            "paddle_radius": BLADE_R * 1e-3,
            "paddle_collision_thickness": (SKIN_T + RIB_H) * 1e-3,
            "probe_ball_center": [(ball_c[0] + s) * 1e-3, 0.0, 0.0],
            "probe_ball_diameter": BALL_D * 1e-3,
        },
    }
    (OUT / "tool_props.json").write_text(json.dumps(props, indent=2))
    for k in ("paddle_tcp", "ball_probe_tcp"):
        print(f"  {k:15s} volume {props[k]['volume_cm3']:5.1f} cm3, solid {MATERIAL} {props[k]['mass_kg_solid'] * 1e3:5.1f} g")
    f = props["frames_gripper_end_m"]
    print("paddle face center in gripper_end:", np.round(f["paddle_face_center"], 4), "m")
    print("probe ball center  in gripper_end:", np.round(f["probe_ball_center"], 4), "m")


if __name__ == "__main__":
    import sys

    main_fwd() if "--fwd" in sys.argv else main()
