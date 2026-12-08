#!/usr/bin/env python3
"""Printed mass, center of mass and inertia of the paddle, from the real Bambu Studio toolpaths.

    python3 hardware/print_props.py                      # A1 0.4 + Bambu PLA Basic, 4 walls, 5/5 shells, 30% infill
    python3 hardware/print_props.py --walls 2 --infill 15 --bottom 3     # the A1 "0.20mm Standard" defaults

Needs only numpy and the Bambu Studio AppImage (found in ~/.local/opt/bambu-studio/ or $BAMBU_STUDIO).
Run hardware/make_tools.py first (it writes paddle_tcp.stl in print orientation + the print transform).

How: the presets the user has selected in Bambu Studio (system profiles, `inherits` resolved) are sliced with the
CLI. The part is sliced WITHOUT supports (they are torn off, so they are not part of the paddle); every extrusion
move of the G-code is a line mass (filament length x filament cross-section x filament density), which gives the
real mass distribution (dense walls/skins, sparse infill). Toolpaths are mapped back to the assembly frame, the
4 x M2.5 mounting hardware is added, and the result is written in the gripper_end and paddle frames, ready for
tools/make_urdf.py (-> URDF -> Isaac Lab). A second slice WITH tree supports is exported as a ready-to-print 3mf.

Output: hardware/out/paddle_print_props.json, hardware/out/paddle_tcp_A1_PLA.3mf
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
BBL = Path.home() / ".config/BambuStudio/system/BBL"
STEEL = 7.85e-3  # g/mm3

# 4 x (ISO 4762 M2.5x12 + ISO 4032 M2.5 nut + ISO 7089 M2.5 washer), as in make_tools.mount_fasteners():
# holes at X 9.5, Y +-3.36, wing outer faces Z +-17.25 (assembly frame, mm). Catalog masses (g).
HOLE_X, HOLE_Y, WING_Z = 9.5, 3.36, 17.25
HW_PARTS = [  # (name, mass g, radius mm, z0, z1) for the upper side; the lower side is mirrored in Z
    ("washer", 0.055, 2.5, WING_Z, WING_Z + 0.5),
    ("head", 0.30, 2.25, WING_Z + 0.5, WING_Z + 3.0),
    ("shank", 0.38, 1.25, WING_Z + 0.5 - 12.0, WING_Z + 0.5),
    ("nut", 0.26, 2.6, 8.3, 10.3),
]


# ---------------------------------------------------------------------------------------------------- slicing
def bambu_exe() -> str:
    exe = os.environ.get("BAMBU_STUDIO") or next(iter(sorted(glob.glob(str(Path.home() / ".local/opt/bambu-studio/*.AppImage")))), None)
    if not exe:
        raise SystemExit("Bambu Studio not found: set BAMBU_STUDIO=/path/to/BambuStudio.AppImage")
    return exe


def preset(kind: str, name: str) -> dict:
    for p in (BBL / kind).glob("*.json"):
        d = json.loads(p.read_text())
        if d.get("name") == name:
            if d.get("inherits"):
                base = preset(kind, d["inherits"])
                base.update({k: v for k, v in d.items() if k != "inherits"})
                d = base
            d.pop("inherits", None)
            d["from"] = "system"
            return d
    raise SystemExit(f"{kind} preset {name!r} not found in {BBL}")


def selected_presets() -> tuple[str, str, str]:
    conf = Path.home() / ".config/BambuStudio/BambuStudio.conf"
    try:
        p = json.loads(conf.read_text())["presets"]
        return p["machine"], p["process"], p["filaments"][0]
    except Exception:
        return "Bambu Lab A1 0.4 nozzle", "0.20mm Standard @BBL A1", "Bambu PLA Basic @BBL A1"


def bed_center(machine: dict) -> np.ndarray:
    pts = np.array([[float(c) for c in p.split("x")] for p in machine["printable_area"]])
    return (pts.min(0) + pts.max(0)) / 2


def place_stl(stl: Path, dst: Path, machine: dict) -> np.ndarray:
    """Copy of the STL moved to the bed center (zmin = 0), so the slicer needs no arranging: G-code = STL + offset."""
    data = bytearray(stl.read_bytes())
    if data[:5] == b"solid" and b"facet" in data[:400]:
        raise SystemExit("ASCII STL: export a binary STL")
    n = int.from_bytes(data[80:84], "little")
    dt_ = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec = np.frombuffer(bytes(data), dtype=dt_, count=n, offset=84).copy()
    v = rec["v"].reshape(-1, 3)
    lo, hi = v.min(0), v.max(0)
    off = np.r_[bed_center(machine) - (lo[:2] + hi[:2]) / 2, -lo[2]].astype(np.float32)
    rec["v"] += off
    dst.write_bytes(bytes(data[:84]) + rec.tobytes())
    return off.astype(float)


def slice_stl(stl: Path, machine: dict, process: dict, filament: dict, work: Path, tag: str, export_3mf: Path | None = None):
    """Returns (G-code path, offset added to the STL coordinates)."""
    d = work / tag
    d.mkdir(parents=True, exist_ok=True)
    placed = d / stl.name
    off = place_stl(stl, placed, machine)
    files = {}
    for k, v in (("machine", machine), ("process", process), ("filament", filament)):
        files[k] = d / f"{k}.json"
        files[k].write_text(json.dumps(v))
    cmd = [bambu_exe(), "--arrange", "0", "--orient", "0", "--slice", "0",
           "--load-settings", f"{files['machine']};{files['process']}", "--load-filaments", str(files["filament"]),
           "--outputdir", str(d)]
    if export_3mf:
        cmd += ["--export-3mf", export_3mf.name]
    r = subprocess.run(cmd + [str(placed)], capture_output=True, text=True, timeout=900)
    gcode = d / "plate_1.gcode"
    if r.returncode != 0 or not gcode.exists():
        raise SystemExit(f"slicing failed ({r.returncode}):\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}")
    if export_3mf:
        shutil.move(str(d / export_3mf.name), str(export_3mf))
    return gcode, off


# ---------------------------------------------------------------------------------------------------- G-code
def gcode_mass(gcode: Path, filament_d: float, density: float):
    """Line masses of all object extrusions: returns (mass g, first moment g*mm, second moment g*mm2, bbox, header)."""
    area = np.pi * filament_d ** 2 / 4
    skip = {"Custom", "Support", "Support interface", "Support transition", "Prime tower", "Wipe tower", "Skirt", "Brim"}
    a, b, e = [], [], []
    x = y = z = 0.0
    zc = None
    in_obj = False
    feature = ""
    header = {}
    num = re.compile(r"([XYZEIJ])(-?\d*\.?\d+)")
    for line in gcode.read_text().splitlines():
        if line.startswith(";"):
            if line.startswith("; MACHINE_START_GCODE_END"):
                in_obj = True
            elif line.startswith("; MACHINE_END_GCODE_START"):
                in_obj = False
            elif line.startswith("; FEATURE:"):
                feature = line.split(":", 1)[1].strip()
            elif line.startswith("; Z_HEIGHT:"):
                z_top = float(line.split(":")[1])
            elif line.startswith("; LAYER_HEIGHT:"):
                zc = z_top - float(line.split(":")[1]) / 2  # centre of the deposited layer
            m = re.match(r"; (total filament weight \[g\]|total filament length \[mm\]|model printing time|total estimated time) ?: ?(.*)", line)
            if m:
                header[m.group(1)] = m.group(2).strip()
            continue
        cmd = line.split(";", 1)[0].strip()
        if not cmd or cmd[0] != "G":
            continue
        g = cmd.split()[0]
        if g not in ("G0", "G1", "G2", "G3"):
            continue
        v = {k: float(val) for k, val in num.findall(cmd)}
        nx, ny = v.get("X", x), v.get("Y", y)
        z = v.get("Z", z)
        de = v.get("E", 0.0)
        if in_obj and de > 0 and (nx != x or ny != y) and feature not in skip and zc is not None:
            if g in ("G2", "G3"):  # arc: split into short chords, E shared by length
                cx, cy = x + v.get("I", 0.0), y + v.get("J", 0.0)
                a0, a1 = np.arctan2(y - cy, x - cx), np.arctan2(ny - cy, nx - cx)
                if g == "G3" and a1 <= a0:
                    a1 += 2 * np.pi
                if g == "G2" and a1 >= a0:
                    a1 -= 2 * np.pi
                r = np.hypot(x - cx, y - cy)
                n = max(2, int(abs(a1 - a0) * r / 0.5) + 1)
                t = np.linspace(a0, a1, n + 1)
                pts = np.c_[cx + r * np.cos(t), cy + r * np.sin(t)]
                for i in range(n):
                    a.append((*pts[i], zc)); b.append((*pts[i + 1], zc)); e.append(de / n)
            else:
                a.append((x, y, zc)); b.append((nx, ny, zc)); e.append(de)
        x, y = nx, ny
    a, b, e = np.array(a), np.array(b), np.array(e)
    m = e * area * density * 1e-3  # g  (density g/cm3)
    c = (a + b) / 2
    d = b - a
    first = (m[:, None] * c).sum(0)
    second = np.einsum("i,ij,ik->jk", m, c, c) + np.einsum("i,ij,ik->jk", m / 12, d, d)  # uniform rods
    bbox = np.array([np.minimum(a, b).min(0), np.maximum(a, b).max(0)])
    return m.sum(), first, second, bbox, header


def inertia_about_com(mass, first, second):
    com = first / mass
    s = second - mass * np.outer(com, com)  # second moment about the COM
    return com, np.trace(s) * np.eye(3) - s


# ---------------------------------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stl", type=Path, default=OUT / "paddle_tcp.stl")
    ap.add_argument("--walls", type=int, default=4)
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--bottom", type=int, default=5)
    ap.add_argument("--infill", type=int, default=30, help="sparse infill density, %%")
    ap.add_argument("--pattern", default=None, help="sparse infill pattern (default: the preset's)")
    ap.add_argument("--machine", default=None)
    ap.add_argument("--process", default=None)
    ap.add_argument("--filament", default=None)
    ap.add_argument("--out", type=Path, default=OUT / "paddle_print_props.json")
    ap.add_argument("--no-3mf", action="store_true", help="skip the ready-to-print slice with supports")
    args = ap.parse_args()

    sel = selected_presets()
    names = (args.machine or sel[0], args.process or sel[1], args.filament or sel[2])
    machine, process, filament = preset("machine", names[0]), preset("process", names[1]), preset("filament", names[2])
    over = {"wall_loops": str(args.walls), "top_shell_layers": str(args.top), "bottom_shell_layers": str(args.bottom),
            "sparse_infill_density": f"{args.infill}%"}
    if args.pattern:
        over["sparse_infill_pattern"] = args.pattern
    process.update(over)
    rho = float(filament["filament_density"][0])
    fil_d = float(filament["filament_diameter"][0])

    tool = json.loads((OUT / "tool_props.json").read_text())
    tr = tool["paddle_print_transform"]
    assert tr["rot_axis"] == [1, 0, 0] and abs(tr["rot_deg"] - 180) < 1e-9, tr  # face-down print pose
    shift = np.array(tr["shift_mm"])
    stl_bbox = stl_bounds(args.stl)

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        part_proc = dict(process, enable_support="0", brim_type="no_brim", enable_arc_fitting="0", name="paddle_part_only")
        gcode, bed = slice_stl(args.stl, machine, part_proc, filament, work, "part")
        mass, first, second, bbox, header = gcode_mass(gcode, fil_d, rho)
        support_g, print_time, threemf = None, None, None
        if not args.no_3mf:
            threemf = OUT / "paddle_tcp_A1_PLA.3mf"
            sup_proc = dict(process, enable_support="1", name=f"paddle {args.walls}w {args.top}/{args.bottom} {args.infill}% + tree supports")
            g2, _ = slice_stl(args.stl, machine, sup_proc, filament, work, "supports", export_3mf=threemf)
            _, _, _, _, h2 = gcode_mass(g2, fil_d, rho)
            support_g = float(h2["total filament weight [g]"]) - float(header["total filament weight [g]"])
            print_time = h2.get("model printing time", "").split("total estimated time:")[-1].strip() or None

    # toolpaths -> print STL frame (G-code = STL + bed) -> assembly frame. Check that the slicer did not move it.
    size_dev = np.abs(np.r_[bbox[0, :2] - (stl_bbox[0, :2] + bed[:2]), (stl_bbox[1, :2] + bed[:2]) - bbox[1, :2]]).max()
    assert size_dev < 1.0, f"toolpaths do not sit on the placed STL (moved/rotated by the slicer?): {size_dev:.2f} mm"
    R = np.diag([1.0, -1.0, -1.0])  # 180 deg about X (print = R a + shift  =>  a = R (print - shift))
    off = -bed - shift  # print-frame point p_g (gcode) -> a = R (p_g + off)
    first_p = first + mass * off
    second_p = second + np.outer(first, off) + np.outer(off, first) + mass * np.outer(off, off)
    first_a, second_a = R @ first_p, R @ second_p @ R.T
    com_part, I_part = inertia_about_com(mass, first_a, second_a)

    # hardware (line masses along Z at the four holes)
    hm, hf, hs = 0.0, np.zeros(3), np.zeros((3, 3))
    for y in (-HOLE_Y, HOLE_Y):
        for side in (1, -1):
            for _, m, r, z0, z1 in HW_PARTS:
                c = np.array([HOLE_X, y, side * (z0 + z1) / 2])
                L = z1 - z0
                s_local = np.diag([m * r * r / 4, m * r * r / 4, m * L * L / 12])  # second moments of a solid cylinder
                hm += m; hf += m * c; hs += m * np.outer(c, c) + s_local
    com_hw, I_hw = inertia_about_com(hm, hf, hs)

    tot_m = mass + hm
    com_tot, I_tot = inertia_about_com(tot_m, first_a + hf, second_a + hs)
    rear = tool.get("rear_in_gripper_end_mm", -64.809)
    face = np.array(tool["frames_gripper_end_m"]["paddle_face_center"])
    to_ge = lambda p: ((np.asarray(p) + np.array([rear, 0, 0])) * 1e-3).tolist()  # noqa: E731  mm assembly -> m gripper_end
    kgm2 = lambda I: (np.asarray(I) * 1e-9).round(12).tolist()  # noqa: E731  g*mm2 -> kg*m2
    w, V = np.linalg.eigh(I_tot)

    res = {
        "generated": dt.datetime.now().isoformat(timespec="seconds"),
        "what": "one-piece printed paddle (hardware/out/paddle_tcp.stl) + 4 x M2.5x12/nut/washer on the TCP bases",
        "slicer": {"bambu_studio": Path(bambu_exe()).name, "machine": names[0], "process": names[1], "filament": names[2],
                   "overrides": over, "filament_density_g_cm3": rho, "filament_flow_ratio": filament.get("filament_flow_ratio", ["?"])[0],
                   "slicer_reported_part_weight_g": float(header["total filament weight [g]"]),
                   "support_weight_g": None if support_g is None else round(support_g, 2),
                   "print_time_with_supports": print_time,
                   "ready_to_print_3mf": None if threemf is None else str(threemf.relative_to(HERE.parent))},
        "printed_part": {"mass_kg": mass * 1e-3, "com_gripper_end_m": to_ge(com_part), "inertia_com_kgm2": kgm2(I_part)},
        "hardware": {"mass_kg": hm * 1e-3, "com_gripper_end_m": to_ge(com_hw), "inertia_com_kgm2": kgm2(I_hw)},
        "paddle_link": {
            "note": "use this in the URDF / Isaac: axes = gripper_end axes = paddle frame axes (x tool axis, z face normal)",
            "mass_kg": tot_m * 1e-3,
            "com_gripper_end_m": to_ge(com_tot),
            "com_paddle_frame_m": (np.array(to_ge(com_tot)) - face).tolist(),
            "inertia_com_kgm2": kgm2(I_tot),
            "principal_moments_kgm2": (w * 1e-9).round(12).tolist(),
            "principal_axes_columns": V.round(6).tolist(),
        },
        "frames": {"paddle_frame_origin_in_gripper_end_m": face.tolist(), "paddle_frame_axes": "same as gripper_end"},
        "check": {"toolpath_mass_vs_slicer_g": [round(mass, 2), float(header["total filament weight [g]"])],
                  "bed_offset_mm": bed.round(3).tolist(), "toolpath_inset_from_stl_outline_max_mm": round(float(size_dev), 3)},
    }
    args.out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("slicer", "paddle_link", "check")}, indent=1))
    print(f"wrote {args.out}")


def stl_bounds(path: Path) -> np.ndarray:
    """Bounding box of a binary or ASCII STL (numpy only)."""
    data = path.read_bytes()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        v = np.array(re.findall(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)", data), dtype=float)
    else:
        n = int.from_bytes(data[80:84], "little")
        rec = np.frombuffer(data, dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), count=n, offset=84)
        v = rec["v"].reshape(-1, 3).astype(float)
    return np.array([v.min(0), v.max(0)])


if __name__ == "__main__":
    main()
