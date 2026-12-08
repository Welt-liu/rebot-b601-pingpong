#!/usr/bin/env python3
"""Thin black sheet to stick on the paddle's playing face (so the ball's shadow / reflected orange light on the face
is dark and a simple colour threshold finds only the ball).

The paddle face is a Ø150 disc (hardware/make_tools.py: BLADE_R = 75). The sheet is a plain disc, 0.5 mm smaller in
radius (Ø149: no overhang if it is placed a little off centre), 0.8 mm thick (4 layers of 0.2 mm):

    python3 hardware/make_face_sheet.py            # -> hardware/out/face_sheet_D149_T0.8.stl
    python3 hardware/make_face_sheet.py --diameter 149 --thickness 1.0

Print: black MATTE PLA, flat on a TEXTURED PEI plate (that side becomes the matte playing surface, facing up after
sticking), 0.2 mm layers, 100 % infill (it is only 4 layers anyway), no supports, brim off. Stick the top side (the
last layer) onto the paddle face with thin double-sided tape covering the whole disc (or spray adhesive): air gaps /
thick foam tape would make the face springy and change the bounce.
It raises the face by its thickness: pass --face-layer-mm 0.8 to real/calibrate_cams.py (ball centre = face + 20 mm
+ 0.8 mm along the normal).
"""

from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "out"


def disc_mesh(r: float, t: float, n: int = 360):
    """Closed triangle mesh of a disc (z 0..t), outward normals."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.c_[r * np.cos(a), r * np.sin(a)]
    tris = []
    for z, up in ((0.0, False), (t, True)):
        c = np.array([0.0, 0.0, z])
        for i in range(n):
            p, q = np.r_[ring[i], z], np.r_[ring[(i + 1) % n], z]
            tris.append((c, p, q) if up else (c, q, p))
    for i in range(n):
        p0, p1 = np.r_[ring[i], 0.0], np.r_[ring[(i + 1) % n], 0.0]
        q0, q1 = np.r_[ring[i], t], np.r_[ring[(i + 1) % n], t]
        tris += [(p0, p1, q1), (p0, q1, q0)]
    return np.array(tris)


def write_stl(path: Path, tris: np.ndarray, name: str):
    with open(path, "wb") as f:
        f.write(name.encode()[:80].ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for t in tris:
            nrm = np.cross(t[1] - t[0], t[2] - t[0])
            nrm = nrm / (np.linalg.norm(nrm) or 1.0)
            f.write(struct.pack("<12fH", *nrm, *t[0], *t[1], *t[2], 0))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diameter", type=float, default=149.0, help="mm (paddle face is 150)")
    ap.add_argument("--thickness", type=float, default=0.8, help="mm")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    tris = disc_mesh(a.diameter / 2, a.thickness)
    path = OUT / f"face_sheet_D{a.diameter:g}_T{a.thickness:g}.stl"
    write_stl(path, tris, f"paddle face sheet D{a.diameter:g} T{a.thickness:g} mm")
    # check: closed (every edge used twice), volume
    v = tris.reshape(-1, 3)
    vol = np.sum(np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2]))) / 6.0
    print(f"{path}: {len(tris)} triangles, volume {vol / 1000:.2f} cm^3 "
          f"(PLA 1.24 g/cm^3 -> {1.24 * vol / 1000:.1f} g), bbox {np.ptp(v, axis=0).round(2)} mm")


if __name__ == "__main__":
    main()
