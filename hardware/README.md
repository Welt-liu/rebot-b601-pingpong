# 3D print files: paddle, calibration probe, TCP bases

**English** | [中文](README_zh.md)

All parts mount between the two official soft gripper bases of the B601-RS gripper (TCP bases, Soft_Gripper_Mount), without taking the gripper off. The interface is the same as the official XYZ axis end tool: the four holes of the bases next to the center gap, with 4 × M2.5×12 screws + nuts + washers.

![Paddle assembly](out/paddle_preview.png)

## Files

| File (`out/`) | Use | Print orientation | Suggested settings | Required |
|---|---|---|---|---|
| `paddle_tcp.stl` / `.step` | One-piece paddle, 183.9 × 150 × 35 mm, Ø150 ribbed face + solid root + 3 diagonal ribs | Face down, flat; tree supports under the mounting end (overhang about 6 mm) and the nut windows (allowed to rest on the model) | white PLA (the balancing demo looks for a white face), 4 walls, 5 top / bottom layers, 30 % infill | Yes |
| `paddle_tcp_A1_PLA.3mf` | Ready-made slice: Bambu Lab A1, 0.4 nozzle + Bambu PLA Basic, 0.20 mm | - | Part 95.5 g + supports 2.4 g, about 2 h 13 min | |
| `fit_sample.stl` / `.step` | Just the mounting end (13.9 × 28.9 × 20 mm), print this first for a test fit | On its side | Default | Recommended |
| `face_sheet_D149_T0.8.stl` | Face sheet Ø149 × 0.8 mm (about 17 g) | Flat, no supports | Matte black PLA, textured PEI plate, 100 % infill; textured side up, stick the other side down over its whole area with thin double-sided tape (not foam tape) | Recommended |
| `ball_probe_tcp.stl` / `.step` | Calibration probe: same interface, ball cup at the end of the rod, glue a real ping-pong ball in (ball center at (85.2, 0, 0) mm in the `gripper_end` frame) | On its side, needs supports | Default | Optional |
| `soft_gripper_base_DM.stl` / `.step` | Replacement TCP base (DM version of the official Soft_Gripper_Mount, with triangular ribs on the sides) | Wings flat on the bed, supports under the upper wing (layer lines parallel to the wings, strongest in bending) | PETG / ABS / ASA, not TPU; ≥ 6 walls or 100 % infill | When a base breaks |
| `paddle_fwd.stl` / `.step` | Alternative: paddle with the face turned 90° (facing forward), for a rally with flat shots | - | - | Not needed for now |
| `paddle_print_props.json` | Mass / center of mass / inertia of the printed paddle (integrated from the sliced G-code) | | | |
| `tool_props.json` | Solid mass and frame transforms of each part | | | |

`vendor/Soft_Gripper_Mount.step` is the soft gripper base model from Seeed's official reBot Arm repo (a third-party file under the original repo's license). `make_tools.py` uses it for interference checks and to generate the replacement part.

`calibration/charuco_A4.pdf` is the intrinsics board for the top camera (7×5, DICT_4X4_50, A4). Print it at actual size / 100 %; the scale bar at the bottom should then measure exactly 100 mm.

## Fasteners

4 × M2.5×12 socket head cap screws, 4 × M2.5 hex nuts, 4 × M2.5 flat washers. The same set the XYZ tool uses.

## Mounting steps

1. Both TCP bases have to be mounted. If a base is broken, print a replacement from `soft_gripper_base_DM.stl` (PETG). Better to replace both with new prints so left and right match.
2. Park the arm in a supported pose and check that the gripper is closed (the two bases touch, zero gap). If the XYZ tool is mounted, remove its 4 screws first.
3. Put the 4 M2.5 nuts into the nut slots through the windows on the side of the paddle's mounting end.
4. Push the paddle in from the front of the tool along −X, between the upper and lower wings of the two bases. The two upper screws go in from above, the two lower ones from below, each with a washer; tighten them lightly, alternating. After removing the supports, check the four bearing bosses (the nominal clearance to the wings is only 0.1 mm). If there are burrs, sand them lightly. Don't rely on the screws to press the wings flat.
5. **Once the paddle is mounted, joint 7 (the gripper motor) must not move again.** The mounting block joins the two bases into one piece, and the rack and pinion move the two sliders in opposite directions, so the gripper is mechanically locked. **Do not send open, close, home or set-zero commands to joint 7 any more**, or the motor pushes against the mounting block and all the force goes into the base wings. The real-robot programs in this repo use `real/config/rebotarm_rs_arm_only.yaml` (the gripper group removed) and don't connect to joint 7 at all.
6. (Optional) Stick on the black face sheet. The face is then 0.8 mm higher, so add `--face-layer-mm 0.8` for the extrinsic calibration.
7. Check the orientation: `python real/goto_pose.py --backend real --target bounce`. The face should be level and facing up, about 0.44 m in front of the base and about 0.36 m high.
8. Weigh it (paddle + 4 sets of fasteners + face sheet) and put the measured mass into the training URDF. The mass distribution still comes from the slicer, only scaled to the scale reading:
   ```bash
   python3 tools/make_urdf.py --task bounce --paddle-mass 0.116
   ```
   For the rally, also run `--task return` with the same mass, then `--task return_v4`.

## Frames and mass

- Paddle frame: origin at the center of the face, axes the same as the URDF's `gripper_end` (+x forward along the tool axis, +z the face normal). The origin is at (50.2, 0, 20.5) mm in the `gripper_end` frame.
- Mass (`paddle_print_props.json`, with the settings in the table above): printed part 95.46 g + fasteners 3.98 g = 99.4 g. Center of mass at (−25.7, 0, −8.4) mm in the paddle frame. About 116 g with the black face sheet. Training randomizes the paddle mass by ±15 %.
- With the A1 default settings (2 walls, 15 % infill) it comes out at 74 g, lighter but also weaker. Not recommended: the impacts of bouncing and the rally all load the root.
- After changing the print settings, recompute: `python3 hardware/print_props.py --walls 4 --infill 30` (needs the Bambu Studio command line).

## Regenerating

```bash
pip install cadquery trimesh
python hardware/make_tools.py          # paddle, probe, fit sample, replacement base → out/, also generates assets/b601_rs/meshes/tools/
python hardware/make_tools.py --fwd    # only the forward-facing alternative paddle
python hardware/make_face_sheet.py     # black face sheet
```

Generation checks automatically that each part is a single solid, that the STL is watertight, and that there is no interference with the two bases and the 4 sets of fasteners (result 0 mm³).

## Known issues

- In an early real-robot rally test, the arm snapped to a corner of the joint window, J4 lagged its command by about 99°, and the printed TCP base broke. The policy and the deployment now have a rate limit, a motion zone wall and a watchdog (see [Demo 3](../docs/en/demo3_table_tennis.md)), and the bases should be printed in PETG.
- The printed face has a texture. A ball at rest gets stuck in the 0.02–0.1 mm deep texture, and the face has to tilt 2.5–6° before it rolls out. With a smooth black face sheet or a layer of tape, balancing and bouncing both behave more consistently.
- A face sheet or rubber changes the restitution (0.73–0.89 measured on the black face), so measure it again after adding one ([Demo 2](../docs/en/demo2_ball_bounce.md#restitution)).
