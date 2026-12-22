#!/usr/bin/env python3
"""MuJoCo version of the bounce scene, built from the SAME URDF Isaac Lab uses (spec.BOUNCE_URDF: b601_rs_bounce.urdf,
or b601_dm_bounce.urdf with REBOT_ARM=dm).

Used for sim2sim checks of bounce policies and to look at the hardware design without Isaac Sim.

    python tools/mujoco_bounce_scene.py --render logs/bounce_scene.png     # picture of arm + paddle + ball
    python tools/mujoco_bounce_scene.py --drop-test                        # ball restitution on the paddle
    python tools/mujoco_bounce_scene.py --viewer                           # interactive

Contact model: the ball uses MuJoCo's "direct" contact parameters solref = (-stiffness, -damping); the
default (timeconst, dampratio) form cannot reach e ~ 0.85 stably. --drop-test drops the ball on the PD-held
paddle and reports the effective restitution for a few BALL_DAMPING values (independent of drop height),
so you can pick the one that matches what you measured on the real paddle.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source"))
from rebot_lab import spec  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, mat_to_quat_wxyz  # noqa: E402

B = spec.BOUNCE
PHYSICS_DT = 0.0005
# Contact duration ~ pi / sqrt(stiffness): 1e6 -> ~3 ms (a real ping-pong impact is ~1 ms).
# A soft contact (3e4 -> 18 ms) lets the rising paddle keep pushing the ball and adds energy: the same policy
# then bounced the ball 0.33 m instead of 0.20 m. Keep the contact short.
BALL_STIFFNESS = 1.0e6
BALL_DAMPING = 90.0  # --drop-test: effective e ~ 0.82 = middle of spec.BOUNCE.BALL_RESTITUTION (20 -> 0.91, 40 -> 0.88, 60 -> 0.86, 90 -> 0.82)


def _add_dm_carriers(scene) -> None:
    """Show the two closed sliders between the DM wrist and the paddle's TCP bases."""
    import mujoco

    # The frozen DM URDF removes the entire finger subtrees. The RS bounce
    # URDF retains the CNC carriers in the same frame as the shared TCP bases.
    rs = spec.bounce_urdf("rs")
    wrist = scene.body("end_link")
    for side in ("left", "right"):
        mount = UrdfChain(rs, f"gripper_{side}").chain[-1]
        if mount.type != "fixed" or mount.parent != "gripper_end":
            raise ValueError(f"Unexpected RS mount for {mount.child}")
        name = f"cnc_{side}"
        mesh = spec.asset_dir("rs") / "meshes" / "visual" / f"{name}.STL"
        scene.add_mesh(name=name, file=str(mesh))
        wrist.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=name,
                       pos=mount.origin[:3, 3], quat=mat_to_quat_wxyz(mount.origin[:3, :3]),
                       rgba=[0.72, 0.76, 0.73, 1], group=1, mass=0, contype=0, conaffinity=0)


def build_model(ball_damp: float = BALL_DAMPING, with_ball: bool = True, cameras: list[dict] | None = None,
                ball_rgba=None, ball_emission: float = 0.0, urdf=None):
    """cameras: extra fixed cameras, dicts with name, pos, xyaxes (MuJoCo convention), fovy (deg)
    ball_rgba / ball_emission: ball appearance for camera tests (e.g. a white ball under IR illumination)."""
    import mujoco

    urdf = urdf or spec.BOUNCE_URDF  # the lob-rally task: spec.RETURN_URDF (same paddle, other joint window)
    text = urdf.read_text()
    urdf_dir = urdf.parent
    tag = (
        f'<mujoco><compiler meshdir="{urdf_dir}" strippath="false" fusestatic="false" '
        'discardvisual="false" balanceinertia="true" autolimits="true"/></mujoco>'
    )
    i = text.index(">", text.index("<robot")) + 1
    s = mujoco.MjSpec.from_string(text[:i] + tag + text[i:])
    s.option.timestep = PHYSICS_DT
    s.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 960

    # arm geoms: only collide with the ball / table, never with each other
    for g in s.geoms:
        g.contype, g.conaffinity = 2, 1
    if spec.ARM == "dm" and urdf == spec.BOUNCE_URDF:
        _add_dm_carriers(s)  # visual only, after the collision masks above
    wb = s.worldbody
    wb.add_light(pos=[0.5, -0.5, 2.0], dir=[-0.2, 0.2, -1.0], diffuse=[0.8, 0.8, 0.8])
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[1.5, 1.5, 0.01], rgba=[0.35, 0.4, 0.45, 1],
                contype=1, conaffinity=3)
    if with_ball:
        home = UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK).fk(B.DEFAULT_JOINT_POS)[:3, 3]
        ball = wb.add_body(name="ball", pos=[home[0], home[1], home[2] + B.SPAWN_HEIGHT + B.BALL_RADIUS])
        ball.add_freejoint()
        ball.add_geom(name="ball", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[B.BALL_RADIUS, 0, 0], mass=B.BALL_MASS,
                      rgba=list(ball_rgba) if ball_rgba is not None else [1.0, 0.5, 0.0, 1], contype=1, conaffinity=3,
                      condim=3, friction=[0.3, 0.005, 0.0001],
                      solref=[-BALL_STIFFNESS, -ball_damp], solimp=[0.95, 0.99, 0.001, 0.5, 2],
                      solmix=1e4)  # the ball's contact parameters win when mixed with paddle / table
    for n, eff in zip(spec.JOINT_NAMES, spec.EFFORT_LIMIT):
        a = s.add_actuator(name=f"{n}_motor", target=n, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.ctrlrange = [-eff, eff]
        a.ctrllimited = 1
        a.gainprm[0] = 1.0
    wb.add_camera(name="front", pos=[1.05, -0.85, 0.75], xyaxes=[0.63, 0.78, 0, -0.33, 0.27, 0.9])
    for c in cameras or []:
        wb.add_camera(name=c["name"], pos=list(c["pos"]), xyaxes=list(c["xyaxes"]), fovy=float(c["fovy"]))
    if with_ball and ball_emission > 0.0:
        mat = s.add_material(name="ball_mat", emission=float(ball_emission), rgba=list(ball_rgba or [1, 1, 1, 1]))
        for g in s.geoms:
            if g.name == "ball":
                g.material = "ball_mat"
    m = s.compile()
    # MIT-like actuation: kd as (implicitly integrated) joint damping, armature from spec
    for n, kd, arm in zip(spec.JOINT_NAMES, spec.MIT_KD, spec.ARMATURE):
        j = m.joint(n)
        m.dof_damping[j.dofadr[0]] += kd
        m.dof_armature[j.dofadr[0]] = arm
    if with_ball:
        # same crude air drag as Isaac Lab (RigidBodyPropertiesCfg.linear_damping): a = -c * v  ->  d = c * m
        dof = m.jnt_dofadr[m.body_jntadr[m.body("ball").id]]
        m.dof_damping[dof:dof + 3] = B.BALL_LINEAR_DAMPING * B.BALL_MASS
    return m


def pd_ctrl(m, d, q_target):
    for n, kp, eff in zip(spec.JOINT_NAMES, spec.MIT_KP, spec.EFFORT_LIMIT):
        j = m.joint(n)
        d.ctrl[m.actuator(f"{n}_motor").id] = np.clip(kp * (q_target[spec.JOINT_NAMES.index(n)] - d.qpos[j.qposadr[0]]), -eff, eff)


def set_home(m, d):
    import mujoco

    for n, q in zip(spec.JOINT_NAMES, B.DEFAULT_JOINT_POS):
        d.qpos[m.joint(n).qposadr[0]] = q
    mujoco.mj_forward(m, d)


def drop_test(ball_damp: float, drop_h: float = 0.30) -> float:
    import mujoco

    m = build_model(ball_damp)
    d = mujoco.MjData(m)
    set_home(m, d)
    # settle the arm (gravity sag under PD) before dropping
    bid = m.body("ball").id
    ball_q = m.jnt_qposadr[m.body_jntadr[bid]]
    pid = m.body(spec.PADDLE_LINK).id
    for _ in range(1500):
        d.qpos[ball_q:ball_q + 3] = [0, 0, 5.0]
        d.qvel[m.jnt_dofadr[m.body_jntadr[bid]]:][:6] = 0
        pd_ctrl(m, d, B.DEFAULT_JOINT_POS)
        mujoco.mj_step(m, d)
    face = d.xpos[pid].copy()
    d.qpos[ball_q:ball_q + 3] = face + [0, 0, B.BALL_RADIUS + drop_h]
    d.qvel[m.jnt_dofadr[m.body_jntadr[bid]]:][:6] = 0
    apex, rising = None, False
    for _ in range(3000):
        pd_ctrl(m, d, B.DEFAULT_JOINT_POS)
        mujoco.mj_step(m, d)
        vz = d.qvel[m.jnt_dofadr[m.body_jntadr[bid]] + 2]
        if vz > 0.05:
            rising = True
        if rising and vz <= 0:
            apex = d.qpos[ball_q + 2] - B.BALL_RADIUS - d.xpos[pid][2]
            break
    if apex is None:
        return float("nan")
    return float(np.sqrt(max(apex, 0) / drop_h))


def render(path: Path) -> None:
    import mujoco

    m = build_model()
    d = mujoco.MjData(m)
    set_home(m, d)
    r = mujoco.Renderer(m, height=720, width=960)
    r.update_scene(d, camera="front")
    img = r.render()
    path.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image

    Image.fromarray(img).save(path)
    print(f"saved {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--render", type=Path)
    ap.add_argument("--drop-test", action="store_true")
    ap.add_argument("--viewer", action="store_true")
    a = ap.parse_args()
    if a.render:
        os.environ.setdefault("MUJOCO_GL", "egl")
        render(a.render)
    if a.drop_test:
        for damp in (20.0, 40.0, 60.0, 90.0, 130.0):
            print(f"damping {damp:5.1f} -> restitution {drop_test(damp, 0.15):.3f} (0.15 m drop), "
                  f"{drop_test(damp, 0.40):.3f} (0.40 m drop)")
    if a.viewer:
        import mujoco
        import mujoco.viewer

        m = build_model()
        d = mujoco.MjData(m)
        set_home(m, d)
        with mujoco.viewer.launch_passive(m, d) as v:
            while v.is_running():
                pd_ctrl(m, d, B.DEFAULT_JOINT_POS)
                mujoco.mj_step(m, d)
                v.sync()


if __name__ == "__main__":
    main()
