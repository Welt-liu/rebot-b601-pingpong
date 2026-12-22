#!/usr/bin/env python3
"""Package the repository's MuJoCo scenes and controllers for the browser."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "web_mujoco" / "public" / "demo"
# The opening lob below is tuned for this distance and lateral offset.
DUEL_BASE = (2.3741664613131435, 0.2155090625351295, 0.0)
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source")]

# spec resolves model-specific constants at import time. Export DM in a fresh interpreter.
os.environ["REBOT_ARM"] = "dm" if "--dm" in sys.argv else "rs"
from mujoco_bounce_scene import BALL_DAMPING, build_scene_spec, PHYSICS_DT  # noqa: E402
from rebot_lab import spec  # noqa: E402
from rebot_lab.balance import BalanceGains  # noqa: E402
from rebot_lab.policy_io import NumpyMLPPolicy  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain, mat_to_quat_wxyz  # noqa: E402


@contextmanager
def asset_output(destination: Path):
    # A dev server may read the previous export while another build replaces it.
    with NamedTemporaryFile(dir=destination.parent, delete=False) as output:
        pending = Path(output.name)
        try:
            yield output
            output.close()
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)


def compress_mesh(source: Path, destination: Path) -> None:
    if destination.exists() and destination.stat().st_mtime_ns >= source.stat().st_mtime_ns:
        return
    with source.open("rb") as src, asset_output(destination) as dst:
        with gzip.GzipFile(filename="", fileobj=dst, mode="wb", compresslevel=5, mtime=0) as packed:
            shutil.copyfileobj(src, packed)


def add_dm_visuals(xml: ET.Element) -> None:
    # The frozen training URDF only contains collision meshes and the paddle visuals.
    # Attach the SDK's colored shells without changing inertia or contact geometry.
    sdk = ET.parse(spec.SDK_URDF)
    colors = {m.get("name"): m.find("color").get("rgba") for m in sdk.findall("material")}
    for body in xml.findall(".//body"):
        link = sdk.find(f"./link[@name='{body.get('name')}']")
        if link is None:
            continue
        for visual in link.findall("visual"):
            mesh = visual.get("name")
            path = spec.SDK_URDF.parent / visual.find("geometry/mesh").get("filename")
            pose = visual.find("origin")
            if pose.get("rpy") != "0 0 0":
                raise ValueError(f"Unexpected DM visual rotation: {mesh}")
            ET.SubElement(xml.find("asset"), "mesh", name=mesh, file=str(path.resolve()))
            ET.SubElement(body, "geom", type="mesh", mesh=mesh, pos=pose.get("xyz"),
                          rgba=colors[visual.find("material").get("name")], group="1",
                          contype="0", conaffinity="0", mass="0")

    # DM's training URDF drops the entire finger subtree. The two RS CNC
    # carriers use the same closed TCP mount frame as DM's end_link.
    rs_path = spec.bounce_urdf("rs")
    rs = ET.parse(rs_path)
    wrist = xml.find(".//body[@name='end_link']")
    for side in ("left", "right"):
        link_name = f"gripper_{side}"
        joint = UrdfChain(rs_path, link_name).chain[-1]
        visual = rs.find(f"./link[@name='{link_name}']/visual")
        if joint.type != "fixed" or joint.parent != "gripper_end":
            raise ValueError(f"Unexpected RS carrier mount: {link_name}")
        pose = visual.find("origin")
        if pose is not None and any(pose.get(k, "0 0 0") != "0 0 0" for k in ("xyz", "rpy")):
            raise ValueError(f"Unexpected RS carrier visual offset: {link_name}")
        source = rs_path.parent / visual.find("geometry/mesh").get("filename")
        material = visual.find("material").get("name")
        color = rs.find(f"./material[@name='{material}']/color").get("rgba")
        quat = mat_to_quat_wxyz(joint.origin[:3, :3])
        ET.SubElement(xml.find("asset"), "mesh", name=source.stem, file=str(source.resolve()))
        ET.SubElement(wrist, "geom", name=source.stem, type="mesh", mesh=source.stem,
                      pos=" ".join(map(str, joint.origin[:3, 3])), quat=" ".join(map(str, quat)),
                      rgba=color, group="1", contype="0", conaffinity="0", mass="0")


def export_scene(scene_name: str, urdf: Path, duel: bool = False) -> list[str]:
    # Match the softer paddle in tools/dm_scratch/holdout.py.
    scene = build_scene_spec(urdf=urdf, ball_damp=185.0 if spec.ARM == "dm" else BALL_DAMPING)
    scene.compile()
    xml = ET.fromstring(scene.to_xml())
    del xml.find("compiler").attrib["meshdir"]
    if spec.ARM == "dm":
        add_dm_visuals(xml)
    meshes = {}
    for mesh in xml.findall("./asset/mesh"):
        source = (urdf.parent / mesh.attrib["file"]).resolve()
        name = f"dm_{source.name}" if spec.ARM == "dm" else source.name
        if name in meshes and meshes[name] != source:
            raise ValueError(f"Duplicate MuJoCo mesh filename: {name}")
        meshes[name] = source
        mesh.set("file", name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pair: compress_mesh(pair[1], DEST / f"{pair[0]}.gzbin"), meshes.items()))
    with asset_output(DEST / f"{scene_name}.xml") as target:
        target.write(ET.tostring(xml, encoding="utf-8"))
    if duel:
        world = xml.find("worldbody")
        arm = deepcopy(world.find("body[@name='base_link']"))
        arm.set("pos", " ".join(map(str, DUEL_BASE)))
        arm.set("quat", "0 0 0 1")
        for element in arm.iter():
            if "name" in element.attrib:
                element.set("name", "b_" + element.get("name"))
            if element.tag == "geom" and element.get("rgba", "").startswith("0.725 0.835 0.118"):
                element.set("rgba", "0.22 0.61 0.87 1")
        world.append(arm)
        motors = xml.find("actuator")
        for motor in list(motors):
            entry = deepcopy(motor)
            for attribute in ("name", "joint"):
                entry.set(attribute, "b_" + entry.get(attribute))
            motors.append(entry)
        with asset_output(DEST / "duel.xml") as target:
            target.write(ET.tostring(xml, encoding="utf-8"))
    return list(meshes)


def export_actor(name: str, policy: str) -> dict:
    actor_file = ROOT / "deploy" / "policies" / f"{policy}.npz"
    actor = NumpyMLPPolicy(actor_file)
    with asset_output(DEST / f"{name}.bin") as target:
        for weight, bias in zip(actor.W, actor.b):
            target.write(weight.astype("<f4").tobytes())
            target.write(bias.astype("<f4").tobytes())

    return {"policy": policy, "layers": [weight.shape for weight in actor.W]}


def export_bounce():
    bounce = spec.BOUNCE_V10
    common = {
        "joints": spec.JOINT_NAMES,
        "paddle": spec.PADDLE_LINK,
        "kp": spec.MIT_KP.tolist(),
        "kd": spec.MIT_KD.tolist(),
        "armature": spec.ARMATURE.tolist(),
        "effort": spec.EFFORT_LIMIT.tolist(),
        "balls": ["ball"],
        "ballRadius": bounce.BALL_RADIUS,
        "ballMass": bounce.BALL_MASS,
        "ballDamping": bounce.BALL_LINEAR_DAMPING,
        "physicsDt": PHYSICS_DT,
        "servoDt": spec.SIM_DT,
        "policyDt": spec.CONTROL_DT,
    }
    dm = spec.ARM == "dm"
    name = "dm" if dm else "bounce"
    policy = "scratch120_20261220/scratch" if dm else "bounce_v10_it7996"
    if dm:
        if not spec.SDK_URDF.is_file():
            raise FileNotFoundError(f"Missing {spec.SDK_URDF}. See web_mujoco/README.md for SDK setup.")
        from dm_identify.closed_loop import conditions
        setup = conditions(1, seed=0)  # checks the frozen DM URDF and parameter hashes
        weights = ROOT / "deploy" / "policies" / f"{policy}.npz"
        if hashlib.sha256(weights.read_bytes()).hexdigest() != "04bdcab8292799063f3b91d1dd638b8df3f731de4a6ec3ee909bebc71fcc443f":
            raise ValueError("Scratch 120 weights do not match the frozen actor")
        common.update(kp=setup["kp"].tolist(), kd=setup["kd"].tolist(),
                      initial=setup["q0"][0].tolist(), twoMass=setup["params"])
    return common, common | {
        "scene": name, "meshes": export_scene(name, spec.BOUNCE_URDF),
        **export_actor(name, policy),
        "home": bounce.DEFAULT_JOINT_POS.tolist(),
        "limits": bounce.JOINT_LIMITS.tolist(),
        "targetRate": bounce.MAX_TARGET_RATE,
        "alpha": bounce.EMA_ALPHA,
        "dropHeight": bounce.SPAWN_HEIGHT,
    }


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    if spec.ARM == "dm":
        print(json.dumps(export_bounce()[1]))
        return
    dm = json.loads(subprocess.check_output([sys.executable, __file__, "--dm"]))
    common, bounce = export_bounce()
    rally = spec.RETURN_V4
    home = spec.CATCH.DEFAULT_JOINT_POS
    paddle = UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK)
    wrist = [spec.JOINT_NAMES.index(name) for name in ("joint4", "joint6")]
    h = 0.001
    tilt_map = np.column_stack([
        (paddle.fk(home + step)[:2, 2] - paddle.fk(home - step)[:2, 2]) / (2 * h)
        for step in h * np.eye(len(home))[wrist]
    ])

    config = {
        "dm": dm,
        "bounce": bounce,
        "balance": common | {
            "scene": "bounce", "meshes": bounce["meshes"],
            "home": home.tolist(),
            "targetRate": 1.5,
            "dropHeight": 0.0005,
            "gains": asdict(BalanceGains()),
            "wrist": wrist,
            "tiltInverse": np.linalg.inv(tilt_map).tolist(),
            "paddleRadius": rally.PADDLE_RADIUS,
            "dropRadius": 0.055,
        },
        "rally": common | {
            "scene": "rally", "meshes": export_scene("rally", spec.RETURN_V4_URDF, duel=True),
            **export_actor("rally", "return_lob_v4_explore_it4500"),
            "home": rally.DEFAULT_JOINT_POS.tolist(),
            "limits": rally.JOINT_LIMITS.tolist(),
            "targetRate": rally.MAX_TARGET_RATE,
            "alpha": rally.EMA_ALPHA,
            "hitZone": rally.HIT_ZONE,
            "motionZone": rally.MOTION_ZONE,
            "motionStop": rally.MOTION_STOP,
            "ballOffset": rally.BALL_OFFSET,
            "target": rally.TARGET,
            "targetStd": rally.TARGET_STD,
            "targetHeight": rally.TARGET_Z,
            "flightGravity": float(np.mean(rally.GRAVITY_EFF)),
            "drag": float(np.mean(rally.DRAG_K)),
        },
    }
    config["duel"] = config["rally"] | {
        "scene": "duel", "actor": "rally", "opponentBase": DUEL_BASE,
        "duelServe": {
            "launch": [1.316058082358213, 0.07122400504536927, 0.48173496228340085],
            "aim": [0.521297175272368, 0.036837760198861355, 0.36998675851174634],
            "duration": 0.6845989788114093,
        },
    }
    with asset_output(DEST / "config.json") as target:
        target.write(json.dumps(config).encode("utf-8"))
    for license_file, name in [("LICENSE", "LICENSE"), ("NOTICE", "NOTICE"), ("hardware/LICENSE", "HARDWARE-LICENSE")]:
        shutil.copyfile(ROOT / license_file, DEST / name)
    print("Exported Web MuJoCo assets for DM Scratch 120 and RS balance, bounce, rally and duel.")


if __name__ == "__main__":
    main()
