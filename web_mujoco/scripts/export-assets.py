#!/usr/bin/env python3
"""Package the repository's MuJoCo scenes and controllers for the browser."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import shutil
import sys
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "web_mujoco" / "public" / "demo"
# The opening lob below is tuned for this distance and lateral offset.
DUEL_BASE = (2.3741664613131435, 0.2155090625351295, 0.0)
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source")]

from mujoco_bounce_scene import build_scene_spec, PHYSICS_DT  # noqa: E402
from rebot_lab import spec  # noqa: E402
from rebot_lab.balance import BalanceGains  # noqa: E402
from rebot_lab.policy_io import NumpyMLPPolicy  # noqa: E402
from rebot_lab.urdf_fk import UrdfChain  # noqa: E402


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


def export_scene(scene_name: str, urdf: Path, duel: bool = False) -> list[str]:
    scene = build_scene_spec(urdf=urdf)
    scene.compile()
    xml = ET.fromstring(scene.to_xml())
    del xml.find("compiler").attrib["meshdir"]
    meshes = {}
    for mesh in xml.findall("./asset/mesh"):
        source = (urdf.parent / mesh.attrib["file"]).resolve()
        name = source.name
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


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    bounce, rally = spec.BOUNCE_V10, spec.RETURN_V4
    home = spec.CATCH.DEFAULT_JOINT_POS
    paddle = UrdfChain(spec.BOUNCE_URDF, spec.PADDLE_LINK)
    wrist = [spec.JOINT_NAMES.index(name) for name in ("joint4", "joint6")]
    h = 0.001
    tilt_map = np.column_stack([
        (paddle.fk(home + step)[:2, 2] - paddle.fk(home - step)[:2, 2]) / (2 * h)
        for step in h * np.eye(len(home))[wrist]
    ])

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
        "servoDt": 0.005,
        "policyDt": spec.CONTROL_DT,
    }
    bounce_meshes = export_scene("bounce", spec.BOUNCE_URDF)
    config = {
        "bounce": common | {
            "scene": "bounce", "meshes": bounce_meshes,
            **export_actor("bounce", "bounce_v10_it7996"),
            "home": bounce.DEFAULT_JOINT_POS.tolist(),
            "limits": bounce.JOINT_LIMITS.tolist(),
            "targetRate": bounce.MAX_TARGET_RATE,
            "alpha": bounce.EMA_ALPHA,
            "dropHeight": bounce.SPAWN_HEIGHT,
        },
        "balance": common | {
            "scene": "bounce", "meshes": bounce_meshes,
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
    print("Exported Web MuJoCo assets for balance, bounce, rally and duel.")


if __name__ == "__main__":
    main()
