#!/usr/bin/env python3
"""Package the repository's bounce model and actor for the static browser demo."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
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
BALL_COUNT = 8
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "source")]

from mujoco_bounce_scene import build_scene_spec, PHYSICS_DT  # noqa: E402
from rebot_lab import spec  # noqa: E402
from rebot_lab.policy_io import NumpyMLPPolicy  # noqa: E402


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


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    scene = build_scene_spec()
    scene.compile()
    xml = ET.fromstring(scene.to_xml())
    del xml.find("compiler").attrib["meshdir"]
    world = xml.find("worldbody")
    ball = world.find("./body[@name='ball']")
    ball_names = ["ball"]
    for index in range(1, BALL_COUNT):
        name = f"ball_{index}"
        replica = deepcopy(ball)
        replica.set("name", name)
        replica.find("geom").set("name", name)
        world.append(replica)
        ball_names.append(name)

    meshes = {}
    for mesh in xml.findall("./asset/mesh"):
        source = (spec.BOUNCE_URDF.parent / mesh.attrib["file"]).resolve()
        name = source.name
        if name in meshes and meshes[name] != source:
            raise ValueError(f"Duplicate MuJoCo mesh filename: {name}")
        meshes[name] = source
        mesh.set("file", name)
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pair: compress_mesh(pair[1], DEST / f"{pair[0]}.gzbin"), meshes.items()))
    with asset_output(DEST / "scene.xml") as target:
        target.write(ET.tostring(xml, encoding="utf-8"))

    bounce = spec.BOUNCE_V10
    actor_file = ROOT / "deploy" / "policies" / "bounce_v10_it7996.npz"
    actor = NumpyMLPPolicy(actor_file)
    with asset_output(DEST / "actor.bin") as target:
        for weight, bias in zip(actor.W, actor.b):
            target.write(weight.astype("<f4").tobytes())
            target.write(bias.astype("<f4").tobytes())

    config = {
        "policy": actor_file.stem,
        "layers": [weight.shape for weight in actor.W],
        "meshes": list(meshes),
        "joints": spec.JOINT_NAMES,
        "paddle": spec.PADDLE_LINK,
        "home": bounce.DEFAULT_JOINT_POS.tolist(),
        "limits": bounce.JOINT_LIMITS.tolist(),
        "kp": spec.MIT_KP.tolist(),
        "kd": spec.MIT_KD.tolist(),
        "armature": spec.ARMATURE.tolist(),
        "effort": spec.EFFORT_LIMIT.tolist(),
        "balls": ball_names,
        "targetRate": bounce.MAX_TARGET_RATE,
        "alpha": bounce.EMA_ALPHA,
        "ballRadius": bounce.BALL_RADIUS,
        "ballMass": bounce.BALL_MASS,
        "ballDamping": bounce.BALL_LINEAR_DAMPING,
        "dropHeight": bounce.SPAWN_HEIGHT,
        "physicsDt": PHYSICS_DT,
        "servoDt": 0.005,
        "policyDt": spec.CONTROL_DT,
    }
    with asset_output(DEST / "config.json") as target:
        target.write(json.dumps(config).encode("utf-8"))
    for license_file, name in [("LICENSE", "LICENSE"), ("NOTICE", "NOTICE"), ("hardware/LICENSE", "HARDWARE-LICENSE")]:
        shutil.copyfile(ROOT / license_file, DEST / name)
    print(f"Exported {actor_file.stem} and the bounce scene ({len(ball_names)} balls).")


if __name__ == "__main__":
    main()
