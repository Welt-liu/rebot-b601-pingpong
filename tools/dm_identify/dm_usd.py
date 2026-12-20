"""Build and verify the local standalone URDF importer cache."""
import os
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from closed_loop import ROOT, spec, sha256

USD_DIR = ROOT / "logs/dm/isaac_dm"


def prepare_asset(directory):
    """Mirror the author's Isaac Lab 3 UrdfFileCfg in the separate importer process."""
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    from pxr import Usd, UsdPhysics

    urdf = spec.BOUNCE_URDF
    tree = ET.parse(urdf)
    meshes = [urdf.parent / mesh.attrib["filename"] for mesh in tree.iter("mesh")]
    for mesh in meshes:
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    cfg = URDFImporterConfig(
        urdf_path=str(urdf),
        usd_path=str(directory / "converted"),
        merge_fixed_joints=False,
        allow_self_collision=False,
        fix_base=False,
        joint_drive_type="force",
        joint_target_type="position",
        override_joint_stiffness=0.0,
        override_joint_damping=0.0,
    )
    usd = Path(URDFImporter(cfg).import_urdf()).resolve(strict=True)
    stage = Usd.Stage.Open(str(usd))
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.GetDefaultPrim().GetVariantSet("Physics").SetVariantSelection("physx")
    joints = sorted(p.GetName() for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint))
    masses = {
        p.GetName(): p.GetAttribute("physics:mass").Get()
        for p in stage.Traverse()
        if p.HasAPI(UsdPhysics.MassAPI)
    }
    if tuple(joints) != spec.JOINT_NAMES:
        raise ValueError(f"Unexpected USD joints {joints}")
    for link in tree.iter("link"):
        mass = float(link.find("inertial/mass").attrib["value"])
        np.testing.assert_allclose(masses[link.attrib["name"]], mass, atol=1e-6)
    manifest = {
        "assets": {str(Path(os.path.abspath(p)).relative_to(ROOT)): sha256(p) for p in [urdf, *meshes]},
        "urdf_sha256": sha256(urdf),
        "usd": str(usd.relative_to(directory)),
        "files": {
            str(f.relative_to(directory)): sha256(f)
            for f in sorted((directory / "converted").rglob("*"))
            if f.is_file()
        },
    }
    (directory / "asset.json").write_text(json.dumps(manifest, indent=2))
    print(usd)


def checked_usd(directory):
    """Use the pre-existing standalone Isaac importer cache only with matching project assets."""
    m = json.loads((directory / "asset.json").read_text())
    if sha256(spec.BOUNCE_URDF) != m["urdf_sha256"] or m["usd"] not in m["files"]:
        raise ValueError("DM bounce URDF/cache mismatch")
    for root, files in ((ROOT, m["assets"]), (directory, m["files"])):
        for f, checksum in files.items():
            if sha256(root / f) != checksum:
                raise ValueError(f"Asset mismatch: {root / f}")
    return (directory / m["usd"]).resolve()


def scene_cfg(usd, gains):
    from isaaclab.sim import UsdFileCfg
    from rebot_lab.tasks.bounce.bounce_v5_env_cfg import BounceV10EnvCfg

    cfg = BounceV10EnvCfg()
    cfg.scene.num_envs = 1
    cfg.scene.ball = cfg.scene.light = cfg.scene.ground = None
    cfg.sim.device = "cuda:0"
    robot = cfg.scene.robot
    robot.spawn = UsdFileCfg(
        usd_path=str(usd), variants={"Physics": "physx"},
        fix_root_link=robot.spawn.fix_root_link,
        articulation_props=robot.spawn.articulation_props, rigid_props=robot.spawn.rigid_props,
    )
    if gains is not None:
        for actuator in robot.actuators.values():
            for name in actuator.stiffness:
                i = spec.JOINT_NAMES.index(name)
                actuator.stiffness[name] = float(gains["kp"][i])
                actuator.damping[name] = float(gains["kd"][i])
    return cfg


if __name__ == "__main__":
    prepare_asset(USD_DIR)
