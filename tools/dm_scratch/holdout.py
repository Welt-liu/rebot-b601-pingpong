"""Offline CPU holdout. MuJoCo supplies the dynamics, real/deploy_bounce supplies the A controller.

The deployment episode runs on a simulated clock and driver only. Each policy
gets the same release, visibility, exposure schedule and measured error draws.
Only native substep impulses after the first policy action count as hits.
"""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import redirect_stdout
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ["REBOT_ARM"] = "dm"
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / p) for p in ("tools/dm_identify", "real", "source", "tools")]
import numpy as np
import closed_loop as cl
import closed_score as score
import closed_mj as mj
import vision_loop as vision
import deploy_bounce as deploy

RUN = 12.
WAIT = 1.
DAMP = 185.  # MuJoCo direct solref, native contacts. Check effective e in hits.csv.
PROFILE = Path(__file__).resolve().with_name("profile.npz")


class Camera(vision.Camera):
    """Extend the original full camera schedule to allow an actual wait gate."""

    def __init__(self, profile, lane, seed):
        phase, delay, err, missed, opening = [
            np.random.default_rng(s) for s in np.random.SeedSequence([seed, lane, 1]).spawn(5)]
        self.visible = opening.uniform(.065, .110) if lane % 2 else 0.
        period = float(profile["period"])
        stamps = np.arange(phase.uniform(0., period), RUN + WAIT + .1, period)
        self.steps = np.ceil(stamps[stamps >= self.visible] / cl.H).astype(int)
        n = len(self.steps)
        self.frames = np.empty(n, dtype=vision.FRAMES)
        self.frames["stamp"] = self.steps * cl.H
        self.frames["arrival"] = self.frames["stamp"] + delay.choice(profile["delay"], n)
        if np.any(np.diff(self.frames["arrival"]) <= 0):
            raise ValueError("Unexpected out-of-order deliveries")
        self.error = err.choice(profile["err"], n, axis=0)
        self.bands = missed.choice(profile["bands"], n, axis=0)
        self.eye = profile["eye"]
        self.i = self.flight = 0
        self.last_vz = 0.
        self.pending = deque()


class Rig:
    """Simulate the 200 Hz servo and 50 Hz calls from Bouncer. No I/O."""

    number = 1

    def __init__(self, setup, lane, camera):
        self.camera = camera
        self.kp, self.kd, self.off = (setup[k] for k in ("kp", "kd", "offset"))
        self.arm = arm = mj.Arm(True, setup["q0"][lane:lane+1], self.kp, self.kd, setup["params"])
        # The bounce URDF encodes the *action* window as a travel stop.
        # Match the Isaac test model on J2 only, keeping the 0.24–1.44 command limits.
        j2 = arm.m.joint("joint2").id
        np.testing.assert_allclose(arm.m.jnt_range[j2], cl.B.JOINT_LIMITS[1])
        arm.m.jnt_range[j2] = cl.spec.URDF_JOINT_LIMITS[1]
        np.testing.assert_allclose(arm.m.joint("joint2").range, [0., 3.14])
        arm.m.geom("ball").solref[1] = -DAMP
        self.drop = setup["drop"][lane]
        self.sent = cl.HOME.copy()
        self.vel = cl.FiniteDiffVelocity(6)
        self.vel.update(arm.state()[0][0], -cl.SETTLE*cl.DT)
        for i in range(cl.SETTLE):
            arm.step(self.sent[None, :])
            self.fd = self.vel.update(arm.state()[0][0], (i+1-cl.SETTLE)*cl.DT)
        arm.drop(self.drop[None, :])
        self.history = deque([(0., arm.state()[0][0]-self.off)], maxlen=64)
        self.index = 0
        self.start = None
        self.samples = []
        self.j2_outside = 0
        self.obs = []
        self.path = np.empty((round(RUN/cl.H)+1, 12))

    def now(self):
        return self.index * cl.DT

    def poll(self):
        return self.phase == "wait" and self.now() >= WAIT

    def mark(self, phase):
        self.phase = phase
        if phase == "run":
            self.start = self.index
            self.path[0] = np.r_[self.arm.ball[0, -1], self.arm.state()[2][0]]

    def state(self):
        return self.now(), self.history[-1][1], self.fd

    def command(self, target):
        self._target = np.clip(target, *cl.spec.URDF_JOINT_LIMITS.T)

    def emit(self, kind, **fields):
        lower, upper = cl.B.JOINT_LIMITS[1]
        if not lower <= fields["target_rad"][1] <= upper:
            raise ValueError("J2 command outside policy window")
        self.obs.append(fields["obs"])

    def tick(self):
        if self.phase == "home":
            # The episode's recovery is outside the scoring interval.
            return
        cap = cl.B.MAX_TARGET_RATE * cl.DT
        for _ in range(cl.DEC):
            self.sent += np.clip(self._target + self.off - self.sent, -cap, cap)
            q, v, _, _ = self.arm.state()
            if self.phase == "run":
                tau = self.kp*(self.sent - q[0]) - self.kd*v[0]
                self.samples.append(np.r_[q[0], tau])
            links = self.arm.step(self.sent[None, :])[0]
            self.camera.capture(self.index, self.arm.ball[0], links)
            if self.phase == "run":
                lo, hi = cl.B.JOINT_LIMITS[1]
                self.j2_outside += int(np.count_nonzero((links[:,1]<lo) | (links[:,1]>hi)))
                j = 1 + (self.index - self.start)*cl.SUB
                self.path[j:j+cl.SUB, :6] = self.arm.ball[0]
                self.path[j:j+cl.SUB, 6:] = links
            self.index += 1
            q = self.arm.state()[0][0]
            self.fd = self.vel.update(q, self.now())
            self.history.append((self.now(), q-self.off))


def episode(setup, lane, camera, actor):
    sim = Rig(setup, lane, camera)
    # Keep the actual deployment estimator settings even on the softer paddle.
    args = SimpleNamespace(policy_arm="dm", paddle_state="encoder", ekf_restitution=.82,
                           ekf_gravity=9.59, meas_sigma_mm=4., ray_sigma_mm=20.)
    cal = dict(yaw_deg=0., t=[0.]*3, level_offset_deg=np.rad2deg(sim.off))
    b = deploy.Bouncer(sim, camera, sim.now, actor, deploy.Model(), cal, args)
    b.vision_samples = lambda: sim.history
    b.session = b.policy_log = sim
    b.raw_log = camera
    with redirect_stdout(io.StringIO()):
        # Exactly 600 decisions even if the subtraction of timestamps rounds down.
        result = b.episode(RUN - 1e-9, shadow=False, wait_s=WAIT)
    return sim, result


def worker(task):
    name, lane = task
    cam = Camera(PROF, lane, ARGS.seed)
    sim, result = episode(SETUP, lane, cam, NETS[name])
    key = dict(policy=name, lane=lane+1)
    n = len(sim.samples)
    assert n == cl.DEC*len(sim.obs) and n*cl.DT <= RUN
    active = bool(n)
    path = sim.path[:1+n*cl.SUB]
    events = score.impacts(path) if active else []
    hits = [e for e in events if e["hit_ok"]]
    heights = [e["apex_cm"] for e in hits if e["apex_cm"] is not None]
    streak = score.longest(events, "hit_ok")
    first = sim.obs[0] if active else None
    row = dict(**key, visible_after_ms=1000*cam.visible, triggered=int(active),
               reason=result["reason"] if result else "not triggered",
               start_ms=None if sim.start is None else sim.start*cl.DT*1000,
               first_z=None if first is None else first[14],
               first_vz=None if first is None else first[17],
               prepare_ms=hits[0]["t_s"]*1000 if hits else None,
               j2_outside_action_ms=sim.j2_outside*cl.H*1000,
               seconds=n*cl.DT, hits=len(hits), streak=streak, three=int(streak >= 3),
               success=int(n*cl.DT >= RUN and streak >= 20), apex_n=len(heights),
               apex_cm=score.stats(heights), sd_cm=np.std(heights) if len(heights)>1 else None,
               mae_cm=score.stats([abs(x-ARGS.target_cm) for x in heights]),
               radius_mm=score.stats([e["radius_mm"] for e in hits]))
    for i in range(3):
        row[f"apex{i+1}_cm"] = hits[i]["apex_cm"] if len(hits)>i else None
        row[f"drop_{'xyz'[i]}"] = sim.drop[i]
    if active:
        motor, tau = np.split(np.asarray(sim.samples), 2, axis=1)
        rom = np.rad2deg(np.ptp(np.vstack([motor, sim.arm.state()[0]]), axis=0))
        peak = np.abs(tau).max(axis=0)
        over = (np.abs(tau)>cl.spec.EFFORT_LIMIT).sum(axis=0)*cl.DT*1000
    for i in range(6):
        row[f"rom{i+1}"] = rom[i] if active else None
        row[f"p{i+1}"] = peak[i] if active else None
        row[f"ms{i+1}"] = over[i] if active else None
    return row, [dict(**key, hit=k+1, **e) for k, e in enumerate(hits)]


def summarize(name, episodes, hits):
    all_rows = [x for x in episodes if x["policy"] == name]
    runs = [x for x in all_rows if x["triggered"]]
    e = [h["measured_e"] for h in hits if h["policy"] == name and h["measured_e"] is not None]
    row = dict(policy=name, drops=len(all_rows), active=len(runs), missed=len(all_rows)-len(runs),
               success=sum(r["success"] for r in runs), three=sum(r["three"] for r in runs),
               j2_outside_action_ms=sum(r["j2_outside_action_ms"] for r in runs),
               median_e=np.median(e) if e else None)
    for key in ("seconds", "hits", "streak", "apex_cm", "sd_cm", "mae_cm", "radius_mm",
                "apex1_cm", "apex2_cm", "apex3_cm", "first_vz", "prepare_ms"):
        row[key] = score.stats([r[key] for r in runs if r[key] is not None])
    for j in range(1, 7):
        row[f"rom{j}"] = score.stats([r[f"rom{j}"] for r in runs])
        row[f"p{j}"] = max((r[f"p{j}"] for r in runs), default=None)
        row[f"ms{j}"] = sum(r[f"ms{j}"] for r in runs)
    return row


def main():
    global ARGS, PROF, SETUP, NETS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=809173)
    parser.add_argument("--balls", type=int, default=24)
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--target-cm", type=float, choices=[15., 17.], default=17.)
    parser.add_argument("--policies", nargs="+", required=True, metavar="name=policy.npz")
    ARGS = parser.parse_args()
    paths = {key: Path(path) for key, path in (s.split("=", 1) for s in ARGS.policies)}
    if len(paths) != len(ARGS.policies) or min(ARGS.balls, ARGS.jobs) <= 0:
        parser.error("policy names must be unique and counts positive")
    SETUP = cl.conditions(ARGS.balls, ARGS.seed)
    np.testing.assert_allclose([SETUP["kp"], SETUP["kd"]], deploy.dm_experiment_gains(j56_p40_d3=True))
    if cl.sha256(PROFILE) != '11c588599e9592c635cdc316a0bedb66dae4b1dd86534a1f012380d30cd54347':
        raise ValueError("Frozen camera profile changed")
    with np.load(PROFILE) as z:
        PROF = dict(z)
    NETS = {key: cl.NumpyMLPPolicy(path) for key, path in paths.items()}
    out = ARGS.output
    out.mkdir(parents=True, exist_ok=False)
    mj._kernel()
    tasks = [(name, i) for i in range(ARGS.balls) for name in paths]
    with mp.get_context("fork").Pool(ARGS.jobs) as pool:
        results = pool.map(worker, tasks, chunksize=1)
    rows = [r for r, _ in results]
    hits = [h for _, events in results for h in events]
    for i in range(0, len(rows), len(paths)):
        for row in rows[i:i+len(paths)]:
            for key in ("triggered", "start_ms", "first_z", "first_vz"):
                assert rows[i][key] == row[key], (i, key)
    summary = [summarize(name, rows, hits) for name in paths]
    score.write(out, "episodes", rows)
    if hits:
        score.write(out, "hits", hits)
    score.write(out, "summary", summary)
    config = dict(seed=ARGS.seed, balls=ARGS.balls, target_cm=ARGS.target_cm, seconds=RUN,
                  ball_solref=[-1.e6, -DAMP], ekf_restitution=.82,
                  j2_travel_rad=cl.spec.URDF_JOINT_LIMITS[1].tolist(),
                  j2_action_rad=cl.B.JOINT_LIMITS[1].tolist(),
                  visibility_delay_ms="even lanes 65–110, odd lanes 0", wait_s=WAIT,
                  kp=SETUP["kp"].tolist(), kd=SETUP["kd"].tolist(), references=cl.spec.EFFORT_LIMIT.tolist(),
                  actor_sha256={k:cl.sha256(p) for k,p in paths.items()}, profile_sha256=cl.sha256(PROFILE),
                  params_sha256=cl.PARAM_SHA, code={str(p.relative_to(ROOT)):cl.sha256(p) for p in
                  [Path(__file__).resolve(), Path(deploy.__file__), ROOT/"source/rebot_lab/perception/ekf.py",
                   Path(vision.__file__), Path(mj.__file__), Path(score.__file__)]})
    (out/"config.json").write_text(json.dumps(config, indent=2)+"\n")
    print((out/"summary.csv").read_text())


if __name__ == "__main__":
    main()
