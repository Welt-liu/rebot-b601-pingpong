import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';
import { createActor } from '../src/actor.js';
import { objectId } from '../src/arm.js';
import { createDuel } from '../src/duel.js';
import { loadDemo } from '../src/assets.js';
import { createSimulation } from '../src/simulation.js';

const mujoco = await loadMujoco();
async function readAsset(name, compressed) {
  const file = await readFile(new URL(`../public/demo/${name}`, import.meta.url));
  return Uint8Array.from(compressed ? gunzipSync(file) : file).buffer;
}

const { model, config, weights } = await loadDemo(mujoco, readAsset);
const python = `
import json, sys
import numpy as np
from rebot_lab.policy_io import NumpyMLPPolicy
policy = NumpyMLPPolicy(f"deploy/policies/{sys.argv[1]}.npz")
print(json.dumps([policy(np.asarray(obs, dtype=np.float32)).tolist() for obs in json.loads(sys.argv[2])]))
`;

function verifyActor(config, weights, observation) {
  const observations = [Array(observation.length).fill(0), observation];
  const expected = JSON.parse(execFileSync('python3', ['-c', python, config.policy, JSON.stringify(observations)], {
    cwd: new URL('../../', import.meta.url),
    env: { ...process.env, PYTHONPATH: 'source' },
    stdio: ['ignore', 'pipe', 'inherit'],
  }));
  const actor = createActor(weights, config.layers);
  for (const [i, sample] of observations.entries()) {
    const actual = actor(Float32Array.from(sample));
    assert.equal(actual.length, 6);
    for (const [j, value] of actual.entries()) assert.ok(Math.abs(value - expected[i][j]) < 1e-6);
  }
}

const simulation = createSimulation(mujoco, model, config, weights);
const { data, state, ball, balls, release, reset, step, dropCenter } = simulation;
try {
  verifyActor(config, weights, [
    0.1, 0, -0.1, 0, 0, 0, 0, 0.2, -0.5, 0, 0, -0.1, 0.44, 0, 0.56, 0, 0, -1.4, 0, 0.3, 0, -0.4, 0, 0,
  ]);
  assert.equal(model.nu, 6);
  assert.equal(balls.length, 1);
  assert.equal(state.phase, 'ready');
  assert.equal(release(dropCenter[0] + 0.3, dropCenter[1]), false);
  assert.equal(release(), true);
  assert.equal(state.active, true);
  for (let i = 0; i < 6000; i++) step();
  assert.equal(state.phase, 'bouncing');
  assert.ok(state.seconds > 29.99 && state.hits >= 75);
  assert.ok(state.apex > 0.15 && state.apex < 0.25);
  assert.ok(state.bestApex >= state.apex);
  console.log(`WASM rollout: ${state.hits} hits in ${state.seconds.toFixed(1)} s, last apex ${(100 * state.apex).toFixed(1)} cm.`);

  const previousBest = state.bestApex;
  assert.equal(release(dropCenter[0] + 0.03, dropCenter[1]), true);
  assert.equal(state.phase, 'falling');
  assert.equal(state.hits, 0);
  assert.equal(state.bestApex, previousBest);
  assert.ok(Math.abs(data.qpos[ball.q] - (dropCenter[0] + 0.03)) < 1e-6);

  for (let i = 0; i < 20; i++) step();
  data.qpos[ball.q + 1] += 0.35;
  step();
  assert.equal(state.phase, 'finished');
  assert.equal(state.active, false);
  assert.equal(release(), true);
  assert.equal(state.phase, 'falling');
  assert.equal(state.hits, 0);
  assert.ok(state.bestApex !== null);
  reset();
  assert.equal(state.phase, 'ready');
  assert.equal(state.bestApex, null);
  assert.equal(data.time, 0);
  assert.equal(ball.visible, false);
  console.log('Actor parity, single-ball replacement, bounce rollout, replay and reset passed.');
} finally {
  simulation.dispose();
  model.delete();
}

async function verifyMode(mode, verify) {
  const { model, config, weights } = await loadDemo(mujoco, readAsset, mode);
  const sim = createSimulation(mujoco, model, config, weights, mode);
  try {
    verify(sim, config, weights, model);
    sim.reset();
    assert.equal(sim.state.phase, 'ready');
    assert.equal(sim.state.seconds, 0);
    assert.equal(sim.ball.visible, false);
  } finally {
    sim.dispose();
    model.delete();
  }
}

const dmVectors = JSON.parse(await readFile(new URL('../../tests/dm_scratch120_vectors.json', import.meta.url)));
await verifyMode('dm', ({ dropCenter, release, state, step, reset, data }, config, weights, model) => {
  assert.equal(config.policy, 'scratch120_20261220/scratch');
  assert.ok(config.twoMass.J2_stiffness > 0 && config.twoMass.J3_stiffness > 0);
  assert.ok(config.meshes.includes('dm_colored_base_link_matte_black.stl'));
  assert.equal(model.nu, 6);
  const wrist = objectId(mujoco, model, 'BODY', 'end_link');
  for (const name of ['cnc_left', 'cnc_right']) {
    const id = objectId(mujoco, model, 'GEOM', name);
    assert.equal(model.geom_bodyid[id], wrist);
    assert.equal(model.geom_dataid[id], objectId(mujoco, model, 'MESH', name));
    assert.equal(model.geom_group[id], 1);
    assert.equal(model.geom_contype[id], 0);
    assert.equal(model.geom_conaffinity[id], 0);
  }
  assert.equal(dmVectors.length, 9);
  const actor = createActor(weights, config.layers);
  for (const { obs, raw } of dmVectors) {
    const actual = actor(Float32Array.from(obs));
    assert.equal(actual.length, raw.length);
    raw.forEach((value, i) => assert.ok(Math.abs(actual[i] - value) < 2e-5 * (1 + Math.abs(value))));
  }
  const rollout = (dx, dy, steps) => {
    assert.ok(release(dropCenter[0] + dx, dropCenter[1] + dy));
    for (let i = 0; i < steps; i++) step();
    assert.equal(state.phase, 'bouncing');
    assert.ok(state.hits >= steps * config.servoDt * 2.4);
    assert.ok(state.apex > 0.10 && state.apex < 0.25);
    return data.qpos.slice();
  };
  const first = rollout(0, 0, 6000);
  console.log(`DM Scratch 120: 9 reference observations passed, ${state.hits} hits in ${state.seconds.toFixed(1)} s, last apex ${(100 * state.apex).toFixed(1)} cm.`);
  rollout(0.02, -0.015, 1600);
  reset();
  assert.deepEqual(rollout(0, 0, 6000), first, 'DM rotor state must reset with the scene');
});

await verifyMode('balance', ({ ball, data, dropCenter, release, state, step }) => {
  assert.equal(release(dropCenter[0] + 0.09, dropCenter[1]), false);
  for (const [x, y] of [[0.035, 0], [0, -0.045], [-0.05, 0], [0, 0.05]]) {
    assert.equal(release(dropCenter[0] + x, dropCenter[1] + y), true);
    for (let i = 0; i < 1600; i++) step();
    assert.equal(state.phase, 'balancing');
    assert.ok(state.offset < 0.01 && state.centered > 3 && state.bestCentered >= state.centered);
  }
  data.qpos[ball.q + 2] -= 0.15;
  step();
  assert.equal(state.phase, 'finished');
  console.log('Balance: four off-center placements held within 1 cm, and a fallen ball ended the round.');
});

await verifyMode('rally', ({ aimCenter, ball, data, release, state, step }, config, weights) => {
  verifyActor(config, weights, [
    0.1, 0, -0.1, 0, 0, 0, 0, 0.2, -0.5, 0, 0, -0.1, 0.81, 0.1, 0.52, -1.4, 0, -2, 1, 0, 0.3, 0, -0.4, 0, 0,
  ]);
  assert.equal(release(aimCenter[0], aimCenter[1] + 1), false);
  assert.equal(state.phase, 'ready');
  for (const point of [[0.70, 0.39], [0.72, -0.18]]) {
    assert.equal(release(...point), true);
    for (let i = 0; i < 130; i++) step();
    const ballPosition = data.qpos.subarray(ball.q, ball.q + 3);
    const remaining = Math.hypot(ballPosition[0] - point[0], ballPosition[1] - point[1], ballPosition[2] - aimCenter[2]);
    assert.ok(remaining < 0.012, `Aimed lob missed point by ${remaining.toFixed(3)} m`);
  }
  for (const launchX of [1.2, 1.15, 1.28, 1.19]) {
    assert.equal(release(), true);
    assert.equal(data.qpos[ball.q], launchX);
    assert.equal(state.phase, 'incoming');
    for (let i = 0; i < 600 && state.active; i++) step();
    assert.equal(state.phase, 'finished');
    assert.equal(state.result, 'returned');
    assert.equal(state.hits, 1);
    assert.ok(state.score > 0.8 && state.score <= 1 && state.error < 0.2);
  }
  release();
  data.qpos[ball.q + 2] = 0.023;
  data.qvel.fill(0, ball.v, ball.v + 6);
  step();
  assert.equal(state.result, 'missed');
  assert.equal(state.hits, 0);
  assert.equal(state.score, 0);
  console.log('Rally: actor parity, aimed lobs, four default returns and a missed-lob outcome passed.');
});

const duelAssets = await loadDemo(mujoco, readAsset, 'duel');
const duel = createDuel(mujoco, duelAssets.model, duelAssets.config, duelAssets.weights);
try {
  assert.equal(duelAssets.model.nu, 12);
  for (const opening of [0, 1]) {
    duel.release();
    assert.equal(duel.state.receiver, opening);
    const exchanges = [];
    for (let i = 0; i < 2_400 && duel.state.phase !== 'finished'; i++) {
      const before = duel.state.hits[0] + duel.state.hits[1];
      const receiver = duel.state.receiver;
      duel.step();
      if (duel.state.hits[0] + duel.state.hits[1] > before) exchanges.push(receiver);
    }
    assert.equal(duel.state.phase, 'finished');
    assert.ok(exchanges.length >= 3, `Only ${exchanges.length} hits when opening toward arm ${opening}`);
    assert.ok(exchanges.every((receiver, i) => receiver === (opening + i) % 2));
    console.log(`Duel opening toward arm ${opening === 0 ? 'A' : 'B'}: ${duel.state.hits.join(' / ')} hits in ${duel.state.seconds.toFixed(2)} s.`);
  }
  duel.reset();
  assert.equal(duel.state.phase, 'ready');
  assert.deepEqual(duel.state.hits, [0, 0]);
  assert.equal(duel.ball.visible, false);
} finally {
  duel.dispose();
  duelAssets.model.delete();
}
