import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFile } from 'node:fs/promises';
import { gunzipSync } from 'node:zlib';
import loadMujoco from '@mujoco/mujoco';
import { createActor } from '../src/actor.js';
import { loadDemo } from '../src/assets.js';
import { createSimulation } from '../src/simulation.js';

const mujoco = await loadMujoco();
const { model, config, weights } = await loadDemo(mujoco, async (name, compressed) => {
  const file = await readFile(new URL(`../public/demo/${name}`, import.meta.url));
  return Uint8Array.from(compressed ? gunzipSync(file) : file).buffer;
});

const observations = [
  Array(24).fill(0),
  [0.1, 0, -0.1, 0, 0, 0, 0, 0.2, -0.5, 0, 0, -0.1, 0.44, 0, 0.56, 0, 0, -1.4, 0, 0.3, 0, -0.4, 0, 0],
];
const python = `
import json, sys
import numpy as np
from rebot_lab.policy_io import NumpyMLPPolicy
policy = NumpyMLPPolicy("deploy/policies/bounce_v10_it7996.npz")
print(json.dumps([policy(np.asarray(obs, dtype=np.float32)).tolist() for obs in json.loads(sys.argv[1])]))
`;
const expected = JSON.parse(execFileSync('python3', ['-c', python, JSON.stringify(observations)], {
  cwd: new URL('../../', import.meta.url),
  env: { ...process.env, PYTHONPATH: 'source' },
  stdio: ['ignore', 'pipe', 'inherit'],
}));
const actor = createActor(weights, config.layers);
for (const [i, observation] of observations.entries()) {
  const actual = actor(Float32Array.from(observation));
  for (const [j, value] of actual.entries()) assert.ok(Math.abs(value - expected[i][j]) < 1e-6);
}

const simulation = createSimulation(mujoco, model, config, weights);
const { data, state, ball, balls, release, reset, step, dropCenter } = simulation;
try {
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
  data.delete();
  model.delete();
}
