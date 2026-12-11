const SKIP_MARGIN = 0.15;
const GRAVITY = 9.81;
const AIM_CENTER = [0.62, 0.10, 0.36];
const AIM_RADIUS = 0.42;
const LOBS = [
  // Launch x, y, z, followed by the desired arrival y, z and flight time.
  [1.20, 0.05, 0.48, 0.09, 0.36, 0.65],
  [1.15, -0.03, 0.50, 0.05, 0.36, 0.57],
  [1.28, 0.17, 0.56, 0.13, 0.37, 0.72],
  [1.19, 0.10, 0.46, 0.12, 0.35, 0.62],
];

function sectorDistance(x, y, z, zone) {
  const radius = Math.hypot(x, y);
  const angle = Math.abs(Math.atan2(y, x));
  const dr = Math.max(zone.r[0] - radius, radius - zone.r[1], 0);
  const dz = Math.max(zone.z[0] - z, z - zone.z[1], 0);
  const da = radius * Math.max(angle - zone.phi_deg * Math.PI / 180, 0);
  return Math.hypot(dr, dz, da);
}

function flightStep(p, v, dt, drag, gravity) {
  const decel = drag * Math.hypot(...v);
  for (let i = 0; i < 3; i++) {
    v[i] -= (decel * v[i] + (i === 2 ? gravity : 0)) * dt;
    p[i] += v[i] * dt;
  }
}

export function lobVelocity(origin, aim, duration, drag, gravity) {
  const velocity = aim.map((value, i) => (value - origin[i]) / duration);
  velocity[2] += 0.5 * gravity * duration;
  const steps = Math.ceil(duration / 0.002);
  for (let iteration = 0; iteration < 6; iteration++) {
    const p = origin.slice();
    const v = velocity.slice();
    for (let step = 0; step < steps; step++) flightStep(p, v, duration / steps, drag, gravity);
    for (let i = 0; i < 3; i++) velocity[i] += (aim[i] - p[i]) / duration;
  }
  return velocity;
}

export function applyBallAir(model, data, config, ball, ballBody) {
  const velocity = data.qvel.subarray(ball.v, ball.v + 3);
  const acceleration = -config.drag * Math.hypot(...velocity);
  const force = data.xfrc_applied;
  const mass = model.body_mass[ballBody];
  for (let i = 0; i < 3; i++) {
    force[ballBody * 6 + i] = mass * (acceleration * velocity[i] + (i === 2 ? GRAVITY - config.flightGravity : 0));
  }
}

const identity = (p) => p;

export function createRally({
  mujoco, model, data, config, ball, ballBody, paddleBody, qpos, qvel, goal, drive, state, actor,
  localPoint = identity, localVector = identity,
}) {
  const scratch = new mujoco.MjData(model);
  const { home, alpha, limits, drag, flightGravity, hitZone, motionZone, motionStop, ballOffset } = config;
  const joints = qpos.length;
  const obs = new Float32Array(joints * 3 + 7);
  const previousRaw = new Float32Array(joints);
  const target = Float64Array.from(config.target);
  const candidate = goal.slice();
  const paddle = paddleBody * 3;
  const rotation = paddleBody * 9;
  let nextLob = 0;
  let startTime = 0;
  let swingTime = null;
  let touchTime = null;
  let lagFrames = 0;
  let tracked = 0;
  let skipped = false;
  let stopped = false;
  let previousBall = [0, 0, 0];

  function serve(moveBall, point) {
    const [x, y, z, aimY, aimZ, duration] = LOBS[point ? 0 : nextLob];
    if (!point) nextLob = (nextLob + 1) % LOBS.length;
    const origin = [x, y, z];
    const aim = point ? [...point, AIM_CENTER[2]] : [0.46, aimY, aimZ];
    target.set([x, y, config.targetHeight]);
    previousBall = origin;
    startTime = data.time;
    moveBall(...origin);
    data.qvel.set(lobVelocity(origin, aim, duration, drag, flightGravity), ball.v);
  }

  function nearHitZone(position, velocity) {
    const p = Array.from(position);
    const v = Array.from(velocity);
    for (let i = 0; i < 240 && p[2] >= 0.02 && p[0] >= -0.1; i++) {
      if (sectorDistance(p[0] - ballOffset[0], p[1] - ballOffset[1], p[2] - ballOffset[2], hitZone) <= SKIP_MARGIN) return true;
      flightStep(p, v, 0.005, drag, flightGravity);
    }
    return false;
  }

  function stopSwing() {
    stopped = true;
    goal.set(home);
  }

  function command() {
    if (stopped || skipped) return;
    const positions = data.qpos;
    const velocities = data.qvel;
    const p = localPoint(positions.subarray(ball.q, ball.q + 3));
    const v = localVector(velocities.subarray(ball.v, ball.v + 3));
    const face = localPoint(data.xpos.subarray(paddle, paddle + 3));
    if (swingTime === null) {
      // Use noiseless simulator state after the lob reaches the shared tracking corridor.
      tracked = p[0] < 1.10 && p[2] < 1.15 && v[0] < -0.3 && Math.hypot(...v) < 6 ? tracked + 1 : 0;
      if (tracked < 3) return;
      if (!nearHitZone(p, v)) {
        skipped = true;
        return;
      }
      swingTime = data.time;
      state.phase = 'returning';
      qpos.forEach((address, i) => { goal[i] = positions[address]; });
    }
    if (data.time - swingTime > 1.5 || (touchTime !== null && data.time - touchTime > 0.10)
      || p[0] < face[0] - 0.03 || p[2] < 0.05 || sectorDistance(...face, motionZone) > motionStop) {
      stopSwing();
      return;
    }
    let lagging = false;
    for (let i = 0; i < joints; i++) {
      const lag = drive[i] - positions[qpos[i]];
      const speed = velocities[qvel[i]];
      lagging ||= Math.abs(lag) > 50 * Math.PI / 180 || (Math.abs(lag) > 20 * Math.PI / 180 && lag * speed < 0);
      obs[i] = positions[qpos[i]] - home[i];
      obs[joints + i] = speed;
    }
    lagFrames = lagging ? lagFrames + 1 : 0;
    if (lagFrames >= 3 || qvel.some((address) => Math.abs(velocities[address]) > 6)) {
      stopSwing();
      return;
    }
    obs.set(p, joints * 2);
    obs.set(v, joints * 2 + 3);
    obs[joints * 2 + 6] = 1;
    obs.set(previousRaw, joints * 2 + 7);
    const raw = actor(obs);
    if (raw.some((value) => Math.abs(value) > 5)) {
      stopSwing();
      return;
    }
    const scratchPositions = scratch.qpos;
    qpos.forEach((address, i) => {
      const [lo, hi] = limits[i];
      const action = Math.max(-1, Math.min(1, raw[i]));
      candidate[i] = alpha * (lo + (hi - lo) * (1 + action) * 0.5) + (1 - alpha) * goal[i];
      scratchPositions[address] = candidate[i];
    });
    mujoco.mj_kinematics(model, scratch);
    if (sectorDistance(...localPoint(scratch.xpos.subarray(paddle, paddle + 3)), motionZone) === 0) goal.set(candidate);
    previousRaw.set(raw);
  }

  function recordTouch() {
    if (!ball.paddleContact || touchTime !== null) return false;
    const r = data.xmat;
    const v = data.qvel;
    const normalSpeed = r[rotation + 2] * v[ball.v] + r[rotation + 5] * v[ball.v + 1] + r[rotation + 8] * v[ball.v + 2];
    if (normalSpeed <= 0.2) return false;
    touchTime = data.time;
    return true;
  }

  function update() {
    const p = data.qpos.subarray(ball.q, ball.q + 3);
    if (recordTouch()) state.hits = 1;
    if (touchTime !== null && previousBall[0] < target[0] && p[0] >= target[0]) {
      const t = (target[0] - previousBall[0]) / (p[0] - previousBall[0]);
      const y = previousBall[1] + t * (p[1] - previousBall[1]);
      const z = previousBall[2] + t * (p[2] - previousBall[2]);
      state.error = Math.hypot(y - target[1], z - target[2]);
      state.score = Math.exp(-(state.error ** 2) / (2 * config.targetStd ** 2));
      state.result = 'returned';
      return true;
    }
    if (p[2] < 0.03 || (touchTime === null && p[0] < 0.20) || data.time - startTime > 3) {
      state.result = skipped ? 'skipped' : touchTime === null ? 'missed' : 'short';
      state.score = 0;
      return true;
    }
    previousBall[0] = p[0];
    previousBall[1] = p[1];
    previousBall[2] = p[2];
    return false;
  }

  function resetStroke() {
    previousRaw.fill(0);
    swingTime = null;
    touchTime = null;
    lagFrames = 0;
    tracked = 0;
    skipped = false;
    stopped = false;
  }

  return {
    applyAir() {
      if (ball.visible) applyBallAir(model, data, config, ball, ballBody);
    },
    recordTouch,
    resetStroke,
    aimCenter: AIM_CENTER,
    aimRadius: AIM_RADIUS,
    command,
    serve,
    target,
    update,
    reset(preserveSequence) {
      resetStroke();
      if (!preserveSequence) {
        nextLob = 0;
        target.set(config.target);
      }
    },
    dispose() { scratch.delete(); },
  };
}
