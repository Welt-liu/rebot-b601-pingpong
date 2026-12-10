import { createActor } from './actor.js';

const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const DROP_RADIUS = 0.12;
const RECYCLE_DELAY = 1.1;
const TARGET_SWITCH_MARGIN = 0.035;

export function createSimulation(mujoco, model, config, weights) {
  const data = new mujoco.MjData(model);
  const id = (type, name) => {
    const index = mujoco.mj_name2id(model, mujoco.mjtObj[`mjOBJ_${type}`].value, name);
    if (index < 0) throw new Error(`Missing MuJoCo ${type}: ${name}`);
    return index;
  };
  const jointIds = config.joints.map((name) => id('JOINT', name));
  const qpos = jointIds.map((joint) => model.jnt_qposadr[joint]);
  const qvel = jointIds.map((joint) => model.jnt_dofadr[joint]);
  const motors = config.joints.map((name) => id('ACTUATOR', `${name}_motor`));
  const paddleBody = id('BODY', config.paddle);
  const paddle = paddleBody * 3;
  const servoSteps = Math.round(config.servoDt / config.physicsDt);
  const policySteps = Math.round(config.policyDt / config.servoDt);
  const actor = createActor(weights, config.layers);
  const joints = jointIds.length;
  const obs = new Float32Array(joints * 3 + 6);
  const previousRaw = new Float32Array(joints);
  const goal = Float64Array.from(config.home);
  const drive = goal.slice();
  const dropCenter = new Float64Array(3);
  const state = { phase: 'ready', hits: 0, balls: 0, apex: null, seconds: 0 };
  const balls = config.balls.map((name, index) => {
    const body = id('BODY', name);
    const joint = model.body_jntadr[body];
    return {
      geom: id('GEOM', name),
      q: model.jnt_qposadr[joint],
      v: model.jnt_dofadr[joint],
      parkY: -1.2 - index * 0.09,
      active: false,
      visible: false,
      touched: false,
      paddleContact: false,
      fallingFast: false,
      wasRising: false,
      recycleAt: 0,
      stillSince: null,
    };
  });
  const ballByGeom = new Map(balls.map((ball) => [ball.geom, ball]));
  let targetBall = null;
  let startTime = 0;
  let policyCounter = 0;

  for (let i = 0; i < joints; i++) {
    model.dof_damping[qvel[i]] += config.kd[i];
    model.dof_armature[qvel[i]] = config.armature[i];
    model.dof_frictionloss[qvel[i]] = 0.3; // Native deploy_bounce.py MuJoCo default.
  }
  for (const ball of balls) {
    const body = model.geom_bodyid[ball.geom];
    model.dof_damping.fill(config.ballMass * config.ballDamping, ball.v, ball.v + 3);
    model.body_inertia.fill(
      (2 / 3) * config.ballMass * config.ballRadius ** 2,
      body * 3, body * 3 + 3,
    );
  }

  function moveBall(ball, x, y, z) {
    data.qpos.set([x, y, z, 1, 0, 0, 0], ball.q);
    data.qvel.fill(0, ball.v, ball.v + 6);
    data.qacc_warmstart.fill(0, ball.v, ball.v + 6);
  }

  function parkBall(ball) {
    moveBall(ball, 0, ball.parkY, config.ballRadius);
    ball.visible = false;
    ball.active = false;
  }

  function detectPaddleContact() {
    if (!data.ncon) return;
    const positions = data.qpos;
    const face = data.xpos[paddle + 2];
    if (!balls.some((ball) => ball.active && ball.fallingFast && !ball.paddleContact &&
      Math.abs(positions[ball.q + 2] - face) < 0.07)) return;
    const contacts = data.contact;
    const geomBodies = model.geom_bodyid;
    for (let i = 0; i < contacts.size(); i++) {
      const contact = contacts.get(i);
      const { geom1, geom2 } = contact;
      contact.delete();
      const ball = geomBodies[geom1] === paddleBody ? ballByGeom.get(geom2)
        : geomBodies[geom2] === paddleBody ? ballByGeom.get(geom1) : null;
      if (ball?.active && ball.fallingFast) ball.paddleContact = true;
    }
    contacts.delete();
  }

  function stepMotor() {
    // Same 5 ms servo period, rate cap and one-period command delay as the demo's train servo.
    for (let step = 0; step < servoSteps; step++) {
      const positions = data.qpos;
      const controls = data.ctrl;
      for (let i = 0; i < joints; i++) {
        const torque = config.kp[i] * (drive[i] - positions[qpos[i]]);
        controls[motors[i]] = clamp(torque, -config.effort[i], config.effort[i]);
      }
      mujoco.mj_step(model, data);
      if (state.balls) detectPaddleContact();
    }
    const maxStep = config.targetRate * config.servoDt;
    for (let i = 0; i < joints; i++) {
      drive[i] += clamp(goal[i] - drive[i], -maxStep, maxStep);
    }
  }

  mujoco.mj_resetData(model, data);
  const homePositions = data.qpos;
  qpos.forEach((address, i) => { homePositions[address] = config.home[i]; });
  balls.forEach(parkBall);
  mujoco.mj_forward(model, data);
  for (let i = 0; i < Math.round(0.8 / config.servoDt); i++) stepMotor();
  const settledPose = data.qpos.slice();
  const settledVelocity = data.qvel.slice();
  const center = data.xpos;
  const dropHeight = center[paddle + 2] + config.ballRadius + config.dropHeight;
  dropCenter.set([center[paddle], center[paddle + 1], dropHeight]);

  function reset() {
    mujoco.mj_resetData(model, data);
    data.qpos.set(settledPose);
    data.qvel.set(settledVelocity);
    mujoco.mj_forward(model, data);
    goal.set(config.home);
    drive.set(config.home);
    previousRaw.fill(0);
    Object.assign(state, { phase: 'ready', hits: 0, balls: 0, apex: null, seconds: 0 });
    targetBall = null;
    policyCounter = 0;
    for (const ball of balls) {
      ball.active = false;
      ball.visible = false;
    }
  }

  function releasePoint(x, y) {
    const inside = (px, py) => Math.hypot(px - dropCenter[0], py - dropCenter[1]) <= DROP_RADIUS;
    if (!inside(x, y)) return null;
    if (state.phase === 'finished') return [x, y];
    if (!balls.some((ball) => !ball.active)) return null;
    const positions = data.qpos;
    const clear = (px, py) => balls.every(({ visible, q }) => !visible ||
      Math.hypot(positions[q] - px, positions[q + 1] - py, positions[q + 2] - dropHeight) > 2 * config.ballRadius);
    if (clear(x, y)) return [x, y];

    // Fast repeated clicks can arrive before the previous ball has cleared the release point.
    const spacing = 2 * config.ballRadius + 0.003;
    for (const distance of [spacing, 2 * spacing]) {
      for (let i = 0; i < 6; i++) {
        const angle = i * Math.PI / 3;
        const px = x + distance * Math.cos(angle);
        const py = y + distance * Math.sin(angle);
        if (inside(px, py) && clear(px, py)) return [px, py];
      }
    }
    return null;
  }

  function release(x = dropCenter[0], y = dropCenter[1]) {
    const point = releasePoint(x, y);
    if (!point) return false;
    if (state.phase === 'finished') reset();
    if (state.phase === 'ready') {
      startTime = data.time;
      state.phase = 'falling';
    }
    const ball = balls.find(({ visible }) => !visible) ?? balls.find(({ active }) => !active);
    Object.assign(ball, {
      active: true, visible: true, touched: false, paddleContact: false, fallingFast: false,
      wasRising: false, stillSince: null, recycleAt: 0,
    });
    moveBall(ball, ...point, dropHeight);
    mujoco.mj_forward(model, data);
    state.balls++;
    return true;
  }

  function chooseBall() {
    const positions = data.qpos;
    const velocities = data.qvel;
    let next = null;
    let bestTime = Infinity;
    for (const ball of balls) {
      if (!ball.active) continue;
      const { q, v } = ball;
      const verticalSpeed = velocities[v + 2];
      if (verticalSpeed > -0.4 && !ball.touched && ball !== targetBall) continue;
      const height = Math.max(0, positions[q + 2] - data.xpos[paddle + 2] - config.ballRadius);
      const arrival = (verticalSpeed + Math.sqrt(verticalSpeed ** 2 + 2 * 9.81 * height)) / 9.81;
      const hitX = positions[q] + arrival * velocities[v];
      const hitY = positions[q + 1] + arrival * velocities[v + 1];
      if (Math.hypot(hitX - dropCenter[0], hitY - dropCenter[1]) > DROP_RADIUS) continue;
      const score = arrival - (ball === targetBall ? TARGET_SWITCH_MARGIN : 0);
      if (score < bestTime) {
        next = ball;
        bestTime = score;
      }
    }
    return next;
  }

  function evaluate() {
    const ball = chooseBall();
    if (!ball) {
      goal.set(config.home);
      previousRaw.fill(0);
      targetBall = null;
      return;
    }
    const positions = data.qpos;
    const velocities = data.qvel;
    for (let i = 0; i < joints; i++) {
      obs[i] = positions[qpos[i]] - config.home[i];
      obs[joints + i] = velocities[qvel[i]];
      if (!targetBall) goal[i] = clamp(positions[qpos[i]], ...config.limits[i]);
    }
    obs.set(positions.subarray(ball.q, ball.q + 3), joints * 2);
    obs.set(velocities.subarray(ball.v, ball.v + 3), joints * 2 + 3);
    obs.set(previousRaw, joints * 2 + 6);
    const raw = actor(obs);
    for (let i = 0; i < joints; i++) {
      const [lo, hi] = config.limits[i];
      const target = lo + (hi - lo) * (1 + clamp(raw[i], -1, 1)) * 0.5;
      goal[i] = config.alpha * target + (1 - config.alpha) * goal[i];
    }
    targetBall = ball;
    previousRaw.set(raw);
    state.phase = 'bouncing';
  }

  function updateBalls() {
    const positions = data.qpos;
    const velocities = data.qvel;
    const center = data.xpos;
    for (const ball of balls) {
      if (!ball.active) {
        if (ball.visible && data.time >= ball.recycleAt) parkBall(ball);
        continue;
      }
      const { q, v } = ball;
      const height = positions[q + 2] - center[paddle + 2];
      const velocity = velocities[v + 2];
      if (velocity < -0.3) ball.fallingFast = true;
      if (ball.fallingFast && velocity > 0.3) {
        if (ball.paddleContact) {
          state.hits++;
          ball.touched = true;
        }
        ball.fallingFast = false;
        ball.paddleContact = false;
      }
      if (ball.touched && ball.wasRising && velocity <= 0 && height > 0.03) {
        state.apex = height - config.ballRadius;
      }
      ball.wasRising = velocity > 0;

      const reach = Math.hypot(positions[q] - dropCenter[0], positions[q + 1] - dropCenter[1]);
      const still = Math.hypot(...velocities.subarray(v, v + 3)) < 0.05 &&
        height < config.ballRadius + 0.002;
      ball.stillSince = still ? (ball.stillSince ?? data.time) : null;
      const resting = ball.stillSince !== null && data.time - ball.stillSince > 0.35;
      if (height < -0.05 || reach > 0.25 || resting) {
        ball.active = false;
        ball.recycleAt = data.time + RECYCLE_DELAY;
        state.balls--;
      }
    }
  }

  function step() {
    if (state.phase === 'ready' || (state.phase === 'finished' && !balls.some(({ visible }) => visible))) return;
    if (policyCounter === 0 && state.balls) evaluate();
    policyCounter = (policyCounter + 1) % policySteps;
    stepMotor();
    updateBalls();
    if (state.balls) {
      state.seconds = data.time - startTime;
      state.phase = targetBall ? 'bouncing' : 'falling';
    } else if (state.phase !== 'finished') {
      state.phase = 'finished';
      goal.set(config.home);
    }
  }

  reset();
  return { data, balls, dropCenter, dropRadius: DROP_RADIUS, state, reset, releasePoint, release, step };
}
