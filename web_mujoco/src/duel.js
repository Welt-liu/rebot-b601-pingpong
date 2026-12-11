import { createActor } from './actor.js';
import { bindArm, objectId } from './arm.js';
import { applyBallAir, createRally, lobVelocity } from './rally.js';

export function createDuel(mujoco, model, config, weights) {
  const data = new mujoco.MjData(model);
  const ballBody = objectId(mujoco, model, 'BODY', 'ball');
  const ballJoint = model.body_jntadr[ballBody];
  const ball = {
    geom: objectId(mujoco, model, 'GEOM', 'ball'),
    q: model.jnt_qposadr[ballJoint],
    v: model.jnt_dofadr[ballJoint],
    visible: false,
  };
  const state = { phase: 'ready', hits: [0, 0], receiver: 0, seconds: 0 };
  const servoSteps = Math.round(config.servoDt / config.physicsDt);
  const policySteps = Math.round(config.policyDt / config.servoDt);
  const [opponentX, opponentY] = config.opponentBase;
  const opponentPoint = ([x, y, z]) => [opponentX - x, opponentY - y, z];
  const opponentVector = ([x, y, z]) => [-x, -y, z];
  let receiver = 0;
  let nextReceiver = 0;
  let counter = 0;
  let lastHitAt = 0;
  const players = ['', 'b_'].map((prefix, i) => {
    const arm = bindArm(mujoco, model, data, config, prefix);
    const contact = { ...ball, paddleContact: false };
    const frame = i === 0 ? {} : {
      localPoint: opponentPoint,
      localVector: opponentVector,
    };
    const controller = createRally({
      mujoco, model, data, config, ...arm, ball: contact, ballBody,
      actor: createActor(weights, config.layers), state, ...frame,
    });
    return { arm, contact, controller, command: false };
  });
  model.body_inertia.fill((2 / 3) * config.ballMass * config.ballRadius ** 2, ballBody * 3, ballBody * 3 + 3);

  function moveBall(position, velocity = [0, 0, 0]) {
    data.qpos.set([...position, 1, 0, 0, 0], ball.q);
    data.qvel.set([...velocity, 0, 0, 0], ball.v);
    data.qacc_warmstart.fill(0, ball.v, ball.v + 6);
  }

  function stepArms() {
    for (let i = 0; i < servoSteps; i++) {
      for (const { arm } of players) arm.applyTorque();
      if (ball.visible) applyBallAir(model, data, config, ball, ballBody);
      mujoco.mj_step(model, data);
      if (ball.visible && data.ncon) {
        const player = players[receiver];
        const contacts = data.contact;
        const bodies = model.geom_bodyid;
        for (let j = 0; j < contacts.size(); j++) {
          const contact = contacts.get(j);
          const { geom1, geom2 } = contact;
          contact.delete();
          if ((geom1 === ball.geom && bodies[geom2] === player.arm.paddleBody)
            || (geom2 === ball.geom && bodies[geom1] === player.arm.paddleBody)) {
            player.contact.paddleContact = true;
            break;
          }
        }
        contacts.delete();
      }
    }
    for (const { arm } of players) arm.advance();
  }

  for (const { arm } of players) arm.setHome();
  moveBall([0, -1.2, config.ballRadius]);
  mujoco.mj_forward(model, data);
  for (let i = 0; i < Math.round(0.8 / config.servoDt); i++) stepArms();
  const settledPose = data.qpos.slice();
  const settledVelocity = data.qvel.slice();

  function resetRound() {
    mujoco.mj_resetData(model, data);
    data.qpos.set(settledPose);
    data.qvel.set(settledVelocity);
    mujoco.mj_forward(model, data);
    for (const player of players) {
      player.arm.resetTargets();
      player.controller.resetStroke();
      player.contact.paddleContact = false;
      player.command = false;
    }
    receiver = 0;
    counter = 0;
    lastHitAt = 0;
    state.phase = 'ready';
    state.hits.fill(0);
    state.receiver = 0;
    state.seconds = 0;
    ball.visible = false;
  }

  function release() {
    resetRound();
    receiver = nextReceiver;
    nextReceiver = 1 - nextReceiver;
    const { launch, aim, duration } = config.duelServe;
    const velocity = lobVelocity(launch, aim, duration, config.drag, config.flightGravity);
    moveBall(receiver === 0 ? launch : opponentPoint(launch), receiver === 0 ? velocity : opponentVector(velocity));
    mujoco.mj_forward(model, data);
    players[receiver].command = true;
    state.receiver = receiver;
    state.phase = 'incoming';
    ball.visible = true;
    return true;
  }

  function step() {
    if (state.phase === 'ready') return;
    if (state.phase === 'finished') {
      if (data.time - state.seconds < 0.6) stepArms();
      return;
    }
    if (counter === 0) {
      for (const player of players) {
        if (player.command) player.controller.command();
      }
    }
    counter = (counter + 1) % policySteps;
    stepArms();
    state.seconds = data.time;
    if (players[receiver].controller.recordTouch()) {
      state.hits[receiver]++;
      lastHitAt = data.time;
      receiver = 1 - receiver;
      state.receiver = receiver;
      const next = players[receiver];
      next.controller.resetStroke();
      next.contact.paddleContact = false;
      next.command = true;
      state.phase = 'returning';
    }

    const p = data.qpos.subarray(ball.q, ball.q + 3);
    if (p[2] < 0.03 || p[0] < 0.05 || p[0] > opponentX - 0.05 || data.time - lastHitAt > 2.5) {
      state.phase = 'finished';
      for (const player of players) player.arm.goal.set(config.home);
    }
  }

  resetRound();
  return {
    mode: 'duel', data, ball, state, release, step,
    reset() {
      nextReceiver = 0;
      resetRound();
    },
    dispose() {
      for (const { controller } of players) controller.dispose();
      data.delete();
    },
  };
}
