const GRAVITY = 9.81;

export function createBalance({ config, data, ball, paddleBody, goal, state }) {
  const { gains, home, wrist, tiltInverse, policyDt, paddleRadius } = config;
  const integral = [0, 0];
  const tilt = [0, 0];
  const tiltSpeed = [0, 0];
  const offset = [0, 0];
  const previousOffset = [0, 0];
  let height = 0;
  let tracking = false;

  function readBall() {
    const p = data.qpos;
    const c = data.xpos;
    const r = data.xmat;
    const n = [r[paddleBody * 9 + 2], r[paddleBody * 9 + 5], r[paddleBody * 9 + 8]];
    const d = n.map((_, i) => p[ball.q + i] - c[paddleBody * 3 + i]);
    height = d.reduce((sum, value, i) => sum + value * n[i], 0);
    offset[0] = d[0] - height * n[0];
    offset[1] = d[1] - height * n[1];
  }

  function command() {
    readBall();
    const nearSurface = height > 0 && height < config.ballRadius + 0.012;
    const target = offset.map((value, axis) => {
      if (!nearSurface) return 0;
      const velocity = tracking ? (value - previousOffset[axis]) / policyDt : 0;
      if (Math.hypot(...offset) < gains.i_zone) {
        integral[axis] = Math.min(gains.i_max, Math.max(-gains.i_max, integral[axis] + value * policyDt));
      }
      return -(gains.kp * value + gains.kd * velocity + gains.ki * integral[axis]) / (gains.roll * GRAVITY);
    });
    tracking = nearSurface;
    previousOffset[0] = offset[0];
    previousOffset[1] = offset[1];
    const scale = Math.min(1, gains.max_tilt / Math.hypot(...target));
    const substeps = Math.ceil(policyDt / 0.005);
    const dt = policyDt / substeps;
    for (let i = 0; i < substeps; i++) {
      for (let axis = 0; axis < 2; axis++) {
        const accel = 400 * (target[axis] * scale - tilt[axis]) - 40 * tiltSpeed[axis];
        tiltSpeed[axis] += Math.min(gains.tilt_amax, Math.max(-gains.tilt_amax, accel)) * dt;
        tiltSpeed[axis] = Math.min(gains.tilt_vmax, Math.max(-gains.tilt_vmax, tiltSpeed[axis]));
        tilt[axis] += tiltSpeed[axis] * dt;
      }
    }
    wrist.forEach((joint, i) => {
      goal[joint] = home[joint] + tiltInverse[i][0] * tilt[0] + tiltInverse[i][1] * tilt[1];
    });
  }

  function update(dt) {
    readBall();
    state.offset = Math.hypot(...offset);
    if (height < -0.01 || state.offset > paddleRadius + 0.015) return true;
    state.centered = state.offset < 0.01 && height < config.ballRadius + 0.005 ? state.centered + dt : 0;
    state.bestCentered = Math.max(state.bestCentered, state.centered);
    return false;
  }

  return {
    command,
    update,
    reset() {
      integral.fill(0);
      tilt.fill(0);
      tiltSpeed.fill(0);
      tracking = false;
    },
  };
}
