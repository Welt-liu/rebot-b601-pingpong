export const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

export function objectId(mujoco, model, type, name) {
  const index = mujoco.mj_name2id(model, mujoco.mjtObj[`mjOBJ_${type}`].value, name);
  if (index < 0) throw new Error(`Missing MuJoCo ${type}: ${name}`);
  return index;
}

export function bindArm(mujoco, model, data, config, prefix = '') {
  const joints = config.joints.map((name) => objectId(mujoco, model, 'JOINT', prefix + name));
  const qpos = joints.map((joint) => model.jnt_qposadr[joint]);
  const qvel = joints.map((joint) => model.jnt_dofadr[joint]);
  const motors = config.joints.map((name) => objectId(mujoco, model, 'ACTUATOR', `${prefix}${name}_motor`));
  const paddleBody = objectId(mujoco, model, 'BODY', prefix + config.paddle);
  const goal = Float64Array.from(config.home);
  const drive = goal.slice();
  const gravity = new Float64Array(joints.length);
  const maxStep = config.targetRate * config.servoDt;

  qvel.forEach((address, i) => {
    model.dof_damping[address] += config.kd[i];
    model.dof_armature[address] = config.armature[i];
    model.dof_frictionloss[address] = 0.3;
  });

  return {
    qpos, qvel, paddleBody, goal, drive, motors,
    settleGravity() {
      qvel.forEach((address, i) => { gravity[i] = data.qfrc_bias[address]; });
    },
    setHome() {
      const positions = data.qpos;
      qpos.forEach((address, i) => { positions[address] = (config.initial ?? config.home)[i]; });
    },
    resetTargets() {
      goal.set(config.home);
      drive.set(config.home);
    },
    applyTorque() {
      const positions = data.qpos;
      const controls = data.ctrl;
      for (let i = 0; i < joints.length; i++) {
        const torque = config.kp[i] * (drive[i] - positions[qpos[i]]) + gravity[i];
        controls[motors[i]] = clamp(torque, -config.effort[i], config.effort[i]);
      }
    },
    advance() {
      for (let i = 0; i < joints.length; i++) drive[i] += clamp(goal[i] - drive[i], -maxStep, maxStep);
    },
  };
}
