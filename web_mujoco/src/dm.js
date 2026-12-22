import { clamp } from './arm.js';

// Scratch 120 observes motor angles. MuJoCo integrates the links, while the
// J2/J3 rotors follow tools/dm_identify/closed_mj.cc at the same 0.5 ms step.
export function bindDmDrive(model, data, config, arm) {
  const { twoMass: p, physicsDt: h, servoDt, kp, kd, effort } = config;
  const { qpos, qvel, drive, motors } = arm;
  const angle = Float64Array.from(config.initial);
  const omega = new Float64Array(angle.length);
  const previous = drive.slice();
  const sampled = angle.slice();
  const velocity = new Float64Array(angle.length);
  const alpha = servoDt / (servoDt + 1 / (2 * Math.PI * 40));
  const inertia = [0, p.J2_armature, p.J3_armature];
  const stiffness = [0, p.J2_stiffness, p.J3_stiffness];
  const damping = [0, p.J2_coupling_damping, p.J3_coupling_damping];

  for (let i = 1; i <= 3; i++) {
    const j = qvel[i];
    model.dof_armature[j] = i === 3 ? p.J4_armature : 0;
    model.dof_damping[j] = p[`J${i + 1}_damping`] + (i === 3 ? kd[i] : 0);
    model.dof_frictionloss[j] = p[`J${i + 1}_friction_Nm`];
  }

  function applyTorque(step) {
    const fraction = clamp(p.delay_ms * 0.001 / h - step, 0, 1);
    const positions = data.qpos;
    const speeds = data.qvel;
    const controls = data.ctrl;
    for (let i = 0; i < angle.length; i++) {
      const flexible = i === 1 || i === 2;
      const q = positions[qpos[i]], v = speeds[qvel[i]];
      const pos = flexible ? angle[i] : q;
      const viscous = kd[i] * (flexible ? omega[i] : v);
      let torque = clamp(kp[i] * (drive[i] - pos) - viscous, -effort[i], effort[i]);
      if (i >= 1 && i <= 3 && fraction > 0) {
        const last = clamp(kp[i] * (previous[i] - pos) - viscous, -effort[i], effort[i]);
        torque += fraction * (last - torque);
      }
      if (flexible) {
        const load = stiffness[i] * (pos - q) + damping[i] * (omega[i] - v);
        omega[i] += h * (torque - load) / inertia[i];
        angle[i] += h * omega[i];
        controls[motors[i]] = load;
      } else {
        // MuJoCo already applies the rigid axes' velocity feedback implicitly.
        controls[motors[i]] = torque + viscous;
      }
    }
  }

  return {
    angle, velocity, applyTorque,
    preload() {
      for (let i = 1; i <= 2; i++) data.qpos[qpos[i]] -= data.qfrc_bias[qvel[i]] / stiffness[i];
    },
    beginServo() {
      previous.set(drive);
      arm.advance();
    },
    endServo() {
      for (let i = 0; i < angle.length; i++) {
        if (i !== 1 && i !== 2) angle[i] = data.qpos[qpos[i]];
        velocity[i] += alpha * ((angle[i] - sampled[i]) / servoDt - velocity[i]);
      }
      sampled.set(angle);
    },
    captureReset() {
      const start = angle.slice(), speed = omega.slice(), filtered = velocity.slice();
      return () => {
        angle.set(start);
        sampled.set(start);
        omega.set(speed);
        velocity.set(filtered);
        previous.set(config.home);
      };
    },
  };
}
