// Browser MuJoCo WASM session matching autorobot_v17/sim2sim/session.py and actuator.py.
import {
  CONTROL_DT, PHYSICS_DT, DECIMATION, JOINT_NAMES, FOOT_NAMES, DEFAULT_JOINT_POS,
  LO, HI, JOINT_EFFORT_LIMITS, JOINT_VEL_LIMITS, SATURATION_EFFORT, MOTOR_KP, MOTOR_KD,
  FOOT_RADIUS_M, HARD_JOINT_LIMIT_TOL_RAD, SEVERE_BODY_CONTACT_N, SEVERE_LEG_CONTACT_N,
  SEVERE_IMPACT_FORCE_N, OUT_OF_ARENA_RADIUS_M, MIN_ROOT_HEIGHT_M, MAX_ROOT_HEIGHT_M,
  TORQUE_SATURATION_FRACTION, TORQUE_SATURATION_TICK_FRACTION_MAX, FLAG_NAMES,
} from './constants.js';
import { f32, clamp, quatToMat, matTransposeVec, matMulVec, rotX, matToQuatXYZW, quatNormalize } from './math.js';

const { sin, cos, sqrt, abs, atan2, acos, hypot, PI, max, min } = Math;

// Exact JS transcription of dc_motor_torque_np using FP32 rounding at each operation.
const F32 = {
  el: new Float32Array(JOINT_EFFORT_LIMITS),
  vl: new Float32Array(JOINT_VEL_LIMITS),
  se: new Float32Array(SATURATION_EFFORT),
  velAtEffort: new Float32Array(12),
  kp: f32(MOTOR_KP), kd: f32(MOTOR_KD), one: f32(1.0), negOne: f32(-1.0), zero: f32(0.0),
};
for (let i = 0; i < 12; i++) {
  // np.float32(1.0) + el / se then * vl (float32 arithmetic)
  const ratio = f32(F32.el[i] / F32.se[i]);
  const sum = f32(F32.one + ratio);
  F32.velAtEffort[i] = f32(F32.vl[i] * sum);
}
export function dcMotorTorque(q, dq, target, out = null) {
  const o = out || new Float32Array(12);
  for (let i = 0; i < 12; i++) {
    const qi = f32(q[i]), dqi = f32(dq[i]), ti = f32(target[i]);
    const el = F32.el[i], vl = F32.vl[i], se = F32.se[i];
    const velAt = F32.velAtEffort[i];
    // computed = f32(kp) * (target - q) - f32(kd) * dq  (float32 elementwise)
    const diff = f32(ti - qi);
    const term1 = f32(F32.kp * diff);
    const term2 = f32(F32.kd * dqi);
    const computed = f32(term1 - term2);
    const dqC = clamp(dqi, -velAt, velAt);
    const ratio = f32(dqC / vl);
    const top = f32(se * f32(F32.one - ratio));
    const bottom = f32(se * f32(F32.negOne - ratio));
    const maxEff = min(top, el);
    const minEff = max(bottom, f32(-el));
    o[i] = clamp(computed, minEff, maxEff);
  }
  return o;
}

const BODY_NAMES_EXPECTED = [
  'base', 'Head_upper', 'Head_lower',
  'FL_hip', 'FL_thigh', 'FL_calf', 'FL_foot',
  'FR_hip', 'FR_thigh', 'FR_calf', 'FR_foot',
  'RL_hip', 'RL_thigh', 'RL_calf', 'RL_foot',
  'RR_hip', 'RR_thigh', 'RR_calf', 'RR_foot',
];

function f32v(a) { return new Float32Array(a); }

export class PhysicsSession {
  constructor(mujoco, model) {
    this.mj = mujoco;
    this.model = model;
    this.data = new mujoco.MjData(model);
    this.jointNames = JOINT_NAMES.slice();
    this.footNames = FOOT_NAMES.slice();
    this.mjt = mujoco.mjtObj;
    // Joint addresses by name
    this.jntId = {}; this.qposAdr = {}; this.dofAdr = {};
    for (const n of this.jointNames) {
      const j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT.value, n);
      if (j < 0) throw new Error(`joint ${n} missing in MJCF`);
      this.jntId[n] = j;
      this.qposAdr[n] = model.jnt_qposadr[j];
      this.dofAdr[n] = model.jnt_dofadr[j];
    }
    this.actId = {};
    for (let i = 0; i < 12; i++) {
      const n = this.jointNames[i];
      const [leg, seg] = n.replace('_joint', '').split('_');
      const aname = `act_${leg}_${seg}`;
      const a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR.value, aname);
      if (a < 0) throw new Error(`actuator ${aname} missing in MJCF`);
      this.actId[n] = a;
    }
    this.baseBody = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY.value, 'base');
    const rootJoint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT.value, 'root');
    this.rootQpos = model.jnt_qposadr[rootJoint];
    this.rootDof = model.jnt_dofadr[rootJoint];
    // body names in MJCF id order excluding world (0)
    this.bodyNames = [];
    this.mjBody = {};
    for (let i = 1; i < model.nbody; i++) {
      const nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY.value, i);
      this.bodyNames.push(nm); this.mjBody[nm] = i;
    }
    const sortedActual = this.bodyNames.slice().sort();
    const sortedExp = BODY_NAMES_EXPECTED.slice().sort();
    if (JSON.stringify(sortedActual) !== JSON.stringify(sortedExp)) {
      throw new Error(`body name mismatch: ${this.bodyNames}`);
    }
    this.bodyId = {};
    this.bodyNames.forEach((n, i) => { this.bodyId[n] = i; }); // local index 0..18 (native convention)
    const loc = n => this.bodyId[n];
    this._footIds = this.footNames.map(loc);
    this._notFootIds = this.bodyNames.map((n, i) => n !== undefined && !this.footNames.includes(n) ? i : -1).filter(i => i >= 0);
    this._baseHeadIds = ['base', 'Head_upper', 'Head_lower'].filter(n => n in this.bodyId).map(loc);
    this._legIds = this.bodyNames.map((n, i) => (n.endsWith('_hip') || n.endsWith('_thigh') || n.endsWith('_calf')) ? i : -1).filter(i => i >= 0);
    this._backSupportIds = ['base', 'Head_upper', 'Head_lower', 'radar', 'front_camera', 'imu'].filter(n => n in this.bodyId).map(loc);
    this._headAuxIds = ['Head_upper', 'Head_lower', 'radar', 'front_camera', 'imu'].filter(n => n in this.bodyId).map(loc);
    // Geoms named per native contract.
    this._robotGeoms = new Set(); this._wallGeoms = new Set(); this._floorGeoms = new Set();
    this._allContactGeoms = [];
    for (let g = 0; g < model.ngeom; g++) {
      const nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM.value, g) || '';
      if (nm.startsWith('wall_')) { this._wallGeoms.add(g); this._allContactGeoms.push(g); }
      else if (nm === 'floor') { this._floorGeoms.add(g); this._allContactGeoms.push(g); }
      else if (nm.startsWith('col_')) { this._robotGeoms.add(g); this._allContactGeoms.push(g); }
    }
    this.lo = f32v(LO); this.hi = f32v(HI);
    this.effortLimits = f32v(JOINT_EFFORT_LIMITS);
    this.defaultJointPos = f32v(DEFAULT_JOINT_POS);
    this.envOrigin = f32v([0, 0, 0]);
    this.envOriginZ = 0.0;
    let mass = 0;
    for (let i = 1; i < model.nbody; i++) mass += model.body_mass[i];
    this.totalMass = mass;
    this.weightN = mass * 9.81;
    this.masses = new Float32Array(model.nbody - 1);
    for (let i = 1; i < model.nbody; i++) this.masses[i - 1] = model.body_mass[i];
    // reusable buffers
    this._jp = new mujoco.DoubleBuffer(3 * model.nv);
    this._jr = new mujoco.DoubleBuffer(3 * model.nv);
    this._f6 = new mujoco.DoubleBuffer(6);
    this._torqueBuf = new Float32Array(12);
    this._ctrlBuf = new Float64Array(12);
    // mutable session state
    this.tick = 0; this.stepTicks = 0; this.satTicks = 0;
    this.admissibleLatch = false; this.startValid = false; this.frictionReadback = 1.0;
    this.lastAppliedTarget = new Float32Array(12);
    this.motorTorqueLast = new Float32Array(12);
    this._qNp = new Float64Array(12); this._dqNp = new Float64Array(12);
    this._bf = new Float64Array(19 * 3);
    this.setFriction(1.0);
    this._zeroState();
  }

  _zeroState() {
    const m = this.model, d = this.data;
    for (let i = 0; i < m.nq; i++) d.qpos[i] = m.qpos0[i];
    for (let i = 0; i < m.nv; i++) d.qvel[i] = 0.0;
    this.mj.mj_forward(m, d);
  }

  setFriction(mu) {
    mu = Number(mu);
    if (!Number.isFinite(mu) || mu <= 0.0) throw new Error(`invalid friction ${mu}`);
    const m = this.model;
    for (const g of this._allContactGeoms) {
      m.geom_friction[3*g] = mu;
      m.geom_friction[3*g + 1] = 0.005;
      m.geom_friction[3*g + 2] = 0.0001;
      m.geom_condim[g] = 3;
    }
    let sum = 0;
    for (const g of this._allContactGeoms) sum += m.geom_friction[3*g];
    this.frictionReadback = sum / this._allContactGeoms.length;
    return { requested: mu, shapes: this._allContactGeoms.length, mean: this.frictionReadback,
             min: mu, max: mu };
  }

  jointPosNp() {
    const out = this._qNp, qpos = this.data.qpos;
    for (let i = 0; i < 12; i++) out[i] = qpos[this.qposAdr[this.jointNames[i]]];
    return out;
  }
  jointVelNp() {
    const out = this._dqNp, qvel = this.data.qvel;
    for (let i = 0; i < 12; i++) out[i] = qvel[this.dofAdr[this.jointNames[i]]];
    return out;
  }

  _applyState(rootPos, rootQuatXyzw, linVelW, angVelW, jointPos, jointVel) {
    const m = this.model, d = this.data;
    let q = [rootQuatXyzw[0], rootQuatXyzw[1], rootQuatXyzw[2], rootQuatXyzw[3]];
    const qn = Math.hypot(q[0], q[1], q[2], q[3]);
    const inv = 1.0 / Math.max(qn, 1e-12);
    q = q.map(v => v * inv);
    for (let i = 0; i < m.nq; i++) d.qpos[i] = 0.0;
    for (let i = 0; i < m.nv; i++) d.qvel[i] = 0.0;
    const rq = this.rootQpos, rd = this.rootDof;
    d.qpos[rq] = rootPos[0]; d.qpos[rq+1] = rootPos[1]; d.qpos[rq+2] = rootPos[2];
    d.qpos[rq+3] = q[3]; d.qpos[rq+4] = q[0]; d.qpos[rq+5] = q[1]; d.qpos[rq+6] = q[2];
    for (let i = 0; i < 12; i++) {
      const n = this.jointNames[i];
      d.qpos[this.qposAdr[n]] = jointPos[i];
      d.qvel[this.dofAdr[n]] = jointVel[i];
    }
    const R = quatToMat(q);
    d.qvel[rd] = linVelW[0]; d.qvel[rd+1] = linVelW[1]; d.qvel[rd+2] = linVelW[2];
    // free joint angular velocity is local body frame: R^T * ang_world
    const ab = matTransposeVec(R, angVelW);
    d.qvel[rd+3] = ab[0]; d.qvel[rd+4] = ab[1]; d.qvel[rd+5] = ab[2];
    this.mj.mj_forward(m, d);
  }

  _resetControllerTarget(qTarget) {
    for (let i = 0; i < 12; i++) this.lastAppliedTarget[i] = f32(qTarget[i]);
    this.motorTorqueLast.fill(0.0);
  }

  _substep(target) {
    const q = this.jointPosNp(), dq = this.jointVelNp();
    const tau = dcMotorTorque(q, dq, target, this._torqueBuf);
    const ctrl = this.data.ctrl;
    for (let i = 0; i < 12; i++) {
      ctrl[this.actId[this.jointNames[i]]] = tau[i];
      this.motorTorqueLast[i] = f32(tau[i]);
    }
    this.mj.mj_step(this.model, this.data);
  }

  _controlStepPhysics(target) {
    for (let k = 0; k < DECIMATION; k++) this._substep(target);
    this.mj.mj_forward(this.model, this.data);
  }

  _jointXyzVelW(bodyLocalIds) {
    const m = this.model, d = this.data, nv = m.nv;
    const qvel = d.qvel;
    const out = [];
    for (const lid of bodyLocalIds) {
      const bid = lid + 1; // local body id +1 is MJCF body id (world=0)
      const xp = [d.xpos[3*bid], d.xpos[3*bid+1], d.xpos[3*bid+2]];
      this.mj.mj_jac(m, d, this._jp, this._jr, xp, bid);
      // GetView must be fetched after each call: WASM memory growth detaches older views.
      const jp = this._jp.GetView();
      let vx = 0, vy = 0, vz = 0;
      for (let j = 0; j < nv; j++) { vx += jp[j] * qvel[j]; vy += jp[nv + j] * qvel[j]; vz += jp[2*nv + j] * qvel[j]; }
      out.push([vx, vy, vz]);
    }
    return out;
  }

  _contactBodyForces() {
    const m = this.model, d = this.data;
    const bf = this._bf; bf.fill(0.0);
    let wallMax = 0.0;
    const ncon = d.ncon | 0;
    const contacts = d.contact;
    for (let ci = 0; ci < ncon; ci++) {
      const c = contacts.get(ci);
      const g1 = c.geom1 | 0, g2 = c.geom2 | 0;
      const b1 = m.geom_bodyid[g1] | 0, b2 = m.geom_bodyid[g2] | 0;
      const isR1 = b1 > 0, isR2 = b2 > 0;
      if (!isR1 && !isR2) { c.delete && c.delete(); continue; }
      this.mj.mj_contactForce(m, d, ci, this._f6);
      const f6 = this._f6.GetView();
      const fr = c.frame;
      // f_w = frame.T @ f6[:3]; frame row-major (3x3)
      const fw0 = fr[0]*f6[0] + fr[3]*f6[1] + fr[6]*f6[2];
      const fw1 = fr[1]*f6[0] + fr[4]*f6[1] + fr[7]*f6[2];
      const fw2 = fr[2]*f6[0] + fr[5]*f6[1] + fr[8]*f6[2];
      if (isR2 && b2 - 1 < 19) {
        const o = 3*(b2-1); bf[o] += fw0; bf[o+1] += fw1; bf[o+2] += fw2;
      }
      if (isR1 && b1 - 1 < 19) {
        const o = 3*(b1-1); bf[o] -= fw0; bf[o+1] -= fw1; bf[o+2] -= fw2;
      }
      if ((this._wallGeoms.has(g1) && isR2) || (this._wallGeoms.has(g2) && isR1)) {
        const mag = Math.hypot(fw0, fw1, fw2);
        if (mag > wallMax) wallMax = mag;
      }
      c.delete && c.delete();
    }
    return { bf, wallMax };
  }

  measure() {
    const m = this.model, d = this.data;
    const qNp = this.jointPosNp(), dqNp = this.jointVelNp();
    const q = new Float32Array(qNp), dq = new Float32Array(dqNp);
    const rq = this.rootQpos;
    const pos = [d.qpos[rq], d.qpos[rq+1], d.qpos[rq+2]];
    const qw = [d.qpos[rq+3], d.qpos[rq+4], d.qpos[rq+5], d.qpos[rq+6]]; // wxyz
    const quat = [qw[1], qw[2], qw[3], qw[0]]; // xyzw
    const R = quatToMat(quat);
    // root velocity at base body origin via Jacobian
    const nv = m.nv, qvel = d.qvel;
    const bidBase = this.baseBody;
    const xpBase = [d.xpos[3*bidBase], d.xpos[3*bidBase+1], d.xpos[3*bidBase+2]];
    this.mj.mj_jac(m, d, this._jp, this._jr, xpBase, bidBase);
    const jp = this._jp.GetView(), jr = this._jr.GetView();
    let lwx=0,lwy=0,lwz=0, awx=0,awy=0,awz=0;
    for (let j = 0; j < nv; j++) {
      const vj = qvel[j];
      lwx += jp[j]*vj; lwy += jp[nv+j]*vj; lwz += jp[2*nv+j]*vj;
      awx += jr[j]*vj; awy += jr[nv+j]*vj; awz += jr[2*nv+j]*vj;
    }
    const linW = [lwx, lwy, lwz], angW = [awx, awy, awz];
    const linB = matTransposeVec(R, linW), angB = matTransposeVec(R, angW);
    const pgB = matTransposeVec(R, [0, 0, -1.0]);
    // feet
    const footMj = this.footNames.map(n => this.mjBody[n]);
    const footPos = new Float32Array(12);
    for (let i = 0; i < 4; i++) {
      const b = footMj[i];
      footPos[3*i] = f32(d.xpos[3*b]); footPos[3*i+1] = f32(d.xpos[3*b+1]); footPos[3*i+2] = f32(d.xpos[3*b+2]);
    }
    const footVelArr = this._jointXyzVelW(this._footIds);
    const footVel = new Float32Array(12);
    for (let i = 0; i < 4; i++) { footVel[3*i]=f32(footVelArr[i][0]); footVel[3*i+1]=f32(footVelArr[i][1]); footVel[3*i+2]=f32(footVelArr[i][2]); }
    // contact forces
    const { bf, wallMax } = this._contactBodyForces();
    const bfNorm = new Float32Array(19);
    for (let i = 0; i < 19; i++) bfNorm[i] = f32(Math.hypot(bf[3*i], bf[3*i+1], bf[3*i+2]));
    const footForce = new Float32Array(12);
    for (let i = 0; i < 4; i++) {
      const b = this._footIds[i];
      footForce[3*i]=f32(bf[3*b]); footForce[3*i+1]=f32(bf[3*b+1]); footForce[3*i+2]=f32(bf[3*b+2]);
    }
    const footContact = new Array(4);
    for (let i = 0; i < 4; i++) footContact[i] = Math.hypot(footForce[3*i], footForce[3*i+1], footForce[3*i+2]) > 1.0;
    // clearance: world z - 0 - FOOT_RADIUS_M
    const clearance = new Float32Array(4);
    for (let i = 0; i < 4; i++) clearance[i] = f32(footPos[3*i+2] - FOOT_RADIUS_M);
    // mass-weighted whole-body COM from body inertial COM positions xipos
    const comW = [0, 0, 0]; let msum = 0;
    for (let b = 1; b < m.nbody; b++) {
      const mb = m.body_mass[b];
      comW[0] += d.xipos[3*b] * mb; comW[1] += d.xipos[3*b+1] * mb; comW[2] += d.xipos[3*b+2] * mb;
      msum += mb;
    }
    comW[0] /= Math.max(msum, 1e-12); comW[1] /= Math.max(msum, 1e-12); comW[2] /= Math.max(msum, 1e-12);
    const comLocal = [comW[0], comW[1], comW[2]];
    // tau_last = motor_torque_last (already float32)
    const tauLast = this.motorTorqueLast;
    let tauFinite = true;
    for (let i = 0; i < 12; i++) if (!Number.isFinite(tauLast[i])) { tauFinite = false; break; }
    const allFinite = qNp.every(Number.isFinite) && dqNp.every(Number.isFinite) && quat.every(Number.isFinite)
      && pos.every(Number.isFinite) && linW.every(Number.isFinite) && angB.every(Number.isFinite)
      && Array.from(footPos).every(Number.isFinite) && tauFinite && Array.from(bf).every(Number.isFinite);
    const stateFinite = allFinite && abs(Math.hypot(quat[0], quat[1], quat[2], quat[3]) - 1.0) < 1e-3;
    let nonfootForce = 0, maxNonfoot = 0, legForce = 0, headAux = 0, backSupport = 0;
    for (const b of this._notFootIds) { const v = bfNorm[b]; nonfootForce += v; if (v > maxNonfoot) maxNonfoot = v; }
    for (const b of this._legIds) if (bfNorm[b] > legForce) legForce = bfNorm[b];
    for (const b of this._headAuxIds) if (bfNorm[b] > headAux) headAux = bfNorm[b];
    for (const b of this._backSupportIds) backSupport += bfNorm[b];
    const baseForce = bfNorm[this.bodyId['base']];
    let bodyForce = 0;
    for (let i = 0; i < 19; i++) if (bfNorm[i] > bodyForce) bodyForce = bfNorm[i];
    const bodyForces = new Float32Array(57);
    for (let i = 0; i < 57; i++) bodyForces[i] = f32(bf[i]);
    const st = {
      root_pos_w: new Float32Array(pos), root_quat_w: new Float32Array(quat),
      root_lin_vel_w: new Float32Array(linW), root_lin_vel_b: new Float32Array(linB),
      root_ang_vel_b: new Float32Array(angB), root_ang_vel_w: new Float32Array(angW),
      projected_gravity_b: new Float32Array(pgB),
      joint_pos: q, joint_vel: dq,
      foot_pos_w: footPos, foot_vel_w: footVel, foot_force_w: footForce,
      foot_contact: footContact, foot_surface_clearance: clearance,
      body_forces: bodyForces, body_force_norm: bfNorm,
      motor_torque: new Float32Array(tauLast),
      base_contact_force_n: f32(baseForce), wall_contact_force_n: f32(wallMax),
      nonfoot_force: f32(nonfootForce), max_nonfoot_force_n: f32(maxNonfoot),
      back_support_force: f32(backSupport), head_aux_force: f32(headAux),
      leg_force: f32(legForce), body_force: f32(bodyForce),
      env_origin: this.envOrigin, env_origin_z: this.envOriginZ,
      local_pos: new Float32Array(pos),
      state_finite: stateFinite, quat: new Float32Array(quat),
      ang_vel_w: new Float32Array(angW), lin_vel_w: new Float32Array(linW),
      com_xy_local_m: new Float32Array([f32(comLocal[0]), f32(comLocal[1])]),
      com_xy_local: new Float32Array([f32(comLocal[0]), f32(comLocal[1])]),
      com_w: new Float32Array(comW), com_local_xyz: new Float32Array(comLocal),
      body_mass: new Float32Array(this.masses), total_mass: f32(this.totalMass),
      weight_measured_n: f32(this.weightN),
      _not_foot_ids: this._notFootIds, _foot_ids: this._footIds,
      _base_head_ids: this._baseHeadIds, _leg_ids: this._legIds, _head_aux_ids: this._headAuxIds,
    };
    return st;
  }

  computeFlags(st) {
    const q = st.joint_pos;
    const bufferTicks = Math.max(1, this.stepTicks | 0);
    const tauFrac = this.satTicks / bufferTicks;
    const flags = {};
    flags.finite = !st.state_finite;
    let bh = 0; for (const b of this._baseHeadIds) if (st.body_force_norm[b] > bh) bh = st.body_force_norm[b];
    flags.severe_base_head = this._baseHeadIds.length ? (bh > SEVERE_BODY_CONTACT_N) : false;
    flags.severe_leg = st.leg_force > SEVERE_LEG_CONTACT_N;
    flags.severe_impact = st.body_force > SEVERE_IMPACT_FORCE_N;
    let jl = false;
    for (let i = 0; i < 12; i++) if (q[i] < this.lo[i] - HARD_JOINT_LIMIT_TOL_RAD || q[i] > this.hi[i] + HARD_JOINT_LIMIT_TOL_RAD) { jl = true; break; }
    flags.joint_limit = jl;
    flags.out_of_arena_radius = Math.hypot(st.local_pos[0], st.local_pos[1]) > OUT_OF_ARENA_RADIUS_M;
    flags.out_of_arena_low_z = st.local_pos[2] < MIN_ROOT_HEIGHT_M;
    flags.out_of_arena_high_z = st.local_pos[2] > MAX_ROOT_HEIGHT_M;
    flags.torque_sat_fraction = tauFrac > TORQUE_SATURATION_TICK_FRACTION_MAX;
    let anyFlag = false, bits = 0;
    for (let i = 0; i < FLAG_NAMES.length; i++) {
      const v = !!flags[FLAG_NAMES[i]];
      if (v) { anyFlag = true; bits |= (1 << i); }
    }
    let satTick = false;
    for (let i = 0; i < 12; i++) if (Math.abs(st.motor_torque[i]) >= TORQUE_SATURATION_FRACTION * this.effortLimits[i]) { satTick = true; break; }
    const safe = !!(st.state_finite && !flags.severe_base_head && !flags.severe_leg && !flags.severe_impact && !flags.joint_limit
      && !flags.out_of_arena_radius && !flags.out_of_arena_low_z && !flags.out_of_arena_high_z
      && tauFrac <= TORQUE_SATURATION_TICK_FRACTION_MAX);
    return { flags, any_flag: anyFlag, flag_bits: bits, safe, sat_tick: satTick, flag_names: FLAG_NAMES.slice() };
  }

  classifyAndValidateStart(st, safetyNow) {
    const q = st.root_quat_w;
    const x=q[0], y=q[1], z=q[2], w=q[3];
    const up = 1.0 - 2.0 * (x*x + y*y);
    const tilt = Math.acos(clamp(up, -1.0, 1.0)) * 180 / PI;
    const sideDot = 2.0 * (y*z + w*x);
    const lin = Math.hypot(...st.root_lin_vel_w);
    const ang = Math.hypot(...st.root_ang_vel_b);
    let maxjv = 0; for (let i = 0; i < 12; i++) maxjv = max(maxjv, abs(st.joint_vel[i]));
    const nonfoot = st.nonfoot_force, backSupport = st.back_support_force;
    const gyroOk = lin < 0.12 && ang < 0.6 && maxjv < 1.0;
    const safe = !!(safetyNow && st.state_finite);
    const cands = [];
    if (tilt >= 165.0 && backSupport > 1.0) cands.push('back');
    if (tilt >= 75.0 && tilt <= 105.0 && sideDot < -0.5 && nonfoot > 1.0) cands.push('side_left');
    if (tilt >= 75.0 && tilt <= 105.0 && sideDot > 0.5 && nonfoot > 1.0) cands.push('side_right');
    const actualClass = cands.length === 1 ? cands[0] : null;
    const valid = !!(actualClass !== null && gyroOk && safe);
    return { actual_class: actualClass, candidate_classes: cands, valid_start: valid,
      gyro_ok: gyroOk, safe_now: safe, tilt_deg: tilt, side_dot: sideDot,
      lin_speed: lin, ang_speed: ang, max_joint_vel: maxjv, nonfoot_force: nonfoot,
      back_support_force: backSupport };
  }

  _resetSafeNow(st, f0) {
    const fl = f0.flags;
    return !!(st.state_finite && !fl.severe_base_head && !fl.severe_leg && !fl.severe_impact
      && !fl.joint_limit && !fl.out_of_arena_radius && !fl.out_of_arena_low_z && !fl.out_of_arena_high_z);
  }

  resetFallenRequest(req) {
    const pose = String(req.pose);
    const rollDeg = Number(req.roll_deg);
    const q = Float64Array.from(req.q_rad);
    const friction = Number(req.friction ?? 1.0);
    const settleTicks = Number(req.settle_ticks ?? 75);
    const R = rotX(rollDeg * PI / 180.0);
    const quat = matToQuatXYZW(R);
    const zDrop = pose.startsWith('side') ? 0.20 : 0.12;
    this.setFriction(friction);
    this._applyState([0, 0, zDrop], quat, [0,0,0], [0,0,0], q, new Array(12).fill(0));
    const qHold = new Float64Array(12);
    for (let i = 0; i < 12; i++) qHold[i] = clamp(q[i], LO[i] + 0.02, HI[i] - 0.02);
    this._resetControllerTarget(qHold);
    this._applyState([0, 0, zDrop], quat, [0,0,0], [0,0,0], q, new Array(12).fill(0));
    for (let i = 0; i < Math.max(1, settleTicks); i++) this._controlStepPhysics(qHold);
    this.stepTicks = 0; this.satTicks = 0; this.tick = 0;
    this._resetControllerTarget(qHold);
    const st = this.measure();
    st.applied_target = new Float32Array(this.lastAppliedTarget);
    const f0 = this.computeFlags(st);
    const safeNow = this._resetSafeNow(st, f0);
    const cls = this.classifyAndValidateStart(st, safeNow);
    this.startValid = cls.valid_start;
    this.admissibleLatch = !!(this.startValid && safeNow);
    st.flags_out = f0;
    st.safe_tick = f0.safe && st.state_finite;
    st.flags_zero = !f0.any_flag;
    st.admissible_latch = this.admissibleLatch;
    st.step_ticks = this.stepTicks; st.sat_ticks = this.satTicks;
    st.start_classification = cls;
    st.requested_pose = req.pose;
    st.requested_pose_matches_actual = (cls.actual_class === req.pose);
    st.start_valid = this.startValid;
    st.initial_admissible = this.admissibleLatch;
    st.friction_requested = friction; st.friction_readback = this.frictionReadback;
    st.settle_ticks = settleTicks; st.settle_duration_s = settleTicks * CONTROL_DT;
    return st;
  }

  resetStanding(rootZ = 0.30, yaw = 0.0, settleTicks = 40, friction = 1.0) {
    const q = Float64Array.from(DEFAULT_JOINT_POS);
    const R = [Math.cos(yaw), -Math.sin(yaw), 0, Math.sin(yaw), Math.cos(yaw), 0, 0, 0, 1];
    const quat = matToQuatXYZW(R);
    this.setFriction(friction);
    this._applyState([0, 0, rootZ], quat, [0,0,0], [0,0,0], q, new Array(12).fill(0));
    const qHold = new Float64Array(12);
    for (let i = 0; i < 12; i++) qHold[i] = clamp(q[i], LO[i] + 0.02, HI[i] - 0.02);
    this._resetControllerTarget(qHold);
    this._applyState([0, 0, rootZ], quat, [0,0,0], [0,0,0], q, new Array(12).fill(0));
    for (let i = 0; i < Math.max(0, settleTicks); i++) this._controlStepPhysics(qHold);
    this.stepTicks = 0; this.satTicks = 0; this.tick = 0;
    this._resetControllerTarget(qHold);
    const st = this.measure();
    st.applied_target = new Float32Array(this.lastAppliedTarget);
    const f0 = this.computeFlags(st);
    const fl = f0.flags;
    const safeNow = !!(st.state_finite && !fl.severe_base_head && !fl.severe_leg && !fl.severe_impact
      && !fl.joint_limit && !fl.out_of_arena_radius);
    this.startValid = true; this.admissibleLatch = safeNow;
    st.flags_out = f0; st.safe_tick = f0.safe && st.state_finite; st.flags_zero = !f0.any_flag;
    st.admissible_latch = this.admissibleLatch; st.step_ticks = 0; st.sat_ticks = 0;
    st.start_valid = true; st.initial_admissible = this.admissibleLatch;
    st.friction_requested = friction; st.friction_readback = this.frictionReadback;
    st.diagnostic_reset = 'isolated stable flat stand';
    return st;
  }

  resetSnapshot(posLocal, quatXyzw, linVelW, angVelB, jointPos, jointVel = null,
                prevTarget = null, friction = 1.0, settleTicks = 0) {
    const q = Float64Array.from(jointPos);
    const dq = jointVel === null ? new Array(12).fill(0) : Float64Array.from(jointVel);
    const quat = quatNormalize(quatXyzw);
    const R = quatToMat(quat);
    const angW = matMulVec(R, angVelB);
    this.setFriction(friction);
    this._applyState(posLocal, quat, linVelW, angW, q, dq);
    const prev = Float64Array.from(prevTarget === null ? DEFAULT_JOINT_POS : prevTarget);
    this._resetControllerTarget(prev);
    for (let i = 0; i < Math.max(0, settleTicks); i++) this._controlStepPhysics(prev);
    this.stepTicks = 0; this.satTicks = 0; this.tick = 0;
    const st = this.measure();
    st.applied_target = new Float32Array(this.lastAppliedTarget);
    const f0 = this.computeFlags(st);
    st.flags_out = f0; st.safe_tick = f0.safe && st.state_finite; st.flags_zero = !f0.any_flag;
    st.admissible_latch = true; st.step_ticks = 0; st.sat_ticks = 0;
    st.start_valid = true; st.initial_admissible = true;
    st.friction_requested = friction; st.friction_readback = this.frictionReadback;
    st.diagnostic_reset = 'explicit snapshot';
    this.startValid = true; this.admissibleLatch = true;
    return st;
  }

  step(targetAbs) {
    // targetAbs expected Float32Array/Float64Array/array of length 12.
    const tgt = new Float64Array(12);
    for (let i = 0; i < 12; i++) {
      const v = f32(targetAbs[i]);
      if (!Number.isFinite(v)) throw new Error('Nonfinite joint target');
      tgt[i] = v;
    }
    this._controlStepPhysics(tgt);
    for (let i = 0; i < 12; i++) this.lastAppliedTarget[i] = f32(tgt[i]);
    this.tick += 1;
    const st = this.measure();
    st.applied_target = new Float32Array(this.lastAppliedTarget);
    st.abi_max_abs_err = 0.0;
    let satNow = false;
    for (let i = 0; i < 12; i++) if (abs(st.motor_torque[i]) >= TORQUE_SATURATION_FRACTION * this.effortLimits[i]) { satNow = true; break; }
    this.stepTicks += 1;
    if (satNow) this.satTicks += 1;
    const f = this.computeFlags(st);
    const safeTick = !!(f.safe && st.state_finite);
    this.admissibleLatch = !!(this.admissibleLatch && safeTick);
    st.flags_out = f;
    st.safe_tick = safeTick;
    st.flags_zero = !f.any_flag;
    st.admissible_latch = this.admissibleLatch;
    st.step_ticks = this.stepTicks;
    st.sat_ticks = this.satTicks;
    return st;
  }

  // Render snapshot of body world transforms, read directly from the live MjData.
  bodyTransform(bodyName) {
    const bid = this.mjBody[bodyName];
    const d = this.data;
    const xp = [d.xpos[3*bid], d.xpos[3*bid+1], d.xpos[3*bid+2]];
    const xq = [d.xquat[4*bid+1], d.xquat[4*bid+2], d.xquat[4*bid+3], d.xquat[4*bid]]; // wxyz -> xyzw
    return { pos: xp, quatXyzw: xq };
  }
  dispose() {
    try { this._jp.delete(); this._jr.delete(); this._f6.delete(); } catch (e) {}
    try { this.data.delete && this.data.delete(); } catch (e) {}
  }
}
