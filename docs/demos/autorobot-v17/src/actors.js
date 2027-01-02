// Frozen six-actor browser runtime: ONNX Runtime Web (WASM, single thread) +
// exact source observation/action contracts (v15skills + v17 adapters).
import {
  ACTION_SCALE_RAD, DEFAULT_JOINT_POS, LO, HI, DPPC_L_M, DPPC_FRONT_X_M, DPPC_REAR_X_M,
  DPPC_H_MID_MIN, DPPC_H_MID_MAX, DPPC_PITCH_MIN_DEG, DPPC_PITCH_MAX_DEG,
  DPPC_H_FRONT_MIN, DPPC_H_FRONT_MAX, DPPC_H_REAR_MIN, DPPC_H_REAR_MAX,
  WALK_SLEW_LIN, WALK_SLEW_YAW, WALK_D_HALF, LIMITER_VLIM_RADPS, LIMITER_STEP_RAD,
  LIMITER_TARGET_MARGIN_RAD, RECOVERY_SLEW, RECOVERY_MARGIN, DISP_SCALE_M, DISP_CLIP,
  CONTROL_DT,
} from './constants.js';
import {
  f32, clamp, quatToMat, matMulVec, matTransposeVec, invRotQuat, quatNormalize,
  dot3, norm3,
} from './math.js';

const DEFAULT = new Float32Array(DEFAULT_JOINT_POS);
const LO_F = new Float32Array(LO), HI_F = new Float32Array(HI);
const LO_M = new Float32Array(12), HI_M = new Float32Array(12);
for (let i = 0; i < 12; i++) {
  LO_M[i] = f32(LO_F[i] + LIMITER_TARGET_MARGIN_RAD);
  HI_M[i] = f32(HI_F[i] - LIMITER_TARGET_MARGIN_RAD);
}
const LIMITER_STEP_F = f32(LIMITER_STEP_RAD);
const ACTION_SCALE_F = f32(ACTION_SCALE_RAD);

class OnnxActor {
  constructor(ort, session, name, obsDim) {
    this.ort = ort; this.session = session; this.name = name; this.obsDim = obsDim;
    this.inputName = session.inputNames[0];
    this.outputName = session.outputNames[0];
    this.buf = new Float32Array(obsDim);
    this.tensor = new ort.Tensor('float32', this.buf, [1, obsDim]);
    this.times = [];
    this.totalRuns = 0;
  }
  async run(obs) {
    // copy into reusable input buffer (allowing typed array or array)
    if (obs.length !== this.obsDim) throw new Error(`${this.name} obs len ${obs.length} != ${this.obsDim}`);
    for (let i = 0; i < this.obsDim; i++) this.buf[i] = obs[i];
    const t0 = performance.now();
    const out = await this.session.run({ [this.inputName]: this.tensor });
    const dt = performance.now() - t0;
    this.times.push(dt);
    this.totalRuns += 1;
    const data = out[this.outputName].data;
    const raw = new Float32Array(12);
    for (let i = 0; i < 12; i++) raw[i] = data[i];
    return raw;
  }
}

export async function createOnnxSessions(ort, manifest, modelsBaseUrl) {
  const sessions = {};
  const base = modelsBaseUrl.endsWith('/') ? modelsBaseUrl : modelsBaseUrl + '/';
  for (const [name, info] of Object.entries(manifest.actors)) {
    const url = new URL(`${name}.onnx`, base).href;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`failed to fetch ${name}.onnx: ${resp.status}`);
    const buf = await resp.arrayBuffer();
    const sess = await ort.InferenceSession.create(buf, {
      executionProviders: ['wasm'], graphOptimizationLevel: 'all',
    });
    if (sess.inputNames.length !== 1 || sess.outputNames.length !== 1) {
      throw new Error(`${name} unexpected IO names ${sess.inputNames}/${sess.outputNames}`);
    }
    const actor = new OnnxActor(ort, sess, name, info.obs_dim);
    // Warm up with zero observation and validate finite output.
    const zero = new Float32Array(info.obs_dim);
    const y = await actor.run(zero);
    if (!y.every(Number.isFinite)) throw new Error(`${name} nonfinite warmup output`);
    sessions[name] = actor;
  }
  return sessions;
}

// ------------------------------------------------------------------ shared feature codecs
export function walkObservation(st, delivered, prevAction) {
  // 49-D: base_lin_vel(3), base_ang_vel(3), projected_gravity(3), DPVC4,
  // joint_pos_rel(12), joint_vel(12), last_action(12)
  const obs = new Float32Array(49);
  let o = 0;
  for (let i = 0; i < 3; i++) obs[o++] = f32(st.root_lin_vel_b[i]);
  for (let i = 0; i < 3; i++) obs[o++] = f32(st.root_ang_vel_b[i]);
  for (let i = 0; i < 3; i++) obs[o++] = f32(st.projected_gravity_b[i]);
  const vx = delivered[0], vy = delivered[1], wz = delivered[2];
  const d = WALK_D_HALF;
  obs[o++] = f32(vx);
  obs[o++] = f32(vy + d * wz);
  obs[o++] = f32(vx);
  obs[o++] = f32(vy - d * wz);
  for (let i = 0; i < 12; i++) obs[o++] = f32(st.joint_pos[i] - DEFAULT[i]);
  for (let i = 0; i < 12; i++) obs[o++] = f32(st.joint_vel[i]);
  for (let i = 0; i < 12; i++) obs[o++] = f32(prevAction[i]);
  return obs;
}

function planeFrame(normal, headingYaw) {
  // Batched plane_frame_t for single env; normal assumed unit [0,0,1] on flat ground.
  const n = [normal[0], normal[1], normal[2]];
  const nn = Math.hypot(n[0], n[1], n[2]);
  n[0] /= nn; n[1] /= nn; n[2] /= nn;
  const h = [Math.cos(headingYaw), Math.sin(headingYaw), 0.0];
  const d = dot3(h, n);
  let x = [h[0] - d*n[0], h[1] - d*n[1], h[2] - d*n[2]];
  const nx = Math.hypot(x[0], x[1], x[2]);
  x = [x[0]/nx, x[1]/nx, x[2]/nx];
  let y = [n[1]*x[2]-n[2]*x[1], n[2]*x[0]-n[0]*x[2], n[0]*x[1]-n[1]*x[0]];
  const ny = Math.hypot(y[0], y[1], y[2]);
  y = [y[0]/ny, y[1]/ny, y[2]/ny];
  // columns x,y,n row-major
  return [x[0], y[0], n[0], x[1], y[1], n[1], x[2], y[2], n[2]];
}

export function dppcStateFeatures(st, prevAction, planeOrigin, planeNormal, headingYaw, cmdHf, cmdHr, anchorXy) {
  const q = st.root_quat_w;
  const Rbody = quatToMat(q);
  const Rplane = planeFrame(planeNormal, headingYaw);
  // R_rel = R_plane^T * R_body
  const Rrel = new Array(9);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    Rrel[3*i+j] = Rplane[i]*Rbody[j] + Rplane[3+i]*Rbody[3+j] + Rplane[6+i]*Rbody[6+j];
  }
  const psiErr = Math.atan2(Rrel[3], Rrel[0]);
  const rollErr = Math.atan2(Rrel[7], Rrel[8]);
  const pitchActual = Math.asin(clamp(Rrel[6], -1.0, 1.0));
  const betaCmd = Math.asin(clamp((cmdHf - cmdHr) / DPPC_L_M, -1.0, 1.0));
  const pitchErr = pitchActual - betaCmd;
  const rootPos = st.root_pos_w;
  const pfW = [rootPos[0] + Rbody[0]*DPPC_FRONT_X_M, rootPos[1] + Rbody[3]*DPPC_FRONT_X_M, rootPos[2] + Rbody[6]*DPPC_FRONT_X_M];
  const prW = [rootPos[0] + Rbody[0]*DPPC_REAR_X_M, rootPos[1] + Rbody[3]*DPPC_REAR_X_M, rootPos[2] + Rbody[6]*DPPC_REAR_X_M];
  const n = planeNormal;
  const hf = (pfW[0]-planeOrigin[0])*n[0] + (pfW[1]-planeOrigin[1])*n[1] + (pfW[2]-planeOrigin[2])*n[2];
  const hr = (prW[0]-planeOrigin[0])*n[0] + (prW[1]-planeOrigin[1])*n[1] + (prW[2]-planeOrigin[2])*n[2];
  const errF = hf - cmdHf, errR = hr - cmdHr;
  // R_plane^T * root_lin_vel_w (einsum "nji,nj->ni" with R_plane columns, but Rplane stored columns? Our Rplane row-major is [x0,y0,n0,...]
  // plane_frame_t returns stack([x,y,n], dim=-1): R_plane[i,j]=v_j[i]. Then "nji,nj->ni" = R_plane^T v.
  // Our Rplane is row-major with columns x,y,n -> same matrix; transpose vector multiply:
  const vLin = matTransposeVec(Rplane, st.root_lin_vel_w);
  const ax = anchorXy[0], ay = anchorXy[1];
  const ox = planeOrigin[0], oy = planeOrigin[1], oz = planeOrigin[2];
  const az = oz - (n[0]*(ax-ox) + n[1]*(ay-oy)) / Math.max(n[2], 1e-6);
  const dpW = [rootPos[0]-ax, rootPos[1]-ay, rootPos[2]-az];
  const driftT = matTransposeVec(Rplane, dpW).slice(0, 2);
  const nB = matTransposeVec(Rbody, n);
  // foot clearance above support plane minus radius
  const footClr = new Float32Array(4);
  const footContact = st.foot_contact;
  for (let i = 0; i < 4; i++) {
    const fp = [st.foot_pos_w[3*i], st.foot_pos_w[3*i+1], st.foot_pos_w[3*i+2]];
    const clr = ((fp[0]-planeOrigin[0])*n[0] + (fp[1]-planeOrigin[1])*n[1] + (fp[2]-planeOrigin[2])*n[2]) - 0.02284;
    footClr[i] = f32(clr);
  }
  const obs = new Float32Array(62);
  let o = 0;
  for (let i = 0; i < 3; i++) obs[o++] = f32(vLin[i] / 0.5);
  for (let i = 0; i < 3; i++) obs[o++] = f32(st.root_ang_vel_b[i] / 1.0);
  for (let i = 0; i < 3; i++) obs[o++] = f32(nB[i]);
  obs[o++] = f32(cmdHf / 0.30);
  obs[o++] = f32(cmdHr / 0.30);
  obs[o++] = f32(errF / 0.10);
  obs[o++] = f32(errR / 0.10);
  obs[o++] = f32(pitchErr / 0.20);
  obs[o++] = f32(rollErr / 0.20);
  obs[o++] = f32(psiErr / 0.20);
  obs[o++] = f32(driftT[0] / 0.20);
  obs[o++] = f32(driftT[1] / 0.20);
  for (let i = 0; i < 4; i++) obs[o++] = footContact[i] ? 1.0 : 0.0;
  for (let i = 0; i < 4; i++) obs[o++] = f32(clamp(footClr[i] / 0.10, -2.0, 2.0));
  for (let i = 0; i < 12; i++) obs[o++] = f32(st.joint_pos[i] - DEFAULT[i]);
  for (let i = 0; i < 12; i++) obs[o++] = f32(st.joint_vel[i] / 5.0);
  for (let i = 0; i < 12; i++) obs[o++] = f32(prevAction[i]);
  return {
    obs, h_front: hf, h_rear: hr, h_mid: 0.5*(hf+hr), err_front: errF, err_rear: errR,
    pitch: pitchActual, pitch_cmd: betaCmd, pitch_err: pitchErr, roll_err: rollErr,
    yaw_err: psiErr, heading_yaw: headingYaw, drift_t: driftT, v_h: vLin, n_b: nB,
    plane_frame: Rplane, R_body: Rbody, foot_clearance: footClr, foot_contact: footContact,
  };
}

export function dppcDomainViolation(hf, hr) {
  if (!Number.isFinite(hf) || !Number.isFinite(hr)) return 'nonfinite_height';
  const dh = hf - hr;
  if (Math.abs(dh) > DPPC_L_M) return 'abs_diff_exceeds_L';
  const beta = Math.asin(clamp(dh / DPPC_L_M, -1.0, 1.0));
  const hMid = 0.5 * (hf + hr);
  const bDeg = beta * 180.0 / Math.PI;
  if (hf < DPPC_H_FRONT_MIN || hf > DPPC_H_FRONT_MAX) return 'front_height_out_of_domain';
  if (hr < DPPC_H_REAR_MIN || hr > DPPC_H_REAR_MAX) return 'rear_height_out_of_domain';
  if (hMid < DPPC_H_MID_MIN || hMid > DPPC_H_MID_MAX) return 'mid_height_out_of_domain';
  if (bDeg < DPPC_PITCH_MIN_DEG || bDeg > DPPC_PITCH_MAX_DEG) return 'pitch_out_of_domain';
  return null;
}

function normQ(q, lo, hi) {
  const out = new Float32Array(12);
  for (let i = 0; i < 12; i++) out[i] = f32(f32(2.0 * f32(q[i] - lo[i])) / f32(hi[i] - lo[i]) - 1.0);
  return out;
}

export function frame45(quatXyzw, angVel, linVel, q, dq, prevTarget) {
  const quatN = quatNormalize(quatXyzw);
  const g = [0.0, 0.0, -1.0];
  const pG = invRotQuat(quatN, g);
  const pAng = invRotQuat(quatN, angVel);
  const pLin = invRotQuat(quatN, linVel);
  const nq = normQ(q, LO_F, HI_F);
  const nPrev = normQ(prevTarget, LO_F, HI_F);
  const f = new Float32Array(45);
  let o = 0;
  for (let i = 0; i < 3; i++) f[o++] = f32(pG[i]);
  for (let i = 0; i < 3; i++) f[o++] = f32(pAng[i] / 5.0);
  for (let i = 0; i < 3; i++) f[o++] = f32(pLin[i] / 2.0);
  for (let i = 0; i < 12; i++) f[o++] = nq[i];
  for (let i = 0; i < 12; i++) f[o++] = f32(dq[i] / 20.0);
  for (let i = 0; i < 12; i++) f[o++] = nPrev[i];
  return f;
}

// ------------------------------------------------------------------ WALK_DPVC adapter
export class WalkAdapter {
  constructor(actor) {
    this.actor = actor; this.skill_id = 'WALK_DPVC';
    this.prevAction = new Float32Array(12); // persists across re-entries (source adapter behavior)
    this.prevActionInit = true;
    this.delivered = new Float32Array(3);
    this.command = [0, 0, 0];
    this.lastInfo = {};
  }
  enter(st, command) {
    this.command = [Number(command[0]), Number(command[1]), Number(command[2])];
    this.delivered = new Float32Array(3);
    this.lastInfo = {};
    return { skill: this.skill_id, target: this.command.slice(), delivered: [0,0,0] };
  }
  updateCommand(command, st) {
    this.command = [Number(command[0]), Number(command[1]), Number(command[2])];
    return { skill: this.skill_id, target: this.command.slice() };
  }
  async infer(st) {
    const target = this.command;
    const dv = [target[0]-this.delivered[0], target[1]-this.delivered[1], target[2]-this.delivered[2]];
    const linStep = WALK_SLEW_LIN * CONTROL_DT;
    const yawStep = WALK_SLEW_YAW * CONTROL_DT;
    const dlin = Math.hypot(dv[0], dv[1]);
    const scale = Math.min(linStep / Math.max(dlin, 1e-9), 1.0);
    const newlin = [this.delivered[0] + dv[0]*scale, this.delivered[1] + dv[1]*scale];
    const neww = this.delivered[2] + clamp(dv[2], -yawStep, yawStep);
    this.delivered = new Float32Array([f32(newlin[0]), f32(newlin[1]), f32(neww)]);
    const obs = walkObservation(st, this.delivered, this.prevAction);
    const raw = await this.actor.run(obs);
    this.prevAction = new Float32Array(raw);
    const out = new Float32Array(12);
    for (let i = 0; i < 12; i++) out[i] = f32(DEFAULT[i] + f32(ACTION_SCALE_F * raw[i]));
    this.lastInfo = { delivered_twist: new Float32Array(this.delivered), obs, raw: new Float32Array(raw) };
    return out;
  }
  deliveredTwist() { return new Float32Array(this.delivered); }
}

// ------------------------------------------------------------------ KEEP_POSE C03-B adapter
export class KeepPoseAdapter {
  constructor(actor) {
    this.actor = actor; this.skill_id = 'KEEP_POSE';
    this.prevAction = new Float32Array(12);
    this.qRequest = new Float32Array(12);
    this.qApplied = new Float32Array(12);
    this.lastPrevChannel = new Float32Array(12);
    this.cmdHf = 0; this.cmdHr = 0;
    this.headingYaw = 0; this.anchorXy = new Float32Array(2);
    this.inTolSteps = 0; this.succeeded = false; this.elapsedSteps = 0;
    this.lastInfo = {};
  }
  activate(st, command) {
    if (!Array.isArray(command) && typeof command.length !== 'number') return { accepted: false, reason: 'invalid_arity' };
    if (command.length !== 2) return { accepted: false, reason: 'invalid_arity' };
    const hf = Number(command[0]), hr = Number(command[1]);
    const reason = dppcDomainViolation(hf, hr);
    if (reason !== null) return { accepted: false, reason };
    this.cmdHf = hf; this.cmdHr = hr;
    // _init_prev_action then q_applied from physical prev_joint_target if supplied
    if (st.applied_target !== undefined && st._has_prev_joint_target) {
      const pj = st.applied_target;
      for (let i = 0; i < 12; i++) this.prevAction[i] = f32((pj[i] - DEFAULT[i]) / ACTION_SCALE_F);
      for (let i = 0; i < 12; i++) this.qApplied[i] = f32(pj[i]);
    } else {
      for (let i = 0; i < 12; i++) this.qApplied[i] = f32(DEFAULT[i] + f32(ACTION_SCALE_F * this.prevAction[i]));
    }
    this.qRequest = new Float32Array(this.qApplied);
    for (let i = 0; i < 12; i++) this.lastPrevChannel[i] = f32(f32(this.qApplied[i] - DEFAULT[i]) / ACTION_SCALE_F);
    const R = quatToMat(st.root_quat_w);
    this.headingYaw = Math.atan2(R[3], R[0]);
    this.anchorXy = new Float32Array([st.root_pos_w[0], st.root_pos_w[1]]);
    this.inTolSteps = 0; this.succeeded = false; this.elapsedSteps = 0;
    this.lastInfo = {};
    return { skill: this.skill_id, accepted: true, command: [hf, hr],
             captured_heading: this.headingYaw,
             captured_anchor_xy: Array.from(this.anchorXy),
             prior_applied_target: Array.from(this.qApplied) };
  }
  enter(st, command) { return this.activate(st, command); }
  updateCommand(command, st) {
    if (command.length !== 2) return { skill: this.skill_id, accepted: false, reason: 'invalid_arity' };
    const hf = Number(command[0]), hr = Number(command[1]);
    const reason = dppcDomainViolation(hf, hr);
    if (reason !== null) return { skill: this.skill_id, accepted: false, reason };
    this.cmdHf = hf; this.cmdHr = hr;
    this.inTolSteps = 0; this.succeeded = false; this.elapsedSteps = 0;
    return { skill: this.skill_id, accepted: true, command: [hf, hr], heading_anchor_preserved: true };
  }
  _obs(st) {
    const planeO = [0, 0, 0], planeN = [0, 0, 1];
    const feats = dppcStateFeatures(st, this.lastPrevChannel, planeO, planeN, this.headingYaw,
                                    this.cmdHf, this.cmdHr, this.anchorXy);
    return feats;
  }
  async infer(st) {
    const feats = this._obs(st);
    const raw = await this.actor.run(feats.obs);
    const qReq = new Float32Array(12), qPrev = this.qApplied;
    for (let i = 0; i < 12; i++) qReq[i] = f32(DEFAULT[i] + f32(ACTION_SCALE_F * raw[i]));
    const qApp = new Float32Array(12);
    for (let i = 0; i < 12; i++) {
      const diff = f32(qReq[i] - qPrev[i]);
      const delta = clamp(diff, -LIMITER_STEP_F, LIMITER_STEP_F);
      const cand = f32(qPrev[i] + delta);
      qApp[i] = clamp(cand, LO_M[i], HI_M[i]);
    }
    this.qRequest = new Float32Array(qReq);
    this.qApplied = new Float32Array(qApp);
    for (let i = 0; i < 12; i++) this.lastPrevChannel[i] = f32(f32(qApp[i] - DEFAULT[i]) / ACTION_SCALE_F);
    this.prevAction = new Float32Array(raw);
    this.elapsedSteps += 1;
    const speed = Math.hypot(...st.root_lin_vel_w);
    const drift = Math.hypot(feats.drift_t[0], feats.drift_t[1]);
    const inTol = (Math.abs(feats.err_front) <= 0.03 && Math.abs(feats.err_rear) <= 0.03
      && Math.abs(feats.pitch_err * 180/Math.PI) <= 5.0
      && Math.abs(feats.roll_err * 180/Math.PI) <= 5.0
      && Math.abs(feats.yaw_err * 180/Math.PI) <= 5.0
      && speed <= 0.05 && drift <= 0.05);
    this.inTolSteps = inTol ? this.inTolSteps + 1 : 0;
    if (this.inTolSteps >= 25) this.succeeded = true;
    this.lastInfo = { status_code: this.succeeded ? 1 : 0, h_front: feats.h_front, h_rear: feats.h_rear,
      err_front: feats.err_front, err_rear: feats.err_rear, pitch_deg: feats.pitch*180/Math.PI,
      roll_deg: feats.roll_err*180/Math.PI, yaw_err_deg: feats.yaw_err*180/Math.PI,
      speed_mps: speed, drift_m: drift, foot_contact: st.foot_contact,
      q_request: new Float32Array(qReq), q_applied: new Float32Array(qApp),
      obs: feats.obs, raw: new Float32Array(raw), feats };
    return qApp;
  }
}

// ------------------------------------------------------------------ RECOVER_* adapters (135-D)
export class RecoveryAdapter {
  constructor(poseKey, actor) {
    this.poseKey = poseKey; this.actor = actor; this.skill_id = 'RECOVER';
    this.lo = LO_F; this.hi = HI_F; this.slew = RECOVERY_SLEW; this.margin = RECOVERY_MARGIN;
    this.prev = new Float32Array(12);
    this.hist = new Float32Array(135); // 3 frames oldest..newest
    this.lastAction = null;
  }
  resetState(st) {
    const q = st.joint_pos;
    for (let i = 0; i < 12; i++) {
      this.prev[i] = clamp(q[i], LO_F[i] + this.margin, HI_F[i] - this.margin);
    }
    let finite = true; for (let i = 0; i < 12; i++) if (!Number.isFinite(this.prev[i])) finite = false;
    if (!finite) for (let i = 0; i < 12; i++) this.prev[i] = 0.5 * (LO_F[i] + HI_F[i]);
    const f = frame45(st.root_quat_w, st.root_ang_vel_w, st.root_lin_vel_w, q, st.joint_vel, this.prev);
    for (let k = 0; k < 3; k++) this.hist.set(f, 45*k);
    this.lastAction = null;
    return { hist_shape: [3, 45], prev_applied_target: Array.from(this.prev) };
  }
  enter(st, command, ctx) { return { skill: this.skill_id, pose: this.poseKey, ...this.resetState(st) }; }
  async infer(st) {
    if (!this.hist) this.resetState(st);
    const raw = await this.actor.run(this.hist);
    const requested = new Float32Array(12), applied = new Float32Array(12);
    for (let i = 0; i < 12; i++) {
      requested[i] = f32(LO_F[i] + f32(f32(raw[i] + 1.0) * f32(0.5 * f32(HI_F[i] - LO_F[i]))));
    }
    for (let i = 0; i < 12; i++) {
      const p = clamp(this.prev[i], LO_F[i] + this.margin, HI_F[i] - this.margin);
      const loBound = Math.max(LO_F[i] + this.margin, p - this.slew);
      const hiBound = Math.min(HI_F[i] - this.margin, p + this.slew);
      applied[i] = clamp(requested[i], loBound, hiBound);
    }
    this.prev = new Float32Array(applied);
    this.lastAction = { normalized_action: new Float32Array(raw),
      requested_target: requested, applied_target: applied };
    return applied;
  }
  observePostPhysics(stPost, appliedTarget) {
    const f = frame45(stPost.root_quat_w, stPost.root_ang_vel_w, stPost.root_lin_vel_w,
                      stPost.joint_pos, stPost.joint_vel, appliedTarget);
    this.hist.copyWithin(0, 45);
    this.hist.set(f, 90);
    this.prev = new Float32Array(appliedTarget);
    return f;
  }
}

// ------------------------------------------------------------------ RECOVERY_STABILIZE adapter (137-D)
export class StabilizeAdapter {
  constructor(actor) {
    this.actor = actor; this.skill_id = 'RECOVERY_STABILIZE';
    this.lo = LO_F; this.hi = HI_F; this.slew = RECOVERY_SLEW; this.margin = RECOVERY_MARGIN;
    this.hist = new Float32Array(135);
    this.prev = new Float32Array(12);
    this.anchor = new Float32Array(2);
    this.initialized = false;
    this.lastInfo = {};
  }
  _frameFromProprio(st, prevTarget) {
    return frame45(st.root_quat_w, st.root_ang_vel_w, st.root_lin_vel_w,
                   st.joint_pos, st.joint_vel, prevTarget);
  }
  enter(st, cmd, ctx) {
    const history = cmd.history_frames;
    if (history && history.length === 135) {
      for (let i = 0; i < 135; i++) this.hist[i] = f32(history[i]);
    } else {
      const hf = this._frameFromProprio(st, cmd.prev_applied_target_rad);
      for (let k = 0; k < 3; k++) this.hist.set(hf, 45*k);
    }
    for (let i = 0; i < 12; i++) this.prev[i] = f32(cmd.prev_applied_target_rad[i]);
    this.anchor[0] = f32(cmd.com_anchor_xy_local_m[0]);
    this.anchor[1] = f32(cmd.com_anchor_xy_local_m[1]);
    this.initialized = true;
    this.lastInfo = {};
    return { initialized: true, prev_target_rad: Array.from(this.prev),
             com_anchor_xy_local_m: Array.from(this.anchor), hist_shape: [3, 45],
             obs_dim: 137, control_dt_s: 0.02, slew_rad_per_tick: this.slew, margin_rad: this.margin,
             mode: 'stabilize_r3_137d' };
  }
  _displacement(quatRaw, comRaw, anchorRaw) {
    const clean = (x, posinf, neginf) => {
      if (Number.isNaN(x)) return 0.0;
      if (x === Infinity) return posinf;
      if (x === -Infinity) return neginf;
      return x;
    };
    let q = [0,1,2,3].map(i => clean(quatRaw[i], 0.0, 0.0));
    let qn = Math.hypot(q[0], q[1], q[2], q[3]);
    if (!(qn >= 1e-9)) qn = 1e-9;
    q = q.map(v => v / qn);
    const com = [clean(comRaw[0], 10.0, -10.0), clean(comRaw[1], 10.0, -10.0)];
    const anc = [clean(anchorRaw[0], 10.0, -10.0), clean(anchorRaw[1], 10.0, -10.0)];
    const x=q[0], y=q[1], z=q[2], w=q[3];
    const yaw = Math.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z));
    const c = Math.cos(yaw), s = Math.sin(yaw);
    const vx = anc[0] - com[0], vy = anc[1] - com[1];
    let f0 = (vx*c + vy*s) / DISP_SCALE_M;
    let f1 = (vx*(-s) + vy*c) / DISP_SCALE_M;
    const cleanF = x => {
      if (Number.isNaN(x)) return 0.0;
      if (x === Infinity || x > DISP_CLIP) return DISP_CLIP;
      if (x === -Infinity || x < -DISP_CLIP) return -DISP_CLIP;
      return x;
    };
    return [clamp(cleanF(f0), -DISP_CLIP, DISP_CLIP), clamp(cleanF(f1), -DISP_CLIP, DISP_CLIP)];
  }
  observation(quat, com) {
    const disp = this._displacement(quat, com, this.anchor);
    const obs = new Float32Array(137);
    obs.set(this.hist, 0);
    obs[135] = f32(disp[0]); obs[136] = f32(disp[1]);
    return { obs, disp };
  }
  async infer(st) {
    if (!this.initialized) throw new Error('StabilizeAdapter infer before enter');
    const { obs, disp } = this.observation(st.root_quat_w, st.com_xy_local_m);
    const raw = await this.actor.run(obs);
    const req = new Float32Array(12), applied = new Float32Array(12);
    for (let i = 0; i < 12; i++) {
      req[i] = f32(LO_F[i] + f32(f32(raw[i] + 1.0) * f32(0.5 * f32(HI_F[i] - LO_F[i]))));
    }
    const used = new Float32Array(this.prev);
    for (let i = 0; i < 12; i++) {
      const p = clamp(this.prev[i], LO_F[i] + this.margin, HI_F[i] - this.margin);
      const loBound = Math.max(LO_F[i] + this.margin, p - this.slew);
      const hiBound = Math.min(HI_F[i] - this.margin, p + this.slew);
      applied[i] = clamp(req[i], loBound, hiBound);
    }
    this.prev = new Float32Array(applied);
    const com = st.com_xy_local_m;
    this.lastInfo = {
      target_rad: Array.from(applied), applied_target_rad: Array.from(applied),
      requested_target_rad: Array.from(req), normalized_action: Array.from(raw),
      prev_target_used_rad: Array.from(used), displacement_features: disp,
      displacement_m: Math.hypot(this.anchor[0]-com[0], this.anchor[1]-com[1]),
      observation_dim: 137, control_dt_s: 0.02, mode: 'stabilize_r3_137d',
      obs, raw: new Float32Array(raw),
    };
    return applied;
  }
  observePostPhysics(stPost, appliedTarget, comPost) {
    const f = frame45(stPost.root_quat_w, stPost.root_ang_vel_w, stPost.root_lin_vel_w,
                      stPost.joint_pos, stPost.joint_vel, appliedTarget);
    this.hist.copyWithin(0, 45);
    this.hist.set(f, 90);
    this.prev = new Float32Array(appliedTarget);
  }
}
