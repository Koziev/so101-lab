// Pure helpers ported from autorobot_v17 r11/r12/metrics/logic modules.
import {
  CONTROL_DT, LO, HI, DEFAULT_JOINT_POS, DETECTOR, P4_GUARD_CFG, OLD_R1_FOUR_PAW_CFG,
  ARC_CFG, FALL_DETECTOR_CFG, C15_TARGET, DPPC_L_M, DPPC_FRONT_X_M, DPPC_REAR_X_M,
  FOOT_RADIUS_M, C15_FOOT_RADIUS_M, HEAD_X_M, HEAD_Y_M, HEAD_Z_M, REAR_PIVOT_M,
  FLAG_NAMES,
} from './constants.js';
import { f32, clamp, quatToMat, matMulVec, matTransposeVec, dot3, norm3 } from './math.js';
export { expectedArcYawRad, expectedArcPathLenM, rampedIntegral } from './arc.js';

const DEG = 180 / Math.PI;

export function makeV15State(st, session, prevJointTarget = null) {
  const out = {
    root_pos_w: st.root_pos_w, root_quat_w: st.root_quat_w,
    root_lin_vel_w: st.root_lin_vel_w, root_ang_vel_b: st.root_ang_vel_b,
    root_lin_vel_b: st.root_lin_vel_b, projected_gravity_b: st.projected_gravity_b,
    joint_pos: st.joint_pos, joint_vel: st.joint_vel,
    foot_pos_w: st.foot_pos_w, foot_contact: st.foot_contact,
    plane_origin_w: st.env_origin, plane_normal: [0, 0, 1],
    foot_surface_clearance: st.foot_surface_clearance,
  };
  if (prevJointTarget !== null && prevJointTarget !== undefined) {
    out.prev_joint_target = prevJointTarget;
    out.applied_target = prevJointTarget;
    out._has_prev_joint_target = true;
  }
  return out;
}

export function torsoHeightsR11(st) {
  const rootPos = st.root_pos_w, q = st.root_quat_w;
  const R = quatToMat(q);
  const origin = st.env_origin;
  const pf = [rootPos[0] + R[0]*DPPC_FRONT_X_M, rootPos[1] + R[3]*DPPC_FRONT_X_M, rootPos[2] + R[6]*DPPC_FRONT_X_M];
  const pr = [rootPos[0] + R[0]*DPPC_REAR_X_M, rootPos[1] + R[3]*DPPC_REAR_X_M, rootPos[2] + R[6]*DPPC_REAR_X_M];
  const n = [0, 0, 1];
  const hf = (pf[0]-origin[0])*n[0] + (pf[1]-origin[1])*n[1] + (pf[2]-origin[2])*n[2];
  const hr = (pr[0]-origin[0])*n[0] + (pr[1]-origin[1])*n[1] + (pr[2]-origin[2])*n[2];
  const pitch = Math.asin(clamp((hf - hr) / 0.40, -1.0, 1.0)) * DEG;
  return { h_front: hf, h_rear: hr, h_mid: 0.5*(hf+hr), pitch_deg: pitch,
           root_height_m: rootPos[2] - origin[2] };
}

// dppc_state_features + pose_metrics from metrics.py
export function poseMetrics(st, dppcFeaturesFn, cmdHf, cmdHr, headingYaw, anchorXy, targetName) {
  const zeros = new Float32Array(12);
  const feats = dppcFeaturesFn(st, zeros, [0,0,0], [0,0,1], headingYaw, cmdHf, cmdHr, anchorXy);
  const speed = Math.hypot(...st.root_lin_vel_w);
  const drift = Math.hypot(feats.drift_t[0], feats.drift_t[1]);
  const baseF = st.base_contact_force_n;
  const weight = st.weight_measured_n ?? 147.3;
  const pitchCmdDeg = Math.asin(clamp((cmdHf - cmdHr) / 0.40, -1.0, 1.0)) * DEG;
  const actualPitchDeg = feats.pitch * DEG;
  const sitAllowed = (pitchCmdDeg > 22.0) && (actualPitchDeg > 12.0);
  const baseContactAllowed = !!(sitAllowed && baseF < 0.80 * weight);
  const legContact = st.leg_force ?? 0.0;
  const headAuxContact = st.head_aux_force ?? 0.0;
  let nonfootMax = 0;
  for (const bid of st._not_foot_ids) if (st.body_force_norm[bid] > nonfootMax) nonfootMax = st.body_force_norm[bid];
  const hMid = 0.5 * (feats.h_front + feats.h_rear);
  // up = R_body[:,2] dot plane_normal [0,0,1] = R[8]
  const up = clamp(feats.R_body[8], -1.0, 1.0);
  const tilt = Math.acos(up) * DEG;
  const out = {
    target_name: targetName,
    h_front: feats.h_front, h_rear: feats.h_rear, h_mid: hMid,
    cmd_h_front: cmdHf, cmd_h_rear: cmdHr,
    err_front: feats.err_front, err_rear: feats.err_rear,
    pitch_deg: actualPitchDeg, pitch_cmd_deg: pitchCmdDeg,
    pitch_err_deg: feats.pitch_err * DEG, roll_err_deg: feats.roll_err * DEG,
    yaw_err_deg: feats.yaw_err * DEG, speed_mps: speed, anchor_drift_m: drift,
    base_contact_force_n: baseF, weight_n: weight, base_contact_allowed: baseContactAllowed,
    leg_contact_force_n: legContact, head_aux_contact_force_n: headAuxContact,
    max_nonfoot_contact_force_n: nonfootMax, tilt_deg: tilt,
    foot_contact: Array.from(st.foot_contact).map(x => !!x),
    all_four_paws: st.foot_contact.every(x => !!x),
  };
  const inTol = (Math.abs(out.err_front) <= 0.03 && Math.abs(out.err_rear) <= 0.03
    && Math.abs(out.pitch_err_deg) <= 5.0 && Math.abs(out.roll_err_deg) <= 5.0
    && Math.abs(out.yaw_err_deg) <= 5.0 && out.speed_mps <= 0.05
    && out.anchor_drift_m <= 0.05);
  const isSit = !!(targetName === 'SIT' || ((cmdHf - cmdHr) / 0.40 > Math.sin(22.0 * Math.PI / 180.0)));
  let contactOk;
  if (isSit) contactOk = (headAuxContact <= 1.0 && legContact <= 1.0 && ((baseF <= 1.0) || baseContactAllowed));
  else contactOk = (baseF <= 1.0 && nonfootMax <= 1.0 && legContact <= 1.0 && headAuxContact <= 1.0);
  const safePose = (hMid > 0.10 && tilt <= 60.0 && Math.abs(out.pitch_deg) <= 60.0
    && st.wall_contact_force_n <= 1.0 && !!st.state_finite);
  out.in_tol = !!inTol; out.contact_ok = !!contactOk; out.safe_pose = !!safePose;
  out.pose_ok = !!(inTol && contactOk && safePose);
  return out;
}

export function c15Metrics(st, prevTarget = null, comXy = null, anchorXy = null) {
  const q = st.joint_pos, dq = st.joint_vel, quat = st.root_quat_w;
  const qGoal = C15_TARGET.q_goal, pawGoal = C15_TARGET.paw_goal;
  let qDevMax = 0, sq = 0;
  for (let i = 0; i < 12; i++) { const e = q[i] - qGoal[i]; qDevMax = Math.max(qDevMax, Math.abs(e)); sq += e*e; }
  const qRmse = Math.sqrt(sq / 12);
  const R = quatToMat(quat);
  let pawErrMax = 0; const pawErr = [];
  const rootPos = st.root_pos_w;
  for (let i = 0; i < 4; i++) {
    const rel = [st.foot_pos_w[3*i]-rootPos[0], st.foot_pos_w[3*i+1]-rootPos[1], st.foot_pos_w[3*i+2]-rootPos[2]];
    const local = matTransposeVec(R, rel); // R^T rel
    const g = pawGoal[i];
    const e = Math.hypot(local[0]-g[0], local[1]-g[1], local[2]-g[2]);
    pawErr.push(e); if (e > pawErrMax) pawErrMax = e;
  }
  const h = st.local_pos[2], hErr = Math.abs(h - C15_TARGET.h_star);
  const up = clamp(1.0 - 2.0*(quat[0]*quat[0] + quat[1]*quat[1]), -1.0, 1.0);
  const tiltDeg = Math.acos(up) * DEG;
  const lin = Math.hypot(...st.root_lin_vel_w), ang = Math.hypot(...st.root_ang_vel_b);
  let maxDq = 0; for (let i = 0; i < 12; i++) maxDq = Math.max(maxDq, Math.abs(dq[i]));
  let footBottomMax = -Infinity;
  for (let i = 0; i < 4; i++) footBottomMax = Math.max(footBottomMax, st.foot_pos_w[3*i+2] - C15_FOOT_RADIUS_M);
  let td = null;
  if (prevTarget !== null && st.applied_target !== undefined) {
    let mx = 0; for (let i = 0; i < 12; i++) mx = Math.max(mx, Math.abs(st.applied_target[i] - prevTarget[i]));
    td = mx;
  }
  let ok = (qDevMax <= 0.15 && qRmse <= 0.10 && pawErrMax <= 0.06 && footBottomMax <= 0.03
    && hErr <= 0.03 && tiltDeg <= 10.0 && lin < 0.10 && ang < 0.50 && maxDq <= 0.50);
  if (td !== null) ok = ok && (td <= 0.24);
  const out = { q_dev_max: qDevMax, q_rmse: qRmse, paw_err_max: pawErrMax,
    paw_err_by_paw: pawErr, h_err: hErr, h, tilt_deg: tiltDeg, lin_speed: lin,
    ang_speed: ang, max_joint_speed: maxDq, foot_bottom_max: footBottomMax,
    target_delta: td, terminal_tick_ok: !!ok };
  if (comXy !== null && anchorXy !== null) {
    out.com_displacement_m = Math.hypot(comXy[0]-anchorXy[0], comXy[1]-anchorXy[1]);
  }
  return out;
}

export function evaluateStabilizeReadyR11(st, cfg, weightN, drift2s, phaseR2Ok, bodyNames, extraFlagsZero) {
  const q = st.joint_pos, dq = st.joint_vel, quat = st.root_quat_w;
  const up = clamp(1.0 - 2.0*(quat[0]*quat[0] + quat[1]*quat[1]), -1.0, 1.0);
  const tiltDeg = Math.acos(up) * DEG;
  const lin = Math.hypot(...st.root_lin_vel_w), ang = Math.hypot(...st.root_ang_vel_b);
  let maxDq = 0; for (let i = 0; i < 12; i++) maxDq = Math.max(maxDq, Math.abs(dq[i]));
  const footFzUp = [0,0,0,0];
  for (let i = 0; i < 4; i++) footFzUp[i] = Math.max(0.0, st.foot_force_w[3*i+2]);
  const loadThr = Math.max(cfg.min_per_paw_load_n ?? 1.0, (cfg.per_paw_load_fraction_of_weight ?? 0.05) * weightN);
  const loadedMask = [0,0,0,0]; let nLoaded = 0, totalFz = 0;
  for (let i = 0; i < 4; i++) {
    const ld = footFzUp[i] >= loadThr && !!st.foot_contact[i];
    loadedMask[i] = ld; if (ld) nLoaded++;
    totalFz += footFzUp[i];
  }
  const totalFrac = totalFz / Math.max(1e-9, weightN);
  const bfn = st.body_force_norm;
  const nfIds = st._not_foot_ids;
  let maxNf = 0, totalNf = 0, topBodyId = null;
  if (nfIds.length) {
    for (const bid of nfIds) { const v = bfn[bid]; totalNf += v; if (v > maxNf) { maxNf = v; topBodyId = bid; } }
  }
  const minClr = Math.min(...st.foot_surface_clearance);
  const rootH = st.local_pos[2];
  const driftOk = !!(drift2s !== null && Number.isFinite(drift2s) && drift2s <= (cfg.max_root_xy_drift_2s_m ?? 0.05));
  let finQ = true, finDq = true, finQat = true, finLin = true, finAng = true, finFz = true;
  for (let i = 0; i < 12; i++) { if (!Number.isFinite(q[i])) finQ = false; if (!Number.isFinite(dq[i])) finDq = false; }
  for (let i = 0; i < 4; i++) if (!Number.isFinite(footFzUp[i])) finFz = false;
  for (let i = 0; i < 4; i++) if (!Number.isFinite(quat[i])) finQat = false;
  for (let i = 0; i < 3; i++) { if (!Number.isFinite(st.root_lin_vel_w[i])) finLin = false; if (!Number.isFinite(st.root_ang_vel_b[i])) finAng = false; }
  const measuredFin = !!(st.state_finite && finFz && finQ && finDq && finQat && finLin && finAng && Number.isFinite(minClr));
  const safeTick = !!st.safe_tick;
  const admissible = !!st.admissible_latch;
  const flagsZero = !!st.flags_zero && !!extraFlagsZero;
  const checks = {
    measured: measuredFin,
    tilt_ok: tiltDeg < (cfg.tilt_max_deg ?? 20.0),
    all_four_paws_loaded: nLoaded === 4,
    total_foot_support_ok: totalFrac >= (cfg.min_total_foot_vertical_fraction_of_weight ?? 0.80),
    lin_speed_ok: lin < (cfg.root_linear_speed_max_mps ?? 0.10),
    ang_speed_ok: ang < (cfg.root_angular_speed_max_radps ?? 0.50),
    joint_speed_ok: maxDq <= (cfg.max_joint_speed_radps ?? 0.50),
    drift_2s_ok: driftOk,
    nonfoot_total_ok: totalNf <= (cfg.max_nonfoot_total_force_fraction_of_weight ?? 0.25) * weightN,
    nonfoot_single_ok: maxNf <= (cfg.max_nonfoot_single_body_force_fraction_of_weight ?? 0.25) * weightN,
    penetration_ok: minClr >= (cfg.min_foot_surface_clearance_m ?? -0.015),
    r2_tick_safe: !!(safeTick && admissible && flagsZero),
    phase_r2_ok: !!phaseR2Ok,
  };
  return { pass: Object.values(checks).every(Boolean), checks,
    tilt_deg: tiltDeg, lin_speed: lin, ang_speed: ang, max_joint_speed: maxDq,
    root_height_m: rootH, root_xy_drift_2s_m: drift2s,
    foot_vertical_forces_n: footFzUp, per_paw_threshold_n: loadThr,
    loaded_paws: nLoaded, loaded_mask: loadedMask, total_foot_vertical_n: totalFz,
    total_foot_vertical_fraction: totalFrac, weight_n: weightN,
    max_nonfoot_body_force_n: maxNf, total_nonfoot_force_n: totalNf,
    max_nonfoot_body_name: (topBodyId !== null && bodyNames && bodyNames[topBodyId]) || null,
    nonfoot_total_fraction: totalNf / Math.max(1e-9, weightN),
    min_foot_surface_clearance_m: minClr,
    r2_safe_tick: safeTick, r2_admissible_latch: admissible, r2_flags_zero: flagsZero,
    phase_r2_ok: !!phaseR2Ok, finite: measuredFin };
}

export function evaluateOldGateCounterfactual(st, oldCfg, weightN) {
  // Diagnostic only; mirrors metrics.evaluate_takeover_gate closely enough for logging.
  const q = st.joint_pos, dq = st.joint_vel, quat = st.root_quat_w;
  const up = clamp(1.0 - 2.0*(quat[0]*quat[0] + quat[1]*quat[1]), -1.0, 1.0);
  const tiltDeg = Math.acos(up) * DEG;
  const lin = Math.hypot(...st.root_lin_vel_w), ang = Math.hypot(...st.root_ang_vel_b);
  let maxDq = 0; for (let i = 0; i < 12; i++) maxDq = Math.max(maxDq, Math.abs(dq[i]));
  const h = st.local_pos[2];
  const jlimTol = oldCfg.joint_limit_numerical_tolerance_rad ?? 0.001;
  let limitsOk = true;
  for (let i = 0; i < 12; i++) if (q[i] < LO[i]-jlimTol || q[i] > HI[i]+jlimTol) limitsOk = false;
  const footFz = []; for (let i = 0; i < 4; i++) footFz.push(st.foot_force_w[3*i+2]);
  const loadThr = Math.max(1.0, 0.05 * weightN);
  let nLoaded = 0, totalFz = 0;
  for (let i = 0; i < 4; i++) { if (Math.max(0, footFz[i]) >= loadThr) nLoaded++; totalFz += Math.max(0, footFz[i]); }
  const totalFrac = totalFz / Math.max(1e-9, weightN);
  let maxNf = 0; for (const bid of st._not_foot_ids) maxNf = Math.max(maxNf, st.body_force_norm[bid]);
  const r2safe = !!st.safe_tick;
  const checks = {
    measured: true,
    tilt_ok: tiltDeg < oldCfg.tilt_max_deg,
    lin_ok: lin < oldCfg.root_linear_speed_max_mps,
    ang_ok: ang < oldCfg.root_angular_speed_max_radps,
    joint_speed_ok: maxDq <= oldCfg.max_joint_speed_radps,
    height_ok: h >= oldCfg.root_height_local_min_m && h <= oldCfg.root_height_local_max_m,
    paws_ok: nLoaded >= oldCfg.min_loaded_paws,
    support_fraction_ok: totalFrac >= oldCfg.min_total_foot_vertical_force_fraction_of_weight,
    nonfoot_contact_ok: maxNf <= oldCfg.unsafe_nonfoot_body_force_max_n,
    joint_limits_ok: limitsOk,
    r2_safe_ok: r2safe,
    finite: !!st.state_finite,
  };
  return { pass: Object.values(checks).every(Boolean), checks, tilt_deg: tiltDeg,
    lin_speed: lin, ang_speed: ang, max_joint_speed: maxDq, root_height: h,
    loaded_paws: nLoaded, loaded_threshold_n: loadThr, foot_vertical_forces_n: footFz,
    total_foot_vertical_fraction: totalFrac, max_nonfoot_force_n: maxNf };
}

export class RecoveryCompletionDetector {
  constructor(cfg = null) {
    const c = Object.assign({}, DETECTOR);
    if (cfg) Object.assign(c, cfg);
    this.cfg = c;
    this.dt = c.control_dt_s; this.maxTicks = c.max_recovering_ticks;
    this.windowObs = c.window_observations; this.jointSpanMax = c.joint_span_max_rad_per_joint;
    this.tiltMax = c.tilt_max_deg; this.upMin = Math.cos(this.tiltMax * Math.PI / 180.0);
    this.linMax = c.lin_speed_max_mps; this.angMax = c.ang_speed_max_radps;
    this.reset(false, false, false);
  }
  reset(startValid, initAdmissible, safeNow = true) {
    this.start_valid = !!startValid; this.init_admissible = !!initAdmissible;
    this.safe_now_initial = !!safeNow;
    this.state = 'RECOVERING'; this.failed = false; this.failed_tick = null;
    this.failure_cause = null; this.failure_components = []; this.tick = 0;
    this.first_belly_down_tick = null; this.first_belly_down_s = null;
    this.first_guard_window_tick = null; this.first_guard_window_s = null;
    this.t_switch_tick = null; this.t_switch_s = null; this.time_saved_vs_40s = null;
    this.quiet_run = 0; this.max_quiet_run = 0; this.max_quiet_dwell_s = 0.0;
    this.q_window = []; this.q_span_last = null; this.last_quiet = false;
    if (!this.start_valid || !this.init_admissible || !this.safe_now_initial) {
      this.state = 'FAILED'; this.failed = true; this.failed_tick = 0;
      this.failure_cause = !this.start_valid ? 'invalid_start' : 'r2_predicate_failed_at_reset';
      this.failure_components = !this.start_valid ? [] : ['initial_admissible_or_safe'];
    }
    return this.snapshot();
  }
  snapshot() {
    return { state: this.state, start_valid: this.start_valid, init_admissible: this.init_admissible,
      tick: this.tick, time_s: this.tick * this.dt,
      first_belly_down_tick: this.first_belly_down_tick, first_belly_down_s: this.first_belly_down_s,
      first_guard_window_tick: this.first_guard_window_tick, first_guard_window_s: this.first_guard_window_s,
      t_switch_tick: this.t_switch_tick, t_switch_s: this.t_switch_s,
      time_saved_vs_40s: this.time_saved_vs_40s, quiet_run: this.quiet_run,
      max_quiet_run: this.max_quiet_run, max_quiet_dwell_s: this.max_quiet_dwell_s,
      q_span_max_last: this.q_span_last, last_quiet: this.last_quiet,
      failed: this.failed, failed_tick: this.failed_tick, failure_cause: this.failure_cause,
      failure_components: this.failure_components.slice(), q_window_len: this.q_window.length };
  }
  observe(tick, q, up, lin, ang, opts = {}) {
    const safeNow = opts.safe_now ?? true, admLatch = opts.admissible_latch ?? true;
    const flagsZero = opts.flags_zero ?? true, flags = opts.flags ?? null, finite = opts.finite ?? true;
    if (this.state !== 'RECOVERING') {
      return { event: null, transition: false, state: this.state, tick, snapshot: this.snapshot() };
    }
    tick = tick | 0;
    if (tick <= this.tick) throw new Error(`detector tick must increase: got ${tick}, current ${this.tick}`);
    if (tick > this.maxTicks) throw new Error(`recovery tick ${tick} exceeds max ${this.maxTicks}`);
    this.tick = tick;
    const flagsTrue = [];
    if (flags) for (const [k, v] of Object.entries(flags)) if (!!v) flagsTrue.push(k);
    const safe = !!(finite && safeNow && admLatch && flagsZero && flagsTrue.length === 0);
    if (!safe) {
      this.state = 'FAILED'; this.failed = true; this.failed_tick = tick;
      this.failure_cause = 'r2_predicate_failed';
      this.failure_components = flagsTrue.length ? flagsTrue : ['admissible_latch'];
      this.q_window.push(Float64Array.from(q)); if (this.q_window.length > this.windowObs) this.q_window.shift();
      return { event: 'FAILED', transition: true, state: this.state, tick, reason: this.failure_cause, snapshot: this.snapshot() };
    }
    const upV = Number(up);
    let finiteVals = [upV, lin, ang].every(Number.isFinite);
    const qArr = Float64Array.from(q); // shape 12
    if (qArr.length !== 12) finiteVals = false;
    if (!qArr.every(Number.isFinite)) finiteVals = false;
    if (!Number.isFinite(upV + Number(lin) + Number(ang))) finiteVals = false;
    if (!finiteVals) {
      this.state = 'FAILED'; this.failed = true; this.failed_tick = tick;
      this.failure_cause = 'r2_predicate_failed'; this.failure_components = ['finite'];
      return { event: 'FAILED', transition: true, state: this.state, tick, reason: this.failure_cause, snapshot: this.snapshot() };
    }
    const belly = upV > this.upMin;
    if (belly && this.first_belly_down_tick === null) {
      this.first_belly_down_tick = tick; this.first_belly_down_s = tick * this.dt;
    }
    const quiet = !!(belly && Number(lin) < this.linMax && Number(ang) < this.angMax);
    if (quiet) this.quiet_run += 1; else this.quiet_run = 0;
    this.max_quiet_run = Math.max(this.max_quiet_run, this.quiet_run);
    this.max_quiet_dwell_s = Math.max(this.max_quiet_dwell_s, Math.max(0, this.max_quiet_run - 1) * this.dt);
    this.last_quiet = quiet;
    this.q_window.push(qArr); if (this.q_window.length > this.windowObs) this.q_window.shift();
    let qspan = null;
    if (this.q_window.length === this.windowObs) {
      let mx = 0;
      for (let j = 0; j < 12; j++) {
        let lo = Infinity, hi = -Infinity;
        for (let k = 0; k < this.windowObs; k++) {
          const v = this.q_window[k][j];
          if (v < lo) lo = v; if (v > hi) hi = v;
        }
        if (hi - lo > mx) mx = hi - lo;
      }
      qspan = mx; this.q_span_last = qspan;
    }
    const guard = !!(this.quiet_run >= this.windowObs && qspan !== null && qspan <= this.jointSpanMax);
    if (guard) {
      if (this.first_guard_window_tick === null) {
        this.first_guard_window_tick = tick; this.first_guard_window_s = tick * this.dt;
      }
      this.state = 'STABILIZING'; this.t_switch_tick = tick; this.t_switch_s = tick * this.dt;
      this.time_saved_vs_40s = this.maxTicks * this.dt - this.t_switch_s;
      return { event: 'SWITCH', transition: true, state: this.state, tick,
        t_switch_s: this.t_switch_s, q_span_max_rad: qspan, quiet_run: this.quiet_run,
        window_span_s: (this.windowObs - 1) * this.dt, snapshot: this.snapshot() };
    }
    if (tick >= this.maxTicks) {
      this.state = 'FAILED'; this.failed = true; this.failed_tick = tick;
      this.failure_cause = 'timeout_not_stable_guard';
      return { event: 'FAILED', transition: true, state: this.state, tick,
        reason: this.failure_cause, snapshot: this.snapshot() };
    }
    return { event: null, transition: false, state: this.state, tick, snapshot: this.snapshot() };
  }
}

export class FallDetectorR12 {
  constructor(cfg = FALL_DETECTOR_CFG) { this.cfg = Object.assign({}, cfg); this.reset(); }
  reset() { this.streak = 0; this.max_streak = 0; this.last = null; }
  observe(tick, tiltDeg, rootH, loadedPaws, totalFrac, baseF, linSpeed, fatalSafety, phase,
          intentionalPose = false, measured = true) {
    const cfg = this.cfg;
    const finiteOk = !!(measured && [tiltDeg, rootH, loadedPaws, totalFrac, baseF, linSpeed].every(Number.isFinite));
    const evidence = (tilt, rh, loaded, frac, bf, lin) => ({
      tilt_deg: Number(tilt), root_height_m: Number(rh), loaded_paws: Number(loaded),
      total_foot_vertical_fraction: Number(frac), base_contact_force_n: Number(bf), lin_speed_mps: Number(lin) });
    if (fatalSafety || !finiteOk) {
      this.streak = 0;
      const out = { status: 'fatal', candidate: false, triggered: false, streak: 0,
        tick: tick|0, phase, fatal_safety: !!fatalSafety, measured_finite: finiteOk,
        evidence: evidence(tiltDeg, rootH, loadedPaws, totalFrac, baseF, linSpeed) };
      this.last = out; return out;
    }
    if (!cfg.monitored_phases.includes(phase)) {
      this.streak = 0;
      const out = { status: 'inactive', candidate: false, triggered: false, streak: 0,
        tick: tick|0, phase, evidence: evidence(tiltDeg, rootH, loadedPaws, totalFrac, baseF, linSpeed) };
      this.last = out; return out;
    }
    const tilt = Number(tiltDeg), rh = Number(rootH), loaded = Number(loadedPaws);
    const frac = Number(totalFrac), baseFv = Number(baseF), lin = Number(linSpeed);
    const supportLost = !!(loaded <= cfg.support_lost_loaded_paws_max
      || frac < cfg.support_lost_total_foot_fraction_max
      || (baseFv > cfg.support_lost_base_contact_n && (phase === 'KEEP_POSE' || phase === 'WALK')));
    const orientationLoss = tilt >= cfg.tilt_candidate_deg;
    const lowBody = rh <= cfg.low_body_root_h_m;
    const nativeFall = !!(tilt >= cfg.native_fall_tilt_deg || rh <= cfg.native_fall_root_h_m);
    const lowSupportTilt = !!(tilt >= cfg.low_support_tilt_deg && supportLost
      && lin >= cfg.low_support_lin_speed_mps && rh <= cfg.low_support_root_h_m);
    const intendedSafe = !!(intentionalPose && !nativeFall);
    const candidate = !!( !intendedSafe && (
      (orientationLoss && (supportLost || tilt >= cfg.native_fall_tilt_deg))
      || lowBody || nativeFall || lowSupportTilt));
    this.streak = candidate ? this.streak + 1 : 0;
    this.max_streak = Math.max(this.max_streak, this.streak);
    const triggered = !!(candidate && this.streak >= cfg.debounce_ticks);
    const ev = evidence(tilt, rh, loaded, frac, baseFv, lin);
    ev.support_lost = supportLost; ev.orientation_loss = orientationLoss; ev.low_body = lowBody;
    ev.native_fall_condition = nativeFall; ev.low_support_tilt = lowSupportTilt;
    ev.intentional_pose = !!intentionalPose;
    const out = { status: triggered ? 'fall' : (candidate ? 'candidate' : 'none'),
      candidate, triggered, streak: this.streak, max_streak: this.max_streak,
      tick: tick|0, phase, debounce_ticks: cfg.debounce_ticks, evidence: ev };
    this.last = out; return out;
  }
}

export function classifyOrientation(tiltDeg, sideDot, nonfoot, backSupport, linSpeed, angSpeed, maxJointVel, safeNow) {
  const tilt = Number(tiltDeg), sd = Number(sideDot), nonfootF = Number(nonfoot), back = Number(backSupport);
  const lin = Number(linSpeed), ang = Number(angSpeed), maxjv = Number(maxJointVel);
  const gyroOk = lin < 0.12 && ang < 0.6 && maxjv < 1.0;
  const safe = !!safeNow;
  const cands = [];
  if (tilt >= 165.0 && back > 1.0) cands.push('back');
  if (tilt >= 75.0 && tilt <= 105.0 && sd < -0.5 && nonfootF > 1.0) cands.push('side_left');
  if (tilt >= 75.0 && tilt <= 105.0 && sd > 0.5 && nonfootF > 1.0) cands.push('side_right');
  const actual = cands.length === 1 ? cands[0] : null;
  const valid = !!(actual !== null && gyroOk && safe);
  return { actual_class: actual, candidate_classes: cands, valid_start: valid,
    gyro_ok: gyroOk, safe_now: safe, tilt_deg: tilt, side_dot: sd,
    lin_speed: lin, ang_speed: ang, max_joint_vel: maxjv,
    nonfoot_force: nonfootF, back_support_force: back };
}

export class WaitObserverR12 {
  constructor(maxWaitTicks = 150) { this.maxWaitTicks = maxWaitTicks|0; this.ticks = 0; this.history = []; }
  observe(tiltDeg, sideDot, nonfoot, backSupport, linSpeed, angSpeed, maxJointVel, safeNow, fatalSafety = false) {
    this.ticks += 1;
    if (fatalSafety) return { status: 'fatal', valid: false, ticks: this.ticks, classification: null,
      reason: 'terminal_fault_during_wait' };
    const cls = classifyOrientation(tiltDeg, sideDot, nonfoot, backSupport, linSpeed, angSpeed, maxJointVel, safeNow);
    this.history.push({ ticks: this.ticks, ...cls });
    if (cls.valid_start) return { status: 'valid', valid: true, ticks: this.ticks, classification: cls, reason: null };
    if (this.ticks >= this.maxWaitTicks) return { status: 'timeout', valid: false, ticks: this.ticks,
      classification: cls, reason: 'bounded_wait_3s_exhausted_unsupported_recovery_start' };
    return { status: 'waiting', valid: false, ticks: this.ticks, classification: cls, reason: null };
  }
}

export class RetryBudget {
  constructor(initialPlanned = 0, maxRetriggered = 2) {
    this.initial_planned = initialPlanned|0; this.max_retriggered = maxRetriggered|0; this.entries = 0;
  }
  get max_total() { return this.initial_planned + this.max_retriggered; }
  canEnter() { return this.entries < this.max_total; }
  recordEntry() { if (!this.canEnter()) return -1; this.entries += 1; return this.entries; }
  retriggeredUsed() { return Math.max(0, this.entries - this.initial_planned); }
  remainingTotal() { return Math.max(0, this.max_total - this.entries); }
}

export class DwellCounter {
  constructor(window, name = '') { this.window = window|0; this.name = name; this.reset(); }
  reset() { this.dwell = 0; this.max_dwell = 0; this.ready_event = false; this.ready_tick = null; }
  observe(tick, ok) {
    if (ok) { this.dwell += 1; if (this.dwell > this.max_dwell) this.max_dwell = this.dwell; }
    else this.dwell = 0;
    if (!this.ready_event && this.dwell >= this.window) { this.ready_event = true; this.ready_tick = tick|0; }
    return this.ready_event;
  }
}

export function p4GateTick(pm, safetyClean, phaseR2Clean = true, cfg = P4_GUARD_CFG) {
  const needed = ['err_front','err_rear','pitch_err_deg','roll_err_deg','yaw_err_deg',
    'speed_mps','anchor_drift_m','base_contact_force_n','h_mid'];
  const measured = needed.every(k => k in pm && Number.isFinite(Number(pm[k])));
  if (!measured) return { pass: false, checks: { measured: false }, contact_count: null, loaded_paws: pm.loaded_paws };
  const heightOk = Math.abs(pm.err_front) <= cfg.height_abs_tol_m && Math.abs(pm.err_rear) <= cfg.height_abs_tol_m;
  const orientOk = Math.abs(pm.pitch_err_deg) <= cfg.pitch_abs_tol_deg
    && Math.abs(pm.roll_err_deg) <= cfg.roll_abs_tol_deg
    && Math.abs(pm.yaw_err_deg) <= cfg.yaw_abs_tol_deg;
  const speedOk = pm.speed_mps <= cfg.root_speed_max_mps;
  const driftOk = pm.anchor_drift_m <= cfg.drift_max_m;
  const baseOk = pm.base_contact_force_n <= cfg.base_contact_max_n;
  const hmidOk = pm.h_mid > cfg.h_mid_min_m;
  const checks = { measured: true, height_ok: heightOk, orientation_ok: orientOk, speed_ok: speedOk,
    drift_ok: driftOk, base_contact_ok: baseOk, h_mid_ok: hmidOk,
    safety_clean: !!safetyClean, phase_r2_clean: !!phaseR2Clean };
  return { pass: Object.values(checks).every(Boolean), checks,
    contact_count: pm.contact_count ?? (pm.foot_contact ? pm.foot_contact.filter(Boolean).length : 0),
    loaded_paws: pm.loaded_paws, requires_all_four_paws: false,
    stand_target_m: [cfg.stand_h_front_m, cfg.stand_h_rear_m],
    values: Object.fromEntries(needed.map(k => [k, Number(pm[k])])) };
}

export function oldR1FourPawReadyTick(pm, safetyClean, phaseR2Clean = true, cfg = OLD_R1_FOUR_PAW_CFG) {
  const needed = ['err_front','err_rear','pitch_err_deg','roll_err_deg','yaw_err_deg',
    'speed_mps','anchor_drift_m','base_contact_force_n','h_mid'];
  if (!needed.every(k => k in pm && Number.isFinite(Number(pm[k])))) return { pass: false, checks: { measured: false } };
  const inTol = Math.abs(pm.err_front) <= 0.03 && Math.abs(pm.err_rear) <= 0.03
    && Math.abs(pm.pitch_err_deg) <= 5.0 && Math.abs(pm.roll_err_deg) <= 5.0
    && Math.abs(pm.yaw_err_deg) <= 5.0 && pm.speed_mps <= 0.05 && pm.anchor_drift_m <= 0.05;
  const all4 = pm.all_four_paws ?? (pm.foot_contact ? pm.foot_contact.filter(Boolean).length === 4 : false);
  const baseOk = pm.base_contact_force_n <= 1.0;
  const contactOk = pm.contact_ok ?? true;
  const safePose = pm.safe_pose ?? true;
  const ok = inTol && all4 && baseOk && contactOk && safePose && safetyClean && phaseR2Clean;
  return { pass: !!ok, checks: { measured: true, in_tol: inTol, all_four_paws: all4,
    base_contact_ok: baseOk, contact_ok: contactOk, safe_pose: safePose,
    safety_clean: !!safetyClean, phase_r2_clean: !!phaseR2Clean } };
}

export function p4TimeoutTicks(cfg = P4_GUARD_CFG) { return Math.round(cfg.timeout_s / 0.02); }

export function evaluateTimedArc(metrics, seg, cfg = ARC_CFG) {
  // re-exported from arc.js below; this stub replaced by import above? Keep pure copy.
  const dur = Number(cfg.duration_s), win = cfg.window_ticks|0;
  const direction = String(seg.direction || '').toLowerCase();
  const sign = direction === 'cw' ? -1.0 : 1.0;
  const vx = Number(seg.vx_cmd_mps ?? cfg.forward_vx_mps);
  const radius = Number(seg.radius_m ?? cfg.radius_m);
  const ramped = (cmd, slew, T) => {
    const c = Number(cmd), s = Number(slew);
    if (T <= 0 || c === 0) return 0;
    const a = Math.abs(c), sg = c > 0 ? 1 : -1;
    if (s <= 0) return sg * a * T;
    const tr = a / s;
    if (tr >= T) return sg * 0.5 * s * T * T;
    return sg * a * (T - 0.5 * tr);
  };
  const wzCmd = sign * Math.abs(vx) / Math.abs(radius);
  const expYaw = ramped(wzCmd, cfg.slew_yaw_radps2, dur);
  const expPath = Math.abs(ramped(Math.abs(vx), cfg.slew_lin_mps2, dur));
  const yaw = metrics.signed_yaw_rad ?? NaN, fwd = metrics.forward_displacement_m ?? NaN;
  const fitR = metrics.fit_radius_m ?? NaN, fitRms = metrics.fit_rms_residual_m ?? NaN;
  const ticks = metrics.active_ticks ?? -1, activeS = metrics.active_duration_s ?? NaN;
  const safetyOk = !!metrics.safety_ok;
  const checks = {
    window_ticks_exact: ticks === win,
    duration_exact: Math.abs(activeS - dur) <= 1e-6,
    direction_sign_ok: (sign * yaw >= 0.0 && Math.abs(yaw) >= 0.20 && sign * yaw > 0.0),
    signed_yaw_in_tol: Number.isFinite(yaw) && Math.abs(yaw - expYaw) <= cfg.signed_yaw_abs_tol_rad,
    forward_displacement_ok: Number.isFinite(fwd) && fwd >= cfg.min_forward_displacement_m,
    fit_radius_ok: Number.isFinite(fitR) && fitR >= cfg.fit_radius_min_m && fitR <= cfg.fit_radius_max_m,
    fit_rms_ok: Number.isFinite(fitRms) && fitRms >= 0 && fitRms <= cfg.fit_rms_max_m,
    safety_ok: safetyOk,
  };
  const ok = Object.values(checks).every(Boolean);
  let reason = null;
  if (!ok) {
    if (!checks.safety_ok) reason = 'safety_failure';
    else if (!checks.window_ticks_exact || !checks.duration_exact) reason = 'window_not_exact_2s';
    else if (!checks.direction_sign_ok) reason = 'direction_sign_or_magnitude_failure';
    else if (!checks.signed_yaw_in_tol) reason = `signed_yaw_error:${yaw.toFixed(4)}_expected:${expYaw.toFixed(4)}`;
    else if (!checks.forward_displacement_ok) reason = `forward_displacement_below_min:${fwd.toFixed(4)}`;
    else if (!checks.fit_radius_ok) reason = `fit_radius_out_of_range:${fitR.toFixed(4)}`;
    else reason = `fit_rms_too_large:${fitRms.toFixed(4)}`;
  }
  return [!!ok, reason, { pass: !!ok, failure_cause: reason, checks,
    expected_signed_yaw_rad: expYaw, expected_path_len_m: expPath,
    target_vx_mps: vx, target_wz_radps: wzCmd }];
}

export function resumeDecision(item, interrupted = null) {
  const it = Object.assign({}, item || {});
  const inter = Object.assign({}, interrupted || {});
  const kind = it.kind || it.type;
  const seg = it.segment || it.seg || {};
  const r = { pending_item: it, interrupted_completed: false,
    decision: 'reissue_full_command_from_actual_state',
    reason: 'orientation_and_position_altered_by_fall_and_recovery; restart deliberately from actual state',
    item_type: kind, item_id: it.id || it.case_id, interrupted_evidence: inter };
  if (kind === 'walk_segment') {
    r.nominal_remaining_m_or_rad = inter.nominal_remaining ?? null;
    r.reissue_window_ticks = seg.kind === 'timed_circle' ? Number(seg.window_ticks) : null;
  } else if (kind === 'pose') r.reissue_hold_s = it.hold_s ?? seg.hold_s;
  return r;
}

export function fitCirclePoints(points) {
  const n = points.length;
  if (n < 4) return { fit_radius_m: NaN, fit_rms_residual_m: NaN, fit_center_xy: null, n_points: n };
  // normal equations for [2x,2y,1] [cx,cy,c]^T = x^2+y^2
  let A00=0,A01=0,A02=0,A11=0,A12=0,A22=0,b0=0,b1=0,b2=0;
  for (const [x,y] of points) {
    const r0 = 2*x, r1 = 2*y, r2 = 1, bb = x*x + y*y;
    A00 += r0*r0; A01 += r0*r1; A02 += r0*r2; A11 += r1*r1; A12 += r1*r2; A22 += r2*r2;
    b0 += r0*bb; b1 += r1*bb; b2 += r2*bb;
  }
  const A = [[A00,A01,A02],[A01,A11,A12],[A02,A12,A22]];
  const b = [b0,b1,b2];
  // Gaussian elimination with partial pivot
  for (let i = 0; i < 3; i++) {
    let piv = i;
    for (let r = i+1; r < 3; r++) if (Math.abs(A[r][i]) > Math.abs(A[piv][i])) piv = r;
    if (Math.abs(A[piv][i]) < 1e-12) return { fit_radius_m: NaN, fit_rms_residual_m: NaN, fit_center_xy: null, n_points: n };
    [A[i],A[piv]] = [A[piv],A[i]]; [b[i],b[piv]] = [b[piv],b[i]];
    for (let r = i+1; r < 3; r++) {
      const f = A[r][i] / A[i][i];
      for (let c = i; c < 3; c++) A[r][c] -= f*A[i][c];
      b[r] -= f*b[i];
    }
  }
  const sol = [0,0,0];
  for (let i = 2; i >= 0; i--) {
    let s = b[i];
    for (let j = i+1; j < 3; j++) s -= A[i][j]*sol[j];
    sol[i] = s / A[i][i];
  }
  const cx = sol[0], cy = sol[1], cc = sol[2];
  const r2 = cc + cx*cx + cy*cy;
  if (!Number.isFinite(r2) || r2 <= 0) return { fit_radius_m: NaN, fit_rms_residual_m: NaN, fit_center_xy: null, n_points: n };
  const r = Math.sqrt(r2);
  let ss = 0; for (const [x,y] of points) { const res = Math.hypot(x-cx,y-cy) - r; ss += res*res; }
  return { fit_radius_m: r, fit_rms_residual_m: Math.sqrt(ss / n), fit_center_xy: [cx, cy], n_points: n };
}
