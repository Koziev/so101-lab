// Deterministic procedural Scheduler ported from autorobot_v17:
// EpisodeRunnerR15 -> EpisodeRunnerR12 -> EpisodeRunnerR11 -> EpisodeRunner.
// Sim-time only; wall timing is delegated solely to the explicit tickGate.
import {
  CONTROL_DT, MAX_EPISODE_TICKS, DPPC_TARGETS, LO, HI, JOINT_POS_LIMITS,
  FALL_DETECTOR_CFG, RETRY_CFG, WAIT_CFG, P4_GUARD_CFG, OLD_R1_FOUR_PAW_CFG, ARC_CFG,
  INPLACE_TURN_WZ_MAIN_RADPS, GLOBAL_SIM_CAP_TICKS_R12, OUTCOME, SKILL_CODE, SUBPHASE_CODE,
  HEAD_X_M, HEAD_Y_M, HEAD_Z_M, REAR_PIVOT_M, C15_TARGET, DEFAULT_JOINT_POS, ACTION_SCALE_RAD,
} from './constants.js';
import {
  f32, clamp, quatToMat, matMulVec, dot3, wrapAngle, yawFromQuat, quatNormalize,
} from './math.js';
import { dppcStateFeatures } from './actors.js';
import {
  makeV15State, torsoHeightsR11, poseMetrics, c15Metrics, evaluateStabilizeReadyR11,
  evaluateOldGateCounterfactual, RecoveryCompletionDetector, FallDetectorR12,
  WaitObserverR12, RetryBudget, DwellCounter, p4GateTick, oldR1FourPawReadyTick, p4TimeoutTicks,
  evaluateTimedArc, resumeDecision, fitCirclePoints,
} from './scheduler_helpers.js';

const ZERO12 = new Float32Array(12);
const DEG = 180 / Math.PI;

function cloneStateForLatch(st, latch) {
  const out = Object.assign({}, st);
  out.admissible_latch_session_original = st.admissible_latch;
  out.admissible_latch = !!latch;
  return out;
}
function finiteOr(x, fallback = 0) { return Number.isFinite(x) ? x : fallback; }

export class EpisodeRunner {
  constructor(session, protocol, adapters, opts = {}) {
    this.s = session;
    this.prot = protocol;
    this.adapters = adapters; // {recover:{back,side_left,side_right}, stabilize, keep, walk}
    this.tickGate = opts.tickGate || null;
    this.refundTick = opts.refundTick || null;
    this.recordTrace = opts.recordTrace ?? false;
    this.inplaceTurnWz = opts.inplaceTurnWz ?? INPLACE_TURN_WZ_MAIN_RADPS;
    this.recordTiming = opts.recordTiming ?? true;
    this.onControlTick = opts.onControlTick || null;
    this.tickDurations = [];
    this.tickStages = [];
    this._lastGateT0 = null;
    this._lastGateStage = null;
    this.skill = 'NONE'; this.subphase = 'INIT'; this.segmentLabel = '';
    this.events = []; this.segments = []; this.traceRows = []; this.traceN = 0;
    this.incidents = []; this.incidentFollowups = []; this.incidentCounter = 0;
    this.recoveryEntries = []; this.resumeLog = []; this.failureList = [];
    this.itemHistory = []; this.itemFinalOk = {};
    this.fatalEver = []; this.phaseCtx = { latch: false, entry_index: 0 };
    this.anchorXy = null;
    this.fallCfg = Object.assign({}, protocol.reactive_scheduler?.fall_detector || FALL_DETECTOR_CFG);
    this.retryCfg = Object.assign({}, protocol.reactive_scheduler?.retry_budget || RETRY_CFG);
    this.waitCfg = Object.assign({}, protocol.reactive_scheduler?.wait_for_admissible_recovery_start || WAIT_CFG);
    this.p4Cfg = Object.assign({}, protocol.pose_to_walk_main?.effective_values || P4_GUARD_CFG);
    this.oldR1Cfg = Object.assign({}, protocol.pose_to_walk_main?.old_r1_four_paw_gate_counterfactual || OLD_R1_FOUR_PAW_CFG);
    this.arcCfg = Object.assign({}, protocol.walk?.arc_criteria || ARC_CFG);
    this.r11GateCfg = Object.assign({}, protocol.stabilize?.functional_readiness_gate || {});
    this.fallDetector = new FallDetectorR12(this.fallCfg);
    this.retryBudget = new RetryBudget(0, this.retryCfg.max_retriggered_recovery_cycles ?? 2);
    this._keepActive = false; this._walkEntered = false;
    this._waitTicksTotal = 0; this.standRetryCount = 0;
    this.strictOk = true; this.terminal = false; this.finalOutcome = null; this.failCause = null;
    this.activeActor = 'IDLE'; this.activeSegment = '';
    this.initialSnapshot = null; this.finalStateSnapshot = null;
    this.stabilizeTarget = null;
  }

  // ------------------------------------------------------------------ clock/gate
  _pushTickTiming(d) {
    if (!Number.isFinite(d) || d < 0) return;
    this.tickDurations.push(d);
    this.tickStages.push({ ms: d, ...(this._lastGateStage || {}) });
  }
  async _gate() {
    if (this.recordTiming && this._lastGateT0 !== null) {
      this._pushTickTiming(performance.now() - this._lastGateT0);
    }
    if (this.tickGate) await this.tickGate();
    this._lastGateT0 = performance.now();
    this._lastGateStage = { skill: this.skill, subphase: this.subphase,
      segment: this.segmentLabel, active_policy: this.activeActor, tick: this.s.tick | 0 };
  }
  _refundGate() {
    this._lastGateT0 = null;
    this._lastGateStage = null;
    if (this.refundTick) this.refundTick();
  }
  _finalizeTiming() {
    if (this.recordTiming && this._lastGateT0 !== null) {
      this._pushTickTiming(performance.now() - this._lastGateT0);
    }
    this._lastGateT0 = null;
    this._lastGateStage = null;
  }
  _checkEpisodeDeadline() { return this.s.tick >= MAX_EPISODE_TICKS; }
  _checkGlobalCap() { return this.s.tick >= GLOBAL_SIM_CAP_TICKS_R12; }

  // ------------------------------------------------------------------ events/trace
  event(kind, kwargs = {}) {
    const e = { tick: this.s.tick | 0, time_s: this.s.tick * CONTROL_DT,
      kind, skill: this.skill, subphase: this.subphase, segment: this.segmentLabel };
    if ('kind' in kwargs) { kwargs = Object.assign({}, kwargs); kwargs.segment_kind = kwargs.kind; delete kwargs.kind; }
    Object.assign(e, kwargs);
    this.events.push(e);
    return e;
  }
  traceTick(st, values = {}, vectors = {}) {
    const tick = this.s.tick | 0;
    this.traceN = Math.max(this.traceN, tick + 1);
    if (this.onControlTick && st) {
      try {
        this.onControlTick({ tick, time_s: tick * CONTROL_DT, state: st,
          skill: this.skill, subphase: this.subphase, segment: this.segmentLabel,
          active_policy: this.activeActor });
      } catch (e) { /* observation callback must never alter simulation */ }
    }
    if (!this.recordTrace) return;
    const row = { tick, time_s: tick * CONTROL_DT, skill: this.skill, subphase: this.subphase,
      segment: this.segmentLabel, ...values };
    if (st) {
      row.flags_bits = st.flags_out?.flag_bits ?? 0;
      row.safe_tick = st.safe_tick ? 1 : 0;
      row.admissible_latch = st.admissible_latch ? 1 : 0;
      row.root_height = st.local_pos[2];
      row.lin_speed = Math.hypot(...st.root_lin_vel_w);
      row.ang_speed = Math.hypot(...st.root_ang_vel_b);
    }
    this.traceRows.push(row);
  }

  // ------------------------------------------------------------------ safety helpers
  baseSafetyFlags(st) {
    // R11 override: KEEP_POSE/WALK joint-limit is diagnostic only; any_flag_tick excludes it.
    const f = st.flags_out?.flags || {};
    const wall = st.wall_contact_force_n > 1.0;
    const nonfinite = !st.state_finite;
    const baseF = st.base_contact_force_n;
    const q = st.root_quat_w;
    const x = q[0], y = q[1];
    const tilt = Math.acos(clamp(1.0 - 2.0*(x*x + y*y), -1.0, 1.0)) * DEG;
    const rootH = st.local_pos[2];
    const actualJl = !!f.joint_limit;
    const out = {
      nonfinite,
      joint_limit: false,
      r2_joint_limit_diagnostic: actualJl,
      severe_base_head: !!f.severe_base_head,
      severe_leg: !!f.severe_leg,
      severe_impact: !!f.severe_impact,
      out_of_arena_low_z: !!f.out_of_arena_low_z,
      out_of_arena_high_z: !!f.out_of_arena_high_z,
      wall_or_fence_contact: wall,
      base_contact: baseF > 1.0,
      tilt, root_h: rootH,
      fall: !!(tilt > 60.0 || rootH < 0.06),
      any_flag_tick: false,
      torque_sat_fraction: !!f.torque_sat_fraction,
      out_of_arena_radius_old9m: !!f.out_of_arena_radius,
    };
    out.any_flag_tick = !!(out.nonfinite || out.severe_base_head || out.severe_leg || out.severe_impact
      || out.out_of_arena_low_z || out.out_of_arena_high_z || out.wall_or_fence_contact);
    return out;
  }
  _fatalNamesFromSf(sf) {
    const names = [];
    for (const k of ['nonfinite','severe_base_head','severe_leg','severe_impact',
      'out_of_arena_low_z','out_of_arena_high_z','wall_or_fence_contact','torque_sat_fraction']) {
      if (sf[k]) names.push(k);
    }
    return names;
  }
  _recordFatal(names) {
    for (const n of names) if (!this.fatalEver.includes(n)) this.fatalEver.push(n);
  }
  _fatalNamesFlagsOut(st) {
    const flags = st.flags_out?.flags || {};
    const names = [];
    for (const k of ['finite','severe_base_head','severe_leg','severe_impact','joint_limit',
      'out_of_arena_low_z','out_of_arena_high_z','torque_sat_fraction']) if (flags[k]) names.push(k);
    if (st.wall_contact_force_n > 1.0) names.push('wall_or_fence_contact');
    return names;
  }
  _phaseSafeNow(st) {
    const flags = st.flags_out?.flags || {};
    const fl = k => !!flags[k];
    const finite = !!st.state_finite;
    const wallOk = st.wall_contact_force_n <= 1.0;
    return !!(finite && !fl('severe_base_head') && !fl('severe_leg') && !fl('severe_impact')
      && !fl('joint_limit') && !fl('out_of_arena_low_z') && !fl('out_of_arena_high_z') && wallOk);
  }
  _currentClassification(st) {
    const safeNow = this._phaseSafeNow(st) && this.fatalEver.length === 0;
    const cls = Object.assign({}, this.s.classifyAndValidateStart(st, safeNow));
    cls.phase_safe_now = !!safeNow;
    cls.fatal_ever = this.fatalEver.slice();
    return cls;
  }
  _fallSignals(st) {
    const weight = st.weight_measured_n;
    const thr = Math.max(1.0, 0.05 * weight);
    const fz = [0,0,0,0], contact = [false,false,false,false], loadedMask = [false,false,false,false];
    let loaded = 0, contactCount = 0, totalFz = 0;
    for (let i = 0; i < 4; i++) {
      fz[i] = Math.max(0.0, st.foot_force_w[3*i+2]);
      contact[i] = !!st.foot_contact[i];
      if (contact[i]) contactCount++;
      loadedMask[i] = (fz[i] >= thr) && contact[i];
      if (loadedMask[i]) loaded++;
      totalFz += fz[i];
    }
    const supportFrac = totalFz / Math.max(1e-9, weight);
    const q = st.root_quat_w;
    const tilt = Math.acos(clamp(1.0 - 2.0*(q[0]*q[0] + q[1]*q[1]), -1.0, 1.0)) * DEG;
    return { tilt_deg: tilt, root_height_m: st.local_pos[2], loaded_paws: loaded,
      contact_count: contactCount, loaded_mask: loadedMask, foot_contact: contact.slice(),
      total_foot_vertical_fraction: supportFrac, total_foot_vertical_n: totalFz,
      base_contact_force_n: st.base_contact_force_n, lin_speed_mps: Math.hypot(...st.root_lin_vel_w),
      ang_speed_radps: Math.hypot(...st.root_ang_vel_b), foot_vertical_forces_n: fz,
      weight_n: weight, per_paw_load_threshold_n: thr };
  }
  _observeFallTick(st, phase, intentionalPose = false) {
    const sig = this._fallSignals(st);
    const sf = this.baseSafetyFlags(st);
    const fatalNames = this._fatalNamesFromSf(sf);
    if (fatalNames.length) this._recordFatal(fatalNames);
    const res = this.fallDetector.observe(this.s.tick, sig.tilt_deg, sig.root_height_m,
      sig.loaded_paws, sig.total_foot_vertical_fraction, sig.base_contact_force_n,
      sig.lin_speed_mps, fatalNames.length > 0, phase, intentionalPose, !!st.state_finite);
    return [res, sf, sig, fatalNames];
  }
  _augmentPoseMetrics(pm, sig) {
    const out = Object.assign({}, pm);
    out.loaded_paws = sig.loaded_paws; out.contact_count = sig.contact_count;
    out.loaded_mask = sig.loaded_mask; out.total_foot_vertical_fraction = sig.total_foot_vertical_fraction;
    out.total_foot_vertical_n = sig.total_foot_vertical_n;
    out.foot_vertical_forces_n = sig.foot_vertical_forces_n;
    out.weight_n_measured = sig.weight_n; out.base_contact_force_n = sig.base_contact_force_n;
    out.foot_contact = sig.foot_contact;
    out.all_four_paws = sig.foot_contact.filter(Boolean).length === 4;
    return out;
  }
  _withPhaseLatch(st) { return cloneStateForLatch(st, this.phaseCtx.latch); }

  _baseTraceValsR12() { return {}; }

  // ------------------------------------------------------------------ recovery (R12)
  async runRecoverR12(st, entryIndex, cls, incidentId = null) {
    this.skill = 'RECOVER'; this.subphase = 'ACTIVE';
    const actual = cls.actual_class;
    this.segmentLabel = `recover_${actual}_entry${entryIndex}`;
    this.activeActor = actual === 'back' ? 'RECOVER_BACK' : (actual === 'side_left' ? 'RECOVER_LEFT' : (actual === 'side_right' ? 'RECOVER_RIGHT' : String(actual || 'RECOVER').toUpperCase()));
    this.event('recovery_entry_started', { entry_index: entryIndex, incident_id: incidentId,
      classification: cls, retry_budget_entries: this.retryBudget.entries,
      max_total_entries: this.retryBudget.max_total,
      phase_local_latch: !!this.phaseCtx.latch });
    if (!cls.valid_start || !this.phaseCtx.latch) {
      this.subphase = 'FAILED';
      this.event('recovery_rejected_invalid_start', { entry_index: entryIndex, classification: cls });
      return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'invalid_recovery_start', classification: cls, entry_index: entryIndex }];
    }
    const stIn = Object.assign({}, st);
    stIn.start_classification = cls; stIn.start_valid = !!cls.valid_start;
    stIn.initial_admissible = !!this.phaseCtx.latch;
    stIn.requested_pose = cls.actual_class; stIn.requested_pose_matches_actual = true;
    stIn.admissible_latch = !!this.phaseCtx.latch;
    const actor = this.adapters.recover[actual];
    if (!actor) throw new Error(`recovery adapter missing for ${actual}`);
    actor.enter(stIn, null);
    const det = new RecoveryCompletionDetector(null);
    det.reset(!!stIn.start_valid, !!stIn.initial_admissible, !!stIn.initial_admissible);
    let recTick = 0;
    const flagCounts = {};
    for (const fn of ['finite','severe_base_head','severe_leg','severe_impact','joint_limit',
      'out_of_arena_radius','out_of_arena_low_z','out_of_arena_high_z','torque_sat_fraction']) flagCounts[fn] = 0;
    let maxTilt = 0.0, maxTargetDelta = 0.0;
    let prevTarget = new Float32Array(st.applied_target);
    while (true) {
      if (this._checkEpisodeDeadline() || this._checkGlobalCap()) {
        this.subphase = 'FAILED';
        this.event('episode_deadline', { phase: 'RECOVER' });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'episode_or_global_cap_during_recover', entry_index: entryIndex }];
      }
      recTick += 1;
      await this._gate();
      const tgt = await actor.infer(st);
      const reqTgt = actor.lastAction ? actor.lastAction.requested_target : tgt;
      const actNorm = actor.lastAction ? actor.lastAction.normalized_action : ZERO12;
      const stNew = this.s.step(tgt);
      if (stNew.abi_max_abs_err > 1e-5) {
        this.subphase = 'FAILED'; this.event('abi_mismatch', { phase: 'RECOVER', error: stNew.abi_max_abs_err });
        return [OUTCOME.NUMERICAL_INFRA, stNew, { cause: 'abi_mismatch_recover', error: stNew.abi_max_abs_err }];
      }
      let td = 0; for (let i = 0; i < 12; i++) td = Math.max(td, Math.abs(stNew.applied_target[i] - prevTarget[i]));
      maxTargetDelta = Math.max(maxTargetDelta, td);
      prevTarget = new Float32Array(stNew.applied_target);
      actor.observePostPhysics(stNew, stNew.applied_target);
      const fo = stNew.flags_out;
      for (const fn of Object.keys(flagCounts)) flagCounts[fn] += fo.flags[fn] ? 1 : 0;
      const safePhaseTick = !!(fo.safe && stNew.state_finite);
      this.phaseCtx.latch = !!(this.phaseCtx.latch && safePhaseTick);
      const q = stNew.root_quat_w;
      const up = 1.0 - 2.0 * (q[0]*q[0] + q[1]*q[1]);
      const tilt = Math.acos(clamp(up, -1.0, 1.0)) * DEG;
      maxTilt = Math.max(maxTilt, tilt);
      const lin = Math.hypot(...stNew.root_lin_vel_w), ang = Math.hypot(...stNew.root_ang_vel_b);
      const qNp = Float64Array.from(stNew.joint_pos);
      const pf = !!stNew.state_finite;
      const anyflag = !!fo.any_flag;
      const okTick = !!(pf && this.phaseCtx.latch);
      const flagsDict = {}; for (const [k, v] of Object.entries(fo.flags)) flagsDict[k] = !!v;
      const detOut = det.observe(recTick, qNp, up, lin, ang, {
        safe_now: pf, admissible_latch: okTick, flags_zero: !anyflag, flags: flagsDict, finite: pf });
      const stShow = this._withPhaseLatch(stNew);
      this.traceTick(stShow, {
        gate_accept: 1.0, gate_ready: detOut.transition ? 1.0 : 0.0,
        c15_tick_ok: 0.0, pose_ok: 0.0,
        seg_metric_a: recTick * CONTROL_DT,
        seg_metric_b: det.q_span_last ?? NaN, seg_metric_c: up,
      }, { requested_target: reqTgt, actor_action: actNorm });
      st = stNew;
      if (detOut.event === 'FAILED') {
        const reason = detOut.reason || det.failure_cause;
        this.subphase = 'FAILED';
        const admissibleTimeout = !!(reason === 'timeout_not_stable_guard' && this.fatalEver.length === 0);
        const curCls = admissibleTimeout ? this._currentClassification(stNew) : null;
        this.event('recovery_failed', { entry_index: entryIndex, reason,
          detector_snapshot: det.snapshot(), flag_tick_counts: flagCounts,
          max_tilt_deg: maxTilt, max_target_delta_rad: maxTargetDelta,
          admissible_timeout: admissibleTimeout, current_classification: curCls });
        this.segments.push({ skill: 'RECOVER', actual_class: actual, success: false,
          failure_cause: reason, recovery_ticks: recTick, duration_s: recTick * CONTROL_DT,
          flag_tick_counts: flagCounts, max_tilt_deg: maxTilt,
          max_target_delta_rad: maxTargetDelta, entry_index: entryIndex,
          incident_id: incidentId, detector_snapshot: det.snapshot(),
          admissible_timeout: admissibleTimeout });
        if (reason === 'timeout_not_stable_guard' && Object.values(flagCounts).every(v => v === 0)) {
          return [OUTCOME.BENIGN_TIMEOUT, stNew, {
            cause: 'recovery_timeout_not_stable_guard',
            recovery_timeout_admissible: !!(curCls && curCls.valid_start),
            current_classification: curCls, entry_index: entryIndex,
            flag_tick_counts: flagCounts }];
        }
        return [OUTCOME.TERMINAL_UNSAFE, stNew, { cause: `recovery_failed:${reason}`,
          flag_tick_counts: flagCounts, entry_index: entryIndex, detector_snapshot: det.snapshot() }];
      }
      if (detOut.event === 'SWITCH') {
        const switchInfo = {
          t_switch_tick: det.t_switch_tick, t_switch_s: det.t_switch_s,
          recovery_ticks: recTick, recovery_duration_s: recTick * CONTROL_DT,
          q_span_max_rad: det.q_span_last, detector_snapshot: det.snapshot(),
          flag_tick_counts: flagCounts, max_tilt_deg: maxTilt,
          max_target_delta_rad: maxTargetDelta,
          prev_applied_target: Array.from(stNew.applied_target),
          hist_shape: [3, 45],
          com_anchor_xy_local_m: Array.from(stNew.com_xy_local),
          entry_tilt_deg: tilt, entry_lin_speed: lin, entry_ang_speed: ang,
          entry_index: entryIndex, incident_id: incidentId,
          actual_class_current_state: actual,
          phase_local_latch: !!this.phaseCtx.latch,
        };
        this.event('recovery_to_stabilize_switch', { gate: 'SWITCH', ...switchInfo });
        this.segments.push({ skill: 'RECOVER', actual_class: actual, success: true,
          failure_cause: null, recovery_ticks: recTick, duration_s: recTick * CONTROL_DT,
          flag_tick_counts: flagCounts, max_tilt_deg: maxTilt,
          max_target_delta_rad: maxTargetDelta, switch: switchInfo,
          entry_index: entryIndex, incident_id: incidentId, success_outcome: OUTCOME.SUCCESS });
        return [OUTCOME.SUCCESS, stNew, { actor, actual_class: actual, switch: switchInfo,
          entry_index: entryIndex, incident_id: incidentId }];
      }
    }
  }

  // ------------------------------------------------------------------ stabilization (R12)
  async runStabilizeR12(st, recActor, entryIndex, incidentId = null) {
    this.skill = 'STABILIZE'; this.subphase = 'ACTIVE'; this.activeActor = 'RECOVERY_STABILIZE';
    this.segmentLabel = `stabilize_entry${entryIndex}`;
    const anchor = new Float32Array(st.com_xy_local);
    this.anchorXy = anchor;
    const history = recActor.hist;
    const prevApplied = st.applied_target;
    const adStab = this.adapters.stabilize;
    const cmd = { history_frames: history, prev_applied_target_rad: prevApplied,
      com_anchor_xy_local_m: anchor };
    const enterInfo = adStab.enter(st, cmd, { from: 'RECOVER' });
    this.event('stabilize_entered', { anchor: Array.from(anchor), enter_info: enterInfo,
      actor_kind: 'learned_R3', entry_index: entryIndex, incident_id: incidentId,
      phase_local_latch: !!this.phaseCtx.latch });
    const cfgGate = this.r11GateCfg;
    const oldCfg = this.oldR1Cfg;
    const phaseFlagCounts = {};
    for (const k of ['finite','severe_base_head','severe_leg','severe_impact','joint_limit',
      'out_of_arena_radius','out_of_arena_low_z','out_of_arena_high_z','torque_sat_fraction']) phaseFlagCounts[k] = 0;
    let prevTarget = new Float32Array(st.applied_target);
    let c15Dwell = 0, c15MaxDwell = 0, firstTerminalTick = null;
    const dwell = new DwellCounter(cfgGate.continuous_window_observations || 101);
    let oldGateMaxDwell = 0, oldDwellRun = 0, oldGateEver = false;
    const comHist = [];
    const rootXyHist = [];
    const windowObs = cfgGate.continuous_window_observations || 101;
    let stabTicks = 0, maxTilt = 0.0, maxTargetDelta = 0.0;
    let firstStabInfo = null, lastGate = null, lastOldGate = null, lastCm = null, lastTorso = null, lastDrift = null;
    this.fallDetector.reset();
    const maxHorizon = this.prot.stabilize.max_horizon_ticks;
    while (stabTicks < maxHorizon) {
      if (this._checkEpisodeDeadline() || this._checkGlobalCap()) {
        this.subphase = 'FAILED';
        this.event('episode_deadline', { phase: 'STABILIZE' });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'episode_or_global_cap_stabilize', entry_index: entryIndex }];
      }
      stabTicks += 1;
      let firstTickObs = null;
      if (stabTicks === 1) {
        try {
          const ob = adStab.observation(st.root_quat_w, st.com_xy_local_m);
          firstTickObs = Array.from(ob.obs);
        } catch (e) { firstTickObs = null; }
      }
      await this._gate();
      const tgt = await adStab.infer(st);
      const li = adStab.lastInfo || {};
      const req = li.requested_target_rad ? Float32Array.from(li.requested_target_rad) : Float32Array.from(tgt);
      const actNorm = li.normalized_action ? Float32Array.from(li.normalized_action) : ZERO12;
      const prevForTd = new Float32Array(prevTarget);
      if (stabTicks === 1) {
        firstStabInfo = {
          history_frames_135: Array.from(history),
          observation_137: firstTickObs,
          prev_target: Array.from(prevTarget),
          requested_target: Array.from(req),
          attempted_applied_target: Array.from(tgt),
          pre_foot_contact: Array.from(st.foot_contact).map(Boolean),
          pre_foot_force_w: Array.from(st.foot_force_w),
          anchor_xy_local: Array.from(anchor),
          actor_kind: 'learned_R3',
          phase_local_latch_initial: !!this.phaseCtx.latch,
        };
      }
      const stNew = this.s.step(tgt);
      if (stNew.abi_max_abs_err > 1e-5) {
        this.subphase = 'FAILED'; this.event('abi_mismatch', { phase: 'STABILIZE', error: stNew.abi_max_abs_err });
        return [OUTCOME.NUMERICAL_INFRA, stNew, { cause: 'abi_mismatch_stabilize', error: stNew.abi_max_abs_err }];
      }
      let td = 0; for (let i = 0; i < 12; i++) td = Math.max(td, Math.abs(stNew.applied_target[i] - prevForTd[i]));
      maxTargetDelta = Math.max(maxTargetDelta, td);
      prevTarget = new Float32Array(stNew.applied_target);
      adStab.observePostPhysics(stNew, stNew.applied_target, stNew.com_xy_local_m);
      const fo = stNew.flags_out;
      const anyflag = !!fo.any_flag;
      for (const fn of Object.keys(phaseFlagCounts)) phaseFlagCounts[fn] += fo.flags[fn] ? 1 : 0;
      const pf = !!stNew.state_finite;
      const safeTickNow = !!fo.safe;
      this.phaseCtx.latch = !!(this.phaseCtx.latch && safeTickNow && pf);
      const admLatch = !!this.phaseCtx.latch;
      const phaseR2Ok = !!(admLatch && pf && !anyflag);
      const stShow = this._withPhaseLatch(stNew);
      const [fallRes, sf, sig, fatalNames] = this._observeFallTick(stNew, 'STABILIZE', false);
      if (fatalNames.length || anyflag || !pf || !admLatch) {
        this.subphase = 'FAILED';
        const flagObj = {}; for (const [k, v] of Object.entries(fo.flags)) flagObj[k] = v ? 1 : 0;
        this.event('safety_violation', { phase: 'STABILIZE', flags: flagObj,
          flag_bits: fo.flag_bits, phase_flag_counts: phaseFlagCounts,
          fatal_names: fatalNames, phase_local_latch: admLatch,
          entry_index: entryIndex, incident_id: incidentId });
        this.segments.push({ skill: 'STABILIZE', success: false, failure_cause: 'r2_safety_violation',
          stab_ticks: stabTicks, duration_s: stabTicks * CONTROL_DT,
          phase_r2_flag_tick_counts: phaseFlagCounts, phase_admissible_all: phaseR2Ok,
          functional_readiness: lastGate, old_r1_gate_counterfactual: lastOldGate,
          c15_last: lastCm, first_step: firstStabInfo, fatal_names: fatalNames,
          entry_index: entryIndex, incident_id: incidentId, outcome: OUTCOME.TERMINAL_UNSAFE,
          actor_kind: 'learned_R3' });
        return [OUTCOME.TERMINAL_UNSAFE, stShow, { cause: 'r2_safety_violation_stabilize',
          fatal_names: fatalNames, phase_flag_counts: phaseFlagCounts, entry_index: entryIndex }];
      }
      if (fallRes.triggered) {
        this.subphase = 'FAILED';
        this.event('stabilize_interrupted_by_recoverable_fall', { fall_evidence: fallRes.evidence,
          fall_detector: fallRes, entry_index: entryIndex, incident_id: incidentId });
        this.segments.push({ skill: 'STABILIZE', success: false, failure_cause: 'recoverable_fall',
          stab_ticks: stabTicks, duration_s: stabTicks * CONTROL_DT,
          fall_evidence: fallRes.evidence, fall_detector: fallRes,
          functional_readiness: lastGate, old_r1_gate_counterfactual: lastOldGate,
          entry_index: entryIndex, incident_id: incidentId,
          outcome: OUTCOME.RECOVERABLE_FALL, interrupted: true, actor_kind: 'learned_R3' });
        return [OUTCOME.RECOVERABLE_FALL, stNew, { fall_detector: fallRes,
          fall_evidence: fallRes.evidence, signals: sig, entry_index: entryIndex, interrupted_skill: 'STABILIZE' }];
      }
      const cm = c15Metrics(stNew, prevForTd, stNew.com_xy_local, anchor);
      lastCm = cm;
      const c15OkTick = !!(cm.terminal_tick_ok && pf && admLatch && !anyflag);
      if (c15OkTick) { c15Dwell += 1; if (firstTerminalTick === null) firstTerminalTick = stabTicks; }
      else c15Dwell = 0;
      c15MaxDwell = Math.max(c15MaxDwell, c15Dwell);
      comHist.push([stNew.com_xy_local[0], stNew.com_xy_local[1]]);
      let last2sExc = null;
      if (comHist.length >= 101) {
        const ref = comHist[comHist.length - 101];
        let mx = 0;
        for (let i = comHist.length - 100; i < comHist.length; i++) {
          mx = Math.max(mx, Math.hypot(comHist[i][0]-ref[0], comHist[i][1]-ref[1]));
        }
        last2sExc = mx;
      }
      const torso = torsoHeightsR11(stNew); lastTorso = torso;
      rootXyHist.push([stNew.local_pos[0], stNew.local_pos[1]]);
      if (rootXyHist.length > windowObs) rootXyHist.shift();
      if (rootXyHist.length >= windowObs) {
        const ref = rootXyHist[0];
        let mx = 0;
        for (const p of rootXyHist) mx = Math.max(mx, Math.hypot(p[0]-ref[0], p[1]-ref[1]));
        lastDrift = mx;
      } else lastDrift = null;
      const q = stNew.root_quat_w;
      const tilt = Math.acos(clamp(1.0 - 2.0*(q[0]*q[0] + q[1]*q[1]), -1.0, 1.0)) * DEG;
      maxTilt = Math.max(maxTilt, tilt);
      const weight = stNew.weight_measured_n;
      const gate = evaluateStabilizeReadyR11(stShow, cfgGate, weight, lastDrift, phaseR2Ok,
        this.s.bodyNames, !anyflag);
      const oldGate = evaluateOldGateCounterfactual(stNew, oldCfg, weight);
      lastGate = gate; lastOldGate = oldGate;
      const gateFullPass = !!(gate.pass && pf && admLatch && phaseR2Ok && !anyflag);
      dwell.observe(stabTicks, gateFullPass);
      if (oldGate.pass && pf && admLatch && phaseR2Ok && !anyflag) {
        oldDwellRun += 1; oldGateMaxDwell = Math.max(oldGateMaxDwell, oldDwellRun); oldGateEver = true;
      } else oldDwellRun = 0;
      this.traceTick(stShow, {
        gate_accept: gate.pass ? 1.0 : 0.0,
        gate_ready: dwell.dwell >= windowObs ? 1.0 : 0.0,
        takeover_pass: gate.pass ? 1.0 : 0.0, gate_dwell: dwell.dwell,
        loaded_paws: gate.loaded_paws,
        total_foot_vertical_fraction: gate.total_foot_vertical_fraction,
        com_disp_anchor: cm.com_displacement_m ?? NaN,
        seg_metric_a: torso.h_mid, seg_metric_b: gate.max_joint_speed,
        seg_metric_c: last2sExc ?? NaN,
        c15_tick_ok: cm.terminal_tick_ok ? 1.0 : 0.0, c15_dwell: c15Dwell,
      }, { requested_target: req, actor_action: actNorm });
      st = stNew;
      if (dwell.ready_event) {
        const strictAtSwitch = !!(phaseR2Ok && c15Dwell >= 101);
        const enhancedAtSwitch = !!(strictAtSwitch && (cm.com_displacement_m ?? 1e9) <= 0.10
          && last2sExc !== null && last2sExc <= 0.02);
        const readinessInfo = {
          switch_tick: stabTicks, switch_time_s_from_stabilize: stabTicks * CONTROL_DT,
          functional_readiness: gate, dwell_observations: dwell.dwell,
          dwell_max: dwell.max_dwell, readiness_event_tick: dwell.ready_tick,
          old_r1_gate_counterfactual: oldGate,
          old_r1_gate_max_dwell_s: Math.max(0, oldGateMaxDwell - 1) * CONTROL_DT,
          strict_c15_at_switch: strictAtSwitch, enhanced_c15_at_switch: enhancedAtSwitch,
          c15_last: cm, last2s_com_excursion_m: last2sExc,
          com_displacement_m: cm.com_displacement_m,
          torso_reference_heights: torso,
          anchor_xy_local: Array.from(anchor), first_step: firstStabInfo,
          actor_kind: 'learned_R3', switch_target: 'KEEP_POSE(STAND) at next control tick',
          entry_index: entryIndex, incident_id: incidentId, phase_local_latch: admLatch,
        };
        this.event('stabilize_to_keep_pose_switch', { gate: 'STABILIZE_READY_R1_1', ...readinessInfo });
        this.segments.push({ skill: 'STABILIZE', success: true, failure_cause: null,
          stab_ticks: stabTicks, duration_s: stabTicks * CONTROL_DT,
          phase_r2_flag_tick_counts: phaseFlagCounts, phase_admissible_all: phaseR2Ok,
          strict_c15_at_switch: strictAtSwitch, enhanced_c15_at_switch: enhancedAtSwitch,
          c15_max_terminal_dwell_s: Math.max(0, c15MaxDwell - 1) * CONTROL_DT,
          c15_last: cm, functional_readiness: gate, old_r1_gate_counterfactual: oldGate,
          old_r1_gate_max_dwell_s: Math.max(0, oldGateMaxDwell - 1) * CONTROL_DT,
          dwell_max_s: Math.max(0, dwell.max_dwell - 1) * CONTROL_DT,
          takeover_switch_tick: stabTicks, last2s_com_excursion_m: last2sExc,
          com_final_displacement_m: cm.com_displacement_m, max_tilt_deg: maxTilt,
          max_target_delta_rad: maxTargetDelta, first_step: firstStabInfo,
          torso_reference_heights: torso, actor_kind: 'learned_R3',
          entry_index: entryIndex, incident_id: incidentId, phase_local_latch: admLatch,
          outcome: OUTCOME.SUCCESS });
        return [OUTCOME.SUCCESS, stShow, { switch: readinessInfo, entry_index: entryIndex, phase_local_latch: admLatch }];
      }
      st = stShow;
    }
    const strictEnd = !!(phaseR2Ok && c15Dwell >= 101);
    const enhancedEnd = !!(strictEnd && lastCm !== null && (lastCm.com_displacement_m ?? 1e9) <= 0.10
      && comHist.length >= 101 && (() => {
        const ref = comHist[comHist.length - 101];
        let mx = 0; for (let i = comHist.length - 100; i < comHist.length; i++) mx = Math.max(mx, Math.hypot(comHist[i][0]-ref[0], comHist[i][1]-ref[1]));
        return mx <= 0.02; })());
    this.subphase = 'FAILED';
    this.event('stabilize_timeout_no_takeover', { stab_ticks: stabTicks,
      dwell_max_s: Math.max(0, dwell.max_dwell - 1) * CONTROL_DT,
      strict_c15_at_timeout: strictEnd, enhanced_c15_at_timeout: enhancedEnd,
      old_r1_gate_counterfactual: lastOldGate, functional_readiness: lastGate,
      torso_reference_heights: lastTorso, no_late_handoff: true,
      entry_index: entryIndex, incident_id: incidentId });
    this.segments.push({ skill: 'STABILIZE', success: false, failure_cause: 'timeout_no_safe_takeover',
      stab_ticks: stabTicks, duration_s: stabTicks * CONTROL_DT,
      phase_r2_flag_tick_counts: phaseFlagCounts, phase_admissible_all: phaseR2Ok,
      strict_c15_at_timeout: strictEnd, enhanced_c15_at_timeout: enhancedEnd,
      strict_c15_at_switch: false, enhanced_c15_at_switch: false,
      takeover_ready: false, first_step: firstStabInfo, functional_readiness: lastGate,
      old_r1_gate_counterfactual: lastOldGate,
      dwell_max_s: Math.max(0, dwell.max_dwell - 1) * CONTROL_DT,
      torso_reference_heights: lastTorso, actor_kind: 'learned_R3',
      entry_index: entryIndex, incident_id: incidentId, outcome: OUTCOME.BENIGN_TIMEOUT });
    return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'stabilize_timeout_no_safe_takeover',
      entry_index: entryIndex, nonfall_timeout: true }];
  }

  // ------------------------------------------------------------------ WAIT (R12)
  async _waitForAdmissibleRecoveryStart(st, incidentId) {
    this.skill = 'WAIT'; this.subphase = 'WAIT_FOR_ADMISSIBLE_RECOVERY_START'; this.activeActor = 'WAIT';
    this.segmentLabel = `wait_after_fall_${incidentId}`;
    const maxTicks = this.waitCfg.max_wait_ticks ?? 150;
    const obs = new WaitObserverR12(maxTicks);
    const holdTarget = new Float32Array(12);
    for (let i = 0; i < 12; i++) holdTarget[i] = clamp(st.applied_target[i], LO[i] + 0.02, HI[i] - 0.02);
    const startTick = this.s.tick;
    this.event('wait_for_admissible_recovery_start_entered', { incident_id: incidentId,
      hold_target: Array.from(holdTarget),
      hold_policy: 'clip(hold_last_applied_target, hardware_limits+margin); no stand-up/roll targets',
      max_wait_s: this.waitCfg.max_wait_s ?? 3.0 });
    let stCur = st;
    while (true) {
      if (this._checkEpisodeDeadline() || this._checkGlobalCap()) {
        return [OUTCOME.BENIGN_TIMEOUT, stCur, { cause: 'episode_or_global_cap_during_wait',
          incident_id: incidentId, wait_ticks: obs.ticks }];
      }
      await this._gate();
      const stNew = this.s.step(holdTarget);
      if (stNew.abi_max_abs_err > 1e-5) {
        return [OUTCOME.NUMERICAL_INFRA, stNew, { cause: 'abi_mismatch_during_wait',
          error: stNew.abi_max_abs_err, incident_id: incidentId }];
      }
      this._waitTicksTotal += 1;
      this.traceTick(stNew, { gate_accept: 0.0, r12_wait_ticks: this._waitTicksTotal,
        seg_metric_a: obs.ticks * CONTROL_DT }, { requested_target: holdTarget, actor_action: ZERO12 });
      const fatalNames = this._fatalNamesFlagsOut(stNew);
      if (fatalNames.length) {
        this._recordFatal(fatalNames);
        this.event('wait_fatal_abort', { incident_id: incidentId, fatal_flags: fatalNames,
          wait_ticks: obs.ticks });
        this.segments.push({ skill: 'WAIT', segment: this.segmentLabel, success: false,
          failure_cause: 'terminal_fault_during_wait', duration_s: obs.ticks * CONTROL_DT,
          fatal_flags: fatalNames, incident_id: incidentId });
        return [OUTCOME.TERMINAL_UNSAFE, stNew, { cause: 'terminal_fault_during_wait',
          fatal_flags: fatalNames, incident_id: incidentId, wait_ticks: obs.ticks }];
      }
      const q = stNew.root_quat_w;
      const x = q[0], y = q[1], z = q[2], w = q[3];
      const up = 1.0 - 2.0 * (x*x + y*y);
      const tilt = Math.acos(clamp(up, -1.0, 1.0)) * DEG;
      const sideDot = 2.0 * (y*z + w*x);
      const nonfoot = stNew.nonfoot_force, backSupport = stNew.back_support_force;
      const lin = Math.hypot(...stNew.root_lin_vel_w), ang = Math.hypot(...stNew.root_ang_vel_b);
      let maxjv = 0; for (let i = 0; i < 12; i++) maxjv = Math.max(maxjv, Math.abs(stNew.joint_vel[i]));
      const safeNow = this._phaseSafeNow(stNew);
      const wr = obs.observe(tilt, sideDot, nonfoot, backSupport, lin, ang, maxjv, safeNow, false);
      stCur = stNew;
      if (wr.status === 'valid') {
        const cls = Object.assign({}, wr.classification, {
          wait_ticks: obs.ticks, wait_duration_s: obs.ticks * CONTROL_DT, start_tick: startTick });
        this.event('wait_admissible_recovery_start_reached', { incident_id: incidentId,
          classification: cls, wait_ticks: obs.ticks, wait_duration_s: obs.ticks * CONTROL_DT });
        return [OUTCOME.SUCCESS, stNew, { incident_id: incidentId, classification: cls,
          wait_ticks: obs.ticks, wait_duration_s: obs.ticks * CONTROL_DT,
          hold_target: Array.from(holdTarget), wait_history_len: obs.history.length }];
      }
      if (wr.status === 'timeout') {
        this.event('wait_unsupported_recovery_start_abort', { incident_id: incidentId,
          wait_ticks: obs.ticks, last_classification: wr.classification });
        this.segments.push({ skill: 'WAIT', segment: this.segmentLabel, success: false,
          failure_cause: 'unsupported_recovery_start_after_bounded_wait',
          duration_s: obs.ticks * CONTROL_DT, incident_id: incidentId,
          last_classification: wr.classification });
        return [OUTCOME.BENIGN_TIMEOUT, stNew, {
          cause: 'unsupported_recovery_start_after_bounded_wait', incident_id: incidentId,
          wait_ticks: obs.ticks, last_classification: wr.classification }];
      }
    }
  }

  // ------------------------------------------------------------------ KEEP_POSE segment (R12)
  async runPoseSegmentR12(st, seg, phaseLabel, enter, p4Guard = false, itemId = null) {
    this.skill = 'KEEP_POSE'; this.subphase = 'ACTIVE'; this.activeActor = 'KEEP_POSE';
    this.segmentLabel = seg.id;
    this.fallDetector.reset();
    const ad = this.adapters.keep;
    const targetPair = seg.target_pair;
    const targetName = seg.target_name;
    if (enter) {
      const status = ad.enter(makeV15State(st, this.s, st.applied_target), targetPair);
      if (!status.accepted) {
        this.subphase = 'FAILED';
        this.event('keep_pose_rejected_on_enter', { status, segment: seg.id });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: `keep_pose_rejected:${status.reason}`, segment: seg.id }];
      }
      this._keepActive = true;
      this.event('keep_pose_entered', { command: targetPair, status,
        prev_applied_target: Array.from(st.applied_target),
        phase_label: phaseLabel, item_id: itemId });
    } else {
      const stUpdate = ad.updateCommand(targetPair, makeV15State(st, this.s));
      if (!stUpdate.accepted) {
        this.subphase = 'FAILED';
        this.event('keep_pose_command_rejected', { segment: seg.id, status: stUpdate });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: `keep_pose_command_rejected:${seg.id}` }];
      }
      this.event('keep_pose_command_changed', { segment: seg.id, command: targetPair, status: stUpdate });
    }
    const holdTicks = p4Guard ? (this.p4Cfg.dwell_ticks | 0) : Math.round(Number(seg.hold_s) / CONTROL_DT);
    const timeoutTicks = p4Guard ? p4TimeoutTicks(this.p4Cfg)
      : Math.round(Number(seg.timeout_s ?? 10.0) / CONTROL_DT);
    const segStartTick = this.s.tick;
    let dwell = 0, maxDwell = 0;
    const p4Dwell = new DwellCounter(this.p4Cfg.dwell_ticks | 0, 'p4');
    const oldDwell = new DwellCounter(this.oldR1Cfg.dwell_ticks | 0, 'old_r1');
    let p4MaxDwell = 0, oldMaxDwell = 0;
    let lastP4 = null, lastOld = null;
    const maxErr = { err_front: 0.0, err_rear: 0.0, pitch_err_deg: 0.0, roll_err_deg: 0.0,
      yaw_err_deg: 0.0, speed_mps: 0.0, anchor_drift_m: 0.0 };
    let lastPm = null;
    const entryPos = [st.local_pos[0], st.local_pos[1]];
    while (true) {
      if (this._checkEpisodeDeadline() || this._checkGlobalCap()) {
        this.subphase = 'FAILED';
        this.event('episode_deadline', { phase: 'KEEP_POSE' });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'episode_or_global_cap_keep_pose', segment: seg.id }];
      }
      let segTicks = this.s.tick - segStartTick;
      if (segTicks >= timeoutTicks) {
        const ev = { skill: 'KEEP_POSE', segment: seg.id, target: targetName,
          success: false, failure_cause: 'timeout_not_ready',
          duration_s: segTicks * CONTROL_DT,
          dwell_s: (p4Guard ? Math.max(0, p4Dwell.dwell) : Math.max(0, dwell)) * CONTROL_DT,
          max_dwell_s: Math.max(0, (p4Guard ? p4Dwell.max_dwell : maxDwell) - 1) * CONTROL_DT,
          ready_dwell_s: p4Guard ? Math.max(0, p4Dwell.dwell - 1) * CONTROL_DT : null,
          max_ready_dwell_s: p4Guard ? Math.max(0, p4Dwell.max_dwell - 1) * CONTROL_DT : null,
          old_r1_four_paw_gate_would_pass: !!oldDwell.ready_event,
          old_r1_four_paw_max_dwell_s: Math.max(0, oldDwell.max_dwell - 1) * CONTROL_DT,
          old_r1_gate_counterfactual_last: lastOld, p4_guard_last: lastP4,
          max_errors: maxErr, last_pose_metrics: lastPm,
          guard: p4Guard ? 'p4_source_compatible_25ticks_8s' : 'pose_hold',
          outcome: OUTCOME.BENIGN_TIMEOUT, not_a_fall: true, timeout_s: timeoutTicks * CONTROL_DT };
        this.segments.push(ev);
        this.event('keep_pose_segment_timeout', ev);
        this.subphase = 'FAILED';
        return [OUTCOME.BENIGN_TIMEOUT, st, {
          cause: `keep_pose_timeout_not_ready:${seg.id}`, segment: seg.id, not_a_fall: true,
          p4_max_dwell_s: p4Guard ? Math.max(0, p4Dwell.max_dwell - 1) * CONTROL_DT : null,
          old_r1_four_paw_ever_pass: !!oldDwell.ready_event, last_pose_metrics: lastPm }];
      }
      await this._gate();
      const v15 = makeV15State(st, this.s);
      const tgt = await ad.infer(v15);
      const stNew = this.s.step(tgt);
      if (stNew.abi_max_abs_err > 1e-5) {
        this.subphase = 'FAILED'; this.event('abi_mismatch', { phase: 'KEEP_POSE', error: stNew.abi_max_abs_err });
        return [OUTCOME.NUMERICAL_INFRA, stNew, { cause: 'abi_mismatch_keep_pose', error: stNew.abi_max_abs_err }];
      }
      const sig = this._fallSignals(stNew);
      const pm = poseMetrics(stNew, dppcStateFeatures, targetPair[0], targetPair[1],
        ad.headingYaw, ad.anchorXy, targetName);
      const pmAug = this._augmentPoseMetrics(pm, sig);
      const sf = this.baseSafetyFlags(stNew);
      const fatalNames = this._fatalNamesFromSf(sf);
      if (fatalNames.length) this._recordFatal(fatalNames);
      const fallRes = this.fallDetector.observe(this.s.tick, sig.tilt_deg, sig.root_height_m,
        sig.loaded_paws, sig.total_foot_vertical_fraction, sig.base_contact_force_n,
        sig.lin_speed_mps, fatalNames.length > 0, 'KEEP_POSE', false, !!stNew.state_finite);
      lastPm = pmAug;
      for (const k of Object.keys(maxErr)) if (k in pmAug) maxErr[k] = Math.max(maxErr[k], Math.abs(Number(pmAug[k])));
      const phaseR2Clean = !!(this.fatalEver.length === 0
        && (this.phaseCtx.entry_index > 0 ? this.phaseCtx.latch : true));
      const safetyClean = !!(fatalNames.length === 0 && !sf.fall && pmAug.safe_pose
        && stNew.state_finite && this.fatalEver.length === 0);
      let gateAccept = 0, gateReady = 0;
      if (p4Guard) {
        const p4Res = p4GateTick(pmAug, safetyClean, phaseR2Clean, this.p4Cfg);
        const oldRes = oldR1FourPawReadyTick(pmAug, safetyClean, phaseR2Clean, this.oldR1Cfg);
        lastP4 = p4Res; lastOld = oldRes;
        p4Dwell.observe(this.s.tick, p4Res.pass);
        oldDwell.observe(this.s.tick, oldRes.pass);
        p4MaxDwell = Math.max(p4MaxDwell, p4Dwell.dwell);
        oldMaxDwell = Math.max(oldMaxDwell, oldDwell.dwell);
        gateAccept = p4Res.pass ? 1.0 : 0.0;
        gateReady = (p4Res.pass && p4Dwell.dwell >= (this.p4Cfg.dwell_ticks | 0)) ? 1.0 : 0.0;
      } else {
        if (pmAug.pose_ok) { dwell += 1; maxDwell = Math.max(maxDwell, dwell); } else dwell = 0;
        gateAccept = pmAug.pose_ok ? 1.0 : 0.0;
        gateReady = dwell >= holdTicks ? 1.0 : 0.0;
      }
      this.traceTick(stNew, { gate_accept: gateAccept, gate_ready: gateReady,
        pose_ok: pmAug.pose_ok ? 1.0 : 0.0,
        ready_dwell: p4Guard ? p4Dwell.dwell : 0.0,
        cmd_hf: targetPair[0], cmd_hr: targetPair[1],
        seg_metric_a: pmAug.h_front, seg_metric_b: pmAug.h_rear,
        seg_metric_c: pmAug.err_front },
        { requested_target: tgt,
          actor_action: (() => { const a = new Float32Array(12); for (let i = 0; i < 12; i++) a[i] = (stNew.applied_target[i] - DEFAULT_JOINT_POS[i]) / ACTION_SCALE_RAD; return a; })() });
      st = stNew;
      if (fatalNames.length) {
        this.subphase = 'FAILED';
        this.event('safety_violation', { phase: 'KEEP_POSE', segment: seg.id, safety: sf,
          pose_metrics: pmAug, fatal_names: fatalNames, outcome: OUTCOME.TERMINAL_UNSAFE });
        this.segments.push({ skill: 'KEEP_POSE', segment: seg.id, target: targetName,
          success: false, failure_cause: 'terminal_safety_violation',
          duration_s: (this.s.tick - segStartTick) * CONTROL_DT, safety: sf,
          fatal_names: fatalNames, last_pose_metrics: pmAug, outcome: OUTCOME.TERMINAL_UNSAFE });
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: `keep_pose_terminal_safety:${fatalNames.join(',')}`,
          fatal_names: fatalNames, sf, signals: sig }];
      }
      if (fallRes.triggered) {
        this.subphase = 'FAILED';
        this.event('keep_pose_interrupted_by_recoverable_fall', { segment: seg.id,
          fall_evidence: fallRes.evidence, fall_detector: fallRes,
          pose_metrics: pmAug, interrupted_command: Array.from(targetPair) });
        this.segments.push({ skill: 'KEEP_POSE', segment: seg.id, target: targetName,
          success: false, failure_cause: 'recoverable_fall',
          duration_s: (this.s.tick - segStartTick) * CONTROL_DT,
          dwell_s: Math.max(0, dwell) * CONTROL_DT, max_errors: maxErr,
          last_pose_metrics: pmAug, fall_evidence: fallRes.evidence, fall_detector: fallRes,
          interrupted: true, completion_claimed: false, outcome: OUTCOME.RECOVERABLE_FALL });
        return [OUTCOME.RECOVERABLE_FALL, st, { fall_detector: fallRes,
          fall_evidence: fallRes.evidence, signals: sig, interrupted_skill: 'KEEP_POSE',
          interrupted_segment: seg.id, pose_metrics: pmAug,
          interrupted_command: Array.from(targetPair) }];
      }
      const isSit = !!(targetName === 'SIT'
        || ((targetPair[0] - targetPair[1]) / 0.40 > Math.sin(22.0 * Math.PI / 180.0)));
      const baseF = pmAug.base_contact_force_n;
      const sitAllowed = !!(isSit && pmAug.pitch_deg > 12.0 && baseF < 0.80 * pmAug.weight_n);
      const baseBad = !!(baseF > 1.0 && !sitAllowed);
      const nonfallBad = !!(baseBad || !pmAug.safe_pose);
      if (nonfallBad && !fallRes.candidate) {
        this.subphase = 'FAILED';
        this.event('safety_violation', { phase: 'KEEP_POSE', segment: seg.id, safety: sf,
          pose_metrics: pmAug, base_bad: baseBad, outcome: OUTCOME.TERMINAL_UNSAFE });
        this.segments.push({ skill: 'KEEP_POSE', segment: seg.id, target: targetName,
          success: false, failure_cause: 'safety_violation_nonfall',
          duration_s: (this.s.tick - segStartTick) * CONTROL_DT, safety: sf,
          base_bad: baseBad, last_pose_metrics: pmAug, outcome: OUTCOME.TERMINAL_UNSAFE });
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: `keep_pose_safety_violation:${seg.id}`,
          sf, base_bad: baseBad }];
      }
      const complete = p4Guard ? !!p4Dwell.ready_event : dwell >= holdTicks;
      if (complete) {
        segTicks = this.s.tick - segStartTick;
        const duration = segTicks * CONTROL_DT;
        const displacement = Math.hypot(st.local_pos[0] - entryPos[0], st.local_pos[1] - entryPos[1]);
        const ev = { skill: 'KEEP_POSE', segment: seg.id, target: targetName, success: true,
          failure_cause: null, duration_s: duration,
          dwell_ticks: p4Guard ? p4Dwell.dwell : dwell,
          dwell_s: ((p4Guard ? p4Dwell.dwell : dwell) - 1) * CONTROL_DT,
          max_dwell_s: ((p4Guard ? p4Dwell.max_dwell : maxDwell) - 1) * CONTROL_DT,
          ready_dwell_s: p4Guard && p4Dwell.dwell > 0 ? (p4Dwell.dwell - 1) * CONTROL_DT : null,
          max_ready_dwell_s: p4Guard && p4Dwell.max_dwell > 0 ? (p4Dwell.max_dwell - 1) * CONTROL_DT : null,
          max_errors: maxErr, final_pose_metrics: pmAug,
          root_displacement_during_segment_m: displacement,
          guard: p4Guard ? 'p4_source_compatible_25ticks_8s' : 'pose_hold',
          p4_guard: p4Guard ? lastP4 : null,
          old_r1_four_paw_gate_counterfactual: p4Guard ? lastOld : null,
          old_r1_four_paw_ever_ready: p4Guard ? !!oldDwell.ready_event : null,
          old_r1_four_paw_max_dwell_s: p4Guard ? Math.max(0, oldDwell.max_dwell - 1) * CONTROL_DT : null,
          total_foot_vertical_fraction: sig.total_foot_vertical_fraction,
          contact_count: sig.contact_count, loaded_paws: sig.loaded_paws,
          foot_vertical_forces_n: sig.foot_vertical_forces_n,
          pose_ok: !!pmAug.pose_ok, outcome: OUTCOME.SUCCESS };
        this.segments.push(ev);
        this.event('keep_pose_segment_complete', ev);
        if (p4Guard) {
          this.event('p4_source_guard_ready_to_walk', { tick: this.s.tick,
            time_s: this.s.tick * CONTROL_DT, segment: seg.id,
            target_m: Array.from(targetPair), p4_guard: lastP4,
            p4_dwell_ticks: p4Dwell.dwell, p4_ready_tick: p4Dwell.ready_tick,
            old_r1_four_paw_gate_counterfactual: lastOld,
            old_r1_four_paw_ever_ready: !!oldDwell.ready_event,
            old_r1_four_paw_max_dwell_s: Math.max(0, oldDwell.max_dwell - 1) * CONTROL_DT,
            contact_count: sig.contact_count, loaded_paws: sig.loaded_paws,
            foot_contact: sig.foot_contact, foot_vertical_forces_n: sig.foot_vertical_forces_n,
            total_foot_vertical_fraction: sig.total_foot_vertical_fraction,
            all_four_paws_loaded: sig.loaded_paws >= 4, safety_clean: true,
            phase_r2_clean: phaseR2Clean });
        }
        return [OUTCOME.SUCCESS, st, ev];
      }
    }
  }

  // ------------------------------------------------------------------ WALK segment (R12/R15)
  _segTargetTwist(seg, speeds) {
    const kind = seg.kind;
    // R1.5 intervention: pure in-place turn rate override only for 11a/11b
    if (kind === 'inplace_turn' && (seg.id === 'turn_cw' || seg.id === 'turn_ccw')) {
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      return [0.0, 0.0, sign * this.inplaceTurnWz];
    }
    // R12 timed compact arc override
    if (kind === 'timed_circle') {
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      const v = Number(speeds.circle_vx_mps);
      const R = Number(seg.radius_m);
      return [v, 0.0, sign * v / R];
    }
    if (kind === 'straight') {
      const d = seg.direction;
      if (d === 'forward') return [Number(speeds.forward_vx_mps), 0.0, 0.0];
      if (d === 'backward') return [Number(speeds.backward_vx_mps), 0.0, 0.0];
      if (d === 'right') return [0.0, -Number(speeds.strafe_vy_mps), 0.0];
      if (d === 'left') return [0.0, Number(speeds.strafe_vy_mps), 0.0];
    }
    if (kind === 'circle') {
      const v = Number(speeds.circle_vx_mps);
      const R = Number(seg.radius_m);
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      return [v, 0.0, sign * v / R];
    }
    if (kind === 'inplace_turn') {
      const w = Number(speeds.turn_wz_radps);
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      return [0.0, 0.0, sign * w];
    }
    if (kind === 'pivot') {
      const w = Number(speeds.pivot_wz_radps);
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      const px = seg.point === 'front' ? HEAD_X_M : REAR_PIVOT_M;
      return [0.0, -sign * w * px, sign * w];
    }
    throw new Error(`unsupported walk segment ${JSON.stringify(seg)}`);
  }
  _pivotXy(st, pivotLocal) {
    const R = quatToMat(st.root_quat_w);
    const p = matMulVec(R, pivotLocal);
    return [st.root_pos_w[0] + p[0], st.root_pos_w[1] + p[1]];
  }
  _evaluateWalkSegment(seg, m, activeRadius, maxCross, maxDisp, maxPivotDrift,
                       activeYawDelta, finalYawDelta, pathLen, tol) {
    const kind = seg.kind;
    if (kind === 'straight') {
      const target = Number(seg.target_m);
      const tolM = Math.max(Number(tol.translation_abs_m), Number(tol.translation_frac) * Math.abs(target));
      const progress = Number(m.progress_m ?? 0.0);
      const err = Math.abs(progress - target);
      const ok = (err <= tolM && Number(m.max_cross_track_abs_m ?? maxCross) <= Number(tol.straight_lateral_dev_max_m));
      m.final_translation_error_m = err; m.translation_tolerance_m = tolM;
      return [ok, ok ? null : `translation_error_${err.toFixed(3)}_or_lateral_${maxCross.toFixed(3)}`];
    }
    if (kind === 'circle') {
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      const targetCov = 2.0 * Math.PI * Number(seg.revolutions);
      const targetYaw = sign * targetCov;
      const yawErr = Math.abs(finalYawDelta - targetYaw);
      const radiusErr = Number.isFinite(activeRadius) ? Math.abs(activeRadius - Number(seg.radius_m)) : Infinity;
      const closure = Number(m.closure_m ?? NaN);
      m.circle_yaw_error_deg = yawErr * DEG; m.circle_radius_error_m = radiusErr;
      const ok = (yawErr * DEG <= Number(tol.circle_angular_coverage_abs_deg))
        && (radiusErr <= Number(tol.circle_radius_abs_err_m))
        && (!Number.isFinite(closure) || closure <= Number(tol.circle_closure_max_m));
      return [ok, ok ? null : `yaw_err_deg=${(yawErr*DEG).toFixed(2)},radius_err=${radiusErr.toFixed(3)},closure=${closure.toFixed(3)}`];
    }
    if (kind === 'inplace_turn') {
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      const targetYaw = sign * Math.abs(Number(seg.angle_deg) * Math.PI / 180.0);
      const yawErr = Math.abs(finalYawDelta - targetYaw);
      const trans = Number(m.max_inplace_displacement_m ?? maxDisp);
      m.turn_yaw_error_deg = yawErr * DEG;
      m.inplace_translation_m = Number(m.inplace_translation_m ?? 0.0);
      m.max_inplace_translation_m = trans;
      const ok = (yawErr * DEG <= Number(tol.turn_abs_deg))
        && (trans <= Number(tol.inplace_translation_max_m));
      return [ok, ok ? null : `yaw_err_deg=${(yawErr*DEG).toFixed(2)},trans=${trans.toFixed(3)}`];
    }
    if (kind === 'pivot') {
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      const targetYaw = sign * Math.abs(Number(seg.angle_deg) * Math.PI / 180.0);
      const yawErr = Math.abs(finalYawDelta - targetYaw);
      const drift = Number(m.max_pivot_drift_m ?? maxPivotDrift);
      m.pivot_yaw_error_deg = yawErr * DEG; m.pivot_drift_max_m = drift;
      const ok = (yawErr * DEG <= Number(tol.pivot_yaw_abs_deg))
        && (drift <= Number(tol.pivot_point_drift_max_m));
      return [ok, ok ? null : `yaw_err_deg=${(yawErr*DEG).toFixed(2)},pivot_drift=${drift.toFixed(3)}`];
    }
    return [false, 'unknown_segment_kind'];
  }

  async runWalkSegmentR12(st, seg, enter, itemId = null) {
    this.skill = 'WALK'; this.subphase = 'ACTIVE'; this.activeActor = 'WALK_DPVC';
    this.segmentLabel = seg.label;
    this.fallDetector.reset();
    const ad = this.adapters.walk;
    const walkProt = this.prot.walk;
    const speeds = walkProt.command_speeds;
    const tol = walkProt.tolerances;
    const label = seg.label, kind = seg.kind;
    const timed = kind === 'timed_circle';
    const targetTwist = this._segTargetTwist(seg, speeds);
    let yawRaw = yawFromQuat(st.root_quat_w);
    let yawUnwrapped = yawRaw, prevYawRaw = yawRaw;
    let prevPosXy = [st.local_pos[0], st.local_pos[1]];
    const entryPos = [st.local_pos[0], st.local_pos[1]];
    const entryYawUnwrapped = yawUnwrapped, entryYawRaw = yawRaw;
    const c = Math.cos(entryYawRaw), s_ = Math.sin(entryYawRaw);
    const fwd = [c, s_], left = [-s_, c];
    let pivotLocal = null, segPivotEntry = null;
    if (kind === 'pivot') {
      pivotLocal = seg.point === 'front' ? [HEAD_X_M, HEAD_Y_M, HEAD_Z_M] : [REAR_PIVOT_M, 0.0, 0.0];
      segPivotEntry = this._pivotXy(st, pivotLocal);
    }
    const v15 = makeV15State(st, this.s);
    if (enter) {
      const status = ad.enter(v15, targetTwist);
      this._walkEntered = true;
      this.event('walk_entered', { command: targetTwist, segment: label,
        entry_heading_yaw: entryYawRaw, entry_pos_local: entryPos.slice(), status, item_id: itemId });
    } else {
      const status = ad.updateCommand(targetTwist, v15);
      this.event('walk_segment_started', { command: targetTwist, segment: label,
        entry_heading_yaw: entryYawRaw, entry_pos_local: entryPos.slice(), status, item_id: itemId });
    }
    const segStartTick = this.s.tick;
    const timeoutTicks = Math.round(Number(seg.timeout_s) / CONTROL_DT);
    const windowTicks = timed ? (seg.window_ticks ?? 100) | 0 : null;
    let activeTicks = 0, pathLenActive = 0.0, maxCross = 0.0, maxDisp = 0.0;
    let prevXy = prevPosXy.slice();
    let stopInfo = null, activeYawDelta = 0.0, activeRadiusEst = NaN, maxPivotDrift = 0.0;
    let lastMetrics = {}, reachedStop = false;
    const arcPoints = timed ? [entryPos.slice()] : [];
    const deliveredHist = [];
    let arcWindow = null;
    const commandFirstTick = this.s.tick + 1;
    // ---------------- active command phase
    while (true) {
      if (this._checkEpisodeDeadline() || this._checkGlobalCap()) {
        this.subphase = 'FAILED';
        this.event('episode_deadline', { phase: 'WALK', segment: label });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'episode_or_global_cap_walk', segment: label }];
      }
      if (activeTicks >= timeoutTicks) {
        this.subphase = 'FAILED';
        const ev = { skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'timeout', duration_s: activeTicks * CONTROL_DT,
          metrics: lastMetrics, outcome: OUTCOME.BENIGN_TIMEOUT };
        this.segments.push(ev); this.event('walk_segment_timeout', ev);
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: `walk_timeout:${label}`, segment: label, metrics: lastMetrics }];
      }
      await this._gate();
      const v15cur = makeV15State(st, this.s);
      const tgt = await ad.infer(v15cur);
      const deliv = ad.deliveredTwist();
      if (timed) deliveredHist.push(Array.from(deliv));
      const stNew = this.s.step(tgt);
      if (stNew.abi_max_abs_err > 1e-5) {
        this.subphase = 'FAILED'; this.event('abi_mismatch', { phase: 'WALK', error: stNew.abi_max_abs_err });
        return [OUTCOME.NUMERICAL_INFRA, stNew, { cause: 'abi_mismatch_walk', error: stNew.abi_max_abs_err }];
      }
      activeTicks += 1;
      const newRaw = yawFromQuat(stNew.root_quat_w);
      yawUnwrapped = yawUnwrapped + wrapAngle(newRaw - prevYawRaw);
      prevYawRaw = newRaw; yawRaw = newRaw;
      const curXy = [stNew.local_pos[0], stNew.local_pos[1]];
      const dxy = [curXy[0] - entryPos[0], curXy[1] - entryPos[1]];
      const stepXy = [curXy[0] - prevXy[0], curXy[1] - prevXy[1]];
      pathLenActive += Math.hypot(stepXy[0], stepXy[1]);
      const yawDelta = yawUnwrapped - entryYawUnwrapped;
      activeYawDelta = yawDelta;
      const m = { yaw_delta_rad: yawDelta, yaw_delta_deg: yawDelta * DEG, path_len_m: pathLenActive };
      if (kind === 'straight') {
        const fwdDisp = dxy[0]*fwd[0] + dxy[1]*fwd[1];
        const latDisp = dxy[0]*left[0] + dxy[1]*left[1];
        const direction = seg.direction;
        let progress, cross;
        if (direction === 'forward') { progress = fwdDisp; cross = latDisp; }
        else if (direction === 'backward') { progress = -fwdDisp; cross = latDisp; }
        else if (direction === 'right') { progress = -latDisp; cross = fwdDisp; }
        else { progress = latDisp; cross = fwdDisp; }
        maxCross = Math.max(maxCross, Math.abs(cross));
        Object.assign(m, { progress_m: progress, cross_track_m: cross,
          signed_forward_m: fwdDisp, signed_left_m: latDisp, max_cross_track_abs_m: maxCross });
        if (progress >= Number(seg.target_m) - Number(seg.stop_lead_m ?? 0.10)) {
          stopInfo = { reason: 'target_reached', active_ticks: activeTicks,
            stop_progress_m: progress, stop_elapsed_s: activeTicks * CONTROL_DT };
          reachedStop = true;
        }
      } else if (kind === 'timed_circle') {
        const sign = seg.direction === 'cw' ? -1.0 : 1.0;
        const coverage = sign * yawDelta;
        const fwdDisp = dxy[0]*fwd[0] + dxy[1]*fwd[1];
        const latDisp = dxy[0]*left[0] + dxy[1]*left[1];
        activeRadiusEst = pathLenActive / Math.max(Math.abs(yawDelta), 1e-6);
        Object.assign(m, { coverage_rad: coverage, coverage_deg: coverage * DEG,
          signed_yaw_rad: yawDelta, forward_displacement_m: fwdDisp,
          left_displacement_m: latDisp, radius_estimate_m: activeRadiusEst,
          path_len_m: pathLenActive, window_ticks_target: windowTicks });
        arcPoints.push(curXy.slice());
        if (activeTicks >= windowTicks) {
          stopInfo = { reason: 'timed_window_complete', active_ticks: activeTicks,
            window_ticks: windowTicks, stop_elapsed_s: activeTicks * CONTROL_DT,
            command_first_tick: commandFirstTick, command_last_tick: this.s.tick,
            effective_window_s: activeTicks * CONTROL_DT };
          arcWindow = { active_ticks: activeTicks, active_duration_s: activeTicks * CONTROL_DT,
            signed_yaw_rad: yawDelta, signed_coverage_dir: coverage,
            forward_displacement_m: fwdDisp, left_displacement_m: latDisp,
            path_len_m: pathLenActive, radius_estimate_m: activeRadiusEst,
            arc_points: arcPoints.map(p => p.slice()), delivered_hist: deliveredHist.map(x => x.slice()),
            command_first_tick: commandFirstTick, command_last_tick: this.s.tick };
          reachedStop = true;
        }
      } else if (kind === 'inplace_turn') {
        const sign = seg.direction === 'cw' ? -1.0 : 1.0;
        const coverage = sign * yawDelta;
        const targetCov = Math.abs(Number(seg.angle_deg) * Math.PI / 180.0);
        const dispNorm = Math.hypot(dxy[0], dxy[1]);
        maxDisp = Math.max(maxDisp, dispNorm);
        Object.assign(m, { coverage_rad: coverage, coverage_deg: coverage * DEG,
          inplace_translation_m: dispNorm, max_inplace_displacement_m: maxDisp });
        if (coverage >= targetCov - Number(seg.stop_lead_rad ?? 0.16)) {
          stopInfo = { reason: 'target_reached', active_ticks: activeTicks,
            stop_coverage_rad: coverage, stop_elapsed_s: activeTicks * CONTROL_DT };
          reachedStop = true;
        }
      } else if (kind === 'pivot') {
        const sign = seg.direction === 'cw' ? -1.0 : 1.0;
        const coverage = sign * yawDelta;
        const targetCov = Math.abs(Number(seg.angle_deg) * Math.PI / 180.0);
        const pxy = this._pivotXy(stNew, pivotLocal);
        const drift = Math.hypot(pxy[0]-segPivotEntry[0], pxy[1]-segPivotEntry[1]);
        maxPivotDrift = Math.max(maxPivotDrift, drift);
        Object.assign(m, { coverage_rad: coverage, coverage_deg: coverage * DEG,
          pivot_drift_m: drift, max_pivot_drift_m: maxPivotDrift });
        if (coverage >= targetCov - Number(seg.stop_lead_rad ?? 0.12)) {
          stopInfo = { reason: 'target_reached', active_ticks: activeTicks,
            stop_coverage_rad: coverage, stop_elapsed_s: activeTicks * CONTROL_DT };
          reachedStop = true;
        }
      }
      lastMetrics = Object.assign({}, m);
      const [fallRes, sf, sig, fatalNames] = this._observeFallTick(stNew, 'WALK', false);
      const walkBad = !!(sf.nonfinite || sf.severe_base_head || sf.severe_leg || sf.severe_impact
        || sf.out_of_arena_low_z || sf.out_of_arena_high_z || sf.wall_or_fence_contact
        || sf.base_contact || sf.fall);
      this.traceTick(stNew, { gate_accept: walkBad ? 0.0 : 1.0,
        cmd_vx: targetTwist[0], cmd_vy: targetTwist[1], cmd_wz: targetTwist[2],
        deliv_vx: deliv[0], deliv_vy: deliv[1], deliv_wz: deliv[2],
        yaw_unwrapped: yawUnwrapped,
        seg_metric_a: m.progress_m ?? m.coverage_rad ?? 0.0,
        seg_metric_b: m.cross_track_m ?? m.radius_estimate_m ?? m.pivot_drift_m ?? 0.0,
        seg_metric_c: m.pivot_drift_m ?? m.inplace_translation_m ?? m.path_len_m ?? 0.0 },
        { requested_target: tgt,
          actor_action: (() => { const a = new Float32Array(12); for (let i = 0; i < 12; i++) a[i] = (stNew.applied_target[i] - DEFAULT_JOINT_POS[i]) / ACTION_SCALE_RAD; return a; })() });
      st = stNew;
      prevXy = curXy.slice();
      if (fatalNames.length) {
        this.subphase = 'FAILED';
        this.event('safety_violation', { phase: 'WALK', segment: label, safety: sf,
          fatal_names: fatalNames, metrics: m, outcome: OUTCOME.TERMINAL_UNSAFE });
        this.segments.push({ skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'terminal_safety_violation', duration_s: activeTicks * CONTROL_DT,
          metrics: m, safety: sf, fatal_names: fatalNames, outcome: OUTCOME.TERMINAL_UNSAFE });
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: `walk_terminal_safety:${label}`,
          fatal_names: fatalNames, sf, metrics: m, segment: label }];
      }
      if (fallRes.triggered) {
        this.subphase = 'FAILED';
        let nominal = null;
        if (kind === 'straight') nominal = Number(seg.target_m ?? 0.0) - Number(m.progress_m ?? 0.0);
        else if (kind === 'timed_circle') nominal = (windowTicks - activeTicks) * CONTROL_DT;
        else if (kind === 'inplace_turn' || kind === 'pivot') nominal = Number(seg.angle_deg) * Math.PI / 180.0 - Number(m.coverage_rad ?? 0.0);
        this.event('walk_interrupted_by_recoverable_fall', { segment: label, kind,
          fall_evidence: fallRes.evidence, fall_detector: fallRes, metrics: m,
          interrupted_command: targetTwist });
        this.segments.push({ skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'recoverable_fall', duration_s: activeTicks * CONTROL_DT,
          metrics: m, fall_evidence: fallRes.evidence, fall_detector: fallRes,
          interrupted: true, completion_claimed: false, outcome: OUTCOME.RECOVERABLE_FALL });
        return [OUTCOME.RECOVERABLE_FALL, st, { fall_detector: fallRes,
          fall_evidence: fallRes.evidence, signals: sig, metrics: m,
          interrupted_skill: 'WALK', interrupted_segment: label, interrupted_kind: kind,
          interrupted_command: targetTwist, nominal_remaining: nominal, active_ticks: activeTicks }];
      }
      if (walkBad && !fallRes.candidate) {
        this.subphase = 'FAILED';
        this.event('safety_violation', { phase: 'WALK', segment: label, safety: sf,
          metrics: m, outcome: OUTCOME.TERMINAL_UNSAFE });
        this.segments.push({ skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'safety_violation', duration_s: activeTicks * CONTROL_DT,
          metrics: m, safety: sf, outcome: OUTCOME.TERMINAL_UNSAFE });
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: `walk_safety_violation:${label}`, sf, metrics: m }];
      }
      if (reachedStop) break;
    }
    // ---------------- zero-command brake / inter-segment pause
    this.subphase = 'BRAKE';
    ad.updateCommand([0.0, 0.0, 0.0], makeV15State(st, this.s));
    const brakeCfg = walkProt.between_segment_zero;
    const brakeMaxTicks = Math.round(Number(brakeCfg.max_wait_s) / CONTROL_DT);
    let brakeTicks = 0, brakeStop = null;
    while (true) {
      if (this._checkEpisodeDeadline() || this._checkGlobalCap()) {
        this.subphase = 'FAILED';
        this.event('episode_deadline', { phase: 'WALK_BRAKE', segment: label });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'episode_or_global_cap_walk_brake', segment: label }];
      }
      if (brakeTicks >= brakeMaxTicks) {
        brakeStop = { reason: 'brake_timeout', brake_ticks: brakeTicks,
          elapsed_s: brakeTicks * CONTROL_DT,
          speed: Math.hypot(...st.root_lin_vel_w) };
        break;
      }
      await this._gate();
      const v15b = makeV15State(st, this.s);
      const tgtB = await ad.infer(v15b);
      const delivB = ad.deliveredTwist();
      const speedNow = Math.hypot(...st.root_lin_vel_w);
      if (brakeTicks > 0 && (Math.abs(delivB[0]) + Math.abs(delivB[1]) + Math.abs(delivB[2]) <= 1e-6
          && speedNow <= Number(brakeCfg.speed_threshold_mps))) {
        brakeStop = { reason: 'low_speed_delivered_zero', brake_ticks: brakeTicks,
          elapsed_s: brakeTicks * CONTROL_DT };
        this._refundGate();
        break;
      }
      const stNew = this.s.step(tgtB);
      if (stNew.abi_max_abs_err > 1e-5) {
        this.subphase = 'FAILED'; this.event('abi_mismatch', { phase: 'WALK_BRAKE', error: stNew.abi_max_abs_err });
        return [OUTCOME.NUMERICAL_INFRA, stNew, { cause: 'abi_mismatch_walk_brake', error: stNew.abi_max_abs_err }];
      }
      brakeTicks += 1;
      const newRaw = yawFromQuat(stNew.root_quat_w);
      yawUnwrapped = yawUnwrapped + wrapAngle(newRaw - prevYawRaw);
      prevYawRaw = newRaw; yawRaw = newRaw;
      const curXy = [stNew.local_pos[0], stNew.local_pos[1]];
      pathLenActive += Math.hypot(curXy[0] - prevXy[0], curXy[1] - prevXy[1]);
      const [fallResB, sfB, sigB, fatalB] = this._observeFallTick(stNew, 'WALK', false);
      this.traceTick(stNew, { gate_accept: 0.0, cmd_vx: 0.0, cmd_vy: 0.0, cmd_wz: 0.0,
        deliv_vx: delivB[0], deliv_vy: delivB[1], deliv_wz: delivB[2],
        yaw_unwrapped: yawUnwrapped },
        { requested_target: tgtB,
          actor_action: (() => { const a = new Float32Array(12); for (let i = 0; i < 12; i++) a[i] = (stNew.applied_target[i] - DEFAULT_JOINT_POS[i]) / ACTION_SCALE_RAD; return a; })() });
      st = stNew;
      prevXy = curXy.slice();
      if (fatalB.length) {
        this.subphase = 'FAILED';
        this.event('safety_violation', { phase: 'WALK_BRAKE', segment: label, safety: sfB,
          fatal_names: fatalB, outcome: OUTCOME.TERMINAL_UNSAFE });
        this.segments.push({ skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'terminal_safety_violation_during_brake',
          duration_s: (this.s.tick - segStartTick) * CONTROL_DT, safety: sfB,
          fatal_names: fatalB, outcome: OUTCOME.TERMINAL_UNSAFE });
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: `walk_brake_terminal_safety:${label}`,
          fatal_names: fatalB, sf: sfB, segment: label }];
      }
      if (fallResB.triggered) {
        this.subphase = 'FAILED';
        this.event('walk_brake_interrupted_by_recoverable_fall', { segment: label,
          fall_evidence: fallResB.evidence, fall_detector: fallResB });
        this.segments.push({ skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'recoverable_fall_during_brake',
          duration_s: (this.s.tick - segStartTick) * CONTROL_DT,
          fall_evidence: fallResB.evidence, fall_detector: fallResB,
          interrupted: true, completion_claimed: false, outcome: OUTCOME.RECOVERABLE_FALL });
        return [OUTCOME.RECOVERABLE_FALL, st, { fall_detector: fallResB,
          fall_evidence: fallResB.evidence, signals: sigB, interrupted_skill: 'WALK',
          interrupted_segment: label, interrupted_kind: kind,
          interrupted_command: targetTwist, nominal_remaining: null, phase: 'WALK_BRAKE' }];
      }
      const sfBadNonfall = !!((sfB.base_contact || sfB.nonfinite || sfB.severe_base_head
        || sfB.severe_leg || sfB.severe_impact || sfB.out_of_arena_low_z || sfB.out_of_arena_high_z
        || sfB.wall_or_fence_contact) && !fallResB.candidate);
      if (sfBadNonfall) {
        this.subphase = 'FAILED';
        this.event('safety_violation', { phase: 'WALK_BRAKE', segment: label, safety: sfB,
          outcome: OUTCOME.TERMINAL_UNSAFE });
        this.segments.push({ skill: 'WALK', segment: label, kind, success: false,
          failure_cause: 'safety_violation_during_brake',
          duration_s: (this.s.tick - segStartTick) * CONTROL_DT, safety: sfB,
          outcome: OUTCOME.TERMINAL_UNSAFE });
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: `walk_brake_safety_violation:${label}` }];
      }
    }
    // ---------------- final segment evaluation
    const totalDuration = (this.s.tick - segStartTick) * CONTROL_DT;
    const closureM = Math.hypot(st.local_pos[0] - entryPos[0], st.local_pos[1] - entryPos[1]);
    const finalYawDelta = yawUnwrapped - entryYawUnwrapped;
    let segOk, segFailReason, evalInfo = null;
    if (timed && arcWindow !== null) {
      const fit = fitCirclePoints(arcWindow.arc_points);
      const dh = arcWindow.delivered_hist;
      const dur = arcWindow.active_duration_s;
      const sign = seg.direction === 'cw' ? -1.0 : 1.0;
      const mean = (idx) => {
        if (!dh.length) return NaN;
        let s = 0; for (const row of dh) s += row[idx];
        return s / dh.length;
      };
      const arcMetrics = {
        active_ticks: arcWindow.active_ticks | 0,
        active_duration_s: dur,
        signed_yaw_rad: arcWindow.signed_yaw_rad,
        signed_yaw_delta_rad: arcWindow.signed_yaw_rad,
        coverage_rad: arcWindow.signed_yaw_rad,
        coverage_deg: arcWindow.signed_yaw_rad * DEG,
        forward_displacement_m: arcWindow.forward_displacement_m,
        left_displacement_m: arcWindow.left_displacement_m,
        path_len_m: arcWindow.path_len_m,
        radius_estimate_m: arcWindow.radius_estimate_m,
        mean_forward_speed_mps: arcWindow.path_len_m / Math.max(dur, 1e-9),
        mean_yaw_rate_radps: arcWindow.signed_yaw_rad / Math.max(dur, 1e-9),
        delivered_mean_vx_mps: mean(0), delivered_mean_vy_mps: mean(1), delivered_mean_wz_radps: mean(2),
        target_vx_mps: Number(seg.vx_cmd_mps ?? speeds.circle_vx_mps),
        target_wz_radps: Number(seg.wz_cmd_radps ?? targetTwist[2]),
        fit_radius_m: fit.fit_radius_m, fit_rms_residual_m: fit.fit_rms_residual_m,
        fit_center_xy: fit.fit_center_xy, n_fit_points: fit.n_points,
        curvature_1_per_m: (Number.isFinite(fit.fit_radius_m) && fit.fit_radius_m > 0) ? 1.0 / fit.fit_radius_m : NaN,
        radius_error_vs_cmd_m: Number.isFinite(fit.fit_radius_m) ? Math.abs(fit.fit_radius_m - Number(seg.radius_m ?? 1.5)) : NaN,
        safety_ok: true,
        command_first_tick: arcWindow.command_first_tick,
        command_last_tick: arcWindow.command_last_tick,
      };
      [segOk, segFailReason, evalInfo] = evaluateTimedArc(arcMetrics, seg, this.arcCfg);
      arcMetrics.evaluation = evalInfo;
      arcMetrics.expected_signed_yaw_rad = evalInfo.expected_signed_yaw_rad;
      arcMetrics.expected_path_len_m = evalInfo.expected_path_len_m;
      arcMetrics.closure_m_after_brake = closureM;
      arcMetrics.total_yaw_delta_after_brake_rad = finalYawDelta;
      arcMetrics.total_duration_s = totalDuration;
      arcMetrics.stop = stopInfo; arcMetrics.brake = brakeStop; arcMetrics.braking = true;
      lastMetrics = arcMetrics;
    } else {
      lastMetrics = Object.assign({}, lastMetrics);
      lastMetrics.closure_m = closureM; lastMetrics.final_yaw_delta_rad = finalYawDelta;
      lastMetrics.braking = true; lastMetrics.stop = stopInfo; lastMetrics.brake = brakeStop;
      [segOk, segFailReason] = this._evaluateWalkSegment(seg, lastMetrics, activeRadiusEst,
        maxCross, maxDisp, maxPivotDrift, activeYawDelta, finalYawDelta, pathLenActive, tol);
    }
    const segEv = { skill: 'WALK', segment: label, kind, success: !!segOk,
      failure_cause: segFailReason, active_duration_s: activeTicks * CONTROL_DT,
      total_duration_s: totalDuration, entry_pos_local: entryPos.slice(),
      entry_yaw_rad: entryYawRaw, final_pos_local: [st.local_pos[0], st.local_pos[1], st.local_pos[2]],
      final_yaw_rad: yawRaw, stop: stopInfo, brake: brakeStop, metrics: lastMetrics,
      item_id: itemId, outcome: segOk ? OUTCOME.SUCCESS : OUTCOME.BENIGN_TIMEOUT,
      arc_window_timed: timed,
      command_first_tick: timed ? commandFirstTick : null,
      command_last_tick: timed && arcWindow ? arcWindow.command_last_tick : null };
    this.segments.push(segEv);
    this.event('walk_segment_complete', segEv);
    if (!segOk) {
      this.event('walk_segment_accuracy_failed', { segment: label, reason: segFailReason });
      this.subphase = 'FAILED';
      return [OUTCOME.BENIGN_TIMEOUT, st, { cause: `walk_segment_failed:${label}:${segFailReason}`,
        segment: label, failure_cause: segFailReason, metrics: lastMetrics, outcome: OUTCOME.BENIGN_TIMEOUT }];
    }
    this.subphase = 'ACTIVE';
    return [OUTCOME.SUCCESS, st, segEv];
  }

  // ------------------------------------------------------------------ incidents / recovery chain (R12)
  _createIncident(st, interruptedSkill, pendingItem, detail, phaseAtDetection = null) {
    this.incidentCounter += 1;
    const incId = `inc${String(this.incidentCounter).padStart(3, '0')}`;
    const fd = detail?.fall_detector || {};
    let ev = detail?.fall_evidence || fd.evidence || {};
    const sig = detail?.signals || this._fallSignals(st);
    if (!ev || Object.keys(ev).length === 0) {
      ev = { tilt_deg: sig.tilt_deg, root_height_m: sig.root_height_m,
        loaded_paws: sig.loaded_paws, total_foot_vertical_fraction: sig.total_foot_vertical_fraction,
        base_contact_force_n: sig.base_contact_force_n, lin_speed_mps: sig.lin_speed_mps };
    }
    const inc = { incident_id: incId, detected_tick: this.s.tick | 0,
      detected_time_s: this.s.tick * CONTROL_DT, interrupted_skill: interruptedSkill,
      interrupted_item: pendingItem ? JSON.parse(JSON.stringify(pendingItem)) : null,
      phase_at_detection: phaseAtDetection || interruptedSkill,
      fall_evidence: JSON.parse(JSON.stringify(ev)), fall_detector_status: fd.status ?? null,
      fall_streak: fd.streak ?? null, fall_debounce_ticks: fd.debounce_ticks ?? null,
      all_measured_signals: JSON.parse(JSON.stringify(sig)),
      classification_before_wait: this._currentClassification(st),
      retry_entries_before_this_incident: this.retryBudget.entries,
      retry_budget_max_total: this.retryBudget.max_total,
      max_retriggered_recovery_cycles: this.retryBudget.max_retriggered,
      fatal_ever_at_detection: this.fatalEver.slice(), fatal_terminal_cleared: false,
      resume_after_recovery_planned: true };
    this.incidents.push(inc);
    this.event('fall_incident_recorded', { incident_id: incId,
      interrupted_skill: interruptedSkill, interrupted_item_id: pendingItem?.id ?? null,
      fall_evidence: inc.fall_evidence, retry_entries_before: this.retryBudget.entries,
      retry_budget_max_total: this.retryBudget.max_total });
    return inc;
  }
  _appendFollowup(incidentId, kind, data) {
    const rec = { incident_id: incidentId, tick: this.s.tick | 0,
      time_s: this.s.tick * CONTROL_DT, kind, data: JSON.parse(JSON.stringify(data)) };
    this.incidentFollowups.push(rec);
    this.event('incident_followup', { incident_id: incidentId, followup_kind: kind, followup_data: data });
  }
  _logRecoveryEntry(entryIndex, initialPlanned, pendingItem, cls, incidentId, reason) {
    const rec = { entry_index: entryIndex|0, tick: this.s.tick|0, time_s: this.s.tick * CONTROL_DT,
      initial_planned: !!initialPlanned,
      retriggered_index: Math.max(0, entryIndex - this.retryBudget.initial_planned),
      retry_budget_max_total: this.retryBudget.max_total,
      max_retriggered_cycles: this.retryBudget.max_retriggered,
      reason, incident_id: incidentId, pending_item_id: pendingItem?.id ?? null,
      actual_class_current_state: cls.actual_class,
      classification: JSON.parse(JSON.stringify(cls)) };
    this.recoveryEntries.push(rec);
    this.event('recovery_cycle_entry', rec);
  }
  _standP4Seg(segId, holdS, timeoutS) {
    return { id: segId, target_name: 'STAND', target_pair: DPPC_TARGETS.STAND,
      hold_s: holdS, timeout_s: timeoutS, require_ready_for_walk: true,
      guard: 'p4_source_compatible_25ticks_8s' };
  }
  _poseDefsR12(lst) {
    return lst.map(s => {
      const d = { id: s.id, target_name: s.target, target_pair: DPPC_TARGETS[s.target],
        hold_s: Number(s.hold_s), timeout_s: Number(s.timeout_s) };
      if (s.require_ready_for_walk) {
        d.require_ready_for_walk = true;
        d.guard = s.guard || 'p4_source_compatible_25ticks_8s';
      }
      return d;
    });
  }
  _makeWalkItems() {
    return this.prot.walk.segments.map(seg => ({ kind: 'walk_segment', id: seg.label,
      seg: JSON.parse(JSON.stringify(seg)), attempts: 0 }));
  }
  _makePoseItems(segDefs, phaseLabel, p4Default = false) {
    return segDefs.map(s => {
      const sg = JSON.parse(JSON.stringify(s));
      const isP4 = !!(sg.require_ready_for_walk || p4Default);
      return { kind: 'pose', id: sg.id, seg: sg, p4_guard: isP4,
        phase_label: phaseLabel, attempts: 0 };
    });
  }

  async _handleRecoverableFall(st, pendingItem, detail, interruptedSkill) {
    const inc = this._createIncident(st, interruptedSkill, pendingItem, detail, interruptedSkill);
    const incId = inc.incident_id;
    const [wOut, stW, wDet] = await this._waitForAdmissibleRecoveryStart(st, incId);
    this._appendFollowup(incId, 'wait_for_admissible_result', { outcome: wOut, detail: wDet });
    if (wOut !== OUTCOME.SUCCESS) {
      return [wOut, stW, { cause: wDet.cause, incident_id: incId, wait_detail: wDet }];
    }
    this._appendFollowup(incId, 'classification_after_wait', {
      classification: wDet.classification, wait_ticks: wDet.wait_ticks,
      wait_duration_s: wDet.wait_duration_s, hold_target: wDet.hold_target });
    const clsAfter = wDet.classification;
    this.event('recovery_dispatch_after_wait', { incident_id: incId,
      actual_class_current_state: clsAfter?.actual_class ?? null,
      classification: clsAfter, retry_entries_before: this.retryBudget.entries,
      retry_remaining: this.retryBudget.remainingTotal() });
    const [out, st2, det2] = await this._startRecoveryChain(stW, pendingItem, incId,
      'automatic_retry_after_recoverable_fall');
    this._appendFollowup(incId, 'recovery_chain_result', { outcome: out,
      stand_fulfilled: !!(det2 && det2.stand_fulfilled),
      entry_index: det2?.entry_index ?? null, cause: det2?.cause ?? null,
      retry_entries_now: this.retryBudget.entries,
      retry_remaining_now: this.retryBudget.remainingTotal() });
    return [out, st2, { incident_id: incId, chain_detail: det2,
      classification_after_wait: clsAfter }];
  }

  async _startRecoveryChain(st, pendingItem, incidentId, pendingReason = 'initial_planned_recovery') {
    let curIncident = incidentId;
    while (true) {
      if (this.fatalEver.length > 0) {
        return [OUTCOME.TERMINAL_UNSAFE, st, { cause: 'fatal_episode_flag_present_cannot_enter_recovery',
          fatal_ever: this.fatalEver.slice(), incident_id: curIncident }];
      }
      if (!this.retryBudget.canEnter()) {
        this.event('retry_limit_exhausted', { incident_id: curIncident,
          entries: this.retryBudget.entries, max_total: this.retryBudget.max_total,
          max_retriggered: this.retryBudget.max_retriggered });
        this.segments.push({ skill: 'RETRY_BUDGET', success: false,
          failure_cause: 'retry_limit_exhausted', entries: this.retryBudget.entries,
          max_total_entries: this.retryBudget.max_total,
          max_retriggered_cycles: this.retryBudget.max_retriggered,
          outcome: OUTCOME.RETRY_EXHAUSTED });
        return [OUTCOME.RETRY_EXHAUSTED, st, { cause: 'retry_limit_exhausted',
          entries_used: this.retryBudget.entries, max_total_entries: this.retryBudget.max_total,
          max_retriggered_cycles: this.retryBudget.max_retriggered, incident_id: curIncident }];
      }
      const cls = this._currentClassification(st);
      const safeNowPhase = !!(cls.phase_safe_now && this.fatalEver.length === 0);
      const latch = !!(cls.valid_start && safeNowPhase);
      this.phaseCtx = { latch, entry_index: this.retryBudget.entries + 1 };
      if (!latch) {
        this.event('recovery_start_invalid_or_unsafe', { incident_id: curIncident,
          classification: cls, phase_safe_now: safeNowPhase, fatal_ever: this.fatalEver.slice() });
        return [OUTCOME.BENIGN_TIMEOUT, st, { cause: 'invalid_or_unsafe_recovery_start',
          classification: cls, incident_id: curIncident, unsupported_recovery_start: true }];
      }
      const entryIdx = this.retryBudget.recordEntry();
      this.phaseCtx.entry_index = entryIdx;
      const initialPlannedEntry = entryIdx <= this.retryBudget.initial_planned;
      this._logRecoveryEntry(entryIdx, initialPlannedEntry, pendingItem, cls, curIncident, pendingReason);
      const [outR, stR, detR] = await this.runRecoverR12(st, entryIdx, cls, curIncident);
      if (outR === OUTCOME.BENIGN_TIMEOUT && detR.recovery_timeout_admissible) {
        this._appendFollowup(curIncident || `entry${entryIdx}`, 'recovery_timeout_admissible', {
          entry_index: entryIdx, reason: detR.cause, flag_tick_counts: detR.flag_tick_counts,
          classification: detR.current_classification,
          retry_remaining: this.retryBudget.remainingTotal() });
        this.event('recovery_timeout_retry_decision', { entry_index: entryIdx,
          retry_remaining: this.retryBudget.remainingTotal(), admissible_timeout: true });
        if (!this.retryBudget.canEnter()) continue;
        const [wOut, stW, wDet] = await this._waitForAdmissibleRecoveryStart(stR, curIncident || `entry${entryIdx}`);
        this._appendFollowup(curIncident || `entry${entryIdx}`, 'wait_after_recovery_timeout', {
          outcome: wOut, detail: wDet });
        if (wOut !== OUTCOME.SUCCESS) return [wOut, stW, wDet];
        this._recordFatal([]);
        st = stW;
        pendingReason = 'retry_after_recovery_timeout_in_admissible_fallen_orientation';
        continue;
      }
      if (outR !== OUTCOME.SUCCESS) {
        if (outR === OUTCOME.TERMINAL_UNSAFE || outR === OUTCOME.NUMERICAL_INFRA) {
          this._recordFatal(Object.entries(detR.flag_tick_counts || {}).filter(([k,v]) => v).map(([k]) => String(k)));
        }
        return [outR, stR, detR];
      }
      const recActor = detR.actor || this.adapters.recover[detR.actual_class || cls.actual_class];
      const [outS, stS, detS] = await this.runStabilizeR12(stR, recActor, entryIdx, curIncident);
      if (outS === OUTCOME.RECOVERABLE_FALL) {
        const inc2 = this._createIncident(stS, 'STABILIZE', pendingItem, detS, 'STABILIZE');
        this._appendFollowup(inc2.incident_id, 'stabilize_fall_wait_started', {
          entry_index: entryIdx, fall_evidence: detS.fall_evidence });
        const [wOut, stW, wDet] = await this._waitForAdmissibleRecoveryStart(stS, inc2.incident_id);
        this._appendFollowup(inc2.incident_id, 'wait_result_after_stabilize_fall', {
          outcome: wOut, detail: wDet });
        if (wOut !== OUTCOME.SUCCESS) return [wOut, stW, wDet];
        curIncident = inc2.incident_id; st = stW;
        pendingReason = 'retry_after_recoverable_fall_during_stabilize';
        continue;
      }
      if (outS !== OUTCOME.SUCCESS) {
        if (outS === OUTCOME.TERMINAL_UNSAFE || outS === OUTCOME.NUMERICAL_INFRA) {
          this._recordFatal(detS.fatal_names || []);
        }
        return [outS, stS, detS];
      }
      this._keepActive = false; this._walkEntered = false;
      const standSeg = this._standP4Seg('recovery_stand_ready', 0.5, this.p4Cfg.timeout_s);
      const maxStandRetries = this.retryCfg.pose_stand_timeout_retries ?? 0;
      let standRetriesUsed = 0, standAttempt = 0;
      let outP, stP, detP;
      while (true) {
        standAttempt += 1;
        [outP, stP, detP] = await this.runPoseSegmentR12(
          standAttempt === 1 ? stS : stP, standSeg, 'RECOVER',
          standAttempt === 1, true,
          standAttempt === 1 ? 'recovery_stand_ready' : `recovery_stand_retry${standAttempt - 1}`);
        if (outP === OUTCOME.BENIGN_TIMEOUT && detP && detP.not_a_fall) {
          const sfT = this.baseSafetyFlags(stP);
          const safeTimeout = !!(stP.state_finite && this._fatalNamesFromSf(sfT).length === 0
            && !sfT.fall && this.fatalEver.length === 0 && this._phaseSafeNow(stP));
          if (safeTimeout && standRetriesUsed < maxStandRetries) {
            standRetriesUsed += 1; this.standRetryCount += 1;
            this.event('stand_timeout_bounded_retry', { entry_index: entryIdx,
              incident_id: curIncident, stand_attempt: standAttempt,
              retries_used: standRetriesUsed, max_retries: maxStandRetries,
              reason: detP.cause, safe_timeout: true,
              policy: this.retryCfg.pose_stand_timeout_retry_policy,
              state_tilt_deg: this._fallSignals(stP).tilt_deg, state_finite: true });
            this._appendFollowup(curIncident || `entry${entryIdx}`, 'stand_timeout_bounded_retry', {
              entry_index: entryIdx, stand_attempt: standAttempt,
              retries_used: standRetriesUsed, timeout_cause: detP.cause,
              state_tilt_deg: this._fallSignals(stP).tilt_deg,
              policy: this.retryCfg.pose_stand_timeout_retry_policy });
            continue;
          }
        }
        break;
      }
      if (outP === OUTCOME.RECOVERABLE_FALL) {
        const inc3 = this._createIncident(stP, 'KEEP_POSE', pendingItem, detP, 'KEEP_POSE');
        this._appendFollowup(inc3.incident_id, 'recovery_stand_fall_wait_started', {
          entry_index: entryIdx, fall_evidence: detP.fall_evidence });
        const [wOut, stW, wDet] = await this._waitForAdmissibleRecoveryStart(stP, inc3.incident_id);
        this._appendFollowup(inc3.incident_id, 'wait_result_after_stand_fall', {
          outcome: wOut, detail: wDet });
        if (wOut !== OUTCOME.SUCCESS) return [wOut, stW, wDet];
        curIncident = inc3.incident_id; st = stW;
        pendingReason = 'retry_after_recoverable_fall_during_recovery_stand';
        continue;
      }
      this._keepActive = true; this._walkEntered = false;
      if (outP !== OUTCOME.SUCCESS) return [outP, stP, detP];
      this._appendFollowup(curIncident || `entry${entryIdx}`, 'recovery_chain_success', {
        entry_index: entryIdx, classification_at_start: cls,
        stabilize_duration_s: detS?.switch?.switch_time_s_from_stabilize ?? null,
        stand_p4_dwell_ticks: detP?.dwell_ticks ?? null,
        stand_contact_count: detP?.contact_count ?? null,
        stand_loaded_paws: detP?.loaded_paws ?? null });
      this.event('recovery_chain_stand_ready', { entry_index: entryIdx,
        incident_id: curIncident, classification_at_start: cls,
        phase_local_latch: !!this.phaseCtx.latch });
      return [OUTCOME.SUCCESS, stP, { stand_fulfilled: true, entry_index: entryIdx,
        classification_at_start: cls, incident_id: curIncident,
        stabilize_detail: detS, stand_detail: detP,
        phase_local_latch: !!this.phaseCtx.latch }];
    }
  }

  // ------------------------------------------------------------------ scenario (B_learned)
  _initialSnapshotR12(st, caseObj, scenario, initialClass) {
    const cls = st.start_classification;
    return { case_id: caseObj.case_id, scenario, requested_pose: caseObj.pose,
      actual_class: initialClass, start_valid: !!st.start_valid,
      initial_admissible: !!st.initial_admissible, classification: cls,
      initial_q_rad: Array.from(st.joint_pos), initial_quat_xyzw: Array.from(st.root_quat_w),
      initial_pos_local: Array.from(st.local_pos),
      initial_lin_vel_w: Array.from(st.root_lin_vel_w),
      initial_ang_vel_b: Array.from(st.root_ang_vel_b),
      initial_foot_forces: Array.from(st.foot_force_w).map((v,i,a) => v),
      initial_com_xy_local: Array.from(st.com_xy_local),
      friction_requested: caseObj.friction, friction_readback: st.friction_readback,
      settle_ticks: caseObj.settle_ticks, case: caseObj };
  }

  async runScenario(caseObj, opts = {}) {
    const scenario = opts.scenario || caseObj.scenario || 'B_learned';
    if (scenario !== 'B_learned') throw new Error(`unsupported browser scenario ${scenario}`);
    this.episodeCase = caseObj;
    this.segments = []; this.events = []; this.incidents = []; this.incidentFollowups = [];
    this.incidentCounter = 0; this.fatalEver = []; this.recoveryEntries = [];
    this.resumeLog = []; this.failureList = []; this.itemHistory = []; this.itemFinalOk = {};
    this.strictOk = true; this.standRetryCount = 0;
    this.phaseCtx = { latch: false, entry_index: 0 };
    this._keepActive = false; this._walkEntered = false; this._waitTicksTotal = 0;
    this.tickDurations = []; this.tickStages = []; this._lastGateT0 = null; this._lastGateStage = null;
    let finalOutcome = OUTCOME.SUCCESS, failCause = null;
    let queue = [];
    const st0 = this.s.resetFallenRequest(caseObj);
    const initialClass = st0.start_classification.actual_class;
    this.skill = 'NONE'; this.subphase = 'INIT'; this.segmentLabel = '';
    this.traceTick(st0, { gate_accept: 0.0 });
    this.initialSnapshot = this._initialSnapshotR12(st0, caseObj, scenario, initialClass);
    this.event('reset_classified', { actual_class: initialClass, requested_pose: caseObj.pose,
      requested_matches_actual: initialClass === caseObj.pose,
      classification: st0.start_classification, start_valid: !!st0.start_valid,
      initial_admissible: !!st0.initial_admissible, friction: st0.friction_readback,
      settle_ticks: caseObj.settle_ticks });
    let st = st0;
    let scriptItems = 0;
    this._activeStartWall = performance.now();
    if (!st0.start_valid) {
      finalOutcome = OUTCOME.BENIGN_TIMEOUT; failCause = 'invalid_start';
      this.failureList.push({ cause: failCause, kind: 'initial_reset' });
      this.strictOk = false;
    } else {
      this.retryBudget = new RetryBudget(this.retryCfg.initial_planned_recovery_count_starting_fallen ?? 1,
        this.retryCfg.max_retriggered_recovery_cycles ?? 2);
      const standId = 'B_pose_stand_ready';
      const standSeg = this._standP4Seg(standId, 0.5, this.p4Cfg.timeout_s);
      const pendingStandItem = { kind: 'pose', id: standId, seg: standSeg,
        p4_guard: true, phase_label: 'STABILIZE', attempts: 1 };
      const [out0, stAfter, det0] = await this._startRecoveryChain(st, pendingStandItem,
        'initial_planned', 'initial_planned_recovery_starting_fallen');
      this._appendFollowup('initial_planned', 'initial_chain_result', {
        outcome: out0, stand_fulfilled: !!det0?.stand_fulfilled,
        entry_index: det0?.entry_index ?? null, cause: det0?.cause ?? null });
      st = stAfter;
      if (out0 !== OUTCOME.SUCCESS) {
        finalOutcome = out0; failCause = det0?.cause || `initial_chain_failed:${out0}`;
        this.failureList.push({ cause: failCause, kind: 'initial_chain' });
        this.strictOk = false;
        this.itemFinalOk[standId] = false;
      } else {
        this.itemFinalOk[standId] = true;
        this.event('initial_recovery_stabilize_stand_chain_complete', { stand_id: standId,
          classification_at_start: det0?.classification_at_start ?? null });
        const walkItems = this._makeWalkItems();
        const finalDefs = this._poseDefsR12(this.prot.tests.A_compact.final_pose_sequence);
        const finalItems = this._makePoseItems(finalDefs, 'WALK');
        queue = walkItems.concat(finalItems);
        scriptItems = queue.length + 1;
      }
    }
    // ---------------- main item queue with task-pointer preservation + retries
    let qi = 0;
    while (qi < queue.length && finalOutcome === OUTCOME.SUCCESS) {
      const item = queue[qi];
      item.attempts = (item.attempts | 0) + 1;
      const attempt = item.attempts;
      if (item.kind === 'pose') {
        const enter = !this._keepActive;
        const [out, stN, det] = await this.runPoseSegmentR12(st, item.seg,
          item.phase_label || 'WALK', enter, !!item.p4_guard, item.id);
        this.itemHistory.push({ item_id: item.id, kind: 'pose', attempt, outcome: out,
          cause: det?.cause ?? null, tick: this.s.tick | 0 });
        if (out === OUTCOME.SUCCESS) {
          this._keepActive = true; this.itemFinalOk[item.id] = true;
          this.event('script_item_complete', { item_id: item.id, kind: 'pose', attempt });
          qi += 1; st = stN; continue;
        }
        if (out === OUTCOME.RECOVERABLE_FALL) {
          const [outH, stH, detH] = await this._handleRecoverableFall(stN, item, det, 'KEEP_POSE');
          if (outH !== OUTCOME.SUCCESS) {
            finalOutcome = outH;
            failCause = detH?.chain_detail?.cause ?? detH?.cause ?? `recovery_after_fall_failed:${outH}`;
            this.failureList.push({ cause: failCause, kind: 'fall_recovery', item_id: item.id });
            this.strictOk = false; this.itemFinalOk[item.id] = false; break;
          }
          this._keepActive = true; this._walkEntered = false; st = stH;
          if (item.p4_guard) {
            const rlog = { incident_id: detH?.incident_id ?? null, pending_item: item.id,
              decision: 'pending_standing_pointer_fulfilled_by_recovery_stand_p4_handover',
              interrupted_segment_completed: false, recovery_stand_segment_completed: true,
              reason: 'task pointer for STAND/first walking entry completed by post-recovery KEEP_POSE(STAND)+P4; interrupted segment itself not claimed complete' };
            this.resumeLog.push(rlog); this.event('resume_pending_item', rlog);
            this.itemFinalOk[item.id] = true;
            this.event('script_item_complete_after_retry_via_recovery_stand', { item_id: item.id, kind: 'pose' });
            qi += 1;
          } else {
            const rdec = resumeDecision(item, det);
            rdec.incident_id = detH?.incident_id ?? null;
            this.resumeLog.push(rdec); this.event('resume_pending_item', rdec);
            // keep same qi; reissue full pose command from actual standing state via updateCommand
          }
          continue;
        }
        if (out === OUTCOME.BENIGN_TIMEOUT) {
          if (!!item.p4_guard && det && det.not_a_fall) {
            const sfT = this.baseSafetyFlags(stN);
            const safeTimeout = !!(stN.state_finite && this._fatalNamesFromSf(sfT).length === 0
              && !sfT.fall && this.fatalEver.length === 0 && this._phaseSafeNow(stN));
            const used = item.stand_timeout_retries_used | 0;
            const maxR = this.retryCfg.pose_stand_timeout_retries ?? 0;
            if (safeTimeout && used < maxR) {
              item.stand_timeout_retries_used = used + 1; this.standRetryCount += 1;
              this.event('stand_timeout_bounded_retry', { item_id: item.id, stand_attempt: attempt,
                retries_used: used + 1, max_retries: maxR, reason: det.cause, safe_timeout: true,
                policy: this.retryCfg.pose_stand_timeout_retry_policy,
                state_tilt_deg: this._fallSignals(stN).tilt_deg, state_finite: true });
              st = stN; continue;
            }
          }
          this.strictOk = false;
          const cause = det?.cause || `pose_benign_timeout:${item.id}`;
          this.failureList.push({ cause, kind: 'pose_timeout', item_id: item.id });
          this.itemFinalOk[item.id] = false;
          this.event('script_item_failed', { item_id: item.id, kind: 'pose', failure_cause: cause,
            outcome: out, signaled_not_a_fall: !!det?.not_a_fall });
          finalOutcome = out; failCause = cause; st = stN; break;
        }
        this.strictOk = false; this.itemFinalOk[item.id] = false;
        const cause = det?.cause || `pose_outcome:${out}`;
        this.failureList.push({ cause, kind: 'pose_terminal', item_id: item.id });
        finalOutcome = out; failCause = cause || `pose_outcome:${out}`; st = stN; break;
      } else { // walk_segment
        const enter = !this._walkEntered;
        const [out, stN, det] = await this.runWalkSegmentR12(st, item.seg, enter, item.id);
        this.itemHistory.push({ item_id: item.id, kind: 'walk_segment', attempt, outcome: out,
          cause: det?.cause ?? null, tick: this.s.tick | 0 });
        if (out === OUTCOME.SUCCESS) {
          this._walkEntered = true; this._keepActive = false; this.itemFinalOk[item.id] = true;
          this.event('script_item_complete', { item_id: item.id, kind: 'walk_segment', attempt });
          st = stN; qi += 1; continue;
        }
        if (out === OUTCOME.RECOVERABLE_FALL) {
          const [outH, stH, detH] = await this._handleRecoverableFall(stN, item, det, 'WALK');
          if (outH !== OUTCOME.SUCCESS) {
            finalOutcome = outH;
            failCause = detH?.chain_detail?.cause ?? detH?.cause ?? `recovery_after_walk_fall_failed:${outH}`;
            this.failureList.push({ cause: failCause, kind: 'fall_recovery', item_id: item.id });
            this.strictOk = false; this.itemFinalOk[item.id] = false; break;
          }
          this._keepActive = false; this._walkEntered = false; st = stH;
          const rdec = resumeDecision(item, det);
          rdec.incident_id = detH?.incident_id ?? null;
          rdec.pending_walk_enter_fresh = true;
          this.resumeLog.push(rdec); this.event('resume_pending_item', rdec);
          continue;
        }
        if (out === OUTCOME.BENIGN_TIMEOUT) {
          this.strictOk = false;
          const cause = det?.cause || `walk_segment_benign_failure:${item.id}`;
          this.failureList.push({ cause, kind: 'walk_segment_failure', item_id: item.id,
            failure_cause: det?.failure_cause ?? null });
          this.event('script_item_failed', { item_id: item.id, kind: 'walk_segment',
            failure_cause: cause, outcome: out });
          this.itemFinalOk[item.id] = false;
          st = stN;
          if (opts.continue_walk_after_accuracy_failure ?? true) {
            this.event('diagnostic_continue_after_walk_accuracy_failure', { item_id: item.id,
              failure_cause: cause,
              label: 'NOT STRICT SUCCESS; safe subsequent repertoire diagnostic' });
            qi += 1; continue;
          }
          finalOutcome = out; failCause = cause; break;
        }
        this.strictOk = false; this.itemFinalOk[item.id] = false;
        const cause = det?.cause || `walk_outcome:${out}`;
        this.failureList.push({ cause, kind: 'walk_terminal', item_id: item.id });
        finalOutcome = out; failCause = cause || `walk_outcome:${out}`; st = stN; break;
      }
    }
    const scriptAllItemsDone = !!(qi >= queue.length && finalOutcome === OUTCOME.SUCCESS);
    const strictSuccess = !!(scriptAllItemsDone && this.strictOk && finalOutcome === OUTCOME.SUCCESS);
    if (finalOutcome === OUTCOME.SUCCESS && !strictSuccess) {
      finalOutcome = OUTCOME.BENIGN_TIMEOUT;
      failCause = failCause || 'strict_script_failure';
    }
    const ok = strictSuccess;
    this.finalOutcome = finalOutcome; this.failCause = failCause; this.terminal = true;
    if (ok) {
      this.skill = 'END'; this.subphase = 'END'; this.activeActor = 'END';
      this.event('episode_complete', { success: true, success_after_retry: this.incidents.length > 0,
        flawed_episode: this.incidents.length > 0, strict_script_completed: true });
    } else {
      this.subphase = 'FAILED'; this.skill = 'FAIL'; this.activeActor = 'FAIL';
      this.event('episode_failed', { cause: failCause || String(finalOutcome), outcome: finalOutcome,
        strict_script_completed: false, incidents: this.incidents.length,
        retry_entries: this.retryBudget.entries });
    }
    this._activeEndWall = performance.now();
    this._finalizeTiming();
    const activeWallS = (this._activeEndWall - this._activeStartWall) / 1000;
    const walkSegs = this.segments.filter(s => s.skill === 'WALK');
    const poseSegs = this.segments.filter(s => s.skill === 'KEEP_POSE');
    const r12Summary = {
      success_without_incidents: !!(ok && this.incidents.length === 0),
      success_after_retry: !!(ok && this.incidents.length > 0),
      flawless_episode: !!(ok && this.incidents.length === 0),
      flawed_episode_with_recovered_fall: !!(ok && this.incidents.length > 0),
      strict_script_completed: !!ok,
      repertoire_demonstrated: {
        walk_segments_ok: walkSegs.filter(x => x.success).length,
        walk_segments_total: walkSegs.length,
        walk_segments_accuracy_ok: walkSegs.filter(x => x.success || x.outcome === OUTCOME.SUCCESS).length,
        pose_segments_ok: poseSegs.filter(x => x.success).length,
        pose_segments_total: poseSegs.length,
        final_low_success: (poseSegs.find(x => x.segment === '14_pose_low_final')?.success) ?? null,
        short_arcs_ok: walkSegs.filter(x => x.kind === 'timed_circle' && x.success).length,
        short_arcs_total: walkSegs.filter(x => x.kind === 'timed_circle').length,
      },
      incidents_count: this.incidents.length,
      stand_timeout_retries_used: this.standRetryCount,
      recovery_entries_total: this.retryBudget.entries,
      initial_planned_recovery_count: this.retryBudget.initial_planned,
      retriggered_recovery_cycles_used: this.retryBudget.retriggeredUsed(),
      max_retriggered_recovery_cycles: this.retryBudget.max_retriggered,
      max_total_recovery_entries: this.retryBudget.max_total,
      retry_limit_exhausted: finalOutcome === OUTCOME.RETRY_EXHAUSTED,
      failure_list: JSON.parse(JSON.stringify(this.failureList)),
      item_history: JSON.parse(JSON.stringify(this.itemHistory)),
      item_final_ok: Object.assign({}, this.itemFinalOk),
      script_items_total: scriptItems,
      script_items_final_ok: Object.values(this.itemFinalOk).filter(Boolean).length,
      fatal_ever: this.fatalEver.slice(), final_outcome: finalOutcome,
      p4_guard_main: 'source_v15_p4_25ticks_8s_no_four_paw_requirement',
      arc_compact: JSON.parse(JSON.stringify(this.arcCfg)),
      resume_log: JSON.parse(JSON.stringify(this.resumeLog)),
    };
    this.finalStateSnapshot = { tick: this.s.tick | 0, time_s: this.s.tick * CONTROL_DT,
      pos_local: Array.from(st.local_pos), quat_xyzw: Array.from(st.root_quat_w),
      lin_vel_w: Array.from(st.root_lin_vel_w), ang_vel_b: Array.from(st.root_ang_vel_b),
      joint_pos: Array.from(st.joint_pos),
      foot_contact: Array.from(st.foot_contact).map(Boolean),
      foot_force_w: Array.from(st.foot_force_w),
      applied_target: Array.from(st.applied_target) };
    const result = {
      schema: 'autorobot_v17.browser.episode.v1', scenario, case_id: caseObj.case_id,
      requested_pose: caseObj.pose, actual_class: initialClass,
      seed: caseObj.request_seed ?? caseObj.seed ?? null,
      success: ok, end_reason: ok ? 'END' : String(failCause || finalOutcome),
      failure_cause: ok ? null : String(failCause || finalOutcome),
      outcome_final: finalOutcome, success_without_incidents: r12Summary.success_without_incidents,
      success_after_retry: r12Summary.success_after_retry,
      flawless_episode: r12Summary.flawless_episode,
      control_ticks: this.s.tick | 0,
      sim_duration_s: this.s.tick * CONTROL_DT,
      active_wall_s: activeWallS,
      rtf_active: activeWallS > 0 ? (this.s.tick * CONTROL_DT) / activeWallS : null,
      initial_state: this.initialSnapshot,
      events: this.events, segments: this.segments,
      incidents: this.incidents, incident_followups: this.incidentFollowups,
      recovery_entries_log: this.recoveryEntries, resume_log: this.resumeLog,
      failure_list: this.failureList, r12_summary: r12Summary,
      final_state_snapshot: this.finalStateSnapshot,
      retry_budget_final: { entries: this.retryBudget.entries,
        initial_planned: this.retryBudget.initial_planned,
        max_total: this.retryBudget.max_total,
        max_retriggered: this.retryBudget.max_retriggered,
        retriggered_used: this.retryBudget.retriggeredUsed() },
      trace_n: this.traceN,
      trace_rows: this.recordTrace ? this.traceRows : undefined,
      tick_durations_ms: this.tickDurations.slice(),
      case_id_frozen: caseObj.case_id,
    };
    return result;
  }
}
