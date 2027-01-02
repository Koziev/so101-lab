// Unpaced browser benchmark: no rendering, all three frozen primary cases.
import loadMujoco from '../vendor/mujoco/package/mujoco.js';
import { PhysicsSession } from './physics.js';
import { createOnnxSessions, WalkAdapter, KeepPoseAdapter, RecoveryAdapter, StabilizeAdapter } from './actors.js';
import { EpisodeRunner } from './scheduler.js';

const APP_ROOT = new URL('../', import.meta.url).href;
const CASE_ORDER = ['back_171003', 'side_right_171022', 'side_left_171011'];
const out = document.getElementById('out');
const statusEl = document.getElementById('status');
const runBtn = document.getElementById('run');
const dlBtn = document.getElementById('dl');

function utilStats(arr) {
  const a = Array.from(arr).filter(Number.isFinite).sort((x, y) => x - y);
  if (!a.length) return { n: 0, min: null, p50: null, p95: null, p99: null, max: null, mean: null };
  const q = p => { const pos = p * (a.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
    return a[lo] + (a[hi] - a[lo]) * (pos - lo); };
  return { n: a.length, min: a[0], p50: q(0.5), p95: q(0.95), p99: q(0.99), max: a[a.length - 1],
    mean: a.reduce((s, x) => s + x, 0) / a.length };
}

const BENCH = {
  ready: false, result: null, mj: null, model: null, protocol: null, manifest: null,
  sessions: null, init: {}, async init() {
    const t0 = performance.now();
    try {
      const t = performance.now();
      this.mj = await loadMujoco();
      this.init.mujoco_wasm_load_ms = performance.now() - t;
      const tf = performance.now();
      const [xml, protocol, manifest] = await Promise.all([
        fetch(new URL('assets/model/scene_physics.xml', APP_ROOT)).then(r => r.text()),
        fetch(new URL('assets/config/protocol_frozen_r12.json', APP_ROOT)).then(r => r.json()),
        fetch(new URL('assets/models/manifest.json', APP_ROOT)).then(r => r.json()),
      ]);
      this.protocol = protocol; this.manifest = manifest;
      this.init.config_fetch_ms = performance.now() - tf;
      const tc = performance.now();
      this.model = this.mj.MjModel.from_xml_string(xml);
      this.init.model_compile_ms = performance.now() - tc;
      // Explicit physics warmup on a separate MjData (reported separately, not in case timing)
      const tw = performance.now();
      const wm = this.mj.MjModel.from_xml_string(xml);
      const wd = new this.mj.MjData(wm);
      this.mj.mj_resetData(wm, wd);
      for (let i = 0; i < 200; i++) this.mj.mj_step(wm, wd);
      if (wd.delete) wd.delete(); if (wm.delete) wm.delete();
      this.init.physics_warmup_ms = performance.now() - tw;
      window.ort.env.wasm.wasmPaths = new URL('vendor/ort/package/dist/', APP_ROOT).href;
      window.ort.env.wasm.numThreads = 1; window.ort.env.logLevel = 'error';
      const ta = performance.now();
      this.sessions = await createOnnxSessions(window.ort, manifest, new URL('assets/models/', APP_ROOT).href);
      this.init.actors_create_warmup_ms = performance.now() - ta;
      this.init.total_init_ms = performance.now() - t0;
      this.init.since_script_start_ms = performance.now() - window.__BENCH_LOAD_START__;
      this.ready = true; window.__BENCH_READY__ = true;
      if (wd && wd.delete) {}
      runBtn.disabled = false;
      statusEl.textContent = `READY — runtime loaded/warmed in ${(this.init.total_init_ms / 1000).toFixed(2)} s`;
      out.textContent = JSON.stringify({ init: this.init,
        mujoco_version: this.mj.mj_versionString(), user_agent: navigator.userAgent,
        manifest_actors: Object.keys(this.sessions), case_order: CASE_ORDER }, null, 1);
      runBtn.onclick = () => this.runAll().catch(e => { statusEl.textContent = 'ERROR: ' + e; out.textContent = String(e.stack || e); });
      dlBtn.onclick = () => this.download();
    } catch (e) {
      statusEl.textContent = 'INIT ERROR: ' + (e.message || e);
      out.textContent = String(e.stack || e);
      window.__BENCH_ERR__ = String(e.stack || e);
    }
  },

  async runCase(caseId) {
    const sess = new PhysicsSession(this.mj, this.model);
    const adapters = {
      recover: { back: new RecoveryAdapter('back', this.sessions.RECOVER_BACK),
        side_left: new RecoveryAdapter('side_left', this.sessions.RECOVER_LEFT),
        side_right: new RecoveryAdapter('side_right', this.sessions.RECOVER_RIGHT) },
      stabilize: new StabilizeAdapter(this.sessions.RECOVERY_STABILIZE),
      keep: new KeepPoseAdapter(this.sessions.KEEP_POSE),
      walk: new WalkAdapter(this.sessions.WALK_DPVC),
    };
    const offsets = {};
    for (const [k, s] of Object.entries(this.sessions)) offsets[k] = s.times.length;
    const runner = new EpisodeRunner(sess, this.protocol, adapters, {
      tickGate: null, recordTiming: true, recordTrace: false, inplaceTurnWz: 0.675 });
    const caseObj = this.protocol.initial_states.B_cases.find(c => c.case_id === caseId);
    const t0 = performance.now();
    const res = await runner.runScenario(caseObj, { scenario: 'B_learned', continue_walk_after_accuracy_failure: true });
    const wallTotal = (performance.now() - t0) / 1000;
    const activeWall = Number(res.active_wall_s);
    const tickStats = utilStats(runner.tickDurations);
    const over20 = runner.tickDurations.filter(x => x > 20).length;
    const stageGroups = {};
    for (const st of runner.tickStages || []) {
      const key = `${st.active_policy || 'NONE'}|${st.segment || st.skill || ''}`;
      (stageGroups[key] ||= []).push(st.ms);
    }
    const perStage = {};
    for (const [k, arr] of Object.entries(stageGroups)) perStage[k] = utilStats(arr);
    const actorStats = {};
    for (const [k, s] of Object.entries(this.sessions)) {
      actorStats[k] = utilStats(s.times.slice(offsets[k]));
    }
    const perfMem = performance.memory ? {
      used_js_heap_bytes: performance.memory.usedJSHeapSize,
      total_js_heap_bytes: performance.memory.totalJSHeapSize,
      js_heap_limit_bytes: performance.memory.jsHeapSizeLimit } : null;
    const caseRes = {
      case_id: caseId,
      outcome: { success: res.success, end_reason: res.end_reason, failure_cause: res.failure_cause,
        outcome_final: res.outcome_final, control_ticks: res.control_ticks,
        sim_duration_s: res.sim_duration_s,
        retry_budget_final: res.retry_budget_final, r12_summary: res.r12_summary },
      timing: {
        wall_total_s: wallTotal, active_wall_s: activeWall,
        startup_excluded_s: Math.max(0, wallTotal - activeWall),
        rtf_active: activeWall > 0 ? res.sim_duration_s / activeWall : null,
        rtf_total: wallTotal > 0 ? res.sim_duration_s / wallTotal : null,
        tick_compute_ms: tickStats,
        tick_deadline_over_20ms: { count: over20, total: runner.tickDurations.length,
          fraction: runner.tickDurations.length ? over20 / runner.tickDurations.length : null },
        per_stage_tick_compute_ms: perStage,
        actor_inference_ms: actorStats,
      },
      memory: perfMem,
      result: res,
      tick_durations_ms: runner.tickDurations.slice(),
      tick_stage_times: (runner.tickStages || []).map(x => ({ m: x.ms, p: x.active_policy, s: x.segment || x.skill })),
    };
    sess.dispose();
    return caseRes;
  },

  async runAll(caseIds = CASE_ORDER) {
    if (this.result) return this.result;
    runBtn.disabled = true; dlBtn.disabled = true;
    const cases = [];
    for (let i = 0; i < caseIds.length; i++) {
      statusEl.textContent = `RUNNING ${caseIds[i]} (${i + 1}/${caseIds.length})…`;
      out.textContent = `Running ${caseIds[i]}…`;
      const cr = await this.runCase(caseIds[i]);
      cases.push(cr);
      window.__BENCH_RESULT__ = { cases };
    }
    const resources = performance.getEntriesByType('resource').map(r => ({
      name: r.name, transfer_size: r.transferSize, encoded_body_size: r.encodedBodySize,
      decoded_body_size: r.decodedBodySize, duration_ms: r.duration }));
    const result = {
      schema: 'autorobot_v17.browser.unpaced_benchmark.v1',
      utc: new Date().toISOString(), execution_mode: 'unpaced_browser_no_rendering',
      runtime: { user_agent: navigator.userAgent, platform: navigator.platform || null,
        hardware_concurrency: navigator.hardwareConcurrency ?? null,
        mujoco_version: this.mj.mj_versionString(),
        mujoco_package: '@mujoco/mujoco@4.2.0', native_mujoco_reference: '3.12.0',
        ort_build: 'onnxruntime-web 1.31.1 ort.wasm.min.js (WASM only) single-thread',
        ort_version: window.ort?.env?.versions || null,
        actors: Object.keys(this.sessions), cross_origin_isolation_required: false,
        renderer: 'none (rendering disabled)' },
      init: this.init, cases,
      resource_network_summary: { count: resources.length,
        transfer_bytes: resources.reduce((s, r) => s + (r.transfer_size || 0), 0),
        encoded_bytes: resources.reduce((s, r) => s + (r.encoded_body_size || 0), 0),
        decoded_bytes: resources.reduce((s, r) => s + (r.decoded_body_size || 0), 0),
        entries: resources },
      panel_note: 'Frozen primary panel order back_171003, side_right_171022, side_left_171011; in-place turn rate ±0.675 rad/s; same scheduler as native sim2sim.',
    };
    this.result = result; window.__BENCH_RESULT__ = result;
    runBtn.disabled = false; dlBtn.disabled = false;
    statusEl.textContent = 'DONE — all cases complete';
    out.textContent = JSON.stringify({ summary: result.cases.map(c => ({
      case_id: c.case_id, outcome: c.outcome, timing: c.timing, memory: c.memory })), init: result.init }, null, 1);
    return result;
  },
  download() {
    if (!this.result) return;
    const blob = new Blob([JSON.stringify(this.result, null, 2)], { type: 'application/json' });
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob);
    a.download = 'autorobot_v17_unpaced_benchmark.json'; document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  },
};
window.BENCH = BENCH;
window.runBenchmark = async (cases) => BENCH.runAll(cases || CASE_ORDER);
BENCH.init();
