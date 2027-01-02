// AutoRobot v17 browser application: UI, explicit fixed-timestep pacer,
// independent requestAnimationFrame rendering, offline-capable static bundle.
import loadMujoco from '../vendor/mujoco/package/mujoco.js';
import { PhysicsSession } from './physics.js';
import { createOnnxSessions, WalkAdapter, KeepPoseAdapter, RecoveryAdapter, StabilizeAdapter } from './actors.js';
import { EpisodeRunner } from './scheduler.js';
import { SceneRenderer } from './renderer.js';
import { CONTROL_DT } from './constants.js';

const APP_ROOT = new URL('../', import.meta.url).href;
const $ = id => document.getElementById(id);
const policyEl = $('policy'), simTimeEl = $('simtime'), statusEl = $('status');
const caseSel = $('case'), startBtn = $('start'), pauseBtn = $('pause'), resetBtn = $('reset');
const diagText = $('diag-text'), downloadBtn = $('download');

function utilStats(arr) {
  const a = Array.from(arr).filter(Number.isFinite).sort((x, y) => x - y);
  if (!a.length) return { n: 0, min: null, p50: null, p95: null, p99: null, max: null, mean: null };
  const q = p => {
    const pos = p * (a.length - 1), lo = Math.floor(pos), hi = Math.ceil(pos);
    return a[lo] + (a[hi] - a[lo]) * (pos - lo);
  };
  const mean = a.reduce((s, x) => s + x, 0) / a.length;
  return { n: a.length, min: a[0], p50: q(0.5), p95: q(0.95), p99: q(0.99), max: a[a.length - 1], mean };
}
function abortError() { const e = new Error('episode aborted'); e.name = 'AbortError'; return e; }
function nowIso() { return new Date().toISOString(); }
function setOverlay(policy, timeS) { policyEl.textContent = policy; simTimeEl.textContent = `t = ${Number(timeS).toFixed(2)} s`; }
function setStatus(text, state, enable = {}) {
  statusEl.textContent = text; statusEl.dataset.state = state;
  if ('start' in enable) startBtn.disabled = !enable.start;
  if ('pause' in enable) pauseBtn.disabled = !enable.pause;
  if ('reset' in enable) resetBtn.disabled = !enable.reset;
  if ('select' in enable) caseSel.disabled = !enable.select;
}

const APP = {
  ready: false, info: {}, state: 'loading', selectedCase: 'back_171003',
  mj: null, model: null, protocol: null, manifest: null, visualMap: null,
  sessions: null, adapters: null, renderer: null, session: null, runner: null,
  _runPromise: null, _pending: null, _state: 'loading', _paced: true, _rendered: true,
  _aborted: false, _resetPending: false,
  _accum: 0, _lastWall: null, _activeStart: null, _activeAccumMs: 0,
  _releaseBudget: 0, _backlogPeakMs: 0, _gateReleaseTimes: [],
  _frameIntervals: [], _renderTimes: [], _lastFrameTs: null, _needsRender: true,
  _tickTimes: [], _tickCount: 0, _paceTimer: null, _hiddenInterrupted: false,
  _errors: [], _lastTickInfo: null, lastResult: null, lastStats: null,
  _actorTimeOffsets: {}, _loadMetrics: {},

  async init() {
    window.addEventListener('error', ev => { this._errors.push({ time: nowIso(), type: 'error', message: String(ev.message || ev.error) }); });
    window.addEventListener('unhandledrejection', ev => {
      const r = ev.reason; if (r && r.name === 'AbortError') return;
      this._errors.push({ time: nowIso(), type: 'unhandledrejection', message: String(r) });
    });
    const tReady0 = performance.now();
    setStatus('Loading…', 'loading'); setOverlay('LOADING', 0.0);
    try {
      const tLoad0 = performance.now();
      this.mj = await loadMujoco();
      this._loadMetrics.mujoco_wasm_ms = performance.now() - tLoad0;
      const tFetch0 = performance.now();
      const [xml, protocol, manifest, visualMap] = await Promise.all([
        fetch(new URL('assets/model/scene_physics.xml', APP_ROOT)).then(r => { if (!r.ok) throw new Error(`scene_physics.xml ${r.status}`); return r.text(); }),
        fetch(new URL('assets/config/protocol_frozen_r12.json', APP_ROOT)).then(r => r.json()),
        fetch(new URL('assets/models/manifest.json', APP_ROOT)).then(r => r.json()),
        fetch(new URL('assets/config/visual_map.json', APP_ROOT)).then(r => r.json()),
      ]);
      this.protocol = protocol; this.manifest = manifest; this.visualMap = visualMap;
      this._loadMetrics.config_fetch_ms = performance.now() - tFetch0;
      const tCompile0 = performance.now();
      this.model = this.mj.MjModel.from_xml_string(xml);
      this._loadMetrics.model_compile_ms = performance.now() - tCompile0;
      // ONNX Runtime Web single-thread WASM (no COOP/COEP requirement)
      if (!window.ort) throw new Error('ORT WASM runtime script missing');
      window.ort.env.wasm.wasmPaths = new URL('vendor/ort/package/dist/', APP_ROOT).href;
      window.ort.env.wasm.numThreads = 1;
      window.ort.env.logLevel = 'error';
      const tAct0 = performance.now();
      this.sessions = await createOnnxSessions(window.ort, manifest, new URL('assets/models/', APP_ROOT).href);
      this._loadMetrics.actors_load_warmup_ms = performance.now() - tAct0;
      // Renderer + original 16 OBJ meshes (all fetched before READY/offline capability)
      const tMesh0 = performance.now();
      this.renderer = new SceneRenderer($('view'), visualMap, APP_ROOT);
      await this.renderer.loadMeshes();
      this._loadMetrics.mesh_load_parse_ms = performance.now() - tMesh0;
      this._loadMetrics.gpu = this.renderer.getGpuInfo();
      // Prepare selected frozen case initial state (physics reset/settling startup)
      const tReset0 = performance.now();
      await this.prepareCase(this.selectedCase, { duringInit: true });
      this._loadMetrics.initial_case_reset_ms = performance.now() - tReset0;
      this._loadMetrics.total_ready_ms = performance.now() - tReady0;
      this.info = {
        schema: 'autorobot_v17.browser.runtime_info.v1', utc: nowIso(),
        user_agent: navigator.userAgent, platform: navigator.platform || null,
        hardware_concurrency: navigator.hardwareConcurrency ?? null,
        device_memory_gb: navigator.deviceMemory ?? null,
        mujoco_version: this.mj.mj_versionString(),
        mujoco_package: '@mujoco/mujoco@4.2.0',
        native_mujoco_reference: '3.12.0 (version difference disclosed)',
        ort_version: (window.ort && window.ort.env && window.ort.env.versions) ? window.ort.env.versions : null,
        ort_build: 'onnxruntime-web 1.31.1 ort.wasm.min.js (WASM only)',
        ort_threads: 1, cross_origin_isolation_required: false,
        three_revision: this.renderer.getGpuInfo().three_revision,
        assets_root: new URL('assets/', APP_ROOT).pathname,
        intended_static_subpath: '/so101-lab/demos/autorobot-v17/',
        load_metrics: this._loadMetrics,
        protocol_sha256_expected: '865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518',
        frame_camera_cfg: this.protocol.camera,
        actor_manifest: this.manifest,
        visual_map_schema: this.visualMap.schema,
        webgl_runtime_metadata: this.renderer.getGpuInfo(),
      };
      this.ready = true;
      this._state = 'ready'; this.state = 'ready';
      this._needsRender = true;
      this._updateDiagnosticsReady();
      setStatus(`READY — loaded in ${(this._loadMetrics.total_ready_ms / 1000).toFixed(2)} s`, 'ready',
        { start: true, pause: false, reset: true, select: true });
      pauseBtn.textContent = 'Pause';
      // Start pacing timer (4 ms check; physics ticks released only by accumulator)
      if (!this._paceTimer) this._paceTimer = setInterval(() => this._pace(), 4);
      requestAnimationFrame(ts => this._raf(ts));
      // Bind UI
      startBtn.onclick = () => { this.startCase(this.selectedCase, { paced: true, rendered: true }).catch(e => this._handleRunError(e)); };
      pauseBtn.onclick = () => { if (this._state === 'running') this.pause(); else if (this._state === 'paused' || this._state === 'interrupted') this.resume(); };
      resetBtn.onclick = () => { this.reset().catch(e => this._handleRunError(e)); };
      caseSel.onchange = () => { if (this._state === 'ready' || this._state.startsWith('terminal')) this.prepareCase(caseSel.value).catch(e => this._handleRunError(e)); };
      downloadBtn.onclick = () => this._downloadResult();
    } catch (e) {
      this._errors.push({ time: nowIso(), type: 'init', message: String(e && e.stack || e) });
      setStatus(`LOAD ERROR: ${e.message || e}`, 'terminal_failure', { start: false, pause: false, reset: false, select: false });
      setOverlay('ERROR', 0.0);
      diagText.textContent = String(e && e.stack || e);
      console.error(e);
    }
  },

  _caseObj(caseId) { return this.protocol.initial_states.B_cases.find(c => c.case_id === caseId); },

  _disposeOldSession() {
    if (this.session) { try { this.session.dispose(); } catch (e) {} this.session = null; }
  },

  async _abortCurrent() {
    if (!this._runPromise) return;
    this._aborted = true;
    if (this._pending) { const p = this._pending; this._pending = null; p.reject(abortError()); }
    const rp = this._runPromise;
    this._runPromise = null;
    try { await rp; } catch (e) { if (!e || e.name !== 'AbortError') console.error('abort wait error', e); }
    this._aborted = false;
    this.runner = null;
  },

  async prepareCase(caseId, opts = {}) {
    if (!opts.duringInit) {
      const wasActive = ['running', 'paused', 'interrupted'].includes(this._state);
      if (wasActive) await this._abortCurrent();
      else if (this._runPromise && this._state.startsWith('terminal')) { try { await this._runPromise; } catch (e) {} this._runPromise = null; }
      this._disposeOldSession();
    }
    const caseObj = this._caseObj(caseId);
    if (!caseObj) throw new Error(`unknown case ${caseId}`);
    this.selectedCase = caseId;
    if (caseSel.value !== caseId) caseSel.value = caseId;
    this.session = new PhysicsSession(this.mj, this.model);
    const st = this.session.resetFallenRequest(caseObj);
    this._lastTickInfo = { tick: 0, time_s: 0, state: st, skill: 'NONE', subphase: 'INIT',
      segment: '', active_policy: 'IDLE' };
    if (this.renderer) {
      this.renderer.resetCamera();
      this.renderer.updateCameraFromState(st);
      this.renderer.render(this.session);
    }
    setOverlay('IDLE', 0.0);
    this._updateDiagnosticsReady();
    if (!opts.duringInit) {
      this._state = 'ready'; this.state = 'ready';
      this._needsRender = true;
      this.lastResult = null; this.lastStats = null;
      setStatus('READY — initial case state restored', 'ready', { start: true, pause: false, reset: true, select: true });
      pauseBtn.textContent = 'Pause';
    }
  },

  _resetPacing(paced, rendered) {
    this._paced = !!paced; this._rendered = !!rendered;
    this._accum = 0; this._lastWall = null; this._activeStart = null; this._activeAccumMs = 0;
    this._releaseBudget = 0; this._backlogPeakMs = 0; this._gateReleaseTimes = [];
    this._frameIntervals = []; this._renderTimes = []; this._lastFrameTs = null;
    this._tickTimes = []; this._tickCount = 0;
    this._pending = null; this._hiddenInterrupted = false; this._needsRender = true;
    this._runWallStart = performance.now();
    this._actorTimeOffsets = {};
    if (this.sessions) for (const [name, s] of Object.entries(this.sessions)) this._actorTimeOffsets[name] = s.times.length;
    this._errors = [];
  },

  async startCase(caseId, opts = {}) {
    if (!this.ready) throw new Error('application not ready');
    if (['running', 'paused', 'interrupted'].includes(this._state)) {
      await this._abortCurrent();
    } else if (this._runPromise) {
      try { await this._runPromise; } catch (e) {}
      this._runPromise = null;
    }
    const caseObj = this._caseObj(caseId);
    if (!caseObj) throw new Error(`unknown case ${caseId}`);
    this.selectedCase = caseId; if (caseSel.value !== caseId) caseSel.value = caseId;
    const paced = opts.paced ?? true;
    const rendered = opts.rendered ?? true;
    this._disposeOldSession();
    this.session = new PhysicsSession(this.mj, this.model);
    this.adapters = {
      recover: { back: new RecoveryAdapter('back', this.sessions.RECOVER_BACK),
        side_left: new RecoveryAdapter('side_left', this.sessions.RECOVER_LEFT),
        side_right: new RecoveryAdapter('side_right', this.sessions.RECOVER_RIGHT) },
      stabilize: new StabilizeAdapter(this.sessions.RECOVERY_STABILIZE),
      keep: new KeepPoseAdapter(this.sessions.KEEP_POSE),
      walk: new WalkAdapter(this.sessions.WALK_DPVC),
    };
    this._resetPacing(paced, rendered);
    this._aborted = false;
    if (this.renderer) this.renderer.resetCamera();
    const runner = new EpisodeRunner(this.session, this.protocol, this.adapters, {
      tickGate: paced ? () => this._waitTick() : null,
      refundTick: paced ? () => this._refundTick() : null,
      recordTiming: true, recordTrace: false, inplaceTurnWz: 0.675,
      onControlTick: info => this._onControlTick(info),
    });
    this.runner = runner;
    this._state = 'running'; this.state = 'running';
    this._needsRender = true;
    setStatus('RUNNING', 'running', { start: false, pause: true, reset: true, select: false });
    pauseBtn.textContent = 'Pause';
    const p = (async () => {
      try {
        const result = await runner.runScenario(caseObj, {
          scenario: 'B_learned', continue_walk_after_accuracy_failure: true,
        });
        if (this._aborted) throw abortError();
        this._onTerminal(result);
        return result;
      } catch (e) {
        if (e && e.name === 'AbortError') throw e;
        this._handleRunError(e);
        throw e;
      }
    })();
    this._runPromise = p;
    return p;
  },

  async _waitTick() {
    if (this._aborted) throw abortError();
    if (!this._paced) return;
    if (this._activeStart === null) {
      this._activeStart = performance.now();
      this._lastWall = this._activeStart;
      this._accum = 0;
    }
    if (this._state === 'running' && this._accum >= CONTROL_DT - 1e-9 && this._releaseBudget > 0) {
      this._consumeTick();
      return;
    }
    return new Promise((resolve, reject) => { this._pending = { resolve, reject }; });
  },
  _consumeTick() {
    this._accum -= CONTROL_DT; if (this._accum < 0 && this._accum > -1e-12) this._accum = 0;
    this._releaseBudget -= 1;
    this._gateReleaseTimes.push(performance.now());
  },
  _refundTick() {
    if (!this._paced) return;
    this._accum += CONTROL_DT;
    this._releaseBudget += 1;
    if (this._gateReleaseTimes.length) this._gateReleaseTimes.pop();
  },
  _tryRelease() {
    if (this._state !== 'running' || !this._paced) return;
    while (this._pending && this._accum >= CONTROL_DT - 1e-9 && this._releaseBudget > 0) {
      this._consumeTick();
      const p = this._pending; this._pending = null;
      p.resolve();
      break; // subsequent gates are released by immediate consume in _waitTick within microtasks
    }
  },
  _pace() {
    if (this._state !== 'running' || !this._paced) return;
    if (this._activeStart === null) return;
    const now = performance.now();
    let dt = (now - (this._lastWall ?? now)) / 1000;
    if (!(dt > 0)) dt = 0;
    this._lastWall = now;
    this._accum += dt;
    if (this._accum * 1000 > this._backlogPeakMs) this._backlogPeakMs = this._accum * 1000;
    this._releaseBudget = 8;
    this._tryRelease();
  },

  pause() {
    if (this._state !== 'running') return this._state;
    const now = performance.now();
    if (this._activeStart !== null) {
      this._activeAccumMs += Math.max(0, now - this._activeStart);
      this._activeStart = null;
    }
    this._lastWall = null;
    this._lastFrameTs = null;
    this._state = 'paused'; this.state = 'paused';
    setStatus('PAUSED', 'paused', { start: false, pause: true, reset: true, select: false });
    pauseBtn.textContent = 'Resume';
    return this._state;
  },
  resume() {
    if (this._state !== 'paused' && this._state !== 'interrupted') return this._state;
    this._state = 'running'; this.state = 'running';
    const now = performance.now();
    this._activeStart = now;
    this._lastWall = now;
    this._lastFrameTs = null;
    this._releaseBudget = 8;
    this._hiddenInterrupted = false;
    setStatus('RUNNING', 'running', { start: false, pause: true, reset: true, select: false });
    pauseBtn.textContent = 'Pause';
    return this._state;
  },
  async reset() {
    if (!this.ready) return null;
    const wasStarted = this._state !== 'ready' && this._state !== 'loading';
    const caseId = this.selectedCase;
    if (['running', 'paused', 'interrupted'].includes(this._state)) {
      await this._abortCurrent();
    } else if (this._runPromise) {
      try { await this._runPromise; } catch (e) {}
      this._runPromise = null;
    }
    await this.prepareCase(caseId);
    if (wasStarted && !this._state.includes('terminal')) {
      // Reset returns to chosen frozen case and restarts the entire Scheduler.
      return this.startCase(caseId, { paced: true, rendered: true });
    }
    return null;
  },

  _onControlTick(info) {
    this._lastTickInfo = info;
    this._tickCount = info.tick;
    if (this.renderer && info.state) this.renderer.updateCameraFromState(info.state);
    setOverlay(info.active_policy || 'NONE', info.time_s);
    this._needsRender = true;
  },

  _raf(ts) {
    try {
      if (this._state === 'running' && this._rendered) {
        if (this._lastFrameTs !== null) {
          const iv = ts - this._lastFrameTs;
          if (iv > 0 && iv < 5000) this._frameIntervals.push(iv);
        }
        this._lastFrameTs = ts;
      }
      if (this._rendered && this.renderer && this.renderer.loaded && this.session &&
          (this._state === 'running' || this._needsRender)) {
        this.renderer.render(this.session);
        if (this._state === 'running' && Number.isFinite(this.renderer.lastRenderMs)) {
          this._renderTimes.push(this.renderer.lastRenderMs);
        }
        this._needsRender = false;
      }
    } catch (e) { this._errors.push({ time: nowIso(), type: 'render', message: String(e && e.stack || e) }); }
    requestAnimationFrame(t => this._raf(t));
  },

  _collectStats(result) {
    const now = performance.now();
    const activeWallS = this._activeAccumMs / 1000;
    const tickCompute = utilStats(this.runner ? this.runner.tickDurations : []);
    const rel = this._gateReleaseTimes;
    const intervals = [];
    for (let i = 1; i < rel.length; i++) intervals.push(rel[i] - rel[i - 1]);
    const tickIntervals = utilStats(intervals);
    const frameStats = utilStats(this._frameIntervals);
    const renderStats = utilStats(this._renderTimes);
    const actorStats = {};
    if (this.sessions) {
      for (const [name, s] of Object.entries(this.sessions)) {
        const off = this._actorTimeOffsets[name] ?? 0;
        actorStats[name] = utilStats(s.times.slice(off));
      }
    }
    const over20Compute = (this.runner ? this.runner.tickDurations : []).filter(x => x > 20).length;
    const over20Interval = intervals.filter(x => x > 20).length;
    const stageGroups = {};
    for (const t of (this.runner ? (this.runner.tickStages || []) : [])) {
      const key = `${t.active_policy || 'NONE'}|${t.segment || t.skill || ''}`;
      if (!stageGroups[key]) stageGroups[key] = [];
      stageGroups[key].push(t.ms);
    }
    const perStage = {};
    for (const [k, arr] of Object.entries(stageGroups)) perStage[k] = utilStats(arr);
    const simS = result.sim_duration_s;
    const driftS = simS - activeWallS;
    const driftPct = activeWallS > 0 ? (driftS / activeWallS) * 100.0 : null;
    const perfMem = (performance.memory) ? {
      used_js_heap_bytes: performance.memory.usedJSHeapSize,
      total_js_heap_bytes: performance.memory.totalJSHeapSize,
      js_heap_limit_bytes: performance.memory.jsHeapSizeLimit,
    } : null;
    const resources = performance.getEntriesByType('resource').map(r => ({
      name: r.name, initiator_type: r.initiatorType,
      transfer_size: r.transferSize, encoded_body_size: r.encodedBodySize,
      decoded_body_size: r.decodedBodySize, duration_ms: r.duration,
    }));
    const sum = k => resources.reduce((s, r) => s + (Number.isFinite(r[k]) ? r[k] : 0), 0);
    return {
      schema: 'autorobot_v17.browser.run_stats.v1',
      case_id: result.case_id,
      execution_mode: this._paced ? (this._rendered ? 'paced_rendered' : 'paced_unrendered') : (this._rendered ? 'unpaced_rendered' : 'unpaced_unrendered'),
      status: result.success ? 'success' : 'failure',
      end_reason: result.end_reason,
      control_ticks: result.control_ticks, physics_steps: result.control_ticks * 4,
      substeps_per_control: 4,
      sim_duration_s: simS,
      active_wall_s: activeWallS,
      total_wall_s: (now - this._runWallStart) / 1000,
      rtf_active: activeWallS > 0 ? simS / activeWallS : null,
      sim_wall_drift_s: driftS, sim_wall_drift_pct: driftPct,
      tick_compute_ms: tickCompute,
      per_stage_tick_compute_ms: perStage,
      tick_deadline_over_20ms: { count: over20Compute, total: (this.runner ? this.runner.tickDurations.length : 0), fraction: (this.runner && this.runner.tickDurations.length) ? over20Compute / this.runner.tickDurations.length : null },
      control_tick_intervals_ms: { ...tickIntervals, over_20ms_count: over20Interval, over_20ms_fraction: intervals.length ? over20Interval / intervals.length : null },
      backlog_peak_ms: this._backlogPeakMs,
      actor_inference_ms: actorStats,
      frame_interval_ms: frameStats,
      fps_mean: frameStats.mean ? 1000.0 / frameStats.mean : null,
      frame_gaps_over_33ms: this._frameIntervals.filter(x => x > 33.4).length,
      render_call_ms: renderStats,
      renderer_gpu: this.renderer ? this.renderer.getGpuInfo() : null,
      memory: perfMem,
      resource_network_summary: { count: resources.length, transfer_bytes: sum('transferSize'),
        encoded_bytes: sum('encodedBodySize'), decoded_bytes: sum('decodedBodySize'), entries: resources },
      load_metrics: this._loadMetrics,
      runtime_info: this.info,
      errors: this._errors.slice(),
      app_utc: nowIso(),
    };
  },

  _onTerminal(result) {
    const now = performance.now();
    if (this._activeStart !== null) {
      this._activeAccumMs += Math.max(0, now - this._activeStart);
      this._activeStart = null;
    }
    this._lastWall = null;
    this._lastFrameTs = null;
    this._pending = null;
    this.lastResult = result;
    this.lastStats = this._collectStats(result);
    this._state = result.success ? 'terminal_success' : 'terminal_failure';
    this.state = this._state;
    // Final overlay reflects terminal marker + final sim time (overlay only policy/time)
    setOverlay(result.success ? 'END' : 'FAIL', result.sim_duration_s);
    const outcome = result.success ? 'SUCCESS' : `FAILURE — ${result.failure_cause}`;
    setStatus(`${outcome} — ${result.sim_duration_s.toFixed(2)} s (${result.control_ticks} ticks)`,
      this._state, { start: true, pause: false, reset: true, select: true });
    pauseBtn.textContent = 'Pause';
    this._needsRender = true;
    this._updateDiagnosticsResult();
    downloadBtn.disabled = false;
  },

  _handleRunError(e) {
    if (e && e.name === 'AbortError') return;
    console.error(e);
    this._errors.push({ time: nowIso(), type: 'run', message: String(e && e.stack || e) });
    this._state = 'terminal_failure'; this.state = 'terminal_failure';
    setStatus(`ERROR — ${e && e.message || e}`, 'terminal_failure', { start: true, pause: false, reset: true, select: true });
    setOverlay('FAIL', this._lastTickInfo ? this._lastTickInfo.time_s : 0.0);
    diagText.textContent = String(e && e.stack || e);
  },

  _diagBase() {
    const gpu = this.renderer ? this.renderer.getGpuInfo() : null;
    return {
      runtime: { mujoco: this.mj ? this.mj.mj_versionString() : null, ort: 'onnxruntime-web 1.31.1 WASM single-thread',
        actors_loaded: this.sessions ? Object.keys(this.sessions) : [], three: gpu ? gpu.three_revision : null },
      load_metrics: this._loadMetrics, gpu,
      state: this._state, case_id: this.selectedCase,
    };
  },
  _updateDiagnosticsReady() {
    diagText.textContent = JSON.stringify({
      ...this._diagBase(),
      last_result: this.lastResult ? { success: this.lastResult.success, end_reason: this.lastResult.end_reason,
        sim_duration_s: this.lastResult.sim_duration_s, control_ticks: this.lastResult.control_ticks } : null,
    }, null, 1);
  },
  _updateDiagnosticsResult() {
    const s = this.lastStats, r = this.lastResult;
    diagText.textContent = JSON.stringify({
      ...this._diagBase(),
      result: r ? { success: r.success, end_reason: r.end_reason, outcome_final: r.outcome_final,
        control_ticks: r.control_ticks, sim_duration_s: r.sim_duration_s,
        recovery_entries: r.retry_budget_final, segments: r.segments.map(x => ({
          skill: x.skill, segment: x.segment || x.actual_class, success: x.success,
          cause: x.failure_cause, duration_s: x.duration_s ?? x.total_duration_s ?? null })) } : null,
      stats: s ? { execution_mode: s.execution_mode, active_wall_s: s.active_wall_s,
        sim_wall_drift_pct: s.sim_wall_drift_pct, tick_compute_ms: s.tick_compute_ms,
        tick_deadline_over_20ms: s.tick_deadline_over_20ms,
        control_tick_intervals_ms: s.control_tick_intervals_ms, backlog_peak_ms: s.backlog_peak_ms,
        actor_inference_ms: s.actor_inference_ms, frame_interval_ms: s.frame_interval_ms,
        fps_mean: s.fps_mean, render_call_ms: s.render_call_ms, memory: s.memory,
        errors: s.errors } : null,
    }, null, 1);
  },
  _downloadResult() {
    if (!this.lastResult) return;
    const payload = { info: this.info, result: this.lastResult, stats: this.lastStats,
      download_utc: nowIso() };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `autorobot_v17_${this.lastResult.case_id}_result.json`;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  },
};

// Visibility safety: suspend and label interrupted; do not include hidden-tab time.
document.addEventListener('visibilitychange', () => {
  if (document.hidden && APP._state === 'running') {
    const now = performance.now();
    if (APP._activeStart !== null) {
      APP._activeAccumMs += Math.max(0, now - APP._activeStart);
      APP._activeStart = null;
    }
    APP._lastWall = null; APP._lastFrameTs = null;
    APP._state = 'interrupted'; APP.state = 'interrupted';
    APP._hiddenInterrupted = true;
    setStatus('INTERRUPTED — page hidden; press Resume', 'interrupted',
      { start: false, pause: true, reset: true, select: false });
    pauseBtn.textContent = 'Resume';
  }
});

window.APP = APP;
APP.init();
