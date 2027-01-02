# AutoRobot v17 — Browser-native Go2 hierarchical control (V17-WEB-C01)

A static, fully client-side demonstration of the frozen V17 Go2 hierarchical stack:
MuJoCo physics compiled to WASM, six frozen actors executed live through ONNX
Runtime Web (WASM, single-thread), source-equivalent DC-motor PD/torque-speed
substeps, the frozen procedural Scheduler (R1.5 / R1.2 semantics with ±0.675 rad/s
in-place turns), and a separate Three.js WebGL renderer with the corrected causal
rear-quarter world-up camera.

No Python server, network RPC, API key, remote LLM, CDN, or GPU inference server is
used at runtime. Python/PyTorch/ONNX were used only offline for export and fixtures.

## Quick start (local static server)

```bash
cd web
python3 -m http.server 8000 --bind 127.0.0.1
# open http://127.0.0.1:8000/index.html
```

Production static bundle (built from pinned pinned sources, no Node required):

```bash
python3 scripts/build_dist.py        # writes web/dist/
cd dist && python3 -m http.server 8000 --bind 127.0.0.1
# open http://127.0.0.1:8000/index.html
```

Benchmark entry point (unpaced, no rendering, all three frozen primary cases):

```bash
# with the server above:
# http://127.0.0.1:8000/benchmark.html   -> "Run all 3 primary cases"
```

Parity tests in the browser (serve `web/` or `web/dist/`):

- `tests/test_core.html` — MuJoCo model/motor/contact/initial-state fixtures and all
  six ONNX actors: observation/action/target golden parity vs native reference.
- `tests/test_scheduler_logic.html` — frozen Scheduler commands, classifier, fall
  debounce, wait timeout, retry budget, yaw wrap and timed-arc criteria fixtures.
- `tests/test_sched.html` — closed-loop unpaced episode driver used during
  development/foreground checks (`runCase(caseId)`).

## Static hosting under a subpath

All runtime URLs are relative to `index.html` / module URLs (`./vendor`, `./src`,
`./assets`). Copy the contents of `web/dist/` to any static host subpath, e.g.
`/so101-lab/demos/autorobot-v17/`, then open
`https://<host>/so101-lab/demos/autorobot-v17/index.html`. No build step, server
rewrites, COOP/COEP headers, absolute host paths, or secrets are required.
Public deployment is intentionally not performed by this campaign.

Supported/tested browser: installed **Google Chrome 157.0.8103.50** on Ubuntu 22.04
(desktop Xorg). WebGL2 is used only for rendering. ONNX Runtime Web `ort.wasm.min.js`
with `numThreads=1` is the single-thread fallback and needs no cross-origin isolation.

## UI and controls

- Case selector: `back` (`back_171003`), `left` (`side_left_171011`),
  `right` (`side_right_171022`).
- **Start** runs the selected frozen case from its settled fallen initial state.
- **Pause / Resume** genuinely stops/resumes simulation time and physics; wall timing
  is re-anchored on resume (paused time is never simulated).
- **Reset** returns to the chosen frozen initial state and restarts the entire
  Scheduler (when a run was active/terminal).
- Scene overlay shows only the active policy name and simulation time. The optional
  Diagnostics panel below the controls is collapsed by default and does not overlay
  the scene.
- Rendering uses `requestAnimationFrame`, independent of the 50 Hz fixed-step
  control pacing loop (monotonic accumulator, 4 × 0.005 s physics substeps per whole
  control tick, catch-up bounded per pacing poll, backlog retained and reported).
  No ticks are dropped/clamped/accelerated. Hidden-tab suspension labels the run
  interrupted and excludes hidden time.

## Runtime architecture and frozen semantics

- `src/physics.js` — MuJoCo WASM session matching `autorobot_v17/sim2sim/session.py`:
  19-body Go2, 12 canonical joints, 30×30 m floor, 0.5 m fences, exact source
  inertias/collision masks/friction/solver (elliptic cone, Newton 100 iterations),
  0.005 s physics ×4 substeps per 50 Hz tick, FP32 source-equivalent DC motor
  formula (`kp=25`, `kd=0.5`, effort/velocity/saturation limits) recomputed each
  substep, contact force reconstruction via `mj_contactForce` with the same sign/body
  aggregation, full measured state and R2 flags/latch, start classifier and settles.
- `src/actors.js` — exact frozen actor contracts and ONNX sessions:
  WALK_DPVC 49-D (DPVC 4-vector from delivered twist with 1.5/4.0 slew),
  KEEP_POSE C03-B 62-D (applied-target slew cap 8/1.5 rad/s = 0.1066667 rad/tick,
  applied-target previous-action channel), RECOVER_BACK/LEFT/RIGHT 135-D
  (3×45 history), RECOVERY_STABILIZE 137-D (3×45 + 2 yaw-frame COM displacement
  channels). No stochastic sampling, no retraining, no normalizer fallback.
- `src/scheduler.js` + `src/scheduler_helpers.js` — direct port of frozen
  `EpisodeRunnerR15 → R12 → R11 → base`: current-state recovery classifier and
  case-specific recovery actor, 40 s causal recovery detector (101-observation
  window, joint-span and safety guards, timeout never forces switch), 10 s
  stabilization readiness gate, P4 STAND handover (25 ticks/8 s, no 4-paw gate),
  original pose sequence and ten WALK segments (forward, 2 s CW/CCW timed arcs,
  backward, strafe L/R, 360° CW/CCW at ±0.675 rad/s, front/rear pivots), final
  SIT/LOW, fall debounce, bounded WAIT/retry budget, task-pointer resumption.
  Deterministic sim-time clocks only; the only wall interface is the explicit
  tick gate.
- `src/renderer.js` — Three.js renderer reading live `MjData` body transforms and
  the original 16 visual OBJ meshes (33 visual geoms), procedural tiled floor and
  0.5 m fence, WebGL2; causal camera: 50-control-tick circular-mean heading with
  last-reliable fallback, eye 2.5 m behind + 1.4 m left + 1.2 m world-up, look
  0.10 m forward + 0.15 m world-up. World stays Z-up (no coordinate reflection).
- `src/main.js` — UI, status, explicit pacer, frame/control/tick metrics, offline-
  capable static startup, downloadable result JSON.
- `src/benchmark.js` + `benchmark.html` — unpaced no-rendering benchmark over the
  frozen three-case panel (load/warmup reported separately; per-case RTF, full-tick
  timing, per-stage timing, actor timing, memory/resources).
- `scripts/export_assets.py`, `export_visual_map.py`, `export_scheduler_fixtures.py`
  — offline exporter/fixture generator using existing `env_isaaclab` CPU Python;
  checkpoint hashes are verified and original weights are unchanged.
- `assets/model/scene_physics.xml` — self-contained physics-only MJCF derived from
  the audited native `scene.xml` by removing only 33 visual-only mesh geoms
  (`contype=0`, `conaffinity=0`); all 19 bodies, 12 joints, 12 actuators, 32
  collision/world geoms, masses/inertias, limits, friction, masks and solver are
  identical to the authored MJCF (native 100-step difference 0.0). Visual meshes are
  rendered separately in Three.js.

## Expected loading time and measured performance

See `output/V17-WEB-C01/FINAL_REPORT.md` and `benchmarks/` for the complete measured
results. On this Ubuntu workstation (Chrome 157): initial load (MuJoCo WASM + all
six ONNX actors warmed + 16 OBJ meshes parsed + initial case settle) was about
**0.9 s**; unpaced browser RTF is far above 1×; paced rendered runs use the exact
fixed 20 ms accumulator. Any failures/limitations (including MuJoCo WASM 4.2.0 vs
native 3.12.0 contact differences and observed behavioral outcomes) are reported
there without tuning or policy repairs.

## Known limitations

- MuJoCo WASM package version is 4.2.0 while the native sim2sim reference was
  compiled with 3.12.0; small contact-dynamics differences are disclosed and the
  browser is not claimed bit-exact against native long trajectories. The static
  deep wall-penetration synthetic fixture differs numerically (contact force
  reconstruction API itself works and normal/initial states match).
- Browser behavioral outcomes may differ from native where learned recovery/posing
  is contact-sensitive. No retraining, tuning, safety bypass, PID/keyframe fallback,
  self-collision change, teleport, or trajectory replay is used.
- Headless test browser uses SwiftShader software WebGL; a foreground visible Chrome
  window is used for paced performance runs. Results are specific to this machine
  and are not physical-robot or cross-device qualification.
- No public deployment, video encoding, or policy changes were performed.

## Licenses and provenance

See `licenses/`, `DEPENDENCIES.md`, `lockfile.json`, and
`output/V17-WEB-C01/COMPONENT_PROVENANCE.md`. Original Go2 Menagerie assets and all
six checkpoints retain their source hashes. This campaign preserves all prior v17
sources, configs, outputs, and policies.
