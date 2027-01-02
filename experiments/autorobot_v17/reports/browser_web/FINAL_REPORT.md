# FINAL_REPORT — V17-WEB-C01

**Campaign:** V17-WEB-C01 — Browser-native hierarchical Go2 control: WebAssembly transfer and real-time performance qualification.  
**Date:** 2027-01-02 (local Ubuntu workstation). **Budget:** 2 h wall clock approved; no training/accelerator inference; RTX 3090 never used.  
**Primary execution:** static client-side app `web/` (and static bundle `web/dist/`), Chrome 157, MuJoCo 4.2.0 WASM, ONNX Runtime Web 1.31.1 WASM single-thread, Three.js 0.188.0 WebGL2.

## Result at a glance

- **Stand-alone browser execution:** **PASS.** All physics, six frozen actors, actuator substeps, procedural Scheduler, contact-force reconstruction and rendering run in a normal browser tab from local static assets. No Python/network RPC/API/LLM/GPU inference server/CDN. A closed-loop paced 40 s run completed with CDP network offline, `navigator.onLine=false`, 0 network requests and unchanged resource count (44→44).
- **Numerical inference/control port:** **PASS for actors/Scheduler/motor/initial-state/model/contact API; PARTIAL for deep-penetration contact numerics.** All six actors and observation/action codecs match native PyTorch references (max normalized output diff ≤1.91e-6; tolerance 1e-5); compiled model/names/dims/masses/limits/masks/solver match; motor torque cases diff 0; initial fallen states match to ~1e-9; normal/initial contact states match native fresh-forward exactly. One synthetic deep wall-penetration state differs numerically because browser MuJoCo is **4.2.0** vs native **3.12.0** (disclosed, no tuning).
- **Behavior (primary panel):** **FAIL** against the engineering target of at least one full browser success; outcomes are honest and deterministic across unpaced/paced/offline. Browser reproduces 2/3 native qualitative outcomes (back final-SIT timeout 71.26 s; side_right recovery timeout 40.00 s) but side_left ends in final-SIT timeout at 72.68 s instead of native success 74.08 s, due to anchor drift 0.05081 m > 0.05 m by 0.81 mm. No retraining/tuning/fallback controller was used.
- **Real-time performance:** **PASS.** Unpaced browser RTF **62.9–70.8×** (target ≥1.0, preferred ≥1.5); foreground paced rendered sim/wall drift **−0.006% to −0.010%** online (−0.016% offline) (target ±1%); **100%** of full computational ticks ≤20 ms (max 13.2 ms online; target ≥99%); 0 dropped ticks; mean FPS **60.00** (target ≥30), frame gaps ≤16.8 ms online, render call p99 ≤1.3 ms; peak backlog ~22–31 ms without growth.
- **Static hosting readiness:** **PASS local; public deployment NOT performed** (left for human review). Relative URLs tested both at `/` and `/so101-lab/demos/autorobot-v17/`.

## Decision matrix

| Area | Decision | Basis |
| --- | --- | --- |
| (a) Stand-alone browser execution | **PASS** | static app + dist bundle loaded in ~0.82–0.90 s; all assets local; offline closed-loop run 0 requests; no server/Python/API/CDN |
| (b) Numerical inference/control port | **PASS / PARTIAL** | actors/observations/targets/scheduler/motor/model/initial states pass; contact API verified with `mj_contactForce`; normal contact states exact; deep wall-penetration fixture differs due MuJoCo 4.2.0 vs 3.12.0 |
| (c) Behavior | **FAIL (engineering success target not met)** | 0/3 full successes; 2/3 match native failure reasons; side_left final-SIT drift miss by 0.81 mm; all 10 WALK segments + recovery/stabilize pass in back/left |
| (d) Real-time performance | **PASS** | unpaced RTF 62.9–70.8; paced drift ≤0.017%; 0% compute ticks >20 ms; 60 FPS; bounded small backlog |
| (e) Static hosting readiness | **PASS local; not deployed** | root + subpath static serving verified; no COOP/COEP; human review/publication deferred |

## Stage A — architecture/environment/dependencies

Detailed record: `stage_a/architecture_selection.md`, `audits/environment_audit.json`, `audits/model_audit_detailed.json`, `audits/browser_compiled_model_and_deferred_contacts.json`.

- **Architecture:** directly integrated MuJoCo WASM + ONNX Runtime Web (WASM single-thread, `numThreads=1`) + Three.js, rather than mjswan, because the campaign needs exact source-level six-actor switching/codecs, DC-motor per-5 ms substeps, contact-force reconstruction, frozen Scheduler and safety predicates (mjswan's standard viewer/demo abstraction would hide or duplicate these).
- **Host:** Ubuntu 22.04.5, Intel i7-9700K (8 logical), 62 GiB RAM, Xorg `DISPLAY=:1` 1920×1080, Chrome **157.0.8103.50** (headful foreground for paced panel; headless for unpaced/parity), foreground refresh ~60.006 Hz. Node/npm absent; no global installs or browser/driver/system setting changes.
- **Pinned deps:** `@mujoco/mujoco@4.2.0` (Apache-2.0), `onnxruntime-web@1.31.1` (MIT), `three@0.188.0` (MIT), pinned tarballs unpacked under `web/vendor/` with SRI/tarball SHA-256 in `web/lockfile.json`/`package-lock.json`; licenses under `web/licenses/`.
- **GPU:** foreground WebGL used **Intel UHD Graphics 630 via ANGLE/OpenGL (hardware WebGL2)**; headless tests SwiftShader software. RTX 3090/5080 were not used for compute/inference; GPU training/inference hours = **0.0**; WebGL hardware rendering active ~**223.96 s** across foreground paced runs (logged in environment audit/ledger).
- **Model/version:** native MuJoCo **3.12.0**; browser package **4.2.0**. `web/assets/model/scene_physics.xml` removes only 33 visual-only mesh geoms (`contype=0, conaffinity=0`), preserving 19 bodies, 12 canonical joints, 12 actuators, 32 collision/world geoms, masses/inertias/limits/friction/masks/solver. Native 100-step full-vs-physics-only diff **0.0**; browser compiled model matches names/dims/masses/limits/masks/solver (`total_mass_diff=0.0`). Self-collision masks: robot–robot impossible, robot–world possible.

## Stage B — numerical qualification

Artifacts: `parity/actor_parity_summary.json`, `parity/initial_states.json`, `parity/contact_summary.json`, `parity/scheduler_logic.json`, `parity/actor_physics_golden.json`.

### Actors / observation / action contracts (all pass, FP32 tolerance 1e-5)

| Actor | Contract | Samples | Max obs diff | Max normalized output diff | Max target diff | Pass |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| WALK_DPVC | 49-D, DPVC 4-vector + slew | 7 | 2.98e-7 | 7.15e-7 | 2.38e-7 | yes |
| KEEP_POSE (C03-B) | 62-D, applied-target limiter 5.333 rad/s | 6 + 40-step limiter seq | 3.84e-7 | 1.91e-6 | q_request 4.77e-7; limiter 5.22e-7; prev channel 2.09e-6 | yes |
| RECOVER_BACK | 135-D (3×45) | 7 | frame45 1.19e-7* | 2.38e-7 | — | yes |
| RECOVER_LEFT | 135-D (3×45) | 7 | frame45 1.19e-7* | 2.98e-7 | — | yes |
| RECOVER_RIGHT | 135-D (3×45) | 7 | frame45 1.19e-7* | 2.98e-7 | — | yes |
| RECOVERY_STABILIZE | 137-D (135 + 2 disp) | 6 | frame45 1.19e-7*; disp 6.03e-8 | 1.79e-7 | — | yes |

\* Frame45 parity fixture covers 9 traced states across all three cases; displacement-feature parity covers 9 synchronized states (max 6.03e-8). Output activation/normalizer/action scale/limiter/default pose/history initialization are unchanged from source; no stochastic sampling.

### Physics / motor / initial states / contacts

- **DC motor:** 9 representative grids (zero/nonzero velocity, near limits, saturation, random) max abs diff **0.0** vs native FP32 formula.
- **Initial states (back/right/left):** all pass. qpos max diff 7.5e-9, qvel 1.86e-7, applied target 0, friction ~3e-16, contacts/classifier/start-valid/admissible/flag bits equal; foot force diffs ≤2e-8 N (one nonfoot 1.5e-5 N).
- **Contact states (warmstart-neutral native fresh-forward protocol):** standing 4-paw, fallen back, fallen side_right all pass with **0.0** force/position differences. Synthetic `wall_proximity` deep-penetration state (`x=14.85`, 25 contacts, ~3.8 cm wall overlap) fails numerical parity: browser `nonfoot_force` lower by **111,354 N**, wall by 1,692 N, body forces by 53,447 N (native expected nonfoot ~380,831 N). Root kinematics and contact flags match. Cause: MuJoCo 4.2.0 WASM vs 3.12.0 native solver/collision numerics; contact API executes and reconstructs `mj_contactForce` with verified frame/sign/body aggregation; no tuning. This is reported as a **partial contact-numerics result**, not hidden.

### Scheduler tests (all pass)

Browser FSM port of `EpisodeRunnerR15 → R12 → R11 → base` verified against frozen native fixtures (`parity/scheduler_logic.json`, `web/assets/fixtures/scheduler_golden_native.json`, `scheduler_logic_golden.json`):
- 10 WALK segment command vectors exact (including ±0.675 rad/s for `turn_cw`/`turn_ccw`, timed 2 s arcs ±0.3 rad/s, pivots).
- 7 orientation/classifier cases; 8 fall-detector debounce/fatal/inactive/intentional cases; 4 bounded-WAIT status cases; 8 retry-budget operations; 8 yaw-wrap cases; 8 timed-arc pass/fail cases; frozen protocol/timeout/retry invariants.
- Primary trajectories exercised recovery → learned stabilizer → P4 STAND → ten WALK segments → final SIT (and recovery timeout path) live; no fallback/PID/keyframe/teleport. Full closed-loop outputs are not bit-identical to native due disclosed engine version contact divergence.

## Stage C/D — UI, primary closed-loop behavior, real-time measurements

### UI and controls

Scene canvas 1280×720 drawing buffer (pixel ratio 1), viewport 1280×800, floor/fence/robot original geometry, corrected causal rear-quarter world-up camera (50-tick heading, 2.5 m behind / 1.4 m side / 1.2 m up; look 0.10 m forward / 0.15 m up). Overlay contains **only** active policy name + simulation time. Controls: case selector back/left/right, Start, Pause/Resume, Reset; status loading/ready/running/paused/terminal; collapsed diagnostics below scene. Automated DOM test (`evidence/ui_controls.json`) pass: Pause froze ticks exactly (62→62 over 0.6 s), Resume advanced, Reset returned/restarted scheduler from tick 0 for chosen case, overlay exactly two lines. Hidden-tab handler labels run interrupted and excludes hidden time.

### Primary behavior (frozen panel: back_171003, side_right_171022, side_left_171011; ±0.675 rad/s)

Browser outcomes identical across unpaced headless and foreground paced rendered runs (and offline side_right):

| Case | Native MuJoCo baseline | Browser unpaced (headless, no render) | Browser paced rendered (foreground Intel UHD 630) | Browser segment detail |
| --- | --- | --- | --- | --- |
| `back_171003` | FAIL final SIT timeout, 72.36 s | FAIL `keep_pose_timeout_not_ready:13_pose_sit_final`, 71.26 s, 3563 ticks | same, 71.26 s | RECOVER 3.66 s, STABILIZE 4.22 s, P4 STAND 0.96 s, WALK 10/10 ok, final SIT timeout 10 s (anchor drift 0.0588 >0.05) |
| `side_right_171022` | FAIL recovery timeout, 40.00 s | FAIL `recovery_timeout_not_stable_guard`, 40.00 s, 2000 ticks | same, 40.00 s | RECOVER_RIGHT timeout; no stabilization/stand/WALK |
| `side_left_171011` | SUCCESS, 74.08 s | FAIL `keep_pose_timeout_not_ready:13_pose_sit_final`, 72.68 s, 3634 ticks | same, 72.68 s | RECOVER 3.96 s, STABILIZE 4.30 s, P4 STAND 1.14 s, WALK 10/10 ok, final SIT timeout 10 s (anchor drift 0.05081 >0.05 by 0.81 mm) |

No full end-to-end browser success; this is reported as behavioral **FAIL** for the engineering target, separate from performance/numerical qualification. Native strict success 1/3; browser 0/3; 2/3 qualitative failure reasons match native. See `deferred_issues.md`.

### Unpaced browser benchmark (no rendering; headless Chrome 157, SwiftShader irrelevant)

Init/load excluded from steady-state: MuJoCo WASM load 73.7 ms, model compile 43.8 ms, physics warm-up 22.7 ms, six-actor load+warm-up 273.9 ms, config fetch 11.9 ms; total init **426 ms** (467 ms since page script start).

| Case | Outcome (sim s) | Active wall s | RTF active | Tick p50 / p95 / p99 / max ms | >20 ms | Actor inference p50 (used actors) | JS heap used |
| --- | --- | ---: | ---: | --- | ---: | --- | ---: |
| back_171003 | fail SIT timeout (71.26) | 1.1329 | **62.90** | 0.3 / 0.5 / 0.7 / 2.1 | 0/3563 | RECOVER_BACK 0.1, STABILIZE 0.1, KEEP 0.1, WALK 0.1 ms | 18.6 MB |
| side_right_171022 | fail recovery timeout (40.00) | 0.5647 | **70.83** | 0.3 / 0.4 / 0.4 / 0.6 | 0/2000 | RECOVER_RIGHT 0.0 ms | 13.5 MB |
| side_left_171011 | fail SIT timeout (72.68) | 1.0285 | **70.67** | 0.3 / 0.4 / 0.5 / 0.9 | 0/3634 | RECOVER_LEFT 0.0, STABILIZE 0.1, KEEP 0.0, WALK 0.1 ms | 13.8 MB |

`performance.now()` resolution in headless Chrome quantizes millisecond actor timings to 0.1 ms; complete tick timings are the meaningful comparison. Full JSON/samples: `benchmarks/unpaced_browser.json`, `unpaced_tick_samples.csv`, `unpaced_summary.csv`, `summary_comparison.csv`.

### Foreground paced rendered runs (visible Chrome window, 1280×720, Intel UHD 630 ANGLE/OpenGL, 60 Hz)

Foreground visibility/focus verified (`document.visibilityState=visible`, `hasFocus=true`), no manual pauses, all three panel cases attempted. Screenshots were captured live during runs (3 for back, 2 for right, 3 for left; screenshot times recorded in result JSON).

| Run | Outcome | Sim s / active wall s | Drift % | Active wall/Sim | Tick compute p50/p95/p99/max ms | Compute >20 ms | Tick interval p50/p95/p99/max ms (mean) | Backlog peak ms | FPS mean | Frame p95/p99/max ms | Render call p50/p99 ms | JS heap used |
| --- | --- | --- | ---: | ---: | --- | ---: | --- | ---: | ---: | --- | --- | ---: |
| back_171003 | fail final SIT | 71.26 / 71.2664 | **−0.0090** | 1.000 | 2.2 / 2.8 / 3.4 / 13.2 | 0/3563 | 20.0 / 20.3 / 21.04 / 24.2 (20.000) | 24.7 | 59.997 | 16.7 / 16.8 / 16.8 | 0.8 / 1.2 | 31.6 MB |
| side_right_171022 | fail recovery timeout | 40.00 / 40.0038 | **−0.0095** | 1.000 | 2.2 / 2.5 / 2.6 / 3.3 | 0/2000 | 20.0 / 20.1 / 20.2 / 21.8 (20.000) | 22.1 | 59.998 | 16.7 / 16.8 / 16.8 | 0.7 / 0.9 | 31.0 MB |
| side_left_171011 | fail final SIT | 72.68 / 72.6840 | **−0.0055** | 1.000 | 2.1 / 2.5 / 2.8 / 3.9 | 0/3634 | 20.0 / 20.54 / 21.10 / 25.6 (20.000) | 26.6 | 59.998 | 16.7 / 16.8 / 16.8 | 0.8 / 1.0 | 34.7 MB |
| offline side_right_171022 | fail recovery timeout | 40.00 / 40.0066 | **−0.0165** | 1.000 | 2.3 / 2.8 / 3.4 / 9.1 | 0/2000 | 20.0 / 20.9 / 21.3 / 29.9 (20.000) | 31.4 | 59.973 | 16.7 / 16.8 / 33.3 | 0.8 / 1.3 | 27.3 MB |

Pacing notes: fixed 20 ms control tick (`4 × 0.005 s` physics), monotonic accumulator with 4 ms pacing poll, catch-up bounded at 8 ticks/poll, backlog retained (never dropped/clamped/accelerated). Paced tick compute ~2 ms includes live overlay/DOM/camera snapshot updates vs ~0.3 ms unpaced. Release-timer jitter makes ~25–31% of **tick start intervals** slightly exceed 20 ms (p99 ~20.2–21.3 ms; max 24.2–29.9 ms), while mean interval is 20.000 ms and cumulative sim/wall drift remains ≤0.017% with small bounded backlog ~22–31 ms; **computational deadline misses >20 ms = 0 (0%)**. FPS avg ~60; frame p99 16.8 ms online; no sustained stall. Static bundle 56.74 MB; main app fetches 44 local resources (~55.88 MB including 28 MB OBJ meshes); browser JS heap peak ~35 MB (not process RSS; native RSS 448.7 MB reference is not apples-to-apples). Native reference unpaced RTF 7.16, tick p50/p95/p99 2.765/2.940/3.301 ms, software render ~151.7 ms/frame.

### Offline/network/console evidence

- Online load network (`network/online_load_network.json`): 45 requests all local `127.0.0.1:8765` (44 resources + `favicon.ico` 404), 0 external hosts; no app JS exceptions (rendering warnings/GL ReadPixels stall note only from headless SwiftShader). Minor favicon 404 does not affect runtime.
- Offline closed-loop run (`network/offline_evidence.json`, `primary/paced_offline_offline_side_right_171022.json`): all assets loaded online, then CDP `Network.emulateNetworkConditions(offline=true, latency=0, throughput=0)`; visible foreground Chrome ran 40 s paced rendered episode to genuine recovery timeout; **0 network requests**, 0 failed loads, resource entries 44→44, `navigator.onLine=false`. No backend/Python RPC needed after load.

### Screenshots

Saved from actual foreground paced runs in `screenshots/`: recovery (`run1_back...`, `run2_side_right...`, `run3_side_left...`, offline side_right), upright locomotion (`run1_back...` and `run3_side_left...` at forward straight), terminal states for all three cases and offline right case. No uncut video was recorded (secondary; avoided perturbing timing); no frames were faked.

## Preserved evidence / deferred issue

- Self-collisions are disabled by model masks; actual observed browser contact pairs in all three runs were **only floor + robot geoms** (17 pair types/run), no robot–robot or wall contacts. Details and failure facts in `deferred_issues.md` and `audits/browser_compiled_model_and_deferred_contacts.json`.
- All earlier v17 files preserved: **1140/1140** baseline files unchanged (`audits/preservation_before_after.json`); all six checkpoint hashes match; frozen browser manifest SHA-256 `52e0fd7d2f7707f18b2b782327d184fc214368a61d2972de04d7e261be118815`; runtime file hashes match freeze; all 74 dist files match web sources (`audits/frozen_integrity_audit.json`). Post-freeze automation-only edits to `web/scripts/run_paced_panel.py` preserved in `web/revisions/` and logged in `audits/revisions.json`; runtime code/assets/config/panel unchanged.

## STOP reason and remaining budget

**STOP:** completed Stage A–D engineering transfer, parity tests, freeze, unpaced benchmark, foreground paced rendered panel (all 3), offline closed-loop check, UI/control/network/console evidence, screenshots, preservation/audits and reports; stopping for human review before any public deployment or policy work. No remaining technical blockers in browser runtime; known limitations are disclosed above (MuJoCo 4.2 vs 3.12 deep-penetration contact numerics, no full end-to-end behavioral success, Intel UHD 630-only paced GPU claim, tick release jitter, minor favicon 404, no video). **Active campaign processes: none.** Remaining approved 2-hour wall budget at completion ≈ 72 min (used ≈ 48 min). Exact human launch command:

```bash
cd <WORKSPACE_ROOT>/autorobot_v17/web
python3 -m http.server 8000 --bind 127.0.0.1
# open http://127.0.0.1:8000/index.html in Chrome (or serve web/dist/ identically)
```
