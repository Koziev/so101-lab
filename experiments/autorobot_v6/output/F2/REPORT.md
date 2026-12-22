# AutoRobot v6 — F2 Continuous-Space Navigation and Manipulation-Skill Integration Report

**Date:** 2026-12-22  
**Scope:** F2 privileged-state procedural teacher feasibility only. No training, no fine-tuning, no SFT dataset, no multi-crate/Sokoban solver, no VC/API calls from simulator. F1 and F1.1 artifacts/protocols/sources were left read-only.  
**Frozen policy:** `imported/exp006/policy.pt`, SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1` (exp006, iteration 500, training seed 44), verified in every worker/episode.  
**Frozen manipulation baseline:** F1.1 controller **C — IncrementalPushController** (`src/autorobot_v6/f11_control.py`, SHA-256 `05eb9b211af9f64f78af25f86f925d8f03fdc2cedb7a696b8bd6dfc12046e368`; `configs/f11_controller_C.json`, SHA-256 `3ba946623a21b4f4556efad566fd8a601d4cf92cb8f4d85d2c4ee824ec1f92d1`), wrapped by a new task-frame/selected-face adapter.  
**Frozen protocol:** `configs/f2_protocol.json`, SHA-256 `268f6425956384da704c499505d12569a073e03eca7144784ec7142355cc8df7` (frozen before physical development runs).  
**Selected F2 candidate before final:** **baseline C adapter** (`output/F2/best/selected_candidate.json`, source/config hashes frozen in `output/F2/best/frozen_hashes.json` before any final seed was opened).  
**Primary outcome:** **F2 preliminary feasibility gate NOT met (`F2_feasibility_gate_not_met`).** Navigation-only succeeded **10/10** (Wilson 95% 0.722–1.000) and integrated episodes achieved measured valid handover **10/10** (0.722–1.000), both with **0 safety violations**, but held-out independent verified parking was **3/10** (0.108–0.603), below the pre-frozen ≥6/10 overall gate. Obstacle-case parking was **2/5** (gate ≥2/5 met) and controlled pushing was **4/10** (0.168–0.687). Deepest demonstrated stage: full physical **PLAN_APPROACH → NAVIGATE → ALIGN_PREPUSH → HANDOVER → PUSH_INCREMENTALLY → VERIFY_PARKING → DONE** integration with independent verified parking (3/10 held-out), not a qualified skill or teacher dataset.

## 1. Preflight, provenance and environment verification

- Verified all immutable hashes before use: policy `279c770c…82cd1`; `f11_control.py` `05eb9b21…46e368`; `f11_controller_C.json` `3ba94662…92d1`; `f11_protocol.json` `63eea7de…abed4`; frozen `output/F1_1/best/selected_controller.json` and all recorded F1.1 source hashes match. No unexplained discrepancies.
- GPU selected exclusively by physical UUID `GPU-66251a8f-65de-f508-e71c-e225a16d7f90` (RTX 5080); every worker asserted `torch.cuda.get_device_name(0) == NVIDIA GeForce RTX 5080`. RTX 3090 never used.
- Verified from project source: physics dt 0.005 s, decimation 4, control dt 0.02 s (50 Hz), 48-D observation layout, 12-D JointPositionAction scale 0.25, stock Go2 DC-motor PD actuators, 20×20 m arena, crate 0.5×0.5×0.6 m, 2 kg, μstatic 0.7 / μdynamic 0.6 with unchanged F1 priority-1 material implementation. No training, installation, system configuration change, direct actuator override, artificial force, mid-episode teleportation, collision-rule edit or F1 crate/floor/robot contact-physics change.
- F2 env adds a fixed pool of 15 immovable kinematic 0.5×0.5×1.0 m dark-green obstacle prisms (unused slots below floor, placed only by reset before an episode), a non-colliding kinematic blue 0.98×0.98×0.001 m target marker repositioned at reset, and measured obstacle contact sensors. Walls remain grey; crate remains brown; target remains blue.
- **Command-observation timing verified before changes:** in `f11_runner.py` (and existing F1.1 telemetry), `cmd_in_obs[t] == cmd_override[t-1]`; the actor consumes the command embedded in the current observation (the previous applied override), while the newly requested override is applied inside `env.step()` and consumed on the next step. F2 records `actor_cmd_consumed` (extracted from observation indices 9:12) separately from `requested_cmd`, plus explicit pre-action robot/crate poses and velocities and aligned post-step state.
- **Allowed motion:** body-frame `(vx, vy=0, wz)` only through the frozen command manager. Frozen C slew limits (max Δvx 0.012 m/s/step, max Δwz 0.20 rad/s/step), navigation vx ≤ 0.34 m/s, push vx ≤ 0.45 m/s, |wz| ≤ 0.60 rad/s, bounded reverse burst −0.30 m/s ≤0.8 s and gentle −0.20 m/s park hold (validated F1.1 behavior) were preserved. No holonomic strafing, no extended reverse.

## 2. Implemented F2 modules and CPU tests

New modules (`src/autorobot_v6/`): `f2_geometry.py` (task frames, square-face basis, exact rotated footprint vs world-aligned cell, exact OBB/segment collision primitives), `f2_navigation.py` (0.15 m grid A* with exact edge checks and Theta*-style LOS smoothing, heading-gated pure pursuit, approach runway from behind, bounded replanning), `f2_manipulation_skill.py` (fixed task-frame/selected-face adapter around frozen C, independent preconditions/timeout/no-progress/parking verification, bounded disengage, separately identified recovery candidate), `f2_controller.py` (hierarchical state machine and safe-stop ownership), `f2_scenarios.py` (deterministic seeded scenes, clearances, logged rejection sampling), `f2_telemetry.py` (obstacle contact, explicit active-crate shape binding by exact path token, pre-action state, task-frame metrics, independent F2 evaluation), `f2_runner.py`, `f2_env_cfg.py`, `f2_mdp.py`, `f2_common.py`. Scripts: `scripts/f2_worker.py`, `f2_campaign.py`, `f2_run_tests.py`, `f2_summarize.py`, `f2_verify_videos.py`. CPU tests: `tests/test_f2_geometry.py`, `test_f2_navigation.py`, `test_f2_skill_controller.py`.

- **CPU tests:** 21 run, 21 passed (`output/F2/tests/test_results.json`, `all_ok=true`; 0.7 s). Coverage includes forward/inverse transforms, translations, 90°/180°/arbitrary headings, ±π wrapping, zero/nonzero arena origin, all four selected faces and contact-offset signs, exact rotated parking geometry, equivalent body-frame commands canonical vs translated/rotated and vs 90° square-face symmetry, single transformation of measurement fields, obstacle inflation/edge/corner collision, blocked goals, detours, path smoothing, turning/wall clearance, seed repeatability, precondition failures, bounded no-motion negative controls.
- **Transform semantics:** task frame origin = crate centre at manipulation start, +X toward target; yaw/linear velocity transformed once. Crate angular rate, locally measured contact point rotated into the selected contact-face basis, and body-frame output commands preserved. The physical parking cell stays world-axis aligned; exact crate corners are tested in world coordinates.
- **Success semantics:** independent verified parking requires no safety/unauthorized violations, complete rotated footprint inside the world-aligned 1 m cell, containment maintained through the post-stop interval, continuous stationary-inside (linear ≤0.02 m/s, angular ≤0.05 rad/s) ≥2.0 s, robot upright (≤45°) and physically disengaged (no contact force >1 N and centre separation ≥0.50 m). Internal C `PARK`/`target_reached` is never accepted as proof; seed 309 explicitly demonstrates rejection of an internal target criterion that failed exact footprint containment.

## 3. Stage results (development, regression and smoke)

### 3.1 Canonical F1.1 regression (seeds 20, 23, 26; 60 s horizon)

Run with the exact frozen F1.1 scene configuration (`F11EnvCfg`) so F2's obstacle pool/numeric ordering could not confound adapter regression; F2 runner, F2 telemetry and the F2 skill adapter executed the frozen C controller. Historical F1.1 outputs were not changed.

| Seed | F1.1 levels A/B/C | F2 adapter levels A/B/C | F1.1 fwd / max\|lat\| | F2 fwd / max\|lat\| | cmd step 0 max diff | first 20 steps max diff | first >1e-6 step | Safety both |
|---:|---|---|---|---:|---:|---:|---:|---|
| 20 | T/T/T | T/F/F | 2.765 / 0.130 | 2.072 / 0.388 | 0.0 | 7.19e-7 | 37 | 0/0 |
| 23 | T/F/F | T/T/F | 1.969 / 0.389 | 2.525 / 0.223 | 0.0 | 3.73e-9 | 35 | 0/0 |
| 26 | T/T/T | T/F/F | 2.759 / 0.129 | 2.156 / 0.372 | 0.0 | 2.09e-7 | 26 | 0/0 |

**Nondeterminism statement:** commands match to numerical precision for the first several steps (step 0 identical; early-20-step max difference 3.7e-9–7.2e-7) and first exceed 1e-6 at steps 26–37 while **no crate contact has yet occurred**; tiny (~1e-7) body/pose differences then amplify through impulsive trot-crate contact. This is the documented Newton MJWarp `deterministic_mode='not_guaranteed'` contact sensitivity already observed in F1 (F1 report: identical seed/config runs produced max lateral 0.133 vs 0.608 m), not an adapter formula error: CPU equivalent-transform tests match to 1e-9. F1.1-scene regression outputs are in `episodes/regression_f11scene/`; an earlier F2-scene regression set is preserved under `episodes/regression/` showing the same amplification. Because chaotic contact run-to-run variance is larger than the 0.25 m criterion, single-seed Level B/C regression outcomes are not a reliable adapter correctness test; command/state alignment and CPU transforms are the correct regression evidence, and no adapter bug was found requiring correction.

### 3.2 Translated/rotated straight-push smoke (seeds 50–57, near-behind starts, same perturbation family)

| Scenario (seed) | Direction / face | Status | Fwd m | Max\|lat\| m | Target err m | Level A/B/C | Safety | Work J |
|---|---|---:|---:|---:|---:|---|---|---:|
| +Y (50) | 90° / -x | FAILED_TIMEOUT | 1.983 | 0.391 | 1.089 | T/F/F | 0 | 849.7 |
| −X translated (51) | 180° / -x | SUCCEEDED | 2.769 | 0.225 | 0.292 | T/T/T | 0 | 333.1 |
| −Y (52) | −90° / -x | FAILED_NO_PROGRESS (C FAIL) | 2.235 | 0.326 | 0.832 | T/F/F | 0 | 634.1 |
| +X translated (53) | 0° / -x | FAILED_TIMEOUT | 1.737 | 0.393 | 1.309 | T/F/F | 0 | 864.7 |
| Oblique 30° (54) | 30° / -x | FAILED_NO_PROGRESS (C FAIL) | 1.869 | 0.312 | 1.174 | T/F/F | 0 | 275.9 |
| Oblique 135° (55) | 135° / -x | SUCCEEDED | 2.851 | 0.053 | 0.158 | T/T/T | 0 | 309.3 |
| Square-face +Y 90° symmetry (56) | 0° / +y | FAILED_TIMEOUT | 2.533 | 0.234 | 0.470 | T/T/F | 0 | 795.6 |
| Square-face +X 180° symmetry (57) | 0° / +x | FAILED_TIMEOUT | 1.908 | 0.404 | 1.140 | T/F/F | 0 | 865.8 |

Directional control **transferred physically** in all tested directions and both rotated square-face identities: Level A 8/8, controlled push 3/8, verified parking 2/8 (seeds 51, 55), zero safety violations, handover pose errors ≤0.0846 m and yaw ≤0.066 rad. Failures were the inherited F1.1 lateral-drift/re-staging and timeout limitation, not face-selection or transform failures (90°/180° symmetric selected faces behaved like aligned pushes; no wrong-face/unstable contact).

### 3.3 Development navigation-only and negative controls

- Development navigation-only after the diagnosed approach-runway/final-alignment fix: **4/4 success** (seed 200 empty, 201 empty, 202 three obstacles, 203 five obstacles), zero crate/obstacle/wall contacts, min clearance margin vs 0.38 m envelope 0.109–0.173 m. Earlier failed approach attempts are preserved under `dev_nav/seed200`, `dev_nav/seed202_attempt2` and their logs; they diagnosed a 132° turn at the approach point with zero-command creep drift, fixed by routing to a straight approach runway behind the staging pose and final cross-track-controlled alignment before final evaluation.
- **Negative controls (dev, not scored, 3/3 correct bounded failures, no collision/hidden reset):**
  - `neg_blocked_prepush_goal` (seed 9001): planner `unreachable:no_grid_path` → `FAILED_UNREACHABLE`, zero motion (sim end 0.02 s, cmd 0), 0 safety.
  - `neg_crate_already_in_target` (seed 9002): `PRECONDITION_FAILED` (`crate_already_inside_target_cell; target_distance_not_3m`), bounded zero-motion end.
  - `neg_misaligned_selected_face` (seed 9003): `PRECONDITION_FAILED` (`selected_face_misaligned:-1.250rad`), bounded zero-motion end.

### 3.4 Development paired comparison: baseline C adapter vs recovery candidate (seeds 204–207)

One separately identified recovery candidate delegated persistent lateral-drift/re-staging to the navigation planner after safe disengagement, preserving original task frame, active crate ID, target and cross-track history, capped at ≤3 recoveries. After one diagnosed trigger adjustment (lateral hysteresis 1.5 s with no-progress condition), paired dev results were:

| Seed | Candidate | Status | Parking | Controlled push | Max\|lat\| m | Target err m | Recoveries (success/fail) | Safety |
|---:|---|---|---|---|---:|---:|---|---|
| 204 | baseline | FAILED_TIMEOUT | F | F | 0.354 | 1.246 | 0 (0/0) | 0 |
| 205 | baseline | SUCCEEDED | T | T | 0.153 | 0.244 | 0 | 0 |
| 206 | baseline | FAILED_NO_PROGRESS | F | F | 0.307 | 0.771 | 0 | 0 |
| 207 | baseline | SUCCEEDED | T | T | 0.131 | 0.214 | 0 | 0 |
| 204 | recovery | FAILED_NO_PROGRESS (recovery_budget_exhausted) | F | F | 0.277 | 1.884 | 3 (0/3) | 0 |
| 205 | recovery | SUCCEEDED | T | T | 0.149 | 0.258 | 0 | 0 |
| 206 | recovery | FAILED_NO_PROGRESS (recovery_budget_exhausted) | F | F | 0.264 | 1.238 | 3 (0/3) | 0 |
| 207 | recovery | SUCCEEDED | T | T | 0.173 | 0.235 | 0 | 0 |

Both had 2/4 parking, 2/4 controlled push, 4/4 Level A, 0 safety violations; recovery attempted **6 recoveries, 0 successes, 6 failures**, with worse mean target error (0.904 vs 0.619 m) and no strict improvement in safety or primary success metrics. Per the pre-frozen selection clause (ties retain exact baseline), **baseline C adapter was selected and frozen** before final evaluation. Its secondary mean max lateral was 0.236 m vs recovery 0.216 m, but target error/time/work were not used to override the no-strict-primary-improvement clause. No further tuning occurred after final seeds were opened.

## 4. Held-out final evaluation (seeds 300–309; all 20 planned episodes complete, none excluded)

Seeds 300–304 are empty-arena scenes; 305–309 have 3–5 obstacles requiring detours and leaving the protected straight-push corridor and approach/ disengagement area clear. Exact initial poses/obstacles are in `output/F2/configs/scenarios.json` and every episode's `config.json`. Final seeds overlap with no F1/F1.1/F2 dev/smoke/negative seed registry (checked in protocol).

### 4.1 Final navigation-only (10/10 success, 0 safety violations)

| Seed | Env | Start (x,y,yaw) | Target (x,y) | Face / push° | Obs | Nav status | Replans | Plan / actual m | Min clr margin vs 0.38 m | Pos / yaw err | Time s | Work J |
|---:|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| 300 | empty | (4.761,1.398,-1.905) | (3,0) | -x / 0 | 0 | SUCCEEDED | 1 | 9.52 / 8.83 | 0.099 | 0.0839 / 0.1164 | 29.74 | 604.3 |
| 301 | empty | (2.822,2.083,1.841) | (0,3) | -x / 90 | 0 | SUCCEEDED | 1 | 7.41 / 7.03 | 0.170 | 0.0849 / 0.0669 | 26.22 | 506.4 |
| 302 | empty | (5.794,0.516,1.066) | (0,0) | -x / 180 | 0 | SUCCEEDED | 0 | 2.18 / 2.85 | 0.180 | 0.0768 / 0.0090 | 13.14 | 244.5 |
| 303 | empty | (-4.644,-1.711,2.308) | (0,-3) | -x / -90 | 0 | SUCCEEDED | 1 | 8.35 / 7.60 | 0.177 | 0.0848 / 0.0340 | 25.38 | 511.3 |
| 304 | empty | (-3.759,1.581,1.610) | (3,2) | -x / 30 | 0 | SUCCEEDED | 0 | 4.50 / 4.91 | 0.174 | 0.0828 / 0.0371 | 17.64 | 342.5 |
| 305 | obs3 | (-3.054,3.713,1.774) | (3,0) | -x / 0 | 3 | SUCCEEDED | 1 | 10.81 / 6.17 | 0.149 | 0.0836 / 0.0260 | 22.20 | 441.7 |
| 306 | obs4 | (2.936,1.912,-0.684) | (0,3) | -x / 90 | 4 | SUCCEEDED | 1 | 7.57 / 6.71 | 0.146 | 0.0840 / 0.0245 | 22.28 | 453.8 |
| 307 | obs5 | (2.254,3.501,3.096) | (-3,0) | -y / 180 | 5 | SUCCEEDED | 0 | 5.37 / 5.52 | 0.137 | 0.0832 / 0.0532 | 19.46 | 382.0 |
| 308 | obs3 | (5.794,-0.480,-0.804) | (0,3) | +x / 120 | 3 | SUCCEEDED | 0 | 4.69 / 4.96 | 0.130 | 0.0829 / 0.0058 | 17.10 | 343.2 |
| 309 | obs5 | (-3.984,1.328,2.268) | (2,-2) | -x / -45 | 5 | SUCCEEDED | 0 | 4.43 / 4.98 | 0.095 | 0.0734 / 0.0013 | 20.26 | 369.5 |

Navigation-only aggregates: empty **5/5**, detour obstacles **5/5**, overall **10/10** (Wilson 95% 0.722–1.000); 0 safety violations, 0 crate/obstacle/wall contacts, crate unchanged during every navigation run; measured pose error 0.073–0.085 m (≤0.10 required), yaw error 0.001–0.116 rad (≤0.20 required); mean planned length 6.48 m / actual 5.96 m; mean replans 0.5; min clearance margin vs 0.38 m envelope 0.095 m (i.e. ≥0.475 m centre-to-boundary clearance). All times ≤29.74 s <45 s. Obstacle coordinates per scene are in `configs/scenarios.json` (e.g. seed305: (-2.30,2.12),(-1.76,-5.69),(-4.24,-4.04); seed307 5 obstacles; seed309 5 obstacles).

### 4.2 Final end-to-end integrated (10/10 valid handover, 3/10 verified parking, 0 safety violations)

Every final integrated episode re-ran independently from the same recorded initial conditions as its paired navigation-only episode; one `env.reset()` at scene start only. All handovers were continuous measured-state handovers: crate displacement during navigation ~1e-11 m, no env reset, sim-time step error ≤4.3e-6 s (float32 telemetry storage precision), handover robot step ≤0.0024 m, crate step at handover ≤1e-13 m, slew seeded from actual last applied command. Handover position error 0.075–0.085 m (mean 0.0828), yaw error 0.003–0.115 rad (mean 0.0371), mean time to handover 21.35 s (max 30.3 s <45 s). No unauthorized contact before handover; measurement source Newton per-contact in all runs (0 read errors).

| Seed | Env | Obs | Handover valid | Status / terminal reason | A/B/C | Parking | Fwd m | Final lat m | Max\|lat\| m | Final crate (x,y,yaw) | Target err m | Time hand / manip s | Settle s | Min obstacle/wall clr m | Total path m | Work J | Safety |
|---:|---|---:|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---|
| 300 | empty | 0 | T | FAILED_TIMEOUT (manip time) | T/F/F | F | 1.537 | 0.268 | 0.395 | (1.537,0.268,0.975) | 1.487 | 30.30 / 60.54 | 0 | 5.232 | 16.72 | 1465.8 | 0 |
| 301 | empty | 0 | T | FAILED_TIMEOUT (manip time) | T/F/F | F | 2.043 | 0.381 | 0.382 | (-0.381,2.043,2.326) | 1.030 | 26.18 / 62.52 | 0 | 7.172 | 15.14 | 1334.8 | 0 |
| 302 | empty | 0 | T | SUCCEEDED parking_verified | T/T/T | T | 2.780 | -0.104 | 0.165 | (0.220,0.104,-3.035) | 0.243 | 12.94 / 36.80 | 2.02 | 4.181 | 6.85 | 561.5 | 0 |
| 303 | empty | 0 | T | FAILED_TIMEOUT (manip time) | T/F/F | F | 1.841 | 0.395 | 0.395 | (0.395,-1.841,-0.800) | 1.224 | 25.38 / 60.52 | 0 | 5.345 | 15.72 | 1358.7 | 0 |
| 304 | empty | 0 | T | FAILED_TIMEOUT (manip time) | T/F/F | F | 2.729 | -0.100 | 0.319 | (2.815,1.778,1.123) | 0.289 | 17.62 / 60.52 | 0 | 6.234 | 12.57 | 1110.7 | 0 |
| 305 | obs3 | 3 | T | SUCCEEDED parking_verified | T/T/T | T | 2.784 | -0.185 | 0.221 | (2.784,-0.185,0.105) | 0.284 | 22.16 / 36.08 | 2.02 | 0.530 | 10.21 | 719.3 | 0 |
| 306 | obs4 | 4 | T | FAILED_TIMEOUT (manip time) | T/F/F | F | 2.057 | 0.381 | 0.393 | (-0.381,2.057,2.274) | 1.017 | 22.30 / 62.52 | 0 | 0.529 | 14.69 | 1287.3 | 0 |
| 307 | obs5 | 5 | T | SUCCEEDED parking_verified | T/T/T | T | 2.775 | 0.171 | 0.179 | (-2.775,-0.171,1.518) | 0.283 | 19.46 / 37.06 | 2.02 | 0.517 | 9.61 | 684.2 | 0 |
| 308 | obs3 | 3 | T | FAILED_TIMEOUT (manip time) | T/F/F | F | 2.472 | 0.157 | 0.245 | (0.128,2.465,-0.357) | 0.550 | 17.08 / 62.26 | 0 | 0.511 | 13.00 | 1149.6 | 0 |
| 309 | obs5 | 5 | T | FAILED_NO_PROGRESS (parking_containment_lost) | T/T/F | F | 2.867 | 0.081 | 0.081 | (1.963,-1.848,-0.781) | 0.156 | 20.06 / 37.14 | 0 (post inside 0.54 s) | 0.470 | 9.14 | 641.8 | 0 |

Final integrated aggregates:

| Set | n | Valid handover | Controlled push (Level B) | Independent verified parking (Level C) | Level A | Corridor ≤0.25 m | Safety violations | Mean max\|lat\| m | Mean target err m | Mean work J |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Empty | 5 | 5/5 | 1/5 | 1/5 (0.20, Wilson 0.036–0.624) | 5/5 | 1/5 | 0 | 0.331 | 0.855 | 1166.3 |
| Obstacles | 5 | 5/5 | 3/5 | 2/5 (0.40, Wilson 0.118–0.769) | 5/5 | 4/5 | 0 | 0.224 | 0.458 | 896.5 |
| **Overall** | **10** | **10/10 (1.00, 0.722–1.000)** | **4/10 (0.40, 0.168–0.687)** | **3/10 (0.30, 0.108–0.603)** | **10/10** | **5/10** | **0** | **0.278** | **0.656** | **1031.4** |

Parking successes (seeds 302, 305, 307): forward 2.775–2.784 m, max |lateral| 0.165–0.221 m, final crate speed ~3–4e-6 m/s, angular ~0–1e-10 rad/s, continuous verified settled-inside run 2.02 s (post-stop interval 2.14–2.22 s, all post-stop samples inside, robot disengaged ≥0.50 m separation/no contact, upright); manipulation times 36.1–37.1 s, pushing times 33.9–34.8 s; obstacle successes 305/307 confirm detour navigation + pushing integration in clutter. `seed309` reached C's internal target criterion (fwd 2.867 m, |lat| 0.081 m, B true) but the exact rotated footprint failed containment during post-stop verification (only 0.54 s inside before containment loss), so F2 correctly classified it as failed parking — demonstrating that internal C `target_reached` is not trusted.

**Feasibility decision (`F2_feasibility_gate_not_met`):**
- Navigation-only ≥9/10: **met (10/10)**, zero safety violations: **met**.
- Integrated valid handover ≥9/10: **met (10/10)**.
- Integrated verified parking ≥6/10 overall: **NOT met (3/10)**.
- ≥2/5 obstacle-case parking: **met (2/5)**.
- Zero safety/unauthorized-contact violations: **met (0/10 finals; 0 across all 60 recorded F2 episodes)**.
- Preliminary demonstration only; not qualified for SFT teacher dataset generation or Sokoban.

## 5. Failure attribution, safety and terminal handover

- **Navigation failures:** none on held-out final (10/10). All navigation-stage failures in the record are preserved development attempts (`dev_nav/seed200`, `seed202_attempt2`) and diagnosed to approach-point turning + zero-command creep drift; fixed by an approach runway and final cross-track alignment, validated before final. No silent discard.
- **Integrated failure mechanism:** 7/10 failures are inherited F1.1 C manipulation limitations, not navigation/handover or environment faults: seeds 300, 301, 303, 306, 308 ended `FAILED_TIMEOUT` at 60 s manipulation with lateral drift exceeding the 0.25 m corridor (max |lat| 0.245–0.395 m; seed308 ended at 2.472 m forward / 0.245 max lateral but target error 0.55 m, not contained before timeout; seed304 reached 2.729 m forward but max lateral 0.319 m and target error 0.289 m; seed300/301/303/306 drifted to 0.38–0.40 m). Seed 309 was `FAILED_NO_PROGRESS (parking_containment_lost)` as described above. No seed failed due to navigation, handover precondition, obstacle collision or wall contact.
- **Safety:** 0 falls, 0 crate tips, 0 climbs, 0 wall contacts, 0 obstacle contacts, 0 unauthorized crate contacts across final navigation/integrated and across all 60 completed F2 episodes (including dev/tuning attempts). Robot/crate tilts remained below F1 thresholds; min obstacle/wall clearance during final pushing ≥0.470 m (above the 0.38 m nominal envelope).
- **Bounded safe terminal handover:** non-safety timeouts triggered bounded reverse disengage (−0.30 m/s burst ≤0.8 s then −0.20 m/s hold, ≤2.5 s) and explicit episode termination; full episode sim time max 90.84 s <120 s. In 2/10 timeout failures (seeds 301 and 306), contact was still present when the bounded disengage limit expired: `unsafe_terminal_handover=true` was recorded explicitly (no hidden success, no safety threshold violation). All 3 successful parking episodes were upright, stationary-inside, physically disengaged, and terminated with safe park-hold ownership. For future training, these flagged non-disengaged terminal failures should be treated as unrecoverable failures unless disengagement time is extended in a separate validated candidate.
- **Infrastructure faults/incomplete sets:** 0 unexpected simulator terminations/truncations; 20/20 final episodes complete; no failing seed excluded; all historical superseded tuning attempts preserved.

## 6. Videos, telemetry, plots and artifacts

- **Videos (`output/F2/videos/`):** **27/27 verified `all_ok=true`**, H.264 yuv420p, 1280×720, 30 fps, decode-verified, expected frame count equals provenance, strictly chronological sim timestamps, checkpoint SHA-256 verified. Includes all **10 final integrated fixed-view videos** (successes and failures), plus chase views for representative seeds 300 and 305, all **10 final navigation-only fixed-view videos** (5 empty + 5 detour-obstacle successes), 1 preserved failed development navigation video (`dev_nav/seed200`) and its successful rerun (`seed200_attempt2`), and 3 development integrated fixed videos. Manifest and verification in `output/F2/videos/manifest.json`, `video_verification.json`. Recorded synchronously from the evaluated executions (no reruns presented as the same execution, no fabricated/sped-up footage).
- **Telemetry (`episodes/**/telemetry.npz`):** 50 Hz arrays including sim time, pre-action robot/crate pose/velocity, post-action pose/velocity, actor-consumed command (obs-embedded) and requested override, high-level and inner state IDs/names, selected face/active crate ID, padded planner waypoints, measured Newton per-contact force/torque/points/offset, obstacle contact forces, unauthorized-contact flags, safety events, mechanical work; `episode.json`/`config.json` contain scenario, provenance, hashes and outcome.
- **Plots (`output/F2/plots/`):** per-episode path/obstacle/target footprint, task-frame forward/lateral, state timeline, crate speed and clearances, plus `summary_final_outcomes.png`.
- **Configs/tests/best:** `output/F2/configs/` (frozen protocol copy + sha256, `frozen_hashes.json`, candidate/nav configs, `scenarios.json`, `hashes.json`), `output/F2/tests/test_results.json|txt`, `output/F2/best/selected_candidate.json`, config/source snapshots and hashes with `acceptance_status = F2_feasibility_gate_not_met`. `output/F2/results.csv` and `results.json` include all 60 episode records and all aggregates/gate checks. CLI/state/logs in `output/F2/README.md`, `state.json`, `resource_ledger.jsonl`, `EXPERIMENT_LOG.md`, `PROGRESS.md`.

## 7. Resource use

- **GPU:** 0.514509 GPU-hours conservatively charged as full process wall time across 24 ledger entries (smoke, dev, paired candidate runs, final evaluation, video rendering; cap 2.0 h; **1.4855 h unused**, >30 min reserved and untouched). No training GPU time. Wall target 4 h; session recorded from first F2 state to final at ~35 min of campaign execution (plus code/CPU work).
- **Paid API note:** Simulator code makes no paid API calls and no VC API calls. OpenCode agent inference is the only expected paid provider use; this harness cannot observe or enforce remaining $10 provider spend, so unused provider credit is **not assumed or verified** here. No credentials/providers were changed.

## 8. Stop condition and recommendation

F2 stops after this feasibility evaluation. Deepest stage reached: full continuous physical navigation → measured handover → incremental manipulation → independent parking verification, with **10/10 navigation success, 10/10 valid handover, 4/10 controlled pushes, 3/10 independently verified parking, 0 safety violations**. The primary parking gate (≥6/10) was **not met**, and F2 is **not qualified** as a teacher dataset generator. The bottleneck is the frozen F1.1 C manipulation skill's lateral-drift/re-staging behavior under continuous starts and varied directions, not the navigation planner, handover interface, obstacle clearance or physics integration.

**Recommendation:** **First improve the current manipulation skill** (a validated bounded lateral-recovery/re-staging maneuver that actually parks drifted cases, with recovery success evidence) before proceeding to a more demanding single-crate scenario requiring a change of pushing direction or multi-crate Sokoban; the navigation/handover stack is already at 10/10 with zero safety violations and can be reused once manipulation parking exceeds the frozen F2 gate.

**Stop summary:** deepest stage = full F2 integration; navigation-only 10/10, integrated parking 3/10 (obstacle 2/5), safety violations 0; GPU 0.5145/2.0 h, wall campaign ~35 min; stop reason = pre-frozen F2 feasibility gate not met (parking <6/10); report `output/F2/REPORT.md`; videos `output/F2/videos/`; resume/status command `python scripts/f2_campaign.py status` (all stages complete; no pending episodes).
