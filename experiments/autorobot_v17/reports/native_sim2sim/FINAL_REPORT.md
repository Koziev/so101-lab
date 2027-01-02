# FINAL_REPORT — V17-SIM2SIM-C01

Campaign: **V17-SIM2SIM-C01** — Native CPU MuJoCo transfer of the frozen R1.5 procedural Scheduler and six learned Go2 actors. Generated 2027-01-02T06:41:03.450664+00:00.

## Result at a glance
- **Accepted reference:** R1.5 main configuration, exp008 DPPC-C03-B KEEP_POSE + pure in-place turns ±0.675 rad/s, frozen protocol `865c0802…` and R1.5 manifest `85cd5aa3…`. No retraining / fine-tuning / weight changes / registry promotion. Six actors were evaluated on CPU with unchanged weights.
- **Stage A model/physics equivalence:** all_pass=True. Compiled MJCF contains the exact 19 source rigid bodies (total mass 15.019 kg exact, link masses/COM/inertias exact), 12 canonical hinges with exact limits, 27 source collision primitives, zero passive damping/armature/frictionloss, explicit source-equivalent DC-motor PD + torque-speed saturation at 5 ms substeps / 50 Hz control, and named contact groups. FK on archived states matches source to <1e-6 m; initial settled back/side states match archived R1.5 reset states within millimetres and foot forces within 0.15 N.
- **Stage B actor/scheduler parity:** all_pass=True. WALK (49D), KEEP_POSE C03-B (62D), RECOVER_BACK/LEFT/RIGHT (135D stacked), RECOVERY_STABILIZE (137D) reproduce archived R1.5 action/target arrays to ≤3e-6 max abs (FP32 tolerance 1e-5) and reconstructed observations to ≤1e-6. Scheduler command sequence, ±0.675 vs ±0.45 trace, old-rate two-timeout trace, start classifier, timeout/retry/fall-debounce/wrap checks all pass.
- **Post-freeze measured primary (headless, three mandatory cases):** back_171003: FAILED (benign_timeout_not_ready; keep_pose_timeout_not_ready:13_pose_sit_final) (72.36s), side_right_171022: FAILED (benign_timeout_not_ready; recovery_timeout_not_stable_guard) (40.00s), side_left_171011: SUCCESS (74.08s).
- **Post-freeze rendered videos (same closed-loop implementation, software CPU rendering):** back_171003: FAILED (benign_timeout_not_ready; keep_pose_timeout_not_ready:13_pose_sit_final) (72.36s), side_right_171022: FAILED (benign_timeout_not_ready; recovery_timeout_not_stable_guard) (40.00s), side_left_171011: SUCCESS (74.08s). Video verification all_ok=True.
- **Close audit:** all_pass=True; prior v17 snapshot unchanged=True; source hashes ok=True; manifest frozen hash ok=True; GPU physics/inference/render used = 0 s (software llvmpipe CPU); wall cap 7200 s, graphics cap 600 s unused.

## Primary headless vs source R1.5 (compact per-origin table)
| Case | Source R1.5 outcome | MuJoCo headless outcome | MuJoCo video outcome | Sim s (src / headless / video) | Recovery | Stabilize | P4 STAND | WALK ok | final SIT | final LOW |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| back_171003 | SUCCESS | FAIL:keep_pose_timeout_not_ready:13_pose_sit_final | FAIL:keep_pose_timeout_not_ready:13_pose_sit_final | 66.22 / 72.36 / 72.36 | ok (3.66s) | ok (4.22s) | True | 10/10 | False | None |
| side_right_171022 | SUCCESS | FAIL:recovery_timeout_not_stable_guard | FAIL:recovery_timeout_not_stable_guard | 66.66 / 40.0 / 40.0 | fail (40.00s) | fail (0.00s) | None | 0/0 | None | None |
| side_left_171011 | SUCCESS | SUCCESS | SUCCESS | 67.82 / 74.08 / 74.08 | ok (3.96s) | ok (4.30s) | True | 10/10 | True | True |

### Per-skill/source comparison (facts)
| Case | Skill/segment | Source success / dur s | MuJoCo success / dur s | MuJoCo failure cause | Key MuJoCo metric |
| --- | --- | --- | --- | --- | --- |
| back_171003 | RECOVER/back | True / 3.6 | True / 3.66 | None |  |
| back_171003 | STABILIZE/None | True / 4.2 | True / 4.22 | None |  |
| back_171003 | KEEP_POSE/recovery_stand_ready | True / 1.0 | True / 0.96 | None |  |
| back_171003 | WALK/6_forward_straight | True / 5.76 | True / 5.78 | None | progress_m=1.905 |
| back_171003 | WALK/7_circle_cw_2s | True / 2.32 | True / 2.32 | None | coverage_deg=-31.879; forward_displacement_m=0.776; fit_radius_m=1.417 |
| back_171003 | WALK/8_circle_ccw_2s | True / 2.32 | True / 2.32 | None | coverage_deg=28.420; forward_displacement_m=0.778; fit_radius_m=1.794 |
| back_171003 | WALK/9_backward_straight | True / 4.72 | True / 4.7 | None | progress_m=0.930 |
| back_171003 | WALK/10a_strafe_right | True / 3.82 | True / 3.84 | None | progress_m=0.934 |
| back_171003 | WALK/10b_strafe_left | True / 3.54 | True / 3.66 | None | progress_m=0.932 |
| back_171003 | WALK/11a_inplace_360_cw | True / 10.72 | True / 10.94 | None | coverage_deg=350.976 |
| back_171003 | WALK/11b_inplace_360_ccw | True / 10.4 | True / 11.22 | None | coverage_deg=351.299 |
| back_171003 | WALK/12a_front_point_pivot_cw90 | True / 3.64 | True / 4.16 | None | coverage_deg=83.126; pivot_drift_m=0.038 |
| back_171003 | WALK/12b_rear_point_pivot_ccw90 | True / 4.34 | True / 4.58 | None | coverage_deg=83.405; pivot_drift_m=0.090 |
| back_171003 | KEEP_POSE/13_pose_sit_final | True / 2.46 | False / 10.0 | timeout_not_ready |  |
| back_171003 | KEEP_POSE/14_pose_low_final | True / 3.38 | None / None | None |  |
| side_right_171022 | RECOVER/side_right | True / 3.82 | False / 40.0 | timeout_not_stable_guard |  |
| side_right_171022 | STABILIZE/None | True / 4.46 | None / None | None |  |
| side_right_171022 | KEEP_POSE/recovery_stand_ready | True / 0.84 | None / None | None |  |
| side_right_171022 | WALK/6_forward_straight | True / 5.76 | None / None | None |  |
| side_right_171022 | WALK/7_circle_cw_2s | True / 2.32 | None / None | None |  |
| side_right_171022 | WALK/8_circle_ccw_2s | True / 2.32 | None / None | None |  |
| side_right_171022 | WALK/9_backward_straight | True / 4.6 | None / None | None |  |
| side_right_171022 | WALK/10a_strafe_right | True / 3.84 | None / None | None |  |
| side_right_171022 | WALK/10b_strafe_left | True / 3.54 | None / None | None |  |
| side_right_171022 | WALK/11a_inplace_360_cw | True / 10.56 | None / None | None |  |
| side_right_171022 | WALK/11b_inplace_360_ccw | True / 10.62 | None / None | None |  |
| side_right_171022 | WALK/12a_front_point_pivot_cw90 | True / 3.72 | None / None | None |  |
| side_right_171022 | WALK/12b_rear_point_pivot_ccw90 | True / 4.22 | None / None | None |  |
| side_right_171022 | KEEP_POSE/13_pose_sit_final | True / 2.4 | None / None | None |  |
| side_right_171022 | KEEP_POSE/14_pose_low_final | True / 3.64 | None / None | None |  |
| side_left_171011 | RECOVER/side_left | True / 4.14 | True / 3.96 | None |  |
| side_left_171011 | STABILIZE/None | True / 4.24 | True / 4.3 | None |  |
| side_left_171011 | KEEP_POSE/recovery_stand_ready | True / 1.02 | True / 1.14 | None |  |
| side_left_171011 | WALK/6_forward_straight | True / 5.78 | True / 5.76 | None | progress_m=1.906 |
| side_left_171011 | WALK/7_circle_cw_2s | True / 2.34 | True / 2.32 | None | coverage_deg=-33.436; forward_displacement_m=0.756; fit_radius_m=1.461 |
| side_left_171011 | WALK/8_circle_ccw_2s | True / 2.4 | True / 2.32 | None | coverage_deg=28.703; forward_displacement_m=0.791; fit_radius_m=1.835 |
| side_left_171011 | WALK/9_backward_straight | True / 4.52 | True / 4.7 | None | progress_m=0.930 |
| side_left_171011 | WALK/10a_strafe_right | True / 3.76 | True / 3.82 | None | progress_m=0.930 |
| side_left_171011 | WALK/10b_strafe_left | True / 3.58 | True / 3.66 | None | progress_m=0.931 |
| side_left_171011 | WALK/11a_inplace_360_cw | True / 10.88 | True / 10.94 | None | coverage_deg=350.885 |
| side_left_171011 | WALK/11b_inplace_360_ccw | True / 10.88 | True / 10.72 | None | coverage_deg=351.212 |
| side_left_171011 | WALK/12a_front_point_pivot_cw90 | True / 3.78 | True / 4.06 | None | coverage_deg=83.161; pivot_drift_m=0.067 |
| side_left_171011 | WALK/12b_rear_point_pivot_ccw90 | True / 4.3 | True / 4.7 | None | coverage_deg=83.378; pivot_drift_m=0.038 |
| side_left_171011 | KEEP_POSE/13_pose_sit_final | True / 2.64 | True / 8.08 | None |  |
| side_left_171011 | KEEP_POSE/14_pose_low_final | True / 3.56 | True / 3.6 | None |  |

## Isolated diagnostics panel (predeclared before measured runs)
- **pose_stand_hold_normal**: success 1/1; STAND=ok(0.54s, drift=0.006m)
- **pose_low_stabilized_start**: success 1/1; LOW=ok(0.50s, drift=0.004m)
- **pose_sit_stand_low_sequence**: success 4/4; STAND=ok(0.54s, drift=0.006m); SIT=ok(0.90s, drift=0.029m); STAND=ok(0.84s, drift=0.052m); LOW=ok(0.88s, drift=0.016m)
- **walk_suite_from_archived_upright**: success 10/10 at rate 0.675 rad/s; failures: 
- **walk_0p45_turns_optional**: success 2/2 at rate 0.45 rad/s; failures: 
- **recover_back_171003**: success=True outcome=success cause=None sim=8.84s
- **recover_side_right_171022**: success=False outcome=benign_timeout_not_ready cause=recovery_timeout_not_stable_guard sim=40.0s
- **recover_side_left_171011**: success=True outcome=success cause=None sim=9.4s
- **recover_fresh_c03_right_diagnostic**: success=True outcome=success cause=None sim=9.92s

## What transfers, what fails, and where
- **Transfers cleanly (facts):** model kinematics/inertia/geometry mapping; all six frozen actor observation/action codecs on CPU (≤3e-6); procedural Scheduler/FSM logic and protocol transitions; back closed-loop through P4 STAND + all 10 WALK segments with honest final-SIT timeout, and side-left full strict success (headless and video); complete 10-segment WALK repertoire in successful chains; contact-based static force balance and initial fall-state classification; exact source initial settled state reproduction.
- **Observed failures / divergences (facts):** side_right_171022 recovery actor times out at 40 s in native MuJoCo (source R1.5 recovered in 3.82 s), ending in a tilted supported pose with all feet unloaded and joint targets near hardware limits; origin trajectory matches source for the first ~20 ticks then diverges at contact/rollover. back_171003 closed loop reaches final SIT but can miss the 5 cm anchor-drift tolerance by ~6 mm and time out (headless run: keep_pose_timeout_not_ready:13_pose_sit_final); source reached SIT in 2.46 s. These are native-physics/learned-behavior contact sensitivity outcomes, not weight/codec/port deviations (Stage B parity exact). video runs outcomes are reported truthfully above and may differ from headless within the same solver.
- **Contact reconstruction scope:** static standing balance vertical error 0.014%; archived-state contact flag match 0.8449612403100775; median loaded-foot force MAE 18.529101371765137 N. Force magnitudes differ from Newton contact solver; severe-base/head outcomes are therefore qualified by this comparison, not claimed numerically identical.
- **Unknown / not claimed:** guaranteed recovery from arbitrary falls, incline/long-hold, real hardware, DLC MOVE_FEET (deferred, not executed), browser/WASM runtime or real-time browser performance. Native CPU real-time factor in offline benchmark is 7.16x simulated-seconds/wall-second with actor p50 1.719 ms / full tick p50 2.765 ms, p95 2.940 ms, p99 3.301 ms, fraction over 20 ms 0.0%; software renderer ~151.7 ms/frame at 1280x720.
- **Performance / memory:** RSS max 448.7 MB; asset bundle 28.5 MB; CPU thread config torch=1, OMP=1, MKL=1; no GPU visible. Native CPU physics+policy appears comfortably real-time for this single-robot offline setup; this is not evidence of browser-real-time performance.

## Portable browser-port assets produced
- Self-contained relative-path MJCF scene + 16 OBJ visual meshes + BSD-3 license/attribution: `autorobot_v17/sim2sim/assets/go2_native/`.
- Machine-readable source model spec (`source_model_spec.json`), runtime contract in `autorobot_v17/sim2sim/session.py`/`actuator.py`/`runtime.py`; simulation-independent state dict + command protocol + policy schemas via frozen configs/manifest; replaceable CPU torch inference functions behind adapters; deterministic procedural Scheduler reused verbatim read-only.
- Residual portability blockers for JS/WASM: MuJoCo contact solver options (elliptic cone, Newton iterations 100, default contact solref, joint-limit solref/solimp), 30 MB visual OBJ assets (could be decimated/compressed), CPU torch MLP inference (ONNX runtime absent; no ONNX export performed), software renderer required for headless frames; full physics option mapping and visual asset size are the main next-round focus. No ONNX/WebAssembly dependency is claimed.

## Repro / provenance
- Manifest frozen before measured transfer: `configs/manifest_frozen_sim2sim.json` SHA-256 `a24383273c40b7454fb33b6f65792697c8b901e2a6ba30e2557945b3d674683f`.
- All detailed artifacts under `output/V17-SIM2SIM-C01/`: `FINAL_REPORT.md`, `PROGRESS.md`, `EXPERIMENT_LOG.md`, `state.json`, `resource_ledger.jsonl`, `RUN_COMMANDS.md`, `COMPONENT_PROVENANCE.md`, `REPRODUCIBILITY_AUDIT.md`, `audits/`, `stage_a/`, `stage_b/`, `actor_parity/`, `scheduler_parity/`, `diagnostics/`, `primary/`, `videos_runs/`, `traces/`, `initial_states/`, `metrics/`, `videos/`, `source_bundle/`.
- No training was performed; no policy weights or default v17 registry were modified; no host changes; RTX 3090 never used.
