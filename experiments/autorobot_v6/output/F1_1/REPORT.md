# AutoRobot v6 — F1.1 Active Crate Stabilization Report

**Date:** 2026-12-22  
**Scope:** F1.1 procedural closed-loop single-crate pushing/parking with the frozen Go2 policy; inference only (no training/fine-tuning, no joint overrides, no artificial forces, no crate teleportation, no F2/navigation/multi-crate/SFT/RL).  
**Frozen policy:** `imported/exp006/policy.pt`, SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1` (verified in every episode).  
**Selected controller:** **C — incremental short-push controller with closed-loop measured contact-offset regulation.**  
**Primary outcome:** **Negative on the pre-frozen feasibility target** (≥9/10 final Level B within 60 s, zero safety violations). Final C achieved **7/10 Level B**, **6/10 Level C**, **0 safety violations**; final A reference achieved **0/10 Level B**, **2/10 Level C**, **0 safety violations**. Selected controller acceptance status: **`not_qualified_primary_target_not_met`**.

## 1. Executive summary

- F1.1 replaced F1's continuous minimum-feedback push with a procedural incremental controller (C) that uses simulator ground truth and **measured Newton contact points/forces** to regulate the crate rear-face contact offset, push in short 0.30 m increments, disengage safely, settle/measure, and correct the contact point on the next push.
- On the frozen 10-seed development set (20–29), C achieved **7/10 Level B** and **7/10 Level C**, with **0 falls/wall contacts/tips/climbs**, versus A (unchanged revised F1 controller, horizon only extended to 60 s): **1/10 Level B, 3/10 Level C**, 0 safety violations; and B (continuous adaptive contact-point): **0/10 Level B**, **1/10 Level C**, **1 fall (safety violation)**. C was frozen as the selected candidate before touching final seeds.
- On the frozen final set (100–109), C achieved **7/10 Level B** (seeds 100, 101, 102, 103, 104, 106, 108; Wilson 95% CI for rate **0.397–0.892**) and **6/10 Level C** (100, 101, 102, 104, 106, 108; Wilson 95% CI **0.313–0.832**), with **0 safety violations**. Final A achieved **0/10 Level B** and **2/10 Level C** (0 safety violations). Ten episodes are a feasibility test, not proof of broad robustness.
- **The primary 9/10 final Level B threshold was not met.** Three final C failures (seeds 105, 107, 109) all ended at ~1.87–2.07 m forward with max lateral deviation ~0.37–0.38 m and timeout in APPROACH/REPOSITION recovery loops — the same failure mechanism observed on development seeds 23, 27, 29. A fourth final seed (103) met Level B (2.755 m, max lateral 0.115 m) but did not satisfy exact parking/footprint criteria.
- **Horizon effect is separated from controller effect.** C's Level B is **0/10 at 20 s** and **7/10 at 60 s**: the short-push/settle cycle needs ~30 s to reach Level B and ~31–41 s to stop/park. A reaches the target region in ~11 s but violates the 0.25 m lateral bound on every final seed (mean max lateral 0.606 m). Extending the horizon alone (A) does not fix directional control; C's control logic plus the 60 s allowance is required for its successes.
- **Parking is not claimed solved:** C parked/verified Level C in 6/10 final episodes (and 7/10 development episodes), but failed parking on the three lateral-drift failures and on seed 103 (footprint inside/stop criteria not satisfied). No retroactive threshold changes were made.
- Additional cumulative GPU process wall time including all diagnostics, probes, development, final evaluation and video rendering was **0.7392 GPU-h** (conservative wall-time accounting; cap 1.0 h; 0.2608 h unused). No training GPU time was used.
- All required artifacts are under `output/F1_1/`; 28/28 videos verified (`all_ok=true`). F1 artifacts/protocols were left intact. Work stopped for human review.

## 2. Environment, fidelity and measurement

- **Arena/physics:** reused F1 arena, 20×20 m floor, 1 m visual grid, four kinematic walls, 1 m blue parking cell at +3 m, crate footprint 0.5×0.5 m, primary crate mass 2.0 kg, height 0.6 m, μdynamic 0.6, μstatic 0.7, preserving F1's crate-priority friction implementation. Stock Unitree Go2 DC-motor PD actuators, 48-d observation ordering, 12-d JointPositionAction scale 0.25, physics dt 0.005 s / control 50 Hz unchanged. F1 Level A/B/C thresholds and definitions were copied verbatim into `configs/f11_protocol.json`; only max episode duration changed to 60 s and reporting snapshots added at 20 s/60 s.
- **Allowed robot motion:** all motion via the policy's body-frame velocity command through the existing command manager. F1.1 controllers use `(vx, 0, wz)` with `vy=0`, bounded forward/turn commands, and slow command slew. A velocity pass-through was enabled only for the diagnostic lateral probe; no evaluated controller used lateral/reverse locomotion except short safe reverse bursts for disengagement (bounded `-0.30` for ≤0.8 s and `-0.20` hold with slow slew).
- **F1.1 module additions (no F1 edits):** `f11_env_cfg.py` (subclass reusing F1 scene, adding contact-point tracking on the existing robot-crate sensor, extended Newton per-contact `force` attribute, chase/overhead cameras), `f11_telemetry.py`, `f11_runner.py`, `f11_control.py`, `f11_common.py`.
- **Measured contact wrench/points:** validated Newton extended per-contact force (`contacts.force` = force/torque on body0 by body1) and contact shape indices. Per control step, robot-crate contacts were isolated by shape labels; crate force = `+force` if crate is body0 else `-force`; crate-local contact point from `rigid_contact_point0/1` transformed to world; resultant wrench about crate COM `tau = sum (p_i - c) x F_i`; signed effective lateral offset = crate-local y of force-weighted contact point; also recorded wrench-derived `-tau_z/F_x` where `|F_x|>1 N`. Sensor shape-pair points/forces are an available fallback. **All dev/final episodes used `newton_per_contact`; 0 contact-read errors.** Pose-based contact geometry proxies were stored separately and never mixed with measurements.
- **Protocol/candidate hashes:** protocol `configs/f11_protocol.json` SHA-256 `63eea7de901ee66120fe37fcc31c82d597d468f972fed6a8faba9efd588abed4`; selected C config `configs/f11_controller_C.json` SHA-256 `3ba946623a21b4f4556efad566fd8a601d4cf92cb8f4d85d2c4ee824ec1f92d1`; selected record `output/F1_1/best/selected_controller.json` SHA-256 updated at freeze/acceptance (`state.json::selection`). Source hashes are in every episode's provenance and `best/`.

## 3. Diagnostics and capability checks

### 3.1 Existing F1 telemetry diagnosis (`diagnostics/f1_telemetry_diagnosis.json`, plot `plots/diagnostic_f1_telemetry.png`)
- 62 F1 episodes with contact were analyzed (replication subset n=20).
- First-contact lateral offset proxy vs crate yaw change over the next 0.5 s: **r = -0.637 (all), r = -0.690 (replication)** — confirming the expected sign `tau_z=(r x F)_z` (positive contact offset at rear face produces negative/clockwise yaw torque).
- First-contact offset proxy vs episode max lateral: **r = 0.066 (replication), r = 0.16 (all)**; yaw rate at contact vs max lateral: r ≈ 0.06 (replication). Median/max offsets are small relative to lateral failures.
- Contact is highly intermittent: replication mean **99.4 contact-loss gaps** and only 160 contact control steps per 20 s episode. Foot contact patterns at first contact were mostly diagonal/two-to-three foot support; no single gait phase explained failure.
- **Interpretation:** off-center contact is a real, measurable driver of yaw, but not the sole cause of lateral failure. Varying front-limb contact bias, contact intermittency/impact impulses, and the coupling of yaw to translation direction are also significant. Treating the reviewer hypothesis as proven would have been wrong.

### 3.2 Free-space capability probes (`diagnostics/probes/probe_summary.json`, `probes_extra/`, `probes_stop/`; plot `diagnostic_free_space_probes.png`)
- Forward: commands 0.3/0.5/0.7 m/s produced steady vx ≈ 0.33/0.48/0.68 m/s; turning 0.4/0.8 rad/s produced ≈ 0.36–0.90 rad/s; stable tilt (~9–16°). Bound used: vx ≤ 0.3 m/s in F1.1 pushing, `max_omega=0.6 rad/s`.
- Lateral `vy=±0.3` produced no lateral displacement (ignored/unreliable) — not used.
- Reverse: `-0.2` produces only ~-0.011 m/s steady; `-0.4` causes a fall (tilt 93°); `-0.3` straight is safe alone but reverse+turn at 0.8 rad/s causes a fall; abrupt reverse-to-zero at speed destabilizes. A bounded short `-0.3` burst ramped slowly to a `-0.2` hold is safe and used only for disengagement/parking hold.
- Zero command is not standing still: robot creeps forward ~0.04–0.08 m/s. Any parking strategy relying on zero command immediately stopping the robot next to the crate is unreliable; F1.1 parking holds `-0.2` reverse after stopping active pushing (crate settles and remains inside).

### 3.3 Controlled contact-offset diagnostic (`diagnostics/contact_offset/offset_summary.json`, 6 trials)
- Open-loop 0.5 m/s for 4 s with robot lateral offsets -0.10/0/+0.10 m, twice each.
- Commanded +0.10 shifted mean measured contact offset to +0.024/+0.033 m and reversed early yaw response to -0.019 rad (vs +0.231 rad centered); -0.10 gave positive yaw response (+0.179 rad). The torque/offset sign relation is verified, but limb-bias varies (centered runs first contacted at y≈-0.08 to -0.18 m with large force 197 N), so open-loop robot centering does not guarantee centered contact. This motivated closed-loop regulation on **measured** contact offset.

## 4. Controllers and equations

- **A (reference):** unchanged best revised F1 feedback controller (`f1_control.StraightLinePushingController` with `f1_protocol_rep_iteration2.json` parameters), only `max_duration` extended from 20 s to 60 s.
- **B (adaptive contact-point, continuous):** approaches/stages behind the crate and pushes continuously while updating a target robot lateral offset in the crate frame from measured contact offset:
  - desired crate yaw `theta_des = clip(-(k_line * e_lat + k_line_d * v_lat), ±0.35)`, `e_yaw = theta_des - yaw_crate`;
  - desired measured contact offset `r_des = clip(-(0.25 tan e_yaw + k_yaw e_yaw + k_omega ω), ±0.14)` (the `0.25 tan e_yaw` term accounts for the line of action through COM when pushing along a non-normal direction; set to 0 in the final crate-normal C variant);
  - closed-loop offset update using measured contact offset `m` and robot lateral pose `rel_y`: bias estimate `b ← b + α(m - rel_y)`, target robot offset `u_target = r_des - b` (or `r_des - (m - rel_y)` when in contact), slew-limited to `u_cmd`; heading `yaw_crate + clip(k_ct (u_cmd - rel_y), ±ct_limit)`; breaks to recovery if lateral >0.20 m, |yaw drift| >0.55 rad, passing the crate, or stall. B was useful for testing the measurement loop but was not selected (0/10 Level B dev, 1 fall).
- **C (selected, incremental):** finite state machine `APPROACH → ALIGN → SHORT_PUSH → DISENGAGE_BACK → SETTLE_AND_MEASURE → REPOSITION / APPROACH → … → PARK / FAIL`.
  - `e_lat = y_crate - y_target`, `theta_des = clip(-(k_line e_lat + k_line_d v_lat), ±0.35)` with `k_line=0.8, k_line_d=0.30`.
  - Crate-normal pushing: robot heading `φ = yaw_crate + clip(k_ct (u_cmd - rel_y), ±0.30)` (`k_ct=1.0`), so its body axis stays close to the crate face normal; lateral contact-point change comes from small heading offset and measured-offset closed loop.
  - Desired measured contact offset `r_des = clip(-k_yaw (theta_des - yaw_crate) - k_omega ω, ±0.15)` (`k_yaw=0.60, k_omega=0.14`); filtered measured offset `m_f` (EMA τ=0.18 s).
  - If in contact: `bias_inst = m_f - rel_y`, `bias_est ← bias_est + 0.10(bias_inst - bias_est)`, `u_target = r_des - bias_inst`; else `u_target = r_des - bias_est`. `u_cmd` slews toward `u_target` at ≤0.006 m/step, clipped ±0.20 m (keeps robot on the rear face away from corners).
  - Push is ended after **0.30 m** crate forward progress (or 2.0 s, 0.25 rad yaw change during the push, robot passing rear-face plane, hard lateral guard, or stall/no-progress). Disengage: slow-slewed reverse `-0.30` burst ≤0.8 s (or 0.09 m backoff), then `-0.20` hold during 0.50 s settle/measure; no abrupt reverse-to-zero step. Reposition via forward-only arcs to staging point `crate + R_crate[-(0.25+0.50), u_cmd]`; if already behind the crate within staging tolerance, align directly. Park when crate footprint inside cell or center within 0.16 m with |lat|≤0.22 in corridor; PARK holds gentle `-0.20` reverse so robot never bumps the parked crate during the settle window. `max_cycles=18`, max 3 ineffective pushes → FAIL to prevent indefinite retries.
  - Control command slew: `max_dvx_per_step=0.012` (0.6 m/s²), `max_dwz_per_step=0.20`, `wz` clipped to ±0.6 rad/s in evaluated controllers.
- **Rejected hypotheses/changes preserved under `episodes/tuning/`:** pushing along world heading with a rotated crate caused geometric yaw instability; steering aggressively to shift contact offset translated the crate laterally; aggressive reverse-to-zero transitions caused falls; permanent absolute-yaw break thresholds caused futile re-stage loops; relaxing the “already behind crate” precondition caused pushing from lateral offset and regressed dev performance; reducing offset gains caused drift/regression. Parameter perturbations v9b/v10/v11 are preserved and documented in `EXPERIMENT_LOG.md`.

## 5. Development comparison and frozen selection (seeds 20–29)

| Phase::Controller | n | A60 | B60 | C60 | B20 | C20 | Safety viol | Falls/Walls/Tips/Climb | Mean fwd m | Mean max lat m | Max max lat m | Mean target err m | Mean contact losses | Mean recoveries | Mean time to B s | Mean work J |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| dev::A | 10 | 10 | 1 | 3 | 1 | 0 | 0 | 0/0/0/0 | 2.950 | 0.581 | 0.677 | 0.190 | 299.4 | 3.6 | 10.9 | 856.1 |
| dev::B | 10 | 9 | 0 | 1 | 1 | 0 | 1 | 1/0/0/0 | 2.069 | 0.261 | 0.278 | 0.950 | 202.0 | 12.9 | 19.6 | 827.2 |
| dev::C | 10 | 10 | 7 | 7 | 0 | 0 | 0 | 0/0/0/0 | 2.510 | 0.211 | 0.389 | 0.519 | 249.3 | 21.9 | 30.3 | 530.2 |

- Dev C passes Level B on seeds **20, 21, 22, 24, 25, 26, 28** (and Level C on the same 7). Failures 23, 27, 29 all exceeded 0.30 m lateral and timed out in re-approach loops.
- Lexicographic selection applied before final: safety first → C (0 safety violations) and A (0) over B (1 fall); Level B rate → C 7/10 > A 1/10; C selected. Selection/config/source hashes were frozen in `best/selected_controller.json` and `state.json` (`final_frozen=true`) before final inspection. `best/selected_controller.json` was later annotated with final metrics/acceptance but its selection record remains the frozen one; the freeze hash was recorded in `state.json` before final.

## 6. Final paired evaluation (frozen seeds 100–109; A reference vs selected C)

| Seed | Ctrl | A60 | B60 | C60 | B20 | C20 | Reason | Fwd m | Max\|lat\| m | Final lat m | Target err m | Yaw exc rad | Contact losses | Recoveries | Time to B s | Settle run s | Work J | Safety viol |
|---:|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.977 | 0.636 | 0.180 | 0.182 | 1.139 | 307 | 3 | n/a | 0.28 | 793.8 | False |
| 100 | C | 1 | 1 | 1 | 0 | 0 | target_reached | 2.780 | 0.210 | 0.052 | 0.226 | 0.111 | 240 | 24 | 31.72 | 19.62 | 407.9 | False |
| 101 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.838 | 0.675 | 0.175 | 0.239 | 1.168 | 316 | 4 | n/a | 1.72 | 906.9 | False |
| 101 | C | 1 | 1 | 1 | 0 | 0 | target_reached | 2.780 | 0.154 | 0.042 | 0.224 | 0.075 | 278 | 24 | 30.02 | 20.94 | 374.8 | False |
| 102 | A | 1 | 0 | 1 | 0 | 0 | target_reached | 2.834 | 0.526 | 0.133 | 0.213 | 0.837 | 246 | 2 | 11.30 | 8.20 | 660.0 | False |
| 102 | C | 1 | 1 | 1 | 0 | 0 | target_reached | 2.773 | 0.077 | 0.077 | 0.240 | 0.066 | 284 | 21 | 29.08 | 21.68 | 396.2 | False |
| 103 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.994 | 0.561 | 0.180 | 0.180 | 0.988 | 299 | 3 | n/a | 0.28 | 789.2 | False |
| 103 | C | 1 | 1 | 0 | 0 | 0 | timeout | 2.755 | 0.115 | 0.115 | 0.271 | 0.156 | 345 | 27 | 30.06 | 0.00 | 761.9 | False |
| 104 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.992 | 0.607 | 0.195 | 0.195 | 0.981 | 286 | 3 | n/a | 0.28 | 809.5 | False |
| 104 | C | 1 | 1 | 1 | 0 | 0 | target_reached | 2.754 | 0.114 | -0.114 | 0.271 | 0.142 | 252 | 22 | 29.62 | 24.16 | 411.1 | False |
| 105 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.856 | 0.636 | 0.112 | 0.182 | 1.130 | 431 | 4 | n/a | 0.60 | 905.5 | False |
| 105 | C | 1 | 0 | 0 | 0 | 0 | timeout | 1.991 | 0.384 | 0.384 | 1.079 | 0.818 | 210 | 22 | n/a | 0.00 | 837.5 | False |
| 106 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.956 | 0.633 | 0.182 | 0.187 | 1.081 | 314 | 3 | n/a | 0.28 | 815.6 | False |
| 106 | C | 1 | 1 | 1 | 0 | 0 | target_reached | 2.766 | 0.153 | -0.147 | 0.277 | 0.160 | 252 | 22 | 30.46 | 23.26 | 441.2 | False |
| 107 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.843 | 0.672 | 0.038 | 0.162 | 1.123 | 240 | 4 | n/a | 1.96 | 897.8 | False |
| 107 | C | 1 | 0 | 0 | 0 | 0 | timeout | 1.871 | 0.380 | 0.380 | 1.192 | 0.799 | 204 | 22 | n/a | 0.00 | 842.0 | False |
| 108 | A | 1 | 0 | 0 | 0 | 0 | target_reached | 2.790 | 0.520 | 0.135 | 0.250 | 0.862 | 248 | 2 | n/a | 4.80 | 642.9 | False |
| 108 | C | 1 | 1 | 1 | 0 | 0 | target_reached | 2.775 | 0.082 | 0.021 | 0.225 | 0.085 | 274 | 21 | 29.44 | 21.34 | 396.8 | False |
| 109 | A | 1 | 0 | 1 | 0 | 0 | target_reached | 2.834 | 0.590 | 0.160 | 0.231 | 1.025 | 268 | 4 | n/a | 2.68 | 869.2 | False |
| 109 | C | 1 | 0 | 0 | 0 | 0 | timeout | 2.068 | 0.374 | 0.351 | 0.996 | 0.820 | 244 | 22 | n/a | 0.00 | 814.7 | False |

*(Full table including the unplanned extra final B episodes is in `results.csv` and `diagnostics/report_tables.md`.)*

- **Final C (selected):** n=10; Level A 10/10; **Level B 7/10** (Wilson 95% 0.397–0.892); **Level C 6/10** (Wilson 95% 0.313–0.832); Level B/C at 20 s prefix **0/10 / 0/10**; safety violations 0; falls/walls/tips/climbs 0/0/0/0; mean final forward 2.531 m; mean max lateral 0.205 m; worst max lateral 0.384 m; mean final target error 0.500 m; mean work 568.4 J; successes: mean forward 2.769 m, mean max lateral 0.130 m, mean time-to-Level-B 30.1 s, target footprint reached ~35.7–39.2 s, final post-stop stationary-inside run 19.6–24.2 s (active pushing stopped ~35.7–40.4 s, then gentle `-0.2` park hold through 60 s).
- **Final A (reference):** n=10; Level A 10/10; **Level B 0/10** (Wilson 95% 0.000–0.278); **Level C 2/10** (0.057–0.510); 20 s prefix 0/10 B, 0/10 C; safety violations 0; mean final forward 2.891 m; mean max lateral 0.606 m; worst 0.675 m; target region reached in ~11 s on most seeds, but lateral criterion fails on all.
- **Paired A→C:** Level B changed 0/10 → 7/10 (all 7 successes are discordant pairs: A fail / C pass; 3 both fail); Level C changed 2/10 → 6/10. Horizon alone (A at 60 s) gives 0/10 Level B; C at 20 s already gives 0/10 Level B, so C's final success is due to the controller **plus** the 60 s allowance required by its incremental cycle.
- **Extra unplanned final B episodes:** campaign default controller list also ran B on final seeds (no videos; not used for selection): Level A 8/10, Level B 0/10, Level C 0/10, 2 falls (safety violations on seeds 102, 105). Preserved transparently in `results.csv`/`results.json` and labelled `B_extra_unplanned`.
- **Binomial uncertainty / sample size:** with n=10, 7/10 has 95% Wilson CI 0.397–0.892; 6/10 0.313–0.832. Ten episodes are a feasibility test only and cannot establish broad robustness.

## 7. Safety, failure modes and parking

- **Safety:** zero falls, wall contacts, crate tipping or climbing in all development and final A/C episodes (also zero in all F1.1 C tuning after safety fixes). Robot tilt stayed below ~18° in C episodes; crate tilt below ~1.2°. The 7 falls recorded in `tuning` runs (all pre-selection experimental iterations) were diagnosed as reverse/stop-transition instability and fixed by bounded slow-slew reverse + hold; failed tuning runs remain preserved and are not counted as evaluation episodes.
- **C remaining failure mode (3/10 final, 3/10 dev):** during a short push/re-stage cycle the crate drifts laterally beyond the 0.25 m corridor (~0.37–0.38 m); the controller then spends remaining time in APPROACH/REPOSITION loops trying to move to an unreachable/re-centred staging point, never recovering within 60 s. This is a lateral-excursion/repositioning bottleneck rather than a fall/tipping problem. Seed 103 shows a second, narrower issue: Level B achieved (2.755 m, max lateral 0.115 m) but exact parking/footprint criteria not met before timeout/FAIL.
- **Parking:** Level C 6/10 final (7/10 dev). Successful parking episodes stopped active pushing near the cell, held gentle reverse to keep the robot off the crate, and maintained exact rotated footprint inside the 1 m cell continuously for the full post-stop window (stationary-inside run ~20 s; stricter than the 2 s requirement). Parking is **not** claimed solved because 4/10 final episodes failed (3 lateral failures + seed 103).
- **Bottleneck assessment:** contact observability is adequate (measured per-contact force/point telemetry available and used, zero read errors). Command controllability is the main limiting factor: forward/turning are reliable, lateral and reverse are not; zero command creeps; the robot cannot strafe to reposition its contact point without forward arcs, and recovering after >0.25 m lateral excursion is slow/unreliable. Impact dynamics remain chaotic (large intermittent forces, variable front-limb bias), and parking requires a non-zero safe disengagement hold. Stopping/retreat is solvable with slow-slew reverse hold; repositioning/lateral recovery is the dominant remaining failure mode.

## 8. Limitations and recommendation

- Ten final seeds are a feasibility test, not proof of robustness; contact dynamics showed run-to-run sensitivity in F1 and across F1.1 development. The primary 9/10 success claim is **not** made.
- The selected C controller was tuned on development seeds only; final seeds were never used for tuning. Parameter perturbations that regressed (v9b/v10/v11) were reverted to exact v9 logic/config; source hash matched dev runs. B was not tuned to success; it remains a useful negative comparison showing continuous offset adaptation alone is insufficient.
- Recommendation / smallest next experiment (not implemented; awaiting review): keep the same frozen policy/environment and test a bounded **lateral-recovery maneuver** for C on fresh development seeds (e.g., when |lateral error| exceeds ~0.12 m, execute a deliberate arc/re-stage with sufficient backoff and a verified reachable staging point, with no >0.25 m transient), and/or add a short brake-settle probe to replace the remaining reverse hold. Because the bottleneck appears to be command controllability/repositioning rather than contact observation, if forward-only re-staging remains insufficient the smallest policy-side experiment would be authorizing a future phase for a low-speed standing/backward/lateral command capability (explicitly out of scope here). Do not start F2 or training without human approval.

## 9. Videos, telemetry, plots and reproducibility

- **Videos:** 28 verified MP4 files under `output/F1_1/videos/` (unedited originals also under `output/F1_1/episodes/...`): dev seed 20 for A, B, C (chase + fixed elevated overhead, synchronized); all 10 final C episodes including failures (chase + overhead); final A seed 100 matched baseline (chase + overhead). `output/F1_1/videos/video_verification.json` and `manifest.json` report `all_ok=true`, 28/28 decode, 1280×720, 30 FPS, H.264 yuv420p, chronological frames, expected frame counts from provenance, and checkpoint SHA-256 match. Cameras: chase robot-relative view (v5.2 convention) and fixed elevated near-overhead view showing grid, crate and target; F1 side-oblique camera retained in config.
- **Telemetry/plots:** per-episode `telemetry.npz` (50 Hz robot/crate poses, velocities, commands, controller state timeline/debug, measured contact force/torque/points/offset, pose proxy, foot contacts, joint effort/work, events); `config.json`, `episode.json`; `results.csv`, `results.json`; 50 per-episode plots plus 3 diagnostic plots and 2 summary plots under `plots/`.
- **Reproduction:** new code in `src/autorobot_v6/f11_*.py`, scripts `scripts/f11_*.py`, frozen configs in `configs/` and `output/F1_1/configs/`, selected controller snapshot/config/launch instructions in `output/F1_1/best/`; commands also appended to root `README.md`. Resume/state/ledger: `output/F1_1/state.json`, `resource_ledger.jsonl`, `EXPERIMENT_LOG.md`, `PROGRESS.md`.
- **Budget:** 0.7392 GPU-h used (conservative process wall time; 33 ledger entries), 0.2608 h remaining; all diagnostics, development, final and video simulation/rendering included. No further GPU work performed.

## 10. Stop condition

F1.1 is complete and stopped for human review. No F2, navigation-policy development, multi-crate Sokoban, SFT generation or RL training was started. The selected controller is documented and archived, but its acceptance status remains **`not_qualified_primary_target_not_met`** because the pre-frozen final 9/10 Level B feasibility criterion was not satisfied.
