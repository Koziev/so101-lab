# AutoRobot v6 — F1 Single-Crate Straight-Line Pushing Report

**Date:** 2026-12-21  
**Scope:** F1 feasibility only (inference-only; no RL, SFT, solver, Navigation Policy, Qwen fine-tuning or Visual Critic).  
**Frozen policy:** AutoRobot v5.2 **exp006 model_500**, training seed 44, SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1` (verified identical in all selected copies; not checkpoint 1999).  
**Outcome:** **Physical pushing feasibility (Level A) is established; controlled 3 m straight-line pushing (Level B) and parking (Level C) are not reliably achieved under the frozen criteria (negative controlled-pushing result).**

## 1. Executive summary

- The frozen exp006 Go2 policy reliably walks normally (smoke: 0 falls, normal trot, balanced stance) and can push a freely movable wooden crate: Level A was achieved in **7/9** screening configurations, the baseline, and **20/20** replication episodes.
- Open-loop pushing at 0.5 m/s only produces brief front-limb/body kicks (~4–33 contact control steps, peak forces 134–280 N). The crate rotates ~1.0–1.4 rad and slides 0.25–0.58 m laterally while advancing only ~0.9–1.6 m; the robot then passes it. Open-loop is insufficient for controlled pushing.
- A minimal feedback controller (body-frame velocity command only; line-following behind the crate + lateral/yaw steering + slow-down/stop) increased open-loop displacement to ~2.3–2.9 m and occasionally achieved Level B in preliminary tuning, but **Level B success was 0/15 in the frozen primary replication and 0/5 in the frozen revised-controller replication**. Failures are dominated by transient lateral crate deviation >0.25 m and/or timeout just short of the 2.5 m lower forward-displacement bound. Level C was **0/20** replication episodes (some runs ended with the rotated footprint inside the cell, but never met the frozen 2 s continuous stationary-in-cell threshold, partly because the policy keeps slowly stepping/bumping the crate under a zero command).
- No falls, wall contacts, crate tipping or climbing occurred in any screening, baseline or replication episode. Pushing did not destabilize the gait.
- Cumulative GPU use was ≈0.31 GPU-h (measured episode/smoke process wall time 0.2926 h plus probes; campaign ledger 0.1988 h), well below the 1 h limit. No overheating (max monitored 63 °C). Workspace storage ~1.6 GB (mostly simulator USD caches in `.tmp`; artifacts `output/F1` 58 MB).

## 2. Environment and fidelity

- **Arena:** flat 20 × 20 m interior `[-10,10]²`; visible 1 m dark grid markings (non-colliding visual cuboids); four kinematic enclosing walls (0.25 m thick, 1.0 m high, same material as v5.2 walls); no stationary obstacles.
- **Parking cell:** 1.0 × 1.0 m blue floor marking (non-colliding visual cuboid) centered at +3.0 m along +X from the initial crate center; visual only, not an elevated obstacle.
- **Crate:** 0.5 × 0.5 × 0.4 m default (height 0.6 m used in additional search/replication config), dynamic rigid body (not fixed), wooden appearance, mass/inertia from simulator box inertia (default 1 kg config: Ixx=Iyy=0.034167 kg·m², Izz=0.041667 kg·m² verified), collision box enabled with contact sensors, restitution 0, authored static friction = dynamic + 0.1, dynamic friction from grid (0.2/0.4/0.6), effective solver friction via `MujocoCollisionCfg(priority=1)`.
- **Robot:** stock Isaac Lab `UNITREE_GO2_CFG` (DC-motor PD actuators, self-collision as authored/disabled, collision geometry unchanged). Control 50 Hz, physics dt 0.005 s, decimation 4, 48-d observation ordering, 12-d joint-position action scale 0.25 and policy inference unchanged. No actuator strengthening, external forces, teleportation during episodes, or joint-level intervention.
- **Command interface:** verified exp006 supported body-frame command `vx ∈ [0, 0.9] m/s` (forward only), `vy = 0`, `ωz ∈ [-0.8, 0.8] rad/s`; baseline `(0.5, 0, 0)`. Feedback commands stayed inside these limits.
- **Initial condition:** robot root `(-1.05, 0, 0.40)` yaw 0; crate center `(0,0,0.20)` yaw 0; target cell center `(3.0, 0)`; documented geometric clearance 0.42 m between robot forward envelope radius 0.38 m and crate rear face at x=-0.25; robot and crate initially at rest with no contact.
- **Material combination finding (important):** Newton MJWarp combines equal-priority shape friction by elementwise maximum and represents one `shape_material_mu` per shape (no separate static/dynamic solver parameter). The original floor (mu=1.0) and robot material behavior were preserved unchanged; each crate shape gets MuJoCo collision priority 1, so the crate's authored dynamic friction is the effective crate-contact friction instead of `max(mu_crate, 1.0)=1.0`. A slide probe at dynamic friction 0.4 measured 3.51 m/s² deceleration vs `μg=3.92 m/s²`, confirming effective mu≈0.4 rather than 1.0 (`output/F1/smoke/material_probe.json`).
- **Integration changes documented:** added F1 scene objects/contact sensors; replaced oracle-dependent command/reward terms that require the removed obstacle map; used a fixed-command command term; disabled simulator terminations/auto-reset and evaluated fall/tip/wall/climb in telemetry. Inherited v5.2 eval configuration had no obstacle-contact termination; a 4 s contact smoke test established robot–crate contact at 1.18 s (max 206.9 N) with **0 unintended simulator terminations/truncations**. Crate contact is separated from robot-wall/crate-wall contact via filtered contact sensors; fall detection uses base-ground force (excluding crate/wall contacts), base height, or tilt.

## 3. Smoke tests (before/around physical pushing)

`output/F1/smoke/smoke_summary.json`:

1. **exp006 load:** success; SHA-256 verified; obs 48, action 12, hidden [512,256,128], iteration 500.
2. **Unobstructed straight-line locomotion:** 10 s, command 0.5 m/s, crate parked aside; robot moved 4.77 m, mean speed 0.484 m/s, 0 falls, no wall contact, no crate contact; stance fractions FL/FR/RL/RR = 0.631/0.581/0.545/0.603; synchronized telemetry at 50 Hz and 300-frame 1280×720 30 FPS H.264 video verified.
3. **Crate rigid-body dynamics/collision:** dropped from z=0.60 m with robot far away, settled at z=0.199999 m with speed ~2.7e-6 m/s and stable contacts; mass, inertia, shape, contact sensors and friction verified.
4. **Contact vs termination check:** 4 s robot–crate approach/contact episode; contact established, max force 206.9 N, `sim_unintended_termination_count=0`; robot–crate contact does not inherit or trigger obstacle-avoidance termination/auto-reset.
5. **Telemetry/video synchronization:** chronological frames with monotonic wall/simulation timestamps; every video verified by decode/frame-count/duration/resolution/fps/codec/checkpoint provenance (`output/F1/videos/video_verification.json`, 17/17 `ok`, `all_ok=true`).

## 4. Frozen success criteria and thresholds

Thresholds frozen in `configs/f1_protocol.json` (SHA-256 `c2eaa0bb6c0e1281ff6552398430c84fb1f119d60b7f1a6d1600c51f5fe92aa1`) before screening:

- Contact force threshold 1.0 N; crate tipping: crate up-axis tilt >30° for ≥2 consecutive control steps; climbing: robot root z >0.55 m for ≥3 consecutive steps; fall: base-ground force >1 N or base z <0.18 m or tilt >60° for ≥3 consecutive steps.
- **Level A — physical pushing feasibility:** robot–crate contact established, max forward crate displacement ≥1.0 m, no robot fall, no crate climbing.
- **Level B — controlled straight-line pushing:** no fall/climb/wall contact/crate tipping; contact established; final forward displacement in [2.5, 3.5] m (within 0.5 m of the 3 m target); max |lateral crate displacement| ≤0.25 m over episode and final |lateral| ≤0.25 m.
- **Level C — successful parking:** no fall/climb/wall/tip; exact rotated crate footprint entirely inside the 1 × 1 m parking cell; after active pushing command stops, footprint remains inside for the whole post-stop observation and crate is continuously stationary inside for ≥2.0 s with linear speed ≤0.02 m/s and angular speed ≤0.05 rad/s; robot upright.
- Parking evaluated from actual rotated crate footprint corners (`crate_footprint_inside_cell`), not rounded grid cells.

## 5. Results

### 5.1 Open-loop baseline (m=1.0 kg, μk=0.4, h=0.4 m, command 0.5 m/s, 20 s)

Level A true; Levels B/C false; termination reason timeout. Final forward 1.115 m, lateral 0.392 m, crate rotation 1.243 rad; contact at 1.18 s, only 13 contact steps over the episode, max force 206.9 N; robot upright, no wall/tip/climb. Open-loop demonstrates meaningful displacement but insufficient directional accuracy → minimal feedback controller justified by Section 7.4.

### 5.2 Screening grid (9 configurations × one episode, identical initial conditions)

All nine open-loop runs timed out without reaching the target cell. Summary:

| Mass kg | μ_dyn | μ_static | Final forward m | Max lateral m | Max yaw rad | Contact steps | Level A | Level B | Level C |
|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| 0.5 | 0.2 | 0.3 | 1.428 | 0.579 | 1.40 | 4 | 1 | 0 | 0 |
| 0.5 | 0.4 | 0.5 | 1.203 | 0.470 | 1.27 | 13 | 1 | 0 | 0 |
| 0.5 | 0.6 | 0.7 | 1.149 | 0.408 | 1.31 | 6 | 1 | 0 | 0 |
| 1.0 | 0.2 | 0.3 | 1.105 | 0.480 | 1.18 | 6 | 1 | 0 | 0 |
| 1.0 | 0.4 | 0.5 | 1.073 | 0.394 | 1.27 | 12 | 1 | 0 | 0 |
| 1.0 | 0.6 | 0.7 | 1.337 | 0.325 | 1.29 | 21 | 1 | 0 | 0 |
| 2.0 | 0.2 | 0.3 | 0.903 | 0.419 | 0.98 | 13 | 0 | 0 | 0 |
| 2.0 | 0.4 | 0.5 | 0.954 | 0.321 | 1.14 | 20 | 0 | 0 | 0 |
| 2.0 | 0.6 | 0.7 | 1.172 | 0.246 | 1.26 | 33 | 1 | 0 | 0 |

**Screening success rates:** Level A **7/9 (0.778)**, Level B **0/9**, Level C **0/9**. Falls 0/9, wall contacts 0/9, tipping 0/9, climbing 0/9.

**Diagnosis of all-config failure:** the crate is kicked impulsively by front limbs/body during the trot rather than continuously pushed; contact lasts only a few control steps, imparting CCW yaw (~1–1.4 rad) and lateral (+Y) sliding. Once the crate rotates/slides, the robot continues walking past it. Heavier/higher-friction crates reduce sliding and lengthen contact (best open-loop: m=2.0 kg, μk=0.6, lateral 0.246 m, 33 contact steps) but rotate similarly and still advance <1.2 m. This justified the permitted small additional search over crate height/mass/speed: height 0.6 m (m2.0 μk0.6) improved open-loop forward to 1.595 m with lateral 0.205 m; height 0.8 m gave 1.211/0.209; height 0.3 m gave 0.979/0.264; m5/m10 were slower (0.846/0.478 m) with lower lateral; lowering forward speed to 0.2 m/s did not solve rotation/lateral drift (1.167 m, 0.335 m). Full preliminary search & controller tuning rows appear in `results.csv`/`results.json` and the comparison table below.

### 5.3 Minimal closed-loop controller

Controller outputs only `(vx, 0, ωz)` within verified range, using privileged state (robot pose/yaw, crate pose/yaw, displacements, target, contact state). States: APPROACH to a staging point behind the crate on the crate→target line; ALIGN heading in place; PUSH along the crate→target line with cross-track steering plus small crate lateral/yaw correction, target slowdown, and stop when the crate footprint enters the target cell (or center within 0.18 m). It does not control joints or apply forces. Frozen controller h7 parameters are stored in `configs/f1_protocol.json`; revised iteration-2 controller parameters in `configs/f1_protocol_rep_iteration2.json`.

Preliminary tuning showed single-run Level B successes (e.g., h0.6 m2 μk0.6 h7: final 2.945 m, max lateral 0.133 m, inside cell; h9/h10/h11 also single-run Level B), but repeating the identical h7 scenario produced max lateral 0.608 m, exposing strong sensitivity of contact dynamics to tiny variations/GPU nondeterminism. Therefore frozen replication was required and is reported in full.

### 5.4 Primary replication (frozen h7 controller, 3 configs × 5 deterministic seeds 0–4)

| Configuration | n | Level A | Level B | Level C | Mean final fwd m | Mean max |lat| m | Fall/Wall/Tip/Climb | Target reached |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| m2.0 μk0.6 h0.4 | 5 | 5/5 | 0/5 | 0/5 | 2.625 | 0.666 | 0/0/0/0 | 2/5 |
| m1.0 μk0.6 h0.4 | 5 | 5/5 | 0/5 | 0/5 | 2.836 | 0.812 | 0/0/0/0 | 1/5 |
| m2.0 μk0.6 h0.6 | 5 | 5/5 | 0/5 | 0/5 | 2.459 | 0.482 | 0/0/0/0 | 3/5 |

Per-seed details are in `output/F1/replication/<config>/seed0..4/` and `results.csv`. Representative seed 0 of every config has both fixed side-oblique main video and fixed close side video, including failures. Primary totals: **Level A 15/15, Level B 0/15, Level C 0/15**; falls/walls/tips/climbs 0.

Important: seed 0 has zero perturbations and is identical in configuration to the tuning base scenario, yet produced max lateral ~0.6 m in replication vs 0.133 m in one tuning run; this is direct evidence of contact-chaos/non-determinism rather than a seed-distribution issue.

### 5.5 Revised-controller replication iteration 2 (frozen break-threshold controller, new seeds 10–14)

Because primary failures were transient lateral overshoot during continuous pushes, a revised controller added crate lateral/yaw break thresholds (`break_lateral_m=0.08`, `break_yaw_rad=0.32`) to re-stage before exceeding 0.25 m. New deterministic seeds 10–14 and controller were frozen in `configs/f1_protocol_rep_iteration2.json` (SHA-256 `921427db4f16079abb5b76cdf005bc14815e635d331022533be9c1538e39d6a9`) before evaluation; only best config m2.0 μk0.6 h0.6 was tested.

Result: **Level A 5/5, Level B 0/5, Level C 0/5**; all timeout; 0 falls/walls/tips/climbs. Per-seed final forward / max lateral: seed10 2.500/0.268, seed11 2.498/0.201, seed12 2.189/0.388, seed13 1.567/0.319, seed14 2.004/0.305. Seed11 met lateral but missed the 2.5 m forward bound by 0.002 m; seed10 met forward but exceeded lateral by 0.018 m. This confirms the trade-off: breaking earlier caps some pushes but slows progress enough to time out.

### 5.6 Success rates separated by level

| Level | Screening (n=9) | Baseline (n=1) | Primary replication (n=15) | Iteration-2 replication (n=5) | Combined frozen replication (n=20) |
|---|---:|---:|---:|---:|---:|
| **A — Physical pushing** | 7/9 (77.8%) | 1/1 | 15/15 (100%) | 5/5 (100%) | **20/20 (100%)** |
| **B — Controlled straight-line pushing** | 0/9 (0%) | 0/1 | 0/15 (0%) | 0/5 (0%) | **0/20 (0%)** |
| **C — Successful parking** | 0/9 (0%) | 0/1 | 0/15 (0%) | 0/5 (0%) | **0/20 (0%)** |

**Successful physical pushing is explicitly distinguished from successful controlled placement:** Level A shows exp006 can physically push a free crate (>1 m forward, no falls/climbing), while Levels B/C show that reliable straight-line 3 m controlled pushing/parking under the frozen thresholds was not achieved.

## 6. Answers to the 12 required report questions

1. **Can exp006 physically push a movable crate?** Yes. Level A was achieved in 7/9 screening configs (plus baseline) and 20/20 frozen replication episodes; no falls, wall contacts, tipping or climbing occurred. Pushing is via brief impulsive limb/body contacts followed by sliding, not sustained controlled contact.
2. **Which mass and friction configurations are feasible?** For physical feasibility, all nine screening grid settings produced 0.90–1.43 m crate displacement; 7/9 crossed the 1 m Level A threshold (all except 2 kg with μk 0.2 and 0.4, at 0.903/0.954 m). The most stable screening setting was 2.0 kg, μk 0.6 (lowest lateral 0.246 m, longest contact 33 steps). For controlled pushing, none of the nine configurations achieved Level B open-loop; the justified additional height search favored 2.0 kg, μk 0.6, height 0.6 m, which achieved best open-loop straightness and individual tuning Level B, but still 0/20 frozen replication Level B.
3. **Can the robot sustain pushing over three meters?** Not reliably under the frozen controlled criteria. Open-loop reaches ~1–1.6 m. With feedback, the crate can be pushed ~2.3–2.9 m in 20 s and occasionally passes 2.9 m (tuning reached inside target cell at 2.945 m), but frozen replication achieved 0/20 Level B because transient lateral deviation exceeded 0.25 m and/or the 20 s episode timed out just below 2.5 m final displacement. Sustained physical translation over ~3 m is therefore physically possible in some runs but not reproducible/controlled.
4. **Does pushing destabilize the previously successful gait?** No. Zero falls occurred across all 64 recorded episodes, including high-force contact episodes; robot tilt stayed ~9°, stance fractions stayed in the normal ~0.54–0.63 range, and no unintended climbing/tipping occurred. Peak robot–crate contact forces were high (~100–680 N in heavier-crate tests) but the gait remained stable.
5. **Does the crate exhibit significant rotation or lateral drift?** Yes, especially open-loop: crate yaw reached 1.0–1.4 rad and lateral drift 0.25–0.58 m over ~1–1.6 m advance. Feedback reduced final lateral/yaw in some runs (final lateral within ±0.15 m on reached episodes), but transient max lateral was still 0.48–0.81 m across primary replication and 0.20–0.39 m in iteration-2; crate yaw reached ~0.4–1.8 rad. Crate tipping never occurred (max tilt ~1°).
6. **Is open-loop control sufficient?** No. Constant (0.5, 0, 0) gives Level A but only brief kicks, ~1 m advance, large rotation/lateral drift, and 0/9 Level B/C. It is useful as a contact/pushing baseline, not for controlled straight-line placement.
7. **Does minimal feedback improve the result?** Partially. Feedback extended mean final displacement from ~1.1 m open-loop to ~2.5–2.8 m in replication, enabled target-region entry in 6/15 primary episodes, and occasionally achieved Level B in preliminary single runs. However it did not robustly satisfy the strict lateral/forward/parking criteria (0/20 Level B, 0/20 Level C) because re-staging takes ~4–8 s with forward-only commands and contact drift is chaotic; controller/contact nondeterminism is large.
8. **Can the crate be parked entirely inside the target cell?** Strict Level C was **0/20** in frozen replication and 0/5 in iteration 2. Several runs (including tuning h7/h9/h10/h11 and some primary replication episodes) ended with the exact rotated footprint inside the cell and tiny final speed, but failed the frozen ≥2.0 s continuous stationary-in-cell requirement (observed max post-stop stationary-inside run ~0.1–1.0 s) because the frozen policy under a zero velocity command is not a true stand-still controller—it keeps slowly stepping (~0.015 m/s) and periodically bumps the crate—and/or the command stopped too close to episode end. Level C is not claimed.
9. **How reproducible are the results?** Physical pushing (Level A) is reproducible: 20/20 in frozen replication. Controlled performance is not: repeating the identical base scenario/config/controller produced max lateral 0.133 m in one run and 0.608 m in another, and across seeds only individual runs near Level B thresholds passed. Newton MJWarp is configured `deterministic_mode='not_guaranteed'`; chaotic contact amplification makes strict 0.25 m/2 s thresholds fragile. All episodes including failures are reported (64 episodes in `results.csv`).
10. **Which physical parameters should be used in the next milestone?** If continuing with this crate task, use the best observed controlled-pushing setting: **mass 2.0 kg, dynamic friction μk = 0.6, static μs = 0.7, crate height 0.6 m** (wooden appearance, 0.5×0.5 m footprint), preserving the verified crate-priority friction implementation and robot-floor friction. If the 0.4 m height must be retained, use 2.0 kg, μk 0.6, μs 0.7 (best screening lateral 0.246 m), though controlled performance was worse. Do not increase crate mass to 5–10 kg unless manipulation time is extended: they reduce lateral drift but move too slowly (<1 m in 20 s).
11. **What are the remaining technical limitations?** (a) Frozen exp006 lacks a true zero-command standing behavior and its trot delivers impulsive, asymmetric front-limb contacts that rotate/slide the crate; (b) forward-only body-frame command range (`vx≥0`, no lateral/reverse) makes re-staging around the crate slow (~two 180° turns); (c) chaotic/nondeterministic contact dynamics cause large run-to-run lateral variance; (d) minimal feedback cannot simultaneously guarantee <0.25 m lateral transient and reach 3 m within 20 s on all seeds; (e) Level C settling is precluded by zero-command creeping/bumping and strict 2 s threshold; (f) Newton/MJWarp uses one shape friction coefficient (no separate static/dynamic solver parameter), and videos/telemetry are 50 Hz control-rate samples (contact spikes between samples can be missed); (g) no training was authorized, so policy adaptation remains future work.
12. **How much GPU time and storage were consumed?** Inference-only GPU time: campaign ledger **0.1988 GPU-h**; total measured process wall time across all 64 episode runs/smoke = 1053.2 s = **0.2926 GPU-h**; with diagnostic probes ≈**0.31 GPU-h** (well below the 1.0 h cap; no training GPU used). Storage: workspace ~1.6 GB total (`.tmp` USD caches ~1.5 GB, `.cache` ~53 MB, `output/F1` ~58 MB including 17 videos ~12 MB and 64 plots ~14 MB); available disk at start ~33 GB on the home filesystem (and ample space on the `/media` mount) was sufficient. Monitored RTX 5080 max temperature 63 °C, mean utilization 12.3%, max 67%, observed peak memory 555 MiB (5 s polling), idle 15 MiB; no persistent overheating or hardware issue.

## 7. Comparison table — every tested configuration/label

Full per-episode data (including scenario, config, termination reason, telemetry path and checkpoint SHA-256) are in `output/F1/results.csv` and `results.json`. `preliminary_tuning` rows are controller/height/mass exploration episodes (not part of frozen screening/replication, included for transparency). `m2.0_mu0.6_h0.6` replication aggregates primary seeds 0–4 and iteration-2 seeds 10–14 (10 episodes); separate results are in Sections 5.4–5.5.

| Config / label | Phase | Mass kg | μ_k | μ_s | Height m | Control | n | Δx final mean m | max |y| mean m | Max yaw rad | A | B | C | Fall/Wall/Tip/Climb |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|
| baseline_m1.0_mu0.4 | baseline | 1.0 | 0.4 | 0.5 | 0.4 | open_loop | 1 | 1.115 | 0.392 | 1.24 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m0.5_mu0.2 | screening | 0.5 | 0.2 | 0.3 | 0.4 | open_loop | 1 | 1.428 | 0.579 | 1.40 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m0.5_mu0.4 | screening | 0.5 | 0.4 | 0.5 | 0.4 | open_loop | 1 | 1.203 | 0.470 | 1.27 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m0.5_mu0.6 | screening | 0.5 | 0.6 | 0.7 | 0.4 | open_loop | 1 | 1.149 | 0.408 | 1.31 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m1_mu0.2 | screening | 1.0 | 0.2 | 0.3 | 0.4 | open_loop | 1 | 1.105 | 0.480 | 1.18 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m1_mu0.4 | screening | 1.0 | 0.4 | 0.5 | 0.4 | open_loop | 1 | 1.073 | 0.394 | 1.27 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m1_mu0.6 | screening | 1.0 | 0.6 | 0.7 | 0.4 | open_loop | 1 | 1.337 | 0.325 | 1.29 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m2_mu0.2 | screening | 2.0 | 0.2 | 0.3 | 0.4 | open_loop | 1 | 0.903 | 0.419 | 0.98 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m2_mu0.4 | screening | 2.0 | 0.4 | 0.5 | 0.4 | open_loop | 1 | 0.954 | 0.321 | 1.14 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| screen_m2_mu0.6 | screening | 2.0 | 0.6 | 0.7 | 0.4 | open_loop | 1 | 1.172 | 0.246 | 1.26 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1.0_mu0.4_a | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 0.486 | 0.137 | 0.27 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1.0_mu0.4_c | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 0.936 | 0.374 | 0.42 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1.0_mu0.4_d | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 1.511 | 1.708 | 1.51 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1.0_mu0.4_e | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 3.712 | 3.547 | 0.94 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1.0_mu0.4_f | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 1.886 | 1.428 | 1.26 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1.0_mu0.4_g | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 2.369 | 0.572 | 0.82 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m1_mu0.4_offp10 | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | feedback | 1 | 2.584 | 0.402 | 1.14 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_fb_m2_mu0.6_g | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 2.108 | 0.660 | 1.11 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h10_base | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.835 | 0.190 | 0.56 | 1/1 | 1/1 | 0/1 | 0/0/0/0 |
| tune_h11_base | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.878 | 0.207 | 0.60 | 1/1 | 1/1 | 0/1 | 0/0/0/0 |
| tune_h1_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 2.734 | 0.619 | 1.41 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h2_h0.6_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.801 | 0.690 | 0.99 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h2_m10_mu0.6 | preliminary_tuning | 10.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 0.885 | 0.193 | 1.19 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h2_m5_mu0.6 | preliminary_tuning | 5.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 2.332 | 0.507 | 1.14 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h3_m5_mu0.6 | preliminary_tuning | 5.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 0.777 | 0.628 | 0.98 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h4_m5_mu0.6 | preliminary_tuning | 5.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 1.032 | 0.716 | 1.13 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h5_h0.6_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.816 | 0.280 | 0.70 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h6_h0.6_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.382 | 0.287 | 0.74 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h7_h0.6_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.945 | 0.133 | 0.24 | 1/1 | 1/1 | 0/1 | 0/0/0/0 |
| tune_h7_m1_mu0.6_h0.4 | preliminary_tuning | 1.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 2.889 | 0.802 | 0.91 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h7_m2_mu0.6_h0.4 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.4 | feedback | 1 | 2.720 | 0.748 | 1.19 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h7_repeat | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.868 | 0.608 | 0.95 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h8_base | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.541 | 0.260 | 0.68 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_h9_base | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 1 | 2.860 | 0.240 | 0.42 | 1/1 | 1/1 | 0/1 | 0/0/0/0 |
| tune_ol0.2_m1_mu0.4 | preliminary_tuning | 1.0 | 0.4 | 0.5 | 0.4 | open_loop | 1 | 1.167 | 0.335 | 1.10 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_ol_h0.3_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.3 | open_loop | 1 | 0.979 | 0.264 | 1.26 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_ol_h0.6_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.6 | open_loop | 1 | 1.595 | 0.205 | 1.25 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_ol_h0.6_m5_mu0.6 | preliminary_tuning | 5.0 | 0.6 | 0.7 | 0.6 | open_loop | 1 | 0.957 | 0.070 | 1.13 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_ol_h0.8_m2_mu0.6 | preliminary_tuning | 2.0 | 0.6 | 0.7 | 0.8 | open_loop | 1 | 1.211 | 0.209 | 1.23 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_ol_m10.0_mu0.6 | preliminary_tuning | 10.0 | 0.6 | 0.7 | 0.4 | open_loop | 1 | 0.478 | 0.083 | 0.92 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| tune_ol_m5.0_mu0.6 | preliminary_tuning | 5.0 | 0.6 | 0.7 | 0.4 | open_loop | 1 | 0.846 | 0.114 | 1.17 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| m1.0_mu0.6_h0.4 | replication | 1.0 | 0.6 | 0.7 | 0.4 | feedback | 5 | 2.836 | 0.812 | 1.83 | 5/5 | 0/5 | 0/5 | 0/0/0/0 |
| m2.0_mu0.6_h0.4 | replication | 2.0 | 0.6 | 0.7 | 0.4 | feedback | 5 | 2.625 | 0.666 | 1.19 | 5/5 | 0/5 | 0/5 | 0/0/0/0 |
| m2.0_mu0.6_h0.6 | replication | 2.0 | 0.6 | 0.7 | 0.6 | feedback | 10 | 2.459 | 0.482 | 1.13 | 10/10 | 0/10 | 0/10 | 0/0/0/0 |
| contact_termination_check | smoke | — | — | — | 0.4 | open_loop | 1 | 1.114 | 0.387 | 1.14 | 1/1 | 0/1 | 0/1 | 0/0/0/0 |
| crate_drop | smoke | — | — | — | 0.4 | open_loop | 1 | -0.000 | 0.000 | 0.00 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |
| unobstructed_straight | smoke | — | — | — | 0.4 | open_loop | 1 | -0.000 | 0.000 | 0.00 | 0/1 | 0/1 | 0/1 | 0/0/0/0 |


## 8. Video and telemetry verification

- 17 videos recorded from the frozen checkpoint: 9 screening, primary replication representative seed 0 main+close for all 3 configs, baseline, and smoke unobstructed straight-line. Fixed elevated side-oblique main camera (`eye=(0.9,-4.6,2.6)`, target `(0.9,0,0.25)`, focal 16 mm) and fixed close side camera (`eye=(0.5,-2.4,1.2)`, target `(0.5,0,0.25)`, focal 24 mm) show robot legs/body, crate, contact, intended pushing lane and blue parking spot.
- All videos verified: H.264 yuv420p, 1280×720, 30 FPS, expected frame count (600 for 20 s, 300 for 10 s smoke), successful full decode, monotonic/chronological frame timestamps, and checkpoint SHA-256 matching exp006 model_500 (`output/F1/videos/video_verification.json`, `all_ok=true`).
- Synchronized 50 Hz telemetry per episode in `telemetry.npz`: timestamp, command in observation/override, robot position/orientation/linear+angular velocity, crate position/orientation/linear+angular velocity, forward/lateral displacement, robot–crate contact state and measured contact force vectors/magnitudes from Newton filtered contact sensors, robot-wall and crate-wall contact forces/events, fall/tip/climb events, per-foot ground contact booleans/force fractions, joint positions/velocities/actuator efforts, mechanical power/work, first contact time, target/2.5 m times, termination reason. Contact sensors were verified available in Newton; missing/unavailable fields are flagged in `contacts.unavailable` (all false here).

## 9. Proposed next steps (not implemented; awaiting human review)

1. If continuing with exp006 as-is, define F2 around repeated short straight pushes with a more capable low-level controller (e.g., explicit retreat/U-turn maneuver using only supported forward commands) and relax/redesign the strict max-lateral criterion or episode time; verify multiple runs per seed to account for contact nondeterminism.
2. Alternatively, authorize a future phase to fine-tune/adapt the locomotion policy with contact pushing/standing commands (requires explicit training budget; forbidden in F1) or add a manipulation primitive/actuator or a crate with larger footprint/lower center of mass/higher rotational resistance.
3. Investigate a true zero-command stand behavior or a stop-and-hold command mode to enable Level C settling; evaluate with dedicated stationary/settling tests before claiming parking.
4. Before any F2 work, run repeated identical-seed baselines with `deterministic_mode='run_to_run'` (capacity permitting) to quantify/control contact nondeterminism.

**Stop point:** F1 experiments and report are complete; awaiting human review before any F2 or out-of-scope work.
