# FINAL REPORT — AutoRobot v5.2 (original campaign + extended campaign update)

> **Extended campaign update (2026-12-21, 18:10 +03:00):** After human review, a second
> autonomous campaign extended the budget to 4.0 GPU-h and added Stages A–D. Results are
> fully documented in **`EXTENSION_REPORT.md`**; this section summarizes the updated outcome
> and supersedes the original selection below.
>
> - **Selected policy now: exp006 model_500 (exact exp004 replication, training seed 44,
>   SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`) →
>   `best/policy.pt`.** The original exp004 policy (seed 42, model 1999, SHA-256
>   `47180e7bf2a53b8c7bf09d85118b312f34661de59e184046521e5b69cb485938`) remains immutable
>   in `archive/original_campaign_20261221/` and `output/exp004/` as the reference.
> - **Reproducibility:** exp005 (seed 43) and exp006 (seed 44) both replicated exp004's
>   functional locomotion/coverage from scratch (only `/seed` and run `/log_dir` differ in
>   dumped configs); both passed all validation gates and the historical final benchmark.
>   exp005 remained asymmetric (symmetry index 0.332 vs exp004 0.255); exp006 produced a
>   balanced gait (index 0.040 vs 0.255) by iteration 500 — a strong seed effect, not a
>   failure of functional replication.
> - **Long-duration (600 s × 10 new scenarios):** exp004 completed 10/10 with 0 falls and
>   **0 collisions**, mean 337.7 unique cells = **89.65%** coverage (max 92.0%, 4/10 ≥90%,
>   0/10 100%), ratio 1.048 vs kinematic reference (85.6%). exp006 on the reused benchmark:
>   10/10, 0 falls, mean 344.0 cells = **91.32%** (max 93.9%, 7/10 ≥90%, 0/10 100%), ratio
>   1.068, balanced gait, but **3/10 episodes had brief obstacle contacts** (92 steps total,
>   max 237 N) — a remaining robustness limitation. Full-coverage shortfall is a fixed-oracle
>   limitation shared by the kinematic reference; no navigation changes were made.
> - **exp007 refinement:** a single new left-right EMA contact-balance reward (−0.6/s during
>   forward commands) on seed 42 lowered validation symmetry index from 0.255 to 0.133
>   (selected model_1000) with all gates passing, but raised work/m to 109.41 J/m > the
>   predeclared 1.20× exp004 safeguard (106.61 J/m), so it was not eligible; exp006@500
>   has lower asymmetry (0.040) at exp004-like work/m (87.48 J/m).
> - **New independent holdout (maps 15000–15019/starts 16000–16019, inspected once after
>   selection):** exp004 reference and selected exp006 both pass **14/14 arena + 3/3
>   diagnostic gates**; zeros falls/collisions for both. exp006 vs exp004: lin error 0.1128
>   vs 0.0893 m/s, ang 0.0529 vs 0.0546, unique cells 16.85 vs 16.35, coverage ratio 1.177
>   vs 1.146, gait symmetry index **0.0354 vs 0.255**, work/m 88.12 vs 88.12 J/m.
> - **Training budget:** cumulative **3.8522 of 4.0 GPU-h** used (exp005 0.7033, exp006
>   0.6306, exp007 0.6333; previous 1.885); 0.1478 GPU-h unused. Evaluation/video GPU
>   process-wall sum ≈4.1 h extension (separate budget), all jobs completed, no orphans.
> - **Videos verified `all_ok=true`:** exp005, exp006, exp007 20 s videos plus 600 s
>   exp004 and exp006 long videos. Reports: `EXTENSION_REPORT.md`, `output/exp00{4,5,6,7}/REPORT.md`,
>   `output/exp004/long_horizon/REPORT.md`, `output/exp006/long_horizon/REPORT.md`.
>
> ---------------------------------------------------------------------------
> The sections below are the **original campaign report** (exp001–exp004, budget 2.0
> GPU-h), preserved as written at 14:24; its selection of exp004 is superseded by the
> extension outcome above. Original files are archived in `archive/original_campaign_20261221/`.

# FINAL REPORT — AutoRobot v5.2 (Unitree Go2 locomotion in a ten-obstacle arena)

## 1. Outcome

**Hypothesis supported:** a from-scratch RSL-RL PPO policy (exp004) followed the fixed
map-aware coverage oracle through the randomized 20 m × 20 m ten-obstacle arena and met
every predeclared locomotion, safety, four-limb gait, tracking and coverage gate on both
the frozen 20-episode validation set and the untouched 20-episode final holdout, with
**no human scientific intervention**.

- Selected checkpoint: **`best/policy.pt`** = exp004 iteration 1999, SHA-256
  `47180e7bf2a53b8c7bf09d85118b312f34661de59e184046521e5b69cb485938`
  (source `output/exp004/checkpoints/model_1999_selected.pt`, raw
  `logs/rsl_rl/go2_v5_2/exp004_main/model_1999.pt`).
- Validation (maps 5000–5019, starts 6000–6019): **14/14 arena gates + 3/3 diagnostic
  gates**, 0 falls, 0 collisions, mean 16.05 unique cells, coverage ratio **1.103** vs
  the kinematic oracle, four-foot stance fractions 0.635/0.469/0.356/0.700.
- Untouched final holdout (maps 7000–7019, starts 8000–8019, evaluated once after
  selection): **14/14 arena gates + 3/3 diagnostic gates**, 0 falls, 0 collisions, mean
  16.05 unique cells, coverage ratio **1.035**, four-foot stance fractions
  0.633/0.468/0.361/0.698, 20/20 gait-pass episodes.
- Required 20 s video: `output/exp004/video.mp4` (600 frames, 1280×720, 30 FPS, H.264,
  verified `all_ok=true`), recorded from the selected checkpoint at the common predeclared
  seed (map 9000, start 9100); 15/375 cells covered, no fall. No cherry-picking.
- Earlier configurations exp001–exp003 were independent from-scratch attempts that failed
  (standing or turning-only local optima); they are preserved with reports, validation
  metrics and required videos. Their negative results motivated exp004's reward gates.

## 2. Research sources and reused components

Full detail: `RESEARCH_SOURCES.md`. All 43 idea cards inspected; six reference repos
(source-level) plus additional top-ranked cards. No external weights or checkpoints used.
- **Isaac Lab 3.0** (BSD-3-Clause, installed): stock `UnitreeGo2FlatEnvCfg` hierarchy,
  UNITREE_GO2_CFG Go2 asset/DC-motor PD actuators, Newton MJWarp backend, managers,
  shape-level `ContactSensor` filtering, Newton Warp renderer camera, unified RSL-RL CLI.
- **RSL-RL 5.5.1 PPO** (installed): MLP [512,256,128] ELU, adaptive KL LR 1e-3, desired
  KL 0.01, gamma 0.99, lambda 0.95, clip 0.2, entropy 0.01, 24 steps/env, 5 epochs,
  4 minibatches, init_std 1.0, observation normalization disabled.
- **Ideas adapted locally**: v5 reward terms and gait diagnostics (same author workspace,
  read-only reference); exponential tracking kernels, `feet_slide`, per-term reward
  monitoring, command-gated air-time, gait/energy telemetry; v5.1's mechanical-work metric
  and negative evidence on energy regularization. No v5/v5.1 code is imported at runtime.
- **New robot-agnostic v5.2 components**: arena/coverage geometry and deterministic map
  rejection sampler (`arena_layout.py`), vectorized coverage oracle and kinematic follower
  (`oracle.py`), evaluation/gait/energy library (`eval_lib.py`). Robot-specific contact
  names are isolated in `go2_mdp.py`, `go2_env_cfg.py`.

## 3. Oracle qualification (pre-training, frozen protocol)

`evaluation_protocol/protocol.json` (`v5.2-protocol-1`) was frozen before candidate training:
- Arena interior 20×20 m, 400 one-metre cells, ten kinematic 0.5×0.5×1.0 m obstacles per
  map (10 kg, friction 0.8/0.6, restitution 0), four physical 1.0 m-tall/0.25 m-thick
  walls; obstacle edge-to-edge minimum gap 1.0 m, obstacle-wall gap 1.0 m; start at a
  passable cell centre with ≥0.48 m centre clearance (training with random joints uses
  ≥0.60 m), random heading; 20 s horizon.
- Oracle: nearest-unvisited coverage target with score `path_distance − 2.5·unvisited
  neighbours`; inflated 8-grid (0.48 m = 0.38 m Go2 footprint + 0.10 m margin); all-pairs
  shortest path/next-hop tables; forward-only commands `vx∈[0,0.9]`, `vy=0`, `ω∈[−0.8,0.8]`,
  slew 1.5 m/s² / 4.0 rad/s²; 1 m waypoints; replan on target entry, every 2.5 s, or if
  unreachable; actual-pose feedback; never sets pose/joints/forces/simulator state.
- Qualification (`evaluation_protocol/oracle_qualification.json`, CPU, 31.5 s): 105 maps
  (training 1000–1063, validation 5000–5019, final 7000–7019, recording 9000) all valid:
  exactly 10 obstacles, min obstacle-obstacle edge gap 1.007 m, min obstacle-wall gap
  1.002 m, eligible cells mean 377.8 (374–384), zero inflation-unreachable eligible cells,
  all connected. Kinematic reference follower with exact bounded commands: validation
  20 episodes, 0 collisions, mean 13.90 new cells (range 7–18; ~14.90 unique), min
  clearance 0.033 m; final 20 episodes, 0 collisions, mean 14.55 new cells, min clearance
  0.030 m; recording seed 0 collisions. Coverage bookkeeping replay verified. Straight and
  turning reference commands pass bounds/slew checks. Kinematic qualification is a command
  feasibility/coverage benchmark, not proof of dynamic feasibility.

## 4. Environment, observations, actions, rewards, curriculum

- **Physics/rates**: stock Go2 asset and Newton MJWarp params; physics dt 0.005 s,
  decimation 4, 50 Hz control; solver capacity `njmax=1000, nconmax=300` (capacity only;
  smaller limits overflowed under early flailing contacts). Self-collisions remain disabled
  as authored in the stock USD; no physical self-contact forces are measured.
- **Observations (48-d)**: base linear velocity (3), base angular velocity (3), projected
  gravity (3), velocity command (3), relative joint positions (12), relative joint
  velocities (12), last action (12). No map, obstacle, oracle path, visited mask, height
  scan or camera. Critic uses the same 48-d group (no privileged critic). Deterministic
  evaluation disables observation noise.
- **Actions (12-d)**: joint position offsets around the default pose, scale 0.25 rad,
  stock Go2 DC-motor PD actuator model.
- **Arena control**: the oracle writes the command-manager buffer `(vx, 0, ωz)` at 50 Hz;
  the policy remains a velocity follower and receives the command as observation.
- **Rewards in exp004** (per-second weights; RewardManager applies dt=0.02 once):
  - `track_lin_vel_xy_exp` +1.5 with `exp(−||v_xy−cmd_xy||²/0.5²)·clamp(||cmd_xy||/0.10,0,1)`;
  - `track_ang_vel_z_exp` +1.5 with `exp(−(ω−cmd_ω)²/0.5²)` multiplied by the exponential
    linear-progress kernel only when a forward command is active (`||cmd_xy||>0.10`),
    unchanged during pure turn-in-place commands;
  - `coverage_first_visit` +2.0 (0.04 per new eligible cell; initial cell counted once,
    no initial reward; no revisit reward);
  - `obstacle_collision` −3.0 when any shape-filtered robot-vs-obstacle/wall contact pair
    exceeds 1 N; intended ground contact is isolated by subtracting filtered obstacle
    force vectors from total foot force;
  - `limb_participation` −12.0 × Σ_f max(0, 0.08 − EMA_f) when command active (EMA tau 1 s,
    per-foot ground-contact indicator);
  - `energy_excess_power_sq` weight **0.0** in exp004 (P0=50 W, P_scale=50 W; raw excess
    power `max(0,(P−P0)/P_scale)²`, `P=Σ|τ_applied·q̇|`; mechanical work, not electrical);
  - v5 terms unchanged: feet_air_time +0.25, flat_orientation_l2 −2.5, base_height_l2 −30,
    lin_vel_z_l2 −2.0, ang_vel_xy_l2 −0.05, dof_torques_l2 −2e-4, dof_acc_l2 −2.5e-7,
    action_rate_l2 −0.005, dof_pos_limits −0.5, feet_slide −0.5, undesired_leg_contacts
    −0.5, front_limb_interference −4.0, feet_air_time_variance −0.05.
- **Curriculum**: no map simplification; every episode uses the full ten-obstacle arena.
  exp004 uses a training-only initial heading error bound relative to the first oracle
  waypoint: ±0.30 rad at iteration 0 widening linearly to ±π over 800 PPO iterations,
  then fully uniform random heading for iterations 800–1999. Evaluation always uses
  uniform random headings and the frozen protocol.
- **Training start regularization**: map pool 1000–1063 (env i uses i mod 64), start
  clearance ≥0.60 m, reset root z 0.42 m, joint scale 0.8–1.2; evaluation/video use exact
  default joints at z=0.40. This followed non-finite early-training states in attempt 1 of
  exp001/exp002; no physics coefficient was modified.
- **Initialization**: every experiment starts with fresh random actor/critic/optimizer/
  counters; no warm start, checkpoint initialization, imitation, distillation or pretrained
  weights. Resume was not needed for the completed runs.

## 5. All configurations, hypotheses, outcomes and budget

| Exp | Seed | Change vs previous | Iterations / status | Wall (s) | GPU-h | Outcome |
|---|---:|---|---:|---:|---:|---|
| exp001 | 42 | v5 terms + coverage +2, collision −3, limb −12; energy 0; stock tracking | 2500 completed (attempt 1 failed at solver capacity) | 2819 | 0.783 | **Failed**: standing during turn-in-place, coverage reward 0, all gates fail |
| exp002 | 42 | gate linear kernel by `||cmd_xy||/0.10`; angular weight 1.5 | stopped at 578 (attempt 1 NaN at 42) | 760 | 0.211 | **Failed**: turning-only (yaw error ~0.10, linear error ~0.82, no translation) |
| exp003 | 42 | exp002 + heading curriculum 800 iters | stopped at 326 | 412 | 0.114 | **Failed**: still turning-only (angular reward 1.11/s, coverage 0) |
| **exp004** | 42 | **exp003 + angular progress gate** | **2000 completed** | **2255** | **0.626** | **Success**: all validation and final gates pass |
| smoke/benchmark/exp001 attempt1 | — | env/contact/oracle/throughput checks, overflow attempt | — | — | ~0.12 | Infrastructure only |
| **Total training** | | | | | **1.885 of 2.0** | remaining 0.115 GPU-h unused |

Details:
- exp001: attempt 1 hit Newton `nefc overflow` at njmax 256 (~iter 43); capacity raised to
  1000/300 and attempt 2 completed. Policy collapsed by ~iter 200 to standing still during
  oracle `vx=0` turn commands (training `error_vel_yaw` ~0.785, coverage reward 0.0).
  Validation sweep (5 checkpoints) 0 pass; best-available model_500: speed 0.048 m/s,
  unique cells 1.0, coverage ratio 0.070, diagnostic 9/12 falls. Files `output/exp001`.
- exp002: attempt 1 NaN state at ~iter 42; attempt 2 (start regularization) learned yaw
  tracking (error_yaw ~0.10, angular reward ~1.37/s) but no translation (error_xy ~0.82,
  coverage ~0.0001, probe speed 0.01–0.03 m/s, unique 1); stopped safely at iter 578.
  Files `output/exp002` (model_550 video/report, validation below).
- exp003: heading curriculum alone still converged to turning-only by iter ~300 (error_yaw
  0.154, error_xy 0.824, angular reward 1.106/s, linear 0.067/s, coverage 0); stopped at
  iter 326. Files `output/exp003` (model_300 video/report, validation below).
- exp004: training curves show forward walking emerging early (iter 205: error_xy 0.208,
  coverage reward 0.0039/s), good performance at iter 505 (mean reward 33.4, error_xy
  0.149, coverage 0.028/s), no regression after full random headings at iter 800 (iter 907:
  reward 35.41, error_xy 0.126), final training metrics mean reward 36.48, episode length
  978.9/1000, error_xy 0.1237, error_yaw 0.1426, coverage reward 0.0291/s, collision
  reward 0.0, limb penalty −0.0208/s. GPU: peak sampled VRAM 4599 MiB, max temp 66 °C,
  max util 80%, ~1.08 s/iter. Raw logs/CSV/GPU samples in `output/exp004/logs`.
- Negative results are preserved; failed configurations were not retrained with identical
  settings without a stated rationale. Budget was tracked per job and no extension was
  requested.

## 6. Frozen validation and selection

Protocol file: `evaluation_protocol/protocol.json`; candidate gates: fall rate ≤0.05,
collision episode fraction ≤0.50, mean collision duration ≤0.20 s, lin vel error ≤0.30 m/s,
ang vel error ≤0.20 rad/s, mean speed ≥0.25 m/s, no stationary episodes, gait pass
fraction ≥0.90, each foot mean stance ≥0.10, coverage ratio ≥0.40, mean unique cells
≥5.0, plus diagnostic falls = 0, diag lin error ≤0.30, diag ang error ≤0.20. Selection
among passing candidates: highest mean coverage ratio, then lower lin error, ang error,
work/m.

exp004 validation sweep (20 episodes each, maps 5000–5019/starts 6000–6019;
`output/exp004/evaluation/validation_summary.json`):
| Iter | Gates | fall rate | coll ep frac | lin err | ang err | speed | unique | cov ratio | stance FL/FR/RL/RR | gait pass | E/m | diag falls |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 500 | 12/14+3/3 | 0.00 | 0.00 | 0.085 | 0.231 | 0.63 | 11.3 | 0.773 | 0.77/0.75/0.65/0.71 | 1.00 | 110.8 | 0 |
| 1000 | 14/14+3/3 | 0.05 | 0.05 | 0.101 | 0.055 | 0.61 | 15.6 | 1.067 | 0.61/0.57/0.45/0.66 | 1.00 | 89.3 | 0 |
| 1500 | 14/14+3/3 | 0.00 | 0.05 | 0.102 | 0.054 | 0.59 | 15.6 | 1.054 | 0.62/0.50/0.43/0.71 | 1.00 | 87.0 | 0 |
| **1999** | **14/14+3/3** | **0.00** | **0.00** | **0.090** | **0.054** | **0.60** | **16.05** | **1.103** | **0.635/0.469/0.356/0.700** | **1.00** | **88.8** | **0** |

exp002 model_550 and exp003 model_300 were also evaluated on the same validation set;
see `output/exp002/evaluation/val_exp002_main_550.json` and
`output/exp003/evaluation/val_exp003_main_300.json` and §8 below. Selected by rule:
exp004 model_1999.

## 7. Selected policy: validation distributions and untouched final holdout

### Validation (20 episodes; `output/exp004/evaluation/val_exp004_main_1999.json`)
0/20 falls, 0/20 collision episodes, 0 collision events/duration, 0 N obstacle/wall
contact. Linear error mean 0.0898 ± 0.0083 [0.0750, 0.1104] m/s, RMSE 0.1055, episode-mean
p95 0.1926, worst single step 0.312 m/s. Angular error mean 0.0540 ± 0.0093 [0.0345,
0.0755] rad/s, RMSE 0.0801. Actual planar speed 0.603 ± 0.093 [0.407, 0.787] m/s; path
length 12.01 ± 1.86 m; final displacement 8.88 ± 3.06 m; 0 stationary episodes. Unique
cells 16.05 ± 3.46 [9, 22] of mean 379.1 eligible; coverage fraction 4.23% ± 0.90%; new
cells/s 0.753 ± 0.173; revisits 0.45 ± 0.80 [0, 3]; reference unique cells 14.90 ± 2.75
[8, 19]; coverage ratio 1.103 ± 0.304 [0.643, 2.25]. Stance FL 0.635, FR 0.469, RL 0.356,
RR 0.700; longest no-ground-contact run FL 0.20 s, FR 0.37 s, RL 0.74 [0.36, 1.12] s,
RR 0.19 s; mean feet in ground contact 2.17; mean feet ground forces 37.3/36.5/24.1/57.7 N;
obstacle contact force on every foot 0 N. Base height 0.383 m, tilt mean 4.45°/p95 9.25°/
max 12.67°. Joint speed RMS 2.51 rad/s (peak 15.13), joint acceleration RMS 91.2 rad/s²,
mean |torque| 3.05 N·m (peak 21.73), action-rate mean 1.10. Mechanical work 1051.4 ± 68.2 J
per episode, mean power 52.6 W, work/m 88.84 ± 8.89 [74.56, 114.66] J/m; leg work
FL 320.5 / FR 157.1 / RL 220.9 / RR 352.8 J. Reward decomposition (weighted episode sums):
positive tracking 53.27; coverage first-visit +0.602 ± 0.138 (1.13% of positive tracking,
exactly 0.04 × 15.05 new cells); obstacle collision 0; limb participation −0.199 ± 0.027;
energy term 0.

### Untouched final holdout — evaluated once (`output/exp004/evaluation/final_eval.json`)
Maps 7000–7019, starts 8000–8019, never used for selection/tuning; **all 14/14 arena +
3/3 diagnostic gates passed**. 0/20 falls; 0/20 collision episodes/events; max obstacle
contact force 0 N; 0 stationary episodes; gait gate 20/20. Linear error mean 0.0883 ±
0.0062 [0.0789, 0.1019] m/s, RMSE 0.1036, episode-mean p95 0.1908, worst single-step
0.345 m/s. Angular error mean 0.0528 ± 0.0089 [0.0394, 0.0685] rad/s, RMSE 0.0794.
Actual planar speed 0.611 ± 0.070 m/s; path length 12.17 ± 1.40 m; 0 stationary. Unique
cells 16.05 ± 2.50 [11, 21] of 371–382 eligible; coverage fraction 4.25% ± 0.65%; new
cells/s 0.7525 ± 0.125; revisits 0.20 ± 0.40 [0, 1]; reference unique cells mean 15.5;
coverage ratio 1.035 ± 0.131 [0.778, 1.267]. Stance FL 0.633, FR 0.468, RL 0.361, RR 0.698;
longest no-contact runs FL 0.20 s, FR 0.39 s, RL 0.69 [max 1.12] s, RR 0.19 s; minimum
obstacle-disc clearance 0.340 ± 0.211 m (worst 0.046 m) with no actual contact. Work
1054.5 ± 55.7 J, work/m 87.29 ± 6.11 [79.14, 101.67] J/m, mean power 52.6 W; base height
0.383 m; tilt mean 4.35°/p95 9.31°/max 12.65°.
Diagnostics (final, 12 episodes): 0 falls; mean lin error 0.1127 m/s, ang error 0.0455
rad/s; straight_slow lin 0.122 (actual vx 0.402 vs 0.5), straight_fast lin 0.095 (actual
vx 0.852 vs 0.9), turn_ccw lin 0.121/ang 0.056 (actual ω +0.514), turn_cw lin 0.113/ang
0.042 (actual ω −0.468). Straight open-loop lateral drift is ~1.0 m over 6 s due to a
small residual yaw bias (actual ω +0.018–0.052 rad/s in straight diagnostics); the arena
oracle closes the loop on actual pose, so coverage runs do not accumulate this drift.

## 8. Gait quality, energy/coverage trade-offs and failed configurations

- **Four-limb participation:** exp004 passes the predeclared gate in 20/20 validation and
  20/20 final episodes; all feet show substantial ground-contact fractions and ground
  forces. The gait is a diagonal trot with real left-right asymmetry: front FL 0.633 vs
  FR 0.468, hind RL 0.361 vs RR 0.698 (final). The lowest-participation foot (RL) still
  contacts the ground for ~36% of moving steps and never has a no-contact run longer than
  1.12 s (gate 1.5 s); no limb is unloaded/protruding as in v5/v5.1.
- **Energy:** zero additional energy penalty in exp004; raw excess-power statistics are
  logged. Work/m is 88.8 J/m validation and 87.3 J/m final — higher than v5 flat-ground
  ~69 J/m because the task includes frequent turns, start/stop, speed changes and obstacle
  navigation. Energy is a secondary metric; selecting a lower-work three-legged policy
  was explicitly disallowed.
- **Coverage vs tracking:** the policy covers 16.05 cells in 20 s, slightly more than the
  ideal-tracked kinematic reference (14.9 validation, 15.5 final) because its actual path
  and speed differ from the reference while still following the oracle commands tightly
  (lin error ~0.09 m/s, ang error ~0.05 rad/s). Coverage ratio >1 is possible under the
  nearest-unvisited oracle and is reported with absolute unique cells (not aggregated
  across episodes).
- **Failed configurations (honest negatives):**
  - exp001: stationary during turn-in-place; video `output/exp001/video.mp4` verified
    (unique 1/375, speed 0.029 m/s, no fall); validation best-available 9/14+0/3 gates.
  - exp002: turning-only; video `output/exp002/video.mp4` verified (unique 1/375, speed
    0.020 m/s, no fall). Validation model_550: 8/14 arena + 2/3 diagnostic gates;
    lin error 0.780 m/s, ang error 0.087 rad/s, mean speed 0.038 m/s, stationary 18/20,
    unique cells 1.05, coverage ratio 0.074, fall rate 0.05, collision episode fraction
    0.15, collision duration mean 0.447 s, stance 1.00/0.96/0.97/0.94, gait pass 1.0,
    diagnostic falls 0/12 (diag lin error 0.622 m/s).
  - exp003: turning/stationary-only; video `output/exp003/video.mp4` verified (unique 1/375,
    speed 0.011 m/s, no fall). Validation model_300: 8/14 arena + 1/3 diagnostic gates;
    lin error 0.382 m/s, ang error 0.483 rad/s, mean speed 0.011 m/s, stationary 20/20,
    unique cells 1.0, coverage ratio 0.070, fall rate 0.0, collision fraction 0.0, stance
    1.00/1.00/1.00/1.00, gait pass 1.0, diagnostic falls 0/12 (diag lin 0.605, ang 0.213).
  - These failures are due to reward/observability interactions, not oracle or physics
    faults; the fixes were one focused change per independent from-scratch experiment.

## 9. Video and provenance

- `output/exp004/video.mp4`: SHA-256 in `best/video_reference.json` / provenance; 20.0 s,
  600 frames, 1280×720, 30 FPS, H.264 yuv420p, full decode; strictly increasing simulation
  timestamps and monotonic capture times; checkpoint SHA-256 matches `best/policy.pt`;
  recording seed map 9000/start 9100; actual policy simulation, no reset/teleport/editing.
  `video_verification.json`: `all_ok=true`.
- `output/exp004/video_provenance.json`, `map.json`, `trajectory.json`,
  `video_metrics.json`, `video_contact_sheet.png`. Metadata: no fall; 15/375 unique cells;
  mean speed ~0.60 m/s (path length 12.0 m, lin error 0.087 m/s, ang error 0.054 rad/s);
  contact sheet shows upright four-leg travel near orange obstacles and walls. `best/video_reference.json` points to the verified file and hashes.

## 10. Artifacts and reproducibility

- Selected: `best/policy.pt`, `best/policy_config.json`, `best/metrics.json`,
  `best/params/{agent,env}.yaml`, `best/sha256.txt`, `best/video_reference.json`.
- Per experiment: `output/exp001..exp004/{REPORT.md, config/, logs/, checkpoints/,
  evaluation/, state.json, video.mp4, video_provenance.json, video_verification.json,
  map.json, trajectory.json, video_contact_sheet.png}`; raw RSL-RL runs under
  `logs/rsl_rl/go2_v5_2/<run>/` (checkpoints, TensorBoard events, params, run.json).
- Protocol and qualification: `evaluation_protocol/{protocol.json,
  oracle_qualification.json}`; arena spec `configs/arena_spec.json`;
  `output/results.csv` covering every configuration including failures.
- Root docs: `README.md`, `PROGRESS.md`, `EXPERIMENT_LOG.md`, `RESEARCH_SOURCES.md`,
  `FINAL_REPORT.md`, `state.json`.
- Reproduce (all caches/GPU UUID handled by `scripts/env.sh`):
  ```bash
  source scripts/env.sh
  python scripts/qualify_oracle.py
  export GO2_V52_MAP_POOL=64 GO2_V52_LIN_CMD_GATE=0.10 GO2_V52_TRACK_LIN_WEIGHT=1.5 \
    GO2_V52_TRACK_ANG_WEIGHT=1.5 GO2_V52_ANG_GATE_SPEED=0.10 GO2_V52_ANG_LIN_STD=0.5 \
    GO2_V52_HEADING_CURRICULUM_ITERS=800 GO2_V52_HEADING_START_RAD=0.30 \
    GO2_V52_START_CLEARANCE=0.60 GO2_V52_RESET_ROOT_Z=0.42
  bash scripts/run_train.sh --run_timestamp exp004_main --max_iterations 2000 --num_envs 4096 --seed 42
  python scripts/evaluate.py --checkpoint best/policy.pt --mode validation --output /tmp/val.json
  python scripts/evaluate.py --checkpoint best/policy.pt --mode final --output /tmp/final.json
  python scripts/record_video.py --checkpoint best/policy.pt --output_dir output/exp004_repro
  python scripts/verify_video.py --video output/exp004_repro/video.mp4
  ```
  Same-run resume (only if interrupted, identical config):
  `bash scripts/run_train.sh --run_timestamp exp004_main --checkpoint logs/rsl_rl/go2_v5_2/exp004_main/model_<k>.pt --max_iterations <remaining> --num_envs 4096 --seed 42`.

## 11. Autonomy, stopping condition and limitations

- All scientific choices (arena/oracle implementation, reward changes after exp001–exp003
  diagnostics, early stopping, curriculum, checkpoint selection) were made autonomously
  by the agent. Human input was limited to the task specification, read-only v5/v5.1
  references and environment setup; no intermediate scientific approval or paid visual
  critique was used.
- Stopping condition: exp004 meets all predeclared locomotion, safety, coverage and gait
  criteria on validation and untouched final holdout; remaining training budget is 0.115
  GPU-h and no further training is required. Awaiting human review.
- Limitations: simulation-only one Go2 asset/flat floor/nominal Newton physics; stock
  self-collisions disabled (geometric front-limb interference only); no vision, map,
  obstacle or visited-mask observations in the actor, so obstacle avoidance relies on
  oracle commands and proprioceptive feedback, not learned perception or planning;
  coverage reward is auxiliary and partially observable; fixed 64-map training pool with
  random starts; only seed 42 for the successful configuration; no generalization claim to
  other robots, real hardware, push disturbances, rough terrain, or other arenas; energy
  is a 50 Hz mechanical proxy, not electrical energy; mild gait asymmetry (RL lower
  stance, RR higher) remains.
