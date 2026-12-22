# EXPERIMENT LOG — AutoRobot v5.2

Autonomous decisions and results are recorded chronologically. All times local
(+03:00) on 2026-12-21 unless noted. Human intervention: none during design, training or
evaluation; only the task specification and the read-only v5/v5.1 references were provided.

## 1. Reference inspection (read-only v5 and v5.1)
- Read v5 `FINAL_REPORT.md`, `README.md`, `RESEARCH_SOURCES.md`, effective configs and local
  source (`env_cfg.py`, `mdp.py`, `agents.py`, `tasks.py`, `eval_lib.py`, `evaluate.py`,
  `record_videos.py`, `verify_videos.py`, `policy.py`).
- Read v5.1 `FINAL_REPORT.md`, `configs/config_diff_v5_to_v51.md`, `configs/energy_grid.md`,
  `configs/selection_rule.md`, `configs/experiment_v51.yaml` and source diff.
- Key evidence taken into design:
  - v5 PPO: 4096 envs, 3000 iters (~0.38 GPU-h), MLP [512,256,128] ELU, 48-d obs, 12-d
    joint-position actions scale 0.25 rad, 50 Hz control, 20 s train episodes, 15 reward
    terms; 20/20 flat evaluation passes with 0 falls but RL hind foot never loaded in the
    inspected seed-42 policy.
  - v5.1: adding `-lambda * sum |tau_applied * qdot|` lowered mechanical work at lambda 5e-3
    but mirrored the unloaded hind-leg defect; zero-penalty seed-43 control also showed an
    unloaded hind leg. Seed effects large; 5e-3 not an appropriate default.
  - Decision: start exp001 at **zero** additional mechanical-power penalty; address limb
    non-participation with a targeted contact-rate floor and a predeclared gait gate.

## 2. Design decisions before candidate training
- **Arena**: interior [-10,10]^2 m, 400 cells of 1x1 m; exactly 10 kinematic rigid boxes
  0.5x0.5x1.0 m (10 kg, friction 0.8/0.6, restitution 0) + 4 kinematic walls 1.0 m tall,
  0.25 m thick, inner faces at ±10 m. Kinematic bodies lifted 5 mm above the floor plane
  to avoid meaningless static-ground contacts; negligible vs. 0.4 m robot and still solid
  for perimeter/obstacle collisions.
- **Map sampling**: deterministic PCG64 rejection sampling from explicit seeds; obstacle
  centres uniform in [-8.75,8.75]^2 (>=1.0 m edge-to-wall gap), pairwise AABB edge gap
  >=1.0 m; reject unless every eligible cell is passable and reachable with 0.48 m
  inflation (=0.38 m footprint + 0.10 m margin), then precompute all-pairs 8-grid path
  distance / next-hop tables.
- **Coverage cells**: a cell is eligible iff its interior does not overlap an obstacle
  footprint; initial cell credited once without reward; first-visit reward weight +2.0/s
  (0.04 per cell at 50 Hz), zero revisit reward. Oracle visits on actual robot base centre.
- **Oracle**: frozen vectorized nearest-unvisited planner, target score
  `distance - 2.5 * unvisited_neighbour_count`, forward-only `vx in [0,0.9]`, `vy=0`,
  `omega in [-0.8,0.8]`, slew 1.5 m/s² and 4.0 rad/s², 1 m waypoint following, 2.5 s replan,
  actual-pose feedback, never writes robot/simulator state.
- **Policy interface**: unchanged v5 48-d proprioceptive actor (base velocity, angular
  velocity, projected gravity, command, joint pos/vel, last action); critic also uses the
  same 48-d policy group (no privileged critic). No map/vision/visited input.
- **Rewards**: v5's 15 terms unchanged; added coverage (+2.0), filtered obstacle/wall
  collision (-3.0/s at >1 N), limb-participation penalty (-12.0/s on sum of per-foot
  contact-rate deficits below 0.08 EMA floor, tau=1 s, only when command active), optional
  nonlinear excess-power term at weight 0.0 (P0=50 W, P_scale=50 W).
- **Training**: 4096 envs, 64-map pool (seed 1000..1063, env i uses i mod 64), random
  passable start cell and random heading every episode, no curriculum (all episodes use the
  specified ten-obstacle arena), 2500 PPO iterations, seed 42, checkpoint every 50.
- **Frozen protocol**: `evaluation_protocol/protocol.json`; 20 validation episodes, 20
  separate final episodes, common recording seed map 9000 / start 9100; gates:
  fall rate <=0.05, collision episode fraction <=0.50, mean collision duration <=0.20 s,
  mean lin error <=0.30 m/s, mean ang error <=0.20 rad/s, mean speed >=0.25 m/s, zero
  stationary episodes, gait pass fraction >=0.90, each foot mean stance >=0.10, coverage
  ratio >=0.40, unique cells >=5.0, plus open-plane diagnostic gates.

## 3. Implementation and pre-training validation
- Wrote robot-agnostic `arena_layout.py` / `oracle.py` and Go2-specific `go2_mdp.py` /
  `go2_env_cfg.py`; Go2 obstacle contact uses Newton shape-level contact sensors filtered
  against obstacle/wall shapes (plus four foot-specific sensors) so ground contact is total
  foot force minus obstacle/wall force vector.
- Oracle qualification (`scripts/qualify_oracle.py`, CPU, 31.5 s): 105 maps (64 training,
  20 validation, 20 final, recording) — all have exactly 10 obstacles, min obstacle-obstacle
  edge gap 1.007 m, min obstacle-wall gap 1.002 m, eligible cells mean 377.8, zero
  inflation-unreachable eligible cells, all connected. Kinematic reference: validation 0
  collisions / 20 episodes, mean 13.90 new cells (range 7–18), mean unique ~14.90, min
  clearance 0.033 m; final 0 collisions, mean 14.55 new cells, min clearance 0.030 m;
  recording seed 0 collisions. Coverage bookkeeping replay OK. Straight/turn command
  feasibility (bounds + slew) OK. See `evaluation_protocol/oracle_qualification.json`.
- Smoke checks (headless, GPU 5080):
  - `scripts/probe_env.py` confirmed 48-d obs, 12-d action, finite tensors, 19 reward terms,
    oracle command update after reset, finite solver without missing-constraint warnings.
  - Initial smoke found and fixed a quaternion-layout bug (state tensors use xyzw; writing
    wxyz made robot roll ~60° and terminate). Re-smoke showed identity gravity and no
    spurious termination.
  - `scripts/probe_contact.py`: robot placed at a cell centre 0.06 m outside an obstacle
    edge did not touch it; forced base-centre overlap with obstacle 0 produced 364,591 N
    filtered obstacle contact on step 1 and foot obstacle contacts later, confirming solid
    kinematic colliders and working shape-filtered sensors. Forced overlap was a smoke test
    only, never an episode.
  - Evaluation smoke on 2-iteration random checkpoint: 2 episodes ran 20 s, stationary
    (speed 0.011 m/s, unique 1, lin error 0.011, ang error 0.795) -> correctly failed
    stationary/tracking/coverage gates; open-plane diagnostics ran 4 scenarios x 3 seeds.
  - Video smoke: 600 frames, 1280x720, 30 FPS, 20 s, H.264 yuv420p, full decode, monotonic
    timestamps, checkpoint hash verified (`all_ok=true`); frame 0 inspected visually (robot
    and obstacle visible; camera later adjusted slightly closer/lower).
- Throughput benchmarks: 256 envs ~0.47–0.54 s/iter; 1024 ~0.60 s/iter 1.3 GB; 2048
  ~0.75 s/iter 2.2 GB; 4096 with njmax=256/nconmax=128 ~0.99 s/iter 3.7 GB. Chose 4096.

## 4. exp001 — zero extra energy penalty + coverage/collision/limb terms (seed 42)
- Hypothesis, config and reasoning: `output/exp001/config/exp001_config.yaml`.
- **Attempt 1 (12:01:24 start) — failed at ~iteration 43 (81 s wall)**:
  Newton printed `nefc overflow - please increase njmax to 316`, then policy observations
  became NaN and RSL-RL aborted. Root cause: solver constraint capacity 256/128 too small
  for early flailing contacts with 14 arena colliders. This is an infrastructure/numerical
  failure, not a policy outcome. Preserved raw log/GPU log and raw run directory; no
  scientific hyperparameter was changed.
- **Fix**: raised `newton_mjwarp.solver_cfg.njmax/nconmax` to 1000/300 (stock Isaac Lab
  rough-task capacity; physics model and coefficients unchanged). Post-fix 4096-env 5-iter
  benchmark: 1.15 s/iter, 4.6 GB peak VRAM, ~85k env steps/s, no overflow.
- **Attempt 2 (12:03:51 start)** launched with same exp001 configuration, timeout 3300 s,
  checkpoints every 50 iterations in `logs/rsl_rl/go2_v5_2/exp001_main`. Expected ~48 min.
- **Attempt 2 completed normally**: rc=0, wall 2819 s (0.783 GPU-h), training time 2798.7 s,
  2500/2500 iterations, peak sampled VRAM 4597 MiB, max GPU temperature 66 °C, max
  utilization 75%. Final training metrics (time-normalized reward terms per second):
  mean reward 31.90, mean episode length 985.96/1000, error_vel_xy 0.0589 m/s,
  error_vel_yaw 0.7851 rad/s, coverage_first_visit 0.0000, obstacle_collision 0.0000,
  limb_participation -0.0280, time_out 0.9822, bad_orientation 0.0178.
- **Diagnosis of exp001 (negative result)**: training curves show the policy collapsed by
  ~iteration 200: error_vel_yaw rose from 0.47 (iter 100) to 0.77–0.82 and stayed there,
  coverage reward remained exactly 0 for all 2500 iterations, and episode length jumped to
  ~900–990. `scripts/evaluate.py` custom probe on model_2499 (maps 5000–5003, starts
  6000–6003, plus 12 diagnostics) confirmed: arena speed 0.033 m/s, unique cells 1,
  angular velocity error 0.763 rad/s, 0 falls, 0 collisions, gait passes 3/4 episodes
  (one episode RL stance 0.07); all 12 open-plane diagnostic episodes fell (straight slow
  lin err 0.351, straight fast 0.693, turns ~0.7–0.9). Root cause: the oracle commands
  pure in-place turns (`vx=0`, `omega!=0`) whenever heading error exceeds 0.6 rad. The
  stock ungated linear tracking kernel then pays the full +1.5/s linear reward for standing
  still, while any forward motion during the turn is penalized. Standing therefore yields
  ~1.45/s linear + 0.44/s angular reward minus ~0.3/s penalties, and PPO converged to this
  stationary/local-optimum behavior instead of learning to turn in place. This is a policy
  tracking failure (stationary reward exploitation), not an oracle qualification failure or
  a solver issue.
- **Action**: exp001 is recorded as a failed configuration (preserved; no retraining of the
  same config). exp002 was launched as an independent from-scratch configuration with one
  focused reward-design change (below).

## 5. exp002 — remove turn-in-place standing local optimum (seed 42)
- Hypothesis/config: `output/exp002/config/exp002_config.yaml`.
- Changes vs exp001 (all else identical, frozen protocol unchanged):
  1. `track_lin_vel_xy_exp` kernel multiplied by `clamp(||cmd_xy||/0.10, 0, 1)`: zero
     linear tracking reward during pure turn-in-place commands, full stock kernel for
     forward commands >= 0.10 m/s.
  2. `track_ang_vel_z_exp` weight 0.75 -> 1.5 so tracking the commanded yaw rate is the
     only profitable behavior during turn-in-place phases. Standing during a turn now
     earns ~0.12/s angular minus ~0.3/s penalties (negative), while turning correctly can
     earn up to 1.5/s plus access to forward tracking + coverage.
- Implemented via env vars `GO2_V52_LIN_CMD_GATE` (0 default = exp001-equivalent) and
  `GO2_V52_TRACK_ANG_WEIGHT`; new local term `go2_mdp.track_lin_vel_xy_exp_cmd_gated`.
- **exp002 launched 13:00:22** (4096 envs, 2500 iters, seed 42, timeout 3300 s).
- **exp002 attempt 1 failed at ~iteration 42 (110 s wall)** with non-finite policy
  observations (NaN robot state in the oracle cell lookup) during early random flailing.
  No solver overflow message was printed; exp002's last 10 iterations had all episodes
  terminating by `bad_orientation` under the new reward (feasible early exploration).
  Log/GPU samples/raw run preserved as `train_attempt1_nan.log`,
  `gpu_monitor_attempt1.csv`, `logs/rsl_rl/go2_v5_2/exp002_main_attempt1_nan`.
- **Infrastructure fix (no reward/PPO/physics change)**: training-start regularization to
  avoid initial foot penetration / extreme contact states: sample start cell centres with
  >=0.60 m clearance (`GO2_V52_START_CLEARANCE=0.60`), reset root z 0.42 m, joint reset
  scale range 0.8–1.2 instead of stock 0.5–1.5. Evaluation/video remain exact default
  pose at root_z 0.40; frozen protocol unchanged.
- **exp002 attempt 2 launched 13:03:09** with identical reward/PPO config and those start
  conditions, timeout 3300 s.
- **exp002 attempt 2 stopped early at iteration 578 (760 s wall, rc=0) after diagnosis**:
  by iteration ~160 the policy learned near-perfect in-place yaw tracking (`error_vel_yaw`
  ~0.10–0.16 rad/s, angular tracking reward ~1.37/s) but did not translate: `error_vel_xy`
  ~0.81–0.84 m/s, coverage_first_visit reward ~0.0001, action std decayed to 0.21, mean
  reward ~24–25. Custom 2-episode probe on `model_500` (maps 5000/5001, starts 6000/6001,
  no diagnostics, exp002 reward env vars): speed 0.01 / 0.03 m/s, unique cells 1/1,
  angular error 0.026 / 0.704, lin error 0.874 / 0.651, 0 / 867 collision steps, gait
  pass on episode 1, RL stance 0.54 on episode 2. Diagnosis: a turning-only local optimum
  — with random initial headings the policy learned to spin/track yaw first and never
  discovered forward walking; forward-walking discovery in v5 occurred around iterations
  500–800 only when forward commands were always present. A safe SIGINT was sent to the
  training process; no orphan processes remain. Last saved checkpoint `model_550.pt` used
  for the required video (`output/exp002/video.mp4`, verified `all_ok=true`, 20 s, 600
  frames, robot turns/steps in place, coverage 1/375, no fall). exp002 validation of
  model_550 is pending (run after exp003 training to avoid GPU contention).

## 6. exp003 — exp002 reward + training-only initial-heading curriculum (seed 42)
- Hypothesis/config: `output/exp003/config/exp003_config.yaml`.
- Same arena, oracle, protocol, PPO, seed, map pool, start regularization and exp002 reward
  (gated linear kernel, angular weight 1.5, coverage +2.0, collision -3.0, limb -12.0,
  energy weight 0). Training-only curriculum: initial heading error relative to the first
  oracle waypoint direction is sampled uniformly in ±0.30 rad at iteration 0 and the bound
  widens linearly to ±π over the first 800 PPO iterations (24 control steps/iter = 19200
  common steps). Iterations 800–2199 therefore train with fully uniform random headings;
  no map or obstacle simplification is used at any stage. The oracle command stream and
  evaluation protocol are unchanged; deterministic evaluation still uses the protocol's
  uniform random start headings.
- Purpose: let PPO learn forward walking first (as in v5, where error_xy fell from ~0.58
  at iter 500 to ~0.10 by iter 800) and then add turning, collision avoidance and coverage
  under full random headings, avoiding both exp001's standing trap and exp002's
  turning-only trap.
- **exp003 launched 13:16:28** (4096 envs, 2200 iters, seed 42, timeout 2700 s). At iter 17
  coverage_first_visit reward was already non-zero (0.0025/s) and error_xy 0.60 — an early
  sign that forward motion was being attempted.
- **exp003 stopped early at iteration 326 (412 s = 0.114 GPU-h, rc=0)** after diagnosis at
  iter 303: the policy had again converged to turning-only — `error_vel_yaw` 0.154,
  `error_vel_xy` 0.824, linear tracking reward 0.067/s, angular tracking reward 1.106/s,
  coverage_first_visit 0.0000, obstacle collision 0.0000, action std 0.27. Heading
  curriculum alone did not prevent it: because the oracle commands nonzero yaw rate
  (proportional to heading error) even while `vx>0`, a policy can keep creating heading
  error by spinning and harvest the 1.5-weighted angular reward without translating.
  Preserved `logs/rsl_rl/go2_v5_2/exp003_main` (last checkpoint model_300), no validation or
  video (early failed run).

## 7. exp004 — angular progress gate + heading curriculum + gated linear tracking (seed 42)
- Hypothesis/config: `output/exp004/config/exp004_config.yaml`.
- Same as exp003 (gated linear kernel, angular weight 1.5, heading curriculum 0.30 rad → π
  over 800 iters, start regularization, arena/oracle/physics/PPO/protocol unchanged) with
  one additional reward gate: `track_ang_vel_z_exp_cmd_progress_gated`:
  - pure turn-in-place phase (`||cmd_xy|| <= 0.10`): stock angular kernel unchanged, linear
    kernel is zero;
  - forward phase (`||cmd_xy|| > 0.10`): angular kernel multiplied by
    `exp(-||v_xy - cmd_xy||² / 0.5²)`, the same exponential linear-progress kernel.
  Thus spinning in place while a forward command is active earns almost no angular reward;
  translation unlocks both linear (1.5) and angular (1.5) tracking plus coverage.
- Pre-launch smoke (`logs/probe_exp004_config.log`): env config active reward functions
  confirmed `track_lin_vel_xy_exp_cmd_gated` and
  `track_ang_vel_z_exp_cmd_progress_gated`, heading-curriculum start command
  `(vx=0.03, wz=0.08)` at first step, no term errors.
- **exp004 launched 13:23:58** (4096 envs, 2000 iters, seed 42, timeout 2600 s).
- Budget after launch: used 1.259 GPU-h + exp004 max 0.722 GPU-h = 1.981 GPU-h ≤ 2.0.
- **exp004 mid-training checks**:
  - iter 205 (13:28): mean reward 2.79, episode length 132 (still falling often),
    error_xy 0.208, error_yaw 0.174, lin reward 0.139/s, ang reward 0.139/s,
    coverage reward 0.0039/s, action std 0.28 — forward motion being learned, no
    turning-only collapse.
  - iter 505 (13:34): mean reward 33.40, episode length 961.8/1000, error_xy 0.149,
    error_yaw 0.142, lin reward 1.16/s, ang reward 1.18/s, coverage reward 0.028/s
    (0.028/s × 20 s / 0.04 per cell ≈ 14 new cells/episode), obstacle collision 0.0000,
    limb penalty -0.018/s, action std 0.33. Walking + turning + coverage are all active.
  - Full uniform random heading begins after iter 800; training continues to 2000 iters.
  - iter 907 (13:41, after full random heading stage): mean reward 35.41, episode length
    982.6/1000, error_xy 0.126, error_yaw 0.142, lin reward 1.169/s, ang reward 1.235/s,
    coverage reward 0.0289/s, obstacle collision 0.0000, limb penalty -0.0186/s,
    action std 0.34. No regression when full random headings were introduced.
- **exp004 completed normally**: rc=0, wall 2255 s (0.626 GPU-h), training time 2231.45 s,
  2000/2000 iterations. GPU: peak sampled VRAM 4599 MiB, max temp 66 °C, max util 80%.
  Final training metrics: mean reward 36.48, mean episode length 978.93/1000,
  error_vel_xy 0.1237 m/s, error_vel_yaw 0.1426 rad/s, track_lin reward 1.2036/s,
  track_ang reward 1.2443/s, coverage_first_visit 0.0291/s, obstacle_collision 0.0000/s,
  limb_participation -0.0208/s, energy term weight 0, action std 0.34, time_out 0.9583,
  base_contact 0.0000, bad_orientation 0.0417.
- **Cumulative training budget: 1.885 GPU-h of 2.0 (0.12 + 0.783 + 0.031 + 0.211 +
  0.114 + 0.626), remaining 0.115 GPU-h.** Evaluation/video GPU time is separate.
- Launched frozen validation sweep for exp004 checkpoints 500, 1000, 1500, 1999 at ~14:02
  (4 processes in parallel on the RTX 5080, evaluation budget separate).

## 8. Final validation, selection, video and untouched holdout
- exp004 validation sweep completed 14:10 (`output/exp004/evaluation/validation_summary.json`):
  - iter 500: failed (12/14 + 3/3; ang error 0.231, 4 stationary, cov ratio 0.773)
  - iter 1000: passed (14/14 + 3/3; fall rate 0.05, collision ep frac 0.05, lin 0.101,
    ang 0.055, unique 15.6, cov ratio 1.067, E/m 89.3)
  - iter 1500: passed (14/14 + 3/3; lin 0.102, ang 0.054, unique 15.6, cov ratio 1.054,
    E/m 87.0)
  - iter 1999: passed (14/14 + 3/3; 0 falls, 0 collisions, lin 0.090, ang 0.054,
    unique 16.05, cov ratio 1.103, stance 0.635/0.469/0.356/0.700, gait pass 1.0,
    E/m 88.84) → **selected by predeclared rule (highest coverage ratio)**.
- Selected checkpoint copied to `output/exp004/checkpoints/model_1999_selected.pt`
  (SHA-256 `47180e7bf2a53b8c7bf09d85118b312f34661de59e184046521e5b69cb485938`) and
  `best/policy.pt`.
- Video recorded 14:11 from the selected checkpoint at predeclared map 9000/start 9100:
  600 frames, 1280x720, 30 FPS, 20.0 s, H.264 yuv420p, verified `all_ok=true`; no fall;
  15/375 unique cells (14 new); mean speed 0.600 m/s; lin error 0.087 m/s; ang error
  0.054 rad/s; contact sheet inspected — upright four-leg travel around obstacles/wall.
- **Untouched final holdout** (maps 7000–7019, starts 8000–8019) evaluated ONCE at 14:11–14:15
  from `model_1999_selected.pt`: **all 14/14 arena + 3/3 diagnostic gates passed**;
  0/20 falls, 0/20 collision episodes, 0 N obstacle contact; lin error 0.0883 m/s,
  ang error 0.0528 rad/s, mean speed 0.611 m/s, unique cells 16.05 ± 2.50 [11, 21],
  coverage ratio 1.035 ± 0.131, stance 0.633/0.468/0.361/0.698, gait pass 20/20,
  work/m 87.29 J/m, diagnostics 0/12 falls (lin 0.1127, ang 0.0455). No checkpoint
  replacement or tuning after seeing these results.
- Failed-config validation and videos completed 14:15–14:21:
  - exp002 model_550: 8/14 + 2/3 gates; lin error 0.780 m/s, ang 0.087, speed 0.038,
    unique 1.05, cov ratio 0.074, fall 0.05, collision ep frac 0.15, collision duration
    mean 0.447 s, stance 1.00/0.96/0.97/0.94, gait pass 1.0, stationary 18/20, diag falls
    0/12 (diag lin 0.622). Video `output/exp002/video.mp4` verified (1/375, speed 0.020,
    no fall).
  - exp003 model_300: 8/14 + 1/3 gates; lin 0.382, ang 0.483, speed 0.011, unique 1.0,
    cov ratio 0.070, no falls/collisions, stance all ~1.0, stationary 20/20, diag falls
    0/12 (diag lin 0.605, ang 0.213). Video `output/exp003/video.mp4` verified (1/375,
    speed 0.011, no fall).
- Populated `best/` (policy, config, params, metrics, video reference, hashes),
  `output/results.csv`, `FINAL_REPORT.md`, per-experiment REPORT.md/state.json, root
  README/PROGRESS/state.json. Final training budget used: 1.885 GPU-h of 2.0; no further
  training. All background processes finished; no orphan processes. Stage: complete,
  awaiting human review.

---

# EXTENDED CAMPAIGN LOG (appended after human review; original entries preserved)

## 9. Extension authorization and setup (2026-12-21 14:40–14:47)
- Human reviewed exp001–exp004 reports/videos; only exp004 demonstrates satisfactory
  functional walking. Extension authorized: cumulative training budget 2.0 -> **4.0 GPU-h**;
  previous campaign used **1.885 GPU-h**, remaining **2.115 GPU-h**. No accounting reset.
- Pre-proceeding checks: read FINAL_REPORT/PROGRESS/EXPERIMENT_LOG/state/RESEARCH_SOURCES/
  protocol; inspected exp004 effective dumped `env.yaml`/`agent.yaml` (func names
  `track_lin_vel_xy_exp_cmd_gated`, `track_ang_vel_z_exp_cmd_progress_gated`, weights
  1.5/1.5, gate_speed 0.1, lin_std 0.5, coverage 2.0, limb -12.0, energy 0, joint reset
  0.8-1.2); verified `output/exp004/checkpoints/model_1999_selected.pt` and `best/policy.pt`
  SHA-256 `47180e7bf2a53b8c7bf09d85118b312f34661de59e184046521e5b69cb485938`; confirmed
  no active training/evaluation processes.
- Archived original campaign (`archive/original_campaign_20261221/`): best/, root reports,
  state, protocol/qualification, arena spec, results.csv, exp001-004 REPORT.md.
- Froze `evaluation_protocol/extension_protocol.json` (`v5.2-extension-1`) **before any
  extension training or new holdout inspection**:
  - Stage A long-horizon: 10 episodes, 600 s, maps 11000–11009, starts 12000–12009,
    predeclared recording scenario episode 0 (map 11000/start 12000).
  - Stage B: exp005 seed 43, exp006 seed 44, exact exp004 replication, 2000 iters;
    validation candidates 500/1000/1500/1999; historical final benchmark is the original
    final scenarios (no longer a holdout).
  - Stage C: exp007 refinement, seed 42 default, hypothesis/config frozen before launch.
  - New independent holdout: 20 episodes, maps 15000–15019, starts 16000–16019, 20 s,
    original gates unchanged, never inspected before selection.
  - Selection rule: mandatory original gates + functional non-degradation + convincing
    predeclared improvement (gait symmetry index or energy/stability target); default
    retain exp004 if none qualifies.

## 10. Stage A — long-horizon qualification and evaluation of exp004
- Oracle qualification (`scripts/qualify_long_horizon.py`, CPU 33.3 s):
  `output/exp004/long_horizon/oracle_qualification_long.json`.
  - 10 long maps valid, eligible 372–384. Kinematic reference (existing oracle, no
    navigation changes) covers 315–339 cells (82.9–89.4%, mean 85.56%), 0 collisions,
    revisits mean 167.5, path 361–398 m, mean speed 0.60–0.66 m/s, min clearance 0.006 m.
  - Reachability: every episode continued selecting reachable unvisited cells; mean times
    to 25/50/75% coverage 135.8/279.8/487.6 s (10/10 episodes each); 90%/100% reached by
    0/10 episodes (max episode 339/379 = 89.4%). Coverage slows as remaining unvisited
    cells are farther apart; revisits rise, but no sustained trap: active-command
    stagnation longest run ≤13.9 s, zero runs ≥20 s; stationary longest run ≤3.94 s.
  - Complete coverage within 600 s is not achievable by the fixed oracle reference on
    these scenarios; post-completion no-target branch therefore not exercised (logic:
    target=-1 and command ramps to zero when no reachable unvisited cell remains).
- Policy long-horizon evaluation launched 14:46 (`scripts/evaluate_long_horizon.py`,
  10 batched envs, 600 s each, no timeout reset, fall freezes that episode's metrics;
  checkpoint exp004 model_1999; exp004 reward env vars only for reward logging, control
  unaffected). Early progress t=40 s: unique mean 29.4, 0 falls, lin err 0.092, ang err
  0.054, speed 0.58 m/s, GPU 479 MiB / 45% / 53 °C.
- **Long-horizon policy evaluation completed 15:02** (canonical rerun with telemetry/plots;
  scripts/evaluate_long_horizon.py, 10 batched envs, wall 594.65 s, evaluation time
  separate): 10/10 full 600 s, **0 falls, 0 collisions**, unique cells mean **337.7**
  [327, 345] = 86.3–92.0% (mean **89.65%**), 4/10 episodes reached 90% (ep0 580.0 s,
  ep4 574.7 s, ep7 586.7 s, ep9 588.6 s), 0/10 reached 100%; mean 25/50/75% times
  135.2/268.8/457.9 s; revisits mean 190.9; path 386.3 m; speed 0.646 m/s; lin error
  0.0852 m/s; ang error 0.0489 rad/s; work/m 82.92 J/m; stance FL/FR/RL/RR
  0.626/0.472/0.356/0.688; gait gate 10/10; longest moving no-contact run 1.18 s (RL);
  stationary longest run 0.26 s; active-command stagnation longest 13.2 s, zero runs
  ≥20 s; ratio vs kinematic reference mean 1.048 [0.965, 1.083]; mean power 53.37 W;
  base height 0.383 m, mean tilt 4.14°, max tilt 14.55°; zero filtered obstacle contact
  force. Plots (coverage-vs-time and top-down trajectories for all 10 episodes, per-episode
  and combined) in `output/exp004/long_horizon/plots/`; telemetry
  `policy_long_telemetry.npz`; report `output/exp004/long_horizon/REPORT.md`.
  - First-pass identical evaluation gave unique mean 339.5 (0.5% difference) while other
    GPU jobs ran concurrently; canonical rerun used for all reported numbers.
  - Interpretation: sustained locomotion succeeds over 600 s; remaining coverage shortfall
    is a fixed-oracle/horizon navigation limitation (reference also fails to reach 90% in
    6/10 and 100% in 10/10), not a policy locomotion failure. Late-stage stagnation runs
    <14 s match the reference's longer trips between far-apart unvisited cells.
- **Long-duration video completed 15:07**: `output/exp004/long_horizon/video.mp4`, 18000
  frames, 600.0 s, 1280x720, 30 FPS, H.264 yuv420p, 75 MB; verified
  `long_video_verification.json` all_ok=true (decode, dimensions, FPS, frame count,
  duration, strictly increasing sim timestamps, monotonic capture times, checkpoint/video
  SHA-256); predeclared scenario episode 0 (map 11000/start 12000), no fall, 342/376 cells
  (90.96%), lin error 0.0854, ang error 0.0492, work/m 82.99, recording wall 813 s.
  Contact sheet inspected (upright four-leg walking around obstacles/walls throughout).
- **Stage B exp005 (seed 43) launched 14:55** via `scripts/launch_training_job.sh`:
  exact exp004 env overrides, fresh initialization, 4096 envs, 2000 iters, timeout 2900 s,
  budget check passed (used 1.885 / limit 4.0; job reserve 0.806 h <= remaining 2.115 h).
  Mid-training at iter 509: mean reward 26.99, episode length 877/1000, lin reward 1.01/s,
  ang reward 1.04/s, coverage reward 0.0239/s, error_xy 0.159, error_yaw 0.168, action std
  0.31, GPU peak 5.57 GB / 99% / 65 °C — qualitatively following exp004's walking/coverage
  emergence (somewhat behind exp004 at the same iteration). No early-stop condition.
- **exp005 completed 15:36**: wall 2532 s (0.7033 GPU-h; includes early contention with
  the long video), rc=0, 2000/2000 iterations, training time 2508.08 s. Fresh init,
  seed 43. Final training metrics: mean reward 35.49, episode length 961.25/1000,
  error_vel_xy 0.1196, error_vel_yaw 0.1450, lin reward 1.173/s, ang reward 1.220/s,
  coverage reward 0.0276/s, collision 0.0000, limb penalty -0.0185/s, action std 0.35,
  bad_orientation 0.0665, time_out 0.9335. GPU peak sampled 5566 MiB, max util 99%,
  max temp 66 °C. Programmatic config diff vs exp004: agent.yaml `/seed 42 -> 43`;
  env.yaml `/log_dir` and `/seed 42 -> 43` only — strict replication verified at the
  dumped-config level. Cumulative training used: **2.5883 GPU-h of 4.0**; remaining
  1.4117 GPU-h.
- **exp006 (seed 44, exact replication) launched 15:39** via launch_training_job.sh
  (timeout 2600 s; budget check passed: reserve 0.722 h <= remaining 1.4117 h). Running
  alone on the RTX 5080 at ~1.14 s/iter; no validation/eval processes concurrent.
- **exp006 completed 16:16**: wall 2270 s (0.6306 GPU-h), rc=0, 2000/2000 iters,
  training time 2248.21 s; fresh init seed 44. Final training metrics: mean reward 32.24,
  episode length 964.43/1000, error_vel_xy 0.1387, error_vel_yaw 0.1693, lin reward
  1.165/s, ang reward 1.159/s, coverage reward 0.0274/s, collision 0.0000, limb penalty
  -0.0208/s, action std 0.37, bad_orientation 0.0615, time_out 0.9385. GPU peak 4599 MiB,
  util 78%, temp 66 °C. Programmatic config diff vs exp004: agent `/seed 42 -> 44`;
  env `/log_dir` and `/seed 42 -> 44` only. **Cumulative training used: 3.2189 GPU-h of
  4.0; remaining 0.7811 GPU-h** (exp007 planned max timeout 2600 s = 0.7222 h fits).
- Both replication training runs completed 2000 iterations with training diagnostics
  comparable to exp004 (exp005 final mean reward 35.49, exp006 32.24, exp004 36.48;
  coverage rewards 0.0276/0.0274/0.0291 per s; collision penalties 0 for all).
- **Validation sweeps for exp005 and exp006 (8 checkpoints) launched 16:18** in two
  parallel batches of 4 on the RTX 5080; evaluation time accounted separately. exp007
  not launched until replication validation confirms adaptive priority and budget check.
- **Replication validation sweeps completed 16:36** (8 checkpoints, 20 episodes each):
  - **exp005 (seed 43)**: 3/4 checkpoints pass all gates (500 fails fall rate 0.15).
    **Selected model_1999** (highest coverage ratio among passing): 14/14 arena + 3/3
    diagnostic, 0 falls, 0 collisions, lin error 0.0845, ang error 0.0517, speed 0.5865,
    unique cells 15.1 [9,20], coverage ratio 1.032 [0.643,1.625], revisits 0.65, path
    11.73 m, stance FL/FR/RL/RR 0.719/0.458/0.332/0.735 (gait symmetry index 0.330,
    **more asymmetric than exp004's 0.255**), gait pass 1.0, work/m 96.92 J/m,
    diagnostics 0/12 falls (lin 0.1119, ang 0.0453). Checkpoint SHA-256
    `db85b24a…fa6ec041`. Replication of method: functionally successful, not symmetry.
  - **exp006 (seed 44)**: 2/4 checkpoints pass all gates (500 and 1000; 1500/1999 fail
    only diagnostic falls). **Selected model_500** by mandated highest-coverage-ratio rule:
    14/14 arena + 3/3 diagnostic, 0 falls, collision episode fraction 0.05 (1/20, mean
    collision duration 0.025 s), lin error 0.1138 (max episode 0.124) within functional
    limit 0.12, ang error 0.0541, speed 0.6239, unique cells 16.8 [9,22], coverage ratio
    1.143 [0.812,1.636], revisits 0.4, path 12.48 m, stance 0.647/0.594/0.573/0.600
    (**gait symmetry index 0.041**, far below exp004's 0.255), gait pass 1.0, work/m
    87.48 J/m, mean ground forces FL 37.8/FR 32.9/RL 40.2/RR 45.9 N (balanced), leg work
    FL 324.6/FR 337.6/RL 198.9/RR 224.2 J, max continuous moving no-contact run all
    <=0.22 s, base height 0.367 m, mean tilt 6.23°, diagnostics 0/12 falls (lin 0.1082,
    ang 0.0396; straight final lateral drift 0.49/0.71 m and yaw bias much smaller than
    exp004). Checkpoint SHA-256 `279c770c…8f10f82cd1`. Checkpoint 1000 also passed with
    even lower symmetry index 0.025 (not selected under the mandated replication rule).
- **Reproducibility conclusion**: both exp005 and exp006 replicate exp004's functional
  locomotion, coverage and zero-collision/few-collision training behaviour from scratch;
  seed 42/43 converge to asymmetric gaits, while seed 44 converges to a balanced gait by
  iteration 500. This is a large seed effect, not a failure of reproducibility.
- **Adaptive priority**: both replications succeed -> prioritize gait symmetry/quality as
  planned for exp007; exp006@500 already meets the predeclared convincing-improvement rule
  over exp004, so exp007 must show a lower validation symmetry index (best ranking) to be
  selected. Predeclared ranking addendum saved in extension_protocol before exp007 launch
  (validation-only data; new holdout not inspected).
- **Historical final benchmark** (original maps 7000–7019/starts 8000–8019) for
  exp005@1999 and exp006@500 launched 16:37 in parallel (evaluation time separate).
- **Historical final benchmark completed 16:42** (original scenarios, now historical
  benchmark, evaluation time separate):
  - exp005@1999: 14/14 arena + 3/3 diagnostics, 0 falls, 0 collisions, lin 0.0840,
    ang 0.0504, speed 0.610, unique 15.5 [11,19], coverage ratio 0.996, stance
    0.712/0.452/0.328/0.726 (symmetry index 0.329), gait pass 1.0, work/m 95.72 J/m,
    diagnostics 0/12 falls (lin 0.1117, ang 0.0455).
  - exp006@500: 14/14 + 3/3, 0 falls, 0 collisions, lin 0.1136, ang 0.0538, speed 0.627,
    unique 16.75 [12,21], coverage ratio 1.086, stance 0.644/0.594/0.569/0.597
    (**symmetry index 0.039**), gait pass 1.0, work/m 87.31 J/m, diagnostics 0/12 falls
    (lin 0.1082, ang 0.0396).
- **Adaptive research priority**: both replications succeeded -> prioritize gait quality /
  symmetry. exp006@500 already satisfies convincing improvement over exp004 (symmetry
  index ~0.041 vs 0.255, balanced forces/work, no falls, similar/better coverage, work/m
  ~87.5 J/m, only a slight lin-error increase still within functional limit). exp007
  (seed 42, explicit symmetry reward) remains the planned mechanistic test of whether
  reward shaping can induce a balanced gait on the originally asymmetric seed.

## 11. Stage C — exp007 refinement (gait symmetry reward, seed 42)
- Identified problem: exp004's four limbs participate but left-right asymmetry is large
  (validation stance 0.635/0.469/0.356/0.700; index 0.255; RL/RR ground forces 24/58 N;
  leg work RR ~1.6x RL; straight diagnostics lateral drift ~1 m), confirmed over 600 s.
- Mechanism: one new reward term `gait_symmetry = -0.6 * (|EMA_FL-EMA_FR| +
  |EMA_RL-EMA_RR|)` during forward commands (cmd_vx > 0.10, EMA tau 1 s of per-foot
  ground-contact indicator); pure turns excluded. Initial penalty at exp004 asymmetry
  ~0.31/s ≈ 11-12% of positive tracking. Everything else identical to exp004; no energy
  penalty; fresh init. Config frozen at `output/exp007/config/exp007_config.yaml`.
  Implementing env var `GO2_V52_SYMMETRY_WEIGHT=0.6` only adds the term when >0, so
  exp004/5/6 effective configs remain untouched.
- Predeclared acceptance: original gates + functional non-degradation + symmetry index
  <= exp004-0.05 and <=0.85x exp004; `improvement_ranking` addendum in extension protocol
  before exp007 launch: lowest validation symmetry index wins among convincing candidates
  (so exp007 must beat exp006@500's 0.041 to be selected). Estimated cost ~0.63-0.70
  GPU-h; remaining budget 0.7811 GPU-h; timeout 2600 s (0.722 h) fits.
- **exp007 launched 16:43** via launch_training_job.sh with EXTRA_ENV_FILE
  `output/exp007/config/extra_env.sh`; budget check passed (used 3.2189 / limit 4.0;
  reserve 0.7222 h <= remaining 0.7811 h). Log confirms reward table includes
  `gait_symmetry -0.6` (19 active terms). Expected finish ~17:22.
- **exp007 completed 17:20**: wall 2280 s (0.6333 GPU-h), rc=0, 2000/2000 iterations,
  training time 2255.27 s; fresh init seed 42. Final training metrics: mean reward 34.27,
  episode length 970.49/1000, error_vel_xy 0.1108, error_vel_yaw 0.1441, lin reward
  1.149/s, ang reward 1.216/s, coverage reward 0.0268/s, collision penalty -0.0001/s,
  limb penalty -0.0202/s, **gait_symmetry penalty -0.0992/s** (implied raw EMA L1
  asymmetry 0.0992/0.6 = 0.165, index ~0.083 vs exp004's ~0.255), action std 0.33,
  bad_orientation 0.0327, time_out 0.9673. GPU peak 4599 MiB, util 79%, temp 66 °C.
  Programmatic config diff vs exp004: **agent.yaml identical**; env.yaml differs only in
  `/log_dir` and the new reward entry `gait_symmetry` (weight -0.6, command_name
  base_velocity, ema_tau_s 1.0) — one focused mechanism as predeclared.
  **Cumulative training used: 3.8522 GPU-h of 4.0; remaining 0.1478 GPU-h** (no further
  full training run fits; training complete for the extension unless a tiny resume were
  needed, which it is not).
- **exp007 validation sweep launched 17:21** for 500/1000/1500/1999 with exp007 env vars
  (including GO2_V52_SYMMETRY_WEIGHT=0.6 for reward telemetry); 4 parallel processes,
  evaluation time separate.
- **exp007 validation sweep completed 17:29** (`output/exp007/evaluation/validation_summary.json`):
  - 500: fail (13/14+3/3, fall rate 0.10; symmetry index 0.1005)
  - 1000: pass 14/14+3/3; lin 0.090, ang 0.046, coverage ratio 1.146, unique 16.7,
    stance 0.741/0.544/0.559/0.629 (symmetry index 0.1333), work/m 109.41 J/m,
    0 falls, 0 collisions, diag falls 0 → **selected exp007 checkpoint by original
    highest-coverage-ratio rule**.
  - 1500: pass 14/14+3/3; lin 0.088, ang 0.053, cov ratio 1.067, index 0.1078, E/m 104.95.
  - 1999: pass 14/14+3/3; lin 0.077, ang 0.049, cov ratio 0.999, index 0.0468, E/m 103.98.
  - Outcome: the explicit symmetry reward reduced seed-42 asymmetry from exp004's 0.255 to
    0.133 (selected 1000) or 0.047 (1999) while all gates pass, but selected checkpoint
    work/m is 1.23x exp004 (> predeclared 1.20x energy safeguard), so not eligible under
    exp007 acceptance; exp007@1999 observation is not substituted post hoc (not the
    selected checkpoint, coverage ratio 0.999).
- **Extension selection saved 17:32 before any new-holdout evaluation**
  (`output/extension_selection.json`): candidates per predeclared rule = exp004@1999 ref
  (index 0.2547), exp005@1999 (0.3318, worse -> not improvement), exp006@500 (0.0402,
  0 falls, lin 0.1138<=0.12, ang 0.0541, cov ratio 1.143, unique 16.8, E/m 87.48<=88.84,
  diag falls 0, one collision episode 5% within gate -> eligible), exp007@1000 (0.1333
  but E/m 109.41 > 1.20x88.84=106.61 -> reject). **Selected final candidate:
  exp006 model_500 (seed 44)**, SHA-256 `279c770c…8f10f82cd1`, label
  `convincing_gait_symmetry_and_balance_improvement_with_functional_non_degradation`.
  exp004 remains immutable archived reference. New holdout not yet evaluated.
- **20 s videos for exp005@1999, exp006@500, exp007@1000 launched 17:33** on the original
  common recording scenario (map 9000/start 9100) using each selected checkpoint.
- **New independent holdout evaluated once 17:32–17:38** (maps 15000–15019, starts
  16000–16019; never inspected before selection; `output/exp004/evaluation/new_holdout_eval.json`,
  `output/exp006/evaluation/new_holdout_eval.json`):
  | metric | exp004 reference | exp006 selected |
  |---|---|---|
  | gates | 14/14 + 3/3 | 14/14 + 3/3 |
  | falls / collision episodes | 0 / 0 | 0 / 0 |
  | lin error mean [min,max] | 0.0893 [0.072,0.113] | 0.1128 [0.100,0.123] |
  | ang error mean | 0.0546 | 0.0529 |
  | speed | 0.604 | 0.633 |
  | unique cells [min,max] | 16.35 [10,23] | 16.85 [9,21] |
  | coverage ratio | 1.146 | 1.177 |
  | stance FL/FR/RL/RR | 0.634/0.469/0.353/0.698 | 0.642/0.593/0.571/0.592 |
  | gait symmetry index | 0.255 | **0.0354** |
  | mean ground forces (N) | 37.3/36.5/24.3/57.5 | 37.8/32.8/40.2/45.7 |
  | leg work (J) | 318.9/158.0/219.6/354.4 | 328.7/342.4/201.5/233.6 |
  | max no-contact run (s) | 0.20/0.48/0.86/0.20 | 0.18/0.26/0.22/0.24 |
  | gait pass | 1.0 | 1.0 |
  | work/m (J/m) | 88.12 | 88.12 |
  | diag falls / lin / ang | 0/12, 0.1126, 0.0457 | 0/12, 0.1082, 0.0396 |
  Selected exp006@500 is confirmed on the independent holdout: all gates pass, zero
  falls/collisions, higher coverage, equal work/m, ~86% lower left-right stance asymmetry,
  balanced forces/work, small linear-error increase still well within limits. No
  checkpoint replacement after holdout inspection.
- **exp007 historical final benchmark completed 17:38**: 14/14 + 3/3, 0 falls, 0
  collisions, lin 0.0899, ang 0.0460, unique 16.85, cov ratio 1.096, stance
  0.740/0.543/0.551/0.628 (index 0.1372), work/m 109.32 J/m, diag 0/12 falls (straight_fast
  lateral drift 2.45 m / yaw bias 0.385 rad — residual issue; slow straight 0.48 m).
- **20 s videos verified 17:31**: exp005 15/375 cells, speed 0.606, lin .083, ang .041,
  work/m 93.2, stance .73/.48/.29/.74, no fall; exp006 17/375, speed .622, lin .115,
  ang .054, work/m 87.8, stance .64/.59/.56/.60, no fall; exp007 17/375, speed .634,
  lin .084, ang .049, work/m 108.9, stance .74/.52/.57/.63, no fall. All `all_ok=true`.
- **Stage D supplementary diagnostics launched 17:41** (5 parallel processes): reused
  long-horizon benchmark for selected exp006@500 (`output/exp006/long_horizon/`) and
  gait diagnostics (foot slip during stance, front-limb geometric interference, hind-foot
  outward displacement) for exp004/1999, exp005/1999, exp006/500, exp007/1000 on the 20
  validation scenarios.
- **Stage D supplementary diagnostics completed 17:49–17:51** (`output/exp00X/evaluation/gait_diagnostics.json`):
  exp004 slip FL/FR/RL/RR 0.053/0.049/0.047/0.035 m/s, front-interference fraction 8.24%,
  front-foot y min 0.140 m, hind outward mean RL/RR −0.017/−0.124 m; exp005 0.051/0.047/0.050/0.036,
  3.36%, 0.166 m, −0.061/−0.117; **exp006 0.047/0.044/0.045/0.045, 0.01%, 0.220 m,
  −0.101/−0.119, hind p95 −0.032/−0.049 (no outward protrusion)**; exp007@1000
  0.051/0.064/0.040/0.032, 5.21%, 0.113 m, −0.091/−0.095. No front-foot crossing in any
  policy. exp006 has the best balance, lowest/equal slip and near-zero front interference.
- **exp006 reused long-horizon benchmark completed 17:51** (`output/exp006/long_horizon/`):
  10/10 full 600 s, 0 falls; unique mean 344.0 [336,352] = 91.32% [88.7,93.9%], 7/10 ≥90%,
  0/10 100%; coverage ratio 1.068 [0.991,1.114]; 25/50/75/90% mean times
  119.3/251.2/434.5/577.9 s; revisits 200.7; path 406.3 m; speed 0.677 m/s; lin 0.1129;
  ang 0.0506; work/m 84.72 J/m; mean power 57.37 W; stance 0.632/0.583/0.559/0.582,
  gait pass 10/10, max no-contact run ≤0.26 s; forces 37.5/33.0/40.6/45.7 N; leg work
  10.32/10.79/6.31/6.99 kJ; base height 0.368 m, mean tilt 5.60°, max 17.64°; stationary
  longest 0.20 s; stagnation longest 14.9 s, zero runs ≥20 s. **Collisions: 3/10 episodes
  brief contacts (92 steps total, ep4 69/ep5 16/ep7 7, 0.03% of episode-time, max force
  237.1 N, footprint clearance min −0.155 m)** vs exp004 0 collisions — new documented
  long-horizon robustness trade-off; all episodes completed with 89.6–93.9% coverage.
- **exp006 long video completed 17:55**: `output/exp006/long_horizon/video.mp4`, 18000
  frames, 600.0 s, 1280x720, 30 FPS, H.264, 74 MB; verified `long_video_verification.json`
  all_ok=true; predeclared episode 0 (map 11000/start 12000), no fall, 354/376 cells
  (94.1%), lin 0.1125, ang 0.0498, work/m 84.62, 0 collision steps, gait pass, stance
  0.633/0.585/0.561/0.579.
- **New independent holdout results are final** (not used to change selection): exp004 ref
  14/14+3/3, 0 falls, 0 collisions, lin 0.0893, ang 0.0546, unique 16.35, cov ratio 1.146,
  index 0.255, work/m 88.12; exp006 selected 14/14+3/3, 0 falls, 0 collisions, lin 0.1128,
  ang 0.0529, unique 16.85, cov ratio 1.177, index 0.0354, work/m 88.12; diagnostics
  exp004 0/12 falls (0.1126/0.0457), exp006 0/12 falls (0.1082/0.0396).
- **Final artifacts updated 18:05–18:20**: `best/` now exp006 model_500 (policy, params,
  config, metrics incl new holdout/long horizon/gait diagnostics, video references,
  verified video JSON, hashes); original exp004 best archived untouched; `output/results.csv`
  rewritten with exp001–exp007; `EXTENSION_REPORT.md`, `FINAL_REPORT.md` (extension summary
  prepended), `README.md`, `PROGRESS.md`, `RESEARCH_SOURCES.md`, `state.json`, per-experiment
  reports/states for exp005/6/7 and long-horizon reports written. All videos 20 s and long
  verified `all_ok=true`; no active training/evaluation/recording processes remain.
- **Extension complete**; stop and await human review. Cumulative training 3.8522 of
  4.0 GPU-h; extension evaluation/video process-wall ≈4.1 h (separate); no further budget
  extension requested.
