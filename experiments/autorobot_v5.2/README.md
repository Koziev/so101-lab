# AutoRobot v5.2 — Autonomous quadruped locomotion in a ten-obstacle arena

This workspace tests whether one autonomous coding/research agent can develop, train,
evaluate and iteratively improve a from-scratch Unitree Go2 locomotion policy that follows
a fixed map-aware coverage oracle through a randomized 20 m × 20 m arena with exactly ten
rigid 0.5 m × 0.5 m × 1.0 m obstacles and physical perimeter walls.

The policy receives only ordinary proprioception and the oracle's body-frame velocity
command `(vx, 0, omega_z)`; it does **not** receive obstacle maps, oracle paths, visited
masks or camera images. Vision, learned perception and novel path planning are out of
scope. Navigation/coverage code is robot-agnostic; Go2-specific assets, actuators and
contact names are isolated in the environment/MDP configuration.

## Outcome (completed, including extended campaign)
- **Selected policy after the extended campaign:** exp006 checkpoint 500 → `best/policy.pt`
  (exact exp004 replication, training seed 44, from-scratch PPO, 2000 iters, 0.6306 GPU-h).
  New independent holdout (evaluated once after selection): 14/14 arena + 3/3 diagnostic
  gates, 0 falls/collisions, lin error 0.113 m/s, ang error 0.053 rad/s, 16.85 unique cells,
  coverage ratio 1.177, stance 0.642/0.593/0.571/0.592 (symmetry index 0.035), work/m
  88.12 J/m. 20 s video `output/exp006/video.mp4` verified (17/375 cells, no fall).
- **Original exp004 reference** (seed 42, model 1999, SHA-256 `47180e7b…b485938`) remains
  immutable in `archive/original_campaign_20261221/best/` and `output/exp004/`. It passed
  validation/final gates and sustained 600 s long-horizon locomotion with 0 falls and
  0 collisions (89.65% mean coverage; canonical long video 342/376 cells).
- **Replications:** exp005 (seed 43) functional success but asymmetric (index 0.332);
  exp006 (seed 44) functional success and balanced gait (index 0.040). exp007 (seed 42
  + gait_symmetry reward) lowered asymmetry to 0.133 with all gates passing but exceeded
  the predeclared 1.20× work/m safeguard (109.4 vs 106.6 J/m limit) and was not selected.
- **Long-horizon exp006 reused benchmark:** 0 falls, 91.32% mean coverage (7/10 ≥90%),
  balanced gait pass 10/10, work/m 84.72 J/m, but 3/10 episodes had brief obstacle contacts
  (0.03% of time, max 237 N) — documented trade-off. No episode (policy or kinematic
  reference, 85.6%) reached 100% coverage in 600 s; fixed-oracle/horizon limitation.
- **Training budget:** cumulative **3.8522 of 4.0 GPU-h** used (original 1.885; exp005
  0.7033; exp006 0.6306; exp007 0.6333); 0.1478 GPU-h unused. Evaluation/video accounted
  separately (~4.1 process-hours extension).
- Full extension report: **`EXTENSION_REPORT.md`**; original campaign report preserved in
  `FINAL_REPORT.md` (original sections) and `archive/original_campaign_20261221/`;
  per-experiment reports in `output/exp001..exp007/REPORT.md`.

## Environment and constraints
- Existing conda env `env_isaaclab`, Isaac Lab 3.0 at `/media/inkoziev/polygon/github/IsaacLab`
  (override `ISAACLAB_ROOT`), Newton MJWarp backend, RSL-RL 5.5.1 PPO. No packages installed
  or modified by this project.
- Training GPU: physical GPU 1 **NVIDIA GeForce RTX 5080**, selected by UUID
  `GPU-66251a8f-65de-f508-e71c-e225a16d7f90` in `scripts/env.sh`
  (`CUDA_VISIBLE_DEVICES` = that UUID). The RTX 3090 is never used or visible.
- All caches/temp files are redirected into this workspace by `scripts/env.sh`. Every
  command below assumes `source scripts/env.sh` (or sources it internally).
- Read-only references inspected before implementation:
  `/home/inkoziev/polygon/autorobot_v5` and `/home/inkoziev/polygon/autorobot_v5_1`.
  No reference weights are loaded for training. All policies are freshly initialized.

## Layout
```
src/go2_arena/
  arena_layout.py     robot-agnostic arena, 400 cells, deterministic 10-obstacle maps, path tables
  oracle.py           vectorized fixed coverage oracle + collision-aware kinematic reference follower
  oracle_command.py   command-manager adapter exposing oracle (vx, 0, omega)
  go2_mdp.py          Go2-specific reset/reward/contact terms
  go2_env_cfg.py      arena scene, reward terms, eval/video/diagnostic configurations
  go2_env.py          lazy oracle attachment, deterministic evaluation episode setup
  go2_tasks.py        Gym registration + PPO runner config
  policy.py           actor checkpoint loader
  eval_lib.py         per-step telemetry, gait/energy/coverage metrics, frozen gate checks
scripts/
  env.sh, run_train.sh, qualify_oracle.py, evaluate.py, run_validation_sweep.sh,
  summarize_candidates.py, record_video.py, verify_video.py, parse_train_log.py, smoke probes
evaluation_protocol/  frozen protocol.json, oracle_qualification.json, map/coverage unit checks
configs/              experiment metadata and arena specification
library/              idea cards and reference repositories (read-only reference; no weights)
output/expXXX/        immutable experiment artifacts (REPORT.md, config/, logs/, checkpoints/, evaluation/, video.mp4, ...)
output/results.csv    one row per training configuration including failures
best/                 selected policy, config, metrics and video references/checksums
logs/rsl_rl/go2_v5_2/<run>/  raw RSL-RL runs (checkpoints, TensorBoard events, dumped configs)
```

## Frozen protocol (predeclared before candidate training)
`evaluation_protocol/protocol.json` (`v5.2-protocol-1`) fixes:
- 20 validation episodes: maps 5000–5019, starts 6000–6019;
- 20 untouched final episodes: maps 7000–7019, starts 8000–8019;
- common recording seed: map 9000, start 9100;
- 20 s horizon, command bounds/slew, fall/collision/gait definitions, candidate gates and
  the selection rule (safety and four-limb gait gates first, then coverage ratio, tracking,
  energy secondary).
Training maps are seeds 1000–1063, distinct from validation/final/recording seeds.

## Reproduce

### Oracle qualification (CPU only, no simulation)
```bash
source scripts/env.sh
python scripts/qualify_oracle.py      # writes evaluation_protocol/oracle_qualification.json
```

### Train from scratch (fresh actor/critic/optimizer/counters)
```bash
source scripts/env.sh
export GO2_V52_MAP_POOL=64 GO2_V52_COVERAGE_WEIGHT=2.0 GO2_V52_COLLISION_WEIGHT=-3.0 \
       GO2_V52_LIMB_WEIGHT=-12.0 GO2_V52_ENERGY_COEFF=0.0
bash scripts/run_train.sh --run_timestamp exp001_main --max_iterations 2500 --num_envs 4096 --seed 42
```
### Resume the same interrupted run (identical config; same experiment directory)
```bash
# Example: continue exp001 from its own checkpoint to total iteration 2500.
bash scripts/run_train.sh --run_timestamp exp001_main --checkpoint \
  logs/rsl_rl/go2_v5_2/exp001_main/model_1500.pt --max_iterations 1000 --num_envs 4096 --seed 42
```
Never pass a checkpoint from another experiment, repository or pretrained source as a start.

### Evaluate on frozen validation/final sets and apply selection
```bash
python scripts/evaluate.py --checkpoint logs/rsl_rl/go2_v5_2/exp001_main/model_2000.pt \
  --mode validation --output output/exp001/evaluation/val_exp001_main_2000.json
python scripts/summarize_candidates.py --files output/exp001/evaluation/val_*.json \
  --output output/exp001/evaluation/validation_summary.json
# final holdout is run exactly once for the selected checkpoint after selection:
python scripts/evaluate.py --checkpoint best/policy.pt --mode final --output output/exp001/evaluation/final_eval.json
```

### Record and verify the predeclared 20 s video
```bash
python scripts/record_video.py --checkpoint <selected_checkpoint.pt> --output_dir output/expXXX
python scripts/verify_video.py --video output/expXXX/video.mp4 --output output/expXXX/video_verification.json
```

## Status and monitoring
- `PROGRESS.md` — short current state, next actions, blockers.
- `state.json` — atomic machine-readable state for resuming after interruption.
- `EXPERIMENT_LOG.md` — chronological decisions, hypotheses and outcomes.
- `RESEARCH_SOURCES.md` — ranked sources, revisions, licenses, extracted mechanisms.
- `FINAL_REPORT.md` — final scientific report (written after all candidate/final evaluations).
- `output/results.csv` — summary of every training configuration, including failures.

## Important limitations (also documented in the final report)
- Stock Go2 USD disables physical self-collisions; self-contact cannot be measured or
  penalized physically (geometric front-limb interference is retained from v5).
- The oracle is a deterministic geometric reference, not a learned/optimal planner; its
  kinematic-follower qualification is a command-feasibility benchmark, not proof of dynamic
  feasibility for every command.
- Coverage is partially observable to the actor (it never sees visited masks); the
  first-visit reward is auxiliary task feedback supplied through the oracle's visit state.
- The policy is blind to obstacles; any avoidance comes from following the safe oracle
  command stream and from proprioceptive collision/tracking feedback during training.
- Simulation-only; no claim of generalization to other robots, real hardware, or terrain
  beyond the documented arena.

## Extended campaign (additional artifacts)
- `EXTENSION_REPORT.md` — full extension summary, 12 required points and exp001–exp007 table.
- `evaluation_protocol/extension_protocol.json` — frozen long-horizon seeds (maps
  11000–11009/starts 12000–12009), replication rules, selection rule, new independent
  holdout seeds (maps 15000–15019/starts 16000–16019).
- `output/exp004/long_horizon/` — Stage A oracle qualification, exp004 600 s evaluation
  (10 scenarios), plots, telemetry and verified 600 s video.
- `output/exp005/`, `output/exp006/` — exact exp004 replications (seeds 43, 44) with
  validation/historical-final evaluations, videos, config diffs; selected final policy is
  exp006 model 500. `output/exp006/long_horizon/` holds the reused long-duration benchmark
  and verified 600 s video for the selected policy.
- `output/exp007/` — autonomous gait-symmetry refinement (new `gait_symmetry` reward
  −0.6/s during forward commands); all gates pass but not selected due to the predeclared
  work/m safeguard.
- `output/extension_selection.json`, `output/extension_budget_ledger.csv`,
  `output/results.csv` (exp001–exp007), `archive/original_campaign_20261221/` (immutable
  original campaign best/reports/protocol).
- New scripts: `scripts/qualify_long_horizon.py`, `scripts/evaluate_long_horizon.py`,
  `scripts/replot_long_horizon.py`, `scripts/record_long_video.py`,
  `scripts/gait_diagnostics.py`, `scripts/launch_training_job.sh`,
  `scripts/compare_effective_configs.py`. `scripts/verify_video.py` accepts
  `--expected_frames` / `--expected_duration` for the 18,000-frame, 600 s long video.
- Training budget: cumulative 3.8522 of 4.0 GPU-h used; evaluation/video accounted
  separately (~4.1 process-hours extension). No active jobs remain; extension complete and
  awaiting human review.
