# exp006 — exact exp004 replication, training seed 44 (selected final candidate)

## Status: replication SUCCESS + selected final candidate (balanced gait improvement)
- Independent from-scratch PPO run, fresh actor/critic/optimizer/counters, no warm start.
- **Only intentional change vs exp004: training seed 42 → 44.** Programmatic dumped-config
  diff (`config/config_diff_vs_exp004.txt`): `agent.yaml` differs only `/seed 42 -> 44`;
  `env.yaml` differs only `/log_dir` and `/seed 42 -> 44`. All rewards/coefficients, PPO
  hyperparameters, 4096 envs, 48-d/12-d interfaces, actuators, physics/solver capacity,
  map pool 1000–1063, oracle, heading curriculum (0.30→π over 800 iters), start
  regularization and checkpoint interval are identical to exp004.
- Training seed 44, 2000 iterations; wall 2270 s (0.6306 GPU-h), training time 2248.2 s,
  rc=0. Final training metrics: mean reward 32.24, episode length 964.43/1000,
  error_vel_xy 0.1387, error_vel_yaw 0.1693, lin reward 1.165/s, ang reward 1.159/s,
  coverage reward 0.0274/s, collision penalty 0, limb penalty −0.0208/s, action std 0.37.
  GPU peak 4599 MiB, util 78%, temp 66 °C. Raw `logs/train.log`,
  `logs/train_metrics.csv`, `logs/gpu_monitor.csv`; raw run
  `logs/rsl_rl/go2_v5_2/exp006_main`.

## Frozen validation sweep (20 episodes per checkpoint, maps 5000–5019/starts 6000–6019)
`evaluation/validation_summary.json`.
| Iter | Gates (arena+diag) | fall rate | coll ep frac | lin err | ang err | speed | unique | cov ratio | stance FL/FR/RL/RR | symmetry index | gait pass | E/m | diag falls |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **500 (selected)** | **14/14 + 3/3** | **0.00** | **0.05** | **0.1138** | **0.0541** | **0.624** | **16.8** | **1.143** | **0.647/0.594/0.573/0.600** | **0.0402** | **1.00** | **87.48** | **0** |
| 1000 | 14/14 + 3/3 | 0.00 | 0.00 | 0.100 | 0.060 | — | 16.6 | 1.137 | 0.57/0.53/0.63/0.62 | 0.025 | 1.00 | 103.2 | 0 |
| 1500 | 14/14 + 2/3 (diag falls) | 0.00 | 0.00 | 0.112 | 0.066 | — | 15.8 | 1.083 | 0.49/0.54/0.64/0.63 | 0.081 | 1.00 | 112.7 | >0 |
| 1999 | 14/14 + 2/3 (diag falls) | 0.00 | 0.05 | 0.113 | 0.071 | — | 15.3 | 1.041 | 0.44/0.56/0.68/0.65 | 0.108 | 1.00 | 115.9 | >0 |

Selected by the mandated original rule among passing checkpoints: highest coverage ratio
→ **model_500** (SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`).
Checkpoint 1000 also passed with an even lower symmetry index (0.025) and zero collisions;
it is reported but not substituted for the predeclared selected checkpoint 500.

### Selected model_500 validation details
- 0/20 falls; collision episode fraction 0.05 (1/20, collision duration 0.5 s; mean
  collision duration 0.025 s — within all gates); 0 N contact in 19/20; 0 stationary.
- Linear error mean 0.1138 [0.101, 0.124] m/s, RMSE p95 etc in JSON; angular error mean
  0.0541 [0.036, 0.072] rad/s. Mean speed 0.6239 [0.411, 0.808] m/s; path length 12.48 m.
- Unique cells 16.8 [9, 22] of ~380 eligible; coverage fraction ~4.4%; coverage ratio
  1.143 [0.812, 1.636]; revisits 0.4.
- Stance FL 0.647, FR 0.594, RL 0.573, RR 0.600 → **gait symmetry index 0.0402**
  (exp004: 0.255). Gait gate passes 20/20. Longest no-ground-contact moving run:
  FL 0.18, FR 0.22, RL 0.22, RR 0.22 s. Mean ground forces FL 37.8, FR 32.9, RL 40.2,
  RR 45.8 N (vs exp004 37.3/36.5/24.1/57.7 N; hind ratio 1.14 vs 2.39). Per-leg work
  FL 324.6, FR 337.6, RL 198.9, RR 224.2 J (all four limbs active and balanced).
- Base height 0.367 m (slightly more crouched than exp004 0.383), tilt mean 6.23°,
  work/m 87.48 [82.64, 97.38] J/m, mechanical work 1085.2 J. Energy term weight 0.
- Diagnostics: 0/12 falls; lin error 0.1082, ang error 0.0396 rad/s; straight_slow
  0.104 (actual vx 0.468, final y 0.493 m), straight_fast 0.122 (actual vx 0.884, final
  y 0.706 m), turn_ccw 0.104/0.044 (actual ω +0.525), turn_cw 0.102/0.050 (actual ω
  −0.534): less straight drift/yaw bias than exp004 (~1.0 m lateral drift).

## Historical final benchmark (original maps 7000–7019/starts 8000–8019; not a holdout)
`evaluation/historical_final_eval.json`: **14/14 arena + 3/3 diagnostics**, 0 falls,
0 collisions, lin 0.1136 [0.106, 0.119], ang 0.0538, speed 0.627, unique 16.75 [12,21],
coverage ratio 1.086, stance 0.644/0.594/0.569/0.597 (symmetry index 0.039), gait pass
1.0, work/m 87.31 J/m, diagnostics 0/12 falls (lin 0.1082, ang 0.0396).

## New independent holdout (maps 15000–15019/starts 16000–16019, inspected once after selection)
`evaluation/new_holdout_eval.json`; evaluated parallel with exp004 reference on identical
scenarios. Results (`output/extension_selection.json` was frozen before evaluation):
| Metric | exp004 reference (model_1999) | **exp006 selected (model_500)** |
|---|---:|---:|
| Arena + diagnostic gates | 14/14 + 3/3 | **14/14 + 3/3** |
| Falls / collision episodes | 0/20 / 0/20 | **0/20 / 0/20** |
| Linear vel error mean [min,max] (m/s) | 0.0893 [0.072, 0.113] | 0.1128 [0.100, 0.123] |
| Angular vel error mean (rad/s) | 0.0546 | 0.0529 |
| Mean planar speed (m/s) | 0.604 | 0.633 |
| Unique cells mean [min,max] | 16.35 [10, 23] | **16.85 [9, 21]** |
| Coverage ratio vs reference | 1.146 | **1.177** |
| Stance FL/FR/RL/RR | 0.634/0.469/0.353/0.698 | **0.642/0.593/0.571/0.592** |
| Gait symmetry index | 0.255 | **0.0354** |
| Mean ground forces FL/FR/RL/RR (N) | 37.3/36.5/24.3/57.5 | 37.8/32.8/40.2/45.7 |
| Per-leg work FL/FR/RL/RR (J) | 318.9/158.0/219.6/354.4 | 328.7/342.4/201.5/233.6 |
| Max continuous no-contact run FL/FR/RL/RR (s) | 0.20/0.48/0.86/0.20 | 0.18/0.26/0.22/0.24 |
| Gait pass fraction | 1.0 | 1.0 |
| Mechanical work/m (J/m) | 88.12 | 88.12 |
| Diagnostics falls / lin / ang | 0/12, 0.1126, 0.0457 | 0/12, 0.1082, 0.0396 |

The selected exp006 policy keeps all functional performance (zero falls/collisions,
higher coverage, slightly faster, angular error slightly better, equal work/m) while
reducing left-right stance asymmetry by ~86%; the trade-off is a modest linear-velocity
error increase from 0.089 to 0.113 m/s (still well inside the 0.30 gate and 0.12
functional-improvement limit) and a slightly more crouched stance (0.367 m).

## Video (original common recording scenario, not cherry-picked)
`video.mp4` from `checkpoints/model_500_selected.pt`, map 9000/start 9100, 20.0 s,
600 frames, 1280×720, 30 FPS, H.264 yuv420p; `video_verification.json` `all_ok=true`;
no fall; **17/375 cells**; mean speed 0.622 m/s; lin error 0.115; ang error 0.054;
work/m 87.8 J/m; stance 0.64/0.59/0.56/0.60, gait pass. Provenance in
`video_provenance.json`. Contact sheet: `video_contact_sheet.png`.

## Long-duration reused benchmark (same 10 scenarios as Stage A, not an independent holdout)
Full detail: `long_horizon/REPORT.md`; data `long_horizon/policy_eval_long.{json,csv,log}`,
telemetry `policy_long_telemetry.npz`, plots `long_horizon/plots/*.png`, video
`long_horizon/video.mp4` (18000 frames / 600 s / 1280×720 / 30 FPS / H.264, verified
`all_ok=true`, no fall, 354/376 cells).
- 10/10 completed 600 s, **0 falls**; unique cells **344.0 mean [336, 352]** = **91.32%
  coverage** [88.7, 93.9%], **7/10 episodes reached 90%**, 0/10 reached 100%; coverage
  ratio vs kinematic reference **1.068 [0.991, 1.114]**; mean 25/50/75/90% times
  119.3/251.2/434.5/577.9 s; revisits 200.7; path 406.3 m; mean speed 0.677 m/s;
  lin error 0.1129 m/s; ang error 0.0506 rad/s; work/m 84.72 J/m (long video 84.62 J/m);
  mean power 57.37 W.
- Gait stays balanced over 600 s: stance FL/FR/RL/RR 0.632/0.583/0.559/0.582, gait pass
  10/10, max moving no-contact run 0.20/0.26/0.22/0.24 s; mean forces 37.5/33.0/40.6/45.7 N;
  per-leg work 10.32/10.79/6.31/6.99 kJ; base height 0.368 m, mean tilt 5.60°, max 17.64°;
  stationary longest 0.20 s, active-command stagnation longest 14.9 s with no run ≥20 s.
- **Remaining failure mode — brief obstacle/wall contacts**: 3/10 episodes had collisions
  (92 control steps total = 1.84 s across 6000 episode-seconds = 0.03%; ep4 69 steps,
  ep5 16, ep7 7; max contact force 237.1 N; footprint disc clearance min −0.155 m).
  exp004's canonical long run had 0 collision steps. exp006 collisions were brief and all
  episodes still completed 600 s with 89.6–93.9% coverage; no falls. This is a genuine
  robustness trade-off of exp006's balanced, slightly faster gait and is reported as a
  remaining limitation (it did not appear in its 20 s validation/historical/new-holdout
  runs except one 0.5 s validation episode).
