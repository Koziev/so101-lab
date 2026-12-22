# RESEARCH SOURCES — AutoRobot v5.2

## Scope and method
All 43 idea cards in `library/ideas/Go2 Locomotion/` were inspected. Six repositories
already cloned into `library/repos/` were inspected at source/config level (revisions below;
the clones are reference material inherited from the read-only v5 workspace). Additional
repositories were assessed from their cards and upstream descriptions; none were needed for
implementation because the local Isaac Lab 3.0 Go2 stack and RSL-RL PPO were already validated
in v5/v5.1. **No pretrained weights, checkpoints, policies or model files from any external
repository were downloaded, loaded or reused.** No external code was copied verbatim into
v5.2; the only reused code bases are Isaac Lab (BSD-3-Clause) and RSL-RL (BSD-3-Clause)
already installed in `env_isaaclab`, plus locally adapted ideas listed below.

Revision of each inspected clone (`git rev-parse HEAD`):
| Repository | Revision | License |
|---|---|---|
| IshaanM05/blind-quadruped-locomotion | `03a7a6bc367ff0a027cedaebf4e305ade7d9096d` | MIT |
| FERBIN12/go2-quadruped-locomotion-mujoco | `211d5bff1f5ca371b1876a30d2357873fce7a65b` | MIT |
| krystofpsenicka/GO2_walk | `0835978b3a8bd305d99dd9e3a3fecbfcf726e978` | none found in snapshot (reference only) |
| BrandoUlissi/isaaclab-go2-locomotion | `22c0dc900a9a9f38349cc959979e820e41021785` | MIT |
| arjunsood2025/isaaclab-locomotion-project | `5a09da22dcff8e151334d2e4143383422ecf6498` | MIT |
| sanjaydinesh19/quadruped-go2-simulation | `bbebb44d7bf8581db5cfd6dc2920b88005060981` | none found in snapshot (reference only) |

## Ranking for v5.2 (from-scratch locomotion, command tracking, obstacle navigation, gait quality, sample efficiency)
1. **arjunsood2025/isaaclab-locomotion-project** — closest source-level match for from-scratch
   Go2 PPO command tracking plus rich gait/energy/tracking evaluation. Inspected
   `configs/ppo_baseline.yaml`, `configs/env_flat.yaml`, `source/tasks/rewards.py`,
   `source/tasks/locomotion_env.py`, `source/policies/evaluate.py`. PPO: 4096 envs, 1500 iters,
   MLP [512,256,128] ELU, adaptive-KL LR 1e-3, desired KL 0.01, 24 steps/env, 5 epochs,
   4 minibatches, gamma 0.99, lambda 0.95, entropy 0.005. Reward ideas inspected:
   exponential tracking, feet_air_time gating, `feet_slide`, `foot_clearance`, energy
   consumption (`sum |tau * qdot|`), second-order action smoothness, alive bonus, termination
   penalty, per-term reporting. **Extracted/adapted:** `feet_slide` form and gait/energy
   evaluation checklist were already adapted in v5 and retained in v5.2 (`go2_mdp.py`,
   `eval_lib.py`); energy work metric retained as a measured (not penalized in exp001) quantity.
   **Rejected:** asymmetric privileged critic, vision curriculum and rough-terrain stages (not
   needed; actor must remain 48-d proprioceptive, no curriculum in v5.2), second-order action
   smoothness (extra hyperparameter not justified for first candidate), their training script.
2. **sanjaydinesh19/quadruped-go2-simulation** — from-scratch 4096-env PPO on six terrains,
   documented reward-gaming failure modes and explicit reward-weight table. Inspected
   `docs/reward-design.md`, `docs/training-run.md`, `docs/policy-architecture.md`,
   `results/run_config.json` (as summarized in v5). **Extracted:** diagnosis checklist
   (standing still, hopping, shuffling, dragging), separation of tracking vs. penalties,
   distinction between timeout and true termination, and the principle that weight magnitude is
   meaningless without term scale. **Rejected:** terrain curriculum and their exact weights
   (e.g. `feet_air_time=0.01`, `flat_orientation=-1.0`) because v5's verified Newton settings
   (`feet_air_time=0.25`, `flat_orientation=-2.5`) are the local baseline; no LICENSE file in
   snapshot, so no code reused.
3. **BrandoUlissi/isaaclab-go2-locomotion** — source-level evidence that stock Isaac Lab Go2
   flat PPO is sample-efficient on a single consumer GPU. Inspected `env_cfg.py`,
   `curriculum.py`, `push_events.py`, `scripts/train_pushrecovery.py`, `docs/RUN_NOTES*.md`.
   Notes report 2048 envs, 500 iters, 0.75 s/iter, peak 3482 MB VRAM, error_vel_xy 0.190 m/s,
   error_vel_yaw 0.350 rad/s at iter 499 on an RTX 4050, with episode length reaching 1000 by
   ~iter 150. **Extracted:** confidence in 4096 envs / 1500–3000 PPO iters and zero-fall flat
   training; useful throughput/VRAM sanity checks. **Rejected:** push-recovery force curricula
   (v5.2 tests obstacle avoidance under oracle commands, not external pushes), older Isaac Lab
   2.1/PhysX code path.
4. **IshaanM05/blind-quadruped-locomotion** — clean from-first-principles blind locomotion
   recipe. Inspected `source/quadruped_distill/tasks/flat/flat_env_cfg.py`,
   `tasks/flat/agents/rsl_rl_ppo_cfg.py`, `tasks/rough/rough_env_cfg.py`,
   `mdp/locomotion.py`, `docs/20_locomotion/README.md`, `notes/experiment_log.md`.
   Flat task uses 4096 envs, 500 iters, tracking weights 1.5/0.5, `action_rate_l2=-0.01`,
   `feet_air_time` with command norm gating, optional staged curriculum (Stage A no gait
   terms, Stage B + action rate, Stage C + gait terms). **Extracted:** exponential tracking
   kernels, stage-wise rationale for gait terms, explicit documentation of proprioceptive
   limits. **Rejected:** flat curriculum stages (v5 converged without curriculum; adding
   stages would change more variables than needed and consume budget) and privileged critic
   / distillation (out of scope, actor must stay blind).
5. **FERBIN12/go2-quadruped-locomotion-mujoco** — "walking vs. looks like walking" gait audit.
   Inspected `docs/GAIT_FINDINGS.md`, `docs/FLIP_FINDINGS.md`,
   `results/reward_design/*.json`, `assets/unitree_go2/README.md`. Key finding: open-loop
   sine/IK controllers that increase travel also increase stance slip; the metric must be
   validated (body-origin vs. foot-geom velocity differed by up to 21%). **Extracted:** gait
   quality must be judged by contact/slip/participation telemetry, not speed alone; floor
   contact vs. obstacle contact must be distinguished. **Rejected:** its MuJoCo-only
   hand-designed gait ladder and any policy artifacts; stock Go2 self-collision limitation is
   documented rather than patched.
6. **krystofpsenicka/GO2_walk** — reference-only pair of Isaac Lab training and MuJoCo
   evaluation scripts. Inspected `train.py`, `eval.py`, `README.md`; confirms separate
   evaluation seeds and sim2sim as good practice. **Rejected:** no LICENSE in snapshot, no
   code or weights reused; MuJoCo sim2sim outside budget/scope.
7. **CanggouBaiyun/walk-these-ways-go2** (card + paper link) — behavior-conditioned gait
   phase/command conditioning. Relevant to gait quality, but adds phase observations and a
   phase-conditioned policy beyond the fixed v5 interface. Rejected for v5.2 interface
   stability; no source clone needed.
8. **waker-lin/go2-locomotion-navigation** — card only, likely perception/navigation stack;
   vision, learned perception and novel path planning are explicitly out of scope. Rejected
   for oracle/environment reuse; deterministic map-based oracle chosen instead.
9. **lcy31415/Unitree-Go2-Adaptive-Energy-Locomotion** — card points to energy-aware
   locomotion; relevant background for v5.1 energy attempt but not needed: v5.1 showed its
   energy penalty did not remove limb non-participation. Not cloned; no code/weights reused.
10. **zeonsunlightyu/LocomotionWithNP3O** — N-P3O / HIM-style policy; potentially strong but
    requires IsaacGym/HIM-style teacher-student training and adds algorithmic complexity not
    justified within a 2 GPU-hour budget. Rejected.
11. **haidaumitom/Go2_parkour**, **GeoNosX/Unitree-Go2-RL-IsaacSim**,
    **Kimz1xq/Unitree_Go2**, **Algoace1403/Go2-Locomotion**, **brunolemosdl/quadruped-rl-genesis**
    — parkour/rough-terrain/Genesis stacks or full robot workspaces. Relevant if terrain or
    sim2sim were in scope; rejected because the arena is flat with kinematic obstacles and the
    verified Newton backend is available.
12–43. Remaining cards (classical MPC/CPG/geometry controllers, MuJoCo/PyBullet/biomimetic
    tutorials, manipulation/push/video demos, tutorials, general legged-gym/underactuated
    courses, other robot platforms) are lower relevance: they either do not train a blind
    velocity-tracking Go2 policy in Isaac Lab/Newton, provide only pedagogical background, or
    would require a different simulator or perception stack. None were used.

## Components reused / adapted in v5.2
- **NVIDIA Isaac Lab 3.0** (BSD-3-Clause, installed): `UnitreeGo2FlatEnvCfg` hierarchy,
  stock `UNITREE_GO2_CFG` asset/DC-motor PD actuators, `ManagerBasedRLEnv`, `InteractiveScene`,
  command/reward/event/termination managers, Newton MJWarp solver, `ContactSensor` shape-level
  filtering, Newton Warp camera renderer, unified RSL-RL training CLI. No installed file was
  modified.
- **RSL-RL 5.5.1 PPO** via `isaaclab_rl` (installed, BSD-3-Clause): MLP [512,256,128], ELU,
  Gaussian init_std 1.0, adaptive KL LR, 24 steps/env, 5 epochs, 4 minibatches, gamma 0.99,
  lambda 0.95, clip 0.2, entropy 0.01. Same algorithm/interface as v5; fresh initialization.
- **v5 local components** (same author/workspace, read-only reference): 48-d observation /
  12-d action interface, 15 reward terms and weights, front-limb geometric interference
  penalty, feet-slide/air-time diagnostics, evaluation/render/ffmpeg patterns. v5.2 rewrote
  these locally under `src/go2_arena/` (not imported from v5 at runtime).
- **v5.1 evidence** (read-only reference): mechanical work metric, the failure of the
  `lambda=5e-3` power penalty to remove unloaded hind-limb behavior, and the seed sensitivity
  of that defect. v5.2 therefore starts exp001 at zero additional energy coefficient and adds
  a direct limb-participation contact-rate term + gait gate.
- **New v5.2 robot-agnostic components**: 20x20 m arena/coverage grid, deterministic
  ten-obstacle map rejection sampler, inflated 8-grid connectivity and all-pairs path tables,
  vectorized nearest-unvisited coverage oracle with slew-limited commands, kinematic
  reference follower, arena/gait/coverage evaluation library, frozen protocol.

## Why this approach was selected / rejected alternatives
Selected: keep the proven v5 Newton/RSL-RL stack and command interface; add a simple fixed
oracle and arena; use a no-curriculum first run with zero extra energy penalty; directly
measure and mildly reward four-limb ground-contact participation. Alternatives rejected:
(a) nonzero mechanical-power penalty from the start (v5.1 evidence shows it can mirror the
defect and it is not an appropriate default; kept available at weight 0 with raw telemetry);
(b) phase-conditioned or privileged-critic architectures (change interface/observability,
outside the 2 GPU-hour exploration); (c) per-step obstacle penalty based on geometry only
(replaced by actual shape-filtered contact sensors so foot-ground vs. obstacle contacts are
distinguished); (d) random oracle commands independent of map (rejected because the oracle
must choose reachable unvisited cells and produce feasible paths); (e) 4096 unique maps per
episode (fixed 64-map pool per env chosen after VRAM/throughput benchmarking; actor is blind
to maps, starts/headings and visits are randomized per episode).

## Extension campaign note (2026-12-21, after human review)
No new external repositories or pretrained weights were used in the extension. The
additional stages relied only on the existing local library, installed Isaac Lab 3.0 /
RSL-RL 5.5.1 and local v5.2 code:
- Stage A/B replications reused the exact exp004 configuration (seed-as-only change) and
  the frozen local oracle/arena/evaluation protocol; no new literature search was needed.
- Stage C exp007 used the accumulated in-workspace evidence: exp004's four-limb asymmetry
  telemetry, v5.1's negative energy-regularization result (why an extra mechanical-power
  penalty was not used as the primary mechanism), exp004's conditional-tracking solution
  to standing/turning exploitation, and standard gait-symmetry/contact-balance concepts
  already represented in the inspected `go2-quadruped-locomotion-mujoco` gait audit and
  `isaaclab-locomotion-project` reward/evaluation patterns. The new `gait_symmetry`
  reward is a locally written EMA contact-asymmetry penalty, not copied code.
- New scripts (`qualify_long_horizon.py`, `evaluate_long_horizon.py`, `replot_long_horizon.py`,
  `record_long_video.py`, `gait_diagnostics.py`, `launch_training_job.sh`,
  `compare_effective_configs.py`) are local implementations built on the existing v5.2
  modules; no external weights, policies or paid services were used.
