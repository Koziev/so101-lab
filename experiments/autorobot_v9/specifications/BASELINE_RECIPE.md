# Reference recipe — v5.2 exp006 / v8 fixed800
**Frozen-profile description v1.0; use only when explicitly selected by a campaign.**

This is a checklist for recovering the exact implemented baseline, not a substitute for source and dumped configs. Authoritative evidence is the original saved effective environment and agent configuration, inherited imports, v8 reproduction audit and v8 documented oracle crash-path fix. Copy necessary code/artifacts read-only into the active workspace. Verify every parameter; dump programmatic diffs before measured training and record compatibility changes. Do not silently import v7 skills, minimal reward, alternative rollout sizes or adaptive curriculum.

## Source locations (read-only)

- `~/polygon/autorobot_v5.2/output/exp006/` (discover actual v5.2 directory), selected checkpoint `model_500_selected.pt`, historical training seed 44. Verified v8 reference copy: `~/polygon/autorobot_v8/output/reference_exp006/model_500_selected.pt`, SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`. Recompute before use; mismatch blocks claiming exact reference.
- `~/polygon/autorobot_v8/REPRODUCTION_AUDIT.md`, `configs/reference_exp006_effective_params/` or actual audited path, `src/go2_arena/`, root output and reports.
- `~/polygon/autorobot_v8/ablations/` and `curriculum/`: fixed800 control and audited implementation, evaluator, scripts, force telemetry, failure fixes, passive monitor, frozen protocols. Reuse only compatible components and preserve originals. Include curriculum's analysis-only fail-closed change for missing steady windows in curved-pair evaluation.
- `~/polygon/autorobot_v7/round2/`: force/gait diagnostic provenance (evaluation-only). `~/polygon/autorobot_v6/`: hierarchy and precision lessons.

## PPO / actor-critic

| Parameter | Audited historical value |
|---|---|
| Number of envs | 4096 |
| Steps / env / rollout | 24 = 0.48 s simulated time |
| Total transitions / update | 98,304 |
| Architecture | actor + critic MLP [512,256,128], ELU |
| Observation groups | 48-d policy for both actor/critic; no privileged critic inputs |
| Distribution | Gaussian, learned scalar std, initial std 1.0; obs normalization false |
| Epochs / minibatches | 5 / 4 (20 optimizer steps/update) |
| LR / schedule | 0.001 initial / adaptive KL, desired KL 0.01 |
| GAE | gamma 0.99, lambda 0.95 |
| Clip / entropy | 0.2 / 0.01 |
| Value loss / gradient | coef 1.0, clipped value loss true, max grad norm 1.0 |
| Optimizer | Adam |
| Checkpoint save interval | 50; verify actual installed runner convention |

48-d observations in order `base_lin_vel(3), base_ang_vel(3), projected_gravity(3), velocity_commands(3), joint_pos_rel(12), joint_vel_rel(12), last_action(12)`. Joint order FL, FR, RL, RR, each hip/thigh/calf in audited baseline (verify runtime mapping). 12 normalized joint-position offsets, scale 0.25 rad. No phase features, explicit gait targets, map/visited-mask/camera input. Verify policy observation corruption settings; retain exact training behavior and use deterministic mean actions in evaluation.

## Environment and command source

20×20 m arena, 10 obstacles, map seeds 1000–1063 (64 maps), original layout/fence and masks; reset start clearance 0.60 m, root height 0.42 m, joint reset scale 0.8–1.2. Preserve actual startup randomization/friction, stock PD gains/limits and disabled self-collision. Physics dt=.005 s, decimation 4. Original target selection and coverage reward side effects preserved (including v8 inverse-CDF crash-path correction: right=True searchsorted and defensive per-row fallback).

Oracle body-frame command `(vx,0,wz)`, vx in [0,0.9] m/s, wz in [-0.8,0.8] rad/s, max slew vx 1.5 m/s², wz 4.0 rad/s², replan 2.5 s, k_omega 3.2, heading gate 0.60 rad, slow scale 0.80 rad, target score beta 2.5; verify actual path/command feedback and ordering. The curriculum restricts the initial yaw offset around the preferred first target bearing, not the command distribution itself. Fixed800: bound = 0.30 + (pi − 0.30) × min(1, common_step_counter / 19200), 19,200 control ticks = 800×24. Preserve the actual full-circle sampling branch at saturation and its RNG draw order. Do not compress schedule to fit a short endpoint.

## All original reward terms

The 19 terms (including an explicitly zero-weight energy component) are listed below. Use the exact source functions, kernel parameters, gating, clamps, RewardManager dt application and side effects; weights alone are not sufficient to reproduce behavior.

| Term | Weight |
|---|---:|
| track_lin_vel_xy_exp | 1.5 |
| track_ang_vel_z_exp | 1.5 |
| lin_vel_z_l2 | -2.0 |
| ang_vel_xy_l2 | -0.05 |
| dof_torques_l2 | -0.0002 |
| dof_acc_l2 | -2.5e-7 |
| action_rate_l2 | -0.005 |
| feet_air_time | 0.25 |
| flat_orientation_l2 | -2.5 |
| dof_pos_limits | -0.5 |
| base_height_l2 | -30.0 |
| feet_slide | -0.5 |
| undesired_leg_contacts | -0.5 |
| front_limb_interference | -4.0 |
| feet_air_time_variance | -0.05 |
| coverage_first_visit | 2.0 |
| obstacle_collision | -3.0 |
| limb_participation | -12.0 |
| energy_excess_power_sq | 0.0 |

Key audited details: tracking kernel std 0.5, gate_speed 0.10; yaw tracking gated by linear progress during forward motion; air-time threshold 0.5; base height target 0.4 m; contact threshold 1 N for original binary-contact terms; limb participation EMA tau 1.0 s, min fraction 0.08, active |vx|+|wz|>0.10. Front interference uses geometric foot/calf separation thresholds. No optional historical exp007 gait-symmetry reward (weight zero/term absent), no new reward. Original base-contact (>1 N) / bad-orientation (tilt limit 1 rad) terminations and 20 s timeout retained.

## Audit and freeze

Record actual versions, source/asset/config/checkpoint hashes, effective parameter dumps, seed scopes and assumptions. For fixed800 experiments the control and treatment differ only by the explicitly declared intervention plus paths/seeds/horizon and equivalent diagnostic instrumentation. A smoke checkpoint is never used for measured training. Save archived artifacts in a new workspace without modifying original sources or installed packages.
