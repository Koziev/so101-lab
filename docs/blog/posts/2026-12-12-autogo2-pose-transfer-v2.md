---
title: "Can an LLM Teach a Robot Dog to Copy a Pose? Direct Control versus Reinforcement Learning"
date: 2026-12-12
categories:
  - Robotics
  - Reinforcement Learning
  - Agentic AI
---

In our [previous pose-transfer experiment](https://github.com/Koziev/so101-lab/blob/main/docs/blog/posts/2026-12-11-autogo2-pose-transfer.md), an agentic LLM learned to reproduce a sitting Unitree Go2 posture from photographs. This time we asked a more controlled question: does reinforcement learning, and particularly visual feedback during reward engineering, improve on a simple kinematic controller?

The answer in this experiment was unexpected. Direct inverse kinematics and PD control passed six of nine physical tests, whereas fixed-reward PPO passed none. Even PPO given the exact target geometry passed only three.

<!-- more -->

## Experimental design

We generated physically validated reference poses in simulation, keeping their measured joint angles and link transformations hidden from the image-conditioned agents. Three poses survived reference validation: P01 (crouch), P02 (play bow) and P04 (sitting). A fourth candidate was rejected rather than relaxing the physical requirements. Each accepted pose was represented by four rendered views: front, side, rear and oblique.

The OpenCode agent, using DeepSeek V4.1 Flash, developed controllers in Isaac Lab with Newton MJWarp. The official Go2 model has 12 actuated joints. Physics ran at 200 Hz and control at 50 Hz, with 4,096 parallel environments where feasible for PPO. The experiment used the RTX 5080 workstation and a supervisor-accounted total of 296,231,528 LLM tokens (not necessarily billable tokens).

| Arm | Information and control method |
|---|---|
| A | Images → estimated geometry → inverse kinematics and procedural PD control |
| B | Images → estimated geometry → fixed-reward PPO |
| C | PPO with reward adaptation using numerical feedback |
| D | PPO with reward adaptation using numerical and visual feedback |
| E | Oracle PPO using measured target geometry |

C and D were intended to start from B's initial training snapshot and use matched training schedules. In practice this was not consistently achieved, so the comparisons are exploratory rather than a clean causal ablation.

## Independent evaluation

Each frozen controller was tested from ordinary standing for 30 seconds with seeds 1001, 1002 and 1003. This gave 45 trajectories across 15 configurations. The independent evaluator checked all 45 without errors. Geometry was compared against measured reference states over the 5–30 s holding window, including failed trajectories.

Physical acceptance required no falls, forbidden contacts, hard joint-limit or effort-limit violations, or unexpected resets; maximum holding-window position drift of 5 cm, attitude drift of 5 degrees and joint RMS deviation from the holding median of 0.1 rad; and uninterrupted reference support configuration. The latter requires all four feet to register more than 1 N and other bodies no more than 1 N at every holding-window sample. This is a deliberately strict test, not a measure of visual similarity.

| Pose | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| P01 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| P02 | 3/3 | 0/3 | 0/3 | 0/3 | 0/3 |
| P04 | 0/3 | 0/3 | 3/3 | 0/3 | 3/3 |
| Total | 6/9 | 0/9 | 3/9 | 0/9 | 3/9 |

Overall, 12/45 (26.7%) passed. Each configuration had the same binary outcome across all three evaluation seeds. These are repeatability tests of frozen controllers, not independent training replicates.

## Geometric accuracy

| Metric (mean over nine trials per arm) | A | B | C | D | E |
|---|---:|---:|---:|---:|---:|
| Joint RMSE (rad) ↓ | 0.152 | 0.203 | 0.183 | 0.273 | ==0.122== |
| Base height MAE (cm) ↓ | 1.45 | 3.36 | 3.82 | 2.80 | ==0.93== |
| Orientation MAE (degrees) ↓ | ==3.60== | 6.05 | 5.89 | 10.18 | 10.30 |
| Link RMSE (cm) ↓ | ==3.09== | 4.97 | 4.59 | 6.56 | 5.92 |
| Foot RMSE (cm) ↓ | ==3.95== | 4.89 | 4.24 | 7.82 | 7.07 |
| Support agreement (%) ↑ | ==100.0== | 66.2 | 98.5 | 51.1 | 66.4 |

*Highlighted values indicate the best result for each metric.*

Link and foot errors remove horizontal base translation but retain height and orientation differences. The reported averages are arithmetic means of per-trial metrics, not pooled RMSEs.

A achieved the highest physical success rate and the lowest orientation, link and foot errors. E achieved the lowest joint and height errors. Exact joint geometry was therefore not sufficient to guarantee the desired spatial posture.

## Three poses, five approaches

The comparison figures use seed 1001 at 27 seconds, with the reference at the same timestamp. Each figure places the reference and approaches A–E in six columns, with side and oblique views in two rows. All panels use the same camera calibration and URDF renderer. The images reconstruct recorded states rather than being original Newton screenshots; the annotations summarize the full evaluation window.

### P01 — Crouch

Only A passed. C maintained the correct support configuration for approximately 99.6% of the holding window, but failed the uninterrupted-support test. B, D and E exhibited forbidden contacts. A visually recognizable crouch is not necessarily a physically correct one.

[![Crouch at 27 s: reference and approaches A–E](/so101-lab/assets/autogo2_pose_transfer_v2/P01.png)](/so101-lab/assets/autogo2_pose_transfer_v2/P01.png)

*Crouch at 27 s. Seed 1001; click for full resolution.*

### P02 — Play bow

D achieved a mean foot RMSE of 1.80 cm, despite failing strict support acceptance. The oracle E reproduced the target joint angles with an RMSE of just 0.020 rad and a base height error of approximately 0.11 mm. Nevertheless, its orientation error was 19.08 degrees, foot RMSE 10.53 cm and maximum base drift averaged 26.56 cm. This is a particularly clear example of the difference between joint tracking and whole-body pose reproduction.

[![Play bow at 27 s: reference and approaches A–E](/so101-lab/assets/autogo2_pose_transfer_v2/P02.png)](/so101-lab/assets/autogo2_pose_transfer_v2/P02.png)

*Play bow at 27 s. Seed 1001; click for full resolution.*

### P04 — Sitting

C and E passed all three trials. A reproduced the geometry reasonably closely but failed attitude and joint stability checks. D lost its posture late in the evaluation, with mean foot RMSE reaching 16.28 cm.

[![Sitting at 27 s: reference and approaches A–E](/so101-lab/assets/autogo2_pose_transfer_v2/P04.png)](/so101-lab/assets/autogo2_pose_transfer_v2/P04.png)

*Sitting at 27 s. Seed 1001; click for full resolution.*

The time sequence is revealing: D looks like a plausible sitting controller early in the run, but by 27–30 seconds its posture is substantially different. A short evaluation could miss this failure.

[![Sitting at 5 s: reference and approaches A–E](/so101-lab/assets/autogo2_pose_transfer_v2/P04_t5.png)](/so101-lab/assets/autogo2_pose_transfer_v2/P04_t5.png)

*Sitting at 5 s. Seed 1001; click for full resolution.*

[![Sitting at 30 s: reference and approaches A–E](/so101-lab/assets/autogo2_pose_transfer_v2/P04_t30.png)](/so101-lab/assets/autogo2_pose_transfer_v2/P04_t30.png)

*Sitting at 30 s. Seed 1001; click for full resolution.*

## Why did the controllers fail?

Thirty trajectories failed the strict support criterion, twelve had forbidden contacts, nine failed attitude stability, six failed position stability, six failed joint stability and two violated joint limits. Categories overlap. None triggered the formal fall, effort-limit or unexpected-reset checks.

Fixed-reward PPO was particularly stable in position and attitude (mean maximum drift 1.00 cm and 1.28 degrees), but never passed the complete physical test. Stability alone can mean that a controller has learned to hold the wrong configuration.

## Did reward adaptation help?

Compared with B, C reduced joint RMSE by approximately 10%, foot RMSE by 13% and improved support agreement from 66.2% to 98.5%. These are encouraging observations, although the initial rewards and realized training schedules were not always matched.

D did not improve on C overall: foot RMSE increased from 4.24 to 7.82 cm and physical passes decreased from three to zero. However, the P02/D agent did not implement experimental image rendering successfully, and P04/D used additional training and reward changes. The result is a negative finding for the implemented workflow, not evidence that visual feedback is intrinsically harmful.

## Limitations and next steps

The benchmark covers only three simulated reference poses and one frozen controller per pose and method. The workspace separation was not a hard security boundary. The intended matched PPO comparison was imperfect, and visual feedback was incompletely implemented. The evaluator corrected a quaternion-order discrepancy in P01/B and P01/D and treated initial reset flags separately from resets during a trial. The strict contact criterion is sensitive to brief contact interruptions. No independent simulator replay or real-robot validation was performed.

A useful next experiment would retain the strongest baseline and refine its geometric targets directly using rendered images and numerical telemetry, without repeatedly retraining a neural policy. An oracle IK baseline would also help separate perception errors from control errors.

The central result is modest but useful: for these static pose-transfer tasks, a simple controller constructed by an agentic LLM outperformed the tested, more expensive reinforcement-learning workflows on most whole-body metrics. More elaborate learning pipelines are not automatically better controllers.
