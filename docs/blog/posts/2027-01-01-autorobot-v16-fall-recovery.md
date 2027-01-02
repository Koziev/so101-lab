---
title: "AutoRobot v16: Learning to Recover from a Fall and Stabilize a Quadruped"
date: 2027-01-01
slug: autorobot-v16-fall-recovery-and-postural-stabilization
categories:
  - Robotics
  - Agentic AI
---

## Motivation and hypotheses

The earlier AutoRobot experiments developed locomotion policies for a simulated Unitree Go2 and explored hierarchical control in a continuous Sokoban environment [1–3]. An autonomous quadruped also needs to recover after a fall: ordinary walking policies cannot be assumed to work when the robot is lying on its back or side.

AutoRobot v16 investigated two distinct motor skills: **self-righting** (returning the torso to a belly-down orientation) and **post-recovery stabilization** (moving the limbs into a stable low posture). The longer-term aim is to let a higher-level controller select the appropriate motor skill and coordinate transitions between policies.

The main hypotheses were that an agent could discover recovery trajectories without human intervention; that specialized recovery models could outperform an undifferentiated policy; and that a separate learned stabilizer could reliably acquire and hold a standardized pose. The experiments used Isaac Lab with the Newton simulation backend in the later phases, PPO [4], and a single RTX 5080. An OpenCode research agent handled implementation, training, evaluation and logging; the low-level policies operated at 50 Hz.

## TL;DR

- **Self-righting was demonstrated**, but the fully autonomous discovery objective was not achieved. Bounded automatic trajectory searches did not produce sufficiently reliable recovery. Human-designed demonstrations were needed to make progress.
- Three specialized recovery policies were obtained for left-side, right-side and back-down starts. Their final fresh strict righting rate was **139/180 (77.2%)**; the complete suite did not pass its qualification requirements.
- A deterministic post-recovery controller was much more accurate than the learned stabilizers. It achieved **125/135 (92.6%)** strict stabilization conditional on a successful early recovery, or **125/180 (69.4%)** over all requested fallen starts.
- A learned stabilizer almost eliminated sustained sliding and greatly reduced limb oscillations. It remained admissible in 138/139 stabilization attempts, but failed the predefined target-pose criteria in all 139. It is an experimental candidate, not a qualified substitute for the procedural controller.
- State-driven switching reduced the median recovery-to-stabilization handover from a fixed 40 seconds to **3.68 seconds** for the selected learned model. This is an important practical step toward a hierarchical policy scheduler.

<video src="/so101-lab/assets/autorobot_v16/recovery_followed_by_stabilization_policies.mp4" controls playsinline preload="metadata" width="100%"></video>

*Recovery followed by stabilization, demonstrated from three initial robot configurations: lying on its back, left side, and right side.*

[Open the video](/so101-lab/assets/autorobot_v16/recovery_followed_by_stabilization_policies.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v16/recovery_followed_by_stabilization_policies.mp4)

<!-- more -->

## 1. Finding a recovery maneuver

A recovery maneuver is a contact-rich problem. The robot must generate sufficient torque to rotate its torso while avoiding configurations in which its own limbs obstruct the rotation. The first campaigns, F0, F0-R and F0-R2, investigated bounded trajectory search, explicit roll-over geometries, changes to motion timing, impulse-assisted movements, visual feedback and a time-reversal-inspired search. Reversing a sequence of joint commands is not equivalent to reversing a frictional contact trajectory; the candidate commands therefore had to be tested in forward simulation.

Several promising partial rollovers occurred. Nevertheless, none of the F0-R2 fresh holdout's 35 requested cases achieved stable or rise-ready recovery. In a corrected side-roll search, 3,840 rollouts yielded no stable or rise-ready candidate. A source-specific replay worked in three of three attempts from an oblique left-side configuration, but did not generalize to its right-side counterpart. The correct interpretation is that the bounded automatic search did not solve the problem, not that self-righting is physically impossible or that every scratch-RL algorithm must fail.

### Human demonstrations and simulator transfer

To overcome the exploration bottleneck, a small GUI was developed to manipulate the twelve joint targets manually, beginning from a side- or back-down configuration. This produced examples of successful righting. The initial recordings were made in PyBullet. Later recordings used the native Isaac Lab/Newton backend directly.

The simulator transfer was a substantial obstacle. Although all nine original PyBullet replays matched their source recordings and CPU augmentation yielded 352 accepted limited datasets, only 22/54 initial frozen Isaac transfer cases passed, and an additional validation panel passed 0/30. The transfer gate stopped the training campaign before behavior cloning or PPO. Native demonstrations and physical requalification became the primary approach. Mirrored, retimed and perturbed examples were counted separately from independent human demonstrations; augmentation did not create new independent source trajectories.

This is a meaningful negative result for the research project: the agent did not discover a sufficiently robust recovery solution without human help within the allocated search campaigns. The resulting models must be described as **human-demonstration-assisted learning**, not as wholly autonomous discovery.

## 2. Three specialized recovery policies

Recovery was subsequently split by starting orientation: left side, right side and back. The progression involved replay qualification of demonstrations, behavior cloning (BC), PPO fine-tuning, multi-seed checkpoint selection and additional native demonstrations for underrepresented or difficult orientations. Standalone BC models generally had weak closed-loop performance even when their action-prediction errors were small; the use of earlier trained PPO checkpoints was explicitly recorded rather than described as training from scratch.

The final recovery suite freezes the left and right actors from AFR Round 3.3 and the back actor from Round 3.5. In a fresh evaluation using 60 requested initial states of each type, the strict results were:

| Initial orientation | Selected actor | Strict righting | Rate |
| --- | --- | ---: | ---: |
| Left side | R3.3, seed 160452, update 100 | 40/60 | 66.7% |
| Right side | R3.3, seed 160461, update 600 | 52/60 | 86.7% |
| Back | R3.5, Arm A, seed 160651, update 200 | 47/60 | 78.3% |
| Overall | Specialized dispatch | 139/180 | 77.2% |

The denominators include invalid starts and failures. The preregistered suite required at least 70% per orientation and 80% overall, so the complete suite is **not qualified**. In particular, left-side recovery remains less reliable. Righting is not the same as standing or having four correctly placed paws: the recovered configurations may be quite asymmetric. The next motor skill must bring these different configurations to a common stable state.

## 3. Post-recovery stabilization: RL versus direct joint control

The stabilization task uses a physically verified low, symmetric four-paw-supported posture (C15), with a nominal torso height of 14.49 cm. The abdomen does not touch the floor in this target. The desired equilibrium joint angles are distinct from the commanded servo angles because the actuators settle under load. A deterministic baseline commands the twelve fixed target positions through the existing joint limits and slew limiter.

Three rounds trained independent PPO actors from random initialization, without demonstration action labels or warm starts. All used automatic initial configurations derived from actual executions of the frozen recovery policies. The first reward combined multiple pose objectives. Round 2 simplified it to a direct joint-position error, improving target accuracy but producing repetitive limb movements and substantial sliding. Round 3 retained that objective and added two terms to suppress drift and unnecessary motion near the goal:

```text
E_q = mean(abs(q - q_goal)) / 1 rad
D   = clip((||COM_xy - COM_xy_at_handover|| - 0.03 m) / 0.10 m, 0, 5)
g   = clip(1 - E_q / 0.20, 0, 1)
V   = mean(min(abs(qdot) / (1 rad/s), 10))
reward = -E_q - 0.05 * D - 0.02 * g * V
```

The position anchor is the mass-weighted whole-robot center of mass at the instant stabilization begins. The actor also receives two extra inputs describing the horizontal vector back to that anchor, expressed in body-heading coordinates. The other 135 inputs are the existing proprioceptive history. This version therefore has 137 input features. The deadband permits small shifts needed for limb rearrangement. The damping term is strongest close to the desired joint configuration. The safety failure penalty and the strict evaluation conditions remain explicit.

### Final controlled comparison

All three arms below used the same new 180-request bank, with 60 cases per orientation, independent forward simulations and the same event-driven handover detector. Contact-boundary nondeterminism caused upstream eligibility to differ between arms; the conditional denominators are retained. Stabilization was assessed for 10 seconds after the actual transition.

| Metric | R2 learned reference | R3 learned | Direct controller |
| --- | ---: | ---: | ---: |
| Eligible handovers | 135 | 139 | 135 |
| Original strict stabilization | 0/135 | 0/139 | 125/135 (92.6%) |
| Full chain, all requested | 0/180 | 0/180 | 125/180 (69.4%) |
| Enhanced stationary qualification successes | 0/135 | 0/139 | 94/135 (69.6%) |
| Mean final joint RMSE (rad) | 0.0742 | 0.2070 | 0.0210 |
| Mean final torso tilt | 2.02° | 11.84° | 0.77° |
| Mean net COM displacement (m) | 0.8318 | 0.1030 | 0.0722 |
| Mean COM excursion during last 2 s (m) | 0.1701 | 0.0001 | 0.0000 (rounded) |
| Mean joint travel (rad) | 12.424 | 1.656 | 1.785 |
| Stabilization episodes with a recorded safety violation | 7/135 | 1/139 | 10/135 |

The fivefold-plus reduction in joint travel and near elimination of continuing translational drift are the main achievements of Round 3. The direction of the trade-off is clear: the actor found a quiet equilibrium that is not the prescribed target. All 139 initiated stabilization cases missed the joint-position and rear-left paw accuracy criteria, and 137 missed the final torso-tilt criterion. The model was therefore not qualified. The direct controller qualified under the original criterion, but not the enhanced requirement that also limits displacement from the starting COM anchor. Necessary changes in posture can themselves move the center of mass: this distinction matters when interpreting the enhanced metric.

On the common upstream-eligible intersection of R3 and the R2 learned reference (124 requests), the improvements in terminal drift and joint travel remained, while joint accuracy deteriorated. Since the reward, displacement observations and training initial-state distribution changed together, the contribution of any one component has not been isolated.

The selected R3 checkpoint is `r3_seed_160753_u000200`. The three fresh training runs each completed 300 updates, and the checkpoint was selected on development data, not the independent final bank. Round 3 used 49.92 GPU minutes out of its approved 75-minute budget.

## 4. Event-driven policy transitions

The earlier tests used a fixed 40-second righting phase. Video inspection revealed that the robot often completed righting within the first few seconds and spent most of this interval idle before stabilization started.

A causal detector now watches the real state at 50 Hz. It requires valid start and cumulative recovery admissibility, torso tilt below 20 degrees, small linear and angular velocity, and a range of at most 0.10 rad for every measured joint position over a continuous two-second window. Once the guard passes, the stabilization controller takes over on the next control tick, inheriting the physical state, previous applied targets and observation history. The 40-second limit is now a timeout, not a mandatory waiting period. A motionless robot on its back cannot trigger a successful handover.

The selected learned actor's median switch time in the final evaluation was **3.68 seconds**, with a 90th percentile of 4.20 seconds. The evaluation ran the two phases continuously in the same simulated environment, without resetting or teleporting the robot. This is a practical example of a state-dependent transition between learned motor skills, not yet a full Scheduler or Planner.

## 5. Conclusion and future integration

The preferred **learned experimental candidate** for subsequent simulation-only integration is the Round 3 stabilization actor: its motion is visually much quieter and the recorded phase-admissibility rate was 138/139. This preference follows the broader objective of building a library of learned motor skills, not a claim that the actor is superior or fully qualified. One severe base/head contact violation was recorded, and its target pose is systematically incorrect. No claim is made that every attempt stayed upright. The next controller must not assume that the canonical C15 pose has been reached. The verified direct controller remains the stronger reference for precise pose acquisition and a potential guarded fallback to be tested separately.

The significant scientific outcomes from v16 are the limits of autonomous trajectory discovery in this campaign, the usefulness of human demonstrations, the benefits and limitations of specialized recovery policies, the difference between learning to stop moving and learning the precise target posture, and the feasibility of event-driven switching. The next research stage will investigate a two-level control system, using these motor skills as experimental building blocks.

The six Round 3 diagnostic videos (three learned and three direct, starting on the left side, right side and back) were recorded in the simulator and inspected locally. They demonstrate the early transition and quiet holding behavior; the learned examples do not constitute strict C15 successes. The combined recovery-and-stabilization demonstration is embedded above. No hardware testing, sim-to-real transfer, or standing-up policy was completed in v16.

## 6. Relevant papers on quadruped self-righting and recovery

What counts as a successful recovery? In v16, the **139/180** result measures whether the simulated Go2 turned belly-down. Reaching the prescribed low posture was a separate test. Several studies below follow the robot through standing or walking, and others vary the terrain under the fallen robot. Those differences in starting conditions and endpoints make direct comparisons of success rates misleading.

### Learning to roll over and coordinating motor skills

- [Learning Agile and Dynamic Motor Skills for Legged Robots](https://arxiv.org/abs/1901.08652) (2019). Hwangbo et al. trained ANYmal in simulation to use momentum and contact with the ground to turn itself upright. The physical robot succeeded in all nine tested configurations, including one in which it was nearly upside down and others in which it rested on its own legs.
- [Robust Recovery Controller for a Quadrupedal Robot Using Deep Reinforcement Learning](https://arxiv.org/abs/1901.07517) (2019). Lee et al. trained separate policies for self-righting, standing and walking, then trained a fourth network to select among them. This offers an alternative to the event-driven handover in v16, where the controller switches skills when measured conditions are met.
- [MPC-Based Reference Governor Control for Self-Righting of Quadruped Robots: Preliminary Results](https://ieeexplore.ieee.org/document/9995759/) (2022). This study focuses on the stand-up phase. A predictive controller uses the robot’s state and contact forces to guide it through reference poses. It provides a useful comparison for the question raised by the direct controller in v16 — how precisely can feedback control bring the robot to a specified posture?
- [Learning Complex Motor Skills for Legged Robot Fall Recovery](https://discovery.ucl.ac.uk/id/eprint/10175510/) (2023). Yang et al. initialized training from key postures along possible sequences of ground contacts. They evaluated the approach on four quadrupeds and two humanoids in simulation and demonstrated recovery on a physical Jueying Pro. Sampling intermediate postures offers a way to practice difficult transitions without first completing the entire maneuver.

### Estimating contact and recovering on difficult terrain

- [Dynamic Fall Recovery Control for Legged Robots via Reinforcement Learning](https://www.mdpi.com/2313-7673/9/4/193) (2024). A teacher policy trains with access to simulation data such as ground friction and external disturbances. Its rollouts provide examples for a state estimator that infers quantities such as foot contact and body speed from sensor observations.
- [Toward Self-Righting and Recovery in the Wild: Challenges and Benchmarks](https://openreview.net/forum?id=Rrbqbo3Iat) (2024). Scalise et al. evaluated teacher–student policies across a set of simulated recovery scenarios and performed initial tests on a physical robot. Their benchmark suggests a natural extension of the v16 test suite — vary the surroundings as systematically as the initial body orientation.
- [Learning an Adaptive Fall Recovery Controller for Quadrupeds on Complex Terrains](https://arxiv.org/abs/2412.16924) (2024). Lu et al. trained a controller on a simulated Unitree Go1 and tested transfer to other simulated quadrupeds, including ANYmal B and Spot. Stairs, gaps, beams and uneven stones tested whether the controller could recover when the legs encountered different support surfaces.
- [FR-Net: Learning Robust Quadrupedal Fall Recovery on Challenging Terrains through Mass-Contact Prediction](https://arxiv.org/abs/2509.11504) (2025). Lu et al. used mass-contact prediction to guide recovery and tested the controller on a physical Go2. On steep stairs, rewarding stability helped prevent the robot from tumbling downhill as it turned over. The authors’ [public Go2 implementation](https://github.com/lu-yidan/FR-Net) provides a plain PPO baseline without the paper’s prediction module.

The stair experiments highlight a distinction that also mattered in v16. A robot can finish a roll belly-down while still sliding, or stop moving with its legs far from the target pose. Recording orientation, residual motion and joint configuration separately makes it possible to tell which part of the maneuver still needs work.

## References

1. Koziev, I. (2026). [AutoRobot v5.2: An Autonomous Research Agent Trains a Quadruped Locomotion Policy from Scratch](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v52-an-autonomous-research-agent-trains-a-quadruped-locomotion-policy-from-scratch/). SO-101 Lab.
2. Koziev, I. (2026). [AutoRobot v6: Continuous Sokoban with Hierarchical Robot Control](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v6-continuous-sokoban-with-hierarchical-robot-control/). SO-101 Lab.
3. Koziev, I. (2026). [AutoRobot v13: Dual-Point Velocity Conditioning for Quadruped Locomotion](https://koziev.github.io/so101-lab/blog/2026/12/28/autorobot-v13-dual-point-velocity-conditioning-for-quadruped-locomotion/). SO-101 Lab.
4. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347). arXiv:1707.06347.
