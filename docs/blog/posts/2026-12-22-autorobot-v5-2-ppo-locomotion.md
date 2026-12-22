---
title: "AutoRobot v5.2: An Autonomous Research Agent Trains a Quadruped Locomotion Policy from Scratch"
date: 2026-12-22
categories:
  - Robotics
  - Agentic AI
---

## Hypothesis

Can an autonomous AI research agent independently develop, train, evaluate and improve a neural locomotion policy for Unitree Go2, enabling the robot to explore an obstacle-filled arena?

Unlike our earlier experiments with agent-generated procedural walking controllers, AutoRobot v5.2 uses reinforcement learning to discover locomotion strategies from scratch. The agent acts as a researcher and software developer rather than a real-time robot controller.

## TL;DR

The experiment produced a successful neural locomotion policy using Proximal Policy Optimization (PPO), trained entirely from scratch on a single NVIDIA RTX 5080.

The selected policy, **exp006**, demonstrated stable walking, turning and substantially improved gait symmetry. In ten extended simulation episodes lasting ten minutes each, the robot covered an average of **91.32% of the accessible arena without a single fall**. Brief obstacle contacts occurred in three episodes.

The entire experimental campaign, including unsuccessful configurations and independent training replications, consumed less than four GPU-hours of training.

<video src="/so101-lab/assets/autorobot_v5.2/video.mp4" controls playsinline preload="metadata" width="100%"></video>

*Unitree Go2 controlled by the exp006 neural locomotion policy in a simulated obstacle-filled arena, viewed from a camera attached to the robot. Camera images are used for visualization only and are not supplied to the policy.*

[Open the video](/so101-lab/assets/autorobot_v5.2/video.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v5.2/video.mp4)

<!-- more -->

## 1. Experimental setup

The robot operates inside a 20 × 20 m enclosed arena containing ten randomly positioned rigid obstacles. Its objective is to visit as much of the accessible area as possible while maintaining stable and efficient locomotion.

| Parameter | Configuration |
|---|---|
| Robot | Unitree Go2 |
| Simulation framework | Isaac Lab 3.0 |
| Physics backend | Newton MJWarp |
| Training framework | RSL-RL 5.5.1 |
| Learning algorithm | PPO |
| Training GPU | NVIDIA RTX 5080, 16 GB |
| Arena | 20 × 20 m |
| Obstacles | 10 boxes, 0.5 × 0.5 × 1.0 m |
| Parallel training environments | 4,096 |
| Pretrained policy | None |
| Total training budget | 4 GPU-hours |

The control architecture separates navigation from locomotion:

- A deterministic, map-aware navigation algorithm selects destinations and generates forward velocity and turning commands.
- A neural locomotion policy translates these commands and proprioceptive observations into joint control actions.

The neural policy has no access to the obstacle map, planned paths, visited-cell information or camera images. Its task is to execute locomotion commands reliably, rather than independently solve the navigation problem.

## 2. Learning to walk from scratch

The locomotion policy is trained using the PPO Actor-Critic architecture. The Actor generates joint control actions, while the Critic estimates expected future rewards and provides training signals through Generalized Advantage Estimation (GAE).

Thousands of simulated robots collect experience simultaneously. PPO repeatedly updates the policy using this experience, after which fresh trajectories are generated using the updated policy.

No expert demonstrations, pretrained locomotion weights or manually designed walking trajectories are required.

The research agent developed and evaluated seven experimental configurations. The initial attempts exposed an important reinforcement learning problem: a robot can maximize certain reward components by standing still or turning in place instead of actually walking.

The agent addressed these failures by modifying the velocity-tracking rewards, introducing a curriculum and making angular tracking rewards conditional on forward progress when forward motion was requested.

The resulting configuration, exp004, successfully learned functional locomotion and became the reference for subsequent experiments.

## 3. Seven experiments and an unexpected result

The agent subsequently investigated whether the successful training configuration was reproducible and whether gait symmetry could be improved.

| Experiment | Main modification | Outcome |
|---|---|---|
| exp001 | Initial reward configuration | Standing instead of walking |
| exp002 | Modified velocity-tracking rewards | Turning without useful forward motion |
| exp003 | Heading curriculum | Insufficient locomotion |
| exp004 | Forward-progress-dependent angular reward | Successful locomotion |
| exp005 | Independent replication, seed 43 | Successful but asymmetric gait |
| **exp006** | **Independent replication, seed 44** | **Successful and balanced gait** |
| exp007 | Explicit gait-symmetry reward | Improved symmetry but increased mechanical work |

One of the most interesting findings was that changing only the training seed could produce substantially different walking strategies.

The exp004 and exp005 policies developed asymmetric gaits, whereas exp006 learned a much more balanced gait without any additional symmetry-specific reward.

An explicit symmetry penalty in exp007 also improved gait balance, but increased mechanical work per metre by approximately 23%. This exceeded the predefined efficiency safeguard.

Consequently, exp006 was selected as the final policy.

## 4. Evaluation results

The selected exp006 checkpoint was evaluated on 20 previously unseen arena scenarios after policy selection.

| Metric | exp004 | exp006 |
|---|---:|---:|
| Falls | 0 | 0 |
| Episodes with obstacle collisions | 0 | 0 |
| Mean visited cells | 16.35 | **16.85** |
| Coverage relative to kinematic reference | 1.146 | **1.177** |
| Linear velocity tracking error | **0.089 m/s** | 0.113 m/s |
| Angular velocity tracking error | 0.055 rad/s | **0.053 rad/s** |
| Gait asymmetry index (lower is better) | 0.255 | **0.035** |
| Mechanical work per metre | 88.12 J/m | 88.12 J/m |

The selected policy reduced the gait asymmetry index by approximately 86% without increasing mechanical work per metre, although its forward velocity tracking error was higher.

### Long-duration evaluation

Both exp004 and exp006 were also evaluated in ten 600-second simulation episodes on a common benchmark.

| Metric | exp004 | exp006 |
|---|---:|---:|
| Completed episodes | 10/10 | 10/10 |
| Falls | 0 | 0 |
| Episodes with obstacle contacts | **0/10** | 3/10 |
| Mean arena coverage | 89.65% | **91.32%** |
| Episodes reaching at least 90% coverage | 4/10 | **7/10** |
| Mechanical work per metre | **82.92 J/m** | 84.72 J/m |

The obstacle contacts observed with exp006 were brief, accounting for approximately 0.03% of the total evaluation time. Nevertheless, they represent a genuine robustness limitation compared with exp004.

Neither policy achieved complete arena coverage within ten minutes. The deterministic navigation reference also failed to reach 100%, suggesting that the fixed coverage algorithm and time horizon contribute to this limitation.

## 5. Computational cost

The complete campaign used a single consumer-grade GPU.

| Metric | Value |
|---|---:|
| Total training time across all experiments | 3.852 GPU-hours |
| Full exp006 training run | 37.8 minutes |
| Selected exp006 checkpoint | Iteration 500 of 2,000 |
| Estimated training time to selected checkpoint | Approximately 9.5 minutes |
| Peak GPU memory consumption during exp006 | Approximately 4.5 GiB |

Evaluation and video recording were accounted for separately from the training budget.

The relatively low computational cost makes systematic investigations of locomotion training strategies feasible on consumer hardware.

## 6. Conclusions and future work

AutoRobot v5.2 demonstrates that an autonomous research agent can develop a functional neural locomotion policy from scratch, identify failures in reward design, conduct independent replications and select an improved policy using quantitative evaluation criteria.

The experiment also highlights the importance of evaluating reinforcement learning policies across multiple training seeds. Successful locomotion does not necessarily imply that the learned gait is balanced, efficient or reproducible.

Several directions are particularly interesting for future experiments:

- Increasing the number of parallel simulation environments to improve GPU utilization.
- Investigating the effect of PPO rollout length on sample efficiency and locomotion quality.
- Developing adaptive rollout-length schedules based on training progress or Critic prediction quality.
- Comparing state-independent and state-dependent Gaussian exploration strategies.
- Improving long-duration collision avoidance while preserving gait symmetry and efficiency.

These experiments could shift the research focus from reward engineering toward systematic optimization of the reinforcement learning algorithm itself.

The current results remain simulation-only. Real-world deployment, learned visual perception and generalization to other robots have not yet been demonstrated.

## Experimental records

The experiment specifications, research notes, logs and evaluation reports are available in the public repository:

- [AutoRobot v5.2 experiment directory](https://github.com/Koziev/so101-lab/tree/main/experiments/autorobot_v5.2)
- [Original task specification](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v5.2/AUTOROBOT_V5_2_TASK.md)
- [Extended experiment specification](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v5.2/AUTOROBOT_V5_2_EXTENSION_TASK.md)
- [Experiment README](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v5.2/README.md)
- [Chronological experiment log](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v5.2/EXPERIMENT_LOG.md)
- [Final report](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v5.2/FINAL_REPORT.md)
- [Extended experimental campaign report](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v5.2/EXTENSION_REPORT.md)
