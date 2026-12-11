---
title: "Teaching a Robot Dog to Replicate a Pose from Photographs with an Agentic LLM"
date: 2026-12-11
categories:
  - Robotics
  - Reinforcement Learning
  - Agentic AI
---

Can an agentic multimodal LLM turn photographs of a desired robot posture into a working reinforcement-learning controller, without being given the target joint angles or a human-designed pose reward?

In this experiment, `autogo2_pose_transfer`, we gave OpenCode, connected to DeepSeek V4.1 Flash, two photographs of a sitting Unitree Go2 and asked it to develop a policy that would acquire and maintain a similar pose. The agent completed the research and training loop in approximately 98 minutes, using 53.8 million accounted LLM tokens and approximately 66 minutes of GPU-job time on a single RTX 5080.

The resulting policy passed all three physical validation trials. Visual reproduction was approximate rather than exact.

<!-- more -->

## 1. From motion transfer to static pose transfer

Our earlier [Go2 experiment](https://koziev.github.io/so101-lab/blog/2026/12/06/autonomous-harness-control-2-an-llm-writes-a-walking-gait-for-unitree-go2/) demonstrated autonomous procedural locomotion. The subsequent [H2 reinforcement-learning experiment](https://github.com/Koziev/so101-lab/blob/main/docs/blog/posts/2026-12-10-autoh2-rl.md) demonstrated sustained humanoid walking in Newton, although it failed the full quantitative validation protocol.

The next research question was whether desired behavior could be specified visually instead of through explicit trajectories or numerical reward targets. Initial attempts at video-guided reward engineering proved cumbersome. Static pose transfer removes temporal alignment and reference velocity estimation, while retaining the core challenge of translating visual observations into physically meaningful objectives.

The agent received two uncalibrated photographs of a robot dog in a sitting posture. No reference joint angles, motor telemetry, camera calibration or target coordinates were supplied. The robot model and telemetry from its own simulations were available. The desired behavior was to start from ordinary standing, acquire the depicted pose and maintain it without falling.

## 2. Experimental setup

| Parameter | Value |
|---|---|
| Robot | Unitree Go2, 12 actuated joints |
| Agentic harness | OpenCode |
| LLM | DeepSeek V4.1 Flash |
| Simulator | Isaac Lab 3.0.0, Newton MJWarp |
| RL algorithm | RSL-RL PPO |
| GPU | NVIDIA RTX 5080, 16 GB |
| Parallel environments | 4,096 |
| Physics / policy frequency | 200 / 50 Hz |
| GPU-job budget | 4 hours |
| LLM token budget | 100 million |
| Evaluation | Three 30-second trials |

The agent was free to inspect images, run numerical experiments, implement training code, design rewards and revise them. A supervisor tracked resource consumption and GPU jobs. No human feedback was provided during the autonomous research run.

The official Go2 asset was downloaded locally. Isaac Sim / Kit was not installed: physics ran in Newton MJWarp and images were produced by the Newton Warp renderer. The reported throughput benchmark reached approximately 467,000 environment transitions per second at 4,096 environments.

## 3. From photographs to geometric targets

These are the two original reference photographs supplied to the agent. They show the desired sitting posture from different viewpoints.

<div style="display:flex; flex-wrap:wrap; align-items:center; justify-content:center; gap:16px;">
  <img src="/so101-lab/assets/autogo2_pose_transfer/dog_sitting_1.jpg" alt="Original reference photograph, oblique side view" style="width:46%; height:auto;">
  <img src="/so101-lab/assets/autogo2_pose_transfer/dog_sitting_2.jpg" alt="Original reference photograph, front view" style="width:46%; height:auto;">
</div>

*Original reference photographs used as the visual specification for the experiment.*

Rather than immediately training a policy, the agent inferred a low base, a strongly nose-up torso, forelegs reaching downward and hind legs extending behind the body. The unknown camera geometry made the precise three-dimensional pose ambiguous.

The agent implemented inverse kinematics using the simulator's forward kinematics, explored candidate configurations and tested a smooth four-second transition using ordinary PD control. A feasibility probe reached a stable approximate equilibrium with a base height of 0.206 m and 1.9 cm of drift over a 14-second run.

This was an important intermediate step: a geometrically plausible target is not necessarily a stable equilibrium under gravity, contact forces and compliant actuators. The agent also found that increasing PD gains caused numerical instability and retained the official gains of Kp=25 and Kd=0.5.

## 4. Autonomous reward engineering

The training process involved several failed approaches before a usable controller emerged.

| Development run | Result |
|---|---|
| Static exponential rewards, 1,500 iterations | Negative reward at reset encouraged early termination |
| Positive static rewards, 100 iterations | Survived but remained in a crouch |
| Triangular tracking kernels, 1,500 iterations | Reached approximately 21 degrees of torso pitch |
| Time-interpolated targets, 300 iterations | Reached approximately 48 degrees of pitch |
| Extended warm start, 2,000 iterations | Regressed; rejected |
| Equilibrium-adjusted targets, 800 iterations | Produced the selected stable candidate |
| Higher-pitch ablation, 500 iterations | No reported visual improvement; more soft-limit terminations |

The major breakthrough was a time-dependent reward target. Instead of asking the policy to immediately reproduce a distant posture, the agent interpolated the desired joint configuration, body orientation, height and foot placement from standing toward the target over three seconds.

The policy received the transition phase as an additional observation. The final controller used 47-dimensional observations and 12 joint-position residual actions. Training started from random weights; subsequent fine-tuning used only checkpoints generated within this experiment.

These runs were sequential development experiments, not matched-budget causal ablations. Their changing training rewards should not be interpreted as directly comparable scores.

## 5. Final physical validation

The selected checkpoint was frozen before evaluation. Three deterministic-policy trials used seeds 1001–1003 and slightly perturbed standing initial conditions. Each trial lasted 30 seconds, without resets, with a five-second acquisition window followed by a 25-second holding window.

| Metric | Seed 1001 | Seed 1002 | Seed 1003 |
|---|---:|---:|---:|
| Acquisition time | 2.28 s | 2.24 s | 2.30 s |
| Final base height | 21.12 cm | 21.12 cm | 21.12 cm |
| Final nose-up pitch | 46.59° | 46.59° | 46.59° |
| Maximum hold displacement | 1.77 cm | 1.78 cm | 1.76 cm |
| Maximum hold attitude change | 1.92° | 1.92° | 1.90° |
| Maximum hold joint RMS deviation | 0.0533 rad | 0.0532 rad | 0.0527 rad |
| Falls / resets | 0 / 0 | 0 / 0 | 0 / 0 |
| Physical acceptance | Pass | Pass | Pass |

The displacement, attitude and joint-deviation limits were 5 cm, 5 degrees and 0.10 rad respectively. All four feet remained in contact throughout the hold. No hard joint-limit violations, actuator-effort violations or forbidden body contacts were reported. The right front calf did operate close to its soft comfort limit.

## 6. Visualization

The following two videos show the same deterministic seed-1001 simulation from fixed camera viewpoints. The robot acquires the posture in approximately 2.3 seconds and maintains it for the remainder of the 30-second episode.

**Oblique view**

<video src="/so101-lab/assets/autogo2_pose_transfer/go2_pose_transfer_oblique.mp4" controls width="100%"></video>

**Side view**

<video src="/so101-lab/assets/autogo2_pose_transfer/go2_pose_transfer_side.mp4" controls width="100%"></video>

Both videos contain 900 chronological frames at 30 FPS, encoded as H.264 at 640 × 360. They were generated by a deterministic rerun of the frozen evaluation protocol, not by additional training. The publication report records bit-identical control-relevant telemetry relative to the original seed-1001 trial; the diagnostic reward scalar differed because of the rendering loop's substep evaluation. The frozen checkpoint hash was unchanged.

The achieved posture resembles the reference photographs in its low body position and nose-up orientation. However, the comparison also reveals meaningful differences: the simulated robot's rear knees are more elevated, its hind-leg geometry differs, and the forefeet are more widely splayed in the front view. The reference photographs appear to show the rear limbs resting much closer to the floor. Exact contact states and three-dimensional angles cannot be recovered reliably from these uncalibrated images alone.

The result is therefore an approximate pose transfer, not an exact reconstruction.

## 7. Computational cost

| Resource | Consumption |
|---|---:|
| Autonomous research wall time | 1 h 37 min 39 s |
| Accounted LLM tokens | 53,832,361 |
| Agent steps | 246 |
| Research GPU jobs | 70 |
| Research GPU-job time | Approximately 65.9 min |
| Publication GPU-job time | 98.26 s |
| Total GPU-job time | Approximately 67.5 min |
| Total GPU budget consumed | 28.1% |

The token and wall-time figures describe the original autonomous research run, excluding the later publication stage. Monetary LLM cost was not recorded in the supplied results. GPU-job time includes startup, diagnostics, benchmarking, training and evaluation, rather than only optimization or active GPU utilization.

## 8. What has been demonstrated?

The experiment supports the feasibility of autonomous image-guided RL development: the agent inferred useful geometric constraints from photographs, developed a physical task, designed and revised rewards, trained a policy and validated sustained stability.

The physical result is successful (3/3 trials), while visual similarity is partial. No independent geometric ground truth was available for the reference photographs, and the contribution of iterative visual criticism was not isolated from numerical reward engineering.

Another important observation is that the agent's own IK + PD feasibility controller already achieved an approximate stable posture. A matched comparison against this simpler controller is needed before claiming an advantage for reinforcement learning in static pose transfer.

Future experiments could compare fixed image-derived rewards, numerical reward revisions and combined visual/numerical feedback under matched budgets. Simulator-generated reference photographs with hidden geometric ground truth would allow objective pose-error measurement. More diverse poses and cross-embodiment examples could then lead toward full pose and motion pattern transfer.

For now, we conclude this experiment without further training. It demonstrates that photographs can serve as the behavioral specification for an autonomous reward-engineering and RL workflow, while leaving the accuracy and incremental value of the visual critic as open research questions.
