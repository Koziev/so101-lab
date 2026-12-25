---
title: "AutoRobot v9: Symmetry-Aware PPO for Quadruped Locomotion"
date: 2026-12-25
categories:
  - Robotics
  - Agentic AI
---

## Motivation

In [AutoRobot v5.2](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v52-an-autonomous-research-agent-trains-a-quadruped-locomotion-policy-from-scratch/), an autonomous research agent trained a convincing Unitree Go2 locomotion policy from scratch using reinforcement learning. Subsequent attempts to reproduce and extend that result exposed a recurring problem: policies often learned to track velocity commands while producing asymmetric gaits or underloading one limb. Training outcomes varied considerably across random seeds.

AutoRobot v9 tests whether encouraging left-right consistency in the learned policy can improve gait quality without prescribing a particular gait.

## TL;DR

Six policies were trained from scratch in Isaac Lab on a single RTX 5080: three with the original PPO objective and three with an additional actor mirror-consistency loss. One symmetry-aware policy passed every strict locomotion test on both development and independent holdout scenarios, and also produced the best-looking gait in the human visual review. The experiment consumed **2.97 of the allocated 4.5 GPU-hours**.

<video src="/so101-lab/assets/autorobot_v9/output_grid_compressed.mp4" controls playsinline preload="metadata" width="100%"></video>

*All six runs, arranged by training seed (45, 46, 47) from left to right. Top row: original PPO (exp001). Bottom row: symmetry-aware PPO (exp002). The best gait is in the bottom-middle panel (exp002, seed 46).*

[Open the video](/so101-lab/assets/autorobot_v9/output_grid_compressed.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v9/output_grid_compressed.mp4)

<!-- more -->

## 1. Modular experiment specifications

The monolithic task description was refactored into reusable Markdown modules covering the physical environment, model interface, baseline training recipe, research methodology, resources and constraints, evaluation, experiment history and reporting requirements.

A short `TASK.md` serves as the agent's entry point, while a campaign manifest and individual experiment definitions specify the active hypotheses, seeds and GPU budgets. This separation makes subsequent experiments easier to configure and reproduce without rewriting the common requirements.

[AutoRobot v9 agent specifications](https://github.com/Koziev/so101-lab/tree/main/experiments/autorobot_v9).

## 2. Symmetry-aware PPO

The robot should respond consistently to mirrored situations. For instance, a left-turn command and its mirrored right-turn command should produce corresponding left-right reflections of the joint actions. This does not require the legs to execute identical movements at the same instant.

Inspired by [Symmetry Considerations for Learning Task Symmetric Robot Policies](https://arxiv.org/abs/2403.04359), we add an auxiliary loss to the original PPO objective:

```text
L_mirror = mean((mu(M_obs(o)) - stop_gradient(M_act(mu(o))))^2)
L_total  = L_PPO + 0.05 * L_mirror
```

Here, `mu(o)` is the actor's deterministic mean action for observation `o`, and `M_obs` and `M_act` are the verified reflection transformations for observations and actions. Reflection swaps left and right limbs with the appropriate joint-axis signs and reverses the lateral velocity and yaw-rate commands.

Only the actor's loss changes. The reward function, critic, PPO rollout data, curriculum and other training parameters remain unchanged; no mirrored samples are added to the PPO batch. Both arms use 4,096 parallel environments, 24 control steps per rollout and 1,201 updates per seed.

## 3. Results

| Metric | Original PPO (exp001) | Symmetry-aware PPO (exp002) |
| --- | ---: | ---: |
| Independently trained seeds | 3 | 3 |
| Seeds passing all strict dev and holdout gait tests | 0/3 | **1/3** |
| Mean final mirror discrepancy (RMSE, lower is better) | 0.841 | **0.233** |
| Mean holdout work per meter | 119.8 J | **98.5 J** |
| Holdout arena falls across the three terminal policies | 1 | **0** |

Mirror discrepancy decreased in all three matched seed pairs, by approximately 72% on average, with about 2% additional training time.

The strongest result was **exp002, seed 46, checkpoint model_1200**. Selected using the development data before holdout evaluation, it passed all 20 arena, 8 straight-line and 8 curved-motion holdout trials, without falls or collisions. Its bilateral support asymmetry was just 0.0074, compared with 0.0319 for the historical v5.2 exp006 reference on the same holdout suite.

Human review also ranked this policy highest. The other five videos displayed less natural movement, including a galloping-like pattern in the hind limbs while the front limbs appeared to walk. Such movement might be an interesting alternative gait at higher speeds, but these policies did not meet the strict gait criteria.

The results are promising, not conclusive: only one of three symmetry-aware runs qualified, so sensitivity to initialization and training randomness remains. All experiments took place in simulation; no real-robot validation is claimed.

The next step is to reproduce established official Go2 locomotion training recipes before conducting further optimization.

## Reproduction

### Environment setup

Follow the [AutoRobot v9 environment setup guide](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v9/specifications/ENVIRONMENT_SETUP.md). It documents the pinned Isaac Lab 3.0 source revision, Python 3.12 environment, Newton/MuJoCo-Warp physics backend, CUDA-enabled PyTorch, RSL-RL and video recording dependencies. The full standalone Isaac Sim application is not required for this Kit-less configuration.

Run the installation checks and native Go2 smoke test before starting the agentic campaign.

### Hardware and computational budgets

| Resource | Configuration / consumption |
| --- | --- |
| GPU | One NVIDIA RTX 5080 (16 GB VRAM) |
| Host | Ubuntu 22.04 LTS |
| Approved GPU budget | 4.5 hours: 30 minutes for checkpoint diagnosis (D001), 2 hours each for EXP001 and EXP002 |
| Actual GPU consumption | Approximately 2.97 hours, including training, evaluation and video recording |
| Research agent | OpenCode with DeepSeek V4.1 Flash |
| LLM token usage | Approximately 250 million tokens in total, as reported by the experiment author |

The LLM token consumption refers to the autonomous research and implementation process, not to the PPO policy's training data. PPO training and inference run locally on the GPU; the LLM is not in the robot's control loop.

### Launching the ablations

Copy the [AutoRobot v9 specifications](https://github.com/Koziev/so101-lab/tree/main/experiments/autorobot_v9) into a dedicated working directory, activate the environment described in the setup guide, and start OpenCode with DeepSeek V4.1 Flash configured as its model.

For example, using the paths in the installation guide:

```bash
source "$HOME/robotics/IsaacLab-v9/env_isaaclab/bin/activate"
cd "$HOME/polygon/autorobot_v9"
opencode
```

Submit the following prompt to the agent:

> Read TASK.md, follow all referenced specification modules and the current campaign manifest, then execute the authorized campaign. Preserve all artifacts and respect the approved budgets.

The [campaign manifest](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v9/configs/campaign.json) and [TASK.md](https://github.com/Koziev/so101-lab/blob/main/experiments/autorobot_v9/TASK.md) specify the checkpoint diagnosis and both controlled ablations, including three independent training seeds per arm. The published specifications reference historical v5.2 and v8 code and artifacts, as explained in the setup guide; those inputs are required for an exact reproduction of the original campaign.

### Finding the results and videos

The agent writes the results into the working directory. After completing the experiment, look for:

```text
FINAL_REPORT.md
PROGRESS.md
output/
  exp001/
    seed45/videos/
    seed46/videos/
    seed47/videos/
  exp002/
    seed45/videos/
    seed46/videos/
    seed47/videos/
  comparison/
```

Each seed's video directory contains `movement.mp4`, `arena.mp4` and `gait_diagnostic.mp4`. The best-performing arena demonstration is `output/exp002/seed46/videos/arena.mp4`. The combined six-policy comparison is embedded above and is also [available in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v9/output_grid_compressed.mp4).
