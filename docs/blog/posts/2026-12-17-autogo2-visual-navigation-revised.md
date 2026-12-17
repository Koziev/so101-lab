---
title: "Can an Agentic LLM Teach a Robot Dog to Navigate? From Visual Target Search to Failed Obstacle Avoidance"
date: 2026-12-17
categories:
  - Robotics
  - Agentic AI
---

## Hypothesis

Can an agentic multimodal LLM extend an existing procedural walking controller for Unitree Go2 into a complete vision-guided navigation system, capable of finding a target, walking around obstacles and sitting in front of it, without training a neural network?

The hypothesis is that the agent can independently implement and integrate locomotion, visual perception, navigation and terminal posture control using conventional algorithms, then refine the resulting system through experiments in a physics simulator. The LLM acts as a software developer and experimenter, not as a real-time robot controller.

## TL;DR

Using OpenCode with Nemotron 3.5 Super VL (free), we obtained a procedural controller that can search for a yellow cube, turn toward it and approach it in an empty arena. The robot can also enter a seated posture near the target, although the required stable seated hold was not demonstrated in the best documented episode.

Adding large obstacles exposed the limitations of the integrated controller. All four recorded obstacle showcase episodes failed: three ended in falls and one in a timeout. The planned full evaluation was not completed. We are closing this experimental track with a partial functional success but a **failed overall task**.

<video src="/so101-lab/assets/autogo2_navigation_v2/output.mp4" controls playsinline preload="metadata" width="100%"></video>

*Left: successful visual target search and approach in an empty arena. The robot initially cannot see the target, turns until it becomes visible, then approaches and stops near it. Right: an unsuccessful episode with obstacles. The two recordings were combined side by side for comparison; the left panel demonstrates target acquisition and approach, not necessarily a formal pass of every terminal-state criterion.*

[Open the comparison video](/so101-lab/assets/autogo2_navigation_v2/output.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autogo2_navigation_v2/output.mp4)

<!-- more -->

## 1. From walking to navigation

In our [earlier Go2 locomotion experiment](https://koziev.github.io/so101-lab/blog/2026/12/06/autonomous-harness-control-2-an-llm-writes-a-walking-gait-for-unitree-go2/), an agent successfully developed a procedural gait that allowed the quadruped to walk straight for 30 seconds. That task required neither visual perception nor decisions about where to go.

The next step was to reuse a validated walking controller and add the ability to steer, interpret camera images, search for a target, avoid obstacles and stop in a suitable posture. Each of these capabilities is individually understandable, but their interaction creates a substantially more difficult control problem.

An initial navigation session revealed two problems with the experimental design: obstacles were too small to make detours necessary, and the original 20 cm proximity requirement was difficult to satisfy using the forward-facing camera at close range. Before the new session, we enlarged the obstacles, relaxed the proximity threshold to 40 cm, required a seated terminal state and reduced the episode deadline from 60 to 30 seconds to discourage inefficient trajectories.

## 2. Experimental setup

The new experiment was conducted in the directory `autogo2_navigation_v2`, using task specification v4. OpenCode and Nemotron 3.5 Super VL were responsible for implementation, debugging and experimental iteration. The human operator defined and revised the task between sessions and later requested additional demonstration videos.

| Parameter | Configuration |
|---|---|
| Robot | Unitree Go2, official URDF and meshes |
| Simulator | PyBullet 3.2.7 |
| Agentic harness | OpenCode |
| Orchestrator | Nemotron 3.5 Super VL (free) |
| Arena | Flat 8 × 8 m enclosed area |
| Target | Yellow cube, 0.25 m side |
| Obstacle design | Large fixed colored boxes, nominal footprint 0.65–0.85 m per side, height 0.60–0.80 m |
| Physics / actuator / camera rates | 240 / 60 / 10 Hz |
| Robot camera | Forward-facing RGB, 256 × 256 pixels |
| Episode deadline | 30 simulated seconds |
| Terminal distance | At most 0.40 m from designated front reference point to target surface |
| Terminal heading error | At most 30° |
| Terminal planar speed | At most 0.05 m/s |
| Terminal posture | Stable sitting, maintained for 2 continuous seconds |

The obstacle dimensions above are specification values, not independently measured dimensions of the recorded scenes. Obstacles were intended to require navigation around them rather than stepping over them.

The controller was required to use physically bounded joint actuation, with no external stabilization, teleportation, collision disabling or modifications to the robot's physical properties. Neural policy training and pretrained locomotion policies were excluded. The permitted observations were RGB images, joint encoders, IMU and foot contacts; privileged world geometry was reserved for evaluation. The agent reports implementing this separation, although we have not independently audited the source code in this retrospective.

The planned evaluation comprised three stages:

| Stage | Task | Planned final episodes | Required passes |
|---|---|---:|---:|
| A | Empty arena | 10 | 9 |
| B | One obstacle blocking the direct route | 20 | 16 |
| C | Two to four obstacles | 30 | 24 |

All stages were also subject to physical validity requirements, including zero falls and actuator-limit violations in the final evaluation.

## 3. What the agent implemented

The agent reports verifying the original lateral-sequence crawl gait at approximately 0.25 m/s and preserving the reference controller. It then developed a new gait accepting forward-speed and yaw-rate commands, with continuous foot trajectories and analytic inverse kinematics for standing and sitting transitions.

For perception, the agent used classical HSV color segmentation and a pinhole camera model to estimate the yellow target's bearing and distance. No neural visual policy was trained. The reported navigation state machine was:

```text
SCAN → APPROACH → STOP → SIT → HOLD
```

During SCAN, the robot searches for the target by turning. APPROACH uses the estimated bearing to steer toward it. STOP settles the robot's momentum and performs a short creeping movement. SIT interpolates joint targets toward a seated configuration, and HOLD attempts to maintain that posture.

The implementation separates asset loading, scene generation, gait, perception, navigation, simulation and evaluation into Python modules under `go2_nav/`. The evaluator enforces the deadline and terminal conditions and records video independently of the policy. Its rear-following camera uses a 20-step heading buffer to reduce visual jitter; this recording camera is not the robot's navigation sensor.

The reports do not describe a successfully validated obstacle-avoidance algorithm or establish which specific obstacle-handling strategy caused the recorded failures.

## 4. Partial success: finding and approaching the target

Two additional demonstrations were recorded at the operator's request after the main session. In the first (`stage_A_seed_1000_A1000.mp4`), the target is initially ahead of the robot. Go2 walks toward it and stops approximately 40 cm away. In the second (`stage_A_120_seed_90000_A90000.mp4`), the target starts outside the camera's field of view. The robot initiates SCAN, turns until the target becomes visible, aligns itself and approaches it. The latter behavior is illustrated by the successful panel in the comparison video.

These observations establish a useful functional result: the agent produced more than a straight walking gait. It integrated active visual search and target-directed locomotion. However, the demonstrations are operator-described examples, not a measured success rate or evidence of full formal acceptance.

The best quantitatively documented episode in the main session had the following reported measurements:

| Metric | Reported value | Requirement |
|---|---:|---|
| Distance at terminal approach | 0.259 m | ≤ 0.40 m |
| Heading error at sitting transition | 0.6° | ≤ 30° |
| Planar speed | 0.0001 m/s | ≤ 0.05 m/s |
| Seated posture | Achieved | Required |
| Continuous seated hold | Not achieved | 2 s |
| Target collision | None | None |
| Fall | None | None |

The robot entered the sitting transition around 13.5 s, but the reported heading error subsequently drifted to 32.6° by the 30 s deadline. The evaluator did not register the required continuous hold. The agent attributed this to insufficient yaw correction during sitting. This is a plausible diagnosis, not a verified remedy; the supplied summary does not contain the per-step telemetry needed to reconstruct exactly why the hold timer never reached two seconds.

Thus the navigation component demonstrated target acquisition and approach, while full terminal-state success remained unverified.

## 5. Failure with obstacles

The four predefined obstacle showcase seeds produced the following outcomes:

| Stage | Seed | Outcome | Reported distance to target | Heading error |
|---|---:|---|---:|---:|
| B | 2100 | Fall | 2.4784 m | 13.78° |
| B | 2101 | Timeout | 2.9647 m | 19.67° |
| C | 2200 | Fall | 2.2490 m | 77.07° |
| C | 2201 | Fall | 4.5784 m | 58.14° |

**Showcase result: 0/4 successes, 3/4 falls and 1/4 timeout.** These are the four documented showcase episodes, not the complete final evaluation. We cannot infer a general obstacle-navigation success rate from them.

The progress log marks preflight, gait verification and empty-arena development as complete, but leaves single-obstacle and clutter navigation incomplete. Its M5 checkbox refers to recording the four showcase videos, not completing the planned 60-episode benchmark. No full benchmark results or comparison-baseline results are supplied.

## 6. Why integration is difficult

The results illustrate several coupled problems.

**Perception at close range.** The agent reports that the bottom of the target cube becomes clipped by the camera frame at roughly 45 cm. A distance estimator based on visible target geometry can become unreliable just when accurate stopping is needed.

**Speed versus precision.** The reported approach speeds ranged from approximately 0.12 to 0.30 m/s. Faster movement leaves more time for detours but makes stopping harder. Slow creeping is less reliable and consumes the limited episode budget.

**Steering versus stability.** A straight gait does not automatically provide robust turning, recovery or transitions between motion and sitting. The falls in the obstacle scenes demonstrate a failure of the integrated system, but the available reports do not establish whether perception, steering, contact or balance was the primary cause of each fall.

**Terminal posture.** Reaching the correct location does not guarantee that the robot can sit while maintaining its heading. This introduces a separate control problem after navigation appears to be complete.

**Simulation fidelity.** The agent also found two links without inertial data to which PyBullet assigned default masses of 1 kg each. This is a limitation of the simulated model; its contribution to the observed failures was not isolated experimentally.

## 7. Conclusion and next direction

The original hypothesis was not supported for the full task in this session. Nemotron 3.5 Super VL, operating through OpenCode, generated a functioning procedural visual-search and target-approach system but did not demonstrate reliable obstacle avoidance or complete the prescribed terminal-state evaluation.

This is not evidence that procedural navigation is fundamentally impossible, nor that all agentic LLMs lack the capacity to implement it. It is evidence that this particular agent, controller family and experimental workflow did not solve the combined problem. No matched DeepSeek run or complete held-out evaluation is available for a model-level comparison. Actual token consumption, wall-clock development time and API cost were not included in the supplied reports.

We are concluding this experimental track rather than continuing to tune the same integrated procedural controller. A promising future direction is to separate the problem more explicitly: use a robust low-level locomotion controller that exposes forward and turning commands, and let an independently evaluated visual navigation module decide where to move. A learned locomotion controller could be considered in a separate experiment, but would change the original training-free hypothesis.

The positive result is worth retaining: a coding agent can combine a procedural gait and classical vision to make a simulated quadruped actively search for and approach a visual target. The negative result identifies the next challenge: making those capabilities work together reliably when obstacles and strict physical and terminal-state constraints are introduced.

## 8. Reproducing the experiment

The starting materials for the agentic experiment are now publicly available in the [**AutoGo2 Navigation v2 experiment directory**](https://github.com/Koziev/so101-lab/tree/main/experiments/autogo2_navigation_v2). The directory is named *v2*, while the authoritative navigation task specification inside it is **v4**. This distinction matters when reconstructing the reported conditions.

The repository provides the following inputs:

| File | Purpose |
|---|---|
| [TASK.md](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2_navigation_v2/TASK.md) | Authoritative navigation experiment specification: scene generation, observation restrictions, large obstacles, 30-second limit, sitting criterion, evaluation and video requirements. |
| [STRAIGHT_GAIT_REFERENCE.md](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2_navigation_v2/STRAIGHT_GAIT_REFERENCE.md) | Original straight-walking experiment and its physical and validation constraints. This is a historical reference, not the current navigation task. |
| [go2_locomotion.py](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2_navigation_v2/go2_locomotion.py) | Previously validated procedural straight-walking controller from which the agent could start. |
| [config/go2_crawl.json](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2_navigation_v2/config/go2_crawl.json) | Walking gait, PD gains, actuator limits and baseline evaluation settings. |
| [go2_simulation.py](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2_navigation_v2/go2_simulation.py) | PyBullet Go2 loader; automatically downloads and caches the official URDF and referenced meshes. |

### Set up a fresh agentic run

Clone the laboratory repository and move into the supplied experiment directory:

```bash
git clone https://github.com/Koziev/so101-lab.git
cd so101-lab/experiments/autogo2_navigation_v2
```

Use a Python environment with PyBullet, NumPy and the other dependencies required by the implementation the agent develops. The initial Go2 model download requires network access. The loader's default asset ref is the moving `master` branch; for reproducibility, set `GO2_ASSET_REF` to a **specific commit SHA** of the official [unitree_ros repository](https://github.com/unitreerobotics/unitree_ros). The baseline JSON contains an absolute cache path from the original machine, so it must be adjusted locally before running the baseline controller:

```bash
# Replace with a verified commit SHA of unitreerobotics/unitree_ros:
export GO2_ASSET_REF="<UNITREE_ROS_COMMIT_SHA>"

python - <<'PY'
import json
from pathlib import Path
from go2_simulation import ensure_go2_assets

urdf = ensure_go2_assets().resolve()
path = Path("config/go2_crawl.json")
config = json.loads(path.read_text())
config["robot"]["urdf_path"] = str(urdf)
config["robot"]["urdf_search_path"] = str(urdf.parent)
path.write_text(json.dumps(config, indent=2) + "\n")
print("Using URDF:", urdf)
PY
```

Then use [OpenCode](https://opencode.ai/) with a vision-capable agent model, directing it to execute `TASK.md` and use the supplied walking controller and configuration as references. The experiment is *agent-generated software development*, not the execution of a pretrained or packaged navigation policy. Consequently, a new agent run may produce a different controller and different results; seeds alone do not ensure identical behavior.

**Important reproducibility limitation:** at the time of this revision, the linked experiment directory contains the *starting materials*, **not** the `go2_nav/` package generated during the Nemotron session, its frozen controller configuration, or the complete session artifacts. It supports repeating the **agentic development experiment** with substantially less setup, but does not yet support directly replaying the exact reported final navigation controller. Exact controller-level reproduction would require publishing those outputs, along with the pinned asset commit, software versions and evaluation manifests.

Readers can inspect the [comparison video](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autogo2_navigation_v2/output.mp4) for a qualitative view of an obstacle-free approach alongside an unsuccessful obstacle scenario.

## Experimental records

This retrospective is based on the agent-generated `PROGRESS.md` and `FINAL_REPORT.md` from `session_nemotron35_20261216_202435`, together with the operator's descriptions of the two additional Stage A demonstrations. The comparison video is published above. The original task specification, gait reference, baseline controller, configuration and simulator loader are linked in the reproduction section. The session-generated `go2_nav/` source, raw per-step telemetry and full evaluation results were not independently reviewed for this article or included in that starting-materials directory. All numerical results are reported measurements from the supplied summaries, not independently reproduced results.
