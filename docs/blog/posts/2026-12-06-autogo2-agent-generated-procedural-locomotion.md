---
date: 2026-12-06
categories:
  - Project
  - Lab notes
tags:
  - Unitree Go2
  - PyBullet
  - OpenCode
  - DeepSeek
  - agentic robotics
  - procedural locomotion
  - quadruped
---

# Autonomous Harness Control 2: An LLM Writes a Walking Gait for Unitree Go2

## Idea and hypothesis

Earlier SO-101 experiments explored trained vision-language-action policies and a different route to robotics: using an LLM inside a coding-agent harness to build robot-control software. This experiment shifts from tabletop manipulation to quadruped locomotion and asks a focused question:

> Can a general-purpose LLM, working through a coding harness, autonomously write, debug and validate a procedural gait controller that makes a Unitree Go2 walk forward for 30 seconds in PyBullet—without reinforcement learning, a pretrained locomotion policy or artificial stabilization?

The distinction matters. The LLM is **not** being called every simulation step to choose joint torques. It works as a software engineer, implementing a conventional procedural controller. Once written, the Python program runs the gait autonomously, at the simulator's control frequency, without LLM inference in the control loop.

This is a test of agentic control-system development, not end-to-end learned robotic control or real-world Go2 deployment.

## Setup and constraints

| Component | Configuration |
|---|---|
| Robot | Unitree Go2 quadruped, 12 actuated leg joints |
| Physics | PyBullet, [Unitree Go2 URDF and model assets](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2_description) |
| Harness | OpenCode |
| Orchestrating LLM | DeepSeek V4.1 Flash |
| Implementation | Procedural Python controller; no RL training or pretrained gait policy |
| Reported API cost | **$0.56** |
| Tokens consumed | **20,795,041** |
| Acceptance test | Three independent 30-second simulator trials |

The robot model comes from the official Unitree [`go2_description` directory](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2_description), including the URDF and its associated assets. I provided the agent with the starter [simulation script](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/go2_simulation.py), which loaded the URDF, the ground plane and a third-person camera, but did not make the robot move. The [task specification](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/go2_opencode_task_specification.md) left the gait architecture open while imposing strict physical and evaluation requirements.

The central anti-cheating condition was that **all locomotion and balance must come from torques at the 12 leg joints and ordinary ground contact**. The agent could not edit the URDF's physical model, apply external stabilization forces, tether the robot, teleport it during evaluation, or modify gravity and contact properties to make walking easier. Joint effort and velocity constraints had to be checked against the URDF. Successful locomotion had to last at least 30 simulated seconds, cover at least 3 m, stay within lateral and heading tolerances, and be repeatable in three fresh simulations.

The original specification named Qwen4-35B-A3B as the intended model. **The completed run reported here instead used DeepSeek V4.1 Flash in OpenCode.** This is therefore a result for the DeepSeek setup, not a measured result for Qwen4-35B-A3B.

## What the agent implemented

The resulting [go2_locomotion.py](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/go2_locomotion.py) is a self-contained simulator, locomotion controller, evaluator and recorder. Its final configuration is stored in [go2_crawl.json](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/config/go2_crawl.json).

### From trot to a slower crawl

The first successful standing experiments were followed by attempts at a diagonal trot. Those attempts were unsuccessful: after an important motor-control bug was fixed, the robot moved approximately 0.43 m **backward** over eight seconds in one test; across the parameter sweep, a better candidate traveled about 0.27 m forward but turned about 22°. Swing feet dragged, supporting feet slipped, and the two-leg support pattern proved troublesome in this model.

The agent changed strategy and developed a **lateral-sequence crawl gait**. The legs move in the order **rear-left → front-left → rear-right → front-right**, with phase offsets 0, 0.25, 0.5 and 0.75. Each leg spends 80% of its cycle in stance, producing a predominantly three-foot support pattern with brief four-foot overlaps. This sacrifices speed in favor of stability.

| Gait parameter | Final value |
|---|---:|
| Cycle period | 0.9 s |
| Duty factor (stance fraction) | 0.80 |
| Stride length | 0.16 m |
| Swing foot clearance | 0.07 m |
| Body height target | 0.30 m |
| Standing-to-walking ramp | 1.5 s |
| Physics and joint-control frequency | 240 Hz |
| Initial settling | 2 s, excluded from evaluation |

During stance, each foot is swept backward relative to its hip; ground contact then propels the body forward. During swing, it returns along a smooth lifted trajectory. An analytic two-link inverse-kinematics solver maps the desired foot coordinates to thigh and calf joint targets, while hip abduction stays at zero. The initial standing posture is also derived analytically.

### Servo control, not synthetic forces

At each 1/240-second physics step, the controller computes joint targets and applies explicit bounded PD torques:

\[
\tau = \operatorname{clip}\!\left(K_p(q_{\mathrm{desired}}-q)-K_d\dot q,\;-\tau_{\max},\;\tau_{\max}\right).
\]

The final proportional gains for hip/thigh/calf are **60 / 80 / 100 N·m/rad**, and derivative gains are **1.5 / 2.0 / 2.5 N·m·s/rad**. Torque limits are taken from the URDF (23.7 N·m for the hip and thigh, 45.43 N·m for the calf). The program checks joint mappings and limits at startup; it does not rely on arbitrarily unlimited motors.

A particularly instructive debugging step was discovering that PyBullet's **default velocity motors were locking the joints**, even when the new torque-control code appeared to send commands. Explicitly disabling those default motors with zero-force velocity control made the subsequent torque commands effective.

The gait is **open-loop at the body level**: its control inputs are the gait clock and measured joint positions/velocities. It does not feed simulated base position, attitude, heading or contact state into the locomotion controller. PyBullet ground-truth base state is used for metrics, telemetry and the follow camera, not to stabilize the robot. This is a useful separation between controller and evaluator, but it does not imply robustness to disturbances.

## Development and experimental validation

The published [experiment log](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/artifacts/experiment_log.md) preserves the debugging history: standing tests, the default-motor fix, failed trot trials, a crawl-parameter sweep and the final evaluation. The agent selected the 0.9-second crawl after comparing eight parameter combinations over ten-second tests. That candidate moved 1.321 m in ten seconds while keeping lateral deviation to 0.033 m and maximum heading deviation to 5.77°.

The final evaluation used a fixed timestep, flat stationary plane, 2 s of settling and then exactly **7,200 simulation steps (30 s)** of locomotion. Each final trial started in a fresh simulation with the same nominal conditions.

### Results

| Metric | Required | Observed per trial |
|---|---:|---:|
| Continuous locomotion | ≥ 30 s | **30.0 s** |
| Forward displacement | ≥ 3.0 m | **4.472 m** |
| Average forward speed | ≥ 0.10 m/s | **0.149 m/s** |
| Maximum lateral deviation | ≤ 0.30 m | **0.054 m** |
| Maximum heading deviation | ≤ 15° | **5.77°** |
| Maximum roll / pitch | ≤ 45° each | **4.96° / 3.61°** |
| Falls / torso-ground contacts | 0 | **0 / 0** |
| Non-foot ground contact steps | Report | **0** |
| Joint velocity violations | 0 | **0** |
| Joint-target clamps / effort saturation | 0 | **0 / 0** |

**All three final trials passed.** The measured forward progress in successive five-second windows was 0.537, 0.783, 0.784, 0.786, 0.789 and 0.794 m, so the robot did not merely drift forward at the start and stop. The largest commanded torque was 24.12 N·m at a calf joint, below the corresponding 45.43 N·m effort limit. The largest measured joint speed was 8.79 rad/s, below its joint's limit.

There is an important reproducibility qualification: **all three trials used identical nominal starting conditions and deterministic simulation settings**. They consequently produced identical reported metrics (and the three published MP4 files have identical contents). This establishes consistency under the specified fixed conditions, not robustness across randomized starts, terrain, friction or disturbances. Detailed trial records are in [results.json](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/artifacts/results.json).

## Videos: the three successful trials

All videos show the complete measured 30-second locomotion interval from the PyBullet follow camera. They were rendered in DIRECT mode and encoded as 640×480 H.264 MP4 at 30 FPS. The recordings contain 901 frames, including a final-state frame. Because the trials are deterministic and start identically, these are repeatability recordings rather than three visually different scenarios.

### Trial 1

<video src="/so101-lab/assets/autogo2/trial_001_success.recoded.mp4" controls width="100%"></video>

[Open video on the project site](/so101-lab/assets/autogo2/trial_001_success.recoded.mp4)

### Trial 2

<video src="/so101-lab/assets/autogo2/trial_002_success.recoded.mp4" controls width="100%"></video>

[Open video on the project site](/so101-lab/assets/autogo2/trial_002_success.recoded.mp4)

### Trial 3

<video src="/so101-lab/assets/autogo2/trial_003_success.recoded.mp4" controls width="100%"></video>

[Open video on the project site](/so101-lab/assets/autogo2/trial_003_success.recoded.mp4)

The video files are included in the website source at `docs/assets/autogo2/`, using the same site-local embedding convention as Experiment 16. They are also archived alongside the experiment artifacts.

## Important caveat: the URDF's mass is wrong

The agent's model audit discovered an issue that materially affects how the outcome should be interpreted. **Nine links in the supplied Go2 URDF have no inertial definitions**: eight lower-leg cover links and the front-camera link. PyBullet assigns each an implicit 1 kg mass, resulting in a loaded total of **25.087 kg**, whereas the sum of explicitly specified inertial masses is **16.087 kg**.

The agent did **not** edit the URDF or change link dynamics in the final evaluation: the benchmark used the model exactly as loaded. However, the extra approximately 9 kg, much of it in the lower legs, alters the mass distribution, center of mass and dynamics. In a separate diagnostic with reduced cover masses, the robot fell; that diagnostic was not part of the final result. Thus, the successful crawl cannot be treated as evidence that the same parameters will work on a physically accurate Go2.

This is especially relevant to the task's ambition of hardware transfer. The controller satisfies its stated simulation acceptance conditions, but the simulated model itself is not a sufficiently faithful hardware proxy. The [original Unitree Go2 model directory](https://github.com/unitreerobotics/unitree_ros/tree/master/robots/go2_description) provides the URDF used here; the loaded-model findings are documented in the [model audit](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/artifacts/model_audit.json).

A second practical limitation was graphical: loading the supplied DAE visual assets hung the PyBullet GUI in the available headless X environment. The agent used PyBullet DIRECT mode and `getCameraImage` with TinyRenderer for the final videos. This did not change the robot's motion physics.

## What this experiment demonstrates

The meaningful result is that a general-purpose LLM, mediated by OpenCode, **produced an executable procedural robot controller, debugged the simulator integration, changed gait strategy after failed tests, tuned parameters, and supplied reproducible metrics and video evidence**. It did this without training a learned locomotion policy. The recorded usage was **20,795,041 tokens** for **$0.56** in reported API cost; these figures describe the agent-development session, not the runtime cost of the resulting gait controller.

This is also different from the earlier SO-101 agentic manipulation experiment in which modifying grasp mechanics invalidated an apparent success. Here, the final implementation reports actuator-only control with unchanged URDF physics and no external stabilization; the published evaluation backs that claim with joint telemetry and contact checks. Nevertheless, the inherited mass defect means that **passing the simulator task and demonstrating hardware-transferable locomotion are different conclusions**.

The next sensible experiments are to correct and independently validate the URDF inertials, rerun the same evaluation against a physically representative model, add IMU/body-state feedback, and test terrain, friction and starting-state variations. Those steps would reveal whether the agent can move from a controller tuned to one deterministic simulator setup toward a genuinely robust quadruped locomotion strategy.

## Code and reproducibility

All sources, configuration, logs and evaluation artifacts are in [experiments/autogo2](https://github.com/Koziev/so101-lab/tree/main/experiments/autogo2). To reproduce the final evaluation from that directory with the Unitree model assets installed:

```bash
python3 go2_locomotion.py --mode direct --trials 3 --duration 30 --settle 2 \
  --video --outdir artifacts
```

See the [README](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/README.md) for environment requirements and path configuration, the [task specification](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/go2_opencode_task_specification.md) for evaluation rules, the [experiment log](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/artifacts/experiment_log.md) for tuning history, and [results.json](https://github.com/Koziev/so101-lab/blob/main/experiments/autogo2/artifacts/results.json) for the numerical records.
