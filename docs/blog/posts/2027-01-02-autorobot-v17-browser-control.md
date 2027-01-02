---
title: "AutoRobot v17: Hierarchical Quadruped Control in a Web Browser"
date: 2027-01-02
slug: autorobot-v17-hierarchical-quadruped-control-in-a-web-browser
categories:
  - Robotics
  - Agentic AI
---

## Motivation and hypotheses

The preceding AutoRobot experiments developed specialized neural network policies for locomotion, posture control and fall recovery. Instead of asking one network to learn the entire repertoire of quadruped behavior, the project now investigates a hierarchy: individual motor policies execute at a fixed control frequency, while a higher-level controller selects and coordinates them. Earlier experiments with continuous Sokoban [1], dual-point velocity conditioning [2] and self-righting [3] provided the foundations.

AutoRobot v17 tested three hypotheses: that previously learned policies can be combined in a continuous episode by a procedural Scheduler, that the resulting system can be transferred from Isaac Lab to native MuJoCo without retraining, and that physics, policy inference, scheduling and visualization can all run in real time inside an ordinary web browser.

## TL;DR

- Six frozen learned policies were integrated into a state-driven hierarchical controller. The final Isaac Lab integration completed three out of three prescribed rendered episodes.
- The same policies were transferred to native MuJoCo and subsequently to MuJoCo WebAssembly and ONNX Runtime Web. No neural network weights were changed.
- **The browser executes the entire simulation locally at 200 Hz physics and 50 Hz policy control, with approximately 60 FPS rendering on an Intel UHD Graphics 630.** No discrete GPU or simulation server is needed.
- Without rendering or real-time pacing, the browser executed 62.9–70.8 simulated seconds per wall-clock second on the test workstation. The foreground simulation maintained real time with zero dropped control ticks and no computational ticks exceeding the 20 ms budget.
- The transfer is not a full behavioral qualification. The browser completed all ten locomotion segments in two of three cases, but failed the final sitting-position tolerance in both. The third case timed out during right-side recovery. These limitations are retained in the public demonstration.

**[Launch the interactive AutoRobot v17 demo](/so101-lab/demos/autorobot-v17/index.html)**

The simulation runs entirely in your browser. Select an initial robot configuration and press Start. Back and left-side starts are recommended for observing the locomotion sequence. The right-side start illustrates an unresolved recovery problem. Chrome or another WebGL2-capable desktop browser with graphics acceleration enabled is required; the initial asset download is approximately 56 MB.

<!-- more -->

## 1. Policy hierarchy

The low-level policies are selected by a deterministic procedural Scheduler. This experiment does not yet employ an LLM or a learned task Planner.

| Policy | Origin | Purpose |
| --- | --- | --- |
| WALK_DPVC | v14 terrain-aware locomotion, exp002/seed134 | Planar front/rear velocity commands, including curves, reverse motion, strafing and pivot turns |
| KEEP_POSE | v15 DPPC-C03 B, exp008/seed193 | Controlled torso-height and pitch transitions, including standing and sitting |
| RECOVER_BACK | v16 AFR Round 3.5 | Self-righting from a back-down state |
| RECOVER_LEFT | v16 AFR Round 3.5 | Self-righting from a left-side state |
| RECOVER_RIGHT | v16 AFR Round 3.5 | Self-righting from a right-side state |
| RECOVERY_STABILIZE | v16 learned stabilizer, Round 3 | Preparation of a low supported posture before standing |

A typical episode begins with classification of the fallen orientation, followed by recovery, stabilization and standing. The walking policy then executes a prescribed sequence of ten movement segments: forward, clockwise and counter-clockwise arcs, backward motion, both lateral motions, both full in-place turns, and pivots around front and rear reference points. Finally, the posture policy requests a seated position and then a low posture.

The Scheduler switches policies using observed readiness, rather than a fixed time delay or a reset of the physical state. The same robot state persists throughout the episode. Timeout and safety conditions are retained; unsupported recovery states are not automatically assigned to an inappropriate actor.

Several iterations were necessary. Early integration exposed incompatible stabilization-to-posing conditions, incomplete paw loading during standing, and failures of in-place turning at low commanded yaw rates. The improved posing checkpoint and a tested angular-rate setting of ±0.675 rad/s for pure in-place turns allowed the final Isaac Lab reference to complete all three prescribed cases. This small panel does not establish general recovery reliability, and these command-rate comparisons were sensitive to state and contact dynamics.

## 2. Sim-to-sim transfer

Isaac Lab was used to develop the policies and qualify the initial integrated system. A second implementation transferred the robot to native MuJoCo on CPU.

The transfer required more than copying a network checkpoint. The physical model, body frames, joint order and limits, actuator model, observation history, command conventions and policy-specific output transformations had to agree with their original counterparts. The system uses a 5 ms physics timestep and four physics substeps per 20 ms control step. Motor torque is recomputed at each substep, including the original PD servo and torque-speed envelope.

The policy inputs range from 49 dimensions for walking to 137 dimensions for the stabilizer. The original observation and action contracts, including the recovery history and stabilization anchor, are retained.

Native MuJoCo reproduced one complete success out of the three frozen primary episodes. In the back-down case the robot completed the movement repertoire but timed out during final sitting; the right-side case timed out during recovery. The left-side case completed the entire sequence.

<video src="/so101-lab/assets/autorobot_v17/back_recovery_full_sequence.recoded.mp4" controls playsinline preload="metadata" width="100%"></video>

*Native MuJoCo, back-down initial configuration: sequential execution of recovery, stabilization, standing, locomotion and final seated-pose holding. The robot reaches a seated posture, although the strict final sitting-position tolerance is not satisfied. This is a recording of native simulation, not the browser demo.*

[Open the video](/so101-lab/assets/autorobot_v17/back_recovery_full_sequence.recoded.mp4) · [Video source in the repository](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v17/back_recovery_full_sequence.recoded.mp4)

## 3. Browser-native simulation

The web implementation integrates MuJoCo WebAssembly, ONNX Runtime Web and Three.js directly. The specialized six-actor Scheduler and observation/action adapters were ported to JavaScript. All six deterministic neural network actors were exported to ONNX with their weights unchanged. Browser tests against PyTorch reference fixtures passed with a maximum normalized output deviation of about 1.91 × 10⁻⁶ (tolerance 10⁻⁵).

| Component | Implementation |
| --- | --- |
| Physics | MuJoCo 4.2.0, WebAssembly |
| Policy inference | ONNX Runtime Web 1.31.1, single-thread WASM |
| Control | JavaScript Scheduler; 50 Hz |
| Physics integration | 200 Hz |
| Graphics | Three.js 0.188.0, WebGL2 |
| Deployment | Static web files, relative resource URLs |

Rendering and physics are scheduled independently. The simulation retains a fixed control interval and does not skip physics steps to maintain frame rate. The interface contains Start, Pause/Resume and Reset controls, a starting-position selector and a following camera.

The demo does not stream video, call a remote simulation service, or use a server-side inference engine. Once the files are loaded, it can execute an episode offline. In a separate 40-second right-side attempt with network access disabled after loading, the browser made zero requests and reproduced the online terminal behavior.

## 4. Performance

Measurements were obtained on an Ubuntu 22.04.5 workstation with an Intel Core i7-9700K processor and Chrome 157. Foreground rendering used Intel UHD Graphics 630 through hardware WebGL2. Neither the RTX 5080 nor the RTX 3090 was used for browser physics or inference.

| Metric | Native MuJoCo / PyTorch | Browser WASM |
| --- | ---: | ---: |
| Real-time factor, unpaced and without rendering | 7.16× | 62.90–70.83× |
| Median unpaced computational control step | 2.765 ms | 0.30 ms |
| 99th-percentile unpaced step | 3.301 ms | 0.40–0.70 ms |
| Foreground rendered frame rate | — | approximately 60 FPS |
| Foreground computational steps exceeding 20 ms | — | 0 |
| Maximum absolute simulation/wall-time drift, including offline run | — | 0.0165% |
| Dropped control ticks | — | 0 |

Real-time factor is simulated duration divided by measured wall time. Initialization is excluded from the steady-state figures. The comparison is end-to-end computational performance on one workstation, not an isolated comparison of the two physics engines or a general claim that WebAssembly is faster than native code. Inference runtimes and MuJoCo versions differ. The paced browser runs include rendering and UI overhead; their median computational tick was approximately 2.1–2.3 ms. Timer release jitter is measurable but backlog remained bounded.

The result is encouraging because the complete low-level control stack is sufficiently lightweight for interactive browser execution without a dedicated accelerator.

## 5. Behavioral qualification and limitations

The same three frozen starting configurations were used for the final Isaac Lab, native MuJoCo and browser primary panels.

| Starting configuration | Isaac Lab R1.5 | Native MuJoCo | Browser |
| --- | --- | --- | --- |
| Back-down | Success | Final SIT timeout (72.36 s) | Final SIT timeout (71.26 s) |
| Right side | Success | Recovery timeout (40.00 s) | Recovery timeout (40.00 s) |
| Left side | Success | Success (74.08 s) | Final SIT timeout (72.68 s) |
| Strict full-sequence success | 3/3 | 1/3 | 0/3 |

The back and left-side browser runs both passed recovery, learned stabilization, standing, and all ten requested walking/turning segments. They reached near-target seated configurations with four floor-foot contacts but exceeded the specified 5 cm anchor-displacement tolerance. The observed final drift was 5.883 cm and 5.081 cm respectively. The browser reports these episodes as failures rather than silently relaxing the qualification criteria. The right-side recovery failure is a separate, substantive limitation.

The native and browser versions of MuJoCo also differ (3.12.0 and 4.2.0). Normal and initial contact-force fixtures passed, but a synthetic deep wall-penetration case did not match numerically. Long contact trajectories cannot be assumed identical from successful actor parity tests alone. The observed differences are consistent with sensitivity to engine and contact dynamics, but those mechanisms have not been independently isolated.

In the frozen models, self-collisions between robot links are excluded by collision masks. The actual browser runs recorded only robot–floor contacts. Limb-to-limb collision is therefore not an explanation for these particular failures, although the question remains relevant for more physically complete models.

The author subsequently tested the interactive demonstration in an ordinary Chrome session. Initially WebGL context creation failed because graphics acceleration was disabled in the browser settings. Enabling it resolved the problem without changing the app or GPU drivers. The final sitting timeout was also observed during this manual test.

## 6. Reproduction

- [Experiment specifications, reports and reproduction commands](https://github.com/Koziev/so101-lab/tree/main/experiments/autorobot_v17)
- [Static browser implementation and exported policies](https://github.com/Koziev/so101-lab/tree/main/docs/demos/autorobot-v17)
- [Interactive demo](/so101-lab/demos/autorobot-v17/index.html)
- [Unpaced browser benchmark](/so101-lab/demos/autorobot-v17/benchmark.html)

The browser distribution contains the robot model, visual assets, six exported ONNX actors, Scheduler, physics bindings and inference runtime. Serve the distribution through a static HTTP server; no Python environment is required for browser execution itself. For the demo, use a WebGL2-capable browser with graphics acceleration enabled. In Chromium-based browsers, graphics support can be inspected at `chrome://gpu`.

The earlier training and experiment specifications document how the individual policy models were obtained. The present campaign is a transfer/engineering experiment, not a new training run.

## Conclusion

AutoRobot v17 establishes a practical proof of concept for hierarchical neural robot control and for running its entire simulated execution environment in a web browser. It does not establish robust autonomous recovery or physical-robot readiness, nor does it test an intelligent high-level Planner.

Future experiments will investigate more reliable recovery and stabilization, improved posture-completion semantics, additional skills and a task-level Planner operating above the tested Scheduler. The v17 policies, qualification criteria and measured results are preserved as the baseline for that new research.

## References

1. Koziev, I. (2026). [AutoRobot v6: Continuous Sokoban with Hierarchical Robot Control](https://koziev.github.io/so101-lab/blog/2026/12/22/autorobot-v6-continuous-sokoban-with-hierarchical-robot-control/). SO-101 Lab.
2. Koziev, I. (2026). [AutoRobot v13: Dual-Point Velocity Conditioning for Quadruped Locomotion](https://koziev.github.io/so101-lab/blog/2026/12/28/autorobot-v13-dual-point-velocity-conditioning-for-quadruped-locomotion/). SO-101 Lab.
3. Koziev, I. (2027). [AutoRobot v16: Learning to Recover from a Fall and Stabilize a Quadruped](https://koziev.github.io/so101-lab/blog/2027/01/01/autorobot-v16-fall-recovery-and-postural-stabilization/). SO-101 Lab.
4. [MuJoCo physics engine](https://github.com/google-deepmind/mujoco).
5. [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/).
6. [Three.js](https://threejs.org/).
