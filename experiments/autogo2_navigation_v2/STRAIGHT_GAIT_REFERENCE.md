# Task specification: Procedural locomotion of Unitree Go2 in PyBullet

**Agent:** OpenCode with Qwen4-35B-A3B  
**Task type:** Autonomous implementation, experimentation, and validation

## 1. Objective

Develop and experimentally validate a procedural Python locomotion controller for a Unitree Go2 quadruped in PyBullet. The robot must walk or trot straight forward continuously for at least 30 seconds of simulated time without falling, using only its actuated joints for locomotion and balance.

The controller should be designed for eventual transfer to physical hardware. This is an experiment in agent-generated procedural control, not reinforcement learning, policy training, or deployment of an existing pretrained locomotion policy. The agent must implement, execute, debug, and evaluate the controller, rather than merely propose an algorithm.

## 2. Starting point and environment

Use `go2_simulation.py` in the current working directory as the starting point. Inspect it and the actual URDF before implementing the controller.

The supplied script:

- Connects to PyBullet in GUI mode and loads `plane.urdf`.
- Uses gravity `(0, 0, -9.81)` and loads the robot at `[0, 0, 0.45]`.
- Uses `/home/inkoziev/github/unitree_ros/robots` as the repository search path and `go2_description/urdf/go2_description.urdf` as the robot URDF path.
- Enumerates joints and reads revolute-joint limits, damping, friction, maximum effort and velocity.
- Configures a third-person camera and steps the simulation with a nominal 240 Hz wall-clock delay, but does not yet implement locomotion.

Official model repository: https://github.com/unitreerobotics/unitree_ros

Preserve the original script and URDF. Create a separate executable controller, preferably `go2_locomotion.py`. Reuse the initialization logic where appropriate. Make the URDF path configurable if necessary. Verify mesh resolution and report any asset problems rather than replacing the robot with a simplified model.

Explicitly configure a fixed simulation timestep (recommended: 1/240 s), disable real-time stepping, and use simulation step counts rather than wall-clock time for gait timing and evaluation. Support GUI operation and preferably DIRECT mode for automated trials. If additional software or system packages are required, ask the user before installing them.

## 3. Mandatory physical constraints (anti-cheating rules)

- Use the original Go2 URDF, unmodified link geometry, joint axes, joint limits, collision geometry, masses, inertias and physical topology. The robot must have a free-floating base.
- Use only the robot's actual actuated leg joints (expected 12; verify names, types and mapping). All propulsion and active balance must arise from actuator torques and ordinary physical contact with the ground.
- Do not use `applyExternalForce`, `applyExternalTorque`, artificial base stabilization, hidden supports, anchors, constraints, tethers, moving ground, or other mechanisms that assist locomotion.
- Do not use `resetBasePositionAndOrientation`, `resetBaseVelocity`, `resetJointState`, teleportation, or direct state manipulation during an evaluated run. Joint initialization is permitted only before settling and must be documented. Fresh simulation initialization between independent trials is permitted.
- Do not change gravity, masses, inertias, collision filtering, joint limits, or contact properties to make locomotion artificially easier. Use an ordinary stationary flat ground plane. Document physics settings and any non-default numerical solver parameters; keep them fixed across evaluation trials.
- Joint position or velocity control is permitted only as a physically bounded actuator command implemented through PyBullet motor dynamics. Explicit torque control with a bounded PD controller is also permitted. Never use unlimited motor effort, unrealistic gains, or bypass joint limits. Disable default motors when necessary for explicit torque control.
- Verify actuator effort and speed limits from the URDF and, if missing or unreliable, consult available official Go2 specifications. Document the chosen bounds and their provenance. Do not silently invent hardware ratings. Monitor actual joint velocities and applied torques; commanded velocity limits alone do not guarantee physical compliance.
- No pretrained gait policies, RL training, motion replay from an existing controller, or external controller that solves the task on behalf of the agent. Standard mathematical and robotics techniques, numerical optimization of procedural parameters, and ordinary Python libraries are allowed.

## 4. Controller design

Choose a suitable procedural gait. A conservative walking gait or diagonal trot is acceptable; gait choice is left to the agent. Prefer stability and reproducibility over maximum speed.

Suggested architecture (not mandatory):

1. Discover the joint mapping and verify front/rear and left/right leg conventions, signs, coordinate frames and joint limits.
2. Establish a physically plausible standing configuration and allow the robot to settle under gravity. Implement a smooth transition from standing to locomotion.
3. Implement a phase-based gait generator with explicit stance and swing phases, configurable cycle period, duty factor, stride length and foot clearance.
4. Generate smooth foot trajectories in body-relative coordinates and convert them to joint targets using leg inverse kinematics, or implement an equivalent procedural joint-space gait. Verify reachable workspace and avoid discontinuities and self-collisions.
5. Track targets with bounded joint-level control. If necessary, implement feedback for body roll, pitch, angular velocity, heading and foot contact to improve stability and straightness.
6. Ramp gait parameters smoothly at startup. Keep the robot moving forward for the full evaluation interval.

Separate gait generation, state estimation, actuator control, simulation integration and evaluation. Make gait parameters and controller gains explicit and configurable. Avoid scattering hard-coded joint indices through the implementation.

For hardware transfer, the policy should consume only quantities realistically obtainable from joint encoders, an IMU, foot-contact sensing and, if needed, a documented odometry/state estimator. PyBullet ground-truth base pose or velocity may be used for evaluation; if used for feedback, identify it explicitly as an idealized sensor/estimator substitute and explain the hardware equivalent. Do not use future simulator states or privileged contact information unavailable to a plausible hardware implementation.

## 5. Experimental workflow

Work autonomously within the available environment. Inspect the assets, implement the controller, run short smoke tests, diagnose failures, and iterate on the gait and gains. Start with standing stability, then short forward locomotion trials, and finally full-duration trials. Use quantitative logs rather than relying solely on visual impressions.

Keep a concise experiment log containing trial identifiers, parameter changes, observed failures and measured outcomes. Do not claim success based on an unexecuted script or a short successful segment. Preserve failed trial summaries. Do not alter the acceptance criteria after observing results.

## 6. Evaluation protocol and acceptance criteria

Use the unchanged robot on a level stationary plane, without obstacles or external disturbances. Establish a stable standing pose before the measured interval. Log the initial base position and heading at the beginning of the 30-second locomotion interval. Define forward as the horizontal projection of the robot's verified anatomical forward axis at that moment, and lateral as the perpendicular horizontal direction.

The following quantitative thresholds are proposed operational definitions of straight, sustained locomotion for this task; they are not manufacturer specifications.

| Metric | Required result |
|---|---|
| Locomotion duration | At least 30.0 s of simulated time, excluding initial settling |
| Net forward displacement | At least 3.0 m (mean net forward speed >= 0.10 m/s) |
| Forward progress | At least 0.10 m net forward progress in each consecutive 5 s window |
| Maximum absolute lateral deviation from initial forward line | <= 0.30 m |
| Maximum absolute heading deviation from initial heading | <= 15 degrees |
| Maximum absolute body roll and pitch | <= 45 degrees each |
| Falls | Zero; no overturning, sustained collapse, or ground contact by the torso |
| Actuator compliance | No commanded effort or joint target outside documented limits; report measured velocity and effort violations |
| Physical integrity | All anti-cheating constraints satisfied |

Use continuous or per-physics-step monitoring for fall detection, orientation, contacts and actuator violations. Identify torso collision links from the URDF. Log base height and flag sustained collapse using a documented threshold appropriate to the measured standing height; do not rely solely on orientation to detect falls. Report unintended non-foot contacts and any measured actuator-limit violations; a run with genuine actuator-limit violations is not hardware-transferable and must not be reported as a fully compliant success.

At 240 Hz, the measured interval consists of 7,200 physics steps. Use actual simulated time if a different fixed timestep is chosen. Do not count settling time, paused time or video playback duration toward the required interval.

After tuning, freeze the controller configuration and perform at least three independent full-duration runs from fresh simulation initialization with the same documented nominal starting conditions. All three should pass the criteria for a reproducible success claim. If they do not, report the actual pass count and failure reasons. Robustness under randomized initial poses or terrain is optional and must be reported separately from the nominal test.

## 7. Video recording (mandatory)

Record at least one complete final evaluation run as an `.mp4` file. Prefer recording all final trials. The recording must show the actual simulated robot from a third-person perspective, including the complete uninterrupted 30-second measured interval. A camera following the robot is recommended so that it remains visible throughout the trajectory; camera movement must not affect physics.

Capture frames directly from PyBullet (for example, `getCameraImage`) at a fixed simulation-time cadence, recommended 30 FPS, and encode in chronological order. At 240 Hz this corresponds to one frame every eight simulation steps. Use a standard MP4-compatible codec, preferably H.264 with yuv420p if available. A 30-second interval should yield approximately 900 frames at 30 FPS. Do not accelerate, splice, reorder, omit failed segments, or generate a video from a different run than the associated metrics. Verify that the output file is playable and that its duration matches the recorded simulated interval.

Save videos under `artifacts/videos/`, with a trial identifier and success/failure label, e.g. `trial_003_success.mp4`. Include the trial identifier in the associated metrics and logs. A static world reference or visible ground grid is useful for judging forward motion; any overlay must be purely visual.

## 8. Required deliverables

- `go2_locomotion.py`: executable procedural controller and simulation entry point (additional modules are allowed).
- A configuration file or clearly documented command-line options containing the final gait parameters, control gains, timestep and actuator limits.
- `README.md`: dependencies, exact commands for GUI demonstration, headless evaluation if supported, and video recording; controller architecture, assumptions and hardware-transfer limitations.
- `artifacts/results.json`: final evaluation results, one record per trial, with configuration identifier, duration, displacement, mean speed, maximum lateral/heading deviations, maximum roll/pitch, fall/contact events, actuator violations, pass/fail and video path.
- `artifacts/telemetry/`: timestamped CSV or equivalent machine-readable telemetry for each final trial, including base pose, joint targets, measured joint positions/velocities, applied torques and relevant contact information.
- `artifacts/videos/`: at least one complete final evaluation MP4.
- `artifacts/experiment_log.md`: concise history of tuning attempts and failures.

Keep the original `go2_simulation.py` and model assets intact. Ensure the final implementation can be rerun without manual code edits. Provide exact reproduction commands using the actual implemented CLI, not hypothetical flags.

## 9. Completion report

Report the chosen gait, controller architecture, final parameters, files created, exact reproduction commands, and a table of results for every final trial. Explicitly state whether all acceptance criteria were met and confirm compliance with the anti-cheating rules. Identify any simulator-specific assumptions and remaining barriers to hardware transfer. Do not claim that successful simulation demonstrates safe real-world deployment; physical deployment is outside this task.

If the task cannot be completed, preserve the best working implementation, telemetry, available videos and a precise explanation of the blocker. Never fabricate results or silently relax the requirements.
