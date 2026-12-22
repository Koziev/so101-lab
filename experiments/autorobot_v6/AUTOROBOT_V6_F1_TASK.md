# AutoRobot v6 — F1: Single-Crate Straight-Line Pushing

## 1. Objective

Conduct an initial feasibility experiment for AutoRobot v6, a hierarchical robotic control system intended to solve a physical 3D Sokoban task.

Determine whether the frozen Unitree Go2 locomotion policy obtained in AutoRobot v5.2 exp006 can push a freely movable crate along a straight trajectory.

This experiment must establish physical manipulation feasibility before developing a Sokoban solver, training dataset generator or learned Navigation Policy.

Do not conduct additional reinforcement learning or supervised model training.

## 2. Workspace

Create and use the new workspace:

`~/polygon/autorobot_v6/`

The existing workspace:

`~/polygon/autorobot_v5_2/`

must remain unchanged.

Inspect and reuse the relevant existing simulation, policy inference, evaluation and video-recording components.

Import the selected exp006 checkpoint and its effective configuration with verified provenance.

Do not assume that the last training checkpoint is the selected checkpoint. Exp006 selected an earlier checkpoint obtained at approximately iteration 500. Verify its exact identity against the existing reports and checkpoint metadata.

Create `COMPONENT_PROVENANCE.md` documenting the origin, version and SHA-256 hashes of imported components.

## 3. Software and hardware

Use the existing working software environment:

- Conda environment: `env_isaaclab`.
- Isaac Lab.
- Newton MJWarp physics backend.
- Existing RSL-RL policy inference implementation.
- Existing Unitree Go2 asset and actuator configuration.
- RTX 5080 exclusively for simulation and rendering.

Verify the physical GPU identity rather than assuming a particular CUDA device index.

Do not install, remove or upgrade software.

Do not modify system configuration, existing Conda environments or previous experimental workspaces.

Preserve the existing remote OpenCode configuration, proxy settings and credentials. Do not expose credentials in logs.

Do not use additional paid LLM services or the Visual Critic.

## 4. Simulation environment

Implement a minimal environment derived from AutoRobot v5.2.

The environment must contain:

- A flat 20 × 20 m arena.
- Visible one-meter grid markings.
- Enclosing walls.
- One freely movable rigid-body crate.
- One clearly visible blue parking cell.
- One Unitree Go2 robot.

Do not introduce stationary obstacles during F1.

The crate should have a wooden appearance, visually distinct from the walls and floor.

Initial crate dimensions:

- Length: 0.5 m.
- Width: 0.5 m.
- Height: 0.4 m.

The crate must have physically meaningful mass, inertia, friction and collision geometry.

It must not be fixed to the floor.

The parking spot must be a visual floor marking, not an elevated physical obstacle.

Preserve the existing robot physics, actuator properties, locomotion control frequency, observation ordering, action scaling and policy inference behavior.

Do not modify robot collision geometry or artificially increase actuator strength to facilitate pushing.

Document any unavoidable simulator integration changes.

## 5. Initial configuration

Place the crate sufficiently far from the arena walls.

Place the parking cell three meters ahead of the initial crate center along the positive world X axis.

Initially align the robot, crate and target along this axis.

Place the robot behind the crate with approximately 0.3–0.5 m clearance between the robot's forward collision geometry and the crate.

The robot must begin without physical contact with the crate.

The crate must initially be stationary.

Use the existing exp006 policy's supported velocity-command interface.

Verify the supported command range and coordinate conventions before execution.

## 6. Frozen locomotion policy

Use the selected exp006 policy without modification.

The policy must receive its original proprioceptive observations and the commanded body-frame velocity vector.

The policy must generate all twelve joint actions.

Do not directly control individual joints to assist crate manipulation.

Do not apply external forces to the robot or crate.

Do not teleport either object during an episode.

Do not modify the policy weights, observation normalization or actuator parameters.

## 7. Experimental procedure

### 7.1 Infrastructure smoke test

Before introducing physical crate contact:

1. Verify that exp006 loads successfully.
2. Run an unobstructed straight-line locomotion episode.
3. Confirm that the robot demonstrates normal locomotion.
4. Verify crate collision geometry and rigid-body dynamics.
5. Verify synchronized telemetry and video recording.
6. Confirm that crate contact does not trigger an unintended termination inherited from obstacle-avoidance evaluation.

Distinguish intentional robot-crate contact from prohibited wall contact.

Any required change to episode termination logic must be documented. Do not change the locomotion policy itself.

### 7.2 Open-loop pushing baseline

Initially use a constant forward velocity command:

- Forward velocity: 0.5 m/s.
- Lateral velocity: 0.
- Angular velocity: 0.

If the proposed command lies outside the verified exp006 operating range, select an appropriate supported value and document the reason.

Allow the robot to approach the crate, establish contact and attempt to push it.

Use a maximum episode duration of 20 simulated seconds.

Terminate the active pushing command when the crate reaches the intended target region, or when a failure condition occurs.

After stopping, observe whether the crate remains stationary.

The purpose of this baseline is to establish whether useful pushing emerges from the existing locomotion policy without specialized feedback control.

### 7.3 Crate mass and friction search

Evaluate the following initial parameter grid:

| Mass, kg | Dynamic friction coefficients |
|---|---|
| 0.5 | 0.2, 0.4, 0.6 |
| 1.0 | 0.2, 0.4, 0.6 |
| 2.0 | 0.2, 0.4, 0.6 |

Use physically consistent static friction coefficients.

Inspect the simulator's material-combination rules and record the effective crate-floor friction properties.

Keep robot-floor friction and other robot physics unchanged.

Conduct one initial screening episode for each of the nine configurations.

Use identical initial conditions for the screening comparison.

If all configurations fail, diagnose the failure before conducting further experiments.

A small additional search over physically reasonable crate height, mass or supported forward velocity is permitted if justified by the observed failure mechanism.

Do not make the crate effectively massless, disable physical collisions or eliminate friction merely to obtain a successful result.

### 7.4 Closed-loop straight-line pushing

If the open-loop baseline demonstrates meaningful crate displacement but insufficient directional accuracy, implement a minimal feedback controller.

The controller may access privileged simulator state:

- Robot position and orientation.
- Crate position and orientation.
- Crate linear and angular velocity.
- Target coordinates.
- Contact state.

The controller may adjust the velocity command to:

- Correct robot heading.
- Reduce lateral drift.
- Maintain a useful pushing direction.
- Slow down near the target.
- Stop after successful placement.

The controller must not directly manipulate robot joints or crate dynamics.

Keep all commanded velocities within the verified exp006 operating envelope.

Do not implement general-purpose path planning, obstacle avoidance or multi-crate manipulation.

### 7.5 Replication

Select up to three promising crate configurations using the screening results.

Evaluate each selected configuration on five new deterministic initial-condition seeds.

Introduce small, documented variations in initial robot position, heading and crate orientation.

The task must remain a straight-line pushing task.

Freeze these replication scenarios before evaluating them.

Report all episodes, including failures.

## 8. Success criteria

Distinguish three levels of success.

### Level A — Physical pushing feasibility

The robot establishes contact and produces at least one meter of forward crate displacement without falling or climbing onto the crate.

### Level B — Controlled straight-line pushing

The robot pushes the crate approximately three meters while:

- Remaining upright.
- Avoiding wall contact.
- Maintaining useful forward progress.
- Avoiding excessive lateral crate displacement.
- Avoiding crate tipping.

Use 0.25 m as the provisional maximum lateral deviation of the crate center from the intended straight-line trajectory.

### Level C — Successful parking

The crate's entire horizontal footprint is contained within the designated one-meter parking cell.

The crate remains within that cell and approximately stationary for at least two seconds after the pushing command has stopped.

The robot must remain upright.

Use explicit numerical linear and angular settling thresholds and freeze them before the screening experiments.

Evaluate parking using actual crate geometry and orientation, not rounded grid coordinates.

Report the success rate separately for each level.

The recommended criterion for proceeding to F2 is at least four successful Level B episodes out of five replication episodes for one physically reasonable crate configuration.

Level C success is desirable but is not mandatory for establishing basic pushing feasibility.

## 9. Required telemetry

Record synchronized telemetry at the existing locomotion control frequency, or another justified frequency sufficient for contact and motion analysis.

Collect:

- Simulation timestamp.
- Commanded velocity vector.
- Actual robot position and orientation.
- Actual robot linear and angular velocity.
- Crate position and orientation.
- Crate linear and angular velocity.
- Forward crate displacement.
- Lateral crate displacement.
- Robot-crate contact state.
- Contact forces, where supported.
- Wall contact events.
- Robot falls.
- Crate tipping events.
- Per-foot ground-contact fractions.
- Joint velocities and actuator efforts.
- Mechanical work.
- Time to establish contact.
- Time to reach the target.
- Termination reason.

Distinguish unavailable measurements from measured zero values.

In particular, verify that the Newton backend exposes the required robot-crate contact information before making claims about contact forces.

## 10. Video recording

Record a video for every screening configuration.

For the replication experiments, record at least one predeclared representative episode per selected configuration.

Record both successful and unsuccessful behavior.

Use a fixed, elevated side-oblique camera that clearly shows:

- The robot's legs and body.
- The crate.
- The contact interaction.
- The intended pushing trajectory.
- The parking spot.

Prefer a fixed camera over a chase camera so that actual crate and robot displacement can be judged against the stationary background.

Recommended recording parameters:

- Resolution: 1280 × 720.
- Frame rate: 30 FPS.
- Encoding: H.264.
- Duration: up to 20 seconds, with failure aftermath or settling behavior where applicable.

Record frames chronologically within the simulation service.

Do not reconstruct videos from unrelated or out-of-sequence frames.

Verify video decoding, duration, frame count and checkpoint provenance.

For at least one successful configuration, additionally record a close side view of the physical pushing interaction.

## 11. Resource limits

No training GPU budget is authorized because this is an inference-only experiment.

Use a provisional maximum of one cumulative GPU-hour for simulation, evaluation and video recording.

Stop before exceeding this limit.

Before starting, estimate required storage and verify sufficient available disk space.

Monitor GPU temperature, utilization and memory consumption.

Do not modify GPU power limits or cooling configuration.

If persistent overheating or another hardware problem occurs, terminate the affected process and report the issue.

## 12. Required artifacts

Use the following directory structure:

```text
autorobot_v6/
├── src/
├── scripts/
├── configs/
├── imported/
│   └── exp006/
├── output/
│   └── F1/
│       ├── smoke/
│       ├── screening/
│       ├── replication/
│       ├── videos/
│       ├── results.csv
│       ├── results.json
│       └── REPORT.md
├── COMPONENT_PROVENANCE.md
├── README.md
├── PROGRESS.md
├── EXPERIMENT_LOG.md
└── state.json
```

Each experimental configuration must have its effective configuration, telemetry, outcome and checkpoint provenance saved.

Produce plots showing:

- Robot and crate trajectories in the horizontal plane.
- Crate forward displacement versus time.
- Crate lateral deviation versus time.
- Robot and crate velocity versus time.
- Contact force versus time, if available.
- Per-foot ground-contact fractions.

Maintain regular console progress updates.

Maintain persistent operational state using atomic writes so that interrupted work can resume without repeating completed episodes.

## 13. Final report

Create `output/F1/REPORT.md`.

The report must answer:

1. Can exp006 physically push a movable crate?
2. Which mass and friction configurations are feasible?
3. Can the robot sustain pushing over three meters?
4. Does pushing destabilize the previously successful gait?
5. Does the crate exhibit significant rotation or lateral drift?
6. Is open-loop control sufficient?
7. Does minimal feedback improve the result?
8. Can the crate be parked entirely inside the target cell?
9. How reproducible are the results?
10. Which physical parameters should be used in the next milestone?
11. What are the remaining technical limitations?
12. How much GPU time and storage were consumed?

Include a comparison table covering every tested configuration.

Explicitly distinguish successful physical pushing from successful controlled placement.

A negative result is acceptable.

If exp006 cannot push physically reasonable crates reliably, document the failure mechanism and propose possible next steps without implementing them.

## 14. Scope and completion

This task is limited to F1.

Do not implement:

- A complete Sokoban solver.
- Multiple-crate manipulation.
- Obstacle-aware pushing trajectories.
- A Navigation Policy.
- SFT dataset generation.
- Qwen fine-tuning.
- Reinforcement learning.
- Additional Visual Critic experiments.

After completing the experiments and producing the report, stop and await human review.

Proceed autonomously within the specified scope. Request human intervention only if an infrastructure blocker or violation of the authorized constraints prevents further progress.

