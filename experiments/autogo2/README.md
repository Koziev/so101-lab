# Unitree Go2 procedural crawl locomotion in PyBullet

`go2_locomotion.py` implements a fully procedural, phase-based crawl-gait
controller for the Unitree Go2 quadruped in PyBullet. It uses the original
Unitree Go2 URDF from the `unitree_ros` repository, actuates only the 12 leg
joints, and stabilizes the body with ordinary ground contact. No
reinforcement learning, pretrained policy, external force, base constraint,
tethered support or state teleportation is used.

The final gait is a statically stable lateral-sequence crawl. In the nominal
30 s evaluation it walks ≈ 4.47 m forward (≈ 0.149 m/s) while keeping lateral
deviation below 0.06 m and heading/attitude deviations below 6°, with no falls.
The controller is open-loop at the body level: it uses joint-encoder feedback
and the gait clock only. Base pose/velocity are read for evaluation, logging and
the follow camera, never for control.

## Files

| Path | Purpose |
|---|---|
| `go2_locomotion.py` | Final controller, simulation entry point, evaluation, telemetry and video recording |
| `config/go2_crawl.json` | Final gait parameters, PD gains, timestep, actuator limits, evaluation thresholds and video settings |
| `requirements.txt` | Python dependencies (`pybullet`, `numpy`) |
| `artifacts/results.json` | Per-trial final evaluation records and summary |
| `artifacts/telemetry/*.csv` | Per-physics-step telemetry for each final trial |
| `artifacts/videos/*.mp4` | Complete MP4 recordings of the final measured intervals |
| `artifacts/experiment_log.md` | Tuning history, failed attempts and measured outcomes |
| `artifacts/model_audit.json` | Read-only asset audit (missing inertials, meshes, loaded mass) |
| `go2_simulation.py` | Original supplied script, preserved unchanged |
| `dev/` | Exploratory tuning scripts kept for transparency; not used by the final controller |

## Requirements

- Python 3.10+ (tested with 3.12)
- `pybullet` and `pybullet_data`
- `numpy`
- `ffmpeg` with `libx264` for video encoding (optional if `--no-video` is used)
- The Unitree Go2 model repository:
  `https://github.com/unitreerobotics/unitree_ros`
  (expected at `/home/inkoziev/github/unitree_ros/robots` by default)

No additional system packages were installed. The URDF path and search path are
configurable in `config/go2_crawl.json` and by the CLI flags
`--urdf-search-path` and `--urdf`.

## Exact reproduction commands

Run from the directory containing `go2_locomotion.py`:

### Final evaluation: three fresh 30 s trials with video

```bash
python3 go2_locomotion.py --mode direct --trials 3 --duration 30 --settle 2 \
  --video --outdir artifacts
```

This creates `artifacts/results.json`, three telemetry CSV files and three MP4
videos. The process exits with status 0 only if every trial passes all
acceptance criteria.

### Single headless trial

```bash
python3 go2_locomotion.py --mode direct --trials 1 --duration 30 --settle 2 \
  --no-video --outdir artifacts
```

### Short smoke test

```bash
python3 go2_locomotion.py --mode direct --trials 1 --duration 5 --settle 2 \
  --no-video --outdir /tmp/go2_smoke
```

### GUI demonstration

```bash
python3 go2_locomotion.py --mode gui --trials 1 --duration 30 --settle 2 \
  --gui-realtime
```

**GUI note.** `--mode gui` is implemented and uses the same controller and
metrics. In the current headless X session, PyBullet hangs while loading the
supplied Go2 visual DAE meshes (the original `go2_simulation.py` hangs at the
same point). A simple cube URDF loads fine in the same GUI session, so this is
an asset/display limitation, not a controller failure. On a desktop with a
working OpenGL context the GUI command should run. For visual verification in
this environment, use the DIRECT-mode videos under `artifacts/videos/`.

### Command-line overrides

Useful flags: `--config`, `--mode {direct,gui}`, `--trials`, `--duration`,
`--settle`, `--video`/`--no-video`, `--video-fps`, `--width`, `--height`,
`--outdir`, `--trial-prefix`, `--gui-realtime`, `--urdf-search-path`, `--urdf`,
`--seed`, `--quiet`. Run `python3 go2_locomotion.py --help` for the full list.

## Configuration

The final parameters are in `config/go2_crawl.json`:

### Physics and robot

- Fixed timestep: `1/240 s`
- Gravity: `(0, 0, -9.81) m/s²`
- Solver: `numSolverIterations=50`, `numSubSteps=1`,
  `deterministicOverlappingPairs=1`
- PyBullet real-time simulation: disabled (`setRealTimeSimulation(0)`)
- Ground: `pybullet_data/plane.urdf`, stationary, default contact properties
- Initial base position: `[0, 0, 0.30] m`, identity orientation, zero velocity
- Initial stand pose: analytic leg IK at body height 0.30 m
- Settling: 2.0 s of bounded PD standing control before the measured interval

### Actuator limits (from the URDF)

| Joint | Effort limit (N·m) | Velocity limit (rad/s) | Joint range (rad) |
|---|---:|---:|---|
| hip | 23.7 | 30.1 | −1.0472 … 1.0472 |
| thigh (front) | 23.7 | 30.1 | −1.5708 … 3.4907 |
| thigh (rear) | 23.7 | 30.1 | −0.5236 … 4.5379 |
| calf | 45.43 | 15.70 | −2.7227 … −0.83776 |

The controller verifies these values against `getJointInfo` at startup and
refuses to run if the configuration and URDF disagree. The PD torques are
clamped to the effort limits before `TORQUE_CONTROL` is applied.

### Gait and controller

| Parameter | Value |
|---|---|
| Gait | lateral-sequence crawl (RL → FL → RR → FR) |
| Phase offsets | RL 0.0, FL 0.25, RR 0.50, FR 0.75 |
| Cycle period `T` | 0.9 s |
| Duty factor | 0.8 (one swing leg at a time; three-foot support) |
| Stride length | 0.16 m |
| Foot lift | 0.07 m |
| Gait ramp | 1.5 s from stand to full stride |
| Body height target | 0.30 m |
| Hip/thigh/calf `Kp` | 60 / 80 / 100 N·m/rad |
| Hip/thigh/calf `Kd` | 1.5 / 2.0 / 2.5 N·m·s/rad |
| Control rate | every physics step (240 Hz) |

## Controller architecture

1. **Model discovery and verification** (`Trial._build_legs_and_limits`)
   - Discovers the 12 revolute leg joints by name.
   - Verifies joint types, limits, effort and velocity against the config.
   - Reads the model mass and audits the URDF for missing inertials and meshes.

2. **Initialization and settling**
   - `resetJointState` places the 12 joints at the analytic stand pose.
   - `resetBasePositionAndOrientation`/`resetBaseVelocity` place the base at the
     documented nominal start with zero velocity.
   - These reset calls happen **only before settling** and never during the
     measured interval. Fresh simulation initialization is used for every trial.
   - The robot settles for 2 s under the same bounded PD torque controller.

3. **Gait generator** (`CrawlGait`)
   - A phase clock advances at `1/T`.
   - Each leg has a fixed phase offset. With duty 0.8 and offsets spaced by
     0.25, exactly one leg is in swing at a time, with short four-foot-support
     overlaps.
   - Stance: the foot moves linearly from `+stride/2` to `−stride/2` relative to
     the hip, producing forward body motion through ground contact.
   - Swing: the foot returns with a smooth cosine profile and a raised-cosine
     vertical lift; position and vertical velocity are continuous at lift-off
     and touch-down.
   - A 1.5 s stride ramp provides a smooth standing-to-walking transition.

4. **Leg IK** (`leg_ik`)
   - Analytic two-link IK in the sagittal plane (thigh and calf each 0.213 m).
   - Hip abduction is held at zero.
   - Targets are clamped to the measured URDF joint limits; the final runs
     required zero clamps.

5. **Actuator control** (`Trial._apply_pd_and_step`)
   - PyBullet's default joint motors are disabled with
     `VELOCITY_CONTROL(targetVelocity=0, force=0)` so explicit torque control is
     authoritative.
   - For each joint: `τ = Kp (q_des − q) − Kd q̇`, clamped to the URDF effort
     limit, applied with `TORQUE_CONTROL` at 240 Hz.
   - The controller uses only joint position/velocity feedback and the gait
     clock. It does not use base pose, base velocity, IMU, foot-contact or
     future simulator state.

6. **State estimation and feedback boundary**
   - The controller is open-loop at the body level. This is deliberately
     conservative for hardware transfer: the gait is generated in body-relative
     coordinates and the actuators track it.
   - Ground-truth base pose/velocity are read only for evaluation metrics, CSV
     telemetry and the video follow camera. They are not fed back into the
     actuator commands.

7. **Evaluation and logging**
   - Metrics are accumulated at every physics step.
   - A CSV row is written at every physics step with base pose, quaternion,
     Euler angles, base linear/angular velocity, all 12 joint targets, measured
     positions/velocities, commanded torques, per-foot contact and normal force,
     non-foot contact count, torso-contact flag and fall flag.
   - Falls are detected by sustained low base height (< 0.12 m for 0.25 s),
     sustained excessive roll/pitch (> 45° for 0.25 s), or torso/head ground
     contact.
   - Non-foot contacts with the plane are counted and the link names are
     recorded.

## Video recording

The final videos are recorded from PyBullet `getCameraImage` in DIRECT mode with
the TinyRenderer at 640×480 and 30 FPS (one frame every 8 physics steps, plus a
final frame, giving 901 frames ≈ 30.03 s). Frames are piped to `ffmpeg` and
encoded as H.264 with `yuv420p`. The recorded interval is the complete 30.0 s
measured interval (7200 physics steps); the extra frame captures the final
state. The camera follows the base position (visual only; it has no effect on
physics). The plane's built-in checker texture and purely visual red/blue
distance markers provide a world reference. The marker bodies have
`baseMass=0` and `baseCollisionShapeIndex=-1`, so they cannot affect physics.

## Evaluation protocol and acceptance criteria

The measured interval starts after the 2 s settle. The initial base position and
heading are recorded at that instant. Forward is the horizontal projection of
the robot's anatomical +x axis at that instant; lateral is perpendicular to it.
The measured interval is exactly 7200 physics steps at 240 Hz = 30.0 s.

| Metric | Required | Final single-trial result |
|---|---|---|
| Locomotion duration | ≥ 30.0 s (excluding settle) | 30.0 s |
| Net forward displacement | ≥ 3.0 m | 4.472 m |
| Mean net forward speed | ≥ 0.10 m/s | 0.149 m/s |
| Forward progress in each 5 s window | ≥ 0.10 m | 0.537, 0.783, 0.784, 0.786, 0.789, 0.794 m |
| Max lateral deviation | ≤ 0.30 m | 0.054 m |
| Max heading deviation | ≤ 15° | 5.77° |
| Max roll | ≤ 45° | 4.96° |
| Max pitch | ≤ 45° | 3.61° |
| Falls / torso contact | 0 | 0 / 0 |
| Non-foot contact steps | report | 0 |
| Actuator effort/target compliance | no violations | 0 effort saturation, 0 target clamps |
| Measured joint velocity violations | 0 | 0 |
| Max commanded torque | within limits | 15.96 N·m thigh, 24.12 N·m calf |

The final three-trial records (same nominal conditions, fresh simulation each
time) are in `artifacts/results.json`. All three passed:

| Trial | Forward (m) | Mean speed (m/s) | Max lat (m) | Max yaw (°) | Max roll/pitch (°) | Falls | Velocity violations | Video |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| trial_001 | 4.472 | 0.1491 | 0.0543 | 5.77 | 4.96 / 3.61 | 0 | 0 | `artifacts/videos/trial_001_success.mp4` |
| trial_002 | 4.472 | 0.1491 | 0.0543 | 5.77 | 4.96 / 3.61 | 0 | 0 | `artifacts/videos/trial_002_success.mp4` |
| trial_003 | 4.472 | 0.1491 | 0.0543 | 5.77 | 4.96 / 3.61 | 0 | 0 | `artifacts/videos/trial_003_success.mp4` |

The three trials are identical to six decimal places because the simulation is
deterministic with fixed initial conditions. Each trial had zero torso contacts,
zero non-foot contact steps, zero joint-velocity violations, zero target clamps
and zero effort saturation. The maximum commanded torque was 24.12 N·m (calf;
limit 45.43 N·m) and the maximum measured joint velocity was 8.79 rad/s
(thigh; limit 30.1 rad/s). See `artifacts/experiment_log.md` for the full
tuning history and the per-trial table.

## Asset audit and known issues

### Missing inertial data in the supplied URDF

Nine links have no `<inertial>` element:

```
FL_calflower, FL_calflower1, FR_calflower, FR_calflower1,
RL_calflower, RL_calflower1, RR_calflower, RR_calflower1,
front_camera
```

PyBullet assigns each a default mass of 1 kg. The loaded model mass is
**25.087 kg**, versus **16.087 kg** from the explicit inertial masses. This is
an asset defect. The URDF was preserved unmodified, so the final results
describe the model as loaded. The extra mass at the lower-leg covers and the
camera changes the COM and is a major barrier to hardware transfer. A diagnostic
run with those masses repaired fell immediately, so a mass repair would require
a different controller; it was not used in the final results.

### Meshes and GUI

All 17 visual mesh files resolve; no meshes are missing. The base mesh alone is
≈ 10 MB. In the current headless X session, loading the Go2 DAE visual meshes
hangs PyBullet's GUI (the original `go2_simulation.py` hangs identically). A
simple cube URDF loads fine. DIRECT mode loads the model and renders the videos
correctly. This is an environment/asset limitation, not a physics or controller
change.

### Contact properties

The plane and foot friction were left at their defaults (plane 1.0, foot 0.5).
No contact properties, gravity, masses, inertias, collision filtering, joint
limits or solver settings were changed to make locomotion easier. The only
non-default numerical settings are the documented fixed timestep, 50 solver
iterations, 1 substep and deterministic-overlap flag, all of which are held
fixed across trials.

## Anti-cheating compliance

- Original Go2 URDF, link geometry, joint axes, joint limits, collision
  geometry and topology are unmodified.
- Only the 12 actual leg joints are actuated.
- All propulsion and balance come from bounded actuator torques and ordinary
  contact with the stationary ground plane.
- No `applyExternalForce`, `applyExternalTorque`, base stabilization, hidden
  support, anchor, tether, moving ground or constraint assists.
- No `resetBasePositionAndOrientation`, `resetBaseVelocity` or
  `resetJointState` during the evaluated interval. These calls occur only during
  the documented pre-settle initialization. Fresh simulation initialization is
  used between trials.
- No teleportation, direct state manipulation, or future-state access.
- No gravity, mass, inertia, collision-filter, joint-limit or contact-property
  changes to assist locomotion. The loaded mass is PyBullet's default for the
  supplied URDF's missing inertials and is reported, not altered.
- Joint targets are clamped to URDF limits; torques are clamped to URDF effort
  limits. There is no unlimited motor effort or unrealistic gain. The gains are
  ordinary PD gains and the final run does not even saturate the available
  torque.
- No pretrained gait policy, RL training, motion replay or external controller.

## Hardware-transfer limitations

This work is a simulation study and is **not** evidence of safe real-world
deployment. The main barriers are:

1. **Open-loop body-level control.** There is no IMU, attitude, heading,
   velocity or contact feedback. The gait relies on the nominal flat ground and
   the tuned foot trajectories. On hardware, foot slip, terrain variation and
   actuator differences would require state feedback and gait adaptation.
2. **Asset mass error.** The loaded model is ≈ 9 kg heavier than the intended
   inertial sum because of missing URDF inertials. Hardware masses and inertias
   would differ substantially.
3. **Friction and contact model.** The gait was tuned with the default PyBullet
   foot friction (0.5) and rigid contact. Real rubber feet, compliance and
   friction variation are not modeled.
4. **No actuator dynamics model.** The PD torque controller does not model
   motor torque-speed limits, gear friction, backlash or joint damping beyond
   the measured velocity check. Joint velocity limits are monitored but not
   actively enforced by a hardware motor driver.
5. **No push recovery or terrain robustness.** Randomized initial poses,
   external pushes, slopes and uneven terrain were not part of the final
   evaluation and are not claimed.
6. **Video/state estimator substitutions.** Evaluation uses PyBullet
   ground-truth base pose. A hardware implementation would need a documented
   state estimator (e.g., leg odometry plus IMU) for the same metrics. The
   controller itself does not use that state.

## Experiment log

See `artifacts/experiment_log.md` for the full tuning history, including the
rejected trot attempts, the default-motor lock diagnosis, the crawl-gait
parameter sweep, the asset-mass diagnostic, and the final three-trial results.
