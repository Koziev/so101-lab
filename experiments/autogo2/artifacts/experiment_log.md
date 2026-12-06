# Experiment log — Unitree Go2 procedural crawl locomotion

This log records the implementation and tuning work for `go2_locomotion.py`.
Failed attempts are preserved rather than removed. All numbers below are from
PyBullet simulations with the supplied Go2 URDF (unmodified).

## Environment and model

- Python 3.12, PyBullet build 2026-10-10, NumPy 2.2.6.
- `ffmpeg` 7.1.1 with `libx264` for MP4 encoding.
- URDF: `/home/inkoziev/github/unitree_ros/robots/go2_description/urdf/go2_description.urdf`
- Search path: `/home/inkoziev/github/unitree_ros/robots`
- Original `go2_simulation.py` preserved unchanged.
- Fixed physics timestep `1/240 s`; gravity `(0, 0, -9.81)`; solver
  `numSolverIterations=50`, `numSubSteps=1`, `deterministicOverlappingPairs=1`;
  PyBullet real-time simulation disabled.

### Asset audit (important)

The supplied URDF has 42 links, 41 joints and 12 revolute joints. 17 visual
meshes were found and all mesh files resolve. However, **nine links have no
`<inertial>` element**:

```
FL_calflower, FL_calflower1, FR_calflower, FR_calflower1,
RL_calflower, RL_calflower1, RR_calflower, RR_calflower1,
front_camera
```

PyBullet assigns each such link its default mass of 1 kg. The loaded model
therefore has a total mass of **25.087 kg**, while the sum of the explicit
inertial masses in the URDF is **16.087 kg**. This is an asset defect, not a
controller choice. The URDF was not edited; the final runs use the model as
loaded. The extra mass at the lower-leg covers and the camera changes the COM
relative to the intended robot and is a significant barrier to hardware
transfer. The per-run audit is written to `artifacts/model_audit.json`.

Other contact facts from the unmodified model: the ground plane has lateral
friction 1.0; the foot links have lateral friction 0.5. These defaults were
not changed.

## Phase 1 — standing stability

The nominal stand pose was obtained from analytic 2-link leg IK with body height
0.30 m and foot radius 0.022 m, giving thigh ≈ 0.8598 rad and calf ≈ −1.7196 rad
for every leg (hip roll 0). The robot was initialized in this pose and settled
for 2 s under bounded PD torque control.

Observed: base COM height ≈ 0.283 m after settling, with a small residual
drift (≈ −0.007 m over 8 s) and pitch < 0.5°. Standing is stable.

## Phase 2 — default motor lock (major debugging finding)

The first torque-control attempts appeared to apply large torques
(`getJointState` reported saturated commands) but the joints did not move, even
with the robot suspended in the air. A free-joint test showed that PyBullet's
default velocity motors were holding the joints at zero velocity with the URDF
effort limits. The fix was to explicitly disable the default motors for every
revolute joint before using `TORQUE_CONTROL`:

```python
p.setJointMotorControl2(body, joint, p.VELOCITY_CONTROL,
                        targetVelocity=0.0, force=0.0)
```

After this change, the same PD commands moved the legs and tracked the IK
targets. This is the documented "disable default motors" step required for
explicit torque control.

## Phase 3 — diagonal trot attempts (rejected)

Initial gait choice: diagonal trot, cycle 0.5 s, duty 0.6, stride 0.06 m,
foot lift 0.05 m, gains initially hip/thigh/calf = 60/80/100 Nm/rad with
damping 1.5/2.0/2.5 Nm·s/rad.

Results before and after the motor fix:

- Before the motor fix: no body motion; feet appeared glued to the ground.
- After the motor fix: body moved **backward** by ≈ 0.43 m in 8 s, lateral
  drift ≈ 0.30 m, yaw ≈ 13°. Swing feet often remained in contact and dragged.
- Gain sweep (8 s, no heading feedback): (60,80,100), (150,250,350),
  (300,500,700), (500,800,1100), (800,1200,1600), (1200,1800,2400).
  The best case moved ≈ 0.27 m forward but yawed ≈ 22°; most cases moved
  backward or yawed heavily. The gait was not acceptable.

Diagnosis: effective foot friction is low (μ ≈ 0.5), the lower-leg collision
covers carry the phantom 1 kg masses, and a trot has only two support feet.
The stance feet slipped and the swing feet dragged; open-loop trot was
abandoned.

### Repaired-mass diagnostic (not used in final results)

As a diagnostic, the eight calflower links were temporarily set to 0.001 kg
(`p.changeDynamics`) to approximate the intended mass. The robot then fell
immediately in a trot/stand test (roll reached 180°). This confirmed that the
phantom mass had been acting as a stabilizing pendulum and that a proper
mass-repaired controller would need a different attitude-control design. This
change was **not** used in the final controller or final trials.

## Phase 4 — lateral-sequence crawl gait

A statically stable crawl was adopted: one leg swings at a time while three
legs support the body. Phase offsets: RL 0.0, FL 0.25, RR 0.5, FR 0.75
(lateral sequence: left-hind, left-front, right-hind, right-front). Duty 0.8,
foot lift 0.06–0.07 m, low PD gains (60/80/100).

Initial 10 s result with T = 1.2 s, stride 0.12 m, lift 0.06 m:
0.506 m forward, max lateral 0.047 m, max yaw 8.8°, max roll 5.4°,
max pitch 4.7°. Higher gains (150/250/350 and 300/500/700) were slower or
unstable; the low-gain crawl was selected.

### Crawl parameter sweep (10 s, gains 60/80/100)

| T (s) | duty | stride (m) | lift (m) | forward (m) | max lat (m) | max yaw (°) | max roll (°) | max pitch (°) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 0.80 | 0.12 | 0.07 | 0.669 | 0.032 | 6.65 | 4.72 | 3.99 |
| 1.0 | 0.80 | 0.16 | 0.07 | 1.251 | 0.095 | 7.61 | 4.78 | 4.02 |
| **0.9** | **0.80** | **0.16** | **0.07** | **1.321** | **0.033** | **5.77** | **4.96** | **3.61** |
| 1.2 | 0.80 | 0.16 | 0.07 | 1.074 | 0.088 | 10.18 | 5.80 | 5.17 |
| 1.0 | 0.75 | 0.15 | 0.07 | 1.158 | 0.058 | 5.80 | 5.99 | 4.57 |
| 1.1 | 0.85 | 0.18 | 0.07 | 1.328 | 0.103 | 8.74 | 4.08 | 3.83 |
| 1.0 | 0.85 | 0.18 | 0.07 | 1.375 | 0.087 | 8.37 | 4.11 | 3.55 |
| 1.2 | 0.85 | 0.20 | 0.07 | 1.543 | 0.155 | 9.95 | 4.50 | 4.36 |

Selected configuration: **T = 0.9 s, duty = 0.8, stride = 0.16 m, lift =
0.07 m, ramp = 1.5 s, gains 60/80/100, damping 1.5/2.0/2.5**. It gave the
best balance of forward speed and low lateral/yaw deviation in the sweep.

## Phase 5 — full 30 s single trial

The selected configuration was run for 30 s after a 2 s settle, with no
body-state feedback. Results:

- Net forward displacement: **4.472 m** (mean 0.149 m/s)
- Max lateral deviation: **0.054 m**
- Max heading deviation: **5.77°**
- Max roll / pitch: **4.96° / 3.61°**
- Min base height: **0.268 m**
- Falls / torso contacts: **0 / 0**
- Non-foot contact steps: **0**
- Measured joint-velocity limit violations: **0**
- Joint target clamps: **0**
- Effort saturation joint-steps: **0**
- Max commanded torques: 15.96 Nm (thigh), 24.12 Nm (calf), well below the
  URDF limits of 23.7 Nm and 45.43 Nm.

## Phase 6 — final three-trial validation

Final command:

```bash
python3 go2_locomotion.py --mode direct --trials 3 --duration 30 --settle 2 \
  --video --outdir artifacts
```

The final three fresh-simulation trials are recorded in
`artifacts/results.json`; the table below is filled from that file.

| Trial | Forward (m) | Mean speed (m/s) | Max lat (m) | Max yaw (°) | Max roll/pitch (°) | Falls | Velocity violations | Video | Pass |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| trial_001 | 4.472 | 0.1491 | 0.0543 | 5.77 | 4.96 / 3.61 | 0 | 0 | `artifacts/videos/trial_001_success.mp4` | yes |
| trial_002 | 4.472 | 0.1491 | 0.0543 | 5.77 | 4.96 / 3.61 | 0 | 0 | `artifacts/videos/trial_002_success.mp4` | yes |
| trial_003 | 4.472 | 0.1491 | 0.0543 | 5.77 | 4.96 / 3.61 | 0 | 0 | `artifacts/videos/trial_003_success.mp4` | yes |

The three fresh-simulation trials produced identical metrics to six decimal
places, which is expected for a deterministic fixed-step simulation with fixed
nominal initial conditions. Each trial had 0 torso contacts, 0 non-foot contact
steps, 0 joint-velocity limit violations, 0 joint-target clamps and 0
effort-saturation joint-steps. The maximum commanded torque was 24.12 Nm
(calf; limit 45.43 Nm) and the maximum measured joint velocity was 8.79 rad/s
(thigh; limit 30.1 rad/s). Each video is H.264/yuv420p, 640×480, 30 FPS,
901 frames (≈ 30.03 s), recorded from the actual simulated run.

## GUI-mode observation

`--mode gui` is implemented, but in the current headless X session the supplied
Go2 visual DAE meshes cause PyBullet to hang during `loadURDF` (the supplied
original `go2_simulation.py` hangs at the same point). A simple cube URDF loads
and renders correctly in GUI, so the issue is specific to the large Go2 DAE
assets / this display's OpenGL environment. DIRECT mode works and is used for
all final evaluation and video recording. See README.md for details.

## Remaining limitations

- The controller is open-loop at the body level: it uses only joint encoders
  and the gait clock. It has no IMU, attitude, heading, velocity or contact
  feedback. The base pose/velocity are used for evaluation, logging and the
  follow camera only.
- The loaded model contains ≈ 9 kg of phantom mass because of missing inertial
  data. The final results therefore describe the supplied URDF as loaded, not
  the intended 15–16 kg Go2.
- The gait was tuned on a flat, stationary plane with default contact
  properties. No terrain randomization, pushes, payload changes or friction
  variation were tested.
- No hardware validation was performed. Successful simulation is not evidence
  of safe real-world deployment.
