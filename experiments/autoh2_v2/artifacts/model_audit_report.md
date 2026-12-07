# Unitree H2 model audit (M0)

Generated: 2026-12-06T14:27:59.185900+00:00  
Protocol: `autoh2_v2-stage1-r2` (frozen)  
Agent model: DeepSeek V4.1 Flash 1017 (`deepseek/deepseek-flash`)

## 1. Asset

- URDF: `/media/inkoziev/polygon/github/unitree_ros/robots/h2_description/H2.urdf`
- Source: https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description
- Local Unitree repo revision: `de7f712acbe0b9dde77ca4e1c35183396c2a9b82` (2026-11-30T15:09:01+08:00)
- SHA-256: `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571`
- Matches protocol hash: `True`
- Links: **37**; joints: **36**; actuated revolute joints: **31**
- Missing mesh files: **0**

## 2. Mass audit

- URDF explicit/inertial sum: **75.5874563 kg**
- PyBullet loaded mass: **78.5874563 kg**
- Implicit mass: **3.0000000 kg**
- URDF links without inertial elements: `camera, imu_in_torso, imu_in_pelvis`

| Link | Loaded kg | URDF kg | Difference kg | URDF inertial? |
|---|---:|---:|---:|:---:|
| `camera` | 1.000000 | 0.000000 | +1.000000 | False |
| `imu_in_pelvis` | 1.000000 | 0.000000 | +1.000000 | False |
| `imu_in_torso` | 1.000000 | 0.000000 | +1.000000 | False |

**The nominal model is not repaired. All nominal results include the +3.0 kg implicit mass.**

## 3. Joint audit

- All limits match URDF: **True**
- All efforts match URDF: **True**
- All velocities match URDF: **True**
- All axes/signs verified numerically: **True** (perturbation eps = 0.1 rad)

| Joint | Parent → child | URDF axis | Limits (rad) | Effort (N·m) | Velocity (rad/s) | Axis dot |
|---|---|---|---:|---:|---:|---:|
| `left_hip_pitch_joint` | `pelvis` → `left_hip_pitch_link` | (0, 1, 0) | [-2.4526, 2.7754] | 360.00 | 20.00 | 0.99984 |
| `left_hip_roll_joint` | `left_hip_pitch_link` → `left_hip_roll_link` | (1, 0, 0) | [-0.4674, 2.1689] | 360.00 | 20.00 | 1.00000 |
| `left_hip_yaw_joint` | `left_hip_roll_link` → `left_hip_yaw_link` | (0, 0, 1) | [-2.8270, 2.8270] | 360.00 | 20.00 | 1.00000 |
| `left_knee_joint` | `left_hip_yaw_link` → `left_knee_link` | (0, 1, 0) | [-0.0872, 2.5303] | 360.00 | 20.00 | 1.00000 |
| `left_ankle_roll_joint` | `left_knee_link` → `left_ankle_roll_link` | (1, 0, 0) | [-0.3491, 0.2967] | 19.00 | 100.70 | 1.00000 |
| `left_ankle_pitch_joint` | `left_ankle_roll_link` → `left_ankle_pitch_link` | (0, 1, 0) | [-1.1345, 0.6109] | 66.88 | 28.61 | 1.00000 |
| `right_hip_pitch_joint` | `pelvis` → `right_hip_pitch_link` | (0, 1, 0) | [-2.4526, 2.7754] | 360.00 | 20.00 | 0.99999 |
| `right_hip_roll_joint` | `right_hip_pitch_link` → `right_hip_roll_link` | (1, 0, 0) | [-2.1689, 0.4674] | 360.00 | 20.00 | 1.00000 |
| `right_hip_yaw_joint` | `right_hip_roll_link` → `right_hip_yaw_link` | (0, 0, 1) | [-2.8270, 2.8270] | 360.00 | 20.00 | 1.00000 |
| `right_knee_joint` | `right_hip_yaw_link` → `right_knee_link` | (0, 1, 0) | [-0.0872, 2.5303] | 360.00 | 20.00 | 1.00000 |
| `right_ankle_roll_joint` | `right_knee_link` → `right_ankle_roll_link` | (1, 0, 0) | [-0.2967, 0.3491] | 19.00 | 100.70 | 1.00000 |
| `right_ankle_pitch_joint` | `right_ankle_roll_link` → `right_ankle_pitch_link` | (0, 1, 0) | [-1.1345, 0.6109] | 66.88 | 28.61 | 1.00000 |
| `waist_yaw_joint` | `pelvis` → `waist_yaw_link` | (0, 0, 1) | [-1.7453, 1.7453] | 120.00 | 28.38 | 0.99989 |
| `waist_roll_joint` | `waist_yaw_link` → `waist_roll_link` | (1, 0, 0) | [-0.5236, 0.5236] | 180.00 | 28.38 | 1.00000 |
| `waist_pitch_joint` | `waist_roll_link` → `torso_link` | (0, 1, 0) | [-0.4363, 0.5236] | 180.00 | 28.38 | 1.00000 |
| `head_pitch_joint` | `torso_link` → `head_pitch_link` | (0, 1, 0) | [-0.5236, 0.8377] | 50.00 | 10.00 | 1.00000 |
| `head_yaw_joint` | `head_pitch_link` → `head_yaw_link` | (0, 0, 1) | [-1.7453, 1.7453] | 50.00 | 10.00 | 1.00000 |
| `left_shoulder_pitch_joint` | `torso_link` → `left_shoulder_pitch_link` | (0, 1, 0) | [-2.6180, 1.8330] | 130.00 | 21.90 | 1.00000 |
| `left_shoulder_roll_joint` | `left_shoulder_pitch_link` → `left_shoulder_roll_link` | (1, 0, 0) | [-0.5170, 2.4940] | 60.00 | 18.70 | 1.00000 |
| `left_shoulder_yaw_joint` | `left_shoulder_roll_link` → `left_shoulder_yaw_link` | (0, 0, 1) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `left_elbow_joint` | `left_shoulder_yaw_link` → `left_elbow_link` | (0, 1, 0) | [-0.9860, 3.0710] | 60.00 | 18.70 | 1.00000 |
| `left_wrist_roll_joint` | `left_elbow_link` → `left_wrist_roll_link` | (1, 0, 0) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `left_wrist_pitch_joint` | `left_wrist_roll_link` → `left_wrist_pitch_link` | (0, 1, 0) | [-0.5760, 0.5760] | 10.00 | 37.70 | 1.00000 |
| `left_wrist_yaw_joint` | `left_wrist_pitch_link` → `left_wrist_yaw_link` | (0, 0, 1) | [-1.2200, 1.2200] | 10.00 | 37.70 | 1.00000 |
| `right_shoulder_pitch_joint` | `torso_link` → `right_shoulder_pitch_link` | (0, 1, 0) | [-2.6180, 1.8330] | 130.00 | 21.90 | 1.00000 |
| `right_shoulder_roll_joint` | `right_shoulder_pitch_link` → `right_shoulder_roll_link` | (1, 0, 0) | [-2.4940, 0.5170] | 60.00 | 18.70 | 1.00000 |
| `right_shoulder_yaw_joint` | `right_shoulder_roll_link` → `right_shoulder_yaw_link` | (0, 0, 1) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `right_elbow_joint` | `right_shoulder_yaw_link` → `right_elbow_link` | (0, 1, 0) | [-0.9860, 3.0710] | 60.00 | 18.70 | 1.00000 |
| `right_wrist_roll_joint` | `right_elbow_link` → `right_wrist_roll_link` | (1, 0, 0) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `right_wrist_pitch_joint` | `right_wrist_roll_link` → `right_wrist_pitch_link` | (0, 1, 0) | [-0.5760, 0.5760] | 10.00 | 37.70 | 1.00000 |
| `right_wrist_yaw_joint` | `right_wrist_pitch_link` → `right_wrist_yaw_link` | (0, 0, 1) | [-1.2200, 1.2200] | 10.00 | 37.70 | 1.00000 |

### Low-effort joints

- `left_ankle_roll_joint`: **19.00 N·m**, velocity limit 100.70 rad/s
- `right_ankle_roll_joint`: **19.00 N·m**, velocity limit 100.70 rad/s
- `left_wrist_pitch_joint`: **10.00 N·m**, velocity limit 37.70 rad/s
- `left_wrist_yaw_joint`: **10.00 N·m**, velocity limit 37.70 rad/s
- `right_wrist_pitch_joint`: **10.00 N·m**, velocity limit 37.70 rad/s
- `right_wrist_yaw_joint`: **10.00 N·m**, velocity limit 37.70 rad/s

## 4. Feet and contact geometry

### left
- URDF link: `left_ankle_pitch_link` (PyBullet link index 5)
- Collision: `meshes/left_ankle_pitch_link.stl` (origin xyz=[0.0, 0.0, 0.0], rpy=[0.0, 0.0, 0.0])
- `left_ankle_roll_link` collision geometries: 0

### right
- URDF link: `right_ankle_pitch_link` (PyBullet link index 11)
- Collision: `meshes/right_ankle_pitch_link.stl` (origin xyz=[0.0, 0.0, 0.0], rpy=[0.0, 0.0, 0.0])
- `right_ankle_roll_link` collision geometries: 0

## 5. Neutral geometry and H0

- Definition: All 31 actuated joints at 0 rad, pelvis link frame at z=2.0 m, feet in free space.
- **H0 (pelvis link-frame height above lowest sole): 1.0559399 m**
  - left: 1.0556673 m; right: 1.0562126 m
- **Foot sole offset below ankle-pitch link frame: 0.0712148 m**
- Foot centres separation: 0.232423 m
- Neutral COM (world at audit pose): (0.02269, 0.00131, 2.00768) m

| Foot | Ankle frame relative pelvis (m) | AABB min z (m) | Foot size xyz (m) | Sole offset (m) |
|---|---|---:|---|---:|
| left | (0.00610, 0.08099, -0.98454) | 0.944333 | (0.25549, 0.09463, 0.10596) | 0.071125 |
| right | (0.00794, -0.07624, -0.98491) | 0.943787 | (0.25552, 0.09470, 0.10597) | 0.071305 |

## 6. Base-frame semantics

- `getBasePositionAndOrientation` returns base COM: **True**
- `resetBasePositionAndOrientation` sets base COM: **True**
- Loaded base COM at load: (0.000271, -0.000033, 0.976774) m
- Implied pelvis link z from that COM: 0.991294 m (requested 0.991300 m)
- Reset test: requested z=2.0, reported COM z=2.0, implied link z=2.014526

## 7. Initial pose and settle sanity

- Initial base link z: 1.02594 m; ratio to H0: 0.97159
- Foot target z: 0.07221 m; stance y: 0.0900 m
- No initial foot embed (< -5 mm): **True**
  - left initial AABB min z: 0.001406 m
  - right initial AABB min z: 0.000808 m

- Settle check: 2.0 s with PyBullet POSITION_CONTROL, force=URDF effort, positionGain=2.0, velocityGain=0.5
- Pelvis link z: 1.00899 m (0.9555 H0)
- Roll: -0.064 deg; pitch: -1.062 deg; yaw: +0.200 deg
- Max joint tracking error: 0.02160 rad; max simultaneously saturated joints: 6
- Foot AABB min z after settle: left -0.012780 m, right -0.013262 m
- No non-foot ground contact: **True**
- Contact forces: left 300.3 N, right 577.3 N, total 877.6 N (1.138 W)
- Support polygon area: 0.05963 m²; COM margin: +0.10658 m; CoP: (-0.0807, -0.0475) m
- Foot contacts: left 4, right 4; self contacts: 0

## 8. Actuator bounds status

- Verified against loaded joints: **True**
- Independent manufacturer datasheet obtained: **False**
- Status: URDF-only verification; no independent H2 datasheet was obtained in this session. Nominal simulation commands are clamped to the loaded URDF limits. Hardware feasibility is unresolved and is not claimed.

## 9. Audit notes

- The URDF is used unmodified for every nominal trial.
- getBasePositionAndOrientation returns the base centre of mass; resetBasePositionAndOrientation sets the base centre of mass. loadURDF(basePosition=...) sets the link frame. This distinction was verified numerically and documented so initialization cannot silently shift the pelvis by 1.45 cm.
- getLinkState indices 4/5 are the link frame; indices 0/1 are the link centre of mass. Foot drift uses the link-frame origin.
- The previous experiment's COM helper added R*local_inertial_offset to the base COM a second time; the v2 audit uses getBasePositionAndOrientation as the base COM directly.
- The three fixed sensor links receive implicit mass; this is reported, not repaired.
- The foot ground contact link is the ankle_pitch_link mesh; ankle_roll_link has no collision geometry.

---

Full machine-readable audit: `artifacts/model_audit.json`  
Frozen hash: `artifacts/protocol_hashes.json`  
M0 checkpoint: `artifacts/checkpoints/M0_r2/checkpoint.json`
