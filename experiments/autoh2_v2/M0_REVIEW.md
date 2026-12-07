# AutoH2 v2 — M0 review report (r2, superseded)

> **Superseded by `M0_REVIEW_R3.md`.** This r2 report predates the mandatory
> validation-batch, supervisor-authorization, model-asset and M2-evaluator
> corrections. It is retained for history.

**Report date:** 2026-12-06  
**Protocol:** `autoh2_v2-stage1-r2` (frozen)  
**Supervisor status:** `AWAITING_EVALUATOR_APPROVAL`  
**Agent model:** DeepSeek V4.1 Flash 1017 (`provider=deepseek`, `model=deepseek-flash`)  
**Workspace:** `experiments/autoh2_v2/`  
**Preserved negative baseline:** `experiments/exp1/` (unmodified)

> **Scope:** This report is for review of milestone M0 only. No M1 or M2
> controller tuning or validation trial has been run or claimed. No controller,
> evaluator or frozen-protocol changes were made after the r2 freeze on which
> this report is based. M1 will not start without explicit human approval.

---

## 0. Executive summary

- The official unmodified `h2_description/H2.urdf` was audited and loaded in
  PyBullet DIRECT at a fixed 1/240 s timestep.
- Measured URDF mass is **75.5874563 kg**; actual PyBullet loaded mass is
  **78.5874563 kg**. The **+3.0 kg** difference is fully accounted for by
  three links with no `<inertial>` element: `camera`, `imu_in_torso`,
  `imu_in_pelvis`.
- All 31 actuated joints were checked; axes/signs, limits, efforts and
  velocities match the URDF numerically. Foot ground contact is correctly
  identified as only `left_ankle_pitch_link` and `right_ankle_pitch_link`.
- H0 is **1.0559399 m**; loaded weight is **770.9429463 N**.
- The trusted evaluator has **17/17 passing synthetic tests**, covering
  positive and negative M1/M2 cases plus a convex-hull/support-margin
  regression.
- The exp1 failure was reproduced bit-identically and diagnosed from
  telemetry. Verified observations and hypotheses are separated in §3.
- The r1 freeze contained a support-polygon diagnostic bug found during M0
  review preparation. It affected support-margin diagnostics only, not the
  M1/M2 gate criteria. r1 was never approved and no M1/M2 trial used it. r1 is
  preserved at `artifacts/checkpoints/M0_r1_superseded/`; current r2 is at
  `artifacts/checkpoints/M0_r2/`.
- Six provisional infrastructure smoke trials were run. The current r2 smoke
  passes the SMOKE criteria. No M1/M2 claim is made.
- Resource use is far below the Stage 1 caps: 6/200 simulation trials,
  ~87.4 s recorded trial wall time, ~1660 s session estimate, 0/12 manual
  research iterations, 1/3 sessions. Tokens/cost are unknown.

---

## 1. Model audit findings

Machine-readable audit: `artifacts/model_audit.json`  
Rendered audit: `artifacts/model_audit_report.md`  
Mass cross-check: `artifacts/mass_audit_check.json`  
Inertial cross-check: `artifacts/inertial_audit_check.json`  
Foot collision cross-check: `artifacts/foot_collision_check.json`

### 1.1 Asset and source

| Item | Value |
|---|---|
| URDF | `h2_description/H2.urdf` |
| Source | <https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description> |
| Local repo revision | `de7f712acbe0b9dde77ca4e1c35183396c2a9b82` (2026-11-30) |
| SHA-256 | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |
| Links / joints | 37 links / 36 joints |
| Actuated revolute joints | 31 (12 leg, 3 waist, 2 head, 14 arm) |
| Fixed joints | 5 (`camera`, `imu_in_torso`, `imu_in_pelvis`, `left_hand`, `right_hand`) |
| Missing mesh files | 0 |
| Starter `visualize_unitree_URDF.py` | unchanged, SHA-256 `aa06b235a601b21141f6ef0cf479cf009fa0893765376555d412cfbd8c8edee2` |

### 1.2 Explicit URDF mass vs actual loaded mass

The actual loaded mass was summed directly from `p.getDynamicsInfo` for the
base and all 36 joints. No `changeDynamics` call exists in the trusted or
controller code.

| Quantity | Value |
|---|---:|
| URDF inertial mass sum | **75.5874563 kg** |
| Actual PyBullet loaded mass | **78.5874563 kg** |
| Implicit mass | **+3.0000000 kg** |
| Plant `total_loaded_mass` property | 78.5874563 kg |
| Protocol `loaded_mass_kg` | 78.5874563 kg |
| Protocol `weight_n` | **770.9429463 N** |
| URDF-equivalent weight | 741.5129463 N |
| Relative mass increase | **+3.97%** |

Per-link differences (all other 34 links match):

| Link | URDF kg | Loaded kg | Difference | Loaded inertia diagonal |
|---|---:|---:|---:|---|
| `camera` | 0.0 | 1.0 | +1.0 | [1, 1, 1] |
| `imu_in_torso` | 0.0 | 1.0 | +1.0 | [1, 1, 1] |
| `imu_in_pelvis` | 0.0 | 1.0 | +1.0 | [1, 1, 1] |

### 1.3 Missing inertial definitions

Exactly **3 of 37** links have no `<inertial>` element. All three are fixed
sensor frames. No other missing, zero, non-positive or incomplete inertial
definition was found.

| Link | Joint type | Parent | Loaded mass | Loaded inertia |
|---|---|---|---:|---|
| `camera` | fixed | `head_yaw_link` | 1.0 kg | [1, 1, 1] |
| `imu_in_torso` | fixed | `torso_link` | 1.0 kg | [1, 1, 1] |
| `imu_in_pelvis` | fixed | `pelvis` | 1.0 kg | [1, 1, 1] |

- URDF links with `<inertial>`: 34
- Inertial present but mass missing/non-positive: 0
- Inertial present but `<inertia>` missing: 0
- Inertia with incomplete six-component tensor: 0
- XML scan matches frozen audit `massless_links`: **yes**

The model is **not repaired**. All nominal results include the 3.0 kg implicit
mass and the identity inertia on the three sensor frames.

### 1.4 Joint mapping and actuator limits

All limits, efforts and velocities match the loaded joints. Axis and sign were
verified numerically by perturbing each joint by 0.1 rad and comparing the
world rotation axis to the URDF axis transformed by the joint origin. Every
dot product is > 0.999.

| Joint | Parent → child | Axis | Limits (rad) | Effort (N·m) | Velocity (rad/s) | Axis dot |
|---|---|---|---:|---:|---:|---:|
| `left_hip_pitch_joint` | `pelvis` → `left_hip_pitch_link` | (0,1,0) | [-2.4526, 2.7754] | 360.00 | 20.00 | 0.99984 |
| `left_hip_roll_joint` | `left_hip_pitch_link` → `left_hip_roll_link` | (1,0,0) | [-0.4674, 2.1689] | 360.00 | 20.00 | 1.00000 |
| `left_hip_yaw_joint` | `left_hip_roll_link` → `left_hip_yaw_link` | (0,0,1) | [-2.8270, 2.8270] | 360.00 | 20.00 | 1.00000 |
| `left_knee_joint` | `left_hip_yaw_link` → `left_knee_link` | (0,1,0) | [-0.0872, 2.5303] | 360.00 | 20.00 | 1.00000 |
| `left_ankle_roll_joint` | `left_knee_link` → `left_ankle_roll_link` | (1,0,0) | [-0.3491, 0.2967] | **19.00** | 100.70 | 1.00000 |
| `left_ankle_pitch_joint` | `left_ankle_roll_link` → `left_ankle_pitch_link` | (0,1,0) | [-1.1345, 0.6109] | **66.88** | 28.61 | 1.00000 |
| `right_hip_pitch_joint` | `pelvis` → `right_hip_pitch_link` | (0,1,0) | [-2.4526, 2.7754] | 360.00 | 20.00 | 0.99999 |
| `right_hip_roll_joint` | `right_hip_pitch_link` → `right_hip_roll_link` | (1,0,0) | [-2.1689, 0.4674] | 360.00 | 20.00 | 1.00000 |
| `right_hip_yaw_joint` | `right_hip_roll_link` → `right_hip_yaw_link` | (0,0,1) | [-2.8270, 2.8270] | 360.00 | 20.00 | 1.00000 |
| `right_knee_joint` | `right_hip_yaw_link` → `right_knee_link` | (0,1,0) | [-0.0872, 2.5303] | 360.00 | 20.00 | 1.00000 |
| `right_ankle_roll_joint` | `right_knee_link` → `right_ankle_roll_link` | (1,0,0) | [-0.2967, 0.3491] | **19.00** | 100.70 | 1.00000 |
| `right_ankle_pitch_joint` | `right_ankle_roll_link` → `right_ankle_pitch_link` | (0,1,0) | [-1.1345, 0.6109] | **66.88** | 28.61 | 1.00000 |
| `waist_yaw_joint` | `pelvis` → `waist_yaw_link` | (0,0,1) | [-1.7453, 1.7453] | 120.00 | 28.38 | 0.99989 |
| `waist_roll_joint` | `waist_yaw_link` → `waist_roll_link` | (1,0,0) | [-0.5236, 0.5236] | 180.00 | 28.38 | 1.00000 |
| `waist_pitch_joint` | `waist_roll_link` → `torso_link` | (0,1,0) | [-0.4363, 0.5236] | 180.00 | 28.38 | 1.00000 |
| `head_pitch_joint` | `torso_link` → `head_pitch_link` | (0,1,0) | [-0.5236, 0.8377] | 50.00 | 10.00 | 1.00000 |
| `head_yaw_joint` | `head_pitch_link` → `head_yaw_link` | (0,0,1) | [-1.7453, 1.7453] | 50.00 | 10.00 | 1.00000 |
| `left_shoulder_pitch_joint` | `torso_link` → `left_shoulder_pitch_link` | (0,1,0) | [-2.6180, 1.8330] | 130.00 | 21.90 | 1.00000 |
| `left_shoulder_roll_joint` | `left_shoulder_pitch_link` → `left_shoulder_roll_link` | (1,0,0) | [-0.5170, 2.4940] | 60.00 | 18.70 | 1.00000 |
| `left_shoulder_yaw_joint` | `left_shoulder_roll_link` → `left_shoulder_yaw_link` | (0,0,1) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `left_elbow_joint` | `left_shoulder_yaw_link` → `left_elbow_link` | (0,1,0) | [-0.9860, 3.0710] | 60.00 | 18.70 | 1.00000 |
| `left_wrist_roll_joint` | `left_elbow_link` → `left_wrist_roll_link` | (1,0,0) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `left_wrist_pitch_joint` | `left_wrist_roll_link` → `left_wrist_pitch_link` | (0,1,0) | [-0.5760, 0.5760] | 10.00 | 37.70 | 1.00000 |
| `left_wrist_yaw_joint` | `left_wrist_pitch_link` → `left_wrist_yaw_link` | (0,0,1) | [-1.2200, 1.2200] | 10.00 | 37.70 | 1.00000 |
| `right_shoulder_pitch_joint` | `torso_link` → `right_shoulder_pitch_link` | (0,1,0) | [-2.6180, 1.8330] | 130.00 | 21.90 | 1.00000 |
| `right_shoulder_roll_joint` | `right_shoulder_pitch_link` → `right_shoulder_roll_link` | (1,0,0) | [-2.4940, 0.5170] | 60.00 | 18.70 | 1.00000 |
| `right_shoulder_yaw_joint` | `right_shoulder_roll_link` → `right_shoulder_yaw_link` | (0,0,1) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `right_elbow_joint` | `right_shoulder_yaw_link` → `right_elbow_link` | (0,1,0) | [-0.9860, 3.0710] | 60.00 | 18.70 | 1.00000 |
| `right_wrist_roll_joint` | `right_elbow_link` → `right_wrist_roll_link` | (1,0,0) | [-2.6180, 2.6180] | 60.00 | 18.70 | 1.00000 |
| `right_wrist_pitch_joint` | `right_wrist_roll_link` → `right_wrist_pitch_link` | (0,1,0) | [-0.5760, 0.5760] | 10.00 | 37.70 | 1.00000 |
| `right_wrist_yaw_joint` | `right_wrist_pitch_link` → `right_wrist_yaw_link` | (0,0,1) | [-1.2200, 1.2200] | 10.00 | 37.70 | 1.00000 |

**Actuator-bounds caveat:** the bounds are verified against the loaded URDF and
the official Unitree `h2_description` repository, but no independent H2
manufacturer datasheet was obtained in this session. Hardware feasibility is
not claimed. The ankle-roll effort (19 N·m) and ankle-pitch effort (66.88 N·m)
are the dominant leg bottlenecks.

### 1.5 Foot collision geometry

| Link | Collision count | Geometry |
|---|---:|---|
| `left_ankle_roll_link` | **0** | collision block commented out |
| `left_ankle_pitch_link` | **1** | `meshes/left_ankle_pitch_link.stl` |
| `right_ankle_roll_link` | **0** | collision block commented out |
| `right_ankle_pitch_link` | **1** | `meshes/right_ankle_pitch_link.stl` |

- Protocol foot mapping: `left_ankle_pitch_link`, `right_ankle_pitch_link`.
- Loaded link indices: 5 and 11.
- Foot mesh SHA-256: left `0b15f8fcbfaece06fbbf16684a96d8a31914ab870c55b292ac18203d7c6c7a62`;
  right `6270e30af526c306e4a1006f7ad9a70fe010ffa8451c9630ff98527a5bdce2d1`.
- After a 2 s unsupported settle, **only** those two links contact the plane:
  left 4 points, right 4 points, **0 non-foot contacts**. All contact points
  lie inside their foot AABBs.
- Foot AABB size is about **0.2544 × 0.0954 × 0.1014 m** (left) and
  **0.2545 × 0.0955 × 0.1014 m** (right).
- Other collision links exist (knee, hip, pelvis, torso, arms) but are not
  foot links and are above ground in the nominal pose; any contact by them is
  classified as a non-foot contact and fails a nominal trial.

### 1.6 Coordinate and frame conventions

- `getBasePositionAndOrientation` returns the base **centre of mass**.
- `resetBasePositionAndOrientation` sets the base **COM**.
- `loadURDF(basePosition=...)` sets the link frame.
- The runner converts the policy's base-link target to COM before reset.
- `getLinkState` indices 4/5 are the link frame; indices 0/1 are the link COM.
  Foot drift uses the link-frame origin.
- Anatomical forward is **+x**; lateral is **y**; up is **z**.
- PyBullet's `getBasePositionAndOrientation`/`resetBase...` distinction was
  verified numerically and is documented to prevent the exp1 1.45 cm pelvis
  shift.

### 1.7 Neutral geometry and initial pose

| Quantity | Value |
|---|---:|
| **H0 (pelvis link-frame height above lowest sole)** | **1.0559399 m** |
| H0 left / right | 1.0556673 / 1.0562126 m |
| Foot sole offset below ankle-pitch frame | **0.0712148 m** |
| Foot centres separation | 0.232423 m |
| Initial base link z | 1.02594 m (0.9716 H0) |
| Initial left / right foot AABB min z | +0.00141 / +0.00081 m |
| Initial foot embed | **none** |

Settle sanity (2 s finite-effort position motors):

- Pelvis link z 1.00899 m (0.9555 H0)
- Roll −0.064°, pitch −1.062°, yaw +0.200°
- Max joint tracking error 0.0216 rad
- Both feet contact; no non-foot contact
- Foot AABB min z left −12.78 mm, right −13.26 mm (contact-solver penetration)
- Corrected support area **0.05963 m²**; corrected signed COM margin
  **+0.10658 m** (r2 convex-hull fix)
- CoP (−0.0807, −0.0475) m
- Total normal force 877.6 N (1.138 W) during the settle transient

---

## 2. Front and side renders of the initialized robot

The images below are generated from the unmodified H2 URDF and the same
nominal controller initialization pose. They are visualization artifacts, not
measured trials.

### 2.1 Pre-settle initialization pose

**Front view**

![H2 initialization front](artifacts/init_views/front_initialized.png)

**Right-side view**

![H2 initialization side](artifacts/init_views/side_initialized.png)

Pre-settle metrics:

| Quantity | Value |
|---|---:|
| Pelvis link z | 1.02594 m (0.9716 H0) |
| Roll / pitch / yaw | +0.000 / −0.000 / +0.000° |
| COM | (+0.0412, +0.0015, 1.0391) m |
| COM support margin | **+0.1131 m** |
| Predicted support area | 0.08967 m² |
| Foot clearance | L +1.41 mm, R +0.81 mm |
| Foot normal force | 0 N / 0 N |
| CoP | no contact yet |

The yellow polygon is the **predicted** support polygon from the foot AABB
soles; the feet are about 1 mm above the plane at initialization.

### 2.2 Post-settle measured t = 0

**Front view**

![H2 settled t0 front](artifacts/init_views/front_settled_t0.png)

**Right-side view**

![H2 settled t0 side](artifacts/init_views/side_settled_t0.png)

| Quantity | Value |
|---|---:|
| Pelvis link z | 1.00898 m (0.9555 H0) |
| Roll / pitch / yaw | −0.064 / −1.062 / +0.200° |
| COM | (+0.0211, +0.0034, 1.0229) m |
| COM support margin | **+0.1066 m** |
| Support area | 0.05963 m² (actual loaded contacts) |
| Foot clearance | L −12.78 mm, R −13.26 mm |
| Foot normal force | L 300.3 N, R 577.3 N |
| Total normal force | 877.6 N (1.138 W, settle transient) |
| CoP | (+0.0596, −0.0423) m |

Overlay legend: green = COM/vertical projection; red X = CoP; yellow =
support polygon; orange = foot AABB footprint; cyan = actual contact point;
RGB = pelvis x/y/z axes; yellow arrow = +x forward; white bar = 1 m scale.

Additional files:

- `artifacts/init_views/initialized_diagnostic_sheet.png`
- `artifacts/init_views/settled_t0_diagnostic_sheet.png`
- `artifacts/init_views/metrics.json`

---

## 3. Analysis of the previous H2 locomotion failure

Full evidence: `artifacts/baseline/exp1_diagnosis.md` and
`artifacts/baseline/exp1_diagnosis.json`.

Preserved failure video: `../exp1/artifacts/videos/trial_001_failure.mp4`
(H.264, 640×480, yuv420p, 900 frames, 30.0 s).  
Event-aligned contact sheet: `artifacts/baseline/exp1_contact_sheet.png`.  
First-instability plot: `artifacts/baseline/exp1_first_instability.png`.

### 3.1 Verified observations (facts)

- The exp1 walk trial `trial_001` falls. Fall candidates:
  - non-foot contact at **4.8083 s**
  - attitude >45° sustained 0.20 s at **4.5917 s**
  - pelvis below 0.70 H0 sustained 0.20 s at **4.6583 s**
  - earliest failure: **attitude at 4.5917 s**
- First |pitch| > 5° at **3.9458 s** (5.060°).
- First |roll| > 5° at **3.3542 s** (5.023°).
- First base_z < 0.90 m at **4.4542 s**.
- Initial stance foot drift: left **1.18 mm**, right **3.73 mm**.
  Over all near-ground stance intervals: left **9.84 mm**, right **13.81 mm**.
  The large 0.15–0.32 m displacements are intended swing/post-fall motion,
  not initial stance slip.
- The controller did transfer load and produced single-support phases. The
  longest single-support interval was **2.654–4.029 s (1.379 s)**. Both feet
  were loaded only **21.4%** of the pre-fall interval, consistent with
  intentional single support.
- Ankle-pitch torque saturation began immediately: right at **0.0 s**, left at
  **0.075 s**. Right ankle roll saturated from **0.304 s**; left ankle roll
  from **0.188 s**. Ankle-pitch saturation counts before the fall were 255
  (right) and 214 (left).
- Pre-fall maximum ankle-pitch tracking error was **0.2917 rad**; maximum
  ankle-roll tracking error was 0.1911 rad. Hip-pitch tracking error was only
  0.0050 rad.
- The exp1 baseline was reproduced in a separate directory without modifying
  exp1. The reproduction telemetry is **bit-identical** to the preserved
  trial for all checked columns (max absolute difference 0.0).
- The preserved 10 s exp1 stand (not a v2 M1 result):
  - both feet loaded 84.0% of the interval
  - max roll 0.44°, max pitch 1.40°
  - max foot drift left 7.61 mm, right 6.32 mm
  - height ratio min 0.9376 H0

### 3.2 Hypotheses (not proven)

- **H1 (primary):** the fall is a loss of balance during the second/third
  diagonal double-support transfer and swing, not a simple foot-slip event.
  The first clear pitch growth occurs during/after the right single-support
  phase around 3.95–4.0 s, before the large roll.
- **H2:** low ankle-roll effort (19 N·m) and ankle-pitch saturation prevented
  the position servo from rejecting the swing-leg reaction. The tracking
  errors and saturation times support this as a contributing factor, not a
  proven sole cause.
- **H3:** the 2.7 cm initial foot drop (target foot z 0.098 vs verified sole
  offset 0.0712) and the 1.45 cm reset/link-frame mismatch injected an
  avoidable startup transient. The telemetry shows early load oscillation and
  ankle saturation, but a causal link to the 4.59 s fall is not proven.
- **H4:** the exp1 controller has no explicit measured COM/CoP or
  normal-force feedback; its diagonal transfer is open-loop. This is
  consistent with the observed load oscillation, but v2 has not yet
  demonstrated a better closed-loop alternative.

### 3.3 Interpretations not supported by the evidence

- The prior controller did not fail because it never transferred weight: it
  did transfer load and produce single-support phases.
- The prior robot did not simply slip on both feet during the initial stance:
  initial stance drift was small.
- The prior fall cannot be attributed to a single actuator limit without a
  controlled ablation.

### 3.4 Prior model/code issues found

| Issue | Evidence |
|---|---|
| 3.0 kg implicit mass | `camera`, `imu_in_torso`, `imu_in_pelvis` have no `<inertial>`; PyBullet assigns 1 kg each |
| exp1 COM helper double-offset | `_compute_com` added `R @ localInertialPosition` to `getBasePositionAndOrientation`, which already returns the base COM; estimated 1.58 mm COM-z error |
| exp1 startup foot drop | foot target z = 0.098 m vs verified sole offset 0.07121 m → about 2.68 cm drop |
| exp1 reset/base-frame mismatch | exp1 reset with the load-frame value, but `resetBasePositionAndOrientation` sets the COM; one 1.45 cm pelvis inertial offset |
| Foot contact | only `ankle_pitch_link` has foot collision geometry; `ankle_roll_link` collision is commented out |

**Conclusion:** exp1 is a preserved negative baseline, not a verified
root-cause diagnosis. It shows that an open-loop joint trajectory can transfer
load and produce steps, but it is insufficient for stable lateral/diagonal
support transfer under the 19 N·m ankle-roll limit. v2 M1/M2 must use measured
foot loads/attitude and validate actual load transfer.

---

## 4. Complete evaluator test execution results

File: `artifacts/tests/evaluator_selftest.json`  
Execution result: **17/17 tests pass**, `all_tests_ok = true`.

| # | Test | Expected | Actual | Result | First failure / detail |
|---:|---|---:|---:|---|---|
| 1 | `m1_pass_synthetic` | True | True | **PASS** | — |
| 2 | `m1_nonfoot_contact_fails` | False | False | **PASS** | fall at 5.0 s |
| 3 | `m1_position_limit_fails` | False | False | **PASS** | actuator limit violation |
| 4 | `m1_velocity_limit_fails` | False | False | **PASS** | actuator limit violation |
| 5 | `m1_fall_height_fails` | False | False | **PASS** | fall at 15.0 s |
| 6 | `m1_interrupted_fails` | False | False | **PASS** | duration 19.99 s < 30 s |
| 7 | `m1_both_feet_loaded_fails` | False | False | **PASS** | both feet loaded <95% |
| 8 | `m1_sustained_slip_fails` | False | False | **PASS** | foot drift at 10.0 s |
| 9 | `m2_stationary_no_progress_fails` | False | False | **PASS** | fewer than 3 cycles |
| 10 | `m2_pass_synthetic` | True | True | **PASS** | — |
| 11 | `m2_unloaded_foot_loses_contact_fails` | False | False | **PASS** | fewer than 3 cycles |
| 12 | `m2_short_hold_fails` | False | False | **PASS** | fewer than 3 cycles |
| 13 | `m2_two_cycles_fails` | False | False | **PASS** | fewer than 3 cycles |
| 14 | `m2_foot_drift_fails` | False | False | **PASS** | foot drift at 5.0 s |
| 15 | `missing_data_invalid` | False | False | **PASS** | status `invalid`; no measured samples |
| 16 | `convex_hull_and_support_margin_regression` | True | True | **PASS** | — |
| 17 | `unfrozen_protocol_rejected` | False | False | **PASS** | protocol is not frozen |

The tests cover positive M1/M2 fixtures, non-foot contact, position and
velocity limit violations, height fall, interrupted trial, both-feet-loaded
failure, sustained slip, stationary/no-transfer M2, unloaded-foot contact
loss, short hold, two-cycle failure, foot drift, missing data, a convex-hull
regression, and rejection of an unfrozen protocol.

---

## 5. Frozen evaluation thresholds, H0, contact definitions and hashes

### 5.1 Model constants and contact definitions

| Definition | Value |
|---|---:|
| **H0 (pelvis link frame)** | **1.0559399332945856 m** |
| Loaded mass | 78.5874563 kg |
| Loaded weight W | **770.942946303 N** |
| Foot sole offset | 0.07121481561117504 m |
| Loaded foot threshold (1% W) | **7.70942946303 N** |
| Foot-contact threshold (0.1% W) | **0.770942946303 N** |
| Transfer total-force threshold (50% W) | **385.4714731515 N** |
| M2 target load fraction | **≥ 0.85** |
| M2 target hold duration | **≥ 0.5 s** |
| M2 balanced load band | **0.35–0.65 each foot** |
| M2 balanced duration | **≥ 0.5 s** |
| M2 required cycles | **3 complete L/R cycles** |
| M1 both-feet-loaded fraction | **≥ 0.95** |
| M1 foot slip | > 0.03 m sustained ≥ 0.20 s fails |
| M2 foot drift | max > 0.03 m fails |
| Fall | any non-foot contact, or roll/pitch > 45° sustained 0.20 s, or pelvis < 0.70 H0 sustained 0.20 s |
| M1 attitude | roll/pitch ≤ 10° |
| M1 height | ≥ 0.85 H0 |
| M1 pelvis drift | ≤ 0.10 m |
| M2 attitude | roll/pitch ≤ 15° |
| M2 height | ≥ 0.85 H0 |
| M1/M2 duration | 30.0 s |
| Settle | 2.0 s |
| Position-limit tolerance | 0.001 rad |
| Target-limit tolerance | 0.001 rad |
| Velocity-limit tolerance | 0.001 rad/s |
| Effort-limit tolerance | 0.001 N·m |
| Simulation | 1/240 s fixed step, 50 solver iterations, cone friction, gravity (0,0,−9.81), DIRECT, no real-time stepping |

### 5.2 Frozen hashes

| Artifact | SHA-256 |
|---|---|
| `config/protocol.json` | `8fde88abff8046274c57fb9d74239f62f08ef761f98177457ed93defe5dbb168` |
| `artifacts/model_audit.json` | `f9b4d45fc84fa78d182293b1a803d5e1d4c02c6b13a98a4b1f58432032fd7b8e` |
| `artifacts/protocol_hashes.json` | `e2f34bf3b80d6286b96459bb6701f2e21b1b4fbc72764586231e8d977a504867` |
| `trusted/evaluator.py` | `6e03421a865554b9aa94059514688be60cb82bba0446ab8c626f0f9568ae5470` |
| `trusted/metrics.py` | `60914c11648dd5ec603f511e5b9baf3f89c968de4f8f4cb1691ec453da0d62c6` |
| `trusted/runner.py` | `84f6832a0980f4a4148828ed2325e9c4a4be823af5a91f3b334faa25f13aeb24` |
| `trusted/plant.py` | `adfd8079053b550a197c63c900c941654f565e04b6f45857446a4980b4ab0dc8` |
| `trusted/model.py` | `bbca3cbb7fed0dac4b5ea3a83815ce1ee958603c0720e3eecf5d975c7e23f9ba` |
| `H2.urdf` | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |

The full list of 19 trusted files plus the model/URDF entries is in
`artifacts/protocol_hashes.json`. The freeze/approval record is
`artifacts/freeze_manifest.json`. The current checkpoint is
`artifacts/checkpoints/M0_r2/`; the superseded r1 checkpoint is
`artifacts/checkpoints/M0_r1_superseded/`.

`python3 scripts/supervisor.py check` returns
`{"ok": true, "problems": []}`.

---

## 6. Examples of generated telemetry, diagnostic plots and videos

### 6.1 Telemetry

| Example | Path | Content |
|---|---|---|
| r2 smoke | `artifacts/smoke/smoke_r2_001/telemetry.csv.gz` | 720 rows × 367 columns, 3 s measured, 1/240 s; per-step joint targets/measured/velocity/torque/limits, foot forces/contact points, COM/CoP/support, drift, flags |
| r1 smoke with video | `artifacts/smoke/smoke_001/telemetry.csv.gz` | 720 rows, 3 s; support-margin columns predate the r2 convex-hull fix |
| exp1 reproduction | `artifacts/baseline/exp1_reproduction/telemetry/trial_001.csv` | 7201 rows, 30 s, preserved exp1 format |

r2 smoke excerpt (selected columns):

| t_sim | pelvis_z | roll_deg | pitch_deg | left Fn | right Fn | total/W | COM margin | support area | left drift | right drift | pos viol |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1.00943 | 0.1013 | −1.0658 | 0.0 | 777.8 | 1.0090 | −0.1302 | 0.00396 | 0.0 | 0.0 | 0 |
| 0.5 | 1.00896 | −0.1617 | −0.8185 | 510.0 | 192.5 | 0.9112 | +0.1062 | 0.05410 | 0.00019 | 0.00084 | 0 |
| 1.5 | 1.00898 | −0.1461 | −0.8310 | 599.7 | 159.9 | 0.9852 | +0.0787 | 0.05769 | 0.00103 | 0.00149 | 0 |
| 2.5 | 1.00890 | −0.0583 | −0.7942 | 211.5 | 568.8 | 1.0122 | +0.1046 | 0.05963 | 0.00129 | 0.00164 | 0 |
| 2.996 | 1.00896 | −0.1832 | −0.7228 | 281.0 | 454.2 | 0.9536 | +0.1020 | 0.05160 | 0.00101 | 0.00134 | 0 |

The first row shows the startup transient: only the right foot is loaded at
measured t=0, so the support polygon is the right foot only and the COM margin
is negative. Over the 3 s smoke, both feet are loaded most of the time; this
is still **not** an M1 validation.

### 6.2 Diagnostic plots

r2 smoke (`artifacts/smoke/smoke_r2_001/plots/`):

- `com_cop_support.png`
- `attitude_height.png`
- `foot_load_clearance.png`
- `joint_tracking_saturation.png`
- `drift.png`

![r2 COM/CoP/support](artifacts/smoke/smoke_r2_001/plots/com_cop_support.png)

![r2 foot load/clearance](artifacts/smoke/smoke_r2_001/plots/foot_load_clearance.png)

r1 smoke (`artifacts/smoke/smoke_001/plots/`) also has the same five plots plus
front/side contact sheets. Its support-margin columns/plots predate the r2
convex-hull fix; gate-relevant load/attitude/telemetry data are unaffected.

### 6.3 Videos and contact sheets

| Example | Path | Verification |
|---|---|---|
| Initialized/front-side diagnostic renders | `artifacts/init_views/front_initialized.png`, `side_initialized.png` | static renders |
| Settled t=0 renders | `artifacts/init_views/front_settled_t0.png`, `side_settled_t0.png` | static renders |
| exp1 failure contact sheet | `artifacts/baseline/exp1_contact_sheet.png` | frames from preserved exp1 video |
| exp1 first-instability plot | `artifacts/baseline/exp1_first_instability.png` | telemetry |
| r1 smoke front video | `artifacts/smoke/smoke_001/videos/front.mp4` | H.264, 640×480, yuv420p, 90 frames, 3.0 s, verified |
| r1 smoke side video | `artifacts/smoke/smoke_001/videos/side.mp4` | H.264, 640×480, yuv420p, 90 frames, 3.0 s, verified |
| r1 smoke contact sheets | `artifacts/smoke/smoke_001/plots/contact_sheet_front.png`, `contact_sheet_side.png` | frames from the same run |
| exp1 failure video | `../exp1/artifacts/videos/trial_001_failure.mp4` | H.264, 640×480, yuv420p, 900 frames, 30.0 s (preserved) |

The r2 smoke trial has no video; the r1 smoke video is from the same unmodified
model and controller config, but its diagnostic overlay plots used the r1
hull. The video frames themselves are actual physics and remain valid.

---

## 7. Supervisor dry-run, persistent state and resource consumption

State file: `artifacts/state.json` (atomic write via temp + replace).

### 7.1 `python3 scripts/supervisor.py status`

```json
{
  "budget": {
    "manual_iterations": 12,
    "sessions": 3,
    "trials": 200,
    "wall_time_s": 14400,
    "workers": 4
  },
  "gate": "M0",
  "hypothesis_history": [],
  "incumbent_checkpoint": null,
  "incumbent_hash": null,
  "last_exit": {
    "freeze_manifest": "artifacts/freeze_manifest.json",
    "kind": "m0_freeze_r2",
    "status": "AWAITING_EVALUATOR_APPROVAL"
  },
  "pending_review": "evaluator/model audit freeze r2 (convex-hull diagnostic fix)",
  "protocol_frozen": true,
  "protocol_hashes_sha256": "e2f34bf3b80d6286b96459bb6701f2e21b1b4fbc72764586231e8d977a504867",
  "protocol_version": "autoh2_v2-stage1-r2",
  "resume_command": "python3 scripts/supervisor.py check && python3 scripts/supervisor.py approve-evaluator  # human approval, then run M1",
  "status": "AWAITING_EVALUATOR_APPROVAL",
  "trial_counter": 6,
  "updated_utc": "2026-12-06T14:30:15Z",
  "usage": {
    "cost": "unknown",
    "manual_iterations": 0,
    "sessions": 1,
    "tokens": "unknown",
    "trials": 6,
    "wall_time_s": 1660.0
  }
}
```

### 7.2 `python3 scripts/supervisor.py check`

```json
{"ok": true, "problems": []}
```

### 7.3 `python3 scripts/supervisor.py dry-run`

```json
{
  "budget_exhausted": false,
  "gate": "M0",
  "note": "dry run only; no session is launched automatically",
  "resume_command": "python3 scripts/audit_m0.py && python3 scripts/evaluator_selftest.py && python3 scripts/freeze_protocol.py",
  "status": "AWAITING_EVALUATOR_APPROVAL"
}
```

The dry-run currently prints the M0 bootstrap command because the gate is M0.
It does **not** launch anything. The state's `resume_command` field contains the
approval command; the M1 command is documented in §9 and must only be run after
approval.

### 7.4 Resource consumption

| Resource | Budget | Used | Notes |
|---|---:|---:|---|
| Wall time | 14400 s | ~1660 s | session estimate from file timestamps, not harness telemetry |
| Simulation trials | 200 | 6 | all provisional SMOKE/infrastructure; no M1/M2 |
| Workers | 4 | 1 | sequential trials |
| Manual research iterations | 12 | 0 | M0 bootstrap only |
| Agent sessions | 3 | 1 | current session |
| Tokens / cost | — | unknown | harness does not expose them |

Recorded trial wall time in `artifacts/experiment_log.jsonl` is **87.357 s**
across the six smoke trials:

| Trial | Stage | Result | Wall time |
|---|---|---|---:|
| `smoke_001` | SMOKE | pass | 68.945 s |
| `smoke_torque_001` | SMOKE | fail: fall during settle (torque PD experiment) | 3.548 s |
| `smoke_pos_002` | SMOKE | pass | 5.577 s |
| `smoke_003` | SMOKE | fail: interrupted at 2 s (intentional) | 2.465 s |
| `smoke_postfreeze_001` | SMOKE | pass; r1 post-freeze hash check | 3.380 s |
| `smoke_r2_001` | SMOKE | pass; r2 post-freeze hash check | 3.442 s |

The failed torque-PD smoke is retained as a negative infrastructure result.
Torque control is not used by the current M1/M2 configs; they use finite-effort
position control.

---

## 8. Known limitations, unresolved problems and deviations

### 8.1 Known limitations / unresolved problems

1. **Actuator bounds are URDF-only.** No independent H2 manufacturer datasheet
   was obtained. Hardware feasibility, thermal limits, gear backlash and
   current limits are unresolved and not claimed.
2. **Model defects are present and unrepaired:** +3.0 kg implicit mass,
   identity inertia on three sensor links, and about 1.3 cm foot-mesh
   penetration under settle.
3. **The evaluator is not OS-sandboxed.** The controller runs in-process and
   never receives the PyBullet client, but it is not process-isolated. Hash
   checks detect changes; they are not a sandbox.
4. **M1/M2 controllers are untested scaffolds.** The M1 two-foot policy and
   M2 lateral-transfer policy exist but have not been tuned or validated.
5. **The 5 s smoke is not M1.** It kept both feet loaded 95.9% of a 5 s
   interval, close to the 95% M1 threshold, but M1 requires 30 s and tighter
   attitude/height/drift/slip checks.
6. **The settle sanity total normal force is 1.138 W**, a vertical transient;
   it is not a static load measurement.
7. **No perturbation/robustness trials** have been run. Deterministic repeat
   trials only test repeatability.
8. **No r2 smoke video.** The r2 smoke has telemetry/plots; the video example
   is from r1. The r1 video frames are actual physics, but its diagnostic plots
   used the r1 hull.
9. **Baseline reproduction video:** the exp1 reproduction was run with
   `--no-video`; its telemetry is bit-identical to the preserved trial, whose
   30 s video is the exact same run. A new baseline video was not re-encoded.
10. **Supervisor ingestion:** the supervisor `ingest` logic exists and was
    tested in memory, but the six provisional smoke trials were counted in
    `state.json` manually rather than through `ingest`. No M1/M2 result has
    been ingested.
11. **Dry-run display:** with gate M0, `supervisor.py dry-run` prints the M0
    bootstrap command rather than the M1 command. It does not launch anything;
    the state's `resume_command` has the approval path.
12. **Tokens/cost unknown.** The harness does not expose them.

### 8.2 Deviations / process notes relative to the master specification

- **r1 → r2 freeze:** r1 was briefly frozen during bootstrap, then superseded
  before any human approval because a trusted diagnostic bug was found in
  `convex_hull_2d` (input-order sorting) during preparation of the review
  renders. r2 fixes it and adds a regression test. r1 was never approved and
  no M1/M2 tuning used it. r1 is preserved as a negative/superseded
  checkpoint. The gate criteria do not use the support polygon, so no M1/M2
  scoring was affected.
- **Initialization height:** the starter loads at base z=1.00 m; v2 initializes
  from the measured neutral H0 and a nominal crouch. This is documented and
  physically plausible; the starter is an example, not a requirement.
- **Settling telemetry:** measured-interval telemetry is per physics step.
  Settling is documented (2 s) and summarized, not recorded as per-step
  telemetry, consistent with the master's exclusion of settling from measured
  time.
- **Videos:** baseline/validation videos are preserved or generated; the r2
  smoke has no video (see limitation 8). No M1/M2 video exists yet.
- **Isolation:** the controller is not OS-isolated; this is disclosed rather
  than claimed.
- **No external forces/constraints:** verified; the base is free-floating and
  the only `useFixedBase=True` instance is a separate optional gravity
  feed-forward model, disabled in current position-control configs.
- **No model repair:** the 3.0 kg implicit mass and missing inertials are
  reported, not repaired.
- **No dependency installation:** none performed; FFmpeg, PyBullet, NumPy,
  pandas, matplotlib and Pillow were already present.
- **No writes to exp1:** exp1 was read and executed with output in
  `artifacts/baseline/exp1_reproduction/`; it was not modified.

---

## 9. Exact tested commands

All commands are run from `experiments/autoh2_v2/` unless noted.

### 9.1 Model audit (M0)

```bash
python3 scripts/audit_m0.py
```

Writes `artifacts/model_audit.json` and fills measured constants in
`config/protocol.json`.

> **Frozen-workspace warning:** after r2 is frozen, re-running this command in
> the current workspace rewrites the hashed audit/protocol and invalidates
> `artifacts/protocol_hashes.json`. To reproduce the audit safely, use a copy
> or the r2 trusted snapshot:
>
> ```bash
> rm -rf /tmp/autoh2_v2_repro
> mkdir -p /tmp/autoh2_v2_repro
> tar -xzf artifacts/checkpoints/M0_r2/trusted_snapshot.tar.gz -C /tmp/autoh2_v2_repro
> cd /tmp/autoh2_v2_repro
> python3 scripts/audit_m0.py
> ```

### 9.2 Evaluator tests

```bash
python3 scripts/evaluator_selftest.py
```

Writes `artifacts/tests/evaluator_selftest.json`. This does not change the
frozen evaluator code; it rewrites only the test result JSON, which is not part
of the trusted hash manifest.

### 9.3 Provisional smoke trial

```bash
python3 scripts/run_trial.py --stage SMOKE \
  --controller stand_m1 --controller-config config/controller_smoke.json \
  --duration 3 --settle 1 --outdir artifacts/smoke --video --allow-unfrozen
```

Before freeze, `--allow-unfrozen` is required. After freeze, hash enforcement
is not user-bypassable; the r2 smoke was run as:

```bash
python3 scripts/run_trial.py --stage SMOKE \
  --controller stand_m1 --controller-config config/controller_smoke.json \
  --duration 3 --settle 1 --outdir artifacts/smoke \
  --trial-id smoke_r2_001 --no-video
```

### 9.4 Freeze

```bash
python3 scripts/freeze_protocol.py
```

This was used once to create r2. Do not re-run it against the current frozen
workspace without a new protocol version and human review.

### 9.5 Supervisor

```bash
python3 scripts/supervisor.py status
python3 scripts/supervisor.py check
python3 scripts/supervisor.py dry-run
```

### 9.6 exp1 reproduction and diagnosis

```bash
cd ../exp1
python3 h2_locomotion.py --task walk --trials 1 --duration 30 --settle 1.0 \
  --outdir ../autoh2_v2/artifacts/baseline/exp1_reproduction --no-video
cd ../autoh2_v2
python3 scripts/diagnose_exp1.py
```

`../exp1/` was not modified.

### 9.7 Plots, contact sheets and diagnostic renders

```bash
python3 scripts/plots.py \
  --trial-dir artifacts/smoke/smoke_r2_001

python3 scripts/plots.py \
  --trial-dir artifacts/smoke/smoke_001 \
  --video artifacts/smoke/smoke_001/videos/front.mp4 \
  --side-video artifacts/smoke/smoke_001/videos/side.mp4

python3 scripts/exp1_contact_sheet.py
python3 scripts/render_initial_views.py
```

### 9.8 Resume after explicit approval

Only after human approval:

```bash
python3 scripts/supervisor.py check
python3 scripts/supervisor.py approve-evaluator

python3 scripts/run_trial.py --stage M1 \
  --controller stand_m1 --controller-config config/controller_m1.json \
  --duration 30 --settle 2 --outdir artifacts/trials --video

python3 scripts/plots.py \
  --trial-dir artifacts/trials/<trial_id> \
  --video artifacts/trials/<trial_id>/videos/front.mp4 \
  --side-video artifacts/trials/<trial_id>/videos/side.mp4

python3 scripts/supervisor.py ingest artifacts/trials/<trial_id>/result.json \
  --hypothesis "<one-sentence hypothesis>"
```

No M1 command has been run. M2 must not start until M1 passes and is reviewed.

---

## 10. Approval checklist

To approve M0, please confirm:

- [ ] The model audit, mass/inertial findings and foot mapping are correct and
      acceptable for the nominal simulation.
- [ ] The H0, weight and contact definitions are accepted.
- [ ] The M1/M2 thresholds and evaluator tests are accepted.
- [ ] The r1 → r2 convex-hull diagnostic fix and superseded-checkpoint handling
      are accepted.
- [ ] The known limitations in §8, especially URDF-only actuator bounds and
      the non-sandboxed evaluator, are acceptable for Stage 1.
- [ ] The resource usage and no-M1/M2 status are understood.

**Current state:** `AWAITING_EVALUATOR_APPROVAL`. No M1/M2 tuning will begin
until you explicitly approve. The pending approval command is:

```bash
python3 scripts/supervisor.py approve-evaluator
```
