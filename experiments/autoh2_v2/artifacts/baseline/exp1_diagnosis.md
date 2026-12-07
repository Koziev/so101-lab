# exp1 H2 failure diagnosis (preserved negative baseline)

Generated: 2026-12-06T13:29:29.066095+00:00

## Facts

- exp1 walk trial_001 falls; first non-foot contact at t=4.808333333333334 s.
- First |pitch| > 5 deg at t=3.945833333333333 s; first |roll| > 5 deg at t=3.354166666666667 s.
- First base_z < 0.90 m at t=4.454166666666667 s.
- In the first stance interval, maximum horizontal foot drift was left 0.00118 m and right 0.00373 m; over all near-ground stance intervals it was left 0.00984 m and right 0.01381 m. The large 0.15-0.32 m displacements are intended swing/post-fall motion, not stance slip.
- Both feet were loaded (>1% weight) for 21.4% of the pre-fall interval; this low fraction is consistent with intentional single-support phases. The robot did perform load-transfer phases (see single-support intervals).
- Ankle-pitch torque saturation begins at t=0.0 s (right) and t=0.07499999999999996 s (left).
- Maximum pre-fall hip-pitch tracking error is 0.0050 rad; ankle-pitch tracking error is 0.2917 rad.
- The reproduced baseline telemetry is bit-identical to the preserved exp1 telemetry for the checked columns.

## Hypotheses (not proven by this analysis)

- H1 (primary): the fall is a loss of balance during the second/third diagonal double-support transfer and swing, not a simple foot-slip event. The first clear pitch growth occurs during/after the right single-support phase around 3.95-4.0 s, before the large roll.
- H2: low ankle-roll effort (19 N.m) and ankle-pitch saturation prevent the position servo from rejecting the swing-leg reaction; the tracking errors and saturation times support this as a contributing factor, not a proven sole cause.
- H3: the 2.7 cm initial foot drop (target foot z 0.098 vs verified sole offset 0.071) and the 1.45 cm reset/link-frame mismatch injected an avoidable startup transient; the telemetry shows early load oscillation and ankle saturation, but a causal link to the 4.59 s fall is not proven.
- H4: the exp1 controller has no explicit measured COM/CoP or normal-force feedback; its diagonal transfer is open-loop. This is consistent with the observed load oscillation, but the v2 experiment has not yet demonstrated a better closed-loop alternative.

## Interpretations not supported by the telemetry

- The prior controller did not fail because it never transferred weight: it did transfer load and produce single-support phases.
- The prior robot did not simply slip on both feet during the initial stance: initial stance drift was small.
- The prior fall cannot be attributed to a single actuator limit without a controlled ablation.

## Prior model/asset issues

- URDF SHA-256: `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571`
- Implicit mass: 3.0 kg from `camera, imu_in_torso, imu_in_pelvis`
- Prior COM helper double-offset estimate: 0.00158 m
- Prior initial foot target 0.098 m vs verified sole offset 0.07121 m -> about 0.026785 m startup drop
- `resetBasePositionAndOrientation` sets the base COM; `loadURDF(basePosition=...)` sets the link frame. exp1 reset with the load value, shifting the link frame by one pelvis inertial offset (0.0145 m).

## Reproduction

- Original/reproduction rows: [7201, 7201]
- Max absolute difference over checked columns: {'base_x': 0.0, 'base_y': 0.0, 'base_z': 0.0, 'roll_deg': 0.0, 'pitch_deg': 0.0, 'left_normal_force': 0.0, 'right_normal_force': 0.0, 'left_foot_x': 0.0, 'right_foot_x': 0.0}
- Zero difference confirms deterministic reproduction of the preserved exp1 trial.

## Preserved exp1 stand (not v2 M1)

- Duration 10.0 s; both feet loaded 84.0% of the interval; max roll 0.44 deg, max pitch 1.40 deg; max foot drift {'left': 0.007606604873373754, 'right': 0.006318002720360337} m.
- This 10 s stand does not satisfy the v2 M1 30 s interval or the 95% both-loaded criterion.

## Interpretation for v2

- The prior failure is a negative baseline, not a verified root-cause diagnosis.
- v2 M1/M2 must use measured load/attitude feedback and must not assume that an open-loop joint trajectory transfers weight.
- The v2 evaluator measures actual normal forces, foot drift, attitude, height and actuator limits independently of the controller.
