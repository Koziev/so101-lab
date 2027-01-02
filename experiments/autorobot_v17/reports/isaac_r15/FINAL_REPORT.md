# FINAL_REPORT — V17-SWITCH-R01_5

Round 1.5 — Stable Four-Paw Posing and Reliable Turn Integration. Campaign **V17-SWITCH-R01_5**. Generated 2027-01-02T05:39:55.511126+00:00.

## Result at a glance

- **Mandatory rendered main (exp008 C03-B + 0.675 rad/s pure in-place turns):** back_171003: SUCCESS (success/END, sim 66.22 s), side_right_171022: SUCCESS (success/END, sim 66.66 s), side_left_171011: SUCCESS (success/END, sim 67.82 s).
- **Strict episode outcomes main rendered:** 3/3 strict success; recovery success 3, P4 stand 3, final LOW 3.
- **Paired rendered control (exp008 + 0.45):** back_171003: FAILED/PARTIAL (benign_timeout_not_ready/strict_script_failure, sim 94.34 s).
- **Matched headless pairs (back/right/left at 0.675 and 0.45):** back_171003@0.675: SUCCESS (success); back_171003@0.45: SUCCESS (success); side_right_171022@0.675: SUCCESS (success); side_right_171022@0.45: SUCCESS (success); side_left_171011@0.675: SUCCESS (success); side_left_171011@0.45: FAIL (benign_timeout_not_ready).
- **Recovery-specific regression (fresh C03 right fixture, unchanged recovery actor):** headless: benign_timeout_not_ready/recovery_timeout_not_stable_guard sim=40.00 s; rendered: terminal_unsafe/recovery_failed:r2_predicate_failed sim=0.66 s.
- **Stage A forensic:** C03 fresh right fixture is a valid in-domain start by the frozen classifier; DPPC was never activated in any C03 right clip. C03 B/C rendered 0.66 s aborted on genuine R2 `severe_base_head` (> 589.3 N base/head contact) at recovery tick 33; C03 A rendered ran the full 40 s benign recovery timeout without R2 flags. A/B flip between rendered and headless, confirming near-boundary numerical/render sensitivity, consistent with v16 source policy card's known 2/54 rollover severe_base_head risk.
- **Adapter CPU parity:** C03 wrapper vs exact native source all_pass=True (32 checks); WALK DPVC parity all_pass=True. CPU unit tests all_pass=True (52 checks).
- **Videos:** required main present=True; all existing video checks ok=True.
- **R1.5 recovery-specific replay of the exact failed fresh C03 right fixture (unchanged recovery actor):** headless: benign_timeout_not_ready/recovery_timeout_not_stable_guard sim=40.00 s, first classifier class=side_right valid_start=True tilt=85.26 side_dot=0.997 gyro_ok=True safe_now=True, recovery_actor_unchanged=True, DPPC_activation=False; rendered: terminal_unsafe/recovery_failed:r2_predicate_failed sim=0.66 s, first classifier class=side_right valid_start=True tilt=85.26 side_dot=0.997 gyro_ok=True safe_now=True, recovery_actor_unchanged=True, DPPC_activation=False. This reproduces the original B-style renderer/headless split (rendered 0.66 s terminal severe_base_head; headless 40 s benign timeout); see `recovery_regression/` raw traces and `videos/fresh_c03_right_recovery_diagnostic.mp4`.
- **Budget:** used 800.0 s / 1200 s; remaining 400.0 s; audit_at_close all_pass=True.

## Primary decision (provisional, human recording review required)

- exp008 C03-B posing + 0.675 rad/s main rendered attempts: strict full-chain success 3/3. Turn segment pass among reached main turns: 6/6. Pose/stand P4 success 3/3; final LOW 3/3.
- Evidence supports provisionally using exp008 C03-B as the flat-scene posing actor where P4/STAND and held poses succeed, and supports the 0.675 rad/s in-place rate only to the extent shown by the executed matched cases; **do not promote automatically** and do not treat partial recovery/timeout outcomes as qualified. The C03 support-penalty qualification applies to four-paw standing/posing, not recovery; recovery success is reported separately and the unchanged right-side recovery actor retains its rollover severe_base_head risk. Explicit limitations: small single-seed case count, render/headless sensitivity, unchanged partial recovery right-side safety risk, and unqualified long-hold/dynamic/slope repertoire remain. Matched rate pairs also show early trajectory divergence at ticks 3-40 before the turn commands (numerical/process sensitivity), so the 0.45 vs 0.675 comparison is suggestive, not a bitwise-matched causal proof. For the frozen R1.2/R1.3 B_learned full compact sequence, the DPPC pose phases present are recovery P4 STAND and final SIT/LOW; SNIFF/LOOK_UP are A_compact/v15 short recovery-mode demos and are not part of this frozen B_learned sequence. Human must inspect all recordings and decide next steps.

## Primary rendered attempts (uncut, priority back → right → left)

| Video | Case | Status | Outcome / end | Sim s | Video s | Frames | Recovered | Stabilize | P4 Stand | WALK ok | Arcs | 11a | 11b | Final SIT/LOW | Incidents |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- | --- | --- | --- | ---: |
| `<WORKSPACE_ROOT>/autorobot_v17/output/V17_SWITCH_R01_5/videos/back_recovery_full_sequence.mp4` | back_171003 | COMPLETE_SUCCESS | success / END | 66.22 | 66.22 | 1987 | yes | yes | yes | 10/10 | 2/2 | yes | yes | yes/yes | 0 |
| `<WORKSPACE_ROOT>/autorobot_v17/output/V17_SWITCH_R01_5/videos/side_right_171022_full_sequence.mp4` | side_right_171022 | COMPLETE_SUCCESS | success / END | 66.66 | 66.66 | 2000 | yes | yes | yes | 10/10 | 2/2 | yes | yes | yes/yes | 0 |
| `<WORKSPACE_ROOT>/autorobot_v17/output/V17_SWITCH_R01_5/videos/side_left_171011_full_sequence.mp4` | side_left_171011 | COMPLETE_SUCCESS | success / END | 67.82 | 67.82 | 2035 | yes | yes | yes | 10/10 | 2/2 | yes | yes | yes/yes | 0 |

## All executed / attempted cases

| Run | Stage | Mode | Rate | Case | Present | Strict success | Outcome / end | Sim s | Recovery | Stabilize | Stand | WALK | Final SIT/LOW | Incidents |
| --- | --- | --- | ---: | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | ---: |
| main_back_171003_0p675 | main_rendered | rendered | 0.675 | back_171003 | yes | yes | success / END | 66.22 | yes | yes | yes | 10/10 | yes/yes | 0 |
| main_side_right_171022_0p675 | main_rendered | rendered | 0.675 | side_right_171022 | yes | yes | success / END | 66.66 | yes | yes | yes | 10/10 | yes/yes | 0 |
| main_side_left_171011_0p675 | main_rendered | rendered | 0.675 | side_left_171011 | yes | yes | success / END | 67.82 | yes | yes | yes | 10/10 | yes/yes | 0 |
| control_back_171003_0p45 | control_rendered | rendered | 0.450 | back_171003 | yes | no | benign_timeout_not_ready / strict_script_failure | 94.34 | yes | yes | yes | 8/10 | yes/yes | 0 |
| headless_back_171003_rate0p675 | headless_pairs | headless | 0.675 | back_171003 | yes | yes | success / END | 67.30 | yes | yes | yes | 10/10 | yes/yes | 0 |
| headless_back_171003_rate0p45 | headless_pairs | headless | 0.450 | back_171003 | yes | yes | success / END | 78.08 | yes | yes | yes | 10/10 | yes/yes | 0 |
| headless_side_right_171022_rate0p675 | headless_pairs | headless | 0.675 | side_right_171022 | yes | yes | success / END | 66.88 | yes | yes | yes | 10/10 | yes/yes | 0 |
| headless_side_right_171022_rate0p45 | headless_pairs | headless | 0.450 | side_right_171022 | yes | yes | success / END | 78.22 | yes | yes | yes | 10/10 | yes/yes | 0 |
| headless_side_left_171011_rate0p675 | headless_pairs | headless | 0.675 | side_left_171011 | yes | yes | success / END | 67.32 | yes | yes | yes | 10/10 | yes/yes | 0 |
| headless_side_left_171011_rate0p45 | headless_pairs | headless | 0.450 | side_left_171011 | yes | no | benign_timeout_not_ready / strict_script_failure | 94.08 | yes | yes | yes | 8/10 | yes/yes | 0 |
| recovery_c03_right_headless | recovery_regression | headless | 0.675 | fresh_c03_side_right_c03_holdout_learned_side_right_001 | yes | no | benign_timeout_not_ready / recovery_timeout_not_stable_guard | 40.00 | no | no | no | 0/0 | n/a/n/a | 0 |
| recovery_c03_right_rendered_optional | recovery_regression_optional | rendered | 0.675 | fresh_c03_side_right_c03_holdout_learned_side_right_001 | yes | no | terminal_unsafe / recovery_failed:r2_predicate_failed | 0.66 | no | no | no | 0/0 | n/a/n/a | 0 |

### Actual delivered-rate verification (only requested 11a/11b active segments)

- main_back_171003_0p675 (configured 0.675): active segments with |delivered wz|>0.45 = ['11a_inplace_360_cw', '11b_inplace_360_ccw']; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.675, '11b_inplace_360_ccw': 0.675}; only_turns_exceed=True
- main_side_right_171022_0p675 (configured 0.675): active segments with |delivered wz|>0.45 = ['11a_inplace_360_cw', '11b_inplace_360_ccw']; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.675, '11b_inplace_360_ccw': 0.675}; only_turns_exceed=True
- main_side_left_171011_0p675 (configured 0.675): active segments with |delivered wz|>0.45 = ['11a_inplace_360_cw', '11b_inplace_360_ccw']; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.675, '11b_inplace_360_ccw': 0.675}; only_turns_exceed=True
- control_back_171003_0p45 (configured 0.450): active segments with |delivered wz|>0.45 = []; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.45, '11b_inplace_360_ccw': 0.45}; only_turns_exceed=True
- headless_back_171003_rate0p675 (configured 0.675): active segments with |delivered wz|>0.45 = ['11a_inplace_360_cw', '11b_inplace_360_ccw']; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.675, '11b_inplace_360_ccw': 0.675}; only_turns_exceed=True
- headless_back_171003_rate0p45 (configured 0.450): active segments with |delivered wz|>0.45 = []; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.45, '11b_inplace_360_ccw': 0.45}; only_turns_exceed=True
- headless_side_right_171022_rate0p675 (configured 0.675): active segments with |delivered wz|>0.45 = ['11a_inplace_360_cw', '11b_inplace_360_ccw']; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.675, '11b_inplace_360_ccw': 0.675}; only_turns_exceed=True
- headless_side_right_171022_rate0p45 (configured 0.450): active segments with |delivered wz|>0.45 = []; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.45, '11b_inplace_360_ccw': 0.45}; only_turns_exceed=True
- headless_side_left_171011_rate0p675 (configured 0.675): active segments with |delivered wz|>0.45 = ['11a_inplace_360_cw', '11b_inplace_360_ccw']; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.675, '11b_inplace_360_ccw': 0.675}; only_turns_exceed=True
- headless_side_left_171011_rate0p45 (configured 0.450): active segments with |delivered wz|>0.45 = []; other-segment max |delivered wz|=0.400 rad/s; turn max rates={'11a_inplace_360_cw': 0.45, '11b_inplace_360_ccw': 0.45}; only_turns_exceed=True

## Aggregate rollup (all executed cases; conditional vs unconditional reported separately)

```json
{
  "n_cases_present": 12,
  "n_valid_starts": 12,
  "recovery_successes": 10,
  "recovery_failures": 2,
  "stabilization_ready": 10,
  "p4_stand_success": 10,
  "full_chain_recovery_stabilize_stand": 10,
  "final_sit_success": 10,
  "final_low_success": 10,
  "strict_episode_success": 8,
  "success_without_incidents": 8,
  "success_after_retry": 0,
  "benign_timeout_not_ready": 3,
  "genuine_terminal_failure": 1,
  "total_incidents": 0,
  "conditional_stance_among_valid_starts": {
    "recovery_success_fraction": 0.8333333333333334,
    "recovery_stabilize_p4_full_chain_fraction": 0.8333333333333334,
    "p4_stand_success_fraction_among_recovered": 1.0
  },
  "unconditional_chain_note": "denominator includes all executed valid-start cases, including recovery failures (no survivor-only conditioning)",
  "support_penalty_did_not_qualify_recovery": true
}
```

## In-place turns and pivots per executed case

Target 360° with stop lead 0.16 rad; success tolerance ±10° final yaw and ≤0.30 m in-place translation (original R1.2 tolerances unchanged). Tracking ratio = unwrapped measured signed yaw change / integrated delivered wz over active ticks; stall = |measured yaw rate|<0.05 rad/s while |delivered wz|≥0.20 rad/s.

DPVC values are logged per active tick in `traces/*_walk_r15.npz` and summarized per segment in `phases/walk_segments.csv` (delivered/observed F/R first active tick; pure in-place yaw ±0.675 rad/s maps to Fy/Ry = ±0.135/∓0.135 m/s; 0.45 maps to ±0.09/∓0.09 m/s). Slew remains 4.0 rad/s² yaw; 0.675 is inside the verified [0.15,0.80] native domain; 360° goals, 0.16 rad stop lead, 26 s timeout, braking and tolerances are unchanged.

| Run | Mode | Rate | Segment | Success | Active s | Requested wz | Max |deliv wz| | Measured deg | Delivered integral deg | Ratio | Stall s | Drift m | Failure |
| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| main_back_171003_0p675 | rendered | 0.675 | 11a_inplace_360_cw | yes | 10.56 | -0.675 | 0.675 | -351.34 | -405.52 | 0.87 | 0.00 | 0.08 | None |
| main_back_171003_0p675 | rendered | 0.675 | 11b_inplace_360_ccw | yes | 10.24 | 0.675 | 0.675 | 350.84 | 393.14 | 0.89 | 0.00 | 0.05 | None |
| main_back_171003_0p675 | rendered | 0.675 | 12a_front_point_pivot_cw90 | yes | 3.56 | -0.400 | 0.400 | -83.38 | -80.67 | 1.03 | 0.00 | 0.34 | None |
| main_back_171003_0p675 | rendered | 0.675 | 12b_rear_point_pivot_ccw90 | yes | 4.26 | 0.400 | 0.400 | 83.29 | 96.72 | 0.86 | 0.00 | 0.27 | None |
| main_side_right_171022_0p675 | rendered | 0.675 | 11a_inplace_360_cw | yes | 10.40 | -0.675 | 0.675 | -351.37 | -399.33 | 0.88 | 0.00 | 0.08 | None |
| main_side_right_171022_0p675 | rendered | 0.675 | 11b_inplace_360_ccw | yes | 10.46 | 0.675 | 0.675 | 350.99 | 401.65 | 0.87 | 0.00 | 0.06 | None |
| main_side_right_171022_0p675 | rendered | 0.675 | 12a_front_point_pivot_cw90 | yes | 3.64 | -0.400 | 0.400 | -83.41 | -82.51 | 1.01 | 0.00 | 0.34 | None |
| main_side_right_171022_0p675 | rendered | 0.675 | 12b_rear_point_pivot_ccw90 | yes | 4.14 | 0.400 | 0.400 | 83.26 | 93.97 | 0.89 | 0.00 | 0.24 | None |
| main_side_left_171011_0p675 | rendered | 0.675 | 11a_inplace_360_cw | yes | 10.72 | -0.675 | 0.675 | -350.85 | -411.70 | 0.85 | 0.00 | 0.09 | None |
| main_side_left_171011_0p675 | rendered | 0.675 | 11b_inplace_360_ccw | yes | 10.72 | 0.675 | 0.675 | 351.19 | 411.70 | 0.85 | 0.00 | 0.06 | None |
| main_side_left_171011_0p675 | rendered | 0.675 | 12a_front_point_pivot_cw90 | yes | 3.70 | -0.400 | 0.400 | -83.51 | -83.88 | 1.00 | 0.00 | 0.36 | None |
| main_side_left_171011_0p675 | rendered | 0.675 | 12b_rear_point_pivot_ccw90 | yes | 4.22 | 0.400 | 0.400 | 83.17 | 95.80 | 0.87 | 0.00 | 0.27 | None |
| control_back_171003_0p45 | rendered | 0.450 | 11a_inplace_360_cw | yes | 16.28 | -0.450 | 0.450 | -351.22 | -418.55 | 0.84 | 0.00 | 0.10 | None |
| control_back_171003_0p45 | rendered | 0.450 | 11b_inplace_360_ccw | no | 26.00 | 0.450 | 0.450 | 161.68 | 669.16 | 0.24 | 17.06 | 0.08 | timeout |
| control_back_171003_0p45 | rendered | 0.450 | 12a_front_point_pivot_cw90 | no | 10.00 | -0.400 | 0.400 | -53.74 | -224.48 | 0.24 | 5.82 | 0.08 | timeout |
| control_back_171003_0p45 | rendered | 0.450 | 12b_rear_point_pivot_ccw90 | yes | 4.50 | 0.400 | 0.400 | 83.48 | 99.01 | 0.84 | 0.04 | 0.18 | None |
| headless_back_171003_rate0p675 | headless | 0.675 | 11a_inplace_360_cw | yes | 10.64 | -0.675 | 0.675 | -351.53 | -408.61 | 0.86 | 0.00 | 0.09 | None |
| headless_back_171003_rate0p675 | headless | 0.675 | 11b_inplace_360_ccw | yes | 10.38 | 0.675 | 0.675 | 351.47 | 398.56 | 0.88 | 0.02 | 0.06 | None |
| headless_back_171003_rate0p675 | headless | 0.675 | 12a_front_point_pivot_cw90 | yes | 3.82 | -0.400 | 0.400 | -83.36 | -86.63 | 0.96 | 0.00 | 0.37 | None |
| headless_back_171003_rate0p675 | headless | 0.675 | 12b_rear_point_pivot_ccw90 | yes | 4.20 | 0.400 | 0.400 | 83.46 | 95.34 | 0.88 | 0.00 | 0.26 | None |
| headless_back_171003_rate0p45 | headless | 0.450 | 11a_inplace_360_cw | yes | 16.58 | -0.450 | 0.450 | -351.09 | -426.28 | 0.82 | 0.00 | 0.09 | None |
| headless_back_171003_rate0p45 | headless | 0.450 | 11b_inplace_360_ccw | yes | 15.76 | 0.450 | 0.450 | 350.91 | 405.14 | 0.87 | 0.00 | 0.09 | None |
| headless_back_171003_rate0p45 | headless | 0.450 | 12a_front_point_pivot_cw90 | yes | 3.72 | -0.400 | 0.400 | -83.35 | -84.34 | 0.99 | 0.00 | 0.37 | None |
| headless_back_171003_rate0p45 | headless | 0.450 | 12b_rear_point_pivot_ccw90 | yes | 4.16 | 0.400 | 0.400 | 83.23 | 94.42 | 0.88 | 0.00 | 0.27 | None |
| headless_side_right_171022_rate0p675 | headless | 0.675 | 11a_inplace_360_cw | yes | 10.60 | -0.675 | 0.675 | -351.52 | -407.06 | 0.86 | 0.00 | 0.08 | None |
| headless_side_right_171022_rate0p675 | headless | 0.675 | 11b_inplace_360_ccw | yes | 10.38 | 0.675 | 0.675 | 350.91 | 398.56 | 0.88 | 0.00 | 0.06 | None |
| headless_side_right_171022_rate0p675 | headless | 0.675 | 12a_front_point_pivot_cw90 | yes | 3.64 | -0.400 | 0.400 | -83.32 | -82.51 | 1.01 | 0.00 | 0.35 | None |
| headless_side_right_171022_rate0p675 | headless | 0.675 | 12b_rear_point_pivot_ccw90 | yes | 4.16 | 0.400 | 0.400 | 83.25 | 94.42 | 0.88 | 0.00 | 0.24 | None |
| headless_side_right_171022_rate0p45 | headless | 0.450 | 11a_inplace_360_cw | yes | 16.42 | -0.450 | 0.450 | -350.90 | -422.16 | 0.83 | 0.00 | 0.11 | None |
| headless_side_right_171022_rate0p45 | headless | 0.450 | 11b_inplace_360_ccw | yes | 15.58 | 0.450 | 0.450 | 350.92 | 400.50 | 0.88 | 0.00 | 0.09 | None |
| headless_side_right_171022_rate0p45 | headless | 0.450 | 12a_front_point_pivot_cw90 | yes | 3.60 | -0.400 | 0.400 | -83.31 | -81.59 | 1.02 | 0.00 | 0.34 | None |
| headless_side_right_171022_rate0p45 | headless | 0.450 | 12b_rear_point_pivot_ccw90 | yes | 4.16 | 0.400 | 0.400 | 83.21 | 94.42 | 0.88 | 0.00 | 0.24 | None |
| headless_side_left_171011_rate0p675 | headless | 0.675 | 11a_inplace_360_cw | yes | 10.76 | -0.675 | 0.675 | -351.12 | -413.25 | 0.85 | 0.00 | 0.10 | None |
| headless_side_left_171011_rate0p675 | headless | 0.675 | 11b_inplace_360_ccw | yes | 10.66 | 0.675 | 0.675 | 350.94 | 409.38 | 0.86 | 0.00 | 0.05 | None |
| headless_side_left_171011_rate0p675 | headless | 0.675 | 12a_front_point_pivot_cw90 | yes | 3.50 | -0.400 | 0.400 | -83.23 | -79.30 | 1.05 | 0.00 | 0.33 | None |
| headless_side_left_171011_rate0p675 | headless | 0.675 | 12b_rear_point_pivot_ccw90 | yes | 4.06 | 0.400 | 0.400 | 83.18 | 92.13 | 0.90 | 0.00 | 0.21 | None |
| headless_side_left_171011_rate0p45 | headless | 0.450 | 11a_inplace_360_cw | yes | 16.02 | -0.450 | 0.450 | -351.15 | -411.84 | 0.85 | 0.00 | 0.12 | None |
| headless_side_left_171011_rate0p45 | headless | 0.450 | 11b_inplace_360_ccw | no | 26.00 | 0.450 | 0.450 | 108.86 | 669.16 | 0.16 | 19.60 | 0.08 | timeout |
| headless_side_left_171011_rate0p45 | headless | 0.450 | 12a_front_point_pivot_cw90 | no | 10.00 | -0.400 | 0.400 | -55.33 | -224.48 | 0.25 | 7.38 | 0.08 | timeout |
| headless_side_left_171011_rate0p45 | headless | 0.450 | 12b_rear_point_pivot_ccw90 | yes | 4.50 | 0.400 | 0.400 | 83.43 | 99.01 | 0.84 | 0.04 | 0.19 | None |

## Walk segment outcomes per executed case

| Run | Segment | Success | Failure | Active s | Measured yaw deg | Delivered int deg | Ratio | Stall s | Planar drift m |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| main_back_171003_0p675 | 6_forward_straight | yes | None | 5.50 | 0.74 | 0.00 | n/a | 0.00 | 1.90 |
| main_back_171003_0p675 | 7_circle_cw_2s | yes | None | 2.00 | -30.88 | -33.90 | 0.911 | 0.00 | 0.81 |
| main_back_171003_0p675 | 8_circle_ccw_2s | yes | None | 2.00 | 30.03 | 33.90 | 0.886 | 0.00 | 0.82 |
| main_back_171003_0p675 | 9_backward_straight | yes | None | 4.50 | -2.62 | 0.00 | n/a | 0.00 | 0.93 |
| main_back_171003_0p675 | 10a_strafe_right | yes | None | 3.56 | 13.63 | 0.00 | n/a | 0.00 | 0.95 |
| main_back_171003_0p675 | 10b_strafe_left | yes | None | 3.34 | -5.54 | 0.00 | n/a | 0.00 | 0.93 |
| main_back_171003_0p675 | 11a_inplace_360_cw | yes | None | 10.56 | -351.34 | -405.52 | 0.866 | 0.00 | 0.08 |
| main_back_171003_0p675 | 11b_inplace_360_ccw | yes | None | 10.24 | 350.84 | 393.14 | 0.892 | 0.00 | 0.05 |
| main_back_171003_0p675 | 12a_front_point_pivot_cw90 | yes | None | 3.56 | -83.38 | -80.67 | 1.034 | 0.00 | 0.34 |
| main_back_171003_0p675 | 12b_rear_point_pivot_ccw90 | yes | None | 4.26 | 83.29 | 96.72 | 0.861 | 0.00 | 0.27 |
| main_side_right_171022_0p675 | 6_forward_straight | yes | None | 5.50 | 0.83 | 0.00 | n/a | 0.00 | 1.90 |
| main_side_right_171022_0p675 | 7_circle_cw_2s | yes | None | 2.00 | -29.72 | -33.90 | 0.877 | 0.00 | 0.81 |
| main_side_right_171022_0p675 | 8_circle_ccw_2s | yes | None | 2.00 | 29.58 | 33.90 | 0.873 | 0.00 | 0.82 |
| main_side_right_171022_0p675 | 9_backward_straight | yes | None | 4.36 | 0.83 | 0.00 | n/a | 0.00 | 0.93 |
| main_side_right_171022_0p675 | 10a_strafe_right | yes | None | 3.52 | 14.43 | 0.00 | n/a | 0.00 | 0.95 |
| main_side_right_171022_0p675 | 10b_strafe_left | yes | None | 3.32 | -4.46 | 0.00 | n/a | 0.00 | 0.93 |
| main_side_right_171022_0p675 | 11a_inplace_360_cw | yes | None | 10.40 | -351.37 | -399.33 | 0.880 | 0.00 | 0.08 |
| main_side_right_171022_0p675 | 11b_inplace_360_ccw | yes | None | 10.46 | 350.99 | 401.65 | 0.874 | 0.00 | 0.06 |
| main_side_right_171022_0p675 | 12a_front_point_pivot_cw90 | yes | None | 3.64 | -83.41 | -82.51 | 1.011 | 0.00 | 0.34 |
| main_side_right_171022_0p675 | 12b_rear_point_pivot_ccw90 | yes | None | 4.14 | 83.26 | 93.97 | 0.886 | 0.00 | 0.24 |
| main_side_left_171011_0p675 | 6_forward_straight | yes | None | 5.52 | -2.22 | 0.00 | n/a | 0.00 | 1.91 |
| main_side_left_171011_0p675 | 7_circle_cw_2s | yes | None | 2.00 | -30.80 | -33.90 | 0.909 | 0.00 | 0.82 |
| main_side_left_171011_0p675 | 8_circle_ccw_2s | yes | None | 2.00 | 29.39 | 33.90 | 0.867 | 0.00 | 0.81 |
| main_side_left_171011_0p675 | 9_backward_straight | yes | None | 4.36 | 4.82 | 0.00 | n/a | 0.00 | 0.93 |
| main_side_left_171011_0p675 | 10a_strafe_right | yes | None | 3.50 | 10.73 | 0.00 | n/a | 0.00 | 0.93 |
| main_side_left_171011_0p675 | 10b_strafe_left | yes | None | 3.34 | -6.10 | 0.00 | n/a | 0.00 | 0.94 |
| main_side_left_171011_0p675 | 11a_inplace_360_cw | yes | None | 10.72 | -350.85 | -411.70 | 0.852 | 0.00 | 0.09 |
| main_side_left_171011_0p675 | 11b_inplace_360_ccw | yes | None | 10.72 | 351.19 | 411.70 | 0.853 | 0.00 | 0.06 |
| main_side_left_171011_0p675 | 12a_front_point_pivot_cw90 | yes | None | 3.70 | -83.51 | -83.88 | 0.996 | 0.00 | 0.36 |
| main_side_left_171011_0p675 | 12b_rear_point_pivot_ccw90 | yes | None | 4.22 | 83.17 | 95.80 | 0.868 | 0.00 | 0.27 |
| control_back_171003_0p45 | 6_forward_straight | yes | None | 5.48 | 1.00 | 0.00 | n/a | 0.00 | 1.90 |
| control_back_171003_0p45 | 7_circle_cw_2s | yes | None | 2.00 | -30.40 | -33.90 | 0.897 | 0.00 | 0.81 |
| control_back_171003_0p45 | 8_circle_ccw_2s | yes | None | 2.00 | 30.60 | 33.90 | 0.903 | 0.00 | 0.82 |
| control_back_171003_0p45 | 9_backward_straight | yes | None | 4.50 | -3.05 | 0.00 | n/a | 0.00 | 0.93 |
| control_back_171003_0p45 | 10a_strafe_right | yes | None | 3.58 | 14.32 | 0.00 | n/a | 0.00 | 0.95 |
| control_back_171003_0p45 | 10b_strafe_left | yes | None | 3.36 | -7.74 | 0.00 | n/a | 0.00 | 0.94 |
| control_back_171003_0p45 | 11a_inplace_360_cw | yes | None | 16.28 | -351.22 | -418.55 | 0.839 | 0.00 | 0.10 |
| control_back_171003_0p45 | 11b_inplace_360_ccw | no | timeout | 26.00 | 161.68 | 669.16 | 0.242 | 17.06 | 0.08 |
| control_back_171003_0p45 | 12a_front_point_pivot_cw90 | no | timeout | 10.00 | -53.74 | -224.48 | 0.239 | 5.82 | 0.08 |
| control_back_171003_0p45 | 12b_rear_point_pivot_ccw90 | yes | None | 4.50 | 83.48 | 99.01 | 0.843 | 0.04 | 0.18 |
| headless_back_171003_rate0p675 | 6_forward_straight | yes | None | 5.48 | -0.29 | 0.00 | n/a | 0.00 | 1.90 |
| headless_back_171003_rate0p675 | 7_circle_cw_2s | yes | None | 2.00 | -31.25 | -33.90 | 0.922 | 0.00 | 0.81 |
| headless_back_171003_rate0p675 | 8_circle_ccw_2s | yes | None | 2.00 | 29.83 | 33.90 | 0.880 | 0.00 | 0.82 |
| headless_back_171003_rate0p675 | 9_backward_straight | yes | None | 4.52 | -3.08 | 0.00 | n/a | 0.00 | 0.93 |
| headless_back_171003_rate0p675 | 10a_strafe_right | yes | None | 3.58 | 13.53 | 0.00 | n/a | 0.00 | 0.95 |
| headless_back_171003_rate0p675 | 10b_strafe_left | yes | None | 3.36 | -5.17 | 0.00 | n/a | 0.00 | 0.93 |
| headless_back_171003_rate0p675 | 11a_inplace_360_cw | yes | None | 10.64 | -351.53 | -408.61 | 0.860 | 0.00 | 0.09 |
| headless_back_171003_rate0p675 | 11b_inplace_360_ccw | yes | None | 10.38 | 351.47 | 398.56 | 0.882 | 0.02 | 0.06 |
| headless_back_171003_rate0p675 | 12a_front_point_pivot_cw90 | yes | None | 3.82 | -83.36 | -86.63 | 0.962 | 0.00 | 0.37 |
| headless_back_171003_rate0p675 | 12b_rear_point_pivot_ccw90 | yes | None | 4.20 | 83.46 | 95.34 | 0.875 | 0.00 | 0.26 |
| headless_back_171003_rate0p45 | 6_forward_straight | yes | None | 5.52 | 0.48 | 0.00 | n/a | 0.00 | 1.91 |
| headless_back_171003_rate0p45 | 7_circle_cw_2s | yes | None | 2.00 | -30.89 | -33.90 | 0.911 | 0.00 | 0.81 |
| headless_back_171003_rate0p45 | 8_circle_ccw_2s | yes | None | 2.00 | 29.95 | 33.90 | 0.884 | 0.02 | 0.82 |
| headless_back_171003_rate0p45 | 9_backward_straight | yes | None | 4.50 | -2.92 | 0.00 | n/a | 0.00 | 0.93 |
| headless_back_171003_rate0p45 | 10a_strafe_right | yes | None | 3.60 | 14.68 | 0.00 | n/a | 0.00 | 0.95 |
| headless_back_171003_rate0p45 | 10b_strafe_left | yes | None | 3.36 | -4.27 | 0.00 | n/a | 0.00 | 0.93 |
| headless_back_171003_rate0p45 | 11a_inplace_360_cw | yes | None | 16.58 | -351.09 | -426.28 | 0.824 | 0.00 | 0.09 |
| headless_back_171003_rate0p45 | 11b_inplace_360_ccw | yes | None | 15.76 | 350.91 | 405.14 | 0.866 | 0.00 | 0.09 |
| headless_back_171003_rate0p45 | 12a_front_point_pivot_cw90 | yes | None | 3.72 | -83.35 | -84.34 | 0.988 | 0.00 | 0.37 |
| headless_back_171003_rate0p45 | 12b_rear_point_pivot_ccw90 | yes | None | 4.16 | 83.23 | 94.42 | 0.881 | 0.00 | 0.27 |
| headless_side_right_171022_rate0p675 | 6_forward_straight | yes | None | 5.50 | -0.60 | 0.00 | n/a | 0.00 | 1.91 |
| headless_side_right_171022_rate0p675 | 7_circle_cw_2s | yes | None | 2.00 | -32.62 | -33.90 | 0.962 | 0.00 | 0.80 |
| headless_side_right_171022_rate0p675 | 8_circle_ccw_2s | yes | None | 2.00 | 29.60 | 33.90 | 0.873 | 0.00 | 0.81 |
| headless_side_right_171022_rate0p675 | 9_backward_straight | yes | None | 4.40 | 0.75 | 0.00 | n/a | 0.00 | 0.93 |
| headless_side_right_171022_rate0p675 | 10a_strafe_right | yes | None | 3.44 | 12.96 | 0.00 | n/a | 0.00 | 0.94 |
| headless_side_right_171022_rate0p675 | 10b_strafe_left | yes | None | 3.36 | -7.71 | 0.00 | n/a | 0.00 | 0.94 |
| headless_side_right_171022_rate0p675 | 11a_inplace_360_cw | yes | None | 10.60 | -351.52 | -407.06 | 0.864 | 0.00 | 0.08 |
| headless_side_right_171022_rate0p675 | 11b_inplace_360_ccw | yes | None | 10.38 | 350.91 | 398.56 | 0.880 | 0.00 | 0.06 |
| headless_side_right_171022_rate0p675 | 12a_front_point_pivot_cw90 | yes | None | 3.64 | -83.32 | -82.51 | 1.010 | 0.00 | 0.35 |
| headless_side_right_171022_rate0p675 | 12b_rear_point_pivot_ccw90 | yes | None | 4.16 | 83.25 | 94.42 | 0.882 | 0.00 | 0.24 |
| headless_side_right_171022_rate0p45 | 6_forward_straight | yes | None | 5.48 | 1.81 | 0.00 | n/a | 0.00 | 1.90 |
| headless_side_right_171022_rate0p45 | 7_circle_cw_2s | yes | None | 2.00 | -30.34 | -33.90 | 0.895 | 0.00 | 0.81 |
| headless_side_right_171022_rate0p45 | 8_circle_ccw_2s | yes | None | 2.00 | 29.65 | 33.90 | 0.875 | 0.02 | 0.82 |
| headless_side_right_171022_rate0p45 | 9_backward_straight | yes | None | 4.36 | 0.82 | 0.00 | n/a | 0.00 | 0.93 |
| headless_side_right_171022_rate0p45 | 10a_strafe_right | yes | None | 3.54 | 14.80 | 0.00 | n/a | 0.00 | 0.95 |
| headless_side_right_171022_rate0p45 | 10b_strafe_left | yes | None | 3.34 | -5.45 | 0.00 | n/a | 0.00 | 0.93 |
| headless_side_right_171022_rate0p45 | 11a_inplace_360_cw | yes | None | 16.42 | -350.90 | -422.16 | 0.831 | 0.00 | 0.11 |
| headless_side_right_171022_rate0p45 | 11b_inplace_360_ccw | yes | None | 15.58 | 350.92 | 400.50 | 0.876 | 0.00 | 0.09 |
| headless_side_right_171022_rate0p45 | 12a_front_point_pivot_cw90 | yes | None | 3.60 | -83.31 | -81.59 | 1.021 | 0.00 | 0.34 |
| headless_side_right_171022_rate0p45 | 12b_rear_point_pivot_ccw90 | yes | None | 4.16 | 83.21 | 94.42 | 0.881 | 0.00 | 0.24 |
| headless_side_left_171011_rate0p675 | 6_forward_straight | yes | None | 5.52 | -2.63 | 0.00 | n/a | 0.00 | 1.91 |
| headless_side_left_171011_rate0p675 | 7_circle_cw_2s | yes | None | 2.00 | -34.96 | -33.90 | 1.031 | 0.00 | 0.79 |
| headless_side_left_171011_rate0p675 | 8_circle_ccw_2s | yes | None | 2.00 | 29.50 | 33.90 | 0.870 | 0.00 | 0.81 |
| headless_side_left_171011_rate0p675 | 9_backward_straight | yes | None | 4.36 | 3.00 | 0.00 | n/a | 0.00 | 0.93 |
| headless_side_left_171011_rate0p675 | 10a_strafe_right | yes | None | 3.46 | 11.72 | 0.00 | n/a | 0.00 | 0.94 |
| headless_side_left_171011_rate0p675 | 10b_strafe_left | yes | None | 3.36 | -4.89 | 0.00 | n/a | 0.00 | 0.93 |
| headless_side_left_171011_rate0p675 | 11a_inplace_360_cw | yes | None | 10.76 | -351.12 | -413.25 | 0.850 | 0.00 | 0.10 |
| headless_side_left_171011_rate0p675 | 11b_inplace_360_ccw | yes | None | 10.66 | 350.94 | 409.38 | 0.857 | 0.00 | 0.05 |
| headless_side_left_171011_rate0p675 | 12a_front_point_pivot_cw90 | yes | None | 3.50 | -83.23 | -79.30 | 1.050 | 0.00 | 0.33 |
| headless_side_left_171011_rate0p675 | 12b_rear_point_pivot_ccw90 | yes | None | 4.06 | 83.18 | 92.13 | 0.903 | 0.00 | 0.21 |
| headless_side_left_171011_rate0p45 | 6_forward_straight | yes | None | 5.48 | 1.16 | 0.00 | n/a | 0.00 | 1.90 |
| headless_side_left_171011_rate0p45 | 7_circle_cw_2s | yes | None | 2.00 | -30.14 | -33.90 | 0.889 | 0.00 | 0.81 |
| headless_side_left_171011_rate0p45 | 8_circle_ccw_2s | yes | None | 2.00 | 29.70 | 33.90 | 0.876 | 0.00 | 0.82 |
| headless_side_left_171011_rate0p45 | 9_backward_straight | yes | None | 4.38 | 3.40 | 0.00 | n/a | 0.00 | 0.93 |
| headless_side_left_171011_rate0p45 | 10a_strafe_right | yes | None | 3.44 | 11.73 | 0.00 | n/a | 0.00 | 0.94 |
| headless_side_left_171011_rate0p45 | 10b_strafe_left | yes | None | 3.32 | -7.52 | 0.00 | n/a | 0.00 | 0.94 |
| headless_side_left_171011_rate0p45 | 11a_inplace_360_cw | yes | None | 16.02 | -351.15 | -411.84 | 0.853 | 0.00 | 0.12 |
| headless_side_left_171011_rate0p45 | 11b_inplace_360_ccw | no | timeout | 26.00 | 108.86 | 669.16 | 0.163 | 19.60 | 0.08 |
| headless_side_left_171011_rate0p45 | 12a_front_point_pivot_cw90 | no | timeout | 10.00 | -55.33 | -224.48 | 0.246 | 7.38 | 0.08 |
| headless_side_left_171011_rate0p45 | 12b_rear_point_pivot_ccw90 | yes | None | 4.50 | 83.43 | 99.01 | 0.843 | 0.04 | 0.19 |

## Four-paw support quality at P4 and held poses (raw and causal 4-tick filtered)

Criteria: each paw ≥5% body weight and total foot support ≥80% body weight; strict 2 s dwell = 100 consecutive filtered ticks. SIT reports foot-only plus SIT-specific front-paw/seat support separately.

| Run | Pose segment | Target | Success | Ticks | Filtered all4 frac | Raw all4 frac | Longest filt all4 ticks | Longest raw ticks | Strict 4p 2s filt | Loaded hist filtered [0..4] | SIT front/seat |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| main_back_171003_0p675 | recovery_stand_ready | STAND | yes | 50 | 0.820 | 0.820 | 31 | 32 | no | [0, 1, 0, 5, 44] | n/a |
| main_back_171003_0p675 | 13_pose_sit_final | SIT | yes | 123 | 0.943 | 0.902 | 116 | 88 | yes | [0, 0, 6, 1, 116] | front 0.976 / total+seat 1.000 / dwell yes |
| main_back_171003_0p675 | 14_pose_low_final | LOW | yes | 169 | 0.982 | 0.947 | 164 | 155 | yes | [0, 0, 0, 3, 166] | n/a |
| main_side_right_171022_0p675 | recovery_stand_ready | STAND | yes | 42 | 0.833 | 0.714 | 26 | 24 | no | [0, 0, 0, 6, 36] | n/a |
| main_side_right_171022_0p675 | 13_pose_sit_final | SIT | yes | 120 | 0.925 | 0.925 | 111 | 111 | yes | [0, 0, 0, 9, 111] | front 1.000 / total+seat 0.983 / dwell yes |
| main_side_right_171022_0p675 | 14_pose_low_final | LOW | yes | 182 | 0.962 | 0.912 | 170 | 121 | yes | [0, 0, 3, 4, 175] | n/a |
| main_side_left_171011_0p675 | recovery_stand_ready | STAND | yes | 51 | 0.882 | 0.824 | 34 | 33 | no | [0, 0, 1, 3, 47] | n/a |
| main_side_left_171011_0p675 | 13_pose_sit_final | SIT | yes | 132 | 0.947 | 0.917 | 125 | 97 | yes | [0, 0, 5, 2, 125] | front 0.985 / total+seat 0.962 / dwell yes |
| main_side_left_171011_0p675 | 14_pose_low_final | LOW | yes | 178 | 0.955 | 0.933 | 165 | 165 | yes | [0, 0, 2, 5, 171] | n/a |
| control_back_171003_0p45 | recovery_stand_ready | STAND | yes | 49 | 0.816 | 0.837 | 30 | 32 | no | [0, 0, 1, 4, 44] | n/a |
| control_back_171003_0p45 | 13_pose_sit_final | SIT | yes | 116 | 0.905 | 0.914 | 105 | 106 | yes | [0, 0, 2, 6, 108] | front 1.000 / total+seat 0.966 / dwell yes |
| control_back_171003_0p45 | 14_pose_low_final | LOW | yes | 182 | 0.951 | 0.934 | 169 | 170 | yes | [0, 0, 0, 9, 173] | n/a |
| headless_back_171003_rate0p675 | recovery_stand_ready | STAND | yes | 48 | 0.833 | 0.812 | 30 | 31 | no | [0, 0, 4, 2, 42] | n/a |
| headless_back_171003_rate0p675 | 13_pose_sit_final | SIT | yes | 122 | 0.959 | 0.918 | 117 | 91 | yes | [0, 0, 0, 5, 117] | front 1.000 / total+seat 1.000 / dwell yes |
| headless_back_171003_rate0p675 | 14_pose_low_final | LOW | yes | 194 | 0.964 | 0.897 | 183 | 154 | yes | [0, 0, 3, 3, 188] | n/a |
| headless_back_171003_rate0p45 | recovery_stand_ready | STAND | yes | 48 | 0.812 | 0.812 | 29 | 30 | no | [0, 1, 0, 5, 42] | n/a |
| headless_back_171003_rate0p45 | 13_pose_sit_final | SIT | yes | 122 | 0.959 | 0.934 | 115 | 114 | yes | [0, 0, 0, 5, 117] | front 1.000 / total+seat 1.000 / dwell yes |
| headless_back_171003_rate0p45 | 14_pose_low_final | LOW | yes | 184 | 0.962 | 0.940 | 173 | 169 | yes | [0, 0, 2, 2, 180] | n/a |
| headless_side_right_171022_rate0p675 | recovery_stand_ready | STAND | yes | 54 | 0.833 | 0.796 | 35 | 37 | no | [0, 0, 2, 5, 47] | n/a |
| headless_side_right_171022_rate0p675 | 13_pose_sit_final | SIT | yes | 117 | 0.906 | 0.915 | 106 | 107 | yes | [0, 0, 4, 6, 107] | front 0.991 / total+seat 0.957 / dwell yes |
| headless_side_right_171022_rate0p675 | 14_pose_low_final | LOW | yes | 185 | 0.984 | 0.946 | 174 | 142 | yes | [0, 0, 1, 2, 182] | n/a |
| headless_side_right_171022_rate0p45 | recovery_stand_ready | STAND | yes | 45 | 0.822 | 0.756 | 27 | 25 | no | [0, 2, 1, 3, 39] | n/a |
| headless_side_right_171022_rate0p45 | 13_pose_sit_final | SIT | yes | 120 | 0.917 | 0.925 | 110 | 111 | yes | [0, 0, 4, 5, 111] | front 1.000 / total+seat 0.967 / dwell yes |
| headless_side_right_171022_rate0p45 | 14_pose_low_final | LOW | yes | 206 | 0.976 | 0.927 | 195 | 158 | yes | [0, 0, 0, 4, 202] | n/a |
| headless_side_left_171011_rate0p675 | recovery_stand_ready | STAND | yes | 43 | 0.814 | 0.791 | 24 | 26 | no | [0, 0, 3, 2, 38] | n/a |
| headless_side_left_171011_rate0p675 | 13_pose_sit_final | SIT | yes | 123 | 0.911 | 0.927 | 112 | 114 | yes | [0, 0, 0, 9, 114] | front 1.000 / total+seat 0.967 / dwell yes |
| headless_side_left_171011_rate0p675 | 14_pose_low_final | LOW | yes | 195 | 0.959 | 0.913 | 184 | 144 | yes | [0, 0, 2, 4, 189] | n/a |
| headless_side_left_171011_rate0p45 | recovery_stand_ready | STAND | yes | 44 | 0.818 | 0.795 | 25 | 27 | no | [0, 1, 3, 1, 39] | n/a |
| headless_side_left_171011_rate0p45 | 13_pose_sit_final | SIT | yes | 116 | 0.914 | 0.888 | 106 | 75 | yes | [0, 0, 0, 8, 108] | front 1.000 / total+seat 0.983 / dwell yes |
| headless_side_left_171011_rate0p45 | 14_pose_low_final | LOW | yes | 183 | 0.956 | 0.907 | 171 | 134 | yes | [0, 0, 2, 5, 176] | n/a |

Note: P4 `recovery_stand_ready` exits immediately after the unchanged 25-tick P4 gate (~0.84-1.08 s), so a 2 s strict four-paw dwell is not expected within that short phase; its raw/filtered all-four support fractions, load histograms and longest streaks are reported directly. Held final SIT/LOW phases are longer and also report strict 2 s filtered dwell.


## Handover / transition measurements (stabilize→KEEP_POSE, KEEP_POSE/P4→WALK, etc.)

Full per-window metrics are in `phases/transitions_summary.csv` and `phases/transitions.json`; includes root/COM pose/vel, tilt, foot contact loads/drift, target slew, measured qdot, measured torque/saturation, slip and safety flags.

- **main_back_171003_0p675 / stabilize_final_2s_before_switch** ticks 290..390 (2.02 s): root h mean/min 0.113/0.113 m, tilt max 11.87°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.208 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.001 m/s.
- **main_back_171003_0p675 / dppc_stand** ticks 391..440 (1.00 s): root h mean/min 0.251/0.114 m, tilt max 10.76°, drift max 0.021 m, all4 raw/filt 0.820/0.820, first target delta 0.1067 rad, peak qdot 10.50 rad/s, peak torque ratio 0.511 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.045/0.716 m/s.
- **main_back_171003_0p675 / dppc_first_25_ticks** ticks 391..415 (0.50 s): root h mean/min 0.226/0.114 m, tilt max 10.76°, drift max 0.021 m, all4 raw/filt 0.640/0.640, first target delta 0.1067 rad, peak qdot 10.50 rad/s, peak torque ratio 0.511 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.075/0.716 m/s.
- **main_back_171003_0p675 / p4_to_walk_first_100_ticks** ticks 441..540 (2.00 s): root h mean/min 0.256/0.239 m, tilt max 6.38°, drift max 0.650 m, all4 raw/filt 0.030/0.130, first target delta 0.3548 rad, peak qdot 10.44 rad/s, peak torque ratio 0.569 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.031/0.321 m/s.
- **main_back_171003_0p675 / p4_exit_tick_window** ticks 415..440 (0.52 s): root h mean/min 0.276/0.275 m, tilt max 2.23°, drift max 0.006 m, all4 raw/filt 1.000/1.000, first target delta 0.1067 rad, peak qdot 0.39 rad/s, peak torque ratio 0.221 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.020/0.038 m/s.
- **main_side_right_171022_0p675 / stabilize_final_2s_before_switch** ticks 314..414 (2.02 s): root h mean/min 0.114/0.114 m, tilt max 12.17°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.01 rad/s, peak torque ratio 0.211 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.001 m/s.
- **main_side_right_171022_0p675 / dppc_stand** ticks 415..456 (0.84 s): root h mean/min 0.246/0.115 m, tilt max 10.96°, drift max 0.021 m, all4 raw/filt 0.714/0.833, first target delta 0.1067 rad, peak qdot 11.52 rad/s, peak torque ratio 0.488 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.068/1.547 m/s.
- **main_side_right_171022_0p675 / dppc_first_25_ticks** ticks 415..439 (0.50 s): root h mean/min 0.226/0.115 m, tilt max 10.96°, drift max 0.021 m, all4 raw/filt 0.520/0.720, first target delta 0.1067 rad, peak qdot 11.52 rad/s, peak torque ratio 0.488 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.106/1.547 m/s.
- **main_side_right_171022_0p675 / p4_to_walk_first_100_ticks** ticks 457..556 (2.00 s): root h mean/min 0.257/0.242 m, tilt max 6.37°, drift max 0.651 m, all4 raw/filt 0.010/0.100, first target delta 0.2768 rad, peak qdot 8.82 rad/s, peak torque ratio 0.511 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.035/1.399 m/s.
- **main_side_right_171022_0p675 / p4_exit_tick_window** ticks 431..456 (0.52 s): root h mean/min 0.276/0.275 m, tilt max 3.85°, drift max 0.007 m, all4 raw/filt 0.962/1.000, first target delta 0.1067 rad, peak qdot 0.88 rad/s, peak torque ratio 0.213 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.020/0.057 m/s.
- **main_side_left_171011_0p675 / stabilize_final_2s_before_switch** ticks 319..419 (2.02 s): root h mean/min 0.114/0.114 m, tilt max 11.89°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.214 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.000 m/s.
- **main_side_left_171011_0p675 / dppc_stand** ticks 420..470 (1.02 s): root h mean/min 0.252/0.115 m, tilt max 10.69°, drift max 0.021 m, all4 raw/filt 0.824/0.882, first target delta 0.1067 rad, peak qdot 9.84 rad/s, peak torque ratio 0.474 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.056/1.664 m/s.
- **main_side_left_171011_0p675 / dppc_first_25_ticks** ticks 420..444 (0.50 s): root h mean/min 0.226/0.115 m, tilt max 10.69°, drift max 0.021 m, all4 raw/filt 0.640/0.760, first target delta 0.1067 rad, peak qdot 9.84 rad/s, peak torque ratio 0.474 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.106/1.664 m/s.
- **main_side_left_171011_0p675 / p4_to_walk_first_100_ticks** ticks 471..570 (2.00 s): root h mean/min 0.259/0.246 m, tilt max 5.72°, drift max 0.644 m, all4 raw/filt 0.070/0.220, first target delta 0.3047 rad, peak qdot 9.41 rad/s, peak torque ratio 0.516 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.028/0.238 m/s.
- **main_side_left_171011_0p675 / p4_exit_tick_window** ticks 445..470 (0.52 s): root h mean/min 0.276/0.276 m, tilt max 2.33°, drift max 0.011 m, all4 raw/filt 1.000/1.000, first target delta 0.1067 rad, peak qdot 0.44 rad/s, peak torque ratio 0.235 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.015/0.038 m/s.
- **control_back_171003_0p45 / stabilize_final_2s_before_switch** ticks 296..396 (2.02 s): root h mean/min 0.113/0.113 m, tilt max 11.89°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.208 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.000 m/s.
- **control_back_171003_0p45 / dppc_stand** ticks 397..445 (0.98 s): root h mean/min 0.251/0.114 m, tilt max 10.77°, drift max 0.021 m, all4 raw/filt 0.837/0.816, first target delta 0.1067 rad, peak qdot 10.33 rad/s, peak torque ratio 0.510 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.052/1.634 m/s.
- **control_back_171003_0p45 / dppc_first_25_ticks** ticks 397..421 (0.50 s): root h mean/min 0.226/0.114 m, tilt max 10.77°, drift max 0.021 m, all4 raw/filt 0.680/0.640, first target delta 0.1067 rad, peak qdot 10.33 rad/s, peak torque ratio 0.510 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.090/1.634 m/s.
- **control_back_171003_0p45 / p4_to_walk_first_100_ticks** ticks 446..545 (2.00 s): root h mean/min 0.257/0.238 m, tilt max 7.07°, drift max 0.657 m, all4 raw/filt 0.050/0.150, first target delta 0.3345 rad, peak qdot 8.60 rad/s, peak torque ratio 0.530 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.031/0.264 m/s.
- **control_back_171003_0p45 / p4_exit_tick_window** ticks 420..445 (0.52 s): root h mean/min 0.277/0.277 m, tilt max 2.05°, drift max 0.011 m, all4 raw/filt 1.000/1.000, first target delta 0.1067 rad, peak qdot 0.67 rad/s, peak torque ratio 0.221 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.019/0.039 m/s.
- **headless_back_171003_rate0p675 / stabilize_final_2s_before_switch** ticks 295..395 (2.02 s): root h mean/min 0.113/0.113 m, tilt max 11.85°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.208 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.000 m/s.
- **headless_back_171003_rate0p675 / dppc_stand** ticks 396..443 (0.96 s): root h mean/min 0.249/0.114 m, tilt max 10.73°, drift max 0.022 m, all4 raw/filt 0.812/0.833, first target delta 0.1067 rad, peak qdot 11.43 rad/s, peak torque ratio 0.508 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.040/0.584 m/s.
- **headless_back_171003_rate0p675 / dppc_first_25_ticks** ticks 396..420 (0.50 s): root h mean/min 0.225/0.114 m, tilt max 10.73°, drift max 0.022 m, all4 raw/filt 0.640/0.680, first target delta 0.1067 rad, peak qdot 11.43 rad/s, peak torque ratio 0.508 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.068/0.584 m/s.
- **headless_back_171003_rate0p675 / p4_to_walk_first_100_ticks** ticks 444..543 (2.00 s): root h mean/min 0.256/0.238 m, tilt max 6.27°, drift max 0.654 m, all4 raw/filt 0.020/0.110, first target delta 0.3210 rad, peak qdot 12.08 rad/s, peak torque ratio 0.522 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.033/0.413 m/s.
- **headless_back_171003_rate0p675 / p4_exit_tick_window** ticks 418..443 (0.52 s): root h mean/min 0.275/0.275 m, tilt max 1.94°, drift max 0.009 m, all4 raw/filt 1.000/1.000, first target delta 0.1067 rad, peak qdot 0.50 rad/s, peak torque ratio 0.271 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.016/0.033 m/s.
- **headless_back_171003_rate0p45 / stabilize_final_2s_before_switch** ticks 290..390 (2.02 s): root h mean/min 0.113/0.113 m, tilt max 11.87°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.208 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.001 m/s.
- **headless_back_171003_rate0p45 / dppc_stand** ticks 391..438 (0.96 s): root h mean/min 0.250/0.114 m, tilt max 10.76°, drift max 0.021 m, all4 raw/filt 0.812/0.812, first target delta 0.1067 rad, peak qdot 10.50 rad/s, peak torque ratio 0.511 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.046/0.716 m/s.
- **headless_back_171003_rate0p45 / dppc_first_25_ticks** ticks 391..415 (0.50 s): root h mean/min 0.226/0.114 m, tilt max 10.76°, drift max 0.021 m, all4 raw/filt 0.640/0.640, first target delta 0.1067 rad, peak qdot 10.50 rad/s, peak torque ratio 0.511 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.075/0.716 m/s.
- **headless_back_171003_rate0p45 / p4_to_walk_first_100_ticks** ticks 439..538 (2.00 s): root h mean/min 0.255/0.240 m, tilt max 6.44°, drift max 0.645 m, all4 raw/filt 0.020/0.100, first target delta 0.3502 rad, peak qdot 8.46 rad/s, peak torque ratio 0.586 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.031/0.323 m/s.
- **headless_back_171003_rate0p45 / p4_exit_tick_window** ticks 413..438 (0.52 s): root h mean/min 0.276/0.275 m, tilt max 2.33°, drift max 0.006 m, all4 raw/filt 1.000/1.000, first target delta 0.1067 rad, peak qdot 0.39 rad/s, peak torque ratio 0.210 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.020/0.038 m/s.
- **headless_side_right_171022_rate0p675 / stabilize_final_2s_before_switch** ticks 314..414 (2.02 s): root h mean/min 0.114/0.114 m, tilt max 12.18°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.01 rad/s, peak torque ratio 0.211 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.001 m/s.
- **headless_side_right_171022_rate0p675 / dppc_stand** ticks 415..468 (1.08 s): root h mean/min 0.254/0.115 m, tilt max 10.97°, drift max 0.021 m, all4 raw/filt 0.796/0.833, first target delta 0.1067 rad, peak qdot 11.45 rad/s, peak torque ratio 0.488 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.045/1.476 m/s.
- **headless_side_right_171022_rate0p675 / dppc_first_25_ticks** ticks 415..439 (0.50 s): root h mean/min 0.226/0.115 m, tilt max 10.97°, drift max 0.021 m, all4 raw/filt 0.560/0.640, first target delta 0.1067 rad, peak qdot 11.45 rad/s, peak torque ratio 0.488 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.087/1.476 m/s.
- **headless_side_right_171022_rate0p675 / p4_to_walk_first_100_ticks** ticks 469..568 (2.00 s): root h mean/min 0.258/0.247 m, tilt max 6.37°, drift max 0.651 m, all4 raw/filt 0.030/0.140, first target delta 0.2575 rad, peak qdot 9.42 rad/s, peak torque ratio 0.484 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.032/0.518 m/s.
- **headless_side_right_171022_rate0p675 / p4_exit_tick_window** ticks 443..468 (0.52 s): root h mean/min 0.278/0.277 m, tilt max 1.49°, drift max 0.011 m, all4 raw/filt 1.000/1.000, first target delta 0.1067 rad, peak qdot 0.60 rad/s, peak torque ratio 0.287 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.015/0.041 m/s.
- **headless_side_right_171022_rate0p45 / stabilize_final_2s_before_switch** ticks 314..414 (2.02 s): root h mean/min 0.114/0.114 m, tilt max 12.25°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.01 rad/s, peak torque ratio 0.210 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.001 m/s.
- **headless_side_right_171022_rate0p45 / dppc_stand** ticks 415..459 (0.90 s): root h mean/min 0.247/0.115 m, tilt max 11.04°, drift max 0.021 m, all4 raw/filt 0.756/0.822, first target delta 0.1067 rad, peak qdot 9.80 rad/s, peak torque ratio 0.485 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.040/0.484 m/s.
- **headless_side_right_171022_rate0p45 / dppc_first_25_ticks** ticks 415..439 (0.50 s): root h mean/min 0.226/0.115 m, tilt max 11.04°, drift max 0.021 m, all4 raw/filt 0.560/0.680, first target delta 0.1067 rad, peak qdot 9.80 rad/s, peak torque ratio 0.485 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.063/0.484 m/s.
- **headless_side_right_171022_rate0p45 / p4_to_walk_first_100_ticks** ticks 460..559 (2.00 s): root h mean/min 0.257/0.239 m, tilt max 6.31°, drift max 0.651 m, all4 raw/filt 0.030/0.140, first target delta 0.3084 rad, peak qdot 9.84 rad/s, peak torque ratio 0.516 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.034/0.284 m/s.
- **headless_side_right_171022_rate0p45 / p4_exit_tick_window** ticks 434..459 (0.52 s): root h mean/min 0.274/0.273 m, tilt max 2.64°, drift max 0.005 m, all4 raw/filt 0.962/1.000, first target delta 0.1067 rad, peak qdot 0.69 rad/s, peak torque ratio 0.300 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.018/0.084 m/s.
- **headless_side_left_171011_rate0p675 / stabilize_final_2s_before_switch** ticks 320..420 (2.02 s): root h mean/min 0.114/0.114 m, tilt max 11.90°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.214 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.000 m/s.
- **headless_side_left_171011_rate0p675 / dppc_stand** ticks 421..463 (0.86 s): root h mean/min 0.246/0.115 m, tilt max 10.70°, drift max 0.021 m, all4 raw/filt 0.791/0.814, first target delta 0.1067 rad, peak qdot 11.73 rad/s, peak torque ratio 0.474 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.053/1.028 m/s.
- **headless_side_left_171011_rate0p675 / dppc_first_25_ticks** ticks 421..445 (0.50 s): root h mean/min 0.226/0.115 m, tilt max 10.70°, drift max 0.021 m, all4 raw/filt 0.640/0.680, first target delta 0.1067 rad, peak qdot 11.73 rad/s, peak torque ratio 0.474 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.082/1.028 m/s.
- **headless_side_left_171011_rate0p675 / p4_to_walk_first_100_ticks** ticks 464..563 (2.00 s): root h mean/min 0.259/0.244 m, tilt max 7.38°, drift max 0.646 m, all4 raw/filt 0.040/0.170, first target delta 0.3224 rad, peak qdot 9.75 rad/s, peak torque ratio 0.529 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.039/0.470 m/s.
- **headless_side_left_171011_rate0p675 / p4_exit_tick_window** ticks 438..463 (0.52 s): root h mean/min 0.275/0.273 m, tilt max 3.48°, drift max 0.011 m, all4 raw/filt 1.000/0.923, first target delta 0.1067 rad, peak qdot 0.60 rad/s, peak torque ratio 0.216 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.020/0.055 m/s.
- **headless_side_left_171011_rate0p45 / stabilize_final_2s_before_switch** ticks 319..419 (2.02 s): root h mean/min 0.114/0.114 m, tilt max 11.89°, drift max 0.000 m, all4 raw/filt 1.000/1.000, first target delta 0.0000 rad, peak qdot 0.00 rad/s, peak torque ratio 0.214 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.000/0.000 m/s.
- **headless_side_left_171011_rate0p45 / dppc_stand** ticks 420..463 (0.88 s): root h mean/min 0.247/0.115 m, tilt max 10.69°, drift max 0.021 m, all4 raw/filt 0.795/0.818, first target delta 0.1067 rad, peak qdot 9.84 rad/s, peak torque ratio 0.474 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.058/1.660 m/s.
- **headless_side_left_171011_rate0p45 / dppc_first_25_ticks** ticks 420..444 (0.50 s): root h mean/min 0.226/0.115 m, tilt max 10.69°, drift max 0.021 m, all4 raw/filt 0.640/0.680, first target delta 0.1067 rad, peak qdot 9.84 rad/s, peak torque ratio 0.474 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.097/1.660 m/s.
- **headless_side_left_171011_rate0p45 / p4_to_walk_first_100_ticks** ticks 464..563 (2.00 s): root h mean/min 0.257/0.239 m, tilt max 6.65°, drift max 0.658 m, all4 raw/filt 0.060/0.150, first target delta 0.3393 rad, peak qdot 9.99 rad/s, peak torque ratio 0.552 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.030/0.165 m/s.
- **headless_side_left_171011_rate0p45 / p4_exit_tick_window** ticks 438..463 (0.52 s): root h mean/min 0.275/0.275 m, tilt max 2.59°, drift max 0.009 m, all4 raw/filt 1.000/0.962, first target delta 0.1067 rad, peak qdot 0.84 rad/s, peak torque ratio 0.247 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.017/0.068 m/s.
- **recovery_c03_right_headless / whole_episode_fallback** ticks 0..2000 (40.02 s): root h mean/min 0.134/0.134 m, tilt max 85.26°, drift max 0.168 m, all4 raw/filt 0.000/0.000, first target delta nan rad, peak qdot 19.00 rad/s, peak torque ratio 0.459 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.003/1.336 m/s.
- **recovery_c03_right_rendered_optional / whole_episode_fallback** ticks 0..33 (0.68 s): root h mean/min 0.139/0.134 m, tilt max 85.26°, drift max 0.166 m, all4 raw/filt 0.000/0.000, first target delta nan rad, peak qdot 19.00 rad/s, peak torque ratio 0.459 (measured motor_torque (observation-only R1.3 extra telemetry)), slip mean/max 0.212/1.336 m/s.

## Continuity checks (walk↔pose handovers; no control modification)

- main_back_171003_0p675: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- main_side_right_171022_0p675: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- main_side_left_171011_0p675: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- control_back_171003_0p45: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- headless_back_171003_rate0p675: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- headless_back_171003_rate0p45: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- headless_side_right_171022_rate0p675: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- headless_side_right_171022_rate0p45: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- headless_side_left_171011_rate0p675: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- headless_side_left_171011_rate0p45: all_ok=True, keep_entries=2, walk_entries=1, pose_to_walk_checked=True, walk_to_pose_checked=True.
- recovery_c03_right_headless: all_ok=True, keep_entries=0, walk_entries=0, pose_to_walk_checked=False, walk_to_pose_checked=False.
- recovery_c03_right_rendered_optional: all_ok=True, keep_entries=0, walk_entries=0, pose_to_walk_checked=False, walk_to_pose_checked=False.

## Paired controls and render/headless comparisons

### Rate paired comparison (same fixture, pose actor and mode; only 11a/11b requested rate differs)

| Fixture | Mode | Main 0.675 outcome | Control 0.45 outcome | Main 11a / 11b success | Control 11a / 11b success | Main 11b measured/deliv deg | Control 11b measured/deliv deg | Early trajectory divergence (state >1e-4 first tick) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| back_171003 | headless | success | success | yes / yes | yes / yes | 351.47 / 398.56 | 350.91 / 405.14 | 3 |
| side_right_171022 | headless | success | success | yes / yes | yes / yes | 350.91 / 398.56 | 350.92 / 400.50 | 27 |
| side_left_171011 | headless | success | benign_timeout_not_ready | yes / yes | yes / no | 350.94 / 409.38 | 108.86 / 669.16 | 40 |
| back_171003 | rendered | success | benign_timeout_not_ready | yes / yes | yes / no | 350.84 / 393.14 | 161.68 / 669.16 | 3 |

### Render vs headless (same fixture, rate and frozen initial state)

| Fixture | Rate | Rendered outcome | Headless outcome | Rendered sim s | Headless sim s | Initial state max diff (q/pos) | Early divergence first tick >1e-4 |
| --- | ---: | --- | --- | ---: | ---: | --- | --- |
| back_171003 | 0.675 | success | success | 66.22 | 67.30 | q 1.1920928955078125e-07 / pos 1.6298145055770874e-09 | 3 |
| side_right_171022 | 0.675 | success | success | 66.66 | 66.88 | q 2.980232238769531e-07 / pos 6.309710443019867e-08 | 73 |
| side_left_171011 | 0.675 | success | success | 67.82 | 67.32 | q 3.5762786865234375e-07 / pos 1.1362135410308838e-07 | 21 |
| back_171003 | 0.45 | benign_timeout_not_ready | success | 94.34 | 78.08 | q 1.1920928955078125e-07 / pos 2.7939677238464355e-09 | 3 |

### Historical reference (R1.2/R1.3; different posing actor and/or rate)

| Reference | Description | Strict success | Outcome / end | Sim s | WALK ok | 11a/11b results |
| --- | --- | --- | --- | ---: | --- | --- |
| R1.3_rendered_back_C02A_0p45 | R1.3 rendered back_171003: C02 Arm A pose + 0.45 rate | no | benign_timeout_not_ready / strict_script_failure | 93.68 | 8/10 | 11a_inplace_360_cw:ok cov=351.13° dur=16.50s; 11b_inplace_360_ccw:timeout cov=73.75° dur=n/as |
| R1.3_matched_headless_back_C02A_0p45 | R1.3 matched headless back: C02 Arm A pose + 0.45 rate | yes | success / END | 76.84 | 10/10 | 11a_inplace_360_cw:ok cov=351.07° dur=16.48s; 11b_inplace_360_ccw:ok cov=351.07° dur=15.46s |
| R1.2_headless_back_oldDPPC_0p45 | R1.2 headless back: old DPPC pose + 0.45 rate | yes | success / END | 78.30 | 10/10 | 11a_inplace_360_cw:ok cov=351.02° dur=16.60s; 11b_inplace_360_ccw:ok cov=351.21° dur=15.70s |
| R1.2_headless_side_right_oldDPPC_0p45 | R1.2 headless side_right: old DPPC pose + 0.45 rate | yes | success / END | 77.24 | 10/10 | 11a_inplace_360_cw:ok cov=350.96° dur=16.06s; 11b_inplace_360_ccw:ok cov=350.93° dur=15.68s |
| R1.2_rendered_side_right_oldDPPC_0p45 | R1.2 rendered side_right: old DPPC pose + 0.45 rate (recovery start rejected after WAIT 12.14 s) | no | benign_timeout_not_ready / unsupported_recovery_start_after_bounded_wait | 12.14 | 0/0 |  |

## Stage A — recovery start audit (C03 clips + references)

- Valid source initial state: **True**; classifier class `side_right`; dispatch wrong: False; DPPC activated in any C03 right clip: **False**; integration bug proven: **False**.
- 0.667 s B/C video: genuine terminal R2 severe_base_head at recovery tick 33 (head/aux contact 666.88 N > 589.35 N threshold); recorder stops at genuine terminal outcome, not an encoder/camera truncation
- 40 s A video: valid-state recovery timeout_not_stable_guard (recovery actor did not achieve stable guard within 40 s; no R2 flags; belly-down/roll events but no safe completion); benign timeout, not a DPPC failure because DPPC never activated
- Render/headless sensitivity: Same fixture, actor and reset initial state; A/B outcomes flip between rendered and headless runs (A rendered timeout vs A headless terminal severe_base_head; B rendered terminal severe_base_head vs B headless timeout), showing near-boundary dynamics sensitivity; C terminal in both.
- Source reference: v16 R3.5 side_right policy card already reports 2/54 valid-start severe_base_head rollover failures (max 630.8 N), consistent with the observed source-actor failure mode.

| Arm | Mode | Outcome | End reason | Sim s | Last valid tick | Termination tick | Flag/gate | DPPC activated |
| --- | --- | --- | --- | ---: | ---: | ---: | --- | --- |
| A | rendered | benign_timeout_not_ready | recovery_timeout_not_stable_guard | 40.00 | 1999 | 2000 | timeout_not_stable_guard | False |
| A | headless | terminal_unsafe | recovery_failed:r2_predicate_failed | 0.66 | 32 | 33 | r2_predicate_failed | False |
| B | rendered | terminal_unsafe | recovery_failed:r2_predicate_failed | 0.66 | 32 | 33 | r2_predicate_failed | False |
| B | headless | benign_timeout_not_ready | recovery_timeout_not_stable_guard | 40.00 | 1999 | 2000 | timeout_not_stable_guard | False |
| C | rendered | terminal_unsafe | recovery_failed:r2_predicate_failed | 0.66 | 32 | 33 | r2_predicate_failed | False |
| C | headless | terminal_unsafe | recovery_failed:r2_predicate_failed | 0.66 | 32 | 33 | r2_predicate_failed | False |
- Full audit detail: `forensic/recovery_start_audit.md` / `.json`; C03 T4 all-case overview: `forensic/c03_t4_results_overview.json`.

## Adapter / CPU parity and unit tests

- C03 wrapper vs exact native DPPC03KeepPoseAdapter: all_pass=True, checks=32; first-tick and 20 consecutive ticks on captured B T4 trace; archived probe obs/target match; limiter step exact 0.1066666667 rad/tick; no stale limiter reset; anchor non-alias; previous-action applied-target channel exact.
- WALK DPVC native vs v17 adapter parity: all_pass=True; pure yaw DPVC F/R ±0.135 m/s at 0.675 and ±0.09 m/s at 0.45 exact; captured R1.3 ticks pass.
- CPU unit tests: all_pass=True, n=52; includes finite signed rotation wrap, rate override only turns, DPVC mapping, continuity and audit checks.
- Live preflight: all_pass=True.

## Video verification

| Video | Role | Required | Status | SHA-256 | Frames | Duration s | Sim s | Diff s | Checks |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `back_recovery_full_sequence.mp4` | main_rendered | yes | SUCCESS | `05d98eccb6a2c026…` | 1987 | 66.234 | 66.22 | 0.014 | True |
| `side_right_171022_full_sequence.mp4` | main_rendered | yes | SUCCESS | `fe5e7621b6a26410…` | 2000 | 66.667 | 66.66 | 0.007 | True |
| `side_left_171011_full_sequence.mp4` | main_rendered | yes | SUCCESS | `0f662a56f63224dc…` | 2035 | 67.834 | 67.82 | 0.014 | True |
| `back_171003_0p45_control.mp4` | paired_control | no | FAILED/PARTIAL | `7b7127f6f5fa83be…` | 2831 | 94.367 | 94.34 | 0.027 | True |
| `fresh_c03_right_recovery_diagnostic.mp4` | optional_recovery_regression | no | FAILED/PARTIAL | `e23e856cde30412f…` | 20 | 0.667 | 0.66 | 0.007 | True |

## Plots and raw telemetry

- Yaw plots: `main_back_171003_0p675_turns.png`, `main_side_right_171022_0p675_turns.png`, `main_side_left_171011_0p675_turns.png`, `control_back_171003_0p45_turns.png`, `headless_back_171003_rate0p675_turns.png`, `headless_back_171003_rate0p45_turns.png`, `headless_side_right_171022_rate0p675_turns.png`, `headless_side_right_171022_rate0p45_turns.png`, `headless_side_left_171011_rate0p675_turns.png`, `headless_side_left_171011_rate0p45_turns.png`, `recovery_c03_right_headless_turns.png`, `recovery_c03_right_rendered_optional_turns.png`, `turn_summary.png` under `plots/`.
- Raw traces per case: `traces/` (NPZ: base trace, extra session telemetry with measured torque/contact/velocities, C03 keep-adapter observations/actions/targets, WALK 49-D obs/action/delivered logs).
- Metrics/phases CSVs: `metrics/per_case_summary.csv`, `metrics/four_paw_quality.csv`, `phases/all_phases.csv`, `phases/walk_segments.csv`, `phases/turns_and_pivots.csv`, `phases/transitions_summary.csv`.

## Budget, assumptions, missing/skipped

- Ledger cap 1200 s; used 800.0 s; remaining 400.0 s; failed launches 0; unclosed jobs [].
- No training, PPO, SFT, policy substitution beyond the two frozen interventions, no extra smoothing/posture controller/teleport, no registry promotion. All experiment artifacts were written under v17; one disclosed exception: inherited parent `TMPDIR` caused transient Isaac USD staging temp dirs under `v16/.tmp` (14 dirs/42 files, touched lock), all listed in `audits/external_temp_cleanup.json` and removed at close; no v14/v15/v16 experiment/source/checkpoint/artifact file changed, and r15 now forces all temp/cache paths inside v17.
- Previous v17 snapshot unchanged=True (checked 765 files); external expected hashes OK=True.
- Close audit all_pass=True; checks: `{"base_protocol_unchanged_copy_hash_ok": true, "cpu_parity_c03_all_pass": true, "cpu_parity_walk_all_pass": true, "cpu_unit_tests_all_pass": true, "default_registry_unchanged_hashes_ok": true, "external_expected_hashes_ok": true, "external_temp_staging_disclosed_and_cleaned": true, "gpu_preflight_all_pass": true, "ledger_no_unclosed_jobs": true, "ledger_within_cap": true, "manifest_frozen_matches_config_copy": true, "no_active_gpu_compute_apps": true, "no_active_tmp_marker": true, "previous_v17_snapshot_unchanged": true, "video_verification_existing_all_ok": true}`.
- Skipped/not run by design: no extra randomized search; no replacement valid right-side fixture beyond the predeclared paired main side_right_171022; no recovery policy retraining or predicate relaxation. See actual executed list above for any budget-skipped stage/case.

## Deliverables in output/V17_SWITCH_R01_5/

- `FINAL_REPORT.md`, `PROGRESS.md`, `EXPERIMENT_LOG.md`, `state.json`, `resource_ledger.jsonl`, `RUN_COMMANDS.md`
- `manifest_frozen.json` (+.sha256), `protocol_frozen_base_r12.json` (+.sha256), `case_manifest.json`, `COMPONENT_PROVENANCE.md`, `REPRODUCIBILITY_AUDIT.md`
- `forensic/recovery_start_audit.json`, `forensic/recovery_start_audit.md`, `forensic/c03_t4_results_overview.json`
- `audits/`: unit tests, parity C03/WALK, CPU/live preflight, code provenance, audit at close, failed invocations
- `cases/results.json`, `events/*` per-case event CSVs, `metrics/*`, `phases/*`, `continuity/*`, `traces/*`, `plots/*`, `videos/*` including provenance/verification
