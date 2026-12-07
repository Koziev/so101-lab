# AutoH2 v2 — Stage 1 execution report (M1 passed, M2 blocked)

**Date:** 2026-12-06  
**Protocol:** `autoh2_v2-stage1-r4` (frozen)  
**Approved protocol manifest:** `ecf450c9f915d75ae3e7336f09b8c58ebdb03d55b5e24096bc3e9c0506bacd74`  
**Supervisor status:** `BLOCKED`  
**Gate:** `M2`  
**Highest passed milestone:** **M1**  
**M2:** **not passed** — blocker reached  
**M1 validation batch:** `m1_validation_20261206T153625Z` (3/3 fresh trials passed)

No walking claim is made. No M2 validation batch was opened or cherry-picked.

---

## 1. M1 — unsupported 30 s standing: PASSED

The M1 validation batch contained exactly three fresh, sequential 30 s trials
with identical controller code/config, protocol, model/assets, timestep,
settle duration, evaluation duration and initialization hash.

| Trial | Passed | Duration | Height min | Roll max | Pitch max | Both feet loaded | Pelvis drift | Foot drift | Video |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `m1_val_001` | **yes** | 30.0 s | 0.9551 H0 | 0.337° | 1.544° | 96.97% | 18.92 mm | 5.44 mm | `artifacts/trials/m1_val_001/videos/front.mp4`, `side.mp4` |
| `m1_val_002` | **yes** | 30.0 s | 0.9551 H0 | 0.337° | 1.544° | 96.97% | 18.92 mm | 5.44 mm | `artifacts/trials/m1_val_002/videos/front.mp4`, `side.mp4` |
| `m1_val_003` | **yes** | 30.0 s | 0.9551 H0 | 0.337° | 1.544° | 96.97% | 18.92 mm | 5.44 mm | `artifacts/trials/m1_val_003/videos/front.mp4`, `side.mp4` |

All mandatory M1 criteria passed:

- 30.0 s measured, 7200/7200 samples at 1/240 s.
- Roll/pitch far below 10°; pelvis height above 0.85 H0.
- Pelvis drift 18.92 mm < 100 mm.
- Both feet loaded 96.97% of the interval (threshold 95%); longest unloaded
  interval 0.1125 s at ≈8.17–8.28 s.
- No sustained foot slip; maximum foot drift 5.44 mm < 30 mm.
- No falls, no non-foot contacts, no actuator position/velocity/effort
  violations.
- Videos: 900 frames per view, 30.0 s, H.264/yuv420p, verified.

### M1 secondary objectives (reported, not mandatory)

For `m1_val_001` (identical for all three):

| Secondary objective | Result |
|---|---|
| Foot-load symmetry | mean left load fraction 0.481, std 0.143, range 0–1 |
| Ankle saturation | right ankle pitch 356 steps, left ankle pitch 222, left ankle roll 81, right ankle roll 13; overall saturation 9.29% of steps |
| Pelvis drift | 18.92 mm |
| Foot slip/drift | 5.44 mm maximum |
| Postural oscillation | roll ≤0.337°, pitch ≤1.544° |

A static +6 mm lateral pelvis offset was tested (`m1_tuning_005`): it improved
both-feet-loaded to 98.46% and mean load fraction to 0.513, but increased
ankle-roll saturation (right 152, left 84) and load oscillation. It was not
selected because ankle-roll authority is needed for M2. A slow integral lateral
load-shift controller (`m1_tuning_002`) was unstable (both-loaded fraction
12.7%, saturation 75%) and was rejected. The baseline pose was retained.

**M1 checkpoint:** `artifacts/checkpoints/M1/checkpoint.json`  
It includes the exact controller snapshot used by the three validation trials
(controller code SHA-256 `15229d2b01c9c227e8c014476617749156a9fdf5763bebf764018d154d21a372`),
the three result files, config hash, state snapshot and plot/video paths.

---

## 2. M2 — lateral load transfer: BLOCKED, not passed

### 2.1 What was attempted

The original M2 controller used a quasi-static lateral pelvis trajectory with
both feet fixed. Initial 30 s attempt (`m2_tuning_001`) fell at 7.81 s. A
controller bug was found: `return_left/right` segments had direction `0`, so
the lateral reference jumped to zero instead of returning smoothly. Fixing
that (`m2_tuning_002`) produced a stable 10 s trial but still failed `no_swing`
and the 85% load holds.

A bounded sweep of physically meaningful mechanisms followed:

- lateral shift magnitude and timing;
- base roll and waist-roll compensation;
- differential target-foot height (leg extension/load bias);
- initial lateral offset;
- stance width, including **narrower** stances (0.065–0.08 m) not tried in the
  first pass;
- target-foot roll;
- measured-load force feedback (proportional/integral);
- PyBullet position-gain / velocity-gain variations;
- measured roll-rate and COM-velocity damping injected into the lateral
  reference;
- torque-mode PD + gravity compensation;
- deeper crouch (base-height margin −0.06 / −0.09 m);
- waist-roll reaction-mass feedback driven by measured roll rate.

Representative results (10 s screening trials; all preserved). The decisive
column is the **best pointwise 0.5 s interval** in which the target load is
continuously ≥85% and the opposite foot is continuously in contact — this is
what the evaluator actually requires:

| Trial | Configuration | Best pointwise 0.5 s target-hold | Hold-phase mean (target side) | Max continuous foot loss | Loaded-ankle roll saturation | Outcome |
|---|---|---:|---:|---:|---:|---|
| `m2_tuning_002` | return fix, lateral 0.065 | 0.393 | 0.716 | 0.117 s | 64/62 steps | no 85% hold |
| `m2_scan_N` | lateral 0.03, waist 8° | 0.741 | 0.738 | 0.050 s | R 55% | contact OK, load short |
| `m2_scan_Q` | lateral 0.04, waist 12° | 0.719 | 0.792 | 0.167 s | L 17% | load short, contact lost |
| `m2_scan_AE` | stance 0.08, lateral 0.04, waist 12° | **0.768** | **0.816** | 0.217 s | L 11%, R 40% | best pointwise; fails |
| `m2_scan_AF` | stance 0.065, lateral 0.04, waist 12° | 0.383 | 0.846 | 0.504 s | R 40% | mean high, foot unloads |
| `m2_scan_AI` | stance 0.08, pgain 1.0, vgain 1.0 | 0.719 | 0.804 | 0.342 s | L 31% | damping helped mean, not hold |
| `m2_scan_AR` | stance 0.07, crouch −0.06 | 0.546 | 0.831 | 0.421 s | L 15%, R 30% | worse oscillation |
| `m2_scan_AM` | stance 0.08, lateral 0.045, roll-damp | 0.000 | — | fall (roll 180°) | — | fell |
| `m2_scan_AS` / `AT` | stance 0.08, waist reaction-mass gain 0.05 / 0.15 | 0.000 | — | fall (roll 108° / 111°) | — | fell |

The best pointwise hold is **0.768**, about 8 percentage points short of 0.85.
The hold-phase *mean* on the target side can reach 0.82–0.85 (AE 0.816;
AF 0.846; AR 0.831), and a 0.5 s window mean as high as 0.866 was observed,
but only by allowing the opposite foot to unload intermittently, which the
evaluator rejects (`no_swing` and the per-sample hold mask). The pointwise
requirement is the binding one.

### 2.2 Evidence paths

- `artifacts/trials/m2_tuning_001/` — original 30 s failure.
- `artifacts/trials/m2_tuning_002/` — return-bug fix, 10 s.
- `artifacts/trials/m2_scan_N/` — clean-contact low-load attempt (`no_swing`
  passes at exactly 0.050 s; load short).
- `artifacts/trials/m2_scan_Q/` — best nominal-stance left hold.
- `artifacts/trials/m2_scan_AE/` — best pointwise 0.5 s hold (0.768) and
  narrow-stance evidence; diagnostic plots in `plots/` (COM/CoP/support,
  attitude/height, foot load/clearance, joint tracking/saturation, drift).
- `artifacts/trials/m2_scan_AF/` — narrowest stance; highest phase mean
  (0.846) but the opposite foot unloads.
- `artifacts/trials/m2_scan_AI/`, `..._AR/`, `..._AM/` — damping/crouch
  attempts (AM fell).
- `artifacts/trials/m2_scan_AS/`, `..._AT/` — waist reaction-mass attempts
  (both fell).
- `artifacts/trials/m2_scan_Q_video/` — representative failure video:
  `videos/front.mp4`, `videos/side.mp4` (300 frames, 10.0 s each, verified);
  contact sheets in `plots/`.
- All other `artifacts/trials/m2_scan_*` candidates are preserved.

### 2.3 Diagnosis and blocker

The blocker is a **contact/actuator margin at the 85% load split**, not a
simple command-gain shortfall:

1. At ~85% target load the unloaded foot is loaded near its *inner* tipping
   edge. The foot sole is ~8.5 cm wide and the ankle is at its medial edge,
   so the margin between the 85% combined CoP and the unloaded foot's local
   tipping line is only a few millimetres. Telemetry shows the unloaded
   foot's CoP at the inner edge while its normal force repeatedly reaches
   exactly zero.
2. The loaded ankle-roll torque approaches the URDF limit of **19 N·m**
   (hold-phase saturation 11–40% across the best variants). Once it
   saturates, the foot rolls and the load split jumps; the result is a
   lightly damped ~4 Hz roll/load limit cycle (measured COM_y varies by only
   ~0.6 mm yet load fraction swings by ~0.18).
3. Narrowing the stance raised the achievable *mean* load (up to 0.846) but
   did not create a pointwise 0.5 s hold; damping gains either fell (roll
   damping, velocity gain ≥2) or left the contact loss. Torque-mode PD +
   gravity compensation is a pre-existing dead end in this workspace (the
   frozen smoke `smoke_torque_001` also fell at t=0), deeper crouch worsened
   the oscillation, and waist reaction-mass feedback fell (roll 108–111°).

This is an **interpretation supported by measured CoP, force, torque and
contact data**, not a proof that no possible controller exists. No numerical
threshold was changed. No M2 validation batch was opened because no candidate
met the screening gate; all attempts are preserved.

Possible next steps require human decision:

1. A separately approved repaired-model study with a higher ankle-roll effort
   limit and/or a foot collision geometry with a larger medial support
   margin (not a nominal result).
2. A protocol revision of the M2 load/contact assumptions (not done).
3. A different controller/actuator concept (e.g., a working torque/impedance
   stack) that avoids the ankle-roll/tipping bottleneck while retaining
   both-foot contact.

The nominal model, URDF, masses/inertias, friction and M2 thresholds were not
modified.

---

## 3. Resource use

| Resource | Value |
|---|---:|
| Simulation trials recorded | **71** |
| M1 validation trials | 3 / 3 passed |
| M2 screening/tuning trials | 49 (all preserved) |
| Manual research iterations | **9** recorded |
| Wall-time estimate | **6311.5 s** (≈1.75 h) |
| Workers | 1 |
| Agent sessions | 1 |
| Tokens / cost | unknown (not exposed by harness) |
| Budget caps | 14400 s, 200 trials, 4 workers, 12 manual iterations, 3 sessions |

No cap was exhausted; the stop is a reported physical/controller blocker, not
a budget stop.

---

## 4. Current state and exact resume commands

State: `artifacts/state.json`  
Status: **`BLOCKED`**  
Gate: **M2**  
M1 validation: passed, batch `m1_validation_20261206T153625Z`  
M2 validation: not started

M1 videos and plots:

- `artifacts/trials/m1_val_001/videos/front.mp4`, `side.mp4`
- `artifacts/trials/m1_val_002/videos/front.mp4`, `side.mp4`
- `artifacts/trials/m1_val_003/videos/front.mp4`, `side.mp4`
- `artifacts/trials/m1_val_001/plots/`, `..._002/plots/`, `..._003/plots/`
  (COM/CoP/support, attitude, foot load, joint tracking, drift, front/side
  contact sheets)
- M1 checkpoint: `artifacts/checkpoints/M1/checkpoint.json`

M2 representative failure video/plots:

- `artifacts/trials/m2_scan_Q_video/videos/front.mp4`
- `artifacts/trials/m2_scan_Q_video/videos/side.mp4`
- `artifacts/trials/m2_scan_Q_video/plots/contact_sheet_front.png`
- `artifacts/trials/m2_scan_Q_video/plots/contact_sheet_side.png`

To inspect state:

```bash
cd experiments/autoh2_v2
python3 scripts/supervisor.py status
python3 scripts/supervisor.py check
```

No further M1/M2 trial is authorized while the state is `BLOCKED`. A human
decision is required: approve a repaired-model/alternate-threshold study or
authorize an alternative M2 controller. Do not run:

```bash
python3 scripts/supervisor.py start-validation --stage M2
```

until that decision is recorded.

If a human authorizes a new M2 controller study, the supervisor state must be
returned to `RUNNING` (with a recorded reason) and M2 tuning should restart
from the M1 checkpoint. The M1 validation batch and checkpoint are immutable
and remain the highest verified milestone.
