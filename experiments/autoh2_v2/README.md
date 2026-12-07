# AutoH2 v2 — Stage 1 (M1 passed; M2 blocked)

This workspace implements the bootstrap, model audit, trusted evaluation
infrastructure and Stage 1 controller experiments for the Unitree H2 in
PyBullet, following `autoh2_v2_master_specification.md` and
`autoh2_v2_stage1_task.md`.

**Current stage status:** **M1 passed** in three fresh sequential 30 s
validation trials; **M2 is blocked, not passed**. The supervisor is
`BLOCKED` at gate M2. The best *pointwise* 0.5 s hold with both feet in
contact was **0.768** versus the required **0.85**; the hold-phase mean could
be pushed to 0.846 only by letting the unloaded foot unload. At 85% the
unloaded foot sits at its inner tipping edge and the loaded ankle-roll torque
approaches the URDF **19 N·m** limit, producing a ~4 Hz roll/load limit
cycle. Narrow stance, joint/roll/COM damping, torque mode and deeper crouch
all failed (some fell). No numerical threshold or model asset was changed.
See `STAGE1_REPORT.md`, `artifacts/checkpoints/M1/` and
`artifacts/checkpoints/M2_BLOCKED/`.

The M0 infrastructure is frozen at protocol r4; `artifacts/state.json` records
the M1 validation batch and M2 blocker. No walking claim is made.

**Protocol r4 note:** r4 fixes the r3 validation-persistence defect by
replacing the duplicated `active_batch` object with a canonical
`active_batch_id` and a single batch entry in `batches`. Validation launches
are registered and persisted before physics; the next launch is rejected until
the previous trial is ingested, so exactly three sequential fresh trials form a
batch. r4 also enforces approved-manifest integrity before every M1/M2 trial
(including rejecting missing/mismatched approval, alternative protocol paths
and `--allow-unfrozen`), separates launch authorization from ingestion so a
final in-budget trial can still be recorded, and requires identical controller
selection, timestep, settle time, evaluation duration and initialization hash
across the three validation trials. The evaluator remains in-process and **not
OS-isolated**; runtime prohibited-API verification is `unverified`. r4 has
23 evaluator tests and 52 supervisor/state tests. r1–r3 checkpoints are
preserved as superseded; the current checkpoint is
`artifacts/checkpoints/M0_r4/`. See `M0_REVIEW_R4.md`.

**Agent model:** DeepSeek V4.1 Flash 1017 (`provider=deepseek`,
`model=deepseek-flash`).

The previous experiment `../exp1/` is preserved unchanged and treated as a
negative baseline. Its failure is diagnosed in
`artifacts/baseline/exp1_diagnosis.md` and `.json`.

---

## 1. What was inspected and preserved

* `../exp1/README.md`, `h2_opencode_task_specification.md`, `h2_model.py`,
  `h2_locomotion.py`, `config/h2_walk.json`, `artifacts/model_audit.json`,
  `artifacts/results.json`, the three walk telemetry CSVs, the standing
  telemetry, the standing result and the three failure videos.
* `visualize_unitree_URDF.py` is preserved unchanged (SHA-256
  `aa06b235a601b21141f6ef0cf479cf009fa0893765376555d412cfbd8c8edee2`).
* The exp1 failure was reproduced once in a separate output directory
  (`artifacts/baseline/exp1_reproduction/`) without modifying exp1. Its
  telemetry is bit-identical to the preserved exp1 trial for the checked
  columns; see `artifacts/baseline/exp1_diagnosis.json`.

## 2. Architecture

```
controller/                  # agent-editable policy and parameters
  common.py                  # policy interface and leg-IK geometry
  hold.py                    # M1 candidate: unsupported two-foot stand
  transfer.py                # M2 candidate: quasi-static lateral transfer
  registry.py
trusted/                     # frozen model loader, physics loop, metrics, evaluator
  model.py                   # read-only URDF parse and analytic leg FK/IK
  plant.py                   # fixed-step DIRECT PyBullet plant
  actuation.py               # bounded PD/position interfaces + optional gravity feed-forward
  metrics.py                 # pure metric definitions and synthetic-fixture data model
  evaluator.py               # M1/M2/SMOKE pass/fail logic
  telemetry.py               # per-step compressed CSV
  video.py                   # headless H.264 recording and verification
  runner.py                  # trial orchestration and evaluator hand-off
  protocol.py, hashes.py
scripts/
  audit_m0.py                # M0 asset/actuator/contact audit
  evaluator_selftest.py      # synthetic known-good/known-bad tests
  freeze_protocol.py         # freeze hashes and stop for human review
  run_trial.py               # single-trial CLI
  supervisor.py, state.py    # restartable state manager, validation batches, dry-run supervisor
  supervisor_selftest.py     # 52 supervisor/state regression tests
  diagnose_exp1.py           # preserved baseline analysis
  plots.py                   # telemetry plots and contact sheets
config/
  protocol.json              # frozen acceptance definitions and measured constants
  controller_smoke.json
  controller_m1.json
  controller_m2.json
artifacts/
  model_audit.json
  protocol_hashes.json
  freeze_manifest.json
  tests/evaluator_selftest.json
  tests/supervisor_selftest.json
  baseline/exp1_diagnosis.*
  baseline/exp1_reproduction/
  smoke/
  init_views/                # front/side diagnostic renders of the initialized pose
  checkpoints/M0_r4/         # current M0 checkpoint; M0_r3, M0_r2 and M0_r1_superseded preserved
  model_audit_report.md
  M0_REVIEW_R4.md
  mass_audit_check.json
  inertial_audit_check.json
  foot_collision_check.json
  base_free_floating_check.json
  state.json
  experiment_log.jsonl
```

The controller receives only plain observation dictionaries (joint encoders,
base/IMU-like attitude and angular velocity, foot contact forces, simulation
clock). It never receives the PyBullet client object or the evaluator. The
controller is in-process, **not OS-isolated**; hash equality is not a sandbox.
The controller package is hashed separately for each trial and a mid-trial
change invalidates the result.

## 3. Model audit (M0)

Machine-readable audit: `artifacts/model_audit.json`.

* Asset: official `h2_description/H2.urdf`, SHA-256
  `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571`.
  Source: <https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description>.
  Local repository revision: `de7f712acbe0b9dde77ca4e1c35183396c2a9b82`.
  The file is used unmodified.
* 37 links, 36 joints, 31 actuated revolute joints (12 leg, 3 waist, 2 head,
  14 arm); 5 fixed joints. All joint limits, axes, effort and velocity limits
  loaded by PyBullet match the URDF. Each joint's axis and sign was verified
  numerically by perturbing the joint, not assumed from indices.
* **Mass defect, reported not repaired:** URDF sum 75.5874563 kg; PyBullet
  loads 78.5874563 kg. The fixed sensor links `camera`, `imu_in_torso` and
  `imu_in_pelvis` have no inertial element, so PyBullet assigns each mass 1 kg
  and identity inertia (+3.0 kg implicit mass). All results include this.
* Leg map: hip pitch/roll/yaw, knee, ankle roll, ankle pitch. Foot ground
  contact is through `left/right_ankle_pitch_link` STL collision meshes; the
  `ankle_roll_link` has no collision geometry. Foot size is about
  0.2555 x 0.0946 x 0.1060 m (AABB); foot centres are 0.2324 m apart in the
  neutral pose.
* **Measured neutral geometry:** H0 = **1.05594 m** (pelvis link-frame height
  above the lowest sole point in the all-zero-joint pose; gravity temporarily
  disabled only in the separate audit client for this static measurement).
  Foot sole offset below the ankle-pitch link frame: **0.07121 m**.
  Loaded weight W = 78.5874563 * 9.81 = **770.943 N**.
* **Base-frame semantics verified:** `getBasePositionAndOrientation` returns
  the base COM; `resetBasePositionAndOrientation` sets the base COM;
  `loadURDF(basePosition=...)` sets the link frame. The runner converts the
  policy's base-link target to COM before reset. This avoids a silent 1.45 cm
  pelvis shift.
* Actuator bounds are verified against the loaded joints and the official
  URDF. **No independent H2 manufacturer datasheet was obtained in this
  session.** The low-effort joints are `left/right_ankle_roll` (19 N·m) and
  `left/right_ankle_pitch` (66.88 N·m). Hardware feasibility is unresolved and
  is not claimed.
* Initial-pose sanity: with the nominal crouch (pelvis link z = H0 - 0.03,
  feet 1 mm above the plane), the foot AABB minima are +0.00141 m and
  +0.00081 m: no foot is initially embedded.
* Settle sanity (2 s finite-effort position motors): both feet contact, no
  non-foot contacts, roll -0.06 deg, pitch -1.06 deg, pelvis ratio 0.9555 H0,
  maximum joint tracking error 0.0216 rad, 6 joints at saturation. The
  foot meshes settle about 1.3 cm into the plane (contact-solver compliance).
  This is a sanity check, not a measured M1 trial.

## 4. Evaluator definitions and freeze

`config/protocol.json` is the controlling definition. Key operational
definitions:

* Settling: 2.0 s, excluded from measured time. No resets during settling or
  measurement.
* Loaded foot: summed normal force > 1% of W. Foot contact: > 0.1% of W.
* Fall: any non-foot/plane contact, or roll/pitch > 45 deg sustained 0.20 s,
  or pelvis link height < 0.70 H0 sustained 0.20 s.
* M1 (30 s): roll/pitch <= 10 deg at every step; pelvis height >= 0.85 H0;
  horizontal pelvis drift <= 0.10 m; both feet loaded for >= 95% of the
  interval; no sustained foot slip > 0.03 m for >= 0.20 s; no fall, non-foot
  contact or actuator-limit violation.
* M2 (30 s): 3 complete left/right cycles. Each cycle = target-side hold
  (target foot >= 85% of measured total foot load for >= 0.5 s, opposite foot
  still in contact, total normal force >= 50% W) -> balanced double support
  (35-65% each, >= 0.5 s) -> opposite-side hold -> balanced double support.
  Roll/pitch <= 15 deg, height >= 0.85 H0, foot drift <= 0.03 m, no fall or
  actuator violation.
* Actuator violation: measured joint position outside URDF limits by more
  than 0.001 rad, commanded target outside by more than 0.001 rad, measured
  |qd| above the URDF limit by more than 0.001 rad/s, or commanded/measured
  effort above the URDF limit by more than 0.001 N·m. Saturation at the limit
  is reported and is not by itself a violation.
* Telemetry is per measured physics step, compressed CSV, with named joints,
  limits, contact points, support polygon, CoP, COM, signed COM margin,
  capture point (labelled approximation), and failure flags. COM is the
  mass-weighted world-inertial COM of all loaded links, including PyBullet
  default mass.

`artifacts/model_audit.json` and all trusted files are hashed by
`scripts/freeze_protocol.py`. The hash manifest is
`artifacts/protocol_hashes.json`; the freeze/human-approval record is
`artifacts/freeze_manifest.json`. After freeze, a changed trusted file makes
`scripts/supervisor.py check` and every post-freeze trial fail closed.

Evaluator self-tests (`artifacts/tests/evaluator_selftest.json`) now contain
**23/23 passing tests**, including the original positive/negative M1/M2 cases
plus convex-hull regression, overlapping-cycle rejection, unauthorized M2 foot
lift, missing samples, irregular timestamps, missing required fields and
force-weighted CoP. Supervisor/state tests
(`artifacts/tests/supervisor_selftest.json`) contain **52/52 passing tests**
covering one/two/three-trial validation batches, failed-batch preservation,
duplicate ingestion, mixed hashes, M1/M2 authorization, approval transitions,
resume-command safety, budget exhaustion, duplicate trial IDs, trial-artifact
overwrite and loaded-model hash rejection.

## 5. exp1 negative-baseline diagnosis

Full evidence: `artifacts/baseline/exp1_diagnosis.md` / `.json`.
Event-aligned frames from the preserved exp1 video:
`artifacts/baseline/exp1_contact_sheet.png`; first-instability plot:
`artifacts/baseline/exp1_first_instability.png`.

Facts:

* exp1 walk `trial_001` first non-foot contact at 4.808 s; first attitude
  fall (45 deg sustained 0.20 s) at 4.592 s. First |pitch| > 5 deg at 3.946 s;
  first |roll| > 5 deg at 3.354 s; first base_z < 0.90 m at 4.454 s.
* The first stance-interval foot drift was 0.00118 m (left) and 0.00373 m
  (right); over all near-ground stance intervals it was 0.00984 m and
  0.01381 m. The large 0.15-0.32 m later displacements are intended swing or
  post-fall motion, not initial stance slip.
* The controller did transfer load and produced single-support phases. Both
  feet were loaded only 21.4% of the pre-fall interval, consistent with
  intended single support.
* Ankle-pitch torque saturation began immediately (right at 0.0 s, left at
  0.075 s); pre-fall maximum ankle-pitch tracking error was 0.2917 rad.
* The reproduction is bit-identical to the preserved trial for all checked
  telemetry columns.

Model/code issues found:

* 3.0 kg implicit mass from the three massless sensor links.
* The exp1 COM helper added the base inertial offset to a value that already
  was the base COM (estimated 0.00158 m COM-z error).
* exp1 initial foot target z = 0.098 m vs verified sole offset 0.0712 m,
  about a 2.7 cm startup drop.
* exp1 reset the base with the load-frame value even though
  `resetBasePositionAndOrientation` sets the COM, shifting the link frame by
  one 1.45 cm inertial offset.

Hypotheses (not proven): the primary failure is loss of balance during the
second/third diagonal transfer and swing; ankle-roll/pitch saturation and the
open-loop position servo are contributing factors; the startup drop/offset
injected a transient. The prior controller did not fail merely because it
never transferred weight, and initial foot slip is not supported.

## 6. Provisional infrastructure smoke tests (not M1/M2)

These are retained in `artifacts/smoke/` and `artifacts/experiment_log.jsonl`:

| trial | purpose | result |
|---|---|---|
| `smoke_001` | position-control nominal crouch, 3 s, two videos | evaluator valid; video 90+90 frames verified; 38% effort-saturation steps (reported, not a violation) |
| `smoke_torque_001` | explicit torque PD + gravity feed-forward, 3 s | **failed during settle** (fall); retained as a negative infrastructure result. Torque control is not used by the current M1/M2 configs. |
| `smoke_pos_002` | position control, 5 s, 2 s settle | valid; both feet loaded 95.9% of the 5 s interval; max roll 0.31 deg, pitch 1.09 deg |
| `smoke_003` | 2 s post-change infrastructure check | intentionally fails the SMOKE 3 s duration; retained |
| `smoke_postfreeze_001` | 3 s post-freeze hash-enforced check | valid and passes SMOKE criteria; confirms frozen hashes are verified |
| `smoke_r2_001` | 3 s r2 hash-enforced check | valid; used for r2 telemetry/plots |
| `smoke_r3_001` | 3 s r3 pre-final check | valid; smoke ingestion exercised |
| `smoke_r3_final_001` | 3 s r3 final-freeze check | valid; ingest accepted |
| `smoke_r3_final_002` | 3 s r3 check before the final test-only re-freeze | valid; retained |
| `smoke_r3_final_003` | 3 s final r3 check under the final frozen runtime | valid; retained |
| `smoke_r4_001` | 3 s r4 smoke after persistence/approval/budget corrections | valid; model verification, telemetry integrity, trust boundary and SMOKE criteria pass |

The 5 s smoke is **not** an M1 result: it is shorter than 30 s, and the
both-loaded fraction is close to the 95% threshold. It only demonstrates that
the plant, actuator interface, telemetry, video and evaluator work end to end.
The smoke tests use the nominal crouch and do not claim a validated stand.

## 7. Exact commands

Run from `experiments/autoh2_v2/`.

> **After `freeze_protocol.py` has run, do not re-run `audit_m0.py` or
> `freeze_protocol.py` against the same protocol version.** They rewrite the
> hashed audit/protocol and invalidate `protocol_hashes.json`. A changed
> trusted file requires a new protocol version and human review, not a silent
> re-freeze.

```bash
# M0 asset / actuator / contact audit (writes artifacts/model_audit.json and
# fills measured constants in config/protocol.json)
python3 scripts/audit_m0.py

# Evaluator synthetic tests (writes artifacts/tests/evaluator_selftest.json)
python3 scripts/evaluator_selftest.py

# Supervisor/state regression tests (writes artifacts/tests/supervisor_selftest.json)
python3 scripts/supervisor_selftest.py

# Provisional infrastructure smoke (before freeze; --allow-unfrozen is needed
# only while the protocol is not frozen)
python3 scripts/run_trial.py --stage SMOKE --controller stand_m1 \
  --controller-config config/controller_smoke.json --duration 3 --settle 1 \
  --outdir artifacts/smoke --video --trial-mode smoke --allow-unfrozen

# Freeze evaluator/model/config hashes and stop for human approval
python3 scripts/freeze_protocol.py

# Inspect state, verify hashes, and print the dry-run command without launching
python3 scripts/supervisor.py status
python3 scripts/supervisor.py check
python3 scripts/supervisor.py dry-run

# Human approval (only after reviewing the audit, both test suites and manifest)
python3 scripts/supervisor.py approve-evaluator

# M1 tuning after approval (does not advance the milestone)
python3 scripts/run_trial.py --stage M1 --controller stand_m1 \
  --controller-config config/controller_m1.json --duration 30 --settle 2 \
  --outdir artifacts/trials --trial-mode tuning --video

# Final M1 validation: open an explicit batch of exactly three fresh trials
python3 scripts/supervisor.py start-validation --stage M1
# run one trial, ingest it, then run the next. The runner rejects a second
# launch until the previous validation trial has been ingested.
python3 scripts/run_trial.py --stage M1 --controller stand_m1 \
  --controller-config config/controller_m1.json --duration 30 --settle 2 \
  --outdir artifacts/trials --trial-mode validation \
  --batch-id <batch_id> --video --trial-id <unique_trial_id>
python3 scripts/supervisor.py ingest artifacts/trials/<trial_id>/result.json \
  --hypothesis "..."
# repeat with a new unique trial ID until exactly three trials are ingested;
# the gate advances only if all three pass with identical hashes.

# M2 tuning and validation use the same pattern after M1 passes; do not start M2 early.
python3 scripts/run_trial.py --stage M2 --controller transfer_m2 \
  --controller-config config/controller_m2.json --duration 30 --settle 2 \
  --outdir artifacts/trials --trial-mode tuning --video
python3 scripts/supervisor.py start-validation --stage M2

# Plots and contact sheets for a trial
python3 scripts/plots.py --trial-dir artifacts/trials/<trial_id> \
  --video artifacts/trials/<trial_id>/videos/front.mp4 \
  --side-video artifacts/trials/<trial_id>/videos/side.mp4

# Reproduce/diagnose the preserved exp1 failure
python3 scripts/diagnose_exp1.py
```

The M1/M2 commands are documented for the post-approval phase; they were not
run in this M0 session. The process exits nonzero when the requested stage
does not pass; artifacts are written regardless.

## 8. Dependencies

Already available in the environment; no packages were installed:

* Python 3.12
* NumPy 2.2.6
* PyBullet 202010061 (build Oct 2026)
* pandas 2.3.3, matplotlib 3.11.2, Pillow 12.3.0 (for plots/contact sheets)
* FFmpeg 7.1.1 and ffprobe (H.264/yuv420p)

No GPU is required. The simulation is `p.DIRECT` with fixed timestep 1/240 s,
50 solver iterations, cone friction, deterministic overlapping pairs, gravity
(0, 0, -9.81), and real-time simulation disabled. GUI mode is optional.

## 9. Budget and current blockers

The supervisor state records **12 provisional infrastructure smoke trials**,
**1681.034 s** session wall-time estimate and no M1/M2 trials. Tokens/cost are
**unknown** because the harness does not expose them. The Stage 1 caps are
4 h, 200 trials, 4 workers, 12 manual iterations and 3 sessions; no cap was
approached. `M0_REVIEW_R4.md` contains the resource summary and the complete
r4 correction/test record.

Blockers / pending review:

1. **Human approval of the r4 evaluator/model audit freeze is required before
   any M1/M2 tuning.** The supervisor is `AWAITING_EVALUATOR_APPROVAL`.
2. M1/M2 milestones require explicit three-trial validation batches. A single
   passing trial cannot advance a milestone; failed batches are preserved.
3. M1 has not been validated. The short smoke shows the position servo can hold
   the crouch, but the M1 30 s criteria are untested.
4. M2 has not been run. The slow lateral transfer, 85% measured load holds,
   0.5 s balanced returns, 3 non-overlapping cycles, whole-interval no-swing and
   0.03 m foot drift are untested.
5. Actuator bounds are URDF-only; no independent H2 datasheet was obtained.
6. The evaluator is not OS-sandboxed. The runner statically scans controller
   sources and owns the client, but runtime prohibited-API calls are
   `unverified`; hash checks are not a sandbox.
7. No physical-hardware safety or deployment claim is made.

Recommended next step: review `M0_REVIEW_R4.md`,
`artifacts/model_audit.json`, `artifacts/tests/evaluator_selftest.json`,
`artifacts/tests/supervisor_selftest.json`, `artifacts/protocol_hashes.json`,
`artifacts/freeze_manifest.json` and `artifacts/baseline/exp1_diagnosis.md`.
If approved, run `python3 scripts/supervisor.py approve-evaluator`, then begin
M1 tuning. Final M1 advancement requires an explicit three-trial validation
batch, not a single successful trial.
