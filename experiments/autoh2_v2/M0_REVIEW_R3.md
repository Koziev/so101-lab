# AutoH2 v2 — M0 review r3 (mandatory corrections; superseded)

> **Superseded by `M0_REVIEW_R4.md`.** r3 is preserved for history; r4 fixes
> validation-batch persistence, approved-manifest enforcement, budget-boundary
> ingestion and validation consistency.

**Report date:** 2026-12-06  
**Protocol:** `autoh2_v2-stage1-r3` (frozen)  
**Frozen UTC:** 2026-12-06T14:51:34.324003+00:00  
**Supervisor status:** `AWAITING_EVALUATOR_APPROVAL`  
**Gate:** `M0`  
**Workspace:** `experiments/autoh2_v2/`  
**Agent model:** DeepSeek V4.1 Flash 1017 (`provider=deepseek`, `model=deepseek-flash`)

> **No M1/M2 work has started.** This report responds to the independent M0
> review. The corrections below were implemented before the final r3 freeze;
> no controller, evaluator or frozen-protocol change was made after that freeze.
> The experiment is stopped at `AWAITING_EVALUATOR_APPROVAL`.

The unchanged model audit and exp1 baseline diagnosis are in
`M0_REVIEW.md`, `artifacts/model_audit_report.md` and
`artifacts/baseline/exp1_diagnosis.md`. This r3 report focuses on the review
corrections and their test evidence.

---

## 1. Summary of corrections

| # | Review requirement | Implementation | Source | Regression evidence |
|---:|---|---|---|---|
| 1 | A single pass must never advance a milestone; explicit 3-trial validation batches; identical controller/model/protocol hashes; all three pass; failed trials preserved | `validation` state with `active_batch` and immutable `batches`; `start_validation_batch`; validation ingestion only advances at exactly 3 passed trials with identical hashes; failed batch closes immediately and is retained | `scripts/state.py`, `scripts/supervisor.py` | `one_pass_no_advance`, `two_passes_no_advance`, `three_passes_advance_m1`, `three_passes_advance_m2`, `failed_trial_invalidates_batch`, `failed_batch_cannot_continue`, `failed_batch_preserved`, `mixed_controller_configs_fail` |
| 2 | Approval must verify frozen hashes, set gate M1/RUNNING + manifest hash + M1 resume; resume must never rerun M0 bootstrap/freeze | `approve_evaluator` checks frozen verification, writes `approved_protocol_manifest_sha256`, gate M1, status RUNNING, M1 resume; `resume_command_for_gate("M0")` returns only the approval command | `scripts/supervisor.py`, `scripts/state.py` | `approval_changes_gate_to_m1`, `approval_rejects_bad_hashes`, `resume_commands_do_not_reenter_m0` |
| 3 | Runner must enforce milestone authorization, budgets and trial modes | `authorize_trial` checks gate/status/budget/protocol; M1 requires approved RUNNING; M2 requires M1 validation passed; smoke/tuning/validation are distinct; runner rejects unauthorized stages before creating trial artifacts | `trusted/runner.py`, `scripts/state.py` | `m1_before_approval_rejected`, `m2_before_m1_rejected`, `validation_batch_required`, `validation_after_start_authorized`, `budget_exhaustion_rejects_trial`, `budget_state_marked` |
| 4 | Verify actual loaded model; block command-line overrides; hash referenced assets | Runner hashes the actual URDF and all collision/all mesh assets; compares to frozen protocol; verifies loaded foot collision mesh filenames; same-hash path overrides allowed, different models rejected; URDF is read-only | `trusted/model.py`, `trusted/runner.py`, `scripts/audit_m0.py` | `loaded_model_hash_mismatch_rejected`; `smoke_r3_final_003` records `matches_protocol: true` |
| 5 | M2 cycles chronological/non-overlapping; no-swing throughout with documented debounce | New chronological greedy `_detect_m2_cycles`; `cycle_order` criterion; `no_swing` criterion over the whole interval with 0.05 s contact debounce; hold/load thresholds unchanged | `trusted/evaluator.py`, `config/protocol.json` | `m2_overlapping_cycles_not_counted`, `m2_unauthorized_foot_lift_fails`; existing M2 tests still pass |
| 6 | Telemetry/trial integrity; duplicates and overwrites; budget after outcomes; per-foot CoP; honest trust boundary | `TrialData.validate` enforces fixed dt, sample count, timestamp continuity, required fields; runner rejects duplicate IDs and non-empty trial dirs; resource accounting is idempotent before/after outcomes; per-foot/global CoP use actual normal-force weights; static controller scan + declared in-process trust boundary, no hard-coded “verified zero” claim | `trusted/metrics.py`, `trusted/runner.py`, `trusted/plant.py`, `trusted/evaluator.py`, `scripts/state.py` | `missing_samples_rejected`, `irregular_timestamps_rejected`, `missing_required_field_rejected`, `force_weighted_cop`, `duplicate_ingestion_rejected`, `duplicate_trial_id_detected`, `existing_trial_artifacts_rejected`; smoke telemetry integrity true |

---

## 2. Validation-batch logic

`scripts/state.py` now stores:

```json
"validation": {
  "active_batch": null,
  "batches": []
}
```

A batch is opened only by:

```bash
python3 scripts/supervisor.py start-validation --stage M1
# or --stage M2 after M1 validation has passed
```

Batch fields include `batch_id`, `stage`, `status` (`OPEN`/`PASSED`/`FAILED`),
`created_utc`, `closed_utc`, `required_trials=3`, `expected_hashes`, `trials`,
and `failure_reason`. The first ingested validation trial establishes the
expected hashes; every subsequent trial must match all of:

- `protocol_version`
- `controller_code_sha256`
- `controller_config_sha256`
- `urdf_sha256`
- `collision_assets_sha256`
- `all_assets_sha256`

Milestone advancement requires **exactly three** validation trials, all
`status=valid` and `passed=true`, with identical hashes, and a closed `PASSED`
batch.

- One or two passing trials leave the batch `OPEN`; the gate does not move.
- A failed or invalid trial closes the batch `FAILED` immediately; the gate
  does not move, and the batch cannot accept further trials.
- Mixed hashes close the batch `FAILED`; no milestone.
- Failed batches remain in `state["validation"]["batches"]`; they are never
  deleted or replaced within the batch.
- A new batch may be explicitly started after a failed batch; the old failed
  batch remains preserved.
- Duplicate `trial_id` ingestion is rejected before any usage or milestone
  change.

`state["milestones"]["M1"|"M2"]` records the passed batch and trial IDs.
`incumbent_checkpoint` is the passed batch ID.

---

## 3. Approval and milestone transitions

`python3 scripts/supervisor.py approve-evaluator` now:

1. Loads the frozen protocol.
2. Runs `verify_frozen` against `artifacts/protocol_hashes.json`.
3. Refuses approval if hashes fail; sets `BLOCKED`.
4. Records `approved_protocol_manifest_sha256 = sha256(protocol_hashes.json)`.
5. Sets `gate = M1` and `status = RUNNING`.
6. Sets `resume_command` to the M1 tuning command.

`resume_command_for_gate("M0")` returns **only**:

```bash
python3 scripts/supervisor.py check && python3 scripts/supervisor.py approve-evaluator
```

It no longer returns `audit_m0.py` or `freeze_protocol.py`. The supervisor
`dry-run` is status-aware: while awaiting approval it prints the approval
command; after approval it prints `start-validation` or the open-batch
validation command, never the M0 bootstrap/freeze procedure.

`supervisor.py check` also compares the current hash manifest against the
approved manifest hash recorded at approval; a mismatch sets `BLOCKED`.

---

## 4. Runner authorization

Before creating a trial directory, `trusted/runner.py` loads `state.json` and
calls `authorize_trial`:

| Request | Required state |
|---|---|
| `SMOKE` / `trial_mode=smoke` | not blocked/exhausted/failed; infrastructure only |
| `M1` tuning | gate `M1`, status `RUNNING`, frozen protocol, budget available |
| `M1` validation | same, plus an `OPEN` M1 batch whose ID matches |
| `M2` tuning | gate `M2`, status `RUNNING` or `MILESTONE_PASSED`, `milestones.M1.validation_passed=true` |
| `M2` validation | same, plus an `OPEN` M2 batch whose ID matches |
| M2 before M1 pass | rejected |
| M1 before approval | rejected |
| exhausted budget | rejected |
| later milestone after `AWAITING_HUMAN_REVIEW` | rejected |

Trial modes are explicit CLI options:

```bash
--trial-mode smoke|tuning|validation
--batch-id <id>   # required for validation
```

The runner records `trial_mode` and `validation_batch_id` in the result and
experiment log. A validation trial without a batch is rejected before any
physics is started.

Resource accounting is idempotent by `trial_id` and is recorded after both
passing and failing outcomes (and for aborted attempts). The runner checks the
budget before launch and marks `BUDGET_EXHAUSTED` if the cap is reached;
subsequent launches are rejected.

---

## 5. Actual loaded-model verification

`trusted/model.py` now provides `verify_model_assets` and
`H2Urdf.asset_hash_summary`.

The runner verifies before creating artifacts:

- actual URDF path and SHA-256 against `protocol.model.urdf_sha256`;
- aggregate **collision** mesh SHA-256 against
  `protocol.model.collision_assets_sha256`;
- aggregate **all** mesh SHA-256 against
  `protocol.model.all_assets_sha256`;
- after loading, each foot link has exactly the expected
  `left/right_ankle_pitch_link.stl` collision mesh.

`--urdf-root` / `--urdf` overrides are not a bypass: they are accepted only
when the actual file and asset hashes match the frozen protocol. A modified
URDF or swapped mesh is rejected with `ModelVerificationError`.

Frozen asset values:

| Item | Value |
|---|---|
| URDF SHA-256 | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |
| Collision assets SHA-256 | `3d7c0a4f1af01c050a01ef61c03621c726f41dff6dac72f0d6c7402fd9063825` |
| All assets SHA-256 | `a6efcfdbc1006f937a04a895370b1dcacba37d283ed1bd8d826fef95031591a7` |
| Collision mesh count | 19 |
| All mesh count | 53 |

The smoke result records `model_verification.matches_protocol = true` and the
loaded foot collision meshes.

---

## 6. M2 evaluator corrections

### 6.1 Chronological, non-overlapping cycles

`_detect_m2_cycles` now sorts all target-side holds by start time and accepts a
cycle only when:

- the target hold is not before the previous accepted cycle's end;
- the balanced interval starts after the first hold ends;
- the opposite hold starts after the balanced interval ends;
- the second balanced interval starts after the opposite hold ends.

The evaluator adds a `cycle_order` criterion and records
`non_overlapping` and cycle start/end times. Overlapping candidate events are
not counted as separate cycles.

### 6.2 No-swing throughout the measured interval

The M2 evaluator now computes continuous no-contact intervals for each foot
over the entire measured interval. A continuous loss longer than the documented
`m2_contact_debounce_s = 0.05 s` fails the `no_swing` criterion.

- Transfer holds still require the opposite foot to have **raw** normal force
  > 0.1% W; the debounce does not relax hold or load thresholds.
- The debounce only tolerates brief contact jitter; a 0.2 s foot lift fails.
- M2 target load, hold, balanced band and duration thresholds are unchanged.

The `m2_pass_synthetic` fixture still passes; `m2_unauthorized_foot_lift_fails`
and `m2_overlapping_cycles_not_counted` demonstrate the new failure modes.

---

## 7. Telemetry and trial integrity

- `TrialData.validate` now rejects:
  - fixed-timestep mismatch;
  - sample-count mismatch;
  - irregular timestamp spacing;
  - missing required record/foot fields;
  - non-finite, empty, or non-increasing data.
- The runner sets `enforce_telemetry_integrity=True` with expected dt and
  sample count. The smoke result’s `telemetry_integrity` criterion reports
  `enforced: true`, 720/720 samples at 1/240 s.
- Duplicate `trial_id` is rejected by both the runner (before launch) and the
  supervisor (on ingestion). Non-empty existing trial directories are rejected
  before writing.
- Resource accounting is idempotent by trial ID and occurs after pass/fail and
  aborted attempts; budget exhaustion blocks further launches.
- Per-foot CoP and global CoP now use the actual normal force at each contact
  point:
  `sum(F_i * p_i) / sum(F_i)`. The telemetry includes
  `left/right_contact_forces`. A simple mean of contact points is no longer
  used.
- Physical-integrity reporting is honest:
  - The runner owns the PyBullet client and statically scans controller sources
    for forbidden API tokens.
  - The controller is **in-process and not OS-isolated**.
  - `physical_integrity` reports
    `independent_runtime_verification: false`,
    `prohibited_api_calls: "unverified"`.
  - No hard-coded “zero prohibited API calls” is presented as runtime
    verification. Hash equality is explicitly documented as not a sandbox.

---

## 8. Source files changed

| File | Change |
|---|---|
| `trusted/model.py` | asset hashing, `verify_model_assets`, `ModelVerificationError` |
| `trusted/plant.py` | per-contact normal forces in observations |
| `trusted/metrics.py` | force-weighted centroid, telemetry validation, required-field checks |
| `trusted/evaluator.py` | chronological M2 cycles, `cycle_order`, `no_swing`, telemetry-integrity and trust-boundary criteria |
| `trusted/runner.py` | milestone authorization, trial modes, model verification, static scan, duplicate/overwrite checks, resource accounting, telemetry metadata, per-foot CoP |
| `trusted/telemetry.py` | per-foot contact-force columns |
| `scripts/state.py` | validation batches, approval, authorization, idempotent accounting, duplicate ledger, milestone transitions |
| `scripts/supervisor.py` | hash-verified approval, `start-validation`, validation-aware ingest/dry-run, approved-manifest check |
| `scripts/run_trial.py` | `--trial-mode`, `--batch-id` |
| `scripts/audit_m0.py` | asset hashes in audit/protocol |
| `scripts/freeze_protocol.py` | evaluator+supervisor tests, asset-hash checks, r3 state initialization |
| `scripts/evaluator_selftest.py` | 23 evaluator tests |
| `scripts/supervisor_selftest.py` | new 26-test supervisor/state suite |
| `trusted/hashes.py` | includes supervisor test suite in the trusted manifest |
| `config/protocol.json` | r3 metadata: validation batch size, M2 contact debounce, telemetry tolerances, asset hashes, trust-boundary notes |

Existing numerical acceptance thresholds were not changed.

---

## 9. Actual test execution results

### 9.1 Evaluator suite

File: `artifacts/tests/evaluator_selftest.json`  
**23/23 pass**, `all_tests_ok = true`.

| # | Test | Result |
|---:|---|---|
| 1 | `m1_pass_synthetic` | pass |
| 2 | `m1_nonfoot_contact_fails` | pass |
| 3 | `m1_position_limit_fails` | pass |
| 4 | `m1_velocity_limit_fails` | pass |
| 5 | `m1_fall_height_fails` | pass |
| 6 | `m1_interrupted_fails` | pass |
| 7 | `m1_both_feet_loaded_fails` | pass |
| 8 | `m1_sustained_slip_fails` | pass |
| 9 | `m2_stationary_no_progress_fails` | pass |
| 10 | `m2_pass_synthetic` | pass |
| 11 | `m2_unloaded_foot_loses_contact_fails` | pass |
| 12 | `m2_short_hold_fails` | pass |
| 13 | `m2_two_cycles_fails` | pass |
| 14 | `m2_foot_drift_fails` | pass |
| 15 | `missing_data_invalid` | pass |
| 16 | `convex_hull_and_support_margin_regression` | pass |
| 17 | `unfrozen_protocol_rejected` | pass |
| 18 | `m2_overlapping_cycles_not_counted` | pass |
| 19 | `m2_unauthorized_foot_lift_fails` | pass |
| 20 | `missing_samples_rejected` | pass |
| 21 | `irregular_timestamps_rejected` | pass |
| 22 | `missing_required_field_rejected` | pass |
| 23 | `force_weighted_cop` | pass |

### 9.2 Supervisor/state suite

File: `artifacts/tests/supervisor_selftest.json`  
**26/26 pass**, `all_tests_ok = true`.

| # | Test | Result |
|---:|---|---|
| 1 | `m1_batch_starts` | pass |
| 2 | `one_pass_no_advance` | pass |
| 3 | `two_passes_no_advance` | pass |
| 4 | `three_passes_advance_m1` | pass |
| 5 | `m2_before_m1_rejected` | pass |
| 6 | `m2_batch_starts` | pass |
| 7 | `m2_one_pass_no_advance` | pass |
| 8 | `m2_two_passes_no_advance` | pass |
| 9 | `three_passes_advance_m2` | pass |
| 10 | `m2_failed_trial_invalidates_batch` | pass |
| 11 | `failed_trial_invalidates_batch` | pass |
| 12 | `failed_batch_cannot_continue` | pass |
| 13 | `failed_batch_preserved` | pass |
| 14 | `duplicate_ingestion_rejected` | pass |
| 15 | `mixed_controller_configs_fail` | pass |
| 16 | `m1_before_approval_rejected` | pass |
| 17 | `approval_changes_gate_to_m1` | pass |
| 18 | `resume_commands_do_not_reenter_m0` | pass |
| 19 | `approval_rejects_bad_hashes` | pass |
| 20 | `validation_batch_required` | pass |
| 21 | `validation_after_start_authorized` | pass |
| 22 | `budget_exhaustion_rejects_trial` | pass |
| 23 | `budget_state_marked` | pass |
| 24 | `duplicate_trial_id_detected` | pass |
| 25 | `existing_trial_artifacts_rejected` | pass |
| 26 | `loaded_model_hash_mismatch_rejected` | pass |

### 9.3 Provisional smoke

**Trial:** `smoke_r3_final_003`  
**Result:** `artifacts/smoke/smoke_r3_final_003/result.json`  
**Status:** valid, **passed**  
**Duration:** 3.0 s, 720/720 samples at 1/240 s

| Quantity | Value |
|---|---:|
| Protocol | `autoh2_v2-stage1-r3` |
| Trial mode | `smoke` |
| Model matches protocol | **true** |
| Collision asset hash | `3d7c0a4f1af01c050a01ef61c03621c726f41dff6dac72f0d6c7402fd9063825` |
| Telemetry integrity enforced | **true** |
| Sample count | 720 / 720 |
| Roll max | 0.2928° |
| Pitch max | 1.1768° |
| Pelvis height ratio min | 0.95531 H0 |
| Non-foot contacts | 0 |
| Actuator position/velocity/effort violations | 0 / 0 / 0 |
| Trust boundary | in-process, not independently runtime-verified |

The smoke result was ingested by the supervisor as a smoke result; it did not
advance any milestone. The state remains `AWAITING_EVALUATOR_APPROVAL`.
Diagnostic plots for this r3 smoke are in
`artifacts/smoke/smoke_r3_final_003/plots/` (`com_cop_support.png`,
`attitude_height.png`, `foot_load_clearance.png`,
`joint_tracking_saturation.png`, `drift.png`).

### 9.4 Unauthorized-stage rejection executed

A direct M1 launch before approval was attempted with a throwaway trial ID. The
runner rejected it with:

```text
PermissionError: gate is not M1; M1 is not authorized
```

No trial artifacts were created. This confirms the runner-level authorization
path, in addition to the supervisor unit test.

---

## 10. Frozen r3 hashes

| Artifact | SHA-256 |
|---|---|
| `config/protocol.json` | `ecd481046239dd103ba7d6568d19e2edb202e9491ae89ba8df5cc48081fd6d41` |
| `artifacts/model_audit.json` | `9eca810abaa139a05eb6ec4a6b0e26a22daf3e6dac2ed972f5ceacfcc8ddf1eb` |
| `artifacts/protocol_hashes.json` | `70d451e5e715bbc78d6f83299b5a6d02aec150e14dae0253307a292f6151ee71` |
| `trusted/evaluator.py` | `3e1282de8650d91cc8d7d238ffa3e6cce2a22178062668b6b22e621c8a72ebe4` |
| `trusted/metrics.py` | `8ec411a52d14a4d749d46581af12c6961af257ab6c4363a5db0227bcf5b50af3` |
| `trusted/runner.py` | `92ea4ee8ae08944571cf121275a5bceebf01006efc442a99eaca89a3ca9fc60b` |
| `trusted/model.py` | `3d296bf247f4b9d0a111bebcb2dca5952d025721adf7f25ac9cb8b4bbe2e16eb` |
| `trusted/plant.py` | `ded636928933f70a204665ccfccd7e4d57a3b0e16590e54112e4aff89756a40a` |
| `trusted/telemetry.py` | `fff6405fdb91047a610853e51d7c0b80012e1c49a26ea300906322c40ec0612b` |
| `scripts/state.py` | `2c829746d35269d0b3c21cb71db8ae2a9ec9f8f9130a2d1de14dc34d01d04361` |
| `scripts/supervisor.py` | `00632e0b57716931cd36b992a6e772cc582bdb4ab7ec5f37c29094f3d989f196` |
| `scripts/supervisor_selftest.py` | `93f22e3a887477ee509a99c916e0042fb20a4eb87cef63fea52e1a7a97f32f97` |
| `scripts/evaluator_selftest.py` | `21e43ec7ca7933f767ce2fbd025eae8186b17dd5ddb2ed7ee6924bfe603794a3` |
| Collision assets aggregate | `3d7c0a4f1af01c050a01ef61c03621c726f41dff6dac72f0d6c7402fd9063825` |
| All assets aggregate | `a6efcfdbc1006f937a04a895370b1dcacba37d283ed1bd8d826fef95031591a7` |
| URDF | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |
| Evaluator tests JSON | `827b21dbc638bd7b41f5f08bd4fbd7d1889e332f50347ac6388430b0a10ed29e` |
| Supervisor tests JSON | `a5c8ff19e593b3f46ab8eed4dafe49f74b13f5f8322d589d3e7814793ba2e147` |

`python3 scripts/supervisor.py check` returns:

```json
{"ok": true, "problems": []}
```

---

## 11. Supervisor state and resource use

Persistent state: `artifacts/state.json`.

| Field | Value |
|---|---|
| Protocol | `autoh2_v2-stage1-r3` |
| Gate | `M0` |
| Status | `AWAITING_EVALUATOR_APPROVAL` |
| Approved manifest hash | `null` (not approved) |
| Validation batches | `[]` |
| Trial counter | 11 |
| Usage trials | 11 |
| Recorded wall-time estimate | 1677.583 s |
| Manual iterations | 0 |
| Sessions | 1 |
| Tokens / cost | unknown (not exposed by harness) |
| Budget caps | 14400 s, 200 trials, 4 workers, 12 iterations, 3 sessions |
| Budget exhausted | false |

All eleven trials are provisional infrastructure smoke trials; no M1/M2 tuning
or validation trial exists. `M0_r2` remains preserved as a superseded
checkpoint; the final r3 checkpoint is `artifacts/checkpoints/M0_r3/`.

`python3 scripts/supervisor.py dry-run` currently reports:

```json
{
  "status": "AWAITING_EVALUATOR_APPROVAL",
  "gate": "M0",
  "budget_exhausted": false,
  "resume_command": "python3 scripts/supervisor.py check && python3 scripts/supervisor.py approve-evaluator",
  "note": "awaiting human approval; no M1/M2 trial may be launched"
}
```

---

## 12. Remaining limitations and unresolved problems

1. **No M1/M2 validation has been run.** The M1/M2 controllers remain untested
   scaffolds; no milestone beyond M0 is claimed.
2. **Actuator bounds are URDF-only.** No independent H2 manufacturer datasheet
   was obtained. Hardware feasibility, thermal limits and gear/backlash are not
   claimed.
3. **Model defects remain unrepaired:** +3.0 kg implicit mass on three sensor
   links, identity inertia on those links, and ~1.3 cm foot-mesh penetration
   under settle.
4. **The evaluator is not OS-sandboxed.** The controller is in-process; the
   runner statically scans controller sources and owns the PyBullet client, but
   runtime prohibited-API use is not independently verified. This is recorded
   as `unverified`; no tamper-proof claim is made.
5. **The r3 smoke has no video.** `smoke_r3_final_003` has telemetry and plots
   are available through `scripts/plots.py`; the previous r1 smoke videos are
   retained as examples. No M1/M2 video exists.
6. **No perturbation or robustness tests.** Deterministic repetitions test
   repeatability, not generalization.
7. **Tokens/cost are unknown** because the harness does not expose them.
8. **The M2 no-swing debounce (0.05 s) is a documented contact-jitter
   allowance**, not a relaxation of the raw hold/contact thresholds. It is a
   new r3 rule and should be reviewed.
9. **The supervisor state/usage is manually seeded from the smoke ledger**;
   the `ingest` path is exercised for the final smoke, but no M1/M2 result has
   been ingested.
10. **The exp1 baseline diagnosis remains the preserved negative baseline**;
    no new root-cause claim is made in r3.

---

## 13. Exact M1 resume command

**Do not run any of these until the human reviewer explicitly approves r3.**

After approval:

```bash
cd experiments/autoh2_v2

# 1. Verify the frozen r3 hashes and record approval.
python3 scripts/supervisor.py check
python3 scripts/supervisor.py approve-evaluator

# 2. Confirm state and that the gate is M1.
python3 scripts/supervisor.py status
python3 scripts/supervisor.py dry-run
```

M1 tuning trial (after approval; not a validation batch):

```bash
python3 scripts/run_trial.py --stage M1 \
  --controller stand_m1 \
  --controller-config config/controller_m1.json \
  --duration 30 --settle 2 \
  --outdir artifacts/trials \
  --trial-mode tuning --video \
  --trial-id m1_tuning_<unique>
```

When ready for final M1 validation, open an explicit three-trial batch:

```bash
python3 scripts/supervisor.py start-validation --stage M1
```

This prints a `batch_id` and the exact validation command. Run three distinct
fresh trials with that batch:

```bash
python3 scripts/run_trial.py --stage M1 \
  --controller stand_m1 \
  --controller-config config/controller_m1.json \
  --duration 30 --settle 2 \
  --outdir artifacts/trials \
  --trial-mode validation --batch-id <batch_id> --video \
  --trial-id m1_val_<unique_1>
# repeat for <unique_2>, <unique_3>
```

Ingest each result:

```bash
python3 scripts/supervisor.py ingest artifacts/trials/<trial_id>/result.json \
  --hypothesis "<one-sentence hypothesis>"
```

The gate advances to M2 only after exactly three distinct validation trials
with identical frozen hashes all pass. A single pass, one or two passes, a
failed trial, a mixed-configuration batch or a duplicate trial ID cannot
advance M1.

M2 must not start until the M1 validation batch has passed and is reviewed.
The M1 checkpoint will be the passed batch ID recorded in `state.json`.

---

## 14. Approval status

**Current status:** `AWAITING_EVALUATOR_APPROVAL`. No M1/M2 work has begun.
The r3 freeze is based on:

- `artifacts/checkpoints/M0_r3/` (current)
- `artifacts/checkpoints/M0_r2/` (superseded, preserved)
- `artifacts/checkpoints/M0_r1_superseded/` (superseded, preserved)

The approval command is:

```bash
python3 scripts/supervisor.py approve-evaluator
```
