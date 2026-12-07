# AutoH2 v2 — M0 review r4

**Report date:** 2026-12-06  
**Protocol:** `autoh2_v2-stage1-r4` (frozen)  
**Frozen UTC:** 2026-12-06T15:04:08.305169+00:00  
**Supervisor status:** `AWAITING_EVALUATOR_APPROVAL`  
**Gate:** `M0`  
**Workspace:** `experiments/autoh2_v2/`

> **No M1/M2 work has started.** This report addresses the final M0 review:
> validation-batch persistence, approved-manifest integrity, budget-boundary
> ingestion and validation consistency. No numerical acceptance threshold,
> robot asset or controller behavior was changed.

The r3 review remains at `M0_REVIEW_R3.md`. r3 is preserved as a superseded
checkpoint; r4 is the current freeze. The original model audit and exp1
diagnosis are unchanged in `artifacts/model_audit.json` and
`artifacts/baseline/exp1_diagnosis.md`.

---

## 1. Validation-batch persistence

### Root cause fixed

r3 stored `state["validation"]["active_batch"]` and an entry in
`state["validation"]["batches"]` as two references to the same in-memory
dictionary. JSON save/reload duplicated the object: the milestone advanced,
but the historical batch in `batches` remained `OPEN` with zero trials.

### New representation

`scripts/state.py` now uses only:

```json
"validation": {
  "active_batch_id": null,
  "batches": []
}
```

- `active_batch_id` references the canonical batch in `batches`.
- `_active_batch` resolves the ID and requires `status=OPEN`.
- `_close_batch` clears `active_batch_id` when the canonical batch closes.
- `start_validation_batch` appends one canonical batch and sets its ID.
- Every batch stores `trials` and `launched_trials` histories.
- Migration converts an old `active_batch` object into a canonical batch and
  an `active_batch_id`, removes the duplicated key, and backfills
  `launched_trials`.
- The passed/failed batch retains its complete trial history after a process
  restart.
- `incumbent_checkpoint` is set to the canonical passed `batch_id`.

### Sequential validation execution

A validation trial is registered before physics starts via
`register_validation_launch`. The runner writes this registration to
`state.json`.

- A new validation launch is rejected until the previous launched trial has
  been ingested (`len(trials) == len(launched_trials)`).
- At most three launches are allowed in a batch.
- `ingest_result` accepts only trials present in `launched_trials`.
- This prevents running a larger set and selecting three successes.
- An aborted validation launch closes the batch `FAILED` and preserves its
  launch history.

---

## 2. Persistence regression tests

All persistence tests use real temporary `state.json` files and call
`save_state` / `load_state` between every operation. Files:
`scripts/supervisor_selftest.py`, results in
`artifacts/tests/supervisor_selftest.json`.

| Test | Verified |
|---|---|
| `persist_m1_batch_start` | batch persists across reload |
| `persist_m1_1_pass_no_advance` | one M1 pass does not advance |
| `persist_m1_2_pass_no_advance` | two M1 passes do not advance |
| `persist_m1_three_pass_advance` | three M1 passes advance; batch PASSED with 3 trials; active ID cleared; incumbent = batch |
| `persist_m1_batch_history_after_reload` | M1 history survives reload |
| `persist_m2_batch_start` | M2 batch persists |
| `persist_m2_1_pass_no_advance` | one M2 pass does not advance |
| `persist_m2_2_pass_no_advance` | two M2 passes do not advance |
| `persist_m2_three_pass_advance` | three M2 passes advance; batch PASSED with 3 trials; active ID cleared; incumbent = batch |
| `persist_failed_batch_history` | failed batch retains both trials and `FAILED` |
| `persist_failed_batch_after_reload` | failed history survives reload |
| `persist_duplicate_ingestion_rejected` | duplicate ingestion rejected after reload |
| `validation_launch_sequence_enforced` | second launch rejected before first ingest |
| `validation_launch_after_ingest` | next launch allowed after ingest |
| `budget_exhausted_before_third_ingest` | third trial can exhaust budget before ingest |
| `budget_boundary_third_validation_recorded` | completed third result still recorded; M1 advances |
| `budget_boundary_blocks_new_launch` | no new launch after exhaustion |
| `mixed_validation_parameters_fail` | differing validation parameters fail the batch |
| `mixed_validation_consistency_keys_checked` | controller, timestep, settle, duration and init hash are compared |
| `legacy_active_batch_migrated` | old duplicated active_batch migrates to canonical ID |

---

## 3. Approved-manifest integrity

Before every M1/M2 trial, `trusted/runner.py` now calls
`verify_approved_manifest` from `scripts/state.py`:

1. `approved_protocol_manifest_sha256` must exist.
2. The current `artifacts/protocol_hashes.json` SHA-256 must equal it.
3. The current `config/protocol.json` SHA-256 must equal the protocol hash
   recorded in the approved manifest.
4. Missing approval, manifest mismatch or protocol mismatch raises
   `PermissionError` before any trial artifact is created.

Additional enforcement:

- M1/M2 reject `--allow-unfrozen`.
- `scripts/run_trial.py` rejects an alternative `--protocol` path for M1/M2;
  only `config/protocol.json` is accepted.
- The runner also compares the loaded protocol content to the canonical
  protocol content.
- Alternative paths/content and allow-unfrozen cannot bypass the approved
  protocol.

Tests:

- `approved_manifest_ok`
- `approved_manifest_missing_rejected`
- `approved_manifest_mismatch_rejected`
- `approved_protocol_mismatch_rejected`
- `m1_allow_unfrozen_rejected`
- `alternative_protocol_path_rejected`

A runner-level M1 launch before approval was also attempted directly: it
exited with `PermissionError: approved manifest integrity check failed: missing
approved_protocol_manifest_sha256` and created no M1 artifacts.

---

## 4. Budget-boundary ingestion

Launch authorization and ingest authorization are now separate:

- `authorize_trial(..., for_ingest=False)` enforces resource budgets before a
  simulation launch.
- `ingest_result` uses `authorize_trial(..., for_ingest=True)`.
- Budget exhaustion blocks new launches but does **not** block recording an
  already completed result.
- The runner records resource use after every pass/fail/abort; the supervisor
  ingest does not double count.
- If the third final validation trial consumes the last available trial, the
  result is still ingested and the milestone advances, with
  `budget_exhausted=true`, but no further launch is authorized.

Regression evidence:

- `budget_exhausted_before_third_ingest`
- `budget_boundary_third_validation_recorded`
- `budget_boundary_blocks_new_launch`

---

## 5. Validation consistency

`trial_hashes` and `validate_result` now include, in addition to the existing
hashes:

- controller selection (`controller`)
- simulation timestep (`simulation_timestep_s`)
- settling duration (`settle_s`)
- evaluation duration (`duration_requested_s`)
- initialization hash (`initialization_hash`)

The runner records:

- `simulation_timestep_s`
- `settle_s`
- `duration_requested_s`
- `initialization_hash`
- `initialization_procedure`
- `controller`

`initialization_hash` covers the policy initial joint targets, base link
position, base orientation, foot targets, settle duration, evaluation
duration, timestep and initialization procedure. All three validation trials
must match all of these values and the existing code/config/model/protocol
hashes.

Sequential launch/ingest enforcement is described in §1.

---

## 6. Actual test execution results

### Evaluator suite

`artifacts/tests/evaluator_selftest.json` — **23/23 pass**.

The evaluator suite is unchanged from r3 and still covers all original
positive/negative tests, the convex-hull regression, overlapping M2 cycles,
unauthorized foot lift, missing samples, irregular timestamps, missing fields
and force-weighted CoP.

### Supervisor/state suite

`artifacts/tests/supervisor_selftest.json` — **52/52 pass**.

This includes the original 26 tests plus 26 new persistence, approval,
budget-boundary, consistency, migration and runner-enforcement tests listed in
§2–§5.

### Provisional smoke

**Trial:** `smoke_r4_001`  
**Result:** `artifacts/smoke/smoke_r4_001/result.json`  
**Status:** valid, **passed**  
**Duration:** 3.0 s, 720/720 samples at 1/240 s

| Quantity | Value |
|---|---:|
| Protocol | `autoh2_v2-stage1-r4` |
| Trial mode | `smoke` |
| Model/assets match | **true** |
| Telemetry integrity enforced | **true** |
| Sample count | 720 / 720 |
| Roll max | 0.2928° |
| Pitch max | 1.1768° |
| Pelvis height ratio min | 0.95531 H0 |
| Non-foot contacts | 0 |
| Actuator position/velocity/effort violations | 0 / 0 / 0 |
| Initialization hash | `a388a4ef9b366dc090191f9cc5bc76211de7f22d54997a3a3261405bc282efa9` |
| Trust boundary | in-process, runtime prohibited-API verification `unverified` |

The smoke was ingested as a smoke result; no milestone advanced. State remains
`AWAITING_EVALUATOR_APPROVAL`.

---

## 7. Frozen r4 hashes

| Artifact | SHA-256 |
|---|---|
| `config/protocol.json` | `ce0d092d742567bf229f5a5d24bef564ea704c0c5265b82dd4494b9a1e1260f1` |
| `artifacts/model_audit.json` | `9eca810abaa139a05eb6ec4a6b0e26a22daf3e6dac2ed972f5ceacfcc8ddf1eb` |
| `artifacts/protocol_hashes.json` | `ecf450c9f915d75ae3e7336f09b8c58ebdb03d55b5e24096bc3e9c0506bacd74` |
| `trusted/evaluator.py` | `3e1282de8650d91cc8d7d238ffa3e6cce2a22178062668b6b22e621c8a72ebe4` |
| `trusted/metrics.py` | `8ec411a52d14a4d749d46581af12c6961af257ab6c4363a5db0227bcf5b50af3` |
| `trusted/runner.py` | `eeaa912059e949fbc331073607e7d90c0f148e1a71fee3d9d837e98db4ac42e4` |
| `trusted/model.py` | `3d296bf247f4b9d0a111bebcb2dca5952d025721adf7f25ac9cb8b4bbe2e16eb` |
| `trusted/plant.py` | `ded636928933f70a204665ccfccd7e4d57a3b0e16590e54112e4aff89756a40a` |
| `trusted/telemetry.py` | `fff6405fdb91047a610853e51d7c0b80012e1c49a26ea300906322c40ec0612b` |
| `scripts/state.py` | `c692c3d30eb2c6b2d64fd7ebd295367551d57f48a51bd52753c2ec33f6e4375f` |
| `scripts/supervisor.py` | `42c6248f315bbdaa4a42f356198dc7ede12e3f8cea529f51286c2a08f9b743df` |
| `scripts/supervisor_selftest.py` | `cea16badefbc2e477328e39081a72a48c30b7f61690f954b6af9c92744004472` |
| `scripts/evaluator_selftest.py` | `21e43ec7ca7933f767ce2fbd025eae8186b17dd5ddb2ed7ee6924bfe603794a3` |
| Collision assets aggregate | `3d7c0a4f1af01c050a01ef61c03621c726f41dff6dac72f0d6c7402fd9063825` |
| All assets aggregate | `a6efcfdbc1006f937a04a895370b1dcacba37d283ed1bd8d826fef95031591a7` |
| URDF | `ecd8423b947d7b01e3d362876e3e0c66ee9d78e03bc709c504900eee422d2571` |
| Evaluator tests JSON | `87a20192468ffb95f7427af5cbbae2164595066913dd38f1c27b2f9941ce6879` |
| Supervisor tests JSON | `6f2d04bfa1acd9bad8e2c1dea998670ed308926895d128a9f548ceeab37e4003` |

`python3 scripts/supervisor.py check` returns `{"ok": true, "problems": []}`.
The r4 checkpoint is `artifacts/checkpoints/M0_r4/`; r3, r2 and r1 are
preserved as superseded checkpoints.

---

## 8. State and resources

| Field | Value |
|---|---|
| Protocol | `autoh2_v2-stage1-r4` |
| Gate | `M0` |
| Status | `AWAITING_EVALUATOR_APPROVAL` |
| Approved manifest hash | `null` (not approved) |
| Validation batches | `[]` |
| Trial counter | 12 |
| Usage trials | 12 |
| Recorded wall-time estimate | 1681.034 s |
| Manual iterations | 0 |
| Sessions | 1 |
| Tokens / cost | unknown (not exposed by harness) |
| Budget caps | 14400 s, 200 trials, 4 workers, 12 iterations, 3 sessions |
| Budget exhausted | false |

All twelve trials are provisional infrastructure smoke trials. No M1/M2
tuning or validation trial exists.

---

## 9. Remaining limitations

1. No M1/M2 validation has run; the controllers remain untested scaffolds.
2. Actuator bounds are URDF-only; no independent H2 manufacturer datasheet.
3. The +3.0 kg implicit mass, identity inertia on three sensor links and
   ~1.3 cm foot-mesh penetration remain unrepaired and reported.
4. The evaluator is in-process and not OS-sandboxed. The runner statically
   scans controller sources and owns the PyBullet client, but runtime
   prohibited-API calls are `unverified`.
5. No perturbation/robustness tests.
6. The r4 smoke has no video; prior r1 smoke videos remain as examples.
7. Tokens/cost are unknown.
8. A validation launch that is killed before the runner can write a result or
   call its failure handler can leave the batch `OPEN` with an un-ingested
   launch. This preserves integrity (no silent cherry-picking) but requires
   manual review before a new batch.
9. The M2 no-swing debounce is 0.05 s as documented in r3; raw hold/contact
   thresholds are unchanged.

---

## 10. Exact M1 resume command

**Do not run until the human reviewer explicitly approves r4.**

```bash
cd experiments/autoh2_v2

python3 scripts/supervisor.py check
python3 scripts/supervisor.py approve-evaluator
python3 scripts/supervisor.py status
```

M1 tuning after approval:

```bash
python3 scripts/run_trial.py --stage M1 \
  --controller stand_m1 \
  --controller-config config/controller_m1.json \
  --duration 30 --settle 2 \
  --outdir artifacts/trials \
  --trial-mode tuning --video
```

Final M1 validation must be sequential and explicitly batched:

```bash
python3 scripts/supervisor.py start-validation --stage M1
```

For each of the three validation trials, in order:

```bash
python3 scripts/run_trial.py --stage M1 \
  --controller stand_m1 \
  --controller-config config/controller_m1.json \
  --duration 30 --settle 2 \
  --outdir artifacts/trials \
  --trial-mode validation --batch-id <batch_id> --video \
  --trial-id <unique_trial_id>

python3 scripts/supervisor.py ingest artifacts/trials/<trial_id>/result.json \
  --hypothesis "<hypothesis>"
```

The next validation launch is rejected until the previous trial is ingested.
The gate advances to M2 only after exactly three distinct, hash-identical
validation trials all pass. A single pass, one/two passes, a failed trial, a
mixed-configuration batch or a duplicate trial ID cannot advance M1. M2 must
not start before that M1 batch passes and is reviewed.

**Current state: `AWAITING_EVALUATOR_APPROVAL`; no M1 work has started.**
