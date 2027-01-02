# REPRODUCIBILITY AUDIT — V17-SWITCH-R01_5

Generated: 2027-01-02T05:39:55.510917+00:00

## Environment and constraints

- Conda env `env_isaaclab`, Python 3.12, PyTorch CUDA, Isaac Lab/Newton Go2 stack.
- GPU: approved RTX 5080 UUID `GPU-66251a8f-65de-f508-e71c-e225a16d7f90` only; RTX 3090 never used; `CUDA_VISIBLE_DEVICES` pinned.
- Physics dt 0.005 s, decimation 4, 50 Hz control verified in live preflight.
- All writes inside v17; `PYTHONDONTWRITEBYTECODE=1`, caches under v17 `.cache`, read-only imports of v14/v15/v16.
- Base protocol `<WORKSPACE_ROOT>/autorobot_v17/configs/protocol_frozen_r12.json` SHA-256 `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518` unchanged.
- Frozen manifest `<WORKSPACE_ROOT>/autorobot_v17/configs/manifest_frozen_r15.json` SHA-256 `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6`.

## Pre-GPU CPU checks

- CPU unit tests all_pass=True n_checks=52.
- C03 adapter CPU parity all_pass=True n_checks=32.
- WALK DPVC CPU parity all_pass=True n_checks=6.
- Recovery-start audit saved: `forensic/recovery_start_audit.json`; C03 B rendered severe_base_head tick 33; A rendered 40 s benign timeout; DPPC never activated in any right clip.

## GPU budget and process accounting

- Cap 1200 s; used 800.0 s; remaining 400.0 s.
- Ledger entries: starts=8 ends=8 unclosed=[] failed_launches=0.
- Active GPU compute apps at close: `[]`; tmp marker present=False.
- Live preflight all_pass=True.

## Preservation and hashes

- Previous v17 snapshot checked files: 765; all_unchanged=True; changed=[].
- Default registry hashes unchanged: True.
- External expected hashes OK: True.
- Frozen override+case manifest: `manifest_frozen.json` / `configs/manifest_frozen_r15.json` SHA-256 `85cd5aa3a2b49786ba49dabe79b1c2e79d09a71944b4ed2ece8958e22990f3d6`; base protocol copy hash OK=True.

## Post-freeze observation/reporting-only fixes

- No control, physics, runner decision logic, adapter, protocol, gate or case-order change was made after GPU freeze. After GPU execution, three CPU-only analysis/reporting defects were fixed without touching any GPU run: (a) per-walk segment measured yaw is now computed by unwrapping quaternion yaw directly instead of differencing the scheduler per-segment-resetting `yaw_unwrapped` trace field; (b) continuity summary flags derive from stored entry logs; (c) Stage A threshold text uses the computed 589.35 N severe base/head threshold. `audits/code_provenance_at_freeze.json` preserves pre-GPU code hashes; `audits/code_provenance.json` records final code hashes; physical result JSON/traces and videos are unchanged.

## External temp staging disclosure and remediation

- Inherited parent-shell `TMPDIR` pointed at `autorobot_v16/.tmp`; because the initial runner used `os.environ.setdefault`, Isaac Lab USD staging created 14 temporary `isaaclab_usd_*` directories (42 files) and touched `hub-inkoziev.lock` there during the 8 GPU stages. These were identified by timestamps, listed in `audits/external_temp_cleanup.json`, and removed at close (remaining new dirs: 0).
- No v14/v15/v16 source, checkpoint, manifest, config, report, trace, video or artifact was modified; all frozen input hashes remain exact. No v16 `.cache` files were modified after 08:16 local (the v17 preflight explicitly used v17 caches). Future r15 runs force `TMPDIR`/`TEMP`/`TMP` and all cache/torch/warp/cuda/triton/pycache paths under `autorobot_v17/.cache` regardless of inherited environment.

## Video verification

- Required main videos present: True.
- All existing videos verified: True.
- `back_recovery_full_sequence.mp4` role=main_rendered sha=05d98eccb6a2c026 frames=1987 duration=66.234s sim=66.22s status=SUCCESS checks_ok=True
- `side_right_171022_full_sequence.mp4` role=main_rendered sha=fe5e7621b6a26410 frames=2000 duration=66.667s sim=66.66s status=SUCCESS checks_ok=True
- `side_left_171011_full_sequence.mp4` role=main_rendered sha=0f662a56f63224dc frames=2035 duration=67.834s sim=67.82000000000001s status=SUCCESS checks_ok=True
- `back_171003_0p45_control.mp4` role=paired_control sha=7b7127f6f5fa83be frames=2831 duration=94.367s sim=94.34s status=FAILED/PARTIAL checks_ok=True
- `fresh_c03_right_recovery_diagnostic.mp4` role=optional_recovery_regression sha=e23e856cde30412f frames=20 duration=0.667s sim=0.66s status=FAILED/PARTIAL checks_ok=True

## Artifact paths

- Full report: `FINAL_REPORT.md`; progress/log/state: `PROGRESS.md`, `EXPERIMENT_LOG.md`, `state.json`, `resource_ledger.jsonl`.
- Raw per-tick traces: `traces/*_trace.npz`, `traces/*_extra_r15.npz`, `traces/*_keep_pose_r15.npz`, `traces/*_walk_r15.npz`.
- Per-case result JSON: `main_rendered/`, `control_rendered/`, `headless/`, `recovery_regression/`; metrics/phases CSVs under `metrics/` and `phases/`.
- Forensic audit: `forensic/recovery_start_audit.json` and `.md`; parity: `audits/cpu_parity_c03_r15.json`, `audits/cpu_parity_walk_r15.json`; tests: `audits/cpu_unit_tests_r15.json`; preflight: `audits/preflight_r15.json`; close audit: `audits/audit_at_close.json`.

## Known limitations / caveats

- Causal following camera / natural speed; optional yaw/support overlay labels were not added to avoid altering the proven R1.3 capture contract.
- Render vs headless are separate simulator processes and can diverge; initial states and early divergence are reported explicitly, not treated as guaranteed matched physical outcomes.
- R1.3 historical comparisons use C02 Arm A posing + 0.45 rate; R1.5 main changes both posing actor and rate, while R1.5 0.45 control isolates posing actor at the same rate as R1.3.
- Source recovery right specialist remains a partial simulator policy with known rollover severe_base_head risk; this round does not retrain/repair recovery or relax any safety predicate.

Close audit all_pass: **True**
