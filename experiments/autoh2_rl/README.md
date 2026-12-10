# AutoH2-RL publication package

Compact, self-contained package of the final AutoH2-RL results. The full
experiment remains in the parent workspace and on the HDD; nothing here replaces
the raw evidence.

| file | content |
|---|---|
| `AUTOH2_RL_FINAL_REPORT.md` | corrected final report (RL-0 … RL-6, hardware, autonomy, statistics) |
| `RL6_INDEPENDENT_EVALUATION_REPORT.md` | corrected independent evaluation report (six nominal-state trials) |
| `evaluation_summary.json` | machine-readable per-trial results and classification |
| `FINAL_CANDIDATE_MANIFEST.json` | immutable runtime contract of the selected candidate |
| `budget_accounting.json` | complete GPU-job ledger and CPU-rendering ledger |
| `training_run_summary.json` | all 42 training runs with checkpoint hashes |
| `evaluator_extension_provenance.json` | PyBullet slip extension: hashes, failure, diff, preserved semantics |
| `artifact_inventory.json` | SHA-256 of reports, manifests, results, telemetry, checkpoints, videos |
| `videos/newton_1001_{side,front}_tracking.mp4` | representative Newton trial (seed 1001) |
| `videos/pybullet_1001_{side,front}_tracking.mp4` | representative PyBullet trial (seed 1001) |

Videos are unmodified copies of the recorded-state replays: chronological frames,
`REPLAY` labelling, timestamp and forward displacement overlay, and the source
telemetry SHA-256 in the corresponding `replay_metadata.json` of the original
directory.

Formal outcome: **FAILED** (Newton 0/3). Functional outcome: sustained alternating
locomotion in Newton. Cross-simulator: no transfer (PyBullet fall at 8.020 s).

The selected candidate is NON-PASSING: it exceeds the frozen physical stance-slip
threshold (0.03 m) by 0.9-2.2 mm in every nominal-state trial.

Publication requires separate human authorization; this package is prepared but
not published.
