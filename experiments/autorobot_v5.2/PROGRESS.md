# PROGRESS — AutoRobot v5.2 (extended campaign)

## Final stage (2026-12-21 18:20 +03:00): EXTENSION COMPLETE — awaiting human review
- **Selected policy after extension: exp006 model_500 (exact exp004 replication, training
  seed 44, SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`)
  → `best/policy.pt`.** Original exp004 reference (seed 42, model 1999, SHA-256
  `47180e7b…b485938`) is immutable in `archive/original_campaign_20261221/` and
  `output/exp004/`.
- **Stage A long-horizon (600 s × 10 new scenarios)**:
  - Kinematic oracle: 315–339 cells (82.9–89.4%, mean 85.56%), 0 collisions; 0/10 reach
    90% or 100%; stagnation ≤13.9 s, no run ≥20 s; late slowdown is fixed-oracle navigation,
    not an implementation failure.
  - exp004 reference: 10/10 full horizon, 0 falls, **0 collisions**, 337.7 cells mean
    (89.65%, max 92.0%, 4/10 ≥90%, 0/10 100%), coverage ratio 1.048, lin 0.0852, ang
    0.0489, work/m 82.92, gait pass 10/10; long video verified (18,000 frames/600 s, no
    fall, 342/376 cells). Report `output/exp004/long_horizon/REPORT.md`.
- **Stage B replications (exact exp004, only seed changed; programmatic config diffs)**:
  - exp005 seed 43: 2000 iters, 0.7033 GPU-h; validation selected 1999 passes 14/14+3/3
    (lin .0845, ang .0517, unique 15.1, cov ratio 1.032, stance .719/.458/.332/.735,
    symmetry index .332, work/m 96.92); historical final passes; functional replication,
    not a symmetry improvement.
  - exp006 seed 44: 2000 iters, 0.6306 GPU-h; validation selected 500 passes 14/14+3/3
    (lin .1138, ang .0541, unique 16.8, cov ratio 1.143, stance .647/.594/.573/.600,
    symmetry index **.0402**, work/m 87.48, 0 falls, 1 collision episode 5%); historical
    final passes; **selected final candidate**.
- **Stage C exp007 refinement (seed 42, + gait_symmetry reward −0.6/s during forward cmd)**:
  2000 iters, 0.6333 GPU-h; config diff = new reward term only (agent identical). Selected
  model_1000 passes 14/14+3/3 (lin .090, ang .046, unique 16.7, cov ratio 1.146, stance
  .741/.544/.559/.629, symmetry index .133, E/m 109.41); symmetry improved vs exp004 but
  work/m exceeds predeclared 1.20× safeguard (106.61) → ineligible; not selected.
- **Stage D selection (frozen in `output/extension_selection.json` before new holdout)**:
  exp006@500 chosen by lowest symmetry index among eligible convincing improvements.
- **New independent holdout (maps 15000–15019/starts 16000–16019, evaluated once)**:
  exp004 ref and exp006 both pass 14/14+3/3, 0 falls/collisions. exp006 vs exp004: lin
  0.1128 vs 0.0893, ang 0.0529 vs 0.0546, unique 16.85 vs 16.35, coverage ratio 1.177 vs
  1.146, stance .642/.593/.571/.592 vs .634/.469/.353/.698 (index .0354 vs .255), work/m
  88.12 vs 88.12, gait pass 1.0, diag 0/12 falls. No replacement after inspection.
- **Long-horizon exp006 reused benchmark**: 10/10, 0 falls, 344.0 cells mean (91.32%, max
  93.9%, 7/10 ≥90%, 0/10 100%), coverage ratio 1.068, lin .1129, ang .0506, work/m 84.72,
  gait pass 10/10, balanced stance .632/.583/.559/.582; **3/10 episodes brief collisions
  (92 steps total, 0.03% time, max 237 N)** vs exp004 0 collisions — documented trade-off.
  Long video verified (18,000 frames/600 s, no fall, 354/376 cells, 0 collision steps).
  Report `output/exp006/long_horizon/REPORT.md`.
- **Gait diagnostics** (`gait_diagnostics.json` for exp004/5/6/7): exp006 best slip
  balance, near-zero front-limb interference (0.01% vs 8.24% exp004), front foot-y min
  0.220 m (vs 0.140), hind outward mean −0.101/−0.119 m (no protrusion), longest no-contact
  ≤0.22 s (validation).
- **Budget**: cumulative training **3.8522 of 4.0 GPU-h** (previous 1.885 + exp005 0.7033 +
  exp006 0.6306 + exp007 0.6333); remaining 0.1478 GPU-h unused. Extension evaluation/video
  ≈4.1 process-hours (separate budget). No active processes; no orphans.
- **Artifacts**: `EXTENSION_REPORT.md`, updated `FINAL_REPORT.md`/`README.md`/
  `EXPERIMENT_LOG.md`/`RESEARCH_SOURCES.md`/`state.json`/`output/results.csv` (exp001–007),
  `best/` (exp006), `archive/original_campaign_20261221/`, `output/exp001..exp007`
  reports/config/logs/checkpoints/evals/videos, long-horizon dirs for exp004/exp006,
  frozen `evaluation_protocol/extension_protocol.json`.
- **Next action**: none — stop and await human review. No budget extension requested.
