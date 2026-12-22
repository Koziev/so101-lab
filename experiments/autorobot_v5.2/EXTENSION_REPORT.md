# EXTENSION REPORT — AutoRobot v5.2 extended experimental campaign

## 1. Was exp004's training method successfully replicated?

**Yes, functionally.** Two independent from-scratch replications with only the training
seed changed (exp005 seed 43, exp006 seed 44; programmatic dumped-config diff shows only
`/seed` and run `/log_dir` differ from exp004) both reached 2000 PPO iterations, learned
forward walking + turning + arena coverage, and produced checkpoints passing **all**
original gates on the frozen validation set, the historical final benchmark and — for
the selected seed-44 policy — the new independent holdout. No warm start, pretrained
weights or configuration changes were used. Training dynamics were quantitatively similar
(exp004/5/6 final training coverage rewards 0.0291/0.0276/0.0274 per s; collision
penalties ~0; both replications completed without numerical instability).

**However, gait symmetry is not fully reproducible:** seed 42 (exp004) and seed 43
(exp005) converged to strongly asymmetric but four-limb gaits (symmetry index 0.255 and
0.332), whereas seed 44 (exp006) converged to a balanced gait (index 0.040–0.041) by
iteration 500. Functional locomotion/coverage replicates; symmetry has a large seed effect.

## 2. Results for each independent training seed

- **Seed 42 (exp004 reference, original campaign):** validation 14/14 + 3/3 gates;
  lin error 0.0898, ang 0.0540, 16.05 unique cells, coverage ratio 1.103, stance
  0.635/0.469/0.356/0.700 (index 0.255), work/m 88.84 J/m; historical final and original
  final both passed; long-horizon 600 s: 89.65% coverage, 0 falls, **0 collisions**.
- **Seed 42 refinement (exp007, new reward):** selected model_1000: validation 14/14 + 3/3,
  lin 0.0899, ang 0.0460, 16.7 unique cells, coverage ratio 1.146, stance
  0.741/0.544/0.559/0.629 (index 0.1333), work/m 109.41 J/m; historical final passed.
  Symmetry improved 48% vs exp004, but selected-checkpoint work/m is 1.23× exp004
  (>1.20× predeclared safeguard), so exp007 is not eligible under its acceptance rule;
  the higher-symmetry model_1999 observation (index 0.0468, E/m 103.98, coverage ratio
  0.999) was not substituted post hoc.
- **Seed 43 (exp005):** validation selected model_1999: 14/14 + 3/3, lin 0.0845, ang
  0.0517, 15.1 unique cells, coverage ratio 1.032, stance 0.719/0.458/0.332/0.735
  (index 0.3318), work/m 96.92 J/m; historical final passed 14/14 + 3/3. Functional
  replication success, symmetry worse than exp004.
- **Seed 44 (exp006):** validation selected model_500: 14/14 + 3/3, lin 0.1138, ang
  0.0541, 16.8 unique cells, coverage ratio 1.143, stance 0.647/0.594/0.573/0.600
  (**index 0.0402**), work/m 87.48 J/m; historical final passed 14/14 + 3/3; new
  independent holdout passed 14/14 + 3/3 (0 falls, 0 collisions, index 0.0354, coverage
  ratio 1.177, work/m 88.12). Checkpoint 1000 also passed with index 0.025 and zero
  collisions but was not selected by the mandated highest-coverage-ratio checkpoint rule.
- **Seed sensitivity conclusion:** seeds 42/43 produce asymmetric gaits; seed 44 produces a
  balanced gait. This is an empirical seed effect observed with identical training method,
  not caused by the exp007 reward (which was not used in exp005/6).

## 3. Does the original exp004 policy sustain long-duration locomotion?

**Yes.** On 10 newly seeded 600 s scenarios (maps 11000–11009, starts 12000–12009), with
no timeout reset and metrics frozen at any fall: 10/10 full-horizon completions, **0 falls,
0 collisions**, 0 N obstacle contact, gait gate 10/10, lin error 0.0852 m/s, ang error
0.0489 rad/s, mean speed 0.646 m/s, work/m 82.92 J/m. The 600 s video episode 0 (predeclared)
verified, no fall, 342/376 cells. Coverage curve continues rising throughout 600 s; no
sustained stationary or navigation-stagnation collapse (longest active-command stagnation
13.2 s, zero runs ≥20 s). The 600 s video (`output/exp004/long_horizon/video.mp4`, 18,000
frames, 600 s, H.264) was verified `all_ok=true`.

## 4. Maximum and mean arena coverage in long-duration evaluation

| Policy | Mean unique cells [min,max] | Mean coverage [min,max] | Episodes ≥90% | Max coverage | 100% reached | Kinematic ref mean |
|---|---:|---:|---:|---:|---:|---:|
| exp004 reference | 337.7 [327, 345] | 89.65% [86.3, 92.0] | 4/10 | 92.0% | 0/10 | 322.3 (85.6%) |
| exp006 selected (reused benchmark) | **344.0 [336, 352]** | **91.32% [88.7, 93.9]** | **7/10** | **93.9%** | 0/10 | 322.3 (85.6%) |
| exp006 long video episode 0 | 354/376 | 94.1% | — | 94.1% | no | — |

The kinematic oracle reference itself reaches only 82.9–89.4% (mean 85.56%) in 600 s
(0/10 reach 90%, 0/10 reach 100%; revisits mean 167.5; active-command stagnation ≤13.9 s,
zero runs ≥20 s). Complete coverage is not achievable by the fixed nearest-unvisited
oracle on these scenarios within 600 s; late-stage slowdown is due to longer travel
between far-apart remaining cells and repeated revisits, not an implementation failure or
policy fault. Both learned policies exceed the reference coverage by ~5–7%. No episode
reached 100%, so the post-completion no-target branch was not exercised (logic: target=-1,
command ramps to zero).

## 5. Remaining locomotion or navigation failure modes

- **Navigation/oracle limitation (shared by reference and policies):** 100% coverage not
  reached in 600 s; 3/10 exp004 and 3/10 exp006 episodes below 90%; nearest-unvisited
  oracle revisits ~191–201 cells and makes long late trips. Not a locomotion failure, but
  the 20 s coverage benchmark could be extended by a better planner (new planner out of
  scope; oracle left unchanged).
- **exp006 long-horizon collisions (new finding):** the selected exp006 policy had brief
  obstacle/wall contacts in **3/10** long episodes (92 control steps total = 1.84 s of
  6000 episode-seconds, 0.03%; ep4 69 steps, ep5 16, ep7 7; max force 237.1 N; footprint
  clearance min −0.155 m), with no falls and full completion/coverage in all. exp004 had
  zero collision steps in its canonical long run. Its 20 s validation had 1/20 collision
  episode (0.5 s); historical and new holdouts had 0/20. This is a genuine robustness
  trade-off of the slightly faster, more balanced exp006 gait, likely policy tracking
  deviation near obstacles under the fixed oracle; it is reported, not concealed.
- **Gait asymmetry (seed 42/43):** exp004 and exp005 remain strongly asymmetric (hind
  stance 0.356 vs 0.700; ground-force ratio ~2.4); exp006/exp007 improve this.
- **exp007 trade-offs:** seed-42 symmetry reward improves symmetry/tracking but raises
  work/m to 109.4 J/m (+23%) and leaves large straight-fast lateral drift in its
  historical final diagnostic (2.45 m over 6 s, yaw bias 0.385 rad) and 2/12 diag falls at
  later checkpoints 1500/1999; selected 1000 has 0 diag falls but work/m fails safeguard.
- **Standing/turning exploitation:** eliminated in exp004–exp007 by conditional tracking
  rewards + curriculum; no recurrence in successful runs.
- **Other limitations:** stock Go2 self-collisions disabled; kinematic obstacles/walls;
  simulation-only; deterministic actor without map/visited observations.

## 6. exp007 hypothesis and outcome

- **Problem:** exp004's four-limb gait is markedly left-right asymmetric (validation
  stance 0.635/0.469/0.356/0.700; index 0.255; RL/RR ground forces 24/58 N; RR leg work
  ~1.6× RL; ~1 m straight lateral drift).
- **Mechanism (one focused change):** add
  `gait_symmetry = −0.6·(|EMA_FL−EMA_FR| + |EMA_RL−EMA_RR|)` [per second], EMA tau 1.0 s
  of per-foot ground-contact indicator, active only when forward command `vx>0.10 m/s`
  (pure in-place turns excluded). Initial penalty at exp004 asymmetry ~0.31/s (~11–12% of
  positive tracking). All else identical to exp004; seed 42; fresh init; no energy penalty.
- **Outcome:** selected model_1000 passes all validation gates and reduces the symmetry
  index from 0.255 to **0.1333** (48% reduction) while improving lin error to 0.090,
  ang error to 0.046, coverage ratio to 1.146 and keeping historical final gates passed
  (index 0.137). Model_1999 reaches index 0.0468, lin 0.077, cov ratio 0.999, E/m 103.98.
  **However** selected model_1000 work/m is 109.41 J/m = 1.23× exp004, exceeding the
  predeclared 1.20× energy safeguard (106.61 J/m), so exp007 is **not eligible** as an
  improvement; it was not selected and its model_1999 observation was not substituted.
  The hypothesis that explicit contact-balance reward can induce symmetry on seed 42 is
  supported; the stronger claim that it yields a net improvement over exp004 within the
  energy safeguard is not (exp007 fails that criterion). exp006 achieves lower asymmetry
  and exp004-like efficiency without an extra reward.

## 7. Did gait symmetry improve?

**Yes, for the selected policy (exp006@500) and for exp007 relative to exp004.**
- exp004 validation index 0.2547 (stance |FL−FR| 0.165, |RL−RR| 0.344) → exp006@500
  **0.0402** (|FL−FR| 0.053, |RL−RR| 0.029), an **84% reduction**; new holdout index
  0.255→**0.0354**. Forces: exp004 37.3/36.5/24.1/57.7 N (RL/RR ratio 2.39) → exp006
  validation 37.8/32.9/40.2/45.8 N (1.14); new holdout 37.8/32.8/40.2/45.7 N. Per-leg work
  exp006 validation 324.6/337.6/198.9/224.2 J (all limbs active, no unloaded limb).
- Max continuous moving no-ground-contact run: exp004 validation RL 0.74 s [max 1.12] →
  exp006 all feet ≤0.22 s; new holdout exp004 RL 0.86 s → exp006 RL 0.22 s.
- Long-horizon gait stays balanced for exp006 (stance 0.632/0.583/0.559/0.582, gait pass
  10/10, no-contact max ≤0.26 s) vs exp004 (0.626/0.472/0.356/0.688, RL max 1.18 s).
- exp007@1000 validation index 0.1333 (48% reduction) but higher energy; not selected.
- Supplementary gait diagnostics (20 validation scenarios; body-origin slip proxy):
  | metric | exp004 | exp005 | exp006 selected | exp007@1000 |
  |---|---|---:|---:|---:|
  | mean slip speed FL/FR/RL/RR (m/s) | 0.053/0.049/0.047/0.035 | 0.051/0.047/0.050/0.036 | 0.047/0.044/0.045/0.045 | 0.051/0.064/0.040/0.032 |
  | front-limb interference step fraction (%) | 8.24 | 3.36 | **0.01** | 5.21 |
  | min front foot-y separation (m) | 0.140 | 0.166 | **0.220** | 0.113 |
  | min front foot distance (m) | 0.175 | 0.201 | **0.232** | 0.133 |
  | front foot crossing fraction | 0 | 0 | 0 | 0 |
  | hind outward mean RL/RR (m) | −0.017/−0.124 | −0.061/−0.117 | **−0.101/−0.119** | −0.091/−0.095 |
  | hind outward p95 RL/RR (m, episode means) | +0.074/−0.082 | +0.059/−0.072 | **−0.032/−0.049** | +0.004/−0.048 |
  exp006 has the lowest slip (balanced across feet), near-zero front-limb interference and
  no hind foot protruding outward (both hind feet sit slightly inward of nominal, symmetric).
  Open-plane diagnostics: exp004 straight lateral drift ~1.01–1.03 m and yaw bias
  0.018–0.052 rad/s → exp006 0.49–0.71 m and ~0.00–0.014 rad/s; turning asymmetry is
  comparable (turn_ccw actual ω 0.525 vs turn_cw −0.534 for exp006; 0.515/−0.468 for exp004)
  and is treated as natural turning asymmetry, not a gate defect.

## 8. Did energy efficiency improve without sacrificing locomotion quality?

**No improvement; equal within noise, with trade-offs.** exp004 validation work/m 88.84
J/m; exp006@500 87.48 J/m (1.5% lower); new holdout exactly 88.12 vs 88.12 J/m; long
horizon exp006 84.72 vs exp004 82.92 J/m (~2% higher). Mechanical work per metre was
therefore essentially unchanged for exp006 (not selected for energy), while its energy
efficiency did not degrade materially. exp007@1000 was 23% less efficient (109.41 J/m)
and was rejected by the energy safeguard; exp005 was 9% less efficient (96.92 J/m).
No policy was selected on lower energy alone; loc/coverage/safety/gait gates decided.
Mechanical work is a control-rate (50 Hz) `Σ|τ_applied·q̇|` proxy, not electrical energy.

## 9. Which policy was ultimately selected and why?

**exp006 model_500 (seed 44, SHA-256
`279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`) → `best/policy.pt`.**
Selection was frozen in `output/extension_selection.json` at 17:32 before the new holdout
was evaluated. Rule: (1) mandatory original arena+diagnostic gates; (2) functional
non-degradation (fall 0, coverage ratio ≥0.90, unique ≥14, lin error ≤0.12, ang error
≤0.08, diagnostic falls 0); (3) convincing predeclared improvement in targeted gait
symmetry plus energy safeguard; (4) lowest validation gait symmetry index among eligible
candidates (tie-break coverage, tracking, energy). Results:
- exp004 reference: gates pass; index 0.2547 (baseline).
- exp005@1999: gates pass; index 0.3318 worse → not an improvement.
- exp007@1000: gates pass, index 0.1333, but E/m 109.41 >1.20×88.84=106.61 → ineligible.
- **exp006@500: gates pass, index 0.0402 lowest, coverage ratio 1.143, unique 16.8, lin
  0.1138≤0.12, ang 0.0541, E/m 87.48≤88.84, diag falls 0 → selected.**
On the new independent holdout both exp004 and exp006 passed all gates; exp006 gave 0
falls/collisions, 16.85 vs 16.35 unique cells, coverage ratio 1.177 vs 1.146, equal E/m,
symmetry 0.035 vs 0.255, with lin error 0.113 vs 0.089 m/s and slightly more crouched
height (0.367 vs 0.383 m) as trade-offs. **This is generalization across new evaluation
scenarios, distinct from reproducibility across training seeds (Section 2).** The original
exp004 policy and artifacts remain immutable in `archive/original_campaign_20261221/` and
`output/exp004/`.

## 10. Total training and evaluation GPU time

- **Training (RTX 5080, cumulative cap 4.0 GPU-h):** previous campaign 1.885 + extension
  exp005 0.7033 + exp006 0.6306 + exp007 0.6333 = **3.8522 GPU-h**; remaining
  **0.1478 GPU-h** unused. No extension training exceeded its budget check; no extension
  training runs failed or were resumed. Breakdown: exp005 wall 2532 s (includes early
  contention with Stage A long video), exp006 2270 s, exp007 2280 s. GPU peaks: exp005
  5566 MiB/99%/66 °C, exp006 4599 MiB/78%/66 °C, exp007 4599 MiB/79%/66 °C.
- **Evaluation/video (separate from training budget, measured process wall-time sums; many
  jobs ran in parallel so elapsed wall time is smaller):**
  - Extension evaluation JSON runs (exp004 new holdout; exp005/6/7 validation, historical
    final, new holdout) = 21 runs, **10,208.7 s = 2.84 h** process-wall sum.
  - Extension long-horizon policy evaluations: exp004 first pass 295 s + canonical 595 s +
    exp006 705 s = **0.44 h**; kinematic oracle qualification 33 s CPU.
  - Supplementary gait diagnostics: 4 policies ≈7.3 min each → **~0.49 h** process-wall.
  - Videos (recording scripts only, plus ~20 s env build each): exp005/6/7 20 s videos
    ~68.7 s total; exp004 long video 813 s; exp006 long video 430 s → **~0.37 h**.
  - Extension evaluation/video total ≈ **4.1 process-hours** (plus small env-build/probe
    overheads). Original campaign evaluation/video process-wall from archived logs was
    ~4.0 h; project-wide reported separate from training.
- All training/evaluation/recording processes have terminated; no orphans remain.

## 11. Remaining scientific limitations

- Long-horizon full coverage (100%) not reached by fixed oracle within 600 s; improving
  planner/navigation is future work and not attributed to locomotion.
- exp006 has brief long-horizon obstacle contacts in 3/10 episodes (0.03% of time, no
  falls); collision avoidance robustness over very long horizons is inferior to exp004's
  zero-collision run and not fully explained (slightly faster gait / larger tracking error).
- Seed sensitivity: only three training seeds for the base method (42, 43, 44) plus seed 42
  refinement; exp006's balanced gait may be a fortunate initialization basin. No claim that
  seed 44 reproduces symmetry distributions without more seeds.
- exp007's explicit symmetry reward was tested on one seed only and increased work/m;
  energy-symmetry Pareto trade-off not optimized.
- Single robot (Go2), flat floor, kinematic rigid obstacles/walls, Newton MJWarp only;
  stock self-collisions disabled; body-origin foot-slip proxy and 50 Hz mechanical work
  proxy; no sim-to-real, no vision/learned perception, no learned planning.
- exp006 remains slightly more crouched and has higher linear tracking error than exp004;
  left-right front/hind work distribution is balanced L-R but front legs do ~1.5× hind work
  over 600 s.
- New holdout was evaluated once after selection and not used for tuning; historical
  final scenarios and long-horizon scenarios are reused benchmarks, explicitly not new
  independent holds.

## 12. Recommended directions for the next AutoRobot experiment

1. **Robustness-focused refinement of exp006:** add a mild collision-margin / clearance
   penalty or reduce speed slightly near obstacles to eliminate the 3/10 long-horizon
   contact episodes while preserving the balanced gait (selection target: zero long-run
   collisions, symmetry index ≤0.08, work/m ≤ exp004+5%).
2. **Multi-seed symmetry study:** train seeds 45–48 with the base method and/or mirror-
   symmetry policy augmentation to test whether exp006's balanced gait is reproducible
   across seeds without an energy penalty.
3. **Navigation-aware benchmark:** if allowed in a future task, improve the planner
   (e.g., frontier/coverage path planning) to test full coverage; keep it separate from
   locomotion-policy metrics.
4. **Energy-gait Pareto study:** combine exp006-like balance with a weak nonlinear
   excess-power term (e.g., 1–3% of positive tracking) and test whether work/m can fall
   below 80 J/m without losing symmetry or coverage.
5. **Long-duration safety scaling:** evaluate 600–1200 s with collision telemetry and
   occasional push/terrain perturbations; report collision events separately from falls.

## Compact comparison table exp001–exp007 (validation unless noted; all failed configs included)

| Exp | Seed | Configuration / change | Iterations / status | Train GPU-h | Validation gates (arena+diag) | Falls / coll ep frac | Lin err (m/s) | Ang err (rad/s) | Unique cells | Coverage ratio | Stance asymmetry index | Work/m (J/m) | Historical final | New holdout | Long \(600 s\) | Video 20 s |
|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|
| exp001 | 42 | stock tracking + coverage/collision/limb; energy 0 | 2500 complete, failed | 0.783 | 9/14 + 0/3 (best-avail. 500) | 0.00 / 0.00 | 0.053 | 0.794 | 1.0 | 0.070 | 0.012 (stationary; not meaningful) | 519.1 | n/a | n/a | n/a | 1/375, no fall |
| exp002 | 42 | gated lin kernel; angular weight 1.5 | stopped 578/2500, failed | 0.211 (+0.031 fail) | 8/14 + 2/3 (model 550) | 0.05 / 0.15 | 0.780 | 0.087 | 1.05 | 0.074 | — (turning-only) | 151.8 | n/a | n/a | n/a | 1/375, no fall |
| exp003 | 42 | + heading curriculum 800 iters | stopped 326/2200, failed | 0.114 | 8/14 + 1/3 (model 300) | 0.00 / 0.00 | 0.382 | 0.483 | 1.0 | 0.070 | — (stationary) | 183.2 | n/a | n/a | n/a | 1/375, no fall |
| exp004 | 42 | + angular progress gate; 2000 iters | 2000 complete, success (reference) | 0.626 | 14/14 + 3/3 | 0.00 / 0.00 | 0.0898 | 0.0540 | 16.05 | 1.103 | 0.2547 | 88.84 | pass 14/14+3/3 | pass 14/14+3/3 | 89.65%, 0 fall, 0 coll | 15/375, no fall |
| exp005 | 43 | exact exp004 replication | 2000 complete, functional success, not selected | 0.7033 | 14/14 + 3/3 | 0.00 / 0.00 | 0.0845 | 0.0517 | 15.1 | 1.032 | 0.3318 | 96.92 | pass 14/14+3/3 | not selected | not run | 15/375, no fall |
| **exp006** | **44** | **exact exp004 replication** | **2000 complete, selected** | **0.6306** | **14/14 + 3/3** | **0.00 / 0.05** | **0.1138** | **0.0541** | **16.8** | **1.143** | **0.0402** | **87.48** | **pass 14/14+3/3** | **pass 14/14+3/3; sym 0.035** | **91.32%, 0 fall, 3/10 coll** | **17/375, no fall** |
| exp007 | 42 | exp004 + gait symmetry reward −0.6/s | 2000 complete, all gates pass, not selected (energy safeguard) | 0.6333 | 14/14 + 3/3 | 0.00 / 0.00 | 0.0899 | 0.0460 | 16.7 | 1.146 | 0.1333 | 109.41 | pass 14/14+3/3 | not selected | not run | 17/375, no fall |

exp001–exp003 metrics are best-available selected checkpoints of failed runs and are not
directly comparable (different reward formulations; stationary/turning). exp004–exp007
share identical reward formulation; exp007 adds only gait_symmetry. exp006 new-holdout
comparison vs exp004: gates both pass; falls/collisions 0/0 both; lin 0.1128 vs 0.0893;
ang 0.0529 vs 0.0546; unique 16.85 vs 16.35; coverage ratio 1.177 vs 1.146; symmetry index
0.0354 vs 0.255; work/m 88.12 vs 88.12. exp005 historical final passed 14/14+3/3; exp007
historical final passed 14/14+3/3 (work/m 109.32). Long-horizon comparison is a reused
benchmark, not an independent holdout.

## Deliverables and reproducibility
- Extension protocol: `evaluation_protocol/extension_protocol.json` (frozen; validation-only
  ranking addendum saved before exp007 launch), original protocol archived and unchanged.
- `output/exp004/long_horizon/` (report, JSON/CSV, telemetry npz, plots, 600 s video).
- `output/exp005/`, `output/exp006/` (incl. `long_horizon/`), `output/exp007/`: REPORT.md,
  config/effective params/source hashes/config diffs, logs/train_metrics/gpu_monitor,
  checkpoints/hashes, validation/historical/new-holdout evaluation, video + provenance +
  verification, state.json; `output/exp006/evaluation/gait_diagnostics.json`.
- `output/extension_selection.json`, `output/extension_budget_ledger.csv`,
  `output/results.csv` (exp001–exp007).
- `best/` = selected exp006 policy/config/metrics/video references; original exp004 best is
  archived in `archive/original_campaign_20261221/` and remains at
  `output/exp004/checkpoints/model_1999_selected.pt`.
- Updated root `FINAL_REPORT.md`, `EXPERIMENT_LOG.md`, `PROGRESS.md`, `README.md`,
  `RESEARCH_SOURCES.md`, `state.json`; this `EXTENSION_REPORT.md`.
- Reproduce extension commands: see `README.md` / `EXPERIMENT_LOG.md`; training launcher
  `scripts/launch_training_job.sh` enforces cumulative 4.0 GPU-h budget; evaluation
  `scripts/evaluate.py --mode validation|final|custom`; long evaluation
  `scripts/evaluate_long_horizon.py`; videos `scripts/record_video.py`,
  `scripts/record_long_video.py`, verified by `scripts/verify_video.py`.
