# RL-6 independent evaluation report

Status: **COMPLETE**. Six independent **nominal-state** evaluation trials (three
Newton, three PyBullet) were run on the frozen protocol v1.2 with the frozen
candidate `rl5_straight16`.

Formal classification: **FAILED** (Newton does not satisfy the acceptance
protocol). Functional locomotion is demonstrated in Newton and does not transfer
to PyBullet.

> **Revision note (final review).** This version corrects: the trial terminology
> (§2), the full PyBullet executable path and the extension provenance (§3), the
> failure chronology (§6), the physical-slip reporting (§7), the milestone
> wording (cross-referenced to the final report), the hardware table (§8), the
> autonomy statement (§9) and the scientific conclusions (§11). The frozen
> evaluator, candidate and thresholds are unchanged.

## 1. Pre-flight integrity (verified before opening the seeds)

| item | expected | actual | result |
|---|---|---|---|
| checkpoint sha256 | `eb55451ab1bc…` | `eb55451ab1bc73c3…` | match |
| actor sha256 | `584a01f9b8c1…` | `584a01f9b8c179d5…` | match |
| actor parity (native vs TorchScript) | 0.0 | **0.0** | pass |
| v1.2 evaluator manifest | `a76f5b1ab0d0…` | 75 hashes, 0 mismatches | pass |
| v1.2 regression | 15/15 | **15/15** | pass |
| base rl4-r1k | 54 hashes, 22/22 | 54 hashes, 22/22 | pass |
| PyBullet rate erratum | backend hash match | match, no executable change | pass |
| model audit | 25/25 | 25/25, 0 failed | pass |
| candidate freeze manifest | — | `artifacts/FINAL_CANDIDATE_MANIFEST.json`, `ef630864…` | created |

## 2. What the six trials are (terminology)

The frozen protocol defines the initial state exactly: `h0 + 0.02 m`, identity
orientation, zero joint angles, zero velocity. Seeds 1001, 1002 and 1003 are
**repetitions of that same nominal physical state**, not three different
physical initializations (EVALUATION_PROTOCOL.md: "repetitions are repeatability,
not generalization").

This report therefore calls them **independent nominal-state evaluation trials**:

* **repeatability** = agreement between trials that start from the same state.
  Observed Newton repeatability: slip max 0.0309 / 0.0311 / 0.0322 m (band
  1.3 mm), forward 5.286-5.309 m, heading 4.49-6.36°, lateral 0.084-0.238 m.
  The lateral spread (3×) shows that the trial is sensitive (chaotic) to solver
  nondeterminism even from an identical state.
* **initialization generalization** = behaviour under different initial states.
  This was **not** measured in RL-6; the development `--init-seed` perturbations
  (±1 cm, ±0.02 rad, ±1.7° yaw) were a development tool and were deliberately
  **not** used for the held-out trials. No generalization claim is made.

## 3. Effective evaluation execution path (Newton and PyBullet)

### 3.1 Newton path (unchanged frozen path)

`tools/eval_policy_v12.py` → `NewtonTrialRunner` (frozen backend) → `evaluate_trial`
(frozen v1.1) → `h2rl/eval/slip_physical.py::compute` (frozen v1.2) →
`h2rl/eval/criteria_v12.py::evaluate_v12` (frozen).

### 3.2 PyBullet path (frozen backend + RL-6 extension)

`tools/eval_policy_v12_pybullet.py` → `PyBulletTrialRunner` (frozen backend,
1000 Hz physics / 50 Hz policy) → `evaluate_trial` (frozen v1.1) →
**`h2rl/eval/slip_pybullet_v12.py::compute` (new RL-6 extension)** →
`criteria_v12.evaluate_v12` (frozen).

**The complete executable path for PyBullet is therefore not the unmodified
frozen path.** The frozen files are byte-identical, but the effective evaluation
of the PyBullet trials includes the extension module and its entry point.

| artifact | sha256 |
|---|---|
| `h2rl/eval/slip_pybullet_v12.py` (extension) | `27c078f3916cbf62715914694e5d5e69ff4990daae5e5254bc5b9f035a721cbc` |
| `tools/eval_policy_v12_pybullet.py` (entry point) | `9f4c8aa0e41a60df507c926226b09574daebbe3417693629cbecd441bcbfee36` |
| frozen `h2rl/eval/slip_physical.py` | `8e062383d9a3fe5c6922be553a7758f0d49f337a8241c023d0065c1a22c6a6bb` (unchanged, in the v1.2 manifest) |
| frozen `tools/eval_policy_v12.py` | `23f0223ed13efaa33843f46d69c3b430b486bdda7b54cb29e582d5f8807b90d7` (unchanged, in the v1.2 manifest) |

Why the frozen helper could not be used: `slip_physical.compute_pybullet` is a
single-rate helper that returns only `physical_slip_force_weighted`,
`physical_slip_unweighted`, `patch_migration`, `coverage`, `worst_intervals` and
`all_intervals`. The v1.2 report structure requires `per_side`,
`initiation_vs_steady` and `rate_sensitivity`; `evaluate_v12` raises
`KeyError('per_side')` and the trial produced no report. The helper was never
exercised by the v1.2 regression suite (which covers the Newton path and the pure
criteria table).

How the extension preserves the definition: it implements the same quantity —
`v_contact = v_link + ω × (c − p_link)`, horizontal magnitude, penetration weight
`f_n ≈ ke·δ` with `ke = 160000 N/m`, integrated over qualifying loaded intervals
(`force > 1 % BW`, `≥ 0.1 s`, `t ≥ 2 s`), acceptance on the maximum against the
**unchanged 0.03 m** threshold, with the same coverage gates (0.999 overall,
0.99 per interval) and the same `patch_migration` diagnostic. It adds the
multi-rate replay (200/100/50 Hz), per-side distributions and the
initiation/steady split.

Regression coverage: the analytical fixtures (7/7), the v1.2 criteria fixtures
(15/15) and the Newton path are covered by the frozen suite; the PyBullet module
has **no dedicated unit regression** — it was smoke-tested on a 6 s trial
(`artifacts/rl6_pybullet_smoke_b.json`) and then used for the three RL-6 trials,
which produced identical deterministic results. This gap is an open item
(§12) and is flagged for review.

## 4. Protocol used (unchanged)

| item | value |
|---|---|
| evaluator | `rl5-r12`, protocol v1.2, 75 hashes |
| Newton | 200 Hz physics, 2 substeps, SolverMuJoCo |
| PyBullet | 1000 Hz physics, 50 Hz policy (erratum `…pybullet-rate-1`) |
| policy | 50 Hz |
| slip reconstruction | 200 Hz; sensitivity at 100/50 Hz |
| settling | 2.0 s, zero command, unsupported |
| measured interval | 30.0 s at 0.1 m/s world-forward |
| initial state | frozen nominal, three repetitions per backend |
| thresholds | unchanged |

No resets, retries, external stabilisation, policy adaptation or evaluation-time
optimisation were used.

## 5. Newton results (three nominal-state trials)

| seed | 1001 | 1002 | 1003 |
|---|---|---|---|
| **overall v1.2** | **FAIL** | **FAIL** | **FAIL** |
| failed criteria | stance_slip_physical | stance_slip_physical | stance_slip_physical |
| **physical slip max** | **0.0309** | **0.0311** | **0.0322** |
| slip mean / median / p95 | 0.0217 / 0.0216 / 0.0267 | 0.0215 / 0.0217 / 0.0259 | 0.0214 / 0.0214 / 0.0279 |
| unweighted max | 0.0345 | 0.0338 | 0.0354 |
| qualifying intervals (L/R) | 62 (31/31) | 62 (31/31) | 62 (31/31) |
| per-foot max (L / R) | 0.0267 / 0.0309 | 0.0258 / 0.0311 | 0.0243 / 0.0322 |
| per-foot mean (L / R) | 0.0194 / 0.0240 | 0.0196 / 0.0233 | 0.0191 / 0.0237 |
| max / mean at 200 Hz | 0.0309 / 0.0217 | 0.0311 / 0.0215 | 0.0322 / 0.0214 |
| max at 100 Hz | 0.0241 | 0.0246 | 0.0255 |
| max at 50 Hz | 0.0169 | 0.0174 | 0.0224 |
| initiation max / steady max | 0.0309 / 0.0282 | 0.0311 / 0.0279 | 0.0322 / 0.0282 |
| coverage | 1.000 / 1.000 | 1.000 / 1.000 | 1.000 / 1.000 |
| forward displacement | 5.309 m | 5.298 m | 5.286 m |
| 5 s window progress | 0.861-0.889 | 0.855-0.890 | 0.829-0.895 |
| heading max | 4.51° | 4.49° | 6.36° |
| lateral max | 0.238 m | 0.221 m | 0.084 m |
| pelvis height min | 0.975 H0 | 0.975 H0 | 0.976 H0 |
| roll/pitch max | 25.67° | 25.59° | 25.51° |
| falls / non-foot contact | none | none | none |
| double support | 26.9 % | 27.1 % | 27.3 % |
| both feet below 1 % BW | 0.03 % | 0.03 % | 0.02 % |
| strict / debounced events | 57 (1 pair) / 59 (0) | 58 (0) / 59 (0) | 58 (0) / 59 (0) |
| contact dropouts | 25 (0.135 s) | 24 (0.140 s) | 16 (0.085 s) |
| joint-position / velocity violations | 0 / 0 | 0 / 0 | 0 / 0 |
| applied effort violations | 0 | 0 | 0 |
| knee swing L / R (seed 1001) | 28.1° / 24.3° | — | — |
| swing clearance L / R (seed 1001) | 3.6 / 2.0 cm | — | — |
| ankle separation mean (seed 1001) | 0.254 m | — | — |

`no_fall_measure: False` means "no fall detected" (the criterion passes); all
trials are complete and finite.

The failure is **systematic and marginal**: the maximum physical slip exceeds
0.03 m by 0.9-2.2 mm in all three trials, always in the **first right-foot stance
after the standing→walking transition** (t = 2.45-2.90 s). All 56 steady-state
intervals are ≤ 0.0282 m.

## 6. PyBullet results and failure chronology

All three PyBullet trials are byte-identical (deterministic backend, same nominal
state).

The criterion table reports the first failure as `actuator_limits` at
**t = 2.450 s** (5,479 joint-position samples, later 24,408 velocity samples).
That is the **earliest criterion violation**, and also the first one in the
evaluator's criterion order.

| time | event | kind |
|---|---|---|
| 2.450 s | first joint-position violation (`actuator_limits`) | earliest criterion violation |
| 2.589 s | legacy `stance_slip` (patch) exceeds 0.03 | v1.1 diagnostic criterion |
| 4.659 s | roll/pitch crosses **30°** (the acceptance limit) | attitude leaves the acceptance envelope |
| 5.720 s | first joint-velocity violation | telemetry check |
| 7.775 s | lateral displacement exceeds 0.5 m | criterion |
| 8.114 s | heading deviation 180° | criterion |
| 8.216 s | pelvis height 0.075 H0 | criterion |
| **8.020 s** | roll/pitch crosses 45° (fall threshold) | physical fall onset |
| **8.219 s** | fall **confirmed** (0.2 s persistence) | `no_fall_measure` |
| **8.382 s** | first non-foot contact | `no_nonfoot_contact_measure` |
| 31.999 s | forward, step events, window progress, alternating | end-of-trial criteria |

The previously reported "first failure at 8.382 s" was the first *non-foot
contact*, not the earliest violation: the evaluator evaluates `actuator_limits`
before the fall-related terms and the fall is confirmed 0.163 s before the
non-foot contact. Detection time (8.219 s) must not be read as the fall time
(8.020 s).

| criterion | value | threshold | result |
|---|---|---|---|
| `actuator_limits` | 5,479 pos + 24,408 vel | 0 | **FAIL** |
| `no_fall_measure` | fall confirmed at 8.219 s | none | FAIL |
| `no_nonfoot_contact_measure` | contact at 8.382 s | none | FAIL |
| `forward_displacement` | 1.496 m | ≥ 1.5 m | **FAIL (by 4 mm)** |
| `window_progress` | 0.852 → 0.023 | ≥ 0.10 | FAIL (from window 3) |
| `heading_deviation` | 180.0° | ≤ 20° | FAIL |
| `lateral_displacement` | 1.630 m | ≤ 0.5 m | FAIL |
| `roll_pitch` | 179.99° | ≤ 30° | FAIL |
| `pelvis_height` | 0.075 H0 | ≥ 0.85 H0 | FAIL |
| `step_events` | 2 strict / 9 debounced (4 pairs) | ≥ 3/foot | FAIL |
| `alternating_gait` | 0.594 s flight/overlap | ≤ 0.05 s | FAIL |
| `stance_slip_physical` | 0.0849 m | ≤ 0.03 m | FAIL (measurement invalid) |
| `stance_slip_coverage` | 0.812 | ≥ 0.999 | **FAIL (invalid measurement)** |

The slip value (0.0849 m, right foot, 16 intervals) is produced by post-fall
intervals and is **invalid** under the coverage gate; it is reported, not
interpreted as a locomotion quantity.

## 7. Physical-slip reporting (reconciliation)

| quantity | Newton 1001 | Newton 1002 | Newton 1003 |
|---|---|---|---|
| physical tangential slip, 200 Hz (acceptance) | 0.0309 | 0.0311 | 0.0322 |
| same intervals at 100 / 50 Hz | 0.0241 / 0.0169 | 0.0246 / 0.0174 | 0.0255 / 0.0224 |
| legacy contact-patch migration | 0.1523 | 0.1666 | 0.1662 |
| qualifying intervals | 62 | 62 | 62 |

* **Interval counts.** Each held-out Newton trial has **62 qualifying stance
  intervals (31 per foot)**. Development runs had 61-63 depending on the run;
  the earlier statement "61 of 62" referred to a development trial, not the
  held-out ones. The current held-out statement is: **61 of 62 intervals are
  below 0.03 m in each trial; one interval (the first right stance) exceeds it.**
* **Two different metrics.** The patch-migration diagnostic (0.15-0.17 m) and
  the physical tangential contact slip (0.031-0.032 m) measure different things:
  the patch value is the displacement of the lowest-1 mm mesh-patch centroid
  (dominated by the heel→toe patch switch), the physical value is the integrated
  horizontal velocity of the material point at the contact. They must not be
  presented as comparable "improvements"; the ~5× ratio is a property of the two
  definitions.
* **Sampling-rate dependence.** The 200/100/50 Hz maxima are 0.0309/0.0241/0.0169
  (seed 1001): the 50 Hz value is 55 % of the 200 Hz value. **No numerical
  convergence has been demonstrated** for this quantity; the acceptance result
  is the frozen 200 Hz value, reported as such, and the rate sensitivity is
  disclosed with every trial.

## 8. Initiation characterization (Newton, nominal-state trials)

| seed | first right TD | TD vz | first left stance slip | first right stance slip | window max |
|---|---|---|---|---|---|
| 1001 | t = 2.395 s | −1.150 m/s | 0.0110 | 0.0309 | 0.0309 |
| 1002 | t = 2.395 s | −1.152 m/s | 0.0110 | 0.0311 | 0.0311 |
| 1003 | t = 2.400 s | −1.191 m/s | 0.0096 | 0.0322 | 0.0322 |

The development signature reproduces: the first right touchdown arrives at
~−1.15 m/s, the first left stance is clean (0.010 m) and the maximum is
localized to the first right stance. Full first-two-cycle telemetry (forces, sole
and pelvis positions/velocities, roll/pitch/yaw, dropouts) is in
`artifacts/rl6/initiation_newton_100{1,2,3}.json`. This is characterization only.

## 9. Cross-simulator characterization

| quantity | Newton (1001) | PyBullet (1001) |
|---|---|---|
| forward at 4 / 8 / 12 / 30 s (criterion projection) | 0.31 / 1.04 / 1.76 / 4.96 m | 0.11 / 1.06 / 1.05 / 1.38 m |
| mean forward speed 2-8 s | 0.174 m/s | 0.179 m/s |
| roll/pitch > 30° (acceptance limit) | never | **4.659 s** |
| fall threshold (45°) | never | **8.020 s** |
| fall confirmed | — | 8.219 s |
| first non-foot contact | none | 8.382 s |
| pelvis height min | 0.975 H0 | 0.075 H0 |
| double support | 26.9 % | 5.3 % |
| both feet below 1 % BW | 0.03 % | 57.4 % |
| knee swing L / R | 28.1° / 24.3° | **12.0° / 16.4°** |
| swing clearance L / R mean | 3.6 / 2.0 cm | **9.2 / 10.1 cm** (max 40/48 cm) |
| ankle separation mean (p05) | 0.254 (0.234) m | 0.016 (−0.403) m — feet cross |
| joint-position / velocity violations | 0 / 0 | 5,479 / 24,408 |

Documented observations:

* The policy reaches the correct forward speed in PyBullet (0.179 vs 0.174 m/s)
  but the gait is different from the first steps: knee flexion is halved, swing
  clearance 2.5-5× larger, the feet cross, and both feet are below 1 % body
  weight 57 % of the time (a bouncing/high-stepping pattern).
* The acceptance attitude limit is crossed at **4.659 s**, i.e. the divergence
  is already outside the acceptance envelope long before the fall threshold at
  8.020 s. Joint-limit violations begin at 2.450 s.

Hypotheses (not established): the contact-model difference (MuJoCo constraint
solver, 2 substeps at 200 Hz vs PyBullet explicit PD at 1000 Hz with Bullet
contacts) is a plausible contributor, but no contact-model ablation was run, so
no cause is claimed.

## 10. Formal classification

| backend | passing trials | result |
|---|---|---|
| Newton | **0 / 3** | fails `stance_slip_physical` by 0.9-2.2 mm |
| PyBullet | **0 / 3** | earliest violation 2.450 s; fall 8.020 s; 13 criteria fail |

**Overall: FAILED** (Newton does not satisfy the acceptance protocol).
PARTIAL_SUCCESS requires all Newton trials to pass and does not apply.

**Functional locomotion demonstrated (Newton):** 5.29-5.31 m in 30 s at
0.177 m/s, 59 alternating steps, no falls, zero joint-limit violations,
25.5-25.7° peak roll/pitch, 0.975 H0 minimum height.

## 11. Scientific conclusions

1. The physical stance-slip criterion fails by 1-2 mm in every nominal-state
   trial, systematically localized to the first right stance after the
   transition. The tested interventions (flat-stance shaping, landing
   consolidation, transition-window rewards, direct transition exposure,
   standing and contact-slip terms) **failed to demonstrate a robust improvement**
   in that quantity.
2. The gait-phase sweep and the touchdown-velocity measurements **did not show a
   monotone or reproducible relation** to the slip; that is not the same as
   ruling out phase or touchdown velocity as contributing causes. The
   experiments are confounded (phase changes alter the whole footfall sequence)
   and the available evidence only fails to support a robust causal role.
3. No conclusion about physical-robot deployment or simulator-to-real transfer
   is drawn; none was attempted.

## 12. Open items

* **PyBullet evaluator extension review** — the RL-6 PyBullet path uses a new
  module and entry point (§3). The frozen files are unchanged and the formula,
  threshold and gates are preserved, but the extension has no dedicated unit
  regression and its provenance must be reviewed before any future use.
* No dedicated initialization-generalization study was performed (by protocol).

## 13. Budget

| item | seconds |
|---|---|
| Total authorized | 51,600.0 |
| Consumed at RL-5 conclusion | 49,175.4 |
| RL-6 GPU jobs | **619.6** |
| Remaining | **1,805.0** |
| CPU-only rendering | separate ledger (5,000.0 s cumulative) |

## 14. Artifacts

* Trial telemetry: `evaluations/rl6/{newton,pybullet}/rl6_*_100{1,2,3}.{npz,json}`.
* Machine-readable results: `artifacts/rl6/rl6_*_100{1,2,3}.json`,
  `publication/evaluation_summary.json`.
* Initiation: `artifacts/rl6/initiation_{newton,pybullet}_100{1,2,3}.json`.
* Cross-simulator: `artifacts/rl6/cross_sim.json`.
* Gait diagnostics: `artifacts/rl6/diag_{newton,pybullet}.json`.
* Extension provenance: `publication/evaluator_extension_provenance.json`.
* Candidate freeze: `artifacts/FINAL_CANDIDATE_MANIFEST.json`.
* Videos: `evaluations/rl6/videos_*/{side,front}_tracking.mp4`.
