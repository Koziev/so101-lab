# AutoH2-RL — final report (RL-0 … RL-6)

Status: **COMPLETE**. Formal acceptance outcome: **FAILED**. Functional outcome:
sustained alternating bipedal locomotion demonstrated in Newton. Cross-simulator
outcome: no transfer to PyBullet. The selected candidate `rl5_straight16` is a
**non-passing candidate**, not an accepted policy.

> **Revision note (final review).** This version corrects: trial terminology
> (§2), milestone definitions (§4), hardware/software (§5), agent autonomy and
> statistics (§6), physical-slip reporting (§9), the PyBullet executable path
> (§7) and the scientific conclusions (§13).

## 1. Original hypothesis

A humanoid locomotion policy for the Unitree H2 can be trained from scratch with
PPO in Isaac Lab on the Newton MJWarp backend, without privileged information,
hidden support, external forces or physical-model changes, and can be judged by
an independent, frozen evaluator stricter than the training signal: real URDF
limits, measured contact, 2 s of unsupported settling and a 30 s walking trial at
0.1 m/s. The secondary hypothesis was that a natural, narrow, alternating
bipedal gait with heel-to-toe rolling can be shaped by rewards on foot clearance,
width, knee flexion and sole contact.

## 2. Evaluation terminology

RL-6 ran **independent nominal-state evaluation trials**: three per backend, all
starting from the same frozen nominal state (`h0+0.02 m`, identity, zero joints
and velocities). They measure **repeatability** under solver non-determinism
(Newton slip 0.0309/0.0311/0.0322 m; forward 5.286-5.309 m; lateral
0.084-0.238 m), **not** generalization across physical initializations, which
was not evaluated (the development reset perturbations were deliberately not
used).

## 3. Experimental setup

| item | value |
|---|---|
| robot | Unitree H2, original URDF (`ecd8423b…`), 37 bodies, 31 actuated joints, 78.587 kg |
| asset | derived USD `h2_urdf_derived.usd`; all mesh hashes in `artifacts/model_audit.json` |
| H0 | 1.0388215374015457 m (geometric, pelvis above the lowest sole) |
| training | Isaac Lab `release/3.0.0`, Newton MJWarp, RSL-RL PPO, 4096 envs, 20 s episodes, 50 Hz policy / 200 Hz physics |
| observation | 107 dims (base lin/ang vel 3+3, projected gravity 3, command 3, joint pos/vel 31+31, prev action 31, gait phase 2) |
| action | 31, scale 0.5, clip ±5, `target = default + 0.5·a`, soft limit margin 2.5 % |
| evaluator | `rl4-r1k` (protocol v1.1) frozen at RL-4; `rl5-r12` (protocol v1.2) frozen at RL-5 V5 |

## 4. Milestone history (as defined by the master task specification)

The workspace copy of the specification (`autoh2_rl_task_specification.md`) begins
at RL-4; the preparatory milestones RL-0–RL-2 are the ones named in the final
review. They are reproduced here as definitions, with what this workspace
actually executed. **RL-3 is not defined in the workspace copy of the
specification and is not reconstructed here.**

| milestone | definition | execution in this workspace |
|---|---|---|
| RL-0 | Isaac Lab infrastructure qualification — Cartpole headless train/play to validate the environment, GPU and driver | the RL-4 preflight covered environment, GPU identity and driver qualification; **no Cartpole run artifact exists in this workspace** (no claim of execution) |
| RL-1 | Parallel-environment throughput benchmark | **executed in RL-4**: 128 envs 8,558 steps/s; 512 → 31,860; 2,048 → 96,592; **4,096 → 153,705 steps/s** (0.64 s/iteration, 1.74 GB GPU) |
| RL-2 | Unitree G1 reference task | inspected **read-only** as the architecture/reward reference; no G1 weights trained or reused |
| RL-3 | *not defined in the workspace copy of the specification* | not reconstructed |
| RL-4 | Import the original H2, audit physical and actuator equivalence, implement and test the independent evaluator, freeze the model and evaluator; stop at `AWAITING_RL4_APPROVAL` | complete: 25/25 audit checks, Newton + PyBullet evaluators, parity < 1e-6, evaluator `rl4-r1k` frozen (54 hashes, 22/22), three corrections (RL4-R1) |
| RL-5 | Policy research with PPO; native actor export; stop at `AWAITING_RL6_APPROVAL` | complete: 42 training runs, candidate `straight16`, actor export parity 0.0, protocol v1.2 frozen (`rl5-r12`, 75 hashes, 15/15) |
| RL-6 | Frozen-protocol independent evaluation in Newton and PyBullet; no tuning, no replacing failures | complete: six nominal-state trials, formal outcome **FAILED** |

## 5. Hardware and software

| item | value | source |
|---|---|---|
| GPU | NVIDIA GeForce RTX 5080, **16,303 MiB** (15.9 GB), UUID pinned | `nvidia-smi`, `artifacts/environment.json` |
| NVIDIA driver | **595.99.02** | `nvidia-smi` |
| CUDA runtime (PyTorch) | **13.0** (`torch 2.11.0+cu130`, `torch.version.cuda`) | `env_isaaclab` |
| CUDA compiler (nvcc) | **13.2** (V13.2.51) | `nvcc --version` |
| CUDA toolkit used by Warp kernels | 12.9 (Warp 1.17.0 banner) | training logs |
| PyTorch | **2.11.0+cu130** | `env_isaaclab` |
| Isaac Lab | **v3.0.0-10-g0e073af84**, rev `0e073af84…`, branch `release/3.0.0` | `artifacts/environment.json` |
| Newton | **1.6.1** (MJWarp, SolverMuJoCo) | `artifacts/environment.json` |
| MuJoCo | **3.12.0** | `artifacts/environment.json` |
| RSL-RL | **5.5.1** | `artifacts/environment.json` |
| PyBullet | API **202010061**, build `Oct 10 2026 14:43:36` (no version string exposed) | `pybullet.getAPIVersion()` |
| Python (Isaac Lab env) | **3.12.16** | `artifacts/environment.json` |
| Python (PyBullet/render env) | **3.12.15** (`env_lerobot06`) | runtime |
| Host | `inkoziev3090`, CUDA 12.9/13.x driver stack, HDD `/media/inkoziev/corpora` | `artifacts/environment.json` |

## 6. Agentic development: autonomy and statistics

This was **human-supervised agentic development**, not a fully autonomous
experiment.

| category | who |
|---|---|
| implementation and debugging (evaluator, tools, scripts, env wiring) | agent |
| hyperparameters and reward weights within the approved envelope | agent |
| reward-design interventions (e.g. landing-phase shaping, transition terms, standing terms) | human/ChatGPT-proposed in the review rounds, implemented and tuned by the agent |
| diagnostic experiments (phase ablation, lateral reconciliation, timeout investigation) | human/ChatGPT-proposed, executed by the agent |
| methodological changes, budget extensions, evaluator freezes, candidate selection | **human approval only** |

Agentic statistics, recovered from the local OpenCode session store
(`~/.local/share/opencode/opencode.db`, read-only query; the single session whose
directory is this workspace, `ses_dac23f034ffeGBJ6glVsEU3Fqb`, all messages
`deepseek/deepseek-flash`):

| statistic | value | provenance |
|---|---|---|
| sessions | **1** (workspace session) | local session store |
| assistant messages | 1,354 | local session store |
| input tokens | **850,787** | provider-reported per message, summed |
| output tokens | **853,052** | provider-reported per message, summed |
| reasoning tokens | **769,141** | provider-reported per message, summed |
| cache read tokens (cumulative) | 577,019,776 | provider-reported per message, summed |
| cache write tokens | 0 | provider-reported |
| monetary cost | **$2.832** | harness per-message cost field (provider pricing), summed |
| wall-clock span | 2026-12-08 04:14 → 2026-12-10 05:02 UTC (≈48.8 h including idle) | message timestamps |

These are **harness-recorded provider statistics**, not a provider billing
statement; the store is a snapshot and the last few messages of the final round
may not be included. No missing value is estimated.

## 7. Effective evaluation execution path

* **Newton**: `tools/eval_policy_v12.py` → frozen `NewtonTrialRunner` → frozen
  `evaluate_trial` → frozen `slip_physical.compute` → frozen `evaluate_v12`.
* **PyBullet**: `tools/eval_policy_v12_pybullet.py` → frozen
  `PyBulletTrialRunner` → frozen `evaluate_trial` → **RL-6 extension
  `slip_pybullet_v12.compute`** → frozen `evaluate_v12`.

The frozen single-rate PyBullet helper lacks the per-side, initiation and
rate-sensitivity fields and raises `KeyError('per_side')`; the extension
implements the same formula and the unchanged 0.03 m threshold and coverage
gates. **The complete executable PyBullet path is therefore not the unmodified
frozen path**; full provenance, hashes and the implementation comparison are in
`publication/evaluator_extension_provenance.json` and
`RL6_INDEPENDENT_EVALUATION_REPORT.md` §3. This is an open item for review.

## 8. Training and reward-engineering history

42 training runs are recorded (`publication/training_run_summary.json`).

| phase | runs | change | result |
|---|---|---|---|
| standing curriculum | `rl5_stand_curriculum` | all-standing PPO start | balance learned, no stepping |
| stepping | `rl5_step2-5` | phase-conditioned gait, clearance, width | stepping, drifting circles |
| fixed-direction straight | `straight1-13` | world-frame `e_f/e_l`, progress, heading, width, clearance | natural narrow gait, 5.3 m / 30 s |
| natural gait polish | `straight14-16` | sole clearance profile, knee profile, patch-jump, touchdown anchor | `straight16`: 28/29 steps, 0 limit violations |
| flat stance (negative) | `straight17-19` | persistent foot tilt/angular-velocity penalties | torso destabilised (36-40°) |
| landing consolidation | `straight20` | landing-phase tilt/speed, stance speed | mean slip −25 %, wrist limit violation, 30.003° |
| transition window | `straight21` | 2 s post-transition terms, arm limit margin | best gait quality (knee asym 0.9°) |
| direct exposure | `straight22` | explicit 60/25/15 command schedule | 17.8 % exposure, lateral 1.38-1.51 m |
| final round | `straight23` | 50/40/10, LR 1e-4, standing + contact-slip terms | roll/pitch 32.8-35.5° |

Successful: fixed world-direction command, sole-patch slip anchor, normalized
clearance, width, knee profile, arm limit margin, explicit transition scheduler,
landing-phase shaping. Unsuccessful: persistent flat-foot penalties, phase-offset
synchronisation, touchdown-velocity-only targeting, high-weight standing/slip
terms.

## 9. Physical-slip reporting

Two different quantities are reported and must not be conflated:

| quantity | definition | held-out Newton value |
|---|---|---|
| physical stance slip (acceptance) | integral of the horizontal material-point speed at the contact over each qualifying loaded interval, 200 Hz | **0.0309 / 0.0311 / 0.0322 m** |
| legacy patch migration (diagnostic) | max displacement of the lowest-1 mm mesh-patch centroid inside an interval | 0.1523 / 0.1666 / 0.1662 m |

* Each held-out trial has **62 qualifying intervals (31 per foot)**; **61 of 62**
  are below 0.03 m and the first right stance exceeds it. Development runs had
  61-63 intervals; the earlier "61 of 62" referred to a development trial.
* **Sampling-rate dependence is explicit and not converged**: 200/100/50 Hz
  maxima 0.0309/0.0241/0.0169 m (seed 1001); 0.0311/0.0246/0.0174; 0.0322/0.0255/
  0.0224. The 50 Hz value is 45-70 % of the 200 Hz value. No numerical
  convergence is claimed; the frozen 200 Hz result is the acceptance result.

## 10. Final candidate selection

Selected: **straight16** (checkpoint `eb55451a…`, actor `584a01f9…`), failing one
criterion with the largest torso margin. Runner-up: **straight21** (same single
failure, better knee symmetry, ~1° torso margin). Rejected: straight22 (lateral),
straight23 (roll/pitch). Details: `RL5_FINAL_CANDIDATE_SELECTION.md`,
`artifacts/FINAL_CANDIDATE_MANIFEST.json`.

## 11. Held-out evaluation (RL-6)

Newton (three nominal-state trials): **0/3 pass**; all fail only
`stance_slip_physical` at **0.0309 / 0.0311 / 0.0322 m** (threshold 0.03), with
forward 5.29-5.31 m, no falls, zero joint-limit violations, roll/pitch
25.5-25.7°, height 0.975 H0. PyBullet (three identical trials): earliest
violation `actuator_limits` at **2.450 s**, roll/pitch >30° at **4.659 s**, fall
at **8.020 s** (confirmed 8.219 s), non-foot contact 8.382 s; 13 criteria fail.

Formal classification: **FAILED** (Newton does not satisfy the protocol).
Functional locomotion: stable natural 0.177 m/s gait for the full 30 s in Newton.
See `RL6_INDEPENDENT_EVALUATION_REPORT.md`.

## 12. GPU-job time and CPU rendering

| item | seconds |
|---|---|
| Authorized total | 51,600.0 |
| Consumed | **49,795.0** |
| Remaining | 1,805.0 |
| RL-6 share | **619.6** (6 trials + 2 PyBullet path smokes) |
| CPU-only rendering (separate ledger) | **5,000.0** cumulative |

## 13. Limitations and scientific conclusions

1. **The failing criterion is marginal but systematic**: 0.0309-0.0322 m on
   held-out nominal-state trials, always in the first right stance after the
   transition; steady state ≤ 0.0282 m. Five intervention families (seven runs: straight17-19, 20, 21, 22, 23)
   did not demonstrate a robust reduction.
2. The phase sweep and touchdown-velocity measurements **failed to show a
   monotone or reproducible relation** to slip. This does **not** rule out gait
   phase or touchdown velocity as contributing causes; the experiments are
   confounded and the sample is small.
3. **No cross-simulator transfer**: the policy reaches the correct speed in
   PyBullet but exceeds the 30° attitude limit at 4.659 s and falls at 8.020 s.
   The cause is not isolated; the contact-model difference remains a hypothesis.
4. The evaluation measures repeatability on one nominal state, not
   initialization generalization.
5. No physical-robot deployment or sim-to-real transfer is claimed or attempted.
6. Token and cost figures are harness-recorded provider statistics (§6), not a
   billing statement.

## 14. Reproducibility

```bash
conda activate env_isaaclab
export CUDA_VISIBLE_DEVICES=GPU-66251a8f-65de-f508-e71c-e225a16d7f90
sha256sum logs/rsl_rl/h2_flat/2026-12-09_10-44-01_rl5_straight16/model_4496.pt
sha256sum exports/rl5_straight16/rl5_straight16_actor.pt
python tools/verify_freeze_manifest_v12.py
python tools/verify_freeze_manifest.py
python tools/eval_policy_v12.py --actor exports/rl5_straight16/rl5_straight16_actor.pt \
  --backend newton --settle 2.0 --duration 30.0 --trial-id rl6_newton_1001 \
  --outdir <dir> --summary <json>
# PyBullet (env_lerobot06)
python tools/eval_policy_v12_pybullet.py --actor exports/rl5_straight16/rl5_straight16_actor.pt \
  --backend pybullet --settle 2.0 --duration 30.0 --trial-id rl6_pybullet_1001 \
  --outdir <dir> --summary <json>
```

The runtime contract (observation order, action scaling, gains, limits, phase
generation, command frame, asset hashes, backend configuration, thresholds) is in
`artifacts/FINAL_CANDIDATE_MANIFEST.json`.

## 15. Artifacts

`publication/` contains the compact package: corrected reports, machine-readable
evaluation summary, candidate manifest, budget accounting, training-run summary,
extension provenance, artifact inventory and representative videos (Newton 1001,
PyBullet 1001). The full inventory with SHA-256 is
`artifacts/rl6/artifact_inventory.json`.
