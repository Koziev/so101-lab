# AutoRobot v6 — Continuous Sokoban with hierarchical robot control

AutoRobot v6 investigates whether a learned quadruped locomotion policy can be
reused as the low-level controller in a hierarchical system for autonomous
navigation, physical object manipulation and multi-object planning.

The final experiment, **Continuous Sokoban**, takes place in a simulated 3D
arena. A Unitree Go2 robot navigates around obstacles, approaches movable
crates, pushes them toward designated parking cells and verifies the result
using their actual physical poses. Unlike classical grid-based Sokoban, the
robot and crates are not constrained to cell centers or discrete orientations.

**Status (2026-12-22):** the procedural F3 baseline is implemented and runnable.
The system has demonstrated navigation, continuous skill handover, physical
crate transport and verified parking of one crate in the full five-crate
environment. A complete five-crate solution has not been demonstrated.

[Watch the robot-following Continuous Sokoban demonstration (seed 600)](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/continuous_sokoban_seed600_demo.recoded.mp4).

The demonstration illustrates physical crate parking in the full arena, not
a solution of the entire puzzle. The chase camera was recorded separately
for presentation; experimental results below refer to the original recorded
evaluation campaigns.

## 1. Research scope

The central research question is whether independently developed components
can be composed into a useful hierarchical policy:

- A learned locomotion policy supplies motor control.
- Procedural navigation and manipulation skills issue velocity commands.
- A high-level planner assigns crates to goals and selects pushing segments.
- A task executor coordinates these components and verifies their outcomes.

The locomotion policy was trained during AutoRobot v5.2, not in v6. All v6
physical episodes use inference only. No additional policy training,
fine-tuning, learned world model or visual navigation model was conducted.
The high-level components have access to privileged simulator state.
The camera is used for recording and human evaluation, not as the planner's
input.

The objective of F3 is a functional experimental baseline, not a complete or
universally reliable solver. Failed manipulations, dead ends and incomplete
solutions are retained for analysis rather than hidden or treated as a verdict
on hierarchical control.

## 2. Simulation environment and frozen locomotion policy

| Component | Configuration |
|---|---|
| Robot | Unitree Go2 with stock DC-motor PD actuators |
| Simulator | Isaac Lab 3.0 kitless + Newton MJWarp |
| Full arena | Flat 20 × 20 m walled surface, 1 m visual grid |
| Fixed obstacles | 15 prisms, 0.5 × 0.5 × 1.0 m |
| Movable crates | 5 dynamic wooden crates, 0.5 × 0.5 × 0.6 m, each 2 kg |
| Effective crate friction | 0.6 dynamic, existing F1 priority-1 material implementation |
| Parking | 5 blue world-aligned 1 × 1 m cells, non-colliding visual markers |
| Simulation timestep | 0.005 s |
| Control timestep | 0.02 s (50 Hz) |
| Locomotion model | AutoRobot v5.2 exp006, checkpoint model_500, training seed 44 |
| Actor interface | 48-dimensional observation, 12-dimensional motor action |
| Environment | Conda `env_isaaclab` |
| GPU | NVIDIA RTX 5080, selected by physical UUID |

The full F3 configuration contains five crates and fifteen obstacles;
earlier experiments and smoke tests use smaller scenes. Crates have stable
identities internally, are interchangeable for goal assignment, and remain
dynamic rigid bodies. The grid is a visual and planning aid, not a physical
constraint.

The frozen policy is stored at `imported/exp006/policy.pt`.

```text
SHA-256:
279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1
```

The previous workspace `~/polygon/autorobot_v5_2/` was read-only and remains
unchanged. See [COMPONENT_PROVENANCE.md](COMPONENT_PROVENANCE.md) and each
stage's frozen configuration/source hashes for exact component lineage.

The learned actor receives its original observation and produces joint
position actions through the existing actuator interface. The higher-level
controller provides body-frame velocity commands `(vx, vy, wz)`; the v6
controllers keep `vy = 0` because exp006 was not trained for reliable lateral
locomotion. Zero commanded velocity does not guarantee a stationary robot,
and reverse motion and near-contact turns are limited.

## 3. Hierarchical control architecture

```mermaid
flowchart TD
    S["Simulator scene state: robot, crates, obstacles, goals"] --> P["Continuous Sokoban planner"]
    P --> E["Hierarchical task executor"]
    E --> N["F2 navigation skill"]
    E --> M["F2-R manipulation / F3 segment adapter"]
    N --> V["Body-frame velocity command"]
    M --> V
    V --> L["Frozen exp006 locomotion policy"]
    L --> J["12 joint-position actions"]
    J --> SIM["Isaac Lab / Newton MJWarp"]
    SIM --> S
    SIM --> Q["Independent parking verification"]
    Q --> E
    SIM --> R["Telemetry and video recording"]
```

### 3.1 Navigation (F2)

A deterministic procedural planner calculates a collision-aware route to a
reachable pre-push pose. It uses a metric occupancy representation and
grid A* with continuous segment checks and line-of-sight smoothing.
The feedback controller tracks the route using forward motion and turning,
with heading-gated pure pursuit, approach runways, clearance checks and
bounded replanning.

The handover from navigation to manipulation is based on the robot's actual
measured pose, alignment and command state, rather than a nominal waypoint.
The simulator is not reset when a skill completes.

### 3.2 Incremental crate manipulation (F1.1 / F2-R)

A long uninterrupted push is sensitive to off-center contact forces and
unintended crate rotation. F1.1 introduced a state machine that pushes in
short increments, measures the resulting motion and adjusts the contact
position. Its feedback includes lateral displacement, crate yaw/rate and
measured contact points and forces.

F2-R added earlier prediction of lateral drift, adaptive short pushes and a
precision-parking controller with a positive footprint-margin objective.
A separate recovery controller was tested but did not demonstrate reliable
lateral recovery, so it was disabled in the selected standard-task
configuration.

F3 adapts the selected F2-R skill to allow arbitrary-length physical
segments (normally up to 3 m) and multiple crate identities. It distinguishes:

- **TRANSPORT:** move the active crate to an intermediate continuous
  waypoint, with distance-aware endpoint, settling and disengagement checks.
- **PARK:** place the crate inside a real target cell, using the existing
  exact footprint and independent stationary-inside verification.

The original 3 m fixed-distance acceptance interval is not reused for
arbitrary-length TRANSPORT segments.

### 3.3 Continuous Sokoban planner (F3)

The planner tracks measured continuous crate positions, orientations,
footprints, stable IDs and parking occupancy. It:

1. Estimates geometric feasibility and costs for crate–target pairs.
2. Selects a one-to-one assignment by bounded dynamic programming.
3. Generates short piecewise-straight routes along plausible crate-face
   normals, normally considering L-shaped candidates and splitting longer
   moves into supported segments.
4. Checks swept crate clearance and reachable robot staging/runway
   poses, including the need to move around a crate at a direction change.
5. Executes navigation, verified handover and the selected physical push.
6. Re-observes the scene, updates occupancy and replans after progress,
   failures or unexpected motion.

Other crates, including previously parked crates, are obstacles. The
executor uses bounded retry, segment and replan limits and detects repeated
failures. `PLANNER_EXHAUSTED` or `DEAD_END_SUSPECTED` denotes a failure to
find or execute a useful action within the baseline's limits, not a proof
that the continuous puzzle is mathematically unsolvable.

### 3.4 Verification and telemetry

One runner owns simulator stepping, policy inference and command overrides.
No environment reset, artificial force, crate attachment or physical
pose edit is used during a task. Actual crate contacts are bound to exact
Newton shape identities, distinguishing the active crate from other crates.

Parking is independently verified using the full rotated crate footprint
inside the world-aligned 1 m cell, stationary-inside duration of at least
2 s, crate linear speed at most 0.02 m/s and angular speed at most
0.05 rad/s, and actual robot disengagement/upright state. Parking status is
rechecked during execution, so moving a previously parked crate can
invalidate its goal. The full task is solved only when distinct crates
occupy all required parking cells simultaneously, with no safety violation.

Per-step telemetry records actual pre/post-action robot and crate state,
contact measurements, controller and planner states, waypoints, requested
velocity command and command actually consumed by the actor. The latter is
aligned with the actor observation; in the existing pipeline the newly
requested command is consumed on the next step.

## 4. Experimental progression and results

The stages are cumulative in functionality, but historical source,
configuration, protocols and results were preserved. New versions use
separate modules and output directories. Feasibility gates for F1.1,
F2 and F2-R were frozen prior to final evaluation and were not altered
after results were known.

| Stage | Research question | Main result |
|---|---|---|
| F1 | Can the frozen locomotion policy physically push a crate? | Physical pushing demonstrated; controlled straight-line pushing and exact parking not established. |
| F1.1 | Can active contact-aware stabilization control a straight push? | Held-out controller C: 7/10 controlled pushes, 6/10 verified parking, zero safety violations; original 9/10 controlled-push criterion not met. |
| F2 | Can navigation and manipulation be composed in one uninterrupted simulation? | Navigation 10/10, valid handover 10/10, controlled pushing 4/10, verified parking 3/10, zero reported physical safety violations; two unsafe terminal disengagements. |
| F2-R | Can improved pushing, recovery and parking improve manipulation? | Selected controller 4/10 parking vs 1/10 exact F2 baseline on fresh paired scenarios; 6/10 controlled pushes vs 3/10; recovery 0/6, focused parking 3/6, one fall; qualification not met. |
| F3 | Can the skills be composed into a multi-crate continuous planner? | Runnable software baseline; one-crate straight stage solved; full five-crate scene best partial result 1/5 parked with zero safety violations; no complete five-crate solution. |

### F1 — Single-crate straight-line pushing

Initial feasibility workspace: one freely movable crate, blue parking
cell 3 m ahead along +X, same frozen locomotion policy. The final replication
demonstrated physical displacement in 20/20 episodes but no controlled
push or verified exact parking (0/20 each). Off-center contact induced
lateral drift and rotation, motivating closed-loop incremental manipulation.

See [output/F1/REPORT.md](output/F1/REPORT.md) for the frozen protocols,
screening results and negative controlled-pushing conclusion.

### F1.1 — Active crate stabilization

Controller C used incremental pushes and measured contact-based correction.
On ten held-out scenarios, controlled pushing improved from 0/10 for
reference controller A to 7/10 for C; verified parking improved from
2/10 to 6/10. Mean maximum lateral deviation decreased from 0.606 m to
0.205 m. The stricter 9/10 controlled-push qualification criterion was
not met, so C was retained as the best experimental candidate, not a
fully qualified manipulation skill.

See [output/F1_1/REPORT.md](output/F1_1/REPORT.md).

### F2 — Continuous navigation and skill integration

F2 introduced continuous task-frame/face geometry, deterministic
obstacle-aware navigation, physical skill interfaces and an uninterrupted
control loop. The navigation-only suite and the independent full-task
handover both passed 10/10. In full integrated trials, 3/10 crates were
verified parked (2/5 obstacle cases). Six recovery attempts in development
did not produce a verified recovery. The selected baseline did not meet
the prespecified overall 6/10 parking criterion.

See [output/F2/REPORT.md](output/F2/REPORT.md).

### F2-R — Reliable crate manipulation

F2-R diagnosed a dispatch bug in the former recovery state machine and
implemented contact-aware early drift intervention, an explicit recovery
state machine, exact-margin precision parking and safe terminal cleanup.
The selected composite retained improved incremental pushing and precision
parking but disabled recovery for standard tasks because recovery
regressed development performance.

On ten fresh paired full-task scenes, verified parking improved from
1/10 (exact F2 baseline) to 4/10 and controlled pushing from 3/10 to
6/10. The results are paired by initial conditions; Newton contact
dynamics are not guaranteed deterministic and this small sample does
not establish population-level superiority.

F2-R's final geometric occupancy was 8/10, but four of those trials
failed the full parking verification. All four independently verified
parking successes had final footprint margins of approximately
3.7–6.0 cm, improved over the earlier F2 successful margins of
approximately 0.5–1.2 cm. Dedicated recovery remained 0/6; focused
precision parking was 3/6. A fall during terminal cleanup was recorded.
The F2-R qualification gate was not met.

See [output/F2_R/REPORT.md](output/F2_R/REPORT.md).

### F3 — Continuous Sokoban baseline

The final implementation uses the entire hierarchy, with F2 navigation
through its documented F3 adapter, minimal F3 segment support over the
selected F2-R manipulation skill and the frozen exp006 motor policy.

| Physical test | Result |
|---|---|
| Stage 1: one crate, straight 2.5 m push (seed 610) | One verified successful run, no safety violation. |
| Stage 2: one crate, non-collinear L-shaped route (seed 611) | First TRANSPORT segment completed; no completed direction-change solution in six preserved attempts. |
| Stage 3: two crates, two targets, three obstacles (seed 612) | Defined, screened and CPU-tested; not physically executed. |
| Full fixed demonstration: five crates and fifteen obstacles (seed 600) | Two of seven recorded attempts retained one independently verified parked crate at termination, with no safety violation in those two attempts. Best partial result 1/5. |
| Full randomized layout (seed 700) | One TRANSPORT segment completed; 0/5 verified parked, terminated for unauthorized crate contact during restaging. |

The full fixed demonstration's best run (attempt 5) independently parked
`crate_00` in `target_00` with a 0.0677 m footprint margin, then entered
`DEAD_END_SUSPECTED` at 51.6 s simulated time because the next navigation
start was blocked by insufficient clearance around the parked crate.
Attempt 2 also retained one verified parked crate. Neither is a complete
five-crate solution.

F3 completed 51/51 CPU tests (including 15 new F3 tests), 15/15 planner-only
tests, an engine smoke test and verification of all 16 original evaluation
videos. CPU-only hypothetical transitions are not physical solutions.

See [output/F3/REPORT.md](output/F3/REPORT.md) and
[output/F3/README.md](output/F3/README.md) for full physical results,
per-attempt outcomes and reproduction.

## 5. Reproduction

These commands assume the existing simulator installation, policy
checkpoint, project-local assets and environment configuration. They
are not an installation guide. Use the existing environment only.

```bash
cd ~/polygon/autorobot_v6
source scripts/env.sh
# If conda has not already been initialized on the original workstation:
# source /home/inkoziev/anaconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
```

On the original workstation, `scripts/env.sh` selects RTX 5080 by physical
UUID `GPU-66251a8f-65de-f508-e71c-e225a16d7f90`. For reproduction on a
different machine, inspect the environment script and verify device
selection rather than assuming the same UUID or CUDA index.

### Quick start — F3

```bash
python scripts/f3_campaign.py status
python scripts/f3_run_tests.py
python scripts/f3_campaign.py planner-test
python scripts/f3_campaign.py smoke
```

Run the existing fixed full-scene demonstration or the randomized
predeclared scene:

```bash
python scripts/f3_campaign.py run-scene --scene full_demo --video fixed --max-duration-s 600
python scripts/f3_campaign.py run-scene --scene full_random_1 --video fixed --max-duration-s 600
```

Run the one-crate straight-line scene, or generate a new independent
randomized layout:

```bash
python scripts/f3_campaign.py run-scene --scene stage1_single_crate_straight --video fixed --max-duration-s 90
python scripts/f3_campaign.py run-scene --scene random --seed 702 --video fixed --max-duration-s 600
```

Predeclared scene generation, resumable campaign and artifact verification:

```bash
python scripts/f3_campaign.py predeclare
python scripts/f3_campaign.py resume
python scripts/f3_summarize.py
python scripts/f3_verify_videos.py
```

Use a new attempt ID/output directory for a fresh recording or repetition
of an already completed scene, following the launcher/worker conventions.
Do not overwrite historical outputs. The original seed registry includes
600 (fixed full demo), 610/611/612 (smaller stages) and 700/701 (randomized
full scenes). The same seed fixes the generated layout and initial
conditions; it does not guarantee identical physical outcomes.

The separate blog demonstration is recorded using a robot-following
camera behind and to the side of Go2. The fixed-view commands above
reproduce the original evaluation camera; consult the local recording
script/help for the chase-camera option.

### Earlier experiments (historical reproduction)

F1:

```bash
python scripts/run_smoke.py --device cuda:0
python scripts/campaign.py --phase screening
python scripts/campaign.py --phase replication
python scripts/campaign.py --phase replication --protocol configs/f1_protocol_rep_iteration2.json
python scripts/verify_videos.py
python scripts/summarize_and_plot.py
```

F1.1:

```bash
python scripts/f11_probe.py --device cuda:0
python scripts/f11_probe_extra.py --device cuda:0
python scripts/f11_probe_stop.py --device cuda:0
python scripts/f11_offset_experiment.py --device cuda:0
python scripts/f11_campaign.py --phase dev --controllers A,B,C --batch-size 5
python scripts/f11_campaign.py --phase final --batch-size 5 --video-batch-size 3
python scripts/f11_summarize.py
python scripts/f11_verify_videos.py
```

F2:

```bash
python scripts/f2_run_tests.py
python scripts/f2_campaign.py status
python scripts/f2_campaign.py smoke
python scripts/f2_campaign.py resume
python scripts/f2_summarize.py
python scripts/f2_verify_videos.py
```

F2-R:

```bash
python scripts/f2r_campaign.py status
python scripts/f2r_run_tests.py
python scripts/f2r_diagnose.py
python scripts/f2r_campaign.py smoke
python scripts/f2r_campaign.py resume
python scripts/f2r_summarize.py
python scripts/f2r_verify_videos.py
```

Existing campaigns use atomic state files, status/stop reasons and resource
ledgers. Completed episodes are not silently repeated on resume.
Historical budgets may prevent launching new trials; do not remove or
bypass budget checks to reproduce an archived experiment.

## 6. Repository and artifact layout

```text
autorobot_v6/
├── COMPONENT_PROVENANCE.md
├── imported/exp006/              # frozen v5.2 policy and provenance
├── configs/                     # protocols, skill configs, hashes
├── src/autorobot_v6/            # original F1 modules
│   ├── v52_base/                 # imported v5.2 modules
│   ├── f11_*.py                 # F1.1 contact-aware stabilization
│   ├── f2_*.py                  # navigation and shared skill interfaces
│   ├── f2r_*.py                 # improved manipulation and parking
│   └── f3_*.py                  # multi-crate environment/planner/executor
├── scripts/                     # workers, campaign launchers, reports
├── tests/                       # CPU, geometry, planner and skill tests
└── output/
    ├── F1/                      # single-crate feasibility
    ├── F1_1/                    # active stabilization
    ├── F2/                      # integrated navigation and pushing
    ├── F2_R/                    # reliable manipulation attempts
    └── F3/                      # final continuous Sokoban baseline
```

Each stage's output directory contains its `REPORT.md` and available
`results.csv` / `results.json`, plots, videos, per-episode configs and
telemetry, status, experiment log and frozen selection/configuration.
F1's operational state is also recorded in the root `state.json`,
`PROGRESS.md` and `EXPERIMENT_LOG.md`. Later campaigns keep separate state,
resource ledgers and logs.

Important F3 source modules:

- `f3_env_cfg.py`, `f3_mdp.py`, `f3_scenarios.py` — scene, physics-facing
  events, deterministic layout generation and screening.
- `f3_planner.py` — assignment, candidate transport routes and feasibility
  checks.
- `f3_navigation_adapter.py`, `f3_skill_adapter.py` — existing skills
  adapted to multiple crates and distance-aware segments.
- `f3_controller.py`, `f3_runner.py` — hierarchical execution and single
  simulator ownership.
- `f3_telemetry.py` — measurements, contact identity, independent verification.
- `tests/test_f3_baseline.py` — F3 CPU and planner-only checks.

Representative original evaluation videos:

- `output/F3/videos/f3_stage1_seed610_attempt2_fixed.mp4` — successful
  single-crate straight push.
- `output/F3/videos/f3_full_demo_seed600_attempt5_fixed.mp4` — best verified
  partial full-scene result (1/5).
- `output/F3/videos/f3_full_random1_seed700_fixed.mp4` — randomized
  full-scene failure during restaging.

Published chase-view demonstration:
[continuous_sokoban_seed600_demo.recoded.mp4](https://github.com/Koziev/so101-lab/blob/main/docs/assets/autorobot_v6/continuous_sokoban_seed600_demo.recoded.mp4).

### Resource accounting

The original F2–F3 campaigns used conservative owned GPU-process wall-time
accounting:

| Campaign | GPU-hours |
|---|---:|
| F2 | 0.514509 |
| F2-R | 1.069385 |
| F3 | 0.232312 |
| **Combined** | **1.816206 / 2.0** |

This combined total excludes F1, F1.1 and the later presentation-only
recording; it is not the total cost of the entire v6 project. The
separate original F1.1 campaign used approximately 0.7392 GPU-hours.
There was no training GPU time in v6. Simulation code made no paid
API/Visual Critic calls in these campaigns; actual OpenCode provider spend
was not observable from the recorded simulator infrastructure.

## 7. Limitations and future work

The key bottleneck exposed by composition is reliable robot maneuvering
in close proximity to crates. The frozen exp006 policy walks well, but was
not trained for precise stationary holding, reverse motion or in-place
turning. After a successful push, it frequently cannot create enough
clearance to turn away and begin the next navigation segment. Attempted
retreat and turning can cause unintended contact. This explains many
direction-change and multi-crate failures; it does not establish that
every remaining planning or manipulation failure is caused by locomotion.

The current procedural baseline deliberately avoids an increasingly
complex recovery controller designed to compensate for this limited
movement repertoire.

The next independent locomotion-training iteration should investigate a
more general policy trained from scratch, supporting:

- Stable standing and near-zero velocity tracking.
- Forward and reverse locomotion at different speeds.
- Clockwise and counterclockwise in-place turning.
- Left and right strafing.
- Stable transitions between movement commands.
- Eventually, separate appropriately configured stair-climbing and
  jumping tasks.

Preserve exp006 as the reference and evaluate new policies against the
same high-level interfaces and physical benchmarks before drawing
conclusions about their benefit.

Generation of the visual Navigation Policy's supervised fine-tuning
dataset remains deferred until the procedural teacher becomes sufficiently
reliable. AutoRobot v6 therefore closes as a **completed procedural
hierarchical baseline with partial physical success**, not as a solved
Continuous Sokoban task or a finished autonomous vision-based policy.
