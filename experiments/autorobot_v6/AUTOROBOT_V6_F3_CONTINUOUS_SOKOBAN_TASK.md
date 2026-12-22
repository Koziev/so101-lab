# AutoRobot v6 — F3: Continuous Sokoban (final procedural baseline)

## 1. Objective and interpretation

Complete the initial Continuous Sokoban implementation in
`~/polygon/autorobot_v6`: a simulated Unitree Go2 robot autonomously plans
and executes physical crate pushes, moving movable crates into separate
parking spots in a continuous 3D arena.

The research objective is to demonstrate the **hierarchical control
architecture in action**, not to produce an exhaustive or universally
reliable Sokoban solver. The previous experiments have established a
working navigation skill, a physically functional but imperfect pushing
skill, and independent parking verification. Use these components as they
are, with the minimal adaptations required for composition.

Successes, partial solutions, collisions, manipulation failures, unreachable
staging poses, dead ends and incorrect plans are experimental observations.
A lack of complete solutions is not a verdict on hierarchical control.
Do not require F2-R to pass its old reliability gates before implementing F3.
Conversely, do not describe an unsuccessful trial as solved.

**Do not spend this experiment trying to overcome the limitations of exp006
through increasingly complicated procedural locomotion or manipulation
logic.** A new locomotion-policy training experiment will be conducted
separately after F3. Do not retrain or fine-tune in this session. Defer
generation of a visual Navigation Policy SFT dataset and all learned
higher-level policies until the procedural teacher becomes more reliable.

Implement the code, run actual simulator episodes and produce videos and
a concise report. Do not stop after drafting a plan.

## 2. Read-only preflight and frozen components

Read the root README, the F1/F1.1/F2/F2_R reports, configs, selected records,
source, telemetry, episode registry and reproduction commands. Follow
existing project conventions and avoid duplicating the simulator.

Preserve all historical files, models and experiment results. Verify:
- Frozen exp006 locomotion policy:
  `imported/exp006/policy.pt`, SHA-256
  `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`.
- F2 protocol SHA-256
  `268f6425956384da704c499505d12569a073e03eca7144784ec7142355cc8df7`.
- F2-R protocol SHA-256
  `93f2e3d4ce2822edc5e137833e17afbdb33e6675b5ee178852da4b1b65652f6a`.
- Frozen F2 navigation and handover implementation, using hashes from
  `output/F2/best/` and `output/F2_R/best/`.
- Selected F2-R composite configuration:
  `configs/f2r_candidate_selected.json`, SHA-256
  `77ace756eb70db1ba47da018256a4ac8899696dd22f11b6be0118bb15c9bd1c4`.
  It uses improved contact-aware incremental pushing and precision
  parking; recovery on the standard task is disabled. Preserve that
  setting by default. Do not revive the failed experimental recovery
  state machine or tune it again in F3.

Prior evidence:
- F2 navigation and measured handover: 10/10 each.
- F2-R held-out single-crate tasks: 4/10 verified parkings, 6/10
  controlled pushes, 10/10 handovers, one fall during cleanup.
- F2-R dedicated recovery: 0/6; precision parking: 3/6.
- F2-R final crate footprints were inside target cells in 8/10
  standard episodes, but only 4/10 met the full verification criterion.
- exp006 was trained for locomotion, not reliable stationary holding,
  reverse, strafing or precise near-contact turns. These known
  limitations are accepted in this baseline. Zero commanded velocity
  does not imply a stationary robot.

New code belongs in separate F3 modules and configs. Preserve the existing
entry points and freeze old source. Any necessary generalization of the
manipulation skill must live in an F3 adapter or explicitly labeled
minimal derived implementation, with exact changes documented. Do not
silently modify the F2/F2-R benchmarks or claim they remain identical
if their logic has changed.

Use env_isaaclab, installed Isaac Lab / Newton MJWarp and RTX 5080
(selected by physical UUID; confirm actual binding). Do not use RTX 3090.
Preserve existing robot, actuator physics, floor and crate material,
0.005 s physics dt, 0.02 s control dt, 48-D actor observation, 12-D
joint action, and existing action scaling. Use exp006 exclusively for
robot movement through its body-frame velocity command interface.

No software installation, upgrades, system configuration changes, writes
outside the current project, direct servo/joint or root-velocity override,
artificial forces, robot–crate attachments, crate dragging by simulator
commands, collision-rule bypass, or mid-episode position/velocity edits.
Only initial scene placement is permitted. Preserve inherited environment
variables; never reveal credentials. No paid API or VC calls from the
simulator. The human will inspect videos.

## 3. Complete Continuous Sokoban scene

Implement the following original environment, reusing F2 assets and
physics wherever feasible:

- 20 m x 20 m flat arena with a visual 1 m x 1 m grid (400 cells).
- Perimeter walls, visually gray concrete/granite-like if possible using
  existing materials. Walls have their existing physical collision geometry.
- 15 fixed obstacles in the full configuration, each approximately
  0.5 m x 0.5 m x 1 m, visually distinct from crates and floor.
- Five individually identifiable movable crates in the full configuration.
  Each uses the existing 0.5 m x 0.5 m x 0.6 m geometry, mass 2 kg,
  effective dynamic friction 0.6 and F1/F2 material implementation.
- Five separate blue, world-aligned 1 m x 1 m parking cells on the floor,
  non-colliding and not initially occupied by a crate or obstacle.
- One Go2 robot with a valid randomized initial continuous position and yaw.
- Fixed elevated, slightly off-center camera framing the entire scene;
  distinctive crate IDs/labels and parking-cell indicators are helpful
  for human inspection. Optional additional near-overhead or chase view.

One crate per parking cell. Crates are interchangeable for goal assignment;
stable internal identities are still required for tracking and planning.
Grid cells provide visual organization, goal positions and optional
planning abstractions. Crate and robot positions, orientations, velocities
and interactions remain fully continuous throughout physics execution.

Generate original seeded layouts with actual collision geometry checks.
Maintain at least 1 m clear edge-to-edge between stationary obstacles,
sufficient robot/box passage and maneuvering clearances, and no initial
overlap. Do not require all crates to lie at cell centers or have a
canonical orientation. Include some aligned or nearly aligned crate
orientations in the easier baseline family to match the known pushing
skill; include continuous yaw perturbations. Do not select or reject
layouts based on subsequent execution success.

Geometric layout screening may ensure each crate and target has at least
one nominal reachable push approach and avoid obvious completely trapped
initial placements. Record the screening rules/rejected draws. A
geometric feasibility screen is not proof of dynamic solvability; allow
the planner or physical execution to fail. Include one fixed original
demonstration layout with deliberately generous clearances and relatively
short routes as well as randomized full layouts. Keep these categories
separate in reporting; never present the easy layout as a random draw.

## 4. Hierarchical control interface

Build the following components:

1. Scene state / observation adapter
2. High-level crate-to-target assignment and push-route planner
3. Task executor (finite state machine; bounded replanning)
4. Existing F2 navigation skill
5. Existing F2-R push / parking skill through minimal F3 adapter
6. Frozen exp006 locomotion policy
7. Simulator, independent verification, telemetry and video

Ground-truth scene state is permitted at planner/skill level. The
locomotion policy still receives only its existing actor observation.
The planner does not use a VLM, image inference or trained navigation model.

At each decision, maintain:
- robot pose/velocity, walls and obstacles;
- stable IDs, actual world-space pose/footprint/velocities for every crate;
- target IDs, exact cell geometry, actual occupancy and assignments;
- currently active crate and segment, selected face, target/intermediate
  pose, execution status and bounded retry history.

Use exact active-crate collider/path IDs in contact telemetry, not
substring matching that would combine contacts across different crates.
All non-active crates, including parked crates, are obstacles for
navigation and pushing. Monitor contact with them and displacement
throughout execution. A parked crate displaced later loses its parked
status. Never permanently mark a crate as parked without rechecking.
Do not count transient crossings or multiple crates in one spot as success.

Exactly one owner of simulator stepping, actor inference, command overrides
and video recording. The same simulation execution spans every skill,
segment, crate and high-level replan. No environment reset at handover;
record the actual poses and step continuity at each transition. Preserve
one-step command-observation alignment: capture actor-consumed command
(from current actor observation) separately from the newly requested
override, and keep pre-action and post-step states aligned.

Keep high-level planning independent of locomotion model internals so a
future improved locomotion policy can be substituted through a documented
velocity-command interface.

## 5. A simple continuous Sokoban planner

Implement a practical baseline, not a mathematically complete solver.
The following design is suggested; a simpler equivalent is acceptable.

### 5.1 Assignment and candidate routes

For each not-yet-parked crate and unoccupied target, estimate transport
cost and geometric feasibility from the current real-valued pose.
Use a small deterministic candidate set (nearest reachable target,
low-cost one-to-one assignment, or bounded search over assignments;
five crates allow inexpensive enumeration if useful). Avoid selecting
the closest target blindly when its staging area or path is blocked.

Plan a piecewise straight crate-center route using inflated occupancy
geometry / A* / visibility graph. A 0.15–0.25 m planning grid is reasonable,
but **never snap actual crate or robot poses to cells**. Include walls,
stationary obstacles and all other crates. Use conservative clearance
for crate's rotated square footprint and expected drift; check segments
and their swept envelope in continuous coordinates.

The planner must consider that the robot pushes from behind; a
collision-free crate route alone is insufficient. For each segment:
- use the measured crate pose to enumerate appropriate physical faces;
- determine a reachable pre-push staging pose and approach runway;
- check room to move around the crate and re-stage at a turn, including
  the robot's collision envelope;
- reject segment choices incompatible with the current skill's validated
  approach/face/command capabilities;
- use actual crate motion observed during execution to assess and
  replan future segments.

For the baseline, restrict direction choices to physically plausible
face-normal pushes (with small allowed deviations for the existing
contact-aware controller). Consider nominal crate orientation and
square symmetry for turns; do not assume arbitrary box rotation can be
commanded. A coarse route is a hypothesis subject to geometric and
execution checks, not a guarantee of correct motion.

Choose a small number of segments, preferring short routes and generous
clearance. Avoid unnecessary face changes. Limit each macro-segment to
a distance supported by the adapter, nominally no more than about 3 m.
Split longer straight routes as needed. Plan explicit intermediate
waypoints, distinct from final parking spots.

### 5.2 Handling dead ends

Implement simple safeguards only:
- avoid obvious wall/corner traps and moves that leave no reachable
  pushing face or escape/staging region;
- try another feasible crate–target assignment or crate order when a
  previous choice is blocked;
- replan from measured continuous state after any segment failure or
  unexpected crate motion;
- use bounded rejected-candidate history, repeated-state/no-progress
  detection, retry cap and task deadline.

Do not attempt a comprehensive combinatorial Sokoban solver, exhaustive
search over continuous poses, expensive trajectory optimization or
motion planning designed to compensate for exp006's limited control.
If no useful plan is found under the finite search budget, report
`PLANNER_EXHAUSTED` / `DEAD_END_SUSPECTED` rather than claim a proof that
the configuration has no solution. Store the reason, rejected moves,
observed poses and partial progress.

## 6. Minimal manipulation adapter and execution

F2 and F2-R established the 3 m single-crate task; some parts of their
code use a fixed target distance, progress interval or parking meaning.
Inspect and explicitly generalize only what is needed to execute
sequential pushes safely in F3.

Define a small interface (names illustrative):

    plan = planner.next_action(scene_state)
    skill.start(crate_id, segment_endpoint_xy, selected_face, mode, limits)
    command, status, diagnostics = skill.step(observation, dt)
    skill.result()

Use two distinct segment types:
- TRANSPORT: move one crate toward an intermediate continuous waypoint.
  Use a fixed local task frame for this segment, measured actual distance
  and direction; a reasonable endpoint region (e.g. 0.20–0.25 m) and
  sufficiently settled/disengaged state are needed for handover.
  Validate arrival against the intended continuous region/clearance.
  Intermediate movement is not final parking.
- PARK: push or trim toward an assigned real parking cell and use
  the existing independent exact F2/F2-R parking verifier.

Do not use the historical hard-coded [2.5, 3.5] m Level B forward interval
for arbitrary-length segments. Do not apply a target-distance shortcut
or relax the original parking verifier. For historical 3 m regressions,
keep original Level B semantics. For new TRANSPORT segments, document
distance-aware progress, cross-track tolerance and endpoint criteria
before testing. A waypoint already reached without movement is a
skipped/no-op segment, not a successful physical push.

Recompute a new segment frame at each actual planned direction change from
the measured current crate state and endpoint; retain the complete
global crate trajectory and prior segment errors. Do not reset the frame
inside a segment to hide drift. Use F2's selected-face geometry,
world-aligned parking checks and bounded command transitions.

High-level execution:

    OBSERVE -> ASSIGN_AND_PLAN -> PLAN_APPROACH -> NAVIGATE_AND_ALIGN
      -> HANDOVER -> PUSH_SEGMENT -> VERIFY_SEGMENT / VERIFY_PARK
      -> OBSERVE_AND_REPLAN -> NEXT_SEGMENT / NEXT_CRATE -> FINISH

Retain robot/scene physical continuity and stable crate identity. At any
state, handle bounded failure or cancellation. A failed segment with a
safely disengaged robot may trigger a different feasible action. If
disengagement is unsafe or the robot falls, end that physical episode and
record the failure. No infinite retries or repeated collisions.
Suggested maximum 1–2 attempts for the same failed staging/segment
configuration, a finite global segment/replan limit, and no-progress
timeout; freeze exact values in config.

Use existing F2/F2-R command limits and slew, vy=0, same body-frame vx/wz
interface, conservative push/turn behavior and existing bounded
disengagement. No new complex recovery controller, no unsupported
strafe/stand/jump commands, no new simulated physics. If a direction
change or final correction cannot be executed reliably, that is precisely
a limitation this baseline is intended to expose.

Do not turn cosmetic margin improvement or additional trim into an
unbounded task. Preserve independent target validation and report if
precision, stop/settle or cleanup causes a failure even after the crate
has visibly reached its goal.

## 7. Evaluation: demonstrate the hierarchy, do not demand perfection

Use stage-gated implementation testing, not mandatory reliability gates.

### CPU/geometry and planner tests

Run existing relevant F2/F2-R tests and new F3 tests for:
- deterministic scene generation, distinct IDs, feasible initial layout;
- one-to-one assignment, already occupied goals and loss of parking;
- continuous collision/swept geometry and robot staging at turns;
- simple one-crate straight route, one-crate L-shaped route and
  two-crate interactions (including a blocked target and changed state);
- no-op, unreachable staging, no-progress and bounded search termination;
- arbitrary-length segment semantics, physical face symmetry, parking
  vs intermediate waypoint, real-world footprint and command timing;
- identity isolation for multi-crate contact/safety checks;
- manager handover, single simulator ownership and final classification.

An idealized planner-only test using nonphysical hypothetical transitions
is allowed solely for CPU unit testing. Clearly label it as such. It
does not count as a solved physical episode.

### Physical baseline demonstrations

Predeclare fresh seeds (e.g. development 600-series, final 700-series,
check all registries) and scene definitions before physical execution.
Use the following progression:
1. One crate, open space, one straight push: minimal adapter regression.
2. One crate, prescribed route with one non-collinear direction change,
   with sufficient geometric clearance: observe release, reposition
   and second push.
3. Two movable crates, two distinct goals and a small set of obstacles:
   test identities, sequential assignment/execution and occupancy updates.
4. Full scene (20 m x 20 m, 15 obstacles, five crates, five parking spots):
   one deliberately simple demonstration configuration plus at least one
   independently generated randomized layout as resources permit.

Try the full hierarchy even if a smaller physical trial fails because
of expected exp006 manipulation limitations. Fix actual infrastructure/
interface/geometry bugs before proceeding; do not devote the session to
tuning the old pushing skill to clear success-rate gates. If simulation
cannot run safely or core functionality is broken, stop explicitly.

Aim for one complete physical run of the full scene and one additional
randomized full-scene run within budget. A complete run means it reaches
a legitimate terminal state, not necessarily that all crates are parked.
Record all attempts (including complete failures); do not repeatedly
reroll layouts until a good video appears.

Predeclare episode limits in simulation time and wall-time subprocess
timeouts. Keep approximately 45 s navigation / 60 s manipulation per
ordinary segment as reference, with bounded settling and cleanup. Since
a multi-crate task contains multiple segments, use a larger but finite
global simulated-time limit (e.g. up to 600–900 s for full scenes),
finite macro-segment/replan counts, and time requirements consistent with
the measured throughput and remaining GPU/wall budget. Report actual
times and deadline attribution, not an artificial 20 s global limit
from v5.2.

### Metrics and interpretation

Full task solved only if all required parking cells contain distinct
correctly parked crates simultaneously:
- exact rotated crate footprint entirely within its real 1 m cell;
- crate linear speed <=0.02 m/s and angular speed <=0.05 rad/s;
- stationary-inside verification for at least 2 s and retention through
  the final verification window; no later loss during execution;
- robot upright, physically disengaged from crates, no unclassified
  safety/unauthorized-contact violations.

Keep individual crate-level parking status and a separate geometric
occupancy score. End-of-run partial success is the number of verified
distinct parked crates (0–5) and percentage of total, not just a binary
all-or-nothing flag. Report temporary parking events separately from
crates still parked at the end. Any fall, unintended collision or unsafe
handover is a failure event even if the crate is already inside a goal.

Report per scene:
- solved yes/no; final verified parking count and geometric occupancy;
- planned vs completed segments and direction changes; manipulated crate
  IDs; final assignments and actual robot/crate trajectory lengths;
- navigation vs manipulation vs planning/settling time, replans/retries;
- handover validity, target/segment errors, minimum clearance, contact
  events, work, final pose/footprint margins;
- number and type of failures (planner exhausted, geometric dead end,
  unreachable staging, insufficient locomotion command tracking, drift,
  segment timeout, parking loss, unsafe contact/fall, infrastructure);
- episode duration, GPU usage, exact initial seed/layout and video paths.

The aim is to establish a runnable baseline and gather evidence. No
minimum number of solved layouts is a condition for completing F3.
If no complete 5-crate solution occurs, describe the best partial
attempt and its limitations; do not claim the problem is solved or
infer that the concept itself failed.

## 8. Presentation and videos

Use the original arena layout described above. Provide a clear elevated
fixed oblique view of the entire scene, with walls, obstacles, grid,
distinct crates and blue target cells visible. Add a chase or close
camera for representative pushing/turning interactions where affordable.

Record the actual measured execution, successes and failures alike:
- one full recorded physical episode per test stage if possible;
- full-scene video(s) are the highest priority;
- retain the whole chronological trajectory, including assignment,
  navigation, pushing, replanning, and final stop; do not splice
  different physical runs into one apparent solution.

Use existing recorder and format: 1280 x 720, 30 fps, H.264 MP4,
decode/frame-count and provenance verification. Full-motion recordings
may be long; optional shorter highlights must be labeled as edited and
must not replace full originals. Use a single fixed camera first to
avoid unnecessary render cost. Ensure a human can understand which
crate was being moved to which goal from scene markings and the report.

## 9. Resource limits, logs and resumability

F2 and F2-R consumed 1.583894 of the previous 2.0 GPU-hours. No additional
GPU allowance is assumed for this baseline without authorization.
Use the remaining **0.416106 GPU-hours (~25 minutes)** as the initial
F3 simulator/recording allocation; verify the actual available ledger
and use the lower amount if it changed. CPU code/planner development is
not GPU time. Measure simulation and video throughput during the smoke
test. Prioritize a full-scene run over extensive repetitions.
If the desired number of full-scene videos will not fit, complete one
bounded meaningful demonstration if possible, then save resumable state
and report the additional estimated GPU-time requirement. Do not silently
exceed the budget; any extension requires explicit approval.

Target at most 4 hours wall time for the unattended session. No
additional paid simulator/VC calls. Respect the overall paid-API cap of
$10; OpenCode inference is the only expected paid API use, and current
unobservable provider spend/credit must be reported rather than assumed.
Never change provider/model/credentials yourself.

Do not launch untracked jobs or open-ended searches. Run one owned GPU
simulation worker at a time; bound subprocess runtime and clean up only
processes started by this experiment. Print regular console heartbeat
(at least every 30 s during lengthy calls) with stage, seed, active
crate/goal/segment, number parked, simulator time, wall time/ETA,
remaining GPU and latest artifact path. Preserve partial attempts,
classify deadline/interrupt/blocked statuses, and maintain atomic
resumable state. On resume, validate hashes and resource use; do not
overwrite or repeat completed attempts. Interrupted physics episodes
can be rerun from recorded initial conditions as a separate attempt,
not continued from an invented state.

## 10. Artifacts and completion

New source, tests and scripts under existing project conventions
(e.g. `src/autorobot_v6/f3_*.py`, `configs/f3_*.json`,
`scripts/f3_*.py`). Create CLI `status`, `smoke`, `resume` (or
equivalent) as in F2/F2-R. Include a command to generate/run a specific
seeded full-scene layout and a command for reproducible planner-only
tests.

Store all new execution artifacts under `output/F3/`:
- `REPORT.md` — concise executive summary, final outcome, complete vs
  partial solutions, best video, deepest demonstrated hierarchy stage,
  failures and diagnosis, resource usage and next recommendation.
- `PROGRESS.md`, `EXPERIMENT_LOG.md`, `state.json`,
  `resource_ledger.jsonl` — live progress, decisions, stop reason and
  exact artifact paths.
- `configs/` — protocol, scene definitions, seeds, exact source/config
  hashes and minimal skill-adapter changes.
- `tests/` — CPU/geometry and physical smoke results.
- `results.csv`, `results.json`, `episodes/` — per-episode and per-crate/
  per-segment measurements, trajectories, plan history, contacts,
  actual requested and actor-consumed commands, terminal classification.
- `plots/` — arena layout, planned and observed robot/crate trajectories,
  parking count over time, state timelines and failure markers.
- `videos/` — full original videos, manifest and verification.
- `README.md` — exact commands, reproduction, status/resume, available
  results. Append a short pointer in root README and preserve history.

At end, provide a brief human-readable report with deepest stage,
full configurations attempted, number solved, best number of crates
parked, exact video paths, main failure categories and resources used.
If F3 is runnable but imperfect, finalize it as the procedural baseline.
Do not start new training or SFT generation. Clearly separate:
(1) software/integration completeness,
(2) results of the actual physical episodes,
(3) remaining locomotion capability hypotheses.

## 11. Subsequent research — explicitly out of scope for F3

After F3 has been reviewed and archived, the next locomotion-training
iteration should aim for a more general Go2 movement repertoire, not
another ad hoc manipulation-specific controller. The intended new
capabilities include stable standing and velocity tracking, clockwise
and counterclockwise in-place turning, forward/reverse locomotion,
left/right strafing, transitions at low speed, and eventually stair
climbing / jumping in a separately appropriate environment.

Plan that training experiment separately, from scratch, based on the
exp006 lessons; preserve exp006 as the reference. F3's failure telemetry
should help define the required command distribution and evaluation
tests. Do not implement or train the new policy in this session, and
do not assume that a more capable policy will automatically solve every
planning or contact-dynamics issue.

Start now with preflight, implement the complete baseline, run the tests
and bounded physical demonstrations, and preserve the results for review.
