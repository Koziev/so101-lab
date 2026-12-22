# AutoRobot v6 — F2-R: Reliable Crate Manipulation

## 1. Objective

Continue AutoRobot v6 in `~/polygon/autorobot_v6`. Improve the procedural
single-crate manipulation skill so that a Go2 robot can reliably recover
from lateral trajectory errors, accurately park a crate, and disengage
safely. Preserve the successful F2 continuous-space navigation and
navigation-to-manipulation handover.

Test the hypothesis that improved contact-aware, closed-loop manipulation
and bounded recovery, without retraining the locomotion model, are
sufficient to solve the existing F2 single-crate task.

The deliverable is implemented code, actual simulation results, videos
and a concise report. Implement, test and evaluate autonomously in this
session. Do not stop after writing code or request routine launch approval.

## 2. Evidence from F2

Read `output/F2/REPORT.md`, `results.csv`, `results.json`, `state.json`,
`best/selected_candidate.json`, `best/frozen_hashes.json`, the exact selected
configuration, scenario registry, F2 source, and relevant episode-level
telemetry and videos. Also inspect F1.1's selected controller and report.

F2 completed all 20 held-out episodes:
- Navigation-only: 10/10; valid integrated handover: 10/10.
- Physical pushing: 10/10; controlled pushing (Level B): 4/10.
- Independent verified parking: 3/10; 1/5 empty and 2/5 obstacle cases.
- Zero falls, wall/obstacle contacts, crate tipping/climbing and unauthorized
  crate contacts in final evaluation. Two failures (301, 306) nevertheless
  had unsafe terminal handover because the robot remained in contact with
  the crate after the bounded disengagement attempt.
- Six recovery attempts in two development scenes (204, 206) produced
  zero successful recoveries. The baseline C adapter remained selected.
- F2 acceptance: `F2_feasibility_gate_not_met`.

Investigate the following distinct failures using actual telemetry:
- Seeds 300, 301, 303, 306: large lateral excursions (~0.38–0.40 m),
  ineffective restaging, timeout.
- Seed 308: max lateral deviation 0.245 m but insufficient forward
  progress (2.472 m); seed 304: forward progress 2.729 m but drift and
  incomplete parking.
- Seed 309: B passed, but parking failed after only 0.54 s of containment.
  Final footprint exceeded the cell boundary by about 5.3 mm despite
  good center tracking. Based on final poses, successful seeds 302, 305,
  307 had only about 4.9, 8.9, 12.0 mm of minimum footprint margin.
- F1.1 and F2 documented the sensitivity of contact dynamics to very
  small differences in initial state and simulation numerics.

Do not assert that every failure has the same cause. Reconstruct the
specific sequence leading to the lateral excursion, failed recovery,
parking loss or inability to disengage. Historical final seeds may be
used for diagnosis and optional regression only, never as the new
held-out evaluation.

## 3. Frozen components, environment and scope

Freeze and verify:
- `imported/exp006/policy.pt`, SHA-256
  `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`.
- F1.1 controller C, `src/autorobot_v6/f11_control.py`, SHA-256
  `05eb9b211af9f64f78af25f86f925d8f03fdc2cedb7a696b8bd6dfc12046e368`;
  `configs/f11_controller_C.json`, SHA-256
  `3ba946623a21b4f4556efad566fd8a601d4cf92cb8f4d85d2c4ee824ec1f92d1`.
- `configs/f2_protocol.json`, SHA-256
  `268f6425956384da704c499505d12569a073e03eca7144784ec7142355cc8df7`.
- F2 selected baseline and its recorded source/config hashes, including
  task-frame, navigation, approach-runway, collision checks and handover
  implementation. Resolve exact names and hashes from F2 artifacts.

Leave all F1, F1.1 and F2 sources/configs/results read-only. Add new F2-R
modules, configs and tests. Preserve an exact F2 baseline entry point.
The existing navigation planner may be invoked by the new recovery skill
for new staging goals, but its core implementation and initial navigation
configuration must remain unchanged. Changing only recovery goal generation
is in scope. Use one continuous episode runner; no reset at skill transitions.

Same simulator: env_isaaclab, installed Isaac Lab/Newton MJWarp, RTX 5080
selected by physical UUID (verify actual binding; never use RTX 3090).
Same 20 x 20 m walled arena, world-aligned 1 m parking cell, 0.5 x 0.5 x 0.6 m
crate, mass 2 kg, effective dynamic friction 0.6, same floor/robot/crate
physics, timestep 0.005 s and control timestep 0.02 s, 48-D actor
observations, 12-D actions, action scaling and actuators. Use actual
existing F2 configurations. Up to 3–5 obstacles as in F2.

No retraining/fine-tuning, other locomotion models, new learned dynamics
models, simulator shortcuts, scene or physics modification to make the
task easier, unphysical forces, constraints attaching robot to crate,
pose/velocity changes during episodes, direct joint overrides, software
installation, system configuration changes, writes outside this workspace,
or VC/API calls from simulation code. Preserve inherited environment and
credentials; never log secrets. Initial states may be placed only at the
start of an independently documented episode.

Ground truth simulator poses, velocities, collision geometry and measured
contact data are allowed. This is a procedural teacher feasibility study,
not training a vision policy. No multi-crate Sokoban, curved multi-segment
crate routes, navigation-policy SFT dataset or RL. A small corrective
push at an altered heading/face is allowed only as a local recovery or
parking correction for the original straight-line task.

## 4. R0 — Diagnose and establish a reproducible baseline

Analyze saved F2 telemetry before launching more GPU work. For a small
representative set of failures and successes, plot synchronized:
- crate task-frame forward and signed lateral displacement/velocity;
- yaw, yaw rate, selected face and actual robot–crate relative pose;
- measured contact point, normal/force, signed offset and torque about
  crate COM (distinguish missing measurements from zero and pose proxies);
- requested and actual actor-consumed commands; stance/contact events
  if already available, controller states and state-machine timings;
- progress per push, restaging goal, distance to that goal, termination
  reason, target footprint margin and actual disengagement.

Inspect the previous recovery candidate: identify whether failures were
caused by inadequate retreat, unreachable staging pose, bad approach
heading, inability to lose contact, command tracking, wrong correction
geometry, or excessive time spent replanning. Show which event terminated
each of the six attempts if telemetry permits. Do not blindly increase
the recovery count or duration.

First reproduce the frozen F2 baseline under a few new development
scenarios (e.g. 4–6). Measure actual variability and cached trace
equivalence, not assume identical seed always means identical physics.
If useful, repeat 2–3 representative development scenes to quantify
stochastic contact sensitivity. Historical F2 outcomes alone are not a
fair paired baseline for candidate selection on new scenes.

Perform only small additional capability probes if needed: bounded
forward/turn commands, stopping creep, short safe retreat, a forward-arc
reposition or a low-speed approach. Confirm the command-observation
one-step delay and signed contact geometry using the existing pipeline.
Do not reintroduce sweeping locomotion tests or assume that a reverse
command produces actual backwards displacement.

## 5. R1 — Improved incremental pushing and early error prevention

Keep the basic validated incremental pushing mechanism as the starting
point. Design an independently named F2-R candidate A (compared with
exact frozen F2 baseline).

Suggested modifications, to be justified and bounded by development data:
- Estimate lateral-error trend and yaw-rate trend using short filtered
  histories, not just thresholded current pose. Use measured net
  robot–crate wrench/contact offset and actual crate motion to regulate
  intended pushing direction and contact point. Do not extrapolate
  unavailable force measurements.
- Predict whether the current short push will produce problematic lateral
  deviation. Adapt push increment and speed to the observed contact,
  yaw and drift; interrupt a push earlier when warranted. Existing
  nominal ~0.30 m increment is a useful reference. Near the target or
  when deviation grows, use shorter increments. Avoid indiscriminately
  reducing speed into an unvalidated or ineffective command regime.
- Establish a soft intervention band before the 0.25 m hard corridor
  limit (e.g. 0.10–0.15 m lateral excursion, or an earlier prediction of
  limit crossing). Use hysteresis and persistence to avoid oscillation,
  and evaluate whether corrective contact is feasible before proceeding.
- Preserve the original fixed task frame, original target, selected crate
  identity and the complete trajectory maxima through all corrections.
  Once the 0.25 m corridor limit is exceeded, a later recovery cannot
  make Level B true. It can still produce genuine parking success.
- Guard against loss of contact, ineffective pushes, growing yaw,
  clearance violations, repeated identical staging attempts and
  unbounded state transitions.

Do not turn this into an exhaustive hyperparameter grid search.
Select a small number of diagnosed interventions and record their
individual effects. Keep physically plausible commands and existing
safety limits.

## 6. R2 — Explicit bounded lateral-recovery skill

Add candidate B: the improved push controller plus a distinct recovery
state machine. It must solve the underlying physical problem, not merely
transition to a new controller state.

Suggested sequence:

    DETECT_DRIFT -> INTERRUPT_PUSH -> DISENGAGE
      -> MEASURE_SETTLED_CRATE -> CHOOSE_CORRECTIVE_CONTACT
      -> PLAN_SAFE_RESTAGE -> NAVIGATE_AND_ALIGN
      -> SHORT_CORRECTIVE_PUSH -> VERIFY_RECOVERY -> RESUME_PUSH

### Disengage and reposition

Use existing F2 capability limits as the initial conservative envelope:
vy=0; nav vx <=0.34 m/s; push vx <=0.45 m/s; |wz| <=0.60 rad/s;
max change in vx 0.012 m/s/step and wz 0.20 rad/s/step; original
short reverse burst -0.30 m/s for at most 0.8 s, gentle -0.20 m/s
hold only as validated. Confirm exact selected config. Do not increase
reverse amplitude, abruptly reverse or assume strafing/zero-command
stationarity. If a safe maneuver is impossible, terminate explicitly.
Maintain shared slew/command ownership throughout.

Disengagement is a measured condition: no active crate contact >1 N,
adequate separation and safe swept clearance. Do not start a turn or
navigation move while unintentionally pushing the crate. Reassess
actual retreat progress, fall/tip/clearance and the feasibility of a
forward-turn arc. Do not loop identical commands when retreat stalls.

Choose physically reachable targets around the crate, considering
actual pose, rotated footprint, desired direction of net correction,
candidate contact offsets and crate face normals. Explicitly find a
staging pose and an approach runway, collision-checked with sufficient
turning clearance. Reuse F2 planner and tracking logic. If the
nearest pose is blocked or cannot achieve a useful correction angle,
try a bounded set of alternatives. Do not choose a side face solely
because its discretized cell is closer. A short oblique or side-face
corrective push is allowed if feasible, but no arbitrary full route or
crate rotation solver. Log all rejected choices.

### Recovery success criteria

Record attempted recovery, reasons and full pre/post state. Distinguish:
1. disengagement success;
2. restaging and alignment success;
3. useful corrective contact and displacement;
4. recovery success; and
5. eventual verified parking.

Define recovery success **before testing** using physical evidence:
- the crate was initially outside the predefined soft band (or in a
  designated yaw/no-progress recovery state);
- the robot deliberately disengaged and physically re-staged as needed;
- actual corrective contact reduced the relevant error by a specified
  minimum (suggest lateral reduction >=0.05 m and return to |lat| <=0.15 m
  for lateral-error tests; use explicit analogous criteria for yaw);
- useful forward progress was subsequently restored (suggest >=0.15 m
  net forward progress without immediate recurrence of the error);
- no safety/unauthorized-contact violation, original frame and target
  preserved throughout.

For a deliberately prepared near-target recovery trial with insufficient
remaining forward distance, use verified parking instead of the forward
progress requirement; predeclare this separate case category.

Cap recovery attempts per episode (suggest 3) and elapsed recovery
time; failures consume budget. A re-staging command or reaching a
re-staging waypoint is not evidence that recovery succeeded.

## 7. R3 — Precision parking and verified safe terminal handover

Develop a dedicated close-range PARK_APPROACH / TRIM / DISENGAGE /
VERIFY_PARKING stage (candidate C, building on the best development
controller, not to be confused with original F1.1 controller C).

Use world-aligned parking cell and exact rotated crate footprint. For a
square crate with side a = 0.50 m, world yaw theta and cell center (tx, ty),
the half-span along either world axis is

    h = (a/2) * (abs(cos(theta)) + abs(sin(theta)))
    margin = 0.50 - h - max(abs(cx - tx), abs(cy - ty))

Validate this against transformed world-space crate vertices and the
existing independent F2 verifier. Keep the verifier unchanged; use a
separate control objective to create an interior margin.

Do not stop active manipulation simply because the crate center is
close to the target or because the old C controller reports PARK.
Aim for a robust positive footprint margin, e.g. 0.03–0.05 m,
after actual settling rather than merely crossing a boundary.
This is a soft controller objective, not permission to change the
existing pass/fail criterion. Account for yaw, contact asymmetry and
residual crate motion. Use measured short corrective pushes, conservative
pre-contact alignment and predicted stopping/disengagement distance.
If parking containment would be lost after a push, do not count success;
allow bounded correction within the time budget. Do not steer or kick
the crate merely to produce an attractive video.

Retain the independent F2 exact parking criterion:
- full rotated footprint inside the original 1 m cell;
- after active pushing stops, continuous stationary-inside interval
  >=2.0 s (crate linear speed <=0.02 m/s, angular <=0.05 rad/s);
- containment maintained during the defined post-stop verification;
- robot upright, physically disengaged (no robot–crate contact >1 N
  and center separation >=0.50 m, consistent with verified F2 rule);
- no safety/unauthorized contact violations.

Track signed final/minimum post-stop margin and settling duration.
A larger interior margin is preferred but does not redefine success.
During final evaluation, retain the original independent F2 verifier
and add a separately reported 5 s post-parking persistence check if
feasible within the original time limit. Do not use longer verification
to retroactively invalidate historical F2 results.

For all success and failure endings, explicitly evaluate safe terminal
handover. No contact while relinquishing control unless the episode is
terminated as an unsafe terminal failure. A bounded forward/turn retreat
may be appropriate if existing capability and collision checks justify
it; do not extend unsafe reverse attempts. Report any remaining unsafe
terminal handover separately from falls/collisions. For the F2-R final
candidate gate, **zero unsafe terminal handovers** are required.

## 8. R4 — Experimental design, candidate selection and qualification

Freeze evaluation protocol, scenario families, fresh dev and held-out
seed lists, time limits, metrics and selection rule before physical
tuning. Verify seeds do not overlap F1, F1.1 or F2. Use, for example,
400-series development and 500-series final, plus distinct seeds for
diagnostic suites. Store exact generated initial states and scene layout.

Use three independent test families:
- Standard full F2 task, identical scene-generation distribution and
  evaluation semantics: robot starts ~2–5 m away, random yaw, arbitrary
  push direction/face within F2's validated geometric scope, 3 m
  displacement, five empty and five obstacle scenes.
- Explicit lateral recovery: create valid *initial* continuous crate
  positions displaced sideways from the prescribed reference line
  (both signs, e.g. 0.12–0.22 m) and/or perturbed yaw (both signs within
  tested face feasibility), with a corresponding feasible robot pose
  and approach clearance. Keep the reference line fixed as part of the
  scenario, not recentered at skill start. Record state/precondition
  at start. Use separate recovery-suite bookkeeping; do not compare
  its initial offset or forward distance directly with the ordinary
  F2 task or claim it satisfies the ordinary Level B definition.
  No mid-episode perturbation, teleportation or artificial forces.
- Precision parking: start with a crate near, but not already parked
  in, the target; include off-center and rotated partial-overlap
  cases requiring a real corrective movement. Use distinct test IDs,
  do not count these as ordinary 3 m pushes or as the primary F2-R
  parking rate.

Use the diagnostic suites to localize control problems and test skill
capabilities rather than depending on random failure events. Record
generated scenes even when difficult; reject only predeclared geometric
invalidities, before running the policy, with explicit reasons.

Development:
- Exact baseline and candidate A early intervention paired on a small
  dev set; evaluate candidate B recovery on representative problematic
  dev states and candidate C parking on near-target cases.
- Adapt number of dev cases to measured throughput; bounded small
  comparisons (e.g. 4–6 standard common cases, small paired targeted
  suites). Repeat a few development conditions to estimate variability
  if needed. No indefinitely tuning one seed.
- Freeze a single composite selected candidate (it may retain baseline
  components if a proposed change fails). Select lexicographically:
  safety and safe terminal handover, verified parking, controlled
  pushing, demonstrated useful recovery, footprint margin, target
  error, then execution time/work. Require measured benefit before
  adopting a more complex change.
- Preserve all negative results; do not claim a recovery mechanism
  works if all of its successes were obtained without it being used.

Final test, after code/config/selection hashes are frozen:
1. Run 10 full held-out integrated episodes for the exact F2 baseline
   and 10 for the selected F2-R candidate, paired on fresh initial
   states (5 empty + 5 obstacles, same initial pose/config and physics).
   Use independent executions, record all attempts and outcomes.
2. Run six fresh intentional lateral-recovery cases for selected
   candidate, including both drift signs, plus six fresh near-target
   parking cases. If budget permits, pair the baseline on these suites
   too; report whether comparisons are paired or candidate-only.
3. At least two dev negative/precondition or blocked-restaging tests
   must safely terminate (bounded, classified, no hidden reset).
   Include navigation-to-manipulation handover regression in the full
   test; separate navigation time and errors.

Use the F2 primary time allowances unchanged:
- up to 45 s navigation, 60 s manipulation including recovery and
  parking verification, 120 s total episode cap including bounded
  safe terminal cleanup. No parking earned after the manipulation
  deadline counts toward the primary metric. Report actual cleanup
  time separately; do not hide deadline overruns.
- For targeted recovery and parking tests predeclare bounded time
  limits (e.g. 45 s and 25 s as starting choices). These are separate
  evaluations, not time extensions of the full task.

Primary F2-R qualification proposal:
- at least **8/10** independently verified full-task parkings, including
  at least **3/5** obstacle cases;
- at least 9/10 valid handovers and zero safety/unauthorized-contact
  violations in all selected final suites;
- zero unsafe terminal handovers in the selected final full-task and
  targeted suites;
- demonstrate recovery on at least 4/6 dedicated fresh recovery cases
  under predeclared physical criteria (report eventual parking too);
- at least 5/6 independent verified parkings in focused fresh parking
  cases.

Report Level B separately with original corridor and final-forward
thresholds; target at least 8/10 as an additional robustness goal.
Do not claim controlled pushing if recovery occurred after a corridor
violation. Report original F2 acceptance gate alongside new gate for
comparability. If the full F2-R candidate fails, classify partial
improvement and failure, rather than lowering the gate or pooling
dev/diagnostic trials into the primary score.

Report counts, denominators, paired per-seed results, Wilson intervals
and relevant continuous metrics. Because Newton contact dynamics are
not guaranteed deterministic, paired comparisons are comparisons of
initial conditions, not proof of identical stochastic realizations.
Avoid inferring a reliable population effect from ten trials or
claiming superiority from a single successful video. No tuning on
the new held-out sets.

## 9. Implementation and regression requirements

Add new modules in `src/autorobot_v6/` (e.g. f2r_manipulation_skill,
f2r_recovery, f2r_parking, f2r_controller, f2r_scenarios, f2r_telemetry,
f2r_runner as needed). Reuse F2 implementations wherever safe. Do not
fork an entire simulator or duplicate already validated navigation/math.

Maintain a long-lived step interface and one owner of simulator steps,
policy inference, velocity command overrides and recorder. Keep actor
observation layout and actual command timing; log both the new
requested command and actor-consumed command. Preserve no-reset
handover, global scenario state and original task frame. If safety
requires termination, classify it explicitly; no teleportation or
additional control steps hidden from metrics.

Run existing F2 CPU tests and new tests for:
- predictive/lateral thresholds, sign conventions, angle wrapping,
  hysteresis and no-progress/time limits;
- recovery candidate reachability, swept collision checks, preconditions,
  bounded retries and no false success;
- preservation of original progress, cross-track maximum and target;
- exact footprint geometry and positive margin at arbitrary yaw,
  regression for seed309-like partial overhang;
- independent stationary/containment verification, premature PARK
  rejection, interrupted/unsafe terminal conditions;
- skill stepping/cancellation/handover and command slew/timing.

Validate that regression against frozen F2 baseline is not confounded
by changes to runner, physics, crate material, navigation or metrics.
Perform short physical smoke tests before the full campaign.

## 10. Resources and autonomous operation

F2 used 0.514509 of its 2.0 GPU-hour allowance. F2-R can use the
remaining **1.485491 GPU-hours** (maximum 89.13 minutes, use the lower
actual available value if the F2 ledger has changed; never exceed
the cumulative F2 + F2-R 2.0 GPU-hour limit). No fresh GPU allowance
is assumed. Count inference, diagnostics, evaluation and video
simulation/rendering conservatively as GPU-process wall time. One GPU
worker at a time, RTX 5080 only.

Target 2–4 h unattended wall time, at most 4 h. Use a staged budget
based on measured throughput, reserving at least 30 GPU-minutes for
held-out evaluation and its videos. If necessary, reduce development
variants and optional targeted baseline repeats before reducing final
evaluation. Do not start a job whose conservative cost exceeds
remaining budget; if incomplete, report incomplete evidence. If
capability diagnostics show the frozen model cannot perform essential
maneuvers, stop boundedly with evidence rather than waste GPU time.

Respect the overall paid-API cap ($10). No additional paid simulator
or VC calls. OpenCode inference is the only expected paid API use; if
actual outstanding provider credit or usage is unobservable, disclose
it and do not claim budget enforcement. Do not change model/provider,
credentials or system configuration.

Create documented project-local `smoke`, `status`, `resume` commands,
using existing launcher conventions. Use bounded subprocess timeouts,
process ownership and cleanup. Regularly print current stage,
episode/seed, controller state, progress, elapsed wall time and
remaining GPU budget (at least every 30 s during lengthy calls).
Atomically maintain resumable state and append-only experiment and
resource logs. Preserve interrupted attempts and artifacts; no
duplicate completed episodes. Status must explain exactly why work
stopped and which results are incomplete.

## 11. Videos, telemetry and deliverables

Write new artifacts to `output/F2_R/`; never overwrite earlier outputs.
Save full measured-execution videos, not cherry-picked reruns:
- all ten final selected-candidate full episodes, including failures;
- at least representative paired baseline, dedicated recovery and
  precision parking episodes (include unsuccessful cases, if any);
- fixed elevated view showing robot, crate, obstacles and target;
  close/chase view for selected recovery and parking cases if feasible.
1280 x 720, 30 fps, H.264 MP4, full chronological simulation execution,
including actual post-stop verification, with manifest linking seed,
candidate, metrics, policy hash and decode/frame-count verification.
A representative video may use a close view, but preserve full run.
Use existing F2 telemetry and video recording infrastructure.

Maintain per-step measured trajectories, contact measurements,
actor-consumed vs requested command, state transitions, recovery
trigger and candidate rejection logs, actual restaging pose/error,
corrective push displacement, original task-frame progress, exact
footprint margin, settled-inside interval, physical disengagement and
terminal safety. Record empirical causes of failed or interrupted runs.

Required outputs:
- `REPORT.md`: short executive summary, stage outcomes, baseline vs
  selected counts, targeted recovery/parking results, failure
  attribution, qualification status, budget, next recommendation.
- `PROGRESS.md`, `EXPERIMENT_LOG.md`, `state.json`,
  `resource_ledger.jsonl`: continuously updated, including stop reason.
- `configs/`: frozen protocol, actual scenario seeds/poses, hashes and
  controller parameters, selection record.
- `results.csv`, `results.json`, per-episode configs/results/telemetry
  under `episodes/`; CPU/physical test results; `plots/` showing
  trajectories, contact and state timelines, parking margin and recovery.
- `videos/` with manifest and verification.
- `best/`: selected implementation/config/source hashes or exact
  references, acceptance status, documented reproduction.
- `README.md`: exact smoke/status/resume/evaluation commands and artifact
  locations. Append a short link to the root README while preserving
  the historical experimental conclusions.

On completion, print concise final human-readable results and exact
paths to report, videos and status/resume command. Stop after F2-R.
If the threshold is met, recommend the next single-crate task with
a change of planned pushing direction. If not, explain whether the
remaining limitation appears to be insufficient command controllability
of exp006, contact geometry, recovery planning, final precision, or
safe disengagement. Distinguish hypotheses from demonstrated causes.
If the locomotion capability is insufficient, propose a small separately
authorized low-speed maneuvering policy experiment; do not train it now.

## 12. Start now

Perform read-only preflight and telemetry diagnosis, freeze protocol,
implement and run tests/smoke, then execute the stage-gated experiment
autonomously within remaining resources. A well-documented negative or
incomplete outcome is preferable to a false success.
