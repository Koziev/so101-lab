# AutoRobot v17 — Round 1.1: Handover Feasibility
**Campaign: V17-SWITCH-R01_1** · **Approved additional GPU budget: 20 minutes (1,200 seconds)**

## 1. Purpose

Continue the existing project at `~/polygon/autorobot_v17`. Do not create another AutoRobot version or restart the implementation. Read `AUTOROBOT_V17_ROUND1_TASK.md`, the existing v17 implementation, and `output/V17_SWITCH_R01/FINAL_REPORT.md`, `REPRODUCIBILITY_AUDIT.md`, frozen protocol, traces and transition events before modifying anything. Reuse the current policy registry, state machine, adapters, camera, environment, tests and logging infrastructure; implement a new protocol and new output directory only.

Round 1 proved all seven frozen actors can coexist on the RTX 5080, with native inference parity and acceptable inference latency. But no primary episode progressed beyond stabilization: 5/9 recovery successes, 0/5 stabilization-to-pose handovers. Posing and walking were never exercised in the main script. In a separate diagnostic, MOVE_FEET worked from a direct stable standing reset, but KEEP_POSE did not achieve the then-required four-paw readiness. These are integration findings, not proof the individual actors are incapable of the requested actions.

**Human-approved protocol amendment:** The stabilization policy is not responsible for obtaining a particular root height, torso orientation within an exact target tolerance, or canonical joint configuration. Its role is to leave the robot safely standing on all four paws, reasonably stationary, so that KEEP_POSE can take control and raise or adjust its torso. A particular height such as 0.1449 m and the previous 0.16 m minimum are NOT requirements for stabilization success or takeover. The accepting policy is responsible for making the transition to the requested standing posture. The following revised causal gate replaces the obsolete height/contact/target-pose gate for this round only. This is an explicitly authorized new experiment, not a retrospective revision of Round 1.

Test three questions independently:
- **A:** Can the existing posing and walking models be switched in a continuous episode starting from normal standing, without any recovery?
- **B:** Can KEEP_POSE raise the robot from the actual output of the learned recovery stabilizer, and subsequently hand over to WALK?
- **C:** If B fails, can KEEP_POSE raise the robot from the output of the original procedural stabilizer? C is a labeled diagnostic comparator, never a hidden rescue.

No training, fine-tuning, optimizer state, new learned policies, planner, browser or sim-to-sim work. The intended main system continues to use learned actors for recovery, stabilization, posing and walking.

## 2. Constraints and starting evidence

The v17 R1 actors, exact paths, SHA-256, ABI, asset and environment settings remain unchanged. The earlier task and verified Round 1 registry are authoritative. Re-verify all hashes, device placement, simulator backend and prior parity results. Use the same `env_isaaclab` installation, 50 Hz control and 0.005 s physics steps (decimation 4), verified RTX 5080 UUID `GPU-66251a8f-65de-f508-e71c-e225a16d7f90` only. No RTX 3090. No installation, system changes or modifications outside v17. Earlier v14/v15/v16 projects and v17 Round 1 artifacts are read-only; snapshot relevant original v17 source/config hashes and preserve original runnable protocol. Make a separate config/entry point or explicit version flag for Round 1.1, avoiding changes to the old protocol's behavior.

New campaign data only under `output/V17_SWITCH_R01_1/`. The new 1,200 s GPU-time cap is explicitly approved; use a separate ledger, not the unused balance of R1. Count all GPU-process wall time, including failed launches, initialization, rendering and preflight. Preload actors once per process where possible, batch independent tests or keep simulator resident safely to minimize repeated startup. Use hard deadline enforcement and clean process-group shutdown. Persist progress every 30 s with active stage/actor, budget, last result and path. Stop without starting new work when the remaining budget cannot accommodate it. No training or additional GPU budget without approval.

R1 evidence to reproduce and explain:
- Frozen learned stabilizer end states: h ~0.1134–0.1136 m, tilt ~11.7–12.0°, all four paws loaded (>7.37 N each), total measured vertical paw force ~86–88% body weight, maximum non-foot contact ~11.8–14.9 N, tiny linear/angular/joint velocities, zero R2 stabilization safety flags. The old gate rejected height below 0.16 m plus non-foot force above 1 N.
- The procedural C15 comparator attained its exact reference posture (~0.1448 m root height, 0.36° tilt, all four paws loaded, essentially all support through paws, zero non-foot contact) on 2/2 recovered development cases, yet also failed the old height gate.
- Prior v15 P4 WALK→KEEP_POSE→WALK qualified 4/4 selected-script cases. DPPC's weak support term can lead to otherwise stationary 2–3-paw stances; v15 flat static pose tests 24/24 but longer holds and return-to-stand not fully qualified. Do not equate scripted success with general reliability.
- R1 failed recoveries: 2 severe-leg/impact, 1 joint-limit, 1 recovery timeout. Preserve those safety and recovery outcomes. The loosened criterion is for the stabilization-to-pose transition ONLY, not recovery success, impact/fall or actuator safety.

## 3. Revised stabilization interface (mandatory)

### 3.1 Functional success, not exact posture matching

Define `STABILIZE_READY_R1_1` on actual measured physics state. Require a continuous 2.0 s dwell (101 observations at 50 Hz including first and last) with:
1. Belly-down, upright-enough body orientation (use existing R3 guard tilt <20°, same projected-gravity convention).
2. **All four paws genuinely load-bearing**, not merely geometric contact. Use the existing measured vertical contact forces and per-paw threshold of 5% of weight (about 7.37 N for the original Go2). Require meaningful net foot support: recommend total vertical foot support >=80% of body weight or the existing verified R1 support-fraction gate if it has equally appropriate semantics. Freeze the value before running the trials; document mass, sensor definitions and units. Do not force identical forces.
3. Low body linear speed (<0.10 m/s), angular speed (<0.50 rad/s), measured joint speed within the existing R1 stationary-readiness bound and no ongoing coordinated drift. Retain the verified source quietness/limit predicates. Measured velocity, not policy output or animation, determines readiness.
4. All required measurements finite, original R2 severe contact, impact, limit, torque-saturation, arena and other safety latches clean, no ongoing fall, no dangerous penetration. Keep source safety predicates and contact handling, including correct intentional recovery contacts, unchanged.

**Remove the root-height lower/upper target band as a takeover eligibility check and remove any C15 target error/joint-pose completion check from the functional readiness decision.** Retain genuine ground penetration, numerical, geometric and out-of-arena safety bounds, which are distinct from a standing-height requirement. Record measured root height, torso reference-point heights, tilt, limb state, paw support, drift and original strict/enhanced C15 metrics as diagnostics only. C15 success and functional stabilization success must be reported independently; it is fully acceptable to have functional success and C15 failure.

A small additional non-foot contact on a knee/leg in a safe settled crouch must not automatically block transition solely because it exceeds the previous arbitrary 1 N limit. The earlier R3 phase admitted these safely. With four positively loaded paws and adequate overall support, allow nonhazardous additional support in this simulation-only experiment, while retaining the actual severe contact/impact/penetration limits. Distinguish true four-paw support, benign auxiliary knee/leg contact and unsafe body-supported poses; log body names, peak force and net support. Do not declare a pose with unloaded paws or torso bearing nearly all weight ready. If the measured original R2 safety predicates reject a contact, fail normally rather than overriding the latch. This amendment does not certify such contacts for real hardware.

The readiness gate does not require the pose to be within the historical DPPC training reset distribution. Record whether it is inside that distribution, but deliberately test the out-of-distribution handover. Verify the heights refer to the correct physical points and reference plane: root origin, root COM, all-link COM, and DPPC front/rear torso height are not interchangeable. Log all relevant quantities. Do not translate a root threshold into a different reference-point threshold, nor rescale or clamp the true measured input to look like an in-distribution state. Retain native observation transforms and source-defined command bounds.

### 3.2 Event-driven switch

Recovery→stabilize: exact original R3 recovery detector, classification and native history; max recovery 40 simulated s. At first valid event capture actual whole-body COM anchor and enter the R3 learned stabilizer as before. No arbitrary delay. Max stabilization 10 simulated s. After first continuous readiness event, switch to KEEP_POSE(STAND) at the next control tick, preserving state and actual actuator target continuity. No teleport, joint resets, hidden PD stance motion, actor blending, injected velocity or action smoothing beyond verified native limits. No change to R3 stabilization reward, target, weights, anchor features, 137-D observation or inference adapter. Do not restart a readiness timer arbitrarily; do not make a late handoff at timeout if the readiness event never occurred.

Successful stabilization ≠ successful standing transition. Record each separately:
- Functional readiness evidence and time.
- Actual KEEP_POSE invocation and accepted command.
- First-tick previous-action codec/data, observation, target continuity and contact changes.
- Whether KEEP_POSE attains its native STAND target within the existing valid command domain, with native pose and safety tolerances and sustained readiness for walking.
- WALK takeover and measured locomotion, where reached.

For a pose-to-walk handover keep the actual source safe launch conditions and previous R1 gate for the strict main chain, including four-paw support. If those criteria prevent switching, report why. In Test A additionally reproduce the original v15 P4 source handover and compare source criteria and measured support to those of v17; an explicitly labeled source-contract diagnostic may exercise P4's original guard when it is safe, even if the R1 four-paw readiness did not pass. This does not constitute a strict full-chain success and must not silently change the main guard. Do not change the actor weights or manufacture a ready state.

## 4. Test matrix and priority

Plan GPU time approximately: 100 s incremental preflight; 400 s A (including one video if feasible); 300 s B; 200 s C; 200 s extra continuous recording/diagnostics/reserve. This is a soft allocation within the hard 1,200 s cap, not five independent budgets. Report actual consumption. Use CPU for audits and unit tests where practical; prioritize real closed-loop testing over repeated redundant preflights. Keep full prior parity checks for any modified interfaces; no need to re-run unchanged heavyweight preflight repeatedly once verified.

### Test A — Upright-start integration (highest priority)

Use the canonical physically settled normal standing initialization from native walking/posing evaluation. This is a reset permitted only at the start of this independent experiment, not a recovery substitute in B or C.

1. First run the requested no-recovery script: KEEP_POSE sit→stand→sniff→look-up→ready, then WALK forward/curves CW and CCW/backward/strafe R and L/360° CW and CCW/front and rear pivots, then KEEP_POSE sit→low/lying. Reuse R1 arena, camera, commands and accurate completion/error metrics, but calibrate supported speeds, durations and guards on a tiny development panel now that planar movement can actually be exercised. Keep all phases visible. Preserve native source targets; distinguish a trained low crouch from literal lying if applicable.
2. Run an independent walking-first diagnostic from a normal standing initial state: execute all native DPVC commands continuously, then switch to KEEP_POSE (include requested pose sequence) and attempt return to WALK. This is necessary even if the first script gets stuck at posing→walking. It demonstrates available repertoire and helps distinguish walking capability from a faulty READY gate. A strict no-recovery script failure is still a failure. The separate walking-first sequence is not an end-to-end recovery demonstration. If one command fails, record its failure; when physically safe, a separate repertoire diagnostic may exercise subsequent commands in the same episode, but the episode remains failed and every command outcome is logged. Do not stop all investigation merely because a single action fails its accuracy criterion.
3. If pose→walk is blocked, reproduce the original v15 P4 success recipe, inspect actual source start-state, command, support definition, previous-action encoding and transition conditions. Record matched source vs v17 observations/actions/contact/pose readiness; explicitly identify any incompatibility. If feasible, attempt its exact source-contract handover in a labeled separate continuous diagnostic, with all original safety limits preserved.
4. Target 3 test seeds, proposed 172001–172003, plus optionally one short dev seed 172000 for setup/speed checks. Predeclare recording seed 172001, choose one continuous movement demonstration with a useful full sequence when attainable; retain failed mandatory clip and label any additional success-selected clip as such. Avoid unnecessary renders. If budget limits, log all omitted trials. Do not claim two diagnostic clips are one continuous episode.

### Test B — Actual learned stabilizer → posing (highest priority after A)

Use the exact R1 recorded case configurations, initialization, seeds and source friction where available. Prior successful recovery cases make a paired regression panel appropriate:
- back_171003
- side_left_171011
- side_right_171022

These are deliberately chosen from known R1 recovery successes to isolate the downstream handover, not fresh or unbiased holdout cases. No checkpoint reselection. Replay initial recovery, actual R3 learned stabilization, revised four-paw readiness, KEEP_POSE(STAND), then WALK forward ~1–2 m if ready. Let DPPC raise the body; do not require the stabilizer to raise it first. Allow short source-compatible DPPC response time, 10 s maximum standing attempt or tighter native deadline if needed, and retain safety.

For at least one successful B handover, if time remains, execute the entire R1 movement sequence instead of just a straight walking segment, including sit/lying at end. A successful abbreviated chain demonstrates a transition, not the entire repertoire. Prefer a predeclared side-left replay for the video; if failed, retain it. If the fresh physical replay does not reproduce prior recovery, keep the failure and optionally perform an isolated snapshot diagnostic from saved actual physically reached stabilizer state. Restore complete physics and adapter state/history/last action/anchor if possible; label snapshot-resumed rollout explicitly as a handover diagnostic, not continuous recovery. A newly fabricated stable starting state is only useful as a separate test, never a B substitute. No repeated retries until a success is found. If fewer than three B cases reach stabilization, report counts and conditional denominators.

Optional if budget allows: one fresh case per origin (172101, 172111, 172121) on the same short chain. Distinguish fresh panel vs paired regression results, and keep all seeds in the manifest.

### Test C — Original procedural stabilization comparator

Reuse unchanged original v16 direct C15 controller only in separate labeled `DIRECT COMPARATOR / NOT ALL-LEARNED` trials, preferably the same three R1 initial conditions as B. Exact recovery actor, detector, scene and physics as B. Apply the same amended functional readiness and subsequent KEEP_POSE(STAND) and WALK tests; report original strict C15 metrics, even if switch is earlier than the original 500 ticks. Optionally keep the original C15 horizon in a separately labeled diagnostic to obtain the target equilibrium, not in place of the matched event-driven comparison. Never feed C outcomes into main B as fallback. Record one comparison video if budget remains; if B succeeds, C can be shorter but remains useful for isolating effects of initial configuration.

Potential interpretations:
- B succeeds without C15: strict target matching was unnecessary for this task.
- B fails while C passes: the learned stabilizer's terminal state may be poorly matched to DPPC; compare contacts, orientation, joint state and observation history, not just height.
- B and C both fail after actual DPPC activation: the frozen posing actor may be unable to stand from these low states; verify adapter parity, native controlled height references and source contract before attributing to policy.
- Neither reaches the revised readiness gate: inspect four-paw forces, dwell, motion and genuine safety predicates; cannot claim DPPC incapable without invoking it.
- A fails independently: diagnose each skill interface and readiness criterion before pursuing a browser port.

## 5. Metrics, artifacts and deliverables

Use `output/V17_SWITCH_R01_1/` only. Reuse versioned case config, trace recorder and video engine. Freeze revised protocol, case manifest, source references, numeric support/velocity/timing bounds, seeds, and command tolerances before evaluation; record hash. Do not retrospectively modify the old R1 results or pretend amended guards were original. Document all debug runs, bugs and amendments if needed, and separate development/diagnostic/regression/fresh test data. Report missing stages and stop reason. Use no paid APIs or network requests.

Record per case:
- Recovery result and duration; complete actual phase sequence, start/end physics ticks.
- Revised functional stabilizer readiness, 4-foot forces and total support, additional nonfoot contact details, pose/height/velocity/tilt/drift, original C15 and prior R1 gate counterfactual on the same measured states. Counterfactual checks must never control this new handover.
- Whether incoming actor actually ran, time and result of standing, readiness criteria, any unsafe contact/fall/timeout, measured motion, skill and gate outcomes with conditional denominators.
- Actual 50 Hz action/observation state and continuity around transitions, actor identity/hashes, inference timing. Retain uncut traces and videos; no synthetic motion video.

Mandatory output files: `FINAL_REPORT.md`, `PROGRESS.md`, `EXPERIMENT_LOG.md`, `state.json`, `resource_ledger.jsonl`, `REPRODUCIBILITY_AUDIT.md`, `COMPONENT_PROVENANCE.md`, `protocol_frozen.json` + SHA-256, `case_manifest.json`, per-case JSON/CSV and transition events under appropriate subdirectories, raw traces, verification of recorded videos, exact commands for reproducing actual code. Add unit tests for the revised gate: 4 paws + safe steady low state passes without target-height criterion; 3 paws fails; false contact/unloaded paw fails; tilt/velocity/safety/nonfinite/penetration failures fail; dwell reset works; no hidden switch at timeout; original C15/old gate diagnostics remain independent. Check original R1 artifacts and checkpoint hashes at close. README/reproduction commands must distinguish the two protocols.

Videos (prioritize A and B; record at least one of each if feasible):
- `videos/A_upright_sequence.mp4`: continuous upright-start sequence, even if partial/fails.
- `videos/A_walking_first_diagnostic.mp4`: useful alternative if A primary blocked.
- `videos/B_learned_recovery_to_stand.mp4`: actual recovered initial case, learned stabilizer and DPPC transition, then walking if reached, or actual failure.
- `videos/C_direct_comparator.mp4`: separately labeled comparison if time permits.
- Optional `videos/B_full_sequence.mp4` if actual continuous learned full chain is achieved.

Use original rear-quarter 50-step circular mean tracking camera, pattern floor, 30 fps target and truthful uncut timing, no invisible resets or omitted stages. Verify frame count/duration/playability, metadata and trace/seed correspondence. Preserve failed clips and report any unavailable due to budget.

**End result:** a concise diagnosis of which transitions are viable and which need correction, together with actual live simulated evidence, not just an assertion that a gate passed. No training in this round; do not begin MuJoCo/browser work automatically. Stop reason should distinguish time exhaustion, infrastructure, completed tests, blocked transitions, and numerical/safety failures. No active GPU work remains on exit.
