# AutoRobot v6 — F1.1: Active Crate Stabilization

## 1. Objective
Develop and experimentally validate a procedural, closed-loop crate manipulation controller using the existing frozen Go2 locomotion policy. Push a single crate approximately 3 m along the prescribed straight line and, if possible, park it in the existing target cell. Prioritize reliable directional control over speed.

F1 established physical pushing (20/20 replication episodes), but controlled pushing and parking both failed in all 20 replication episodes. The human reviewer observed that off-center contact causes the crate to veer away. Treat this as a hypothesis to test with telemetry, not as proof that all failures have one cause.

## 2. Workspace and immutable components
Work in `~/polygon/autorobot_v6`. Inspect README.md, COMPONENT_PROVENANCE.md, EXPERIMENT_LOG.md, configs/f1_protocol*.json, src/autorobot_v6/f1_control.py, f1_runner.py, f1_telemetry.py and output/F1/REPORT.md before implementation. Preserve all F1 artifacts and protocols. Put new code in separate F1.1 modules, new configuration files and results under `output/F1_1/`.

Use `imported/exp006/policy.pt`, SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`. Preserve 48-dimensional observations, 12-dimensional actions, observation ordering, action scaling, actuators, physics and robot geometry. No retraining, fine-tuning, direct joint overrides, artificial forces, crate pose edits during episodes, constraints attaching robot to crate, or simulator shortcuts. All robot motion must be produced through the frozen policy's velocity-command interface. Simulator ground truth is allowed for the high-level controller; this is not a vision-based deployment experiment.

Use existing env_isaaclab, Isaac Lab/Newton MJWarp and RTX 5080 selected by physical UUID. Do not use RTX 3090. No installations, upgrades or system changes; ask the human if additional software is essential. Preserve inherited proxy and API environment variables, never log secrets. No additional Visual Critic calls. No writes to previous experiment workspaces.

## 3. Experimental setup
Reuse the F1 arena, grid, target cell, crate footprint and initial nominal geometry. Primary crate: mass 2 kg, height 0.6 m, effective friction coefficient 0.6; preserve F1 material implementation. Target displacement 3 m along +X. Maximum episode duration 60 s. Preserve exact F1 Level A/B/C definitions, including corridor, target and safety thresholds; change only the time allowance in the extended protocol. Report outcomes at both 20 s and 60 s. Do not relax success thresholds retrospectively.

Use a common set of development seeds (e.g. 20–29) and a separate frozen final set of ten new seeds (e.g. 100–109), verifying no overlap with prior runs. Reuse F1 perturbation distributions and document exact sampled initial states. Freeze final seeds, metrics, controller selection rule and protocol before tuning. Do not inspect final outcomes until candidate selection is frozen. If final evaluation fails, report failure; do not tune on final seeds.

## 4. Diagnostics and capability checks
Before designing a controller, reproduce the best revised F1 feedback controller and inspect existing F1 telemetry. Measure whether initial contact offset, crate yaw rate, lateral velocity, contact loss and gait phase explain directional errors. Run short free-space command probes for forward, reverse, turning, lateral motion and zero-command settling. Do not assume reverse or lateral commands are reliable: exp006 was trained primarily for forward locomotion. Use turning and forward repositioning if necessary. Record tracking and stability; bound all commands to empirically safe ranges.

Record synchronized robot/crate poses, linear and angular velocities, commands, controller state, contact flags/forces, foot contacts and work. If the backend exposes contact points and force vectors, compute resultant contact wrench about crate COM and signed effective lateral offset. Inspect API/source and validate coordinate/sign conventions. Do not invent contact points from net force alone. If unavailable, explicitly report this and use pose-based contact geometry proxies. Keep actual measurements separate from estimates.

## 5. Controllers to compare
A: unchanged best revised F1 feedback controller, with only episode horizon extended. Evaluate on common development and final scenarios as a reference.

B: adaptive contact-point controller. Determine a reachable pushing face and desired force direction from crate pose, target line and target position. Compute desired contact offset to oppose yaw and yaw rate, with bounded correction for lateral error. Use signed torque relation tau_z = (r x F)_z; verify the sign experimentally with small mirrored offset trials. Align the robot before applying force; reduce approach speed near contact; monitor contact and crate motion continuously. Account for the fact that body alignment does not guarantee centered contact because front limbs move. Avoid uncontrolled corner impacts. If contact is lost or errors grow, disengage and re-stage. Use filtered measurements, hysteresis and bounded command changes.

C: incremental pushing controller. Implement a state machine such as APPROACH -> ALIGN -> SHORT_PUSH -> SETTLE_AND_MEASURE -> REPOSITION -> PUSH, with STOP/PARK and FAIL states. Use short controlled pushes, assess crate translation and rotation after each, and choose a new contact point to correct the errors. A corrective push may intentionally generate torque. Reposition only via feasible locomotion commands, collision-aware paths and sufficient clearance. Prevent repeated ineffective pushes, oscillatory state transitions and indefinite retries. Do not assume zero command immediately stops the robot or crate; implement a safe disengagement/settling strategy and verify parking using the original criteria.

The agent may refine these designs or combine B/C using development evidence. Keep changes attributable and compare B and C separately where feasible. MPC is optional only if simple methods fail and sufficient budget remains; do not introduce a large new dependency or a learned dynamics model. Document all decisions and rejected hypotheses.

## 6. Evaluation and selection
Run a small controlled contact-offset experiment with symmetric positive/negative offsets and centered contact, repeated where feasible. Measure yaw impulse/rate and lateral displacement. This is diagnostic, not final evaluation.

Evaluate A, B and C on common development scenarios. Select a single candidate lexicographically: safety first (no falls, wall contacts, crate tipping/climbing), then Level B success rate, Level C success rate, maximum lateral deviation, final target error, and time/work. Preserve individual metrics; do not hide failures behind averages. Freeze the selected controller and its configuration/hash before final evaluation. Run A and selected candidate on the same ten final scenarios, with identical initial conditions and physics. Report paired outcomes and 20 s versus 60 s metrics separately.

Primary success: at least 9/10 final episodes meet the original Level B criteria within 60 s, with no safety violations in any final candidate episode. Original maximum lateral deviation is 0.25 m. Level C parking is a separate secondary objective; report its success rate without claiming parking is solved if it fails. Do not count near misses as successes. Report binomial uncertainty and acknowledge that ten episodes are a feasibility test, not proof of broad robustness.

Report per-episode forward displacement, maximum absolute lateral deviation, final lateral/target error, yaw excursion, contact duration/losses, recovery count, time to target, settling duration, work, safety and all original Level A/B/C metrics. Add controller-state timelines and XY trajectories with corridor and target overlays. Compare initial offset and resultant wrench where available. Distinguish improved performance due to controller from improvement due to longer horizon.

## 7. Videos
Record a common predeclared development scenario for each controller A/B/C and all ten final candidate episodes, including failures. Record at least one matched final baseline video. Use existing chase view plus fixed elevated/overhead view where feasible, synchronized from the same execution. Show grid, crate and target. Record the full episode including settling; preserve chronological frames, 1280x720, 30 FPS, H.264 MP4. Verify decoding, duration/frame count and provenance. Do not replay a different execution to represent the measured episode. Save video manifest and outcome labels; keep unedited originals.

## 8. Resource budget and autonomous operation
Additional cumulative GPU budget: 1 hour, including diagnostics, development, final evaluation and video simulation/rendering. Account conservatively for GPU-active process wall time; do not count concurrent work twice as available budget. Reserve at least 20 minutes for final evaluation and reporting-related simulation; adjust development scope to measured throughput. Do not start a run whose conservative estimate exceeds remaining budget. If full evaluation is infeasible, report incomplete evidence, not success. No training. Use bounded searches rather than indefinite tuning.

Maintain atomic resumable state and append-only experiment log. On restart verify hashes, completed episodes and budget; do not repeat completed runs unnecessarily. Provide regular console updates with controller, seed, episode result, elapsed time and remaining budget. Log failures, decisions, quantitative and qualitative assessments. Preserve incomplete runs separately. Stop for human review when complete, blocked or budget exhausted.

## 9. Deliverables
Under `output/F1_1/` produce:
- REPORT.md: executive summary, diagnosis, algorithms and equations, capability checks, development comparisons, frozen selection, final paired evaluation, safety, parking, limitations, recommendation.
- PROGRESS.md, EXPERIMENT_LOG.md, state.json, resource_ledger.jsonl.
- configs/ with frozen protocols, seeds, controller parameters and hashes.
- results.csv and results.json; per-episode telemetry, configs and outcome JSON.
- plots/ with crate/robot trajectories, yaw, lateral error, contact forces and state transitions.
- videos/ with manifest and verification results.
- best/ with selected controller source/config or explicit references and hashes, reproducible launch command, and acceptance status (do not label a failed controller as qualified).

Update root README with F1.1 reproduction commands and links, without replacing historical F1 conclusions. Provide a concise final human-readable summary including best controller, success rates, remaining failure modes, GPU consumption and video paths.

## 10. Stop condition
Do not proceed to F2, navigation-policy development, multi-crate Sokoban, SFT generation or RL training. Await human review of F1.1. A negative result is acceptable if scientifically documented. If no procedural controller succeeds, explain whether the bottleneck appears to be contact observability, command controllability, impact dynamics, repositioning or stopping, and propose the smallest next experiment.
