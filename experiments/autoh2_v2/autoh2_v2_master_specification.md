# AutoH2 v2 — supervised procedural locomotion research

## 1. Research objective and scope

Use OpenCode and its configured LLM to develop an original, feedback-driven procedural walking controller for Unitree H2 in PyBullet. The first H2 experiment failed: the human observer reports a half-step followed by a fall in each of three videos. This observation is not a verified root-cause diagnosis. Preserve that experiment as a negative baseline. The hypothesis is that staged validation, numerical diagnostics, visual review and automatic parameter search can improve agent-generated control without neural policy training.

The LLM is a researcher/developer, not the real-time controller. No RL, pretrained policy, motion replay or runtime LLM control in v2. Numerical optimization of explicit procedural parameters is allowed. GPU training is reserved for a separate experiment.

Read this master protocol and `autoh2_v2_stage1_task.md`. **Only milestones M0–M2 are authorized initially.** Later milestones are a roadmap, not permission to execute them. Stop for human review after M2 passes or a budget/blocker is reached.

## 2. Workspace and baseline

Work in `experiments/autoh2_v2/` (or the current directory if it is that workspace). Read the previous `../autoh2/` implementation, configs, logs, telemetry and videos if available; do not modify them. Record unavailable artifacts explicitly. Preserve `visualize_unitree_URDF.py` unchanged. The starter loads `h2_description/H2.urdf` from `/home/inkoziev/github/unitree_ros/robots`, at base z=1.00 m, with gravity -9.81 m/s² and an ordinary PyBullet plane. Its GUI loop is not a controller or an explicit physics clock.

Official model: https://github.com/unitreerobotics/unitree_ros/tree/master/robots/h2_description . Use H2.urdf, not H2-A, H2_loop or a simplified robot. Record local file SHA256 and upstream revision if available. Use DIRECT mode, fixed timestep initially 1/240 s, explicit stepSimulation, no real-time stepping. GUI optional. Ask before installing packages or changing system software. No writes outside workspace except user-approved operations. No GPU requirement.

## 3. Physical and information boundaries

- Free-floating base; only actual URDF actuators and natural ground contacts may generate motion. Legs, waist and arms permitted with documented limits. No external force/torque, hidden supports, constraints, tethers, moving ground, base stabilization or teleportation.
- Reset joint/base state only at documented initialization before settling. No resets during settling or measured trials. No modification of model masses, inertias, geometry, joint limits, friction, gravity, collision filters or contact parameters to facilitate nominal success. Freeze numerical solver settings before validation. Any repaired-model study requires separate human approval and cannot count toward nominal results.
- Use bounded torque PD or finite-effort physical motor commands. Disable default motors for explicit torque control. Verify effort, position and velocity limits against actual loaded joints and credible source data; unresolved limits block compliant validation. Monitor measured speeds and actual joint positions, commanded effort and saturation; distinguish commanded torque from measured motor effort. No arbitrary tolerance inflation.
- Only identified foot collision links may support the robot. Any other ground contact during a measured trial fails it. Log self-collisions and investigate unintended ones. No sliding-only gait.
- Policy inputs: joint encoders, IMU-like attitude/angular velocity, foot contact/force and documented state estimation. Idealized ground-truth COM/base feedback is permitted only as an explicitly labeled estimator substitute, with hardware equivalent and separate disclosure; never use future state. Evaluator ground truth must not silently enter policy.

## 4. Architecture and trusted evaluation

Separate model loading, controller, gait/state machine, diagnostics, evaluation, optimizer and supervisor. Suggested layout:

```
controller/             # agent-editable policy and parameters
trusted/                # model loader, physics loop, metric definitions, evaluator
scripts/                # diagnostic tools and supervisor
config/                 # named configurations and immutable acceptance protocol
artifacts/model_audit.json
artifacts/baseline/
artifacts/trials/<trial_id>/
artifacts/checkpoints/
artifacts/state.json
artifacts/experiment_log.jsonl
README.md
```

During bootstrap the agent may implement evaluator and tests, but it cannot certify its own trust boundary. Before tuning, save evaluator/model/config hashes and ask human to approve/freeze the evaluator (a separate read-only checkout or OS permissions preferred). Until approval, smoke tests are provisional. Supervisor must check hashes before and after each trial and reject changes; hashes alone do not sandbox a malicious controller. Controller should receive observations and return bounded commands, not own the physics client or evaluator. Where practical isolate it in a separate process. Never claim tamper-proof evaluation without actual isolation. Test evaluator on known failures (synthetic telemetry fixtures, stationary no-progress, non-foot contact, limit violation, missing data, interrupted trial); do not introduce forbidden forces into nominal runs. Changes to trusted code require review and a new protocol version, not retroactive scoring.

## 5. Milestone gates

All gates require fresh nominal simulations, same frozen config for three validation trials, complete records, zero falls/non-foot contacts/actuator violations and unchanged physics. Define standing height H0 from verified neutral geometry before tuning; fall = non-foot ground contact, roll/pitch >45° or pelvis height <0.70 H0 sustained 0.20 s; stricter stage attitude thresholds below apply independently. Log every physics step. All thresholds are proposed experimental definitions, not manufacturer specifications. Freeze definitions before search. Time excludes documented settling (default 2 s). No cherry-picking. A failed trial cannot be replaced in a validation batch.

| Gate | Required demonstration |
|---|---|
| M0 audit | Asset and actuator audit complete; credible geometry/limits, foot mapping, initial pose, reproducible load; evaluator tests and freeze approved |
| M1 stand | 30 s unsupported two-foot stand; roll/pitch <=10°, pelvis height >=0.85 H0, horizontal pelvis drift <=0.10 m; both feet loaded for >=95% of interval; no sustained foot slip >0.03 m |
| M2 transfer | 3 complete left/right load-transfer cycles within 30 s; each target foot carries >=85% of total measured vertical foot load for >=0.5 s, other foot remains in contact (no intentional swing); return to balanced double support after each cycle; roll/pitch <=15°, height >=0.85 H0, foot drift <=0.03 m |
| M3 single support | Each leg supports independently for >=2 s with other foot clearance >=0.03 m, controlled lift and touchdown, no fall; three fresh trials each side |
| M4 stepping in place | 20 alternating verified swing/touchdown events, >=0.03 m clearance, no fall; net horizontal drift <=0.30 m |
| M5 short walk | 10 s, >=0.5 m forward, >=4 alternating steps, lateral <=0.30 m, heading <=20°, roll/pitch <=30° |
| M6 full walk | 30 s, >=1.5 m net forward, >=0.10 m each 5 s window, lateral <=0.50 m, heading <=20°, roll/pitch <=30°, alternating genuine steps, three passing trials |
| M7 robustness | Separate optional fixed-policy evaluation with small initial perturbations and approved model/contact variants; report all outcomes, not a substitute for M6 |

For M1/M2 define loaded contact using summed normal force >1% of loaded robot weight per foot, and M2 unloaded foot contact using >0.1% of weight; require total normal force >=50% of weight during transfer holds. Balanced return: each foot carries 35–65% of total load for >=0.5 s. Measure stance foot drift using fixed foot-frame reference point relative to initial position; distinguish intended swing from stance slip later. M2 requires actual measured load transfer, not merely commanded hip displacement. Define step events with debounced contact and clearance, not contact jitter. For dynamic gait later, a human-approved alternative to M3/M4 may be proposed before execution; do not silently waive gates.

## 6. Diagnostics and visual evidence

For every tuning trial save config/hash, seed, controller version, stage, simulated duration, status, first failure and compact diagnostic JSON. Retain per-step telemetry for every trial (compressed if necessary); record video for baseline reproduction, each new best, representative failure per hypothesis and all gate validation trials. No video for every optimizer candidate required. All videos must correspond to exact trial IDs, chronological frames from actual physics, fixed 30 FPS simulation-time cadence, H.264 MP4 if available, full body and ground reference. Record front and side views or synchronized contact sheets. Preserve falls; if early termination, label actual duration, do not pad as success.

Telemetry: time/phase, pelvis pose/velocity, IMU-like attitude, named joint target/actual/velocity/torque/limits, per-foot pose/velocity/clearance/contact points/normal forces, non-foot contacts, full-body mass-weighted COM and velocity (using world inertial COM positions), support polygon from actual loaded contact points, signed COM margin, center of pressure (normal-force weighted contacts), stance slip, and failure flags. Compute LIPM capture point x+v/sqrt(g/h) only with valid positive COM height; label approximation. Do not equate CoP with general dynamic ZMP without assumptions. COM outside support is a diagnostic, not automatically a dynamic walking failure. Handle no-contact and degenerate polygons explicitly. Record units, coordinate conventions and validity flags.

Generate plots for COM/CoP/support, roll/pitch, foot load/clearance, joint tracking and torque saturation. Produce event-aligned front/side contact sheets with timestamps at initial state, weight transfer, unloading, lift/touchdown if applicable, first instability, first contact/fall and final state. Include frames just before first instability. Use fixed cameras for displacement evidence. Extract from same run or capture synchronously; do not replay a different trajectory. Verify frame count/order and duration.

Each manual research iteration must review numerical diagnostics and available visual evidence before proposing the next hypothesis. If configured LLM cannot see images, test capability, record limitation and use numerical diagnostics; request human or approved multimodal reviewer for milestone sheets. Never claim to have watched a video when only telemetry was read. Do not send images to another endpoint without approval. Visual review record must name trial, timestamps, observed facts, hypothesis and uncertainty.

## 7. Research loop and optimization

For each iteration: select earliest failing gate; state one falsifiable hypothesis; identify first deviation from desired behavior; propose a bounded change and expected measurement; run smoke test; compare against incumbent on identical conditions; log outcome and next decision. Preserve best checkpoint and failed configs. Do not repeatedly tweak unrelated gains without evidence. After three iterations without meaningful improvement, revisit architecture or request review. Use stable standing, COM-based lateral transfer, whole-body/leg IK with foot pose constraints, ankle/hip feedback and contact-aware phase transitions first. LIPM/ZMP/capture-point planning is encouraged for later gait; no mandated algorithm. Verify coordinate signs and IK residuals with tests. Separate desired foot trajectories from actual contacts.

Use automatic parameter optimization after a physically meaningful controller exists. CMA-ES preferred if installed; otherwise implement bounded CEM/random search or ask before installing. Search only declared controller parameters (e.g. posture, lateral shift, timing, gains), never physics, initial evaluation state or thresholds. Begin with 4–12 parameters, bounded ranges justified by geometry and limits. Use short stage-specific screening, then full gate validation. Lexicographic ranking: integrity/limit violations and falls first, survival second, milestone progress third, tracking/slip/energy penalties last; never let distance offset a fall. Save objective components, search seed, candidate parameters and outcomes. Separate tuning seeds from held-out perturbations; deterministic nominal repetitions test repeatability, not generalization. Parallel DIRECT workers only after profiling, default max 4. No automatic dependency installs.

## 8. Continuation supervisor and budgets

Implement a restartable local supervisor/state manager; do not assume OpenCode CLI syntax or provider API. Inspect installed CLI/help and document actual invocation. Initial mode is manual or dry-run; autonomous relaunch requires human approval of command and budget. Persist atomic state.json with protocol hash, gate, incumbent checkpoint/hash, trial counter, hypothesis history, remaining budget, last exit, pending review and status. Status enum: BOOTSTRAP, AWAITING_EVALUATOR_APPROVAL, RUNNING, MILESTONE_PASSED, AWAITING_HUMAN_REVIEW, BLOCKED, BUDGET_EXHAUSTED, FAILED. Session exit alone is not success. Supervisor reads evaluator results, not agent prose; reject missing/invalid results and preserve logs. On restart resume earliest incomplete gate, provide concise evidence summary and best config; avoid replaying completed work. Limit retries for crashes/no progress; never relaunch after review/budget stop. No background daemon or unattended spending without approval.

Proposed initial Stage 1 caps: 4 hours wall time, 200 simulation trials including search candidates, 4 workers, 12 manual research iterations, 3 agent sessions. Stop at first cap; report actual usage. Record tokens/cost if exposed by harness; if unavailable mark unknown, do not estimate as fact. Human must approve any automatic relaunch or increased budget. No RL/GPU training. A successful M2 is a stage success only, not walking success.

## 9. Required outputs

README with exact tested commands, dependency list, architecture, sensor assumptions, model audit, evaluator tests and freeze status. Trial manifests and metrics with explicit pass/fail per criterion, telemetry, videos and diagnostic plots/sheets; immutable checkpoint per passing gate; experiment log with hypotheses and comparisons; supervisor state and resume instructions. Final stage report gives every validation trial, best intermediate result, failure diagnosis with evidence, resource use, remaining blockers and recommended next gate. Preserve original experiment. No physical deployment or claims of hardware safety.
