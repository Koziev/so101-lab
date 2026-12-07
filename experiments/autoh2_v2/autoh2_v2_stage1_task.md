# OpenCode assignment — AutoH2 v2, Stage 1 (M0–M2 only)

Read `autoh2_v2_master_specification.md` in full. It is the controlling protocol. Work in `experiments/autoh2_v2/`; preserve `../autoh2/` and Go2 artifacts. Use configured LLM, record exact model ID if available. This assignment ends at controlled lateral weight transfer, not walking. Do not implement or tune a full gait, train RL or proceed to single-leg balance without subsequent authorization.

## A. Bootstrap and diagnose previous failure

Inspect original starter, H2 URDF, and prior H2 code/results/telemetry/videos if available. Record what was actually inspected. The human observed one half-step then tipping/falling in all three clips; do not assume cause. If prior code is runnable, reproduce one baseline trial in a separate output directory without modifying it; otherwise document blocker. Extract first-instability evidence and distinguish facts from hypotheses. Check whether prior controller transferred weight, whether feet slipped, whether joint tracking or saturation failed, and whether mass/inertial or coordinate issues exist. Do not spend the whole budget reproducing the old failure.

## B. M0: model audit and evaluation infrastructure

Audit actual loaded H2.urdf: source/revision/hash, explicit vs loaded mass, missing inertials/default masses, mesh paths, joint maps (12 leg joints plus actual waist/arms/head), axes/signs/limits, foot collision links, neutral geometry, base frame, COM and contact sanity. Identify credible actuator bounds. Preserve physics; if model cannot be interpreted, stop with evidence. Build fixed-step DIRECT runner, bounded actuator interface, telemetry, event detection, diagnostics, video recorder and stage evaluator. Implement evaluator tests described in master. Define H0, contact/height thresholds and numerical tolerances before tuning. Freeze protocol and evaluator hashes. **Stop and request human approval of the evaluator/model audit before controller tuning.** Provide exact command to resume. Provisional smoke tests for infrastructure only are allowed before approval.

## C. M1: unsupported standing

After approval, implement a physically plausible neutral pose and bounded feedback controller. Use actual foot geometry and mass distribution; no external stabilization. Start 2–5 s smoke tests, inspect joint tracking, COM/CoP, foot loads and attitude, then 10 s and 30 s. Use the M1 criteria in master. Freeze best config and run three fresh 30 s validations. Record each with telemetry, plots and video. Do not advance if any fails; resume tuning within budget. Save passing checkpoint separately.

## D. M2: lateral load transfer

Start from M1 checkpoint. Keep both feet planted; no intentional swing. Implement smooth left/right COM/pelvis transfer and return to balanced stance. Use constrained IK or equivalent feedback, verify sign and reachability, monitor actual normal forces and foot slip. Start small shifts, then progressively increase load ratio and hold time. The measured gate is three full left/right cycles in 30 s, each side >=85% total foot load for >=0.5 s, opposite foot retains contact, balanced return, and all master limits. Do not fake transfer by lifting the other foot or changing physics. Use automatic bounded parameter search if manual iterations stall; objective must prioritize integrity and stability. Freeze and validate three fresh runs. Save checkpoint and stop for review even if time remains.

## E. Mandatory iteration record

For every manual iteration record: trial ID, gate, parent checkpoint, hypothesis, evidence (numeric values and timestamps; image observations only if actually inspected), change, predicted effect, actual outcome, decision. Compare with incumbent. Generate front/side event sheets and plots for representative failures and validation trials. For optimizer batches save all candidate configs and metrics; summarize best/worst and review evidence before changing search ranges. Do not declare success from code completion, visual impression or partial steps.

## F. Budget and continuation

Use master caps (4 h wall time, 200 trials, 4 workers, 12 manual iterations, 3 sessions); stop at first cap. Track cumulative use across restarts. Implement restartable state manager and dry-run supervisor; do not automatically launch new paid sessions until human approves invocation and budget. On context exhaustion save state and concise handoff. If dependencies missing ask user before installing. If blocked or cap reached preserve best checkpoint, diagnostics and exact resume command. No silent threshold changes.

## G. Report to human

Return a concise stage report: audit findings, prior failure evidence, evaluator approval/hash, M1/M2 status and all validation metrics, video and contact-sheet paths, best config, hypotheses tested, CPU time/trials/tokens/cost if available, remaining blockers and next recommendation. Include exact tested CLI commands for audit, smoke, validation, diagnostics and resume. If M2 passes, set AWAITING_HUMAN_REVIEW and stop. If not, report actual highest passed gate. Never claim H2 walking success from this assignment.
