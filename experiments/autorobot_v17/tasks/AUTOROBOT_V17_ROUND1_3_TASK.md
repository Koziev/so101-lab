# AutoRobot v17 — Round 1.3: DPPC Round 2 Integration Regression

Campaign: **V17-SWITCH-R01_3**. Working directory: `~/polygon/autorobot_v17`.
Proposed GPU cap: **10 minutes (600 seconds)** on RTX 5080, subject to explicit human approval in launch prompt. No training. The principal deliverable is one complete, uncut episode video; the human will inspect it before deciding whether to retrain DPPC.

## 1. Hypothesis and scope

The v17 R1.2 rendered learned recovery sequences failed during the transition from learned stabilization to ready-to-walk STAND, although two of three paired headless runs succeeded. In v15 DPPC-C02, all 15 newly trained models reached P4 STAND on all 60 matched held-out stabilized states, with no falls on that panel. The original model reached 52/60, with six falls. However, the new models did not reliably settle on four loaded paws, and broader pose/hold failures remain.

Test whether the nominated new posing model can complete the **actual v17** continuous learned recovery → stabilization → STAND → walking repertoire → final SIT/LOW episode. This is a regression test, not a new training campaign, new scheduler design, or production qualification.

Read v17 R1/R1.1/R1.2 specifications and code, R1.2 frozen protocol and case recordings, and v15 DPPC-C02 FINAL_REPORT, comparison.json, skill_registry_candidate.json, COMPONENT_PROVENANCE and T4 integration sources. Resolve actual paths locally; do not assume inferred filenames are authoritative. Reuse the installed environment and exact source contracts.

## 2. Sole experimental intervention

Use the nominated Arm A, `exp004/seed182/checkpoints/model_800.pt`, from
`~/polygon/autorobot_v15/output/exp004/seed182/checkpoints/model_800.pt`.

Expected SHA256:
`05af96b0720b032bed53c6e349bc0aedf368e07ec7a1c5494236445fdfc3cb8f`.

Use the exact Arm A CandidateKeepAdapter from the v15 T4 harness:
- `scripts/v15_dppc_c02/t4_integration_c02.py`, expected SHA256 `f7d60e9bb07734db1e0cefcdb38a06e5b204f784acd266d726b16b32437e95a3`;
- `src/v15skills_dppc_c02/action_codec.py`, expected SHA256 `b901e93438e41078bf6f320933668ae80deedceee8ecca3ccc45fda6986231a1`;
- 62 observation dimensions, 12 action dimensions, 0.25 rad action scale;
- limiter_enabled=false; prev_action_semantics=source_raw (the stored 8 rad/s limiter setting is inactive for A);
- exact native observation order, normalization, joint order, anchor cloning, previous-action encoding, activation/reset and target/actuator semantics. Resolve imported dependencies from their verified source versions. Check CPU parity using an identical captured input/state and first-tick output of the T4 adapter; check action/observation mapping and anchor non-aliasing. Do not silently use the old DPPC adapter merely because dimensions match.

Arm A was selected before this replay for its broadest pose repertoire (70/96 general pose, 20/24 LOOK_UP, 40/60 dynamic, 16/24 long hold), 3/3 paired headless full sequences, 2/3 fresh headless sequences and 1/2 paired rendered full sequences. B and C showed inferior general pose/hold performance. C's smoother control and 6/6 aggregate headless full-chain record are useful evidence but it is not the selected intervention. Do not switch candidates after observing the main video.

Use a campaign-local, explicit registry override and a versioned additive adapter/entrypoint. Do not overwrite the old active registry or alter any other skill. Check hashes of all checkpoints and relevant historical code/configs; preserve v14 walking, v16 learned left/right/back recovery and learned stabilizer exactly. No direct/procedural stabilizer fallback, warm starts, SFT, PPO, extra inference smoothing, or tuning. No new packages, system changes or writes outside v17. Read-only access to earlier experiments is permitted. Preserve old v17 reports, scripts and videos; write new outputs only.

## 3. Frozen protocol

Use the final R1.2 actual runner, final version of its FSM and frozen protocol:
`configs/protocol_frozen_r12.json` SHA256 `865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518`.
Verify against the archived R1.2 report. Freeze a new case/override manifest and record the precise diff (posing checkpoint and its native adapter only; additional observation-only logging permitted).

- Preserve flat 30×30 m arena, initial physical states, contact/friction parameters, native physics timing (50 Hz policy, verify actual physics substeps), original actuator parameters and all control timing.
- Preserve the R1.1 functional learned stabilization four-paw readiness gate and phase-specific safety predicates. Do not add a strict 14.49 cm stabilization height target.
- Preserve the R1.2 source-compatible P4 walking-entry gate: STAND head/rear targets 0.278/0.278 m; height tolerance 3 cm, orientation 5°, speed 0.05 m/s, anchor drift 0.05 m, base contact ≤1 N, h_mid >0.10 m; 25 consecutive control ticks; 8 s timeout; no new all-four-loaded-paws requirement at P4. Use actual source definitions and thresholds; if discrepancies found, report them and do not silently modify the gate.
- No simulated teleport, reset, artificial pose correction, scripted joint-target rescue or hidden control blending at a handover. Preserve actual continuous physics state.
- Retain the final frozen R1.2 fall detection, admissibility classifier, bounded WAIT/retry logic, safe nonfall STAND retry if applicable, retry limits and fatal safety precedence. Preserve all incidents and retry footage. Do not redesign recovery to make an episode succeed.
- Use the existing compact full sequence, as applicable from fallen start: learned recovery, learned stabilization, P4 stand and the original pose demonstrations in their R1.2 order, forward WALK, 2 s CW and 2 s CCW arcs (100 active ticks per arc), backward, right/left lateral movements, in-place 360° CW and CCW, front/rear pivots, final SIT, then LOW/crouch. Preserve all original commands, goals, order, timeouts and success criteria. Do not omit difficult phases or claim partial completion as complete.

## 4. Small evaluation plan

Before launching, check the selected RTX 5080 UUID `GPU-66251a8f-65de-f508-e71c-e225a16d7f90` and available environment (env_isaaclab); no RTX 3090 usage. Use CPU preflight where possible. Account for all GPU-active simulation, CUDA smoke runs, inference and rendering in the approved cap. Ensure deadline-based cleanup and write progress while running.

**Mandatory primary rendered regression:** Replay `back_171003` from the exact original R1.2 learned rendered case (initial physical state, seed, friction and other fixture details, not merely a newly sampled reset with same number). The old rendered run fell while rising. Start in the original fallen state; use only the learned recovery, learned stabilizer, Arm A posing, and unchanged learned walking policy. Attempt entire compact script. Record first complete attempt uncut, including any genuine fall and allowed retry, ending at successful final LOW dwell or the actual stop. Do not substitute any other case if it fails. If the fixture is unavailable, report the blocker.

If GPU time permits, additionally run matched headless back_171003 using identical protocol and compare against primary rendered run; optional distinct rendered `side_right_171022` using its original learned fixture if sufficient time remains. These are supplemental and never substitutes for the primary attempt. No parameter/seed search. Do not deliberately introduce a fall merely to exercise retries. Do not repeat completed primary cases to select prettier footage. If a necessary infrastructure fix is made, archive and describe failed invocation separately and keep the physical evaluation conditions fixed.

## 5. Video and diagnostics

Primary deliverable: `output/V17_SWITCH_R01_3/videos/back_recovery_full_sequence.mp4`.

Use original R1.2 causal rear-quarter following camera with averaged preceding 50 control steps, same arena appearance, 1280×720 @30 fps at natural simulation speed (follow the actual prior camera contract). Record continuously from the fallen start through final state. Do not cut waits, falls or retries or speed up footage. Optional readable phase labels do not obscure gait. Verify duration against actual simulated time, decodability, episode identity, checkpoint hashes and render metadata. Retain failure video in the same path with explicit failed/partial status in report and metadata.

Focus the analysis on stabilization → DPPC → WALK:
- actual recovery, stabilization and P4 exit status and timings;
- torso orientation/height, planar drift, per-paw forces and support/airborne intervals around the handover;
- first-tick and peak joint-target change, measured joint speed and applied torque/saturation, slip and base/contact events if supported by native logging;
- compare with R1.2 back rendered and headless results, and v15 T4 results, without attributing render differences solely to the neural checkpoint;
- preserve exact per-phase pose/locomotion results, 10 individual WALK segment outcomes, 2 short arcs, final SIT/LOW, all safety failures, timeout causes and actual retry outcomes. Report separately whether standing succeeded, whether first walking segment succeeded, and whether entire episode succeeded. A later walking failure is not automatically a posing failure.

Distinguish numerical success from natural-looking pose transitions, symmetric loading and gait. If a visual inspection is possible report its limitations and observed concerns; no paid Visual Critic call is required. Human reviews primary video and decides if more training is warranted.

## 6. Artifacts and stop

Under `output/V17_SWITCH_R01_3/` save FINAL_REPORT.md, PROGRESS.md, EXPERIMENT_LOG.md, state.json, resource_ledger.jsonl, frozen protocol/manifest with hashes, COMPONENT_PROVENANCE.md, REPRODUCIBILITY_AUDIT.md, exact reproduction instructions, comparison with R1.2, per-case/phase/transition statistics and raw telemetry, video verification and primary video. Report elapsed GPU budget and remaining seconds, phase/stop reason, actual artifact paths and any assumptions or skipped diagnostics. Confirm no active GPU jobs at close.

Primary interpretation:
- Safe stable ascent and successful walk entry: evidence the new training improved this particular transition; if full episode succeeds it is a useful learned-hierarchy demonstration, not universal qualification.
- Failed ascent/unsafe contact: retain evidence and recommend only what is justified by diagnostics.
- Later pose or walk failure: report separately; retain successful earlier stages.
- Headless/render divergence: report as a reproducibility issue and preserve both outcomes.

No automatic promotion, retraining, browser implementation or further experiments. Stop after delivering this focused regression for the user's review.
