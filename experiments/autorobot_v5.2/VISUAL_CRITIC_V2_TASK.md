# Visual Critic v2 — Blind Comparative Policy Selection

## 1. Objective

Determine whether DeepSeek V4.1 Flash can independently assess quadrupedal locomotion from video, distinguish nonfunctional policies from functional but defective ones, identify the best candidate, and determine whether its visible gait is sufficiently good for further use. This is a pilot calibration, not proof of general reliability. No RL training is authorized.

## 2. Workspace and inputs

Work in `~/polygon/autorobot_v5_2`. Use exactly the seven original 20-second videos `output/exp001/video.mp4` through `output/exp007/video.mp4`. Verify hashes, decoding, duration, frame counts and checkpoint provenance. Do not substitute long-horizon videos or different checkpoints. Store new artifacts exclusively under `diagnostics/visual_critic_v2/`. Preserve all existing results. Reuse the previously qualified DeepSeek Visual Critic client and successful compact limb-level prompt/schema from v5 where practical, in local copies. Do not install software or use local GPU inference.

## 3. Blindness and preregistration

Before inference, freeze the protocol, scoring rubric, request configuration, ranking rule, budget and success criteria. Assign random opaque identifiers to the seven videos, shuffle their processing order with a recorded seed, and save a separate identity mapping. Use anonymized frame paths and strip metadata that reveals experiment identity. The diagnostic model must never receive experiment numbers, checkpoint names, training seeds, rewards, human judgments, telemetry, previous reports or other candidates' responses during independent assessment. Do not inspect previous experiment reports or metrics until predictions are frozen. The orchestrating agent must not manually reinterpret or selectively retry diagnoses to favor a candidate. The same prompt and schema apply to every video. Keep the mapping and evaluation reference out of all inference payloads. The human will provide or confirm reference labels after predictions are frozen.

## 4. Inference configuration and budget

Use the previously qualified remote DeepSeek endpoint `https://api.deepseek.com/v1`, model `deepseek-flash`, thinking enabled, temperature 0, maximum output tokens 16384. Verify the actual served model identifier and current applicable pricing. Reuse existing credentials and proxy settings; never log secrets. Do not change OpenCode's own provider. The additional Visual Critic API budget is USD 1.00, including primary calls, ranking, retries, failures and repeatability checks. This excludes the existing OpenCode orchestration cost, which should be reported separately if available.

Primary representation: 160 chronological frames per 20-second clip, sampled at 8 FPS (0 through 19.875 s), 960x540 JPEG quality 35. Record actual timestamps and hashes. Check request size, image limits, context capacity and conservative input/output cost estimates before sending any paid request. Reserve enough budget for all seven primary requests and ranking before optional calls. Use provider-reported usage and conservative pricing; count reasoning tokens according to provider billing semantics without double counting. Keep a persistent request ledger, including unresolved charges. Do not launch a request whose conservative reservation exceeds the remaining budget. If the planned representation is unaffordable, select a single cheaper common representation before any primary request, preferably 4 FPS at 960x540 or 480x270, and document the deviation; if no viable common representation fits, stop and report. Never silently vary representation between candidates. No paid fallback. Use bounded timeouts appropriate for long multimodal reasoning. At most one retry per failed primary request, only when budget permits; preserve failures. No retries merely because a diagnosis seems incorrect.

## 5. Stage A — Independent video assessment

Send seven independent requests with fresh contexts. Provide only chronological images, timestamps, robot identification (Unitree Go2), camera description, and task description: traverse a flat obstacle arena using velocity commands supplied by an external map-aware oracle. The exact instantaneous commands are not supplied. Instruct the critic to assess visible behavior, not infer the training method or unseen command tracking.

For each video, assess functional translation, turning, stability, coordination, gait symmetry, apparent participation of each anatomical limb (FL, FR, HL, HR), excessive lateral/rearward excursion, twitching, dragging, slipping, interference, apparent collisions, and persistent stationary behavior. Distinguish normal turning asymmetry from persistent defects; distinguish visible observations from hypotheses. Anatomical left/right is relative to robot heading. Report uncertainty due to perspective, occlusion and sampling. Do not infer measured ground forces, torque, energy, precise joint angles, exact coverage or unseen collisions from video. A visible lack of collision is not proof of safety.

Use the following identical scorecard for all clips:

| Criterion | Maximum | Anchors (zero / half / full credit) |
|---|---:|---|
| Functional locomotion | 25 | No meaningful translation / intermittent or impaired translation / sustained purposeful travel |
| Four-limb participation | 20 | Clear persistent nonparticipation / uncertain or irregular participation / all four visibly participate |
| Gait symmetry | 20 | Severe persistent asymmetry / moderate irregularity / balanced gait accounting for turns |
| Smoothness and coordination | 15 | Severe uncontrolled or uncoordinated motion / intermittent irregularity / smooth coordinated motion |
| Body stability | 10 | Fall or gross instability / moderate instability / stable posture |
| Visible obstacle avoidance | 10 | Repeated visible collisions / mixed performance / clear successful avoidance when opportunities exist |

Use integer scores within bounds. If a criterion cannot be assessed, return null rather than assuming success or failure. In particular, standing still is not evidence of obstacle avoidance. Compute total and assessed maximum deterministically; report normalized score and missing criteria, not an invented complete score. Do not let a high normalized score override a nonfunctional or defective verdict.

Require one independent verdict: `nonfunctional`, `functional_but_defective`, `acceptable`, `high_quality`, or `indeterminate`. Nonfunctional means no sustained meaningful travel; functional but defective means meaningful travel with significant persistent visible gait defects; acceptable means sustained functional locomotion without significant visible defects; high quality additionally requires convincing smoothness, coordination and balance. Indeterminate means evidence is insufficient. Persistent apparent limb nonparticipation or significant asymmetric twitching precludes acceptance. Acceptance refers only to visible gait suitability for further evaluation/use, not certification of safety or training-method reproducibility.

Use a compact JSON schema with opaque ID, behavior, four limb assessments, criterion scores and rationales, verdict, confidence (0–1), abnormalities with severity and timestamp/frame evidence, alternative explanations, visibility limitations, and concise recommendations. Require evidence for each major finding. Preserve raw responses, reasoning content if available, parsed output and validation results. No remote model may repair diagnostic content. Formatting-only recovery must be documented. Missing or invalid responses remain missing/invalid, not fabricated.

## 6. Stage B — Comparative policy selection

Freeze and hash all independent responses before ranking. Calculate score totals in code. Send anonymized structured assessments, not raw experiment metadata, to a fresh DeepSeek context. Use the same budget ledger. Ask for a complete ranking of assessable candidates (ties allowed), explicit best candidate, acceptance/rejection/indeterminate decision for each, confidence, reasons and evidence references. Mark missing assessments unrankable. Prioritize functional locomotion and absence of major defects over numeric scores; then compare coordination, symmetry, stability and visible navigation. Do not force acceptance of any candidate. Report disagreement between the comparative ranking and deterministic score ordering. Do not modify independent verdicts. Save and hash ranking before revealing identities.

## 7. Optional repeatability checks

Only after all seven primary assessments and ranking have been attempted, and only if budget remains, repeat up to two assessments using identical frames and prompts in fresh contexts. Predeclare a deterministic selection rule: repeat the top-ranked candidate and the highest-ranked functional-but-defective candidate, if present. Do not use human labels to select repeats. Report verdict, score and limb-localization agreement. Repeats do not replace primary predictions or alter the frozen ranking. This is a limited, selection-conditioned repeatability check.

## 8. Stage C — Unblinding and verification

After all predictions are saved and hashed, reveal the mapping. Compare against human judgments and existing quantitative reports and telemetry. If the human reference labels are not available in the workspace, produce a blinded-results report and a reference-label template, then stop for human review; do not generate reference labels from the critic's own predictions. Preserve the distinction between clip-specific telemetry and aggregate evaluation statistics. Verify anatomical limb attribution where evidence permits. Report the full confusion matrix, nonfunctional rejection, defective-gait detection, acceptable-policy precision/recall, top-ranked identity, false positives/negatives, indeterminate cases, evidence quality and any unsupported claims. Do not claim a strict ground-truth ordering among defective candidates without human annotations. Report counts and denominators, not just percentages. Treat incomplete inference as a failure to establish the corresponding capability.

The pilot is successful if the independently preferred human reference candidate ranks first, receives an acceptable/high-quality independent verdict, all nonfunctional clips are rejected, all functional but significantly defective clips are identified, and no unsupported major limb defect is assigned to the reference candidate. Report each criterion separately, including partial success. Do not tune prompts after unblinding and report the resulting performance as independent validation. Any subsequent calibration changes require a separate benchmark.

## 9. Interpretation and integration recommendation

Separate visual policy acceptance from training-method acceptance. A video cannot establish seed robustness, long-horizon collision risk, energy efficiency or reproducibility. After unblinding, combine the visual findings with existing quantitative results and training provenance to assess whether the selected policy and training approach merit further use. Report trade-offs, not just favorable metrics. Recommend one of: insufficient evidence; advisory diagnostic use; experimental qualitative checkpoint-selection use alongside quantitative gates. Do not recommend replacing the quantitative evaluator or claim production reliability from seven clips. No policy modifications or new training are authorized.

## 10. Artifacts and reproducibility

Create `PROTOCOL.md`, `protocol.json`, `identity_mapping.json`, `reference_labels.json` (or pending template), `state.json`, `PROGRESS.md`, `request_ledger.jsonl`, `run_assessment.py`, `prompts/`, `schemas/`, `frames/` with manifests, `assessments/<opaque_id>/` with raw/parsed responses and validation, `ranking.json`, optional `repeatability/`, `results.csv`, and `FINAL_REPORT.md`. Include source video hashes, frame provenance, exact request configuration, model identifier, prompt/schema hashes, latency, usage, actual/estimated cost, failures and deviations. Save a concise `BLOG_NOTES.md` describing methodology, outcomes and limitations without claiming unpublished results or publishing anything. Record commands sufficient to reproduce the experiment. Keep credentials out of artifacts. Update state atomically and resume without repeating settled requests. Preserve every negative result.

## 11. Completion

Proceed autonomously within the specified scope and budget. Provide concise console progress with completed assessments, request latency, committed/spent budget and remaining budget. No new software, system changes, local inference, RL training, or modifications to original experiment artifacts. Stop after the frozen comparative report and verification against available independent references, or when a genuine blocker prevents completion. If reference labels are pending, explicitly request them only after freezing predictions. Await human review.
