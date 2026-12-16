---
title: "Can an LLM Teach a Robot Dog to Sit? Lessons from Failed Visual Pose Replication"
date: 2026-12-16
categories:
  - Robotics
  - Agentic AI
---

## Hypothesis

Can a multimodal large language model, working autonomously through a coding-agent harness, develop a procedural controller that makes a Unitree Go2 robot reproduce a posture shown in photographs, without training a new neural network?

The agent should infer the desired geometry, command the twelve joints, observe the result and correct its controller. The simulator must retain its original physics. The target joint angles must not be supplied to the agent.

## TL;DR

- Direct visual control and iterative refinement with DeepSeek Flash and Nemotron did not reproduce the target sitting pose.
- Giving the controller designer the measured target geometry made the task achievable, establishing a positive control.
- Numerical evolution using SSIM and LPIPS produced poor results. Spatial DINOv2 performed better: an extended 768-candidate search reduced joint error by 31.8% from nominal standing.
- Nevertheless, the final robot still looked like a modified standing robot. Its mean torso orientation error was 24.7°, and none of the 768 candidates met our exploratory acquisition criterion.
- We are closing this experimental track rather than adding more machinery to a task originally intended to test autonomous LLM control.

**Try the experiment yourself:** [Download the agent-ready task specification](../../assets/autogo2_pose_retrospective/GO2_POSE_REPLICATION_TASK.md) and [the original RGB reference images](../../assets/autogo2_pose_retrospective/reference_images.zip). We welcome independent replications, including successful ones.

<!-- more -->

## 1. Why posture replication?

Our earlier procedural locomotion experiments showed that an agent could develop a walking controller for Go2. Posture replication seemed like a simpler, complementary challenge: instead of generating a gait, infer a static configuration from visual evidence and reach it without falling. In practice, the task exposes a difficult combination of visual geometry, inverse kinematics and balance.

## 2. From real photographs to controlled references

An initial experiment used photographs of sitting dogs and reinforcement learning. The frozen policy held a nose-up pose, with approximately 46.6° pitch, but visual agreement was partial. This was not a demonstration of training-free control. Animal anatomy also makes the desired robot configuration ambiguous.

We therefore generated physically feasible Go2 reference poses in simulation. P01 and P02 represent alternative standing/crouching configurations, while P04 is the challenging sitting-like pose. Each accepted reference has four 640 × 360 RGB views: front, side, rear and oblique. Measured joint positions, body orientation and link geometry were retained separately for evaluation. This removed ambiguity about whether the target could exist in the simulator.

The earlier [pose transfer study](https://koziev.github.io/so101-lab/blog/2026/12/12/autogo2-pose-transfer-v2/) compared procedural control and PPO-based approaches, including numerical and visual feedback. PPO is an auxiliary investigation, not evidence for the training-free hypothesis. The subsequent experiments focused on direct procedural control and then numerical search.

## 3. Experimental setup

We used the official Go2 model in Isaac Lab with the Newton backend, 200 Hz physics, 50 Hz command updates and the original PD gains (25 and 0.5). Trials started from nominal standing and lasted 30 seconds. Geometry was evaluated over seconds 5–30; development images were rendered at 27 seconds. The controller family used twelve target joint angles, bounded feedforward offsets, proportional corrections and a smooth transition from standing. The later evolutionary runs restricted this to six symmetric target coordinates with fixed ramp and no additional corrections.

Physical validity required no falls, forbidden contacts, joint/effort violations or unexpected resets, together with support agreement and bounded drift and joint/attitude variation. We separately used an exploratory geometric acquisition criterion: joint RMSE at most 0.15 rad, base height error at most 2 cm and orientation error at most 10°, with correct support. These are not interchangeable with physical validity. The acquisition threshold was introduced during the investigation rather than preregistered at its outset.

## 4. Direct LLM experiments

The agent proposed controllers under five information conditions: A, reference images without development feedback; B, numerical feedback about the achieved state; C, rendered visual feedback; D, both; E, measured target geometry (oracle control). The non-oracle arms never received target numerical errors. The following table reports final evaluations for P01 and P04, one per arm and pose.

| Model / experiment | Physical passes | Acquisitions | Agent calls | Tokens |
|---|---:|---:|---:|---:|
| Nemotron five-arm pilot | 10/10 | 2/10 (both E) | 38 | 1,335,432 |
| DeepSeek five-arm pilot | 4/10 | 2/10 (both E) | 37 | 505,741 |
| DeepSeek extended visual refinement | 0/2 | 0/2 | 45 | 486,561 |
| Nemotron extended visual refinement | 0/2 | 0/2 | 45 | 587,355 |

The extended visual-only runs used 20 refinement iterations per pose after importing the initial controller. The final joint errors were:

| Model | P01 (rad) | P04 (rad) |
|---|---:|---:|
| Initial controller | 0.268 | 0.835 |
| DeepSeek | 0.323 | 0.924 |
| Nemotron | 0.268 | 0.783 |

None of these final controllers passed physical validation. More visual feedback did not reliably improve the outcome. By contrast, the DeepSeek oracle controls achieved joint errors of 0.0009 and 0.0028 rad for P01 and P04. The simulator and controller family could reproduce these targets when the geometry was known.

The extended runs cost approximately $0.197 for DeepSeek and $0 recorded for the free Nemotron endpoint. The models and budgets differ, so this is not a controlled model leaderboard. Infrastructure retries and earlier interrupted runs are not counted in the table.

## 5. Is the visual feedback itself adequate?

We next evaluated image similarity independently of the LLM. The initial benchmark contained 84 candidate records across P01 and P04. We compared pixel differences, SSIM, multiscale and masked variants, silhouette metrics, DINOv2 embeddings, LPIPS, Qwen visual embeddings and multimodal pairwise judgments. Performance depended strongly on the pose and the candidate population. For example, spatial DINO features improved over global DINO embeddings on the physically valid P04 subset, but the subset was small and included oracle examples.

We then replaced the LLM with a numerical optimizer. This is a diagnostic experiment: success here would not by itself establish the original agentic hypothesis. SSIM measures local image structure; LPIPS compares learned perceptual features; our DINOv2 implementation averages cosine similarity between corresponding spatial patch embeddings across four views. No new neural model was trained.

## 6. Evolutionary search

An initial evolutionary approach had difficulty finding physically valid parents. We switched to a verified nominal standing configuration, symmetric joint targets, small coordinate mutations and a beam of four parents. A 49-candidate feasibility pilot found 32 valid configurations. The main runs used strict physical validity as a gate and ranked eligible parents by visual fitness. Mutation sizes adapted during search. The final controller was frozen before five fresh evaluation trials.

| Run | Visual objective | Development trials | Valid | Final joint RMSE (rad) | Orientation error (°) | Height error (cm) | Acquisition |
|---|---|---:|---:|---:|---:|---:|---:|
| 02 | SSIM | 256 | 193 | 0.806 | 38.61 | 9.49 | 0/5 |
| 03 | LPIPS | 256 | 205 | 0.848 | 35.90 | 11.87 | 0/5 |
| 04 | Spatial DINOv2 | 256 | 174 | 0.636 | 30.06 | 7.90 | 0/5 |
| 05 | Spatial DINOv2, extended | 768 | 480 | 0.563 | 24.73 | 6.55 | 0/5 |

All four selected controllers passed physical validation in all five final trials. The repeats were deterministic under the tested conditions; they do not establish disturbance robustness. Run05 used about 8 h 57 min of accounted simulation-job time and no LLM calls. Its initial 256 trials reproduce the earlier DINO search trajectory at the checked candidate IDs. It is an extended search, not an independent replication.

![Side-by-side comparison of the P04 target sitting posture and the final Run05 reproduction](../../assets/autogo2_pose_retrospective/sitting_side.png)

*Left: original P04 reference. Right: final Run05 evaluation (seed 2001), using the controller selected by DINOv2. Both are original side-camera renders. Despite a 31.8% reduction in joint RMSE, the robot retains a substantially different torso inclination (24.73° mean orientation error over the evaluation interval) and does not reproduce the sitting posture.*

The nominal joint error was 0.825 rad. Run05 reduced it by 31.8%, yet the selected configuration still missed the target by a wide margin. Even the best valid configuration according to hidden joint geometry (candidate 602, 0.547 rad) did not acquire the pose. All 768 trials survived 30 seconds; survival alone was not a useful optimization signal. Stability constraints excluded many candidates from parent selection.

## 7. Cross-scoring: recognizing a good pose is not the same as finding it

We rescored the 49 pilot candidates and three 256-candidate populations using all three visual metrics. The 817 records contained 679 unique image sets and 604 valid records. Original scores were reproduced within 2.1e-7. The following comparisons use the same 471 unique valid configurations with hold-interval geometry available (the pilot has snapshot geometry only).

| Metric | SSIM | LPIPS | DINOv2 |
|---|---:|---:|---:|
| Joint accuracy Spearman correlation | 0.433 | 0.479 | 0.620 |
| Selection regret (rad) | 0.0295 | 0.0000 | 0.0157 |
| Correct local mutation direction (569 valid recorded edges) | 69.4% | 71.5% | 69.8% |

The mutation row uses the recorded parent-child edges, not the deduplicated configuration subset. LPIPS recognized the best available valid configuration even though its own search failed to discover it. DINOv2 ranked the broader population better. The differences in local accuracy are descriptive; edges are dependent and no independent significance test was performed.

On the pooled hold-interval subset, orientation correlations were approximately 0.056, 0.008 and 0.203 for SSIM, LPIPS and DINOv2 respectively. Height correlations were -0.242, -0.251 and 0.003. Yet within the extended DINOv2 run, joint, orientation and height correlations rose to 0.949, 0.776 and 0.744. This matters: the visual metric is not uniformly insensitive to orientation. Correlation along an optimization trajectory can be high while the best attainable result remains geometrically wrong.

## 8. Why did the sitting pose remain elusive?

One possible explanation is the visual encoder's training distribution: animal images may emphasize common horizontal torso configurations and diverse leg articulations more than sitting postures. We did not inspect the training distribution or test this explanation. Other plausible causes include orientation invariance, background contributions to patch averaging, limited camera geometry, the restricted controller family and the difficulty of crossing unstable intermediate configurations using coordinate mutations.

We cannot separate these explanations with the current evidence. The result is narrower but useful: the tested visual objectives and search procedure were insufficient to reproduce P04. It is not a proof that DINOv2 cannot estimate torso orientation, or that a more capable agent cannot solve the task.

## 9. Detailed outcome and decision

The primary hypothesis remains unconfirmed. The direct agents failed the visual imitation task, while the oracle established feasibility. The numerical search achieved partial geometric progress but did not solve the sitting task. Increasing its budget yielded diminishing returns: the selected error decreased by 0.189 rad in the first 256 trials and by only another 0.073 rad over the next 512.

We could add explicit keypoint geometry, coordinated mutations, continuous stability objectives or hybrid visual metrics. These are legitimate research directions, but they would increasingly test our engineered optimization system rather than an agent's independent ability to design a controller. We have decided not to pursue them in this track.

The limitations include a single simulator/model, a small reference set, deterministic final trials, a constrained controller family, limited agent budgets, exploratory acquisition thresholds and candidate populations generated by the very objectives being evaluated. No physical Go2 experiment was conducted. Negative results are conditional on this setup.

## 10. Reproducibility and open research challenge

The original hypothesis remains open to independent testing. The [standalone agent task specification](../../assets/autogo2_pose_retrospective/GO2_POSE_REPLICATION_TASK.md) is intended to be given directly to an autonomous coding agent, together with the [RGB reference image archive](../../assets/autogo2_pose_retrospective/reference_images.zip). The specification deliberately avoids prescribing our unsuccessful solution strategies.

### Reference postures

Three physically validated target configurations are available. Each includes **front, side, rear and oblique** simulator renders at 640 × 360 pixels; the image archive also contains a SHA-256 manifest. The following views come directly from the published reference dataset.

**P01 — secondary posture**

![Go2 reference posture P01, side view](../../assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2/P01/side.png)

**P02 — secondary posture**

![Go2 reference posture P02, side view](../../assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2/P02/side.png)

**P04 — primary target: sitting-like posture**

![Go2 reference sitting posture P04, side view](../../assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2/P04/side.png)

For the primary target, the same posture is also shown from additional angles:

| Front | Oblique | Rear |
|:---:|:---:|:---:|
| ![P04 front view](../../assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2/P04/front.png) | ![P04 oblique view](../../assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2/P04/oblique.png) | ![P04 rear view](../../assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2/P04/rear.png) |

The [reference image directory](https://github.com/Koziev/so101-lab/tree/main/docs/assets/autogo2_pose_retrospective/reference_images/autogo2_pose_transfer_v2) contains the twelve individual images and the checksum manifest. The [ZIP bundle](../../assets/autogo2_pose_retrospective/reference_images.zip) is the simpler way to supply them to an agent.

### Run the challenge independently

1. Download the [agent-ready task specification](../../assets/autogo2_pose_retrospective/GO2_POSE_REPLICATION_TASK.md) and [reference images](../../assets/autogo2_pose_retrospective/reference_images.zip), and place them together in the agent's working directory.
2. Instruct your coding agent (for example Codex, Claude Code or OpenCode) to execute the specification. It must independently propose, implement and test a procedural controller without training a neural network.
3. Keep the official physics and model fixed, record every development trial, freeze the selected controller and evaluate it on the prescribed final seeds.
4. Report the exact LLM and agent harness, observation permissions, resource consumption, failures, quantitative results and target-versus-result images.

The RGB bundle intentionally **does not contain target joint angles or hidden geometric ground truth**. A rigorous blind numerical evaluation therefore requires a separate evaluator holding the private reference measurements. Without one, visual and physical results may be reported, but geometric pose acquisition must be labeled **UNVERIFIED**.

A successful independent replication would be especially interesting. We are interested in learning whether newer multimodal agents can solve the problem, not in defending a negative result.

## Artifact provenance

The numerical tables are based on the saved direct-agent `quantitative_results.json` files (Nemotron pilot, DeepSeek pilot and both extended visual runs), the evolutionary Run02–Run05 `search_history.json`, `offline_audit.json`, `final_results.json` and `state.json`, and the offline cross-scoring `analysis.json` and `REPORT.md`. The initial photograph experiment is summarized from its publication visualization report. Earlier PPO experiments are described in the linked companion article rather than pooled with the training-free results. The reference and final side renders are copied from their respective original archives.
