# AutoRobot v5.2 — Extended Experimental Campaign

## 1. Objective

Continue the completed AutoRobot v5.2 experimental campaign within the existing workspace.

The human has reviewed the reports and watched the videos of all four experiments. Only exp004 demonstrates satisfactory functional walking.

The results of exp004 are sufficiently promising to justify extending the experimental campaign.

The objectives of this extension are:

1. Establish whether the successful exp004 training method is reproducible across different random seeds.
2. Evaluate the ability of the existing policy to sustain locomotion and arena exploration over substantially longer episodes.
3. Investigate further improvements to locomotion quality, robustness, gait symmetry and, where appropriate, energy efficiency.
4. Continue demonstrating autonomous scientific experimentation without intermediate human intervention.

## 2. Extended computational budget

Increase the **cumulative training budget from 2.0 to 4.0 GPU-hours**.

The previous campaign consumed 1.885 GPU-hours. Consequently, the remaining training budget is 2.115 GPU-hours.

Do not reset the existing resource accounting.

All additional training runs, training-related smoke tests, failed attempts and resumed training processes must count toward this cumulative budget.

As in the original campaign, evaluation and video recording are accounted for separately. Nevertheless, their computational costs must be measured and reported, and unnecessary evaluation runs should be avoided.

Continue using the RTX 5080 exclusively.

Do not request another budget extension automatically.

## 3. Workspace and preservation of existing results

Continue working in the existing AutoRobot v5.2 directory.

Do not create a new project version or reconstruct the existing codebase unnecessarily.

Before proceeding:

- Read `FINAL_REPORT.md`, `EXPERIMENT_LOG.md`, `PROGRESS.md`, `state.json`, `RESEARCH_SOURCES.md` and the existing evaluation protocol.
- Inspect the effective training configuration of exp004, including its saved environment and agent parameters.
- Verify the existing selected checkpoint and its SHA-256 hash.
- Confirm that no previous training or evaluation processes remain active.
- Update the persistent operational state to reflect the newly authorized campaign extension.

Preserve all existing artifacts of exp001–exp004.

In particular, preserve the successful exp004 checkpoint:

`output/exp004/checkpoints/model_1999_selected.pt`

Expected SHA-256:

`47180e7bf2a53b8c7bf09d85118b312f34661de59e184046521e5b69cb485938`

The original exp004 policy must remain available as an immutable reference throughout the extension.

Archive the current `best/` contents and the original campaign reports before updating them. Do not lose the original results even if a better policy is subsequently discovered.

## 4. Stage A — Long-duration evaluation of exp004

Before launching additional training experiments, investigate whether the existing exp004 policy can sustain functional locomotion and arena exploration over longer periods.

### 4.1 Evaluation protocol

Use the frozen exp004 selected checkpoint without modifying its weights.

Conduct 10 independent evaluation episodes with the following parameters:

- Episode duration: 600 simulated seconds.
- Arena: the existing 20 × 20 m arena with ten randomly positioned obstacles.
- Robot: the existing Unitree Go2 model.
- Navigation: the existing map-aware coverage oracle.
- Maps, initial positions and initial orientations: new, previously unused deterministic seeds.
- Policy execution: deterministic inference.
- Control frequency, physics parameters and action interface: unchanged.

Declare and save all evaluation seeds before starting the evaluation.

The only intended protocol changes are the episode duration and evaluation seeds. Do not alter the physics, reward functions, policy, obstacle placement constraints or navigation algorithm.

Ensure that the evaluation environment does not automatically reset the robot after the original 20-second timeout.

If a fall or another terminal failure occurs, record it as such. Do not reset the robot and concatenate multiple successful segments into a nominally continuous episode.

### 4.2 Oracle qualification

Before running the learned policy, evaluate the existing kinematic oracle reference on the same long-duration scenarios.

Investigate:

- Whether the oracle continues selecting reachable unvisited cells.
- Whether coverage progress slows significantly as the number of unvisited cells decreases.
- Whether the oracle becomes trapped in repeated navigation loops.
- Whether complete arena coverage is achievable within the evaluation horizon.
- How the oracle behaves after all eligible cells have been visited.

If an implementation limitation prevents long-duration evaluation, document it explicitly.

Minimal evaluation-harness corrections are permitted. Changes to the oracle's navigation algorithm are not permitted during this stage.

### 4.3 Metrics

Collect at least the following metrics for each episode:

- Number and percentage of eligible cells visited.
- Coverage as a function of simulated time.
- Time required to reach 25%, 50%, 75%, 90% and 100% coverage, where achieved.
- Number of revisits.
- Total distance traveled.
- Mean translational speed.
- Linear and angular velocity tracking errors.
- Falls and time to first fall.
- Obstacle and wall collision events, duration and contact forces.
- Per-foot ground-contact fractions.
- Maximum continuous no-contact duration for each foot.
- Per-leg ground forces and mechanical work.
- Mechanical work per meter traveled.
- Periods of stationary behavior or navigation stagnation.

Report coverage achieved at termination separately from coverage achieved by episodes completing the full horizon.

If full coverage is achieved, record the completion time and distinguish subsequent behavior from the active exploration phase.

Compare the learned policy with the kinematic reference using identical scenarios.

### 4.4 Video recording

Record at least one complete long-duration evaluation episode.

Use a recording seed declared before inspecting the results. Do not select only the most successful episode.

Save the video and corresponding telemetry under a dedicated directory, for example:

`output/exp004/long_horizon/`

The video must represent an actual continuous simulation trajectory.

Preserve the existing video provenance and verification requirements, including checkpoint identity, chronological frame order and successful decoding.

If the robot falls before the end of the episode, the video must show the failure. Do not conceal unsuccessful behavior.

Produce coverage-versus-time plots and top-down trajectory plots for all ten episodes.

## 5. Stage B — Independent replication of exp004

Conduct two independent from-scratch training experiments.

| Experiment | Configuration | Training seed | PPO iterations |
|---|---|---:|---:|
| exp005 | Exact exp004 replication | 43 | 2000 |
| exp006 | Exact exp004 replication | 44 | 2000 |

Each experiment is expected to consume approximately 0.626 GPU-hours, based on the observed exp004 training throughput.

### 5.1 Strict replication requirements

The only intentional difference from exp004 must be the training seed.

Preserve the effective exp004 configuration, including:

- PPO architecture and hyperparameters.
- Number of parallel environments: 4096.
- Observation and action interfaces.
- Actuator configuration.
- Physics parameters and solver capacities.
- Training map pool.
- Oracle implementation.
- All reward functions and coefficients.
- Linear command-gated tracking reward.
- Angular progress-gated tracking reward.
- Limb-participation penalty.
- Zero additional mechanical-power penalty.
- Initial-heading curriculum over the first 800 iterations.
- Training-start regularization.
- Checkpoint saving frequency.

Verify the effective configurations programmatically where practical. Save configuration differences demonstrating that the training seed is the only intentional scientific change.

Both experiments must start with independently initialized actor and critic networks, optimizer state and training counters.

**Warm-starting from exp004 or any other trained policy is prohibited.**

Resuming an interrupted training run from its own checkpoint is permitted.

### 5.2 Monitoring and early stopping

Monitor training progress using the existing quantitative diagnostics.

Pay particular attention to:

- Emergence of forward locomotion.
- Standing-only or turning-only reward exploitation.
- Coverage reward.
- Linear and angular tracking errors.
- Episode duration and termination causes.
- Limb participation.
- Action distribution standard deviation.
- Numerical instability.

Avoid premature termination merely because learning is initially slow.

The previous experiments demonstrate that functional locomotion may emerge only after several hundred PPO iterations.

In the absence of numerical failure or another compelling reason, allow replication runs to reach the end of the 800-iteration heading curriculum before considering scientific early stopping.

Any early stopping decision must be supported by quantitative evidence and documented in the experiment log.

Do not modify the configuration of a replication experiment in response to disappointing learning progress. Such a modification would invalidate its status as an exact replication.

### 5.3 Evaluation

Evaluate checkpoints at approximately iterations 500, 1000, 1500 and 1999, following the original exp004 checkpoint-selection procedure.

Use the existing frozen validation protocol and selection rule.

Do not weaken the original evaluation gates.

Evaluate each selected replication checkpoint on the original final evaluation scenarios for direct comparison with exp004.

However, because the original final results have already been inspected, these scenarios must now be described as a historical comparison benchmark rather than a new untouched holdout.

A new independent holdout will be used at the end of the extended campaign.

### 5.4 Video recording

For each replication experiment, record a 20-second video using the original common recording scenario:

- Map seed: 9000.
- Start seed: 9100.
- Resolution: 1280 × 720.
- Frame rate: 30 FPS.
- Total frames: 600.
- Encoding: H.264.

Use the selected checkpoint, or the best available checkpoint if the experiment fails.

Save videos in:

- `output/exp005/video.mp4`
- `output/exp006/video.mp4`

Videos are required for both successful and unsuccessful experiments.

## 6. Stage C — Autonomous refinement experiment

After completing the replication experiments, analyze all available evidence, including the long-duration evaluation.

Formulate a new scientific hypothesis for exp007.

The human does not prescribe a specific algorithm or reward modification. Selecting the most promising refinement is part of the agent's scientific task.

### 6.1 Adaptive research priorities

If both replication experiments succeed, prioritize further improvements to gait quality, locomotion stability or efficiency.

If only one replication succeeds, investigate the remaining sensitivity to initialization.

If neither replication succeeds, prioritize improving the reproducibility and robustness of the training method.

If long-duration evaluation reveals a significant failure mode, consider addressing that failure mode, provided it can reasonably be attributed to the locomotion policy rather than the fixed oracle.

Do not confuse navigation-planner limitations with locomotion-policy limitations.

### 6.2 Potential research directions

The following observations may be useful when formulating the hypothesis:

- Exp004 demonstrates four-limb participation, but substantial left-right asymmetry remains.
- Final holdout hind-foot stance fractions were approximately 36.1% and 69.8%.
- Mean hind-leg ground forces differed by a factor of approximately 2.4 in validation.
- Gait asymmetry increased during the later stages of exp004 training.
- Mechanical work per meter stabilized after approximately 1000 iterations.
- Open-plane diagnostics revealed residual yaw bias and lateral drift.
- Previous v5.1 experiments showed that additional mechanical-power regularization alone did not resolve limb non-participation.
- Exp004 successfully eliminated standing-only and turning-only reward exploitation through conditional tracking rewards.

These observations are research inputs, not mandatory modifications.

Consult the existing research library and previously inspected repositories where relevant. Reuse accumulated knowledge rather than repeating the entire literature search.

### 6.3 Experimental design

Before launching exp007, document:

- The identified problem.
- The proposed mechanism.
- Supporting evidence from previous experiments or research sources.
- The exact configuration changes.
- Expected measurable improvements.
- Possible negative consequences.
- The evaluation and acceptance criteria.
- Estimated computational cost.

Prefer one focused, interpretable modification over simultaneous changes to many unrelated parameters.

Use training seed 42 by default to facilitate comparison with exp004. A different seed requires an explicit scientific justification.

Train exp007 strictly from scratch.

The nominal training allocation is 2000 PPO iterations, subject to the remaining cumulative GPU budget.

Do not initialize exp007 from exp004, exp005 or exp006 weights.

Record the required 20-second video under:

`output/exp007/video.mp4`

## 7. Budget allocation and enforcement

Use the following approximate allocation:

| Activity | Additional training GPU-hours |
|---|---:|
| exp005 | 0.626 |
| exp006 | 0.626 |
| exp007 | 0.626 |
| Contingency reserve | 0.237 |
| Total | 2.115 |

This allocation is a planning estimate rather than permission to exceed the cumulative budget.

The hard cumulative training limit remains 4.0 GPU-hours.

Before launching each training process, verify that sufficient budget remains.

Use measured throughput and conservative runtime estimates to determine the maximum affordable training duration.

If unexpected failures consume the contingency reserve, prioritize completion of the independent replication experiments over exp007.

If exp007 cannot be completed within the remaining budget, reduce its planned training duration with an explicit justification or omit it.

Do not silently exceed the budget.

## 8. Stage D — Final comparative evaluation

After all additional training experiments are complete, compare exp004 and all newly trained policies.

### 8.1 Historical comparison

Use the existing validation and historical final evaluation results to compare:

- Training success and convergence.
- Falls and obstacle collisions.
- Coverage performance.
- Linear and angular velocity tracking.
- Four-limb participation.
- Gait symmetry.
- Mechanical work per meter.
- Open-plane locomotion diagnostics.
- Computational cost.

Do not compare total training rewards directly when reward formulations differ.

### 8.2 Gait quality diagnostics

The existing minimum limb-participation gate is necessary but insufficient to establish a balanced walking gait.

Supplement the existing diagnostics with measurements of:

- Left-right stance fraction differences.
- Left-right ground-force differences.
- Per-leg mechanical work.
- Foot slip during stance.
- Maximum continuous no-contact duration.
- Front-limb geometric interference.
- Hind-limb outward displacement, where reliably measurable.
- Body tilt and yaw bias.

Report straight locomotion and turning behavior separately where appropriate. Turning naturally introduces some asymmetry, which must not automatically be interpreted as a gait defect.

Do not claim that a policy has a superior gait solely because it consumes less mechanical energy.

### 8.3 Policy selection

Before inspecting any new final holdout results, select the strongest candidate using the validation evidence and a documented selection rule.

Retain the original mandatory evaluation gates.

An apparent improvement in energy efficiency or gait symmetry must not compensate for loss of functional locomotion, substantially degraded tracking, or unacceptable safety and coverage performance.

If none of the new policies demonstrates a convincing improvement, retain exp004 as the best policy.

Successful replication without improvement is a scientifically valuable outcome.

### 8.4 New independent holdout

Create a new set of 20 previously unused arena evaluation scenarios.

Save and freeze the seeds and protocol before the additional training experiments begin.

Do not inspect the new holdout results during training, hypothesis formulation or checkpoint selection.

After selecting the final candidate, evaluate both the original exp004 reference and the selected candidate on this new holdout.

Use identical scenarios and the original 20-second evaluation horizon.

If exp004 remains the selected policy, evaluate it only once on the new holdout.

Do not replace the selected checkpoint or conduct additional tuning in response to these final results.

### 8.5 Long-duration comparison

If a newly trained policy is selected as the best candidate, repeat the long-duration evaluation using the same ten scenarios from Stage A.

Compare its sustained locomotion, coverage, safety and energy performance with exp004.

Record one complete long-duration video using the same predeclared recording scenario.

Clearly identify this comparison as a reused long-duration benchmark, not an independent holdout.

## 9. Operational requirements

Continue following all operational constraints from the original AutoRobot v5.2 task.

In particular:

- Do not install, remove or upgrade software.
- Do not modify the existing Conda environment or system configuration.
- Do not modify files outside the current workspace.
- Preserve the existing proxy and environment settings.
- Do not expose credentials in logs or reports.
- Do not modify simulator physics to make locomotion artificially easier.
- Do not use pretrained policies or external model weights.
- Do not introduce additional paid LLM services or visual critics.
- Do not leave orphan training, evaluation or recording processes.

Maintain regular, concise console updates showing:

- Current experiment and stage.
- Training seed.
- Current iteration and planned iterations.
- Elapsed time and estimated remaining time.
- Important training metrics.
- GPU memory utilization and temperature.
- Cumulative GPU-hours consumed and remaining budget.

Maintain persistent operational state so that the campaign can be resumed after an interruption without repeating completed work.

Update `state.json` atomically.

Continue maintaining `PROGRESS.md` as a concise human-readable description of the current experiment status.

Append scientific decisions, observations, hypotheses and results to `EXPERIMENT_LOG.md`.

Preserve the original experiment history.

## 10. Required deliverables

Extend the existing artifact structure rather than replacing it.

Expected new artifacts include:

- `output/exp004/long_horizon/`
- `output/exp005/`
- `output/exp006/`
- `output/exp007/`, if conducted
- A frozen new holdout protocol.
- Long-duration evaluation results and telemetry.
- Coverage-versus-time plots.
- Top-down trajectory plots.
- Verified videos.
- Effective training configurations.
- Checkpoint hashes and provenance.
- Updated `output/results.csv`.
- Updated `best/`, only if a better candidate is selected.
- Updated `README.md`.
- Updated `FINAL_REPORT.md`.
- Updated `EXPERIMENT_LOG.md`.
- Updated `PROGRESS.md`.
- Updated `RESEARCH_SOURCES.md`, where applicable.
- Updated `state.json`.

Create an additional concise report:

`EXTENSION_REPORT.md`

This report must summarize:

1. Whether exp004's training method was successfully replicated.
2. Results for each independent training seed.
3. Whether the original policy can sustain long-duration locomotion.
4. Maximum and mean arena coverage achieved during long-duration evaluation.
5. Any remaining locomotion or navigation failure modes.
6. The hypothesis investigated in exp007 and its outcome.
7. Whether gait symmetry improved.
8. Whether energy efficiency improved without sacrificing locomotion quality.
9. Which policy was ultimately selected and why.
10. Total training and evaluation GPU time.
11. Remaining scientific limitations.
12. Recommended directions for the next AutoRobot experiment.

Include a compact comparison table covering exp001–exp007, including unsuccessful experiments.

Explicitly distinguish generalization across evaluation scenarios from reproducibility across training seeds.

## 11. Completion criteria

The extension is complete when:

- The long-duration evaluation of exp004 has been completed.
- The two independent replication experiments have been conducted, subject to the hard GPU budget.
- The autonomous refinement experiment has been conducted if sufficient budget remains.
- All required evaluation results, videos and reports have been produced.
- The final policy selection has been documented.
- The cumulative training budget has not exceeded 4.0 GPU-hours.
- All background processes have terminated cleanly.
- The persistent operational state indicates completion.

A negative result is acceptable. Do not fabricate improvements, conceal failed experiments or relax the evaluation criteria to obtain a successful outcome.

Once the extension is complete, stop and await human review.

Proceed autonomously. Intermediate scientific decisions do not require human approval. Request human intervention only when a genuine infrastructure blocker, software requirement or violation of the authorized constraints prevents further progress.
