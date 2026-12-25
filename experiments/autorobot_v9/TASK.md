# AutoRobot v9 — V9-C01: reproducible healthy locomotion

## Objective

Train a stable, natural-looking Unitree Go2 locomotion policy reliably across independent random initializations. Determine whether bilateral mirror-consistency regularization in PPO reduces recurrent hind-limb abnormalities without degrading velocity tracking, coverage or safety.

Build on previous v6–v8 results. Do not expand commanded skills in this campaign. Train strictly from scratch, except that historical checkpoints are used for diagnostic replay only.

## Read before acting

1. [Current campaign configuration](configs/campaign.json): authorized experiment IDs, budgets and parameter bindings.
2. [Physical environment](specifications/PHYSICAL_ENVIRONMENT.md), [model contract](specifications/MODEL_SPECIFICATION.md), [frozen baseline recipe](specifications/BASELINE_RECIPE.md).
3. [Research methodology and literature](specifications/RESEARCH_METHODOLOGY.md), [experiment history](specifications/EXPERIMENT_HISTORY.md).
4. [Resources and constraints](specifications/RESOURCES_AND_CONSTRAINTS.md), [evaluation protocol](specifications/EVALUATION_PROTOCOL.md), [deliverables](specifications/DELIVERABLES.md).
5. Active experiment definitions: [D001 checkpoint diagnosis](experiments/D001.md), [EXP001 fresh baseline](experiments/EXP001.md), [EXP002 mirror consistency](experiments/EXP002.md).

## Execute, in this order

- Read prior reports and necessary installed/read-only source; perform the audit, targeted literature review and CPU tests. Freeze comparisons and protocol before measured training.
- Perform D001 checkpoint diagnosis within its independently approved 1,800-second cap. It does not involve new training or authorize changing the training plan based on holdout performance.
- Implement the two controlled training arms. Smoke-test, forecast a common affordable terminal horizon, and train seeds 45, 46, 47 independently from scratch in each arm. Keep everything fixed except the actor mirror-consistency loss. Both use the historical T=24 / fixed800 schedule.
- Evaluate all measured seeds at matched checkpoints with the frozen independent evaluator, record three mandatory videos per training arm (one for each seed), and publish the comparison and concise decision.
- Stop cleanly, preserving negative or partial results and resume information. Archive a read-only snapshot of all input Markdown specifications and the approved manifest (with hashes) in the campaign's output/provenance directory before measured work. Do not launch further ablations or extend solely a fortunate seed.

**User-approved GPU cap:** 4.5 hours total, as specified by the manifest (30 min diagnosis and 2 h per training arm). No additional paid API calls. Do not train on or select from final holdout data. No changes outside the new workspace.

The manifest binds run-specific parameters; reusable defaults are not independent authorization to expand scope. If an active experiment requires a substantive departure from the frozen baseline or a conflicting requirement cannot be resolved, report the discrepancy and ask before consuming measured GPU time. See [roadmap](experiments/ROADMAP.md) for future work only.
