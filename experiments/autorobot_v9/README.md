# AutoRobot v9 — modular research specifications

This package contains the task for the autonomous OpenCode researcher and its reusable specification modules. It is not a new simulator installation or a pretrained policy.

## Starting a campaign

Extract this directory as `~/polygon/autorobot_v9` on the workstation. If that path already contains files, preserve them; do not overwrite existing results. Use the existing `env_isaaclab` installation and the OpenCode model/provider already configured by the user.

Open an OpenCode session in the directory and submit:

> Read TASK.md, follow all referenced specification modules and the current campaign manifest, then execute the authorized campaign. Preserve all artifacts and respect the approved budgets.

Do not use model-selection flags unsupported by the installed OpenCode version.

## Organization

- `TASK.md`: short active campaign entry point. Change it when launching a new campaign.
- `specifications/`: versioned, reusable scientific and operational requirements. Change these only deliberately; record revisions and preserve the versions used by previous runs.
- `experiments/`: individual experiment definitions and non-authorized roadmap. One hypothesis per controlled ablation.
- `configs/campaign.json`: authoritative active parameters, experiment IDs, seeds and GPU caps. The agent will generate frozen resolved configs and manifests after auditing the installed source.
- `src/`, `scripts/`, `output/`, `logs/` and runtime reporting files will be created by the agent inside this directory, not supplied by this package.

Only the experiments referenced as active in the manifest are authorized. Do not execute the roadmap. The user has approved 4.5 GPU-hours for campaign V9-C01, not future campaigns.

## Reuse in later versions

Copy `specifications/` and the entry-point/manifest pattern. Bind new parameters in the new campaign manifest, retain previous experiment reports and frozen inputs, and write new experiment-specific definitions. A capability listed in the model contract is not necessarily implemented or qualified. The active task explicitly declares the required subset.
