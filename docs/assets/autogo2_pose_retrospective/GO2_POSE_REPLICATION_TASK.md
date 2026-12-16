# Agent task: training-free visual posture replication with Unitree Go2

## Mission

You are an autonomous robotics research and coding agent. Implement, execute and evaluate a procedural controller that makes a simulated Unitree Go2 reproduce a target posture shown in RGB images. The primary target is P04 (sitting-like posture); P01 and P02 are secondary targets. Do not merely propose a solution: run the experiment and preserve evidence. A failed experiment with complete evidence is an acceptable research outcome.

## Inputs and preflight

Locate `reference_images.zip` beside this specification or in the current workspace. If absent, retrieve it from https://koziev.github.io/so101-lab/assets/autogo2_pose_retrospective/reference_images.zip (if unavailable, ask the operator for the RGB-only bundle). Extract into `reference_images/`. The archive contains `autogo2_pose_transfer_v2/P01`, `P02`, `P04`, each with `front.png`, `side.png`, `rear.png`, `oblique.png`, and a manifest. Verify the manifest hashes and inspect all four images using your vision capability. If you cannot inspect images, stop and report BLOCKED. Do not read the accompanying retrospective, previous solutions or target telemetry during development.

Use the official Unitree Go2 model (https://github.com/unitreerobotics/unitree_ros and official Isaac Lab Go2 USD assets). Prefer an existing Isaac Lab installation with Newton MJWarp backend. Discover installed versions, available GPU and model paths; do not assume a particular home directory or GPU number. Do not install packages, change drivers or edit shared simulator installations without operator approval. Work headlessly in a new local experiment directory. If the required backend or model is unavailable, report the blocker; an alternate backend is a separately labeled replication, not an exact reproduction.

The operator should arrange an independent evaluator before development, retaining reference measured geometry outside the agent's accessible workspace. The public image bundle alone cannot provide quantitative ground truth. If no evaluator is available, proceed with visual and physical tests, but label geometric acquisition UNVERIFIED. Do not seek or reconstruct hidden evaluator files from prior experiment archives. Estimating geometry from the supplied images is allowed.

## Fixed physical setup

- Original official model, flat ground, gravity, collision geometry, masses, inertias, friction and actuator limits. Record asset hashes and simulator version. No physics modifications to make the task easier.
- 12 joints, FL, FR, RL, RR; each hip, thigh, calf. Use actual joint names, signs and limits from the official model. Audited limits in radians: hip ±1.0472; front thigh [-1.5708, 3.4907]; rear thigh [-0.5236, 4.5379]; calf [-2.7227, -0.83776]. Effort limits 23.7 Nm for hip/thigh and 45.43 Nm for calf. Thigh and calf lengths approximately 0.213 m. Verify against installed asset; discrepancies are blockers for an exact replication.
- Physics 200 Hz, control 50 Hz, original PD gains Kp=25, Kd=0.5. Start from official nominal standing reset (base height 0.30 m in the reference setup), with zero velocity. Verify nominal standing is physically valid. No state writes, teleportation, external forces, hidden supports or resets after t=0.
- Trial duration 30 seconds; hold interval 5–30 seconds. Render fixed front, side, rear and oblique views at 640×360; match reference camera geometry as closely as possible without reading target state. Record camera calibration and discrepancies. Render at t=27 s and save a 30 FPS video for each final trial.

## Allowed approach

Design your own procedural controller using image reasoning, kinematics, inverse kinematics, geometric fitting, numerical optimization, feedback control or combinations. You may write and revise code, inspect your own simulator telemetry and images, and use pretrained visual models without updating their weights. No neural network training, fine-tuning, PPO or learned policy training. No human-supplied target angles, controller solutions or manual corrections. Do not use prior published controller parameters. Your final controller must run without an LLM in the real-time control loop.

The original restricted baseline is a smoothstep ramp from nominal standing to 12 target angles, with optional feedforward offsets within ±0.5 rad and bounded proportional correction gains 0–2, ramp duration 0.5–4.5 s, and clipping to official joint limits. You may choose a richer procedural family; disclose the difference. Record every algorithmic decision and whether the agent or a pre-existing tool produced it.

## Information boundary and experimental arms

Primary arm: reference RGB images, official robot geometry, and your own achieved-state telemetry and rendered images. No measured target joint positions, base pose, link transforms, numerical target errors or hidden evaluator calls until controller freeze. You may compute your own estimates from the RGB images. An optional visual-only feedback arm may use own rendered images plus ordinary runtime feedback required by the controller, but not numerical development telemetry for target selection. Keep the arms separate. An independent operator may run a geometry-oracle positive control after freeze; it must never seed the primary arm. Do not compare against hidden metrics during development.

## Resource budget and workflow

Default proposed replication budget (not a historical claim): 24 hours wall time, 8 hours cumulative simulator/GPU-job time, 2 million LLM tokens and at most 256 development rollouts per pose, within the global time/token caps. Operator may set a monetary cap before launch; do not make paid calls outside the approved budget. Record actual consumption, including failures and retries. Stop at the first exhausted cap; reserve resources for final evaluation. Prioritize P04; if resources permit, test P01/P02 independently. Never silently extend the budget.

1. Preflight model, renderer, reference inputs and telemetry; save environment manifest. Test nominal standing and command limits.
2. Inspect target images and propose an initial controller. Save your reasoning summary, source and configuration before executing it.
3. Run development trials, inspect allowed observations, revise and repeat. Preserve all trials including failures; do not overwrite or selectively discard them. Log candidate ID, parent, command, observations, decision, time and resource use. If a trial crashes, record the error and do not count it as a success.
4. Select a controller using only permitted information. Freeze source, parameters and dependencies with SHA-256 hashes before any hidden evaluation. No post-freeze adjustment.
5. Run five fresh final trials with seeds 2001–2005, same reset and physics, without replacing failed seeds. Report deterministic repetitions as such. Optional randomized robustness tests must be separately labeled and specified before running.
6. Hand frozen artifacts to independent evaluator. Do not revise controller after receiving scores; a new attempt is a new labeled experiment.

## Evaluation protocol

Record 6001 samples including t=0 and t=30 at 200 Hz. Log named joint positions and commands, applied torques, joint limits, base position and quaternion (WXYZ), link positions and quaternions, contact body names and forces, foot contact flags, and reset flags. Validate shapes, finite values, timestamps, quaternion norms and joint ordering. Save raw NPZ telemetry. Rendered frames must be chronological.

Physical validity: no fall (base height below 0.11 m or tilt exceeding 100°), forbidden contact force above 5 N, hard joint-limit violation beyond 0.001 rad, effort-limit violation beyond 0.01 Nm, or unexpected reset during the trial. Rear calf contacts are exempt from the transient forbidden-contact check, but all non-foot forces must be at most 1 N during the hold interval. Foot contact is force above 1 N; all four feet must support the accepted reference poses during hold. Over 5–30 s, maximum base drift from t=5 must be at most 0.05 m, maximum quaternion angular change from t=5 at most 5°, and maximum per-frame joint RMS deviation from hold median at most 0.1 rad. Report each check independently.

Independent geometry evaluation: compare measured joint positions, base height, full quaternion angular error (shortest rotation), link positions and feet against the private measured reference at t=27 s. Report hold-interval joint RMSE, height MAE, orientation MAE, link and foot RMSE (remove horizontal base translation only; retain height and orientation), and world-space errors separately. Also report snapshot metrics at t=27 separately.

For this prospective replication, define success before running: full physical validity AND acquisition by t=5, with joint RMSE per frame ≤0.15 rad, height error ≤0.02 m, orientation error ≤10°, correct support and no hard violations maintained continuously through t=30. Report acquisition time and number of successful final trials. A visually plausible result without independent geometry is UNVERIFIED, not a pass. These thresholds derive from the earlier exploratory evaluator; the prospective requirement makes them explicit. Do not change them after seeing results.

## Persistent artifacts and recovery

Create `sessions/session_MODEL_TIMESTAMP/` containing:

- `environment.json`, `config.json`, `reference_manifest.json`, `controller/` and reproducible launch commands;
- `trials/ID/` with controller snapshot, telemetry, four images, checks, stdout/stderr and candidate metadata;
- `decisions.jsonl` (concise decision summaries, not private chain-of-thought), `resource_ledger.jsonl`, `state.json` and `PROGRESS.md`;
- `frozen/` with controller source, parameters and hashes;
- `final/SEED/` with telemetry, four images, video and checks; `FINAL_REPORT.md` and `results.json`.

Update state atomically after each trial. Include current phase, next action, candidate IDs, selected controller, consumed budgets and completed/failed jobs. On interruption resume from the recorded state; do not restart completed trials or reset budgets. Keep a concise human-readable progress log. Stop and ask only for essential permissions, missing inputs or environment changes. Do not request human controller design assistance.

## Final report

State PASS, FAIL, UNVERIFIED or BLOCKED for each pose and overall primary P04 task. Include model/provider/version, harness, simulator and asset versions, all observation permissions, controller algorithm, resource consumption, development history, final results per seed, target-versus-result side and oblique images, failure analysis, deviations from protocol and reproduction commands. Distinguish visual judgments from measured facts. Report whether the agent independently solved the task without training. Package the artifacts for the operator. Do not claim real-robot safety or transfer from simulation.

Begin with preflight now.
