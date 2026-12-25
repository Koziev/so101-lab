# Reports, videos and reproducibility artifacts
**Reusable specification v1.0**

## Per experiment / ablation

Each measured training configuration has its own output directory and **aggregate REPORT.md**, even if terminated or negative, and a per-seed REPORT.md. Diagnostic-only experiments have their own REPORT.md, findings, checkpoint/trace manifests and artifacts; they do not train fresh policies unless explicitly defined as training arms.

Example:
```text
output/
  d001/REPORT.md
  exp001/
    REPORT.md
    seed45/
      REPORT.md
      config/
      checkpoints/
      logs/
      evaluation/
      traces/
      plots/
      videos/
        movement.mp4
        movement_provenance.json
        movement_verification.json
        movement_motion_metrics.json
        movement_contact_sheet.png
    seed46/...
    seed47/...
  comparison/
    comparison_table.csv
    comparison_table.json
    training_curves.png
    selection_dev.json
```

Per-arm and seed reports include hypothesis/sole change, source and exact compatibility differences, relevant literature, complete actual training configuration and code references, seeds/RNG scopes, actual horizon/optimizer steps/interactions, compute/timing, training curves and reward components, force/gait/functional/safety metrics, development and holdout results with denominators, failures, videos and reproducible train/evaluate/record/resume commands. Save effective agent/env configs including inheritance, manifest of resolved parameters and source/asset/checkpoint hashes, checkpoints (all periodic and selected), original logs, raw bounded traces, plots and video provenance. Preserve all unsuccessful attempts separately and ensure an independent reader can reproduce what was actually executed without relying on the agent's chat context.

## Mandatory visual evidence (three videos per training configuration)

Record **three movement videos per ablation**, one for each of the three separately trained random seeds. Each recording also uses the distinct prespecified evaluation seed set assigned to that training seed. Use exactly the same training-seed-to-recording-case pairing across compared arms; no scene or seed replacement because it produced an unattractive result. Always retain a failed, stationary or fallen robot in its original full-duration scene.

For ordinary arena locomotion, each mandatory movement.mp4 uses the common declared endpoint policy and combines:
- 20 s full arena test from the assigned map/start seed (600 frames at 30 fps), following from slightly elevated rear/side angle;
- 28 s gait diagnostic (840 frames), four labeled 7-s segments: straight_slow, straight_fast, turn_CCW, turn_CW as defined by the original evaluator/recorder (these are curved walking diagnostics, not finite-angle TURN tests).

Use the inherited camera positions/timing within each segment, visibly label the legitimate scenario resets between diagnostic episodes, use real-time playback, 1280×720 @30 fps H.264/yuv420p; all four feet should remain visible. Join full segments without changing playback speed or trimming bad behavior; 48 s / 1440 frames total if the inherited 20/28-second clips are exact. No audio required. Preserve component source clips if generated for provenance, but the three joined videos are the required user-facing videos. If the installed recorder requires another compatible encoding, document, verify and retain all clips. Optional additional comparison footage at model_500 or a distinct dev-selected checkpoint may be produced under the same cap only if required deliverables are secured; label checkpoints and do not replace mandatory videos.

Save provenance sidecar with checkpoint hash, saved index/actual interactions, training seed, complete evaluation/recording scenario seeds, camera/encoding, commands, actual displacement/stationarity/velocities, fall/tilt/cell metrics. Verify decode, frame count, duration and segment boundaries with existing verifier/ffprobe. Contact sheet and synchronized motion/force evidence should identify defects. A successful decode is not an independent visual-quality rating.

## Campaign-level artifacts

Maintain throughout work, in the designated workspace:

- README.md: preserve original launch guide; add real reproducible commands, artifact map and final status (name a separate RUN_README.md if preferable).
- PROGRESS.md: concise current operation, active/no worker, elapsed budget, status of each seed, last finding, pending next action and exact paths.
- EXPERIMENT_LOG.md: chronological decisions, hypotheses, command lines, changes, failures, quantitatively/qualitatively observed results and rationale.
- state.json: atomic resumable state, frozen manifest/config hashes, completed/active jobs, checkpoint/seed counters, budgets, pending action, timestamps and explicit stop reason.
- resource_ledger.jsonl: all charged GPU jobs including failed/interrupts, process identity/times, return code, owner arm, budget, paths.
- RESEARCH_SOURCES.md, COMPONENT_PROVENANCE.md, REPRODUCTION_AUDIT.md: verified sources, recovered engineering baseline, precise changes and reuse decisions, installed versions, hashes, limitations. Include symmetry-transform audit and checkpoint diagnosis when those are active.
- Frozen resolved configs/ protocols, scenario manifests, seed maps and source hashes.
- output/comparison/: matched seed × checkpoint table in CSV/JSON; plots of tracking, reward, load/stance/asymmetry, stage/actual command exposure and failures; reference comparisons, development-only selection hash, holdout outcomes, video verification summary.
- FINAL_REPORT.md: concise executive decision, per-arm/seed aggregate results, actual funding use, limitations, which models (if any) qualify, exact locations of reports/videos/checkpoints and status/stop/resume/next recommended action. Negative results are valid. Do not claim unrun experiment success.

Provide one obvious command for status and one for resuming an interrupted authorized campaign, with no background process left behind at completion. Keep all filenames and locations clear. Do not rely on the current ChatGPT/OpenCode conversation remaining available.
