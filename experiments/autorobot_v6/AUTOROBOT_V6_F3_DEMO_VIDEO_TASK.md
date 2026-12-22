# AutoRobot v6 — F3 demonstration video (recording only)

## Objective

Work in `~/polygon/autorobot_v6`. Add a reusable robot-following chase
camera for demonstration videos, then record **one blog-quality MP4**
of the existing full Continuous Sokoban scene, **seed 600 (full_demo)**,
in which Go2 physically pushes a crate into a blue parking cell.

This is a recording task, not a new experiment or a controller-improvement
task. Do not retrain, tune or change the locomotion policy, navigation,
planner, manipulation skill, scene layout, collision/physics parameters,
success criteria, commands, safety termination or task algorithm. Do not
change any software or system configuration outside this project.

## Existing evidence

Read `output/F3/README.md`, `REPORT.md`, the episode records and frozen
source/config manifests. The completed full_demo seed600 attempts 2 and
5 independently verified one crate parked, with no safety violations.
Attempt 5 ended at 51.6 s simulated time with 1/5 parked; attempt 2 at
49.6 s. The randomized seed700 episode actually terminated at 65.9 s
because of unauthorized contact during restaging, not a one-minute
recording cap, and did not verify any crate parked.

The human has confirmed using the demonstrated seed600 scene instead of
700. Use the exact stored full_demo seed600 scene (15 stationary
obstacles, 5 crates, 5 parking cells). Do not regenerate or simplify it.
Use the final frozen exp006 checkpoint and F3 controller/configuration.
Do not attempt to replay a historical video from an overhead crop or
invent missing physics. If a truly complete saved rendering-state
recording already supports camera-only replay, it may be used, but only
if verified to reproduce the actual historical physical trajectory.
Otherwise record a new real execution. The same seed need not reproduce
the identical contact outcome in Newton, so bounded recording retries
are authorized.

## 1. Add a chase/demo camera

Inspect the existing F3 recorder and previous AutoRobot v5/v5.1/v5.2
robot-following camera implementation (read-only; do not modify those
projects). F1.1/F2 also used a chase view. Prefer reusing established
camera conventions over designing a new recorder.

Keep the existing fixed full-arena camera option unchanged. Expose a
new selectable view, e.g. `--video chase` or `--video demo`, using the
actual current CLI conventions. If the project already supports a
suitable chase mode, reuse it. Make this a persistent reusable option
for future demo recordings.

Camera requirements:
- Third-person view attached virtually to the robot's body position,
  slightly behind and to one side, with the robot's full body and legs
  visible and reasonably large in the frame.
- Compute view relative to the robot's measured heading; follow
  translation and yaw while maintaining a level, stable horizon.
  Avoid coupling full camera roll/pitch to the walking gait.
- Aim slightly forward, framing both robot and the crate it is
  approaching/pushing, including the blue parking cell at arrival.
- Use the earlier chase camera's offsets/lens as a starting point.
  F1.1 used robot-relative eye offset roughly (-2.3,-1.55,1.9) m,
  target offset (0.35,0,0.28) m and 16 mm focal length; check actual
  frame conventions. Adjust camera position, aim or FOV only if needed
  to obtain a sufficiently close shot. These numbers are suggestions,
  not new controller parameters.
- Check representative captured frames for visibility, excessive
  distance, clipping or wall/obstacle occlusion. If necessary use a
  simple camera-only adjustment to avoid obstruction; no change to
  scene/robot state. Mild camera-only smoothing is acceptable.
- Do not use the overhead camera as the primary blog view.

Prefer a recording-only adapter/new script or a minimal change isolated
to camera/recorder selection. Preserve original historical F3 source
snapshots, hashes, configs and evaluation artifacts; verify that no
policy/control/physics code has changed. If a shared runner must be
edited to add the camera option, document exactly the recording-only
diff and keep frozen benchmark entry points working. Do not change
simulation timestep, policy control rate, action/observation timing,
episode logic or success criteria.

## 2. Record seed600

Use the project's existing environment and worker/campaign conventions:
```bash
cd ~/polygon/autorobot_v6
source scripts/env.sh
source /home/inkoziev/anaconda3/etc/profile.d/conda.sh
conda activate env_isaaclab
```

Use RTX 5080 selected by existing physical UUID. Do not use RTX 3090.
Inspect actual CLI help and add only the camera/recording option if
needed. The existing reproduction command is

```bash
python scripts/f3_campaign.py run-scene --scene full_demo --video fixed --max-duration-s 600
```

The new command should be equivalent except for the chase camera and
a separate recording attempt/output location. Use the exact predeclared
seed600 scene and original 600 s simulation cap (or its existing
stored equivalent); preserve all normal earlier terminal conditions.
Ensure capture is not capped at 60 s or a fixed frame count shorter
than the simulator run. Record from initial approach through actual
pushing, crate parking verification and the normal subsequent stop.
A valid video may be shorter than a minute if it genuinely captures
parking. Do not artificially delay, extend an unsafe episode or
create freeze frames to increase duration.

Goal: final or explicitly observed independent verification of at
least one crate inside a parking cell, preferably retained at normal
termination with no subsequent safety violation (as in seed600 attempts
2/5). Verify full rotated crate footprint, stationarity and
disengagement with unchanged verifier. Select the first suitable
successful recording; no need to solve the remaining four crates.
A run ending normally in DEAD_END_SUSPECTED after parking 1/5 is fine.
Do not falsely label it a complete Sokoban solution.

If seed600 produces a different physical outcome, make a small bounded
number of fresh attempts using identical policy, source/config and
initial scene (up to 6 total, stop after the first suitable result, or
earlier if budget insufficient). Each attempt receives a separate ID,
log and unedited original; no overwriting historical files. Do not tune
the controller to obtain a better video. If none meets the criteria,
report that honestly, identify the best actual footage and stop.

## 3. Video output and verification

Record 1280x720, 30 fps, H.264 MP4, yuv420p; use existing encoder,
camera update and timestamp infrastructure. Ensure MP4 is browser
compatible (fast-start metadata if supported by existing ffmpeg).
Full chronological recording, no splicing different executions,
no speeding up or artificial reconstruction. No music, overlays or
titles required. Record just the selected chase view to conserve
resources.

Keep demo results isolated from the frozen F3 evaluation, under
`output/F3_DEMO/` (or clearly separate `output/F3/demo/`).
Provide exactly one recommended blog video at:

    output/F3_DEMO/videos/continuous_sokoban_seed600_demo.mp4

Keep unsuccessful raw attempts separately, not as blog deliverables.
Record seed, scene/config and policy/controller hashes, original
episode ID, actual frame count, duration, simulation end time, parking
verification timestamp, crate/target IDs, final parked count, terminal
status and safety flags. Check actual video frames near initial
approach, active push and verified parking; confirm the entire
parking event is captured. Run existing video verification/decode
checks and compare timestamps to measured telemetry. Do not claim a
successful parking event based solely on a visual impression.

## 4. Budget and stop

Remaining previous cumulative GPU allowance is 0.183794 h (~11 min);
verify ledger and use the lower actual remaining value. Conservatively
account the recording workers' GPU process wall time; do not exceed
the cumulative 2 h cap. No extra RL, Visual Critic or paid simulator
API calls. One owned GPU process at a time; report brief progress and
cleanup. Stop as soon as one suitable blog video exists.

Write a short `output/F3_DEMO/REPORT.md` and manifest (plus attempt
logs, GPU accounting and exact reusable CLI command). In final console
summary provide the precise video path, real duration, the timestamp
of verified parking, seed/attempt, final parking count, and confirmation
that the policy/controller/physics and historical results were not
modified. If unsuccessful, state the actual stop reason and do not
substitute other scenes or claim a solution.

Start now: implement the camera-only addition, verify its framing,
record the demonstrated seed600 scene, and stop after one suitable
recording.
