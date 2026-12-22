# AutoRobot v6 — F3 demo recording report (chase camera)

## Recommended blog video

- **Path:** `output/F3_DEMO/videos/continuous_sokoban_seed600_demo.mp4`
- **Source (unedited original):** `output/F3_DEMO/episodes/seed600_attempt4/video_chase.mp4`
- **Real duration / format:** **136.567 s**, 4097 frames, 1280×720, 30 fps, H.264 (`libx264`), `yuv420p`, `+faststart`, full decode OK; video SHA-256 `239ed00f8405c799669ea4f4a823c4ea85fab2d226a8d2c6fc1f01d06b3ae24a`.
- **Scene / seed / attempt:** exact stored `full_demo` scene, **seed 600**, demo recording **attempt 4** (`f3_demo_full_demo_seed600_attempt4`), 15 obstacles / 5 crates / 5 parking cells. Simulation ended at **136.54 s** simulated time (last captured frame 136.52 s; no 60 s or frame-count cap).
- **Verified parking:** independent unchanged verifier recorded **`parking_verified` at t = 41.74 s** for **`crate_00` → `target_00`**, margin **0.04262 m**. This parking remained verified/retained at termination. A second independent `parking_verified` event occurred at **t = 130.32 s** for **`crate_04` → `target_04`**, margin **0.07875 m**; it stayed verified until **136.42 s**, when the parking condition was lost (`condition_lost`) as the robot moved into contact during disengagement.
- **Final parked count:** **1 / 5** independently verified retained (`crate_00 → target_00`); geometric occupancy **2 / 5**.
- **Terminal status / safety:** `FAILED_SAFETY`, reason `unauthorized_crate_contact`, safety violation **true** at the natural stop (**136.52–136.54 s**) during disengagement after the second crate was parked. **No attempt in this bounded set reached a normal no-safety terminal state** (e.g. `DEAD_END_SUSPECTED` with 1/5 retained). Attempt 4 is the best actual footage: it is the only attempt retaining final verified parking and it also captures a second complete push-and-park event; the terminal safety flag is explicitly reported, not hidden. This is **not** a complete 5-crate Sokoban solution.

## Camera implementation

- The existing selectable robot-relative chase camera was reused unchanged:
  - `--video chase` through `scripts/f3_worker.py` / `F3VideoRecorder` (`chase_camera` in `F11VideoSceneCfg`).
  - Config already in `configs/f3_protocol.json` (`cameras.chase`): eye offset `(-2.3, -1.55, 1.9)` m, target offset `(0.35, 0.0, 0.28)` m, 16 mm focal length, 1280×720/30 fps. This matches the earlier F1.1/F2/F2-R chase conventions.
  - Translation/yaw follow uses measured robot root pose; horizon remains level (no gait roll/pitch coupling).
- **Recording-only addition:** new script `scripts/f3_demo_record.py`. It launches the existing unchanged `scripts/f3_worker.py` on the stored `output/F3/configs/scenes.json` `full_demo` scene, isolates all outputs/ledger/logs under `output/F3_DEMO/`, asserts frozen historical hashes before each attempt, and enforces the cumulative GPU cap. No existing source, config, policy, controller, physics, parameter, command, safety or success-criterion file was modified; the fixed full-arena camera option remains unchanged.
- **Reusable CLI command:**
  ```bash
  cd ~/polygon/autorobot_v6
  source scripts/env.sh
  source /home/inkoziev/anaconda3/etc/profile.d/conda.sh
  conda activate env_isaaclab
  python scripts/f3_demo_record.py --attempt <N> --video chase --max-duration-s 600
  ```
  (Each attempt uses a fresh attempt number/episode ID/output directory and never overwrites historical or prior demo files.)

## Framing verification

Extracted frames from the selected recording were inspected at initial approach (1 s, 15 s), active push (30 s, 38 s), first parking/verification (41.74–42 s), navigation to the next crate (60 s), second push (120 s), second parking (130.32–132 s) and terminal stop (136 s). The robot’s full body and legs are clearly visible and well sized, the crate is large in frame, the blue parking cell is visible during approach and arrival, the horizon is stable/level, and there is no wall/obstacle occlusion or clipping. No camera adjustment was needed.

## Attempts and GPU accounting

All 6 attempts used the identical stored seed600 scene, frozen exp006 checkpoint, F3 controller/config, and simulation/control timing; only the camera view differed from the fixed recordings. Unsuccessful raw attempts remain separately under `output/F3_DEMO/episodes/seed600_attempt{1,2,3,5,6}/` (only attempt 4 is in `videos/`).

| Attempt | Sim end (s) | Status / reason | Final parked | Geom occ | Safety | Parking verified events (t s) | Wall GPU (s) |
|---:|---:|---|---:|---:|---|---|---:|
| 1 | 52.96 | FAILED_SAFETY / unauthorized_crate_contact | 0/5 | 1/5 | yes | 43.62, 50.38 (`crate_00`→`target_00`, both lost) | 57.0 |
| 2 | 50.66 | FAILED_SAFETY / unauthorized_crate_contact | 0/5 | 1/5 | yes | 35.94, 40.54, 50.30 (`crate_00`→`target_00`, lost) | 56.6 |
| 3 | 43.96 | FAILED_SAFETY / unauthorized_crate_contact | 0/5 | 1/5 | yes | 37.16 (`crate_00`→`target_00`, lost) | 49.4 |
| **4 (selected)** | **136.54** | **FAILED_SAFETY / unauthorized_crate_contact** | **1/5** | **2/5** | **yes** | **41.74 (`crate_00`→`target_00`, retained); 130.32 (`crate_04`→`target_04`, lost 136.42)** | **116.2** |
| 5 | 42.24 | FAILED_SAFETY / unauthorized_crate_contact | 0/5 | 1/5 | yes | 35.98 (`crate_00`→`target_00`, lost) | 48.1 |
| 6 | 42.12 | FAILED_SAFETY / unauthorized_crate_contact | 0/5 | 1/5 | yes | 35.80 (`crate_00`→`target_00`, lost) | 48.3 |

- Historical F2+F2-R+F3 GPU used before demo: **1.816206 h** (verified from frozen ledgers/state; remaining allowance 0.183794 h = 661.7 s).
- Demo recording worker wall time (6 owned single-GPU subprocesses, RTX 5080 by physical UUID): **375.7 s = 0.104355 h**.
- Cumulative F2+F2-R+F3+demo: **1.920561 / 2.0 h**; remaining **0.079439 h** (286.0 s). No extra GPU work, RL, Visual Critic or paid simulator API calls.
- Ledger: `output/F3_DEMO/resource_ledger.jsonl`; worker logs: `output/F3_DEMO/logs/`; per-attempt metadata: `output/F3_DEMO/episodes/seed600_attempt*/`.

## Verification and provenance

- `output/F3_DEMO/manifest.json`: selected video metadata, all attempt outcomes, hashes, frame count/duration, telemetry timing checks, GPU accounting and frozen verification.
- `output/F3_DEMO/video_verification.json`: ffprobe/decode results and frame/telemetry timing checks (4097 declared = 4097 probed frames; strict sim-time increase and monotonic capture wall times; last frame 136.52 s vs episode sim end 136.54 s).
- `output/F3_DEMO/frozen_verification.json`: 25 historical recorded file hashes in `output/F3/configs/hashes.json` and 25 provenance-checked immutable files verified unchanged, including policy checkpoint SHA-256 `279c770cea9004c9eaa2db4df861b7624f1d0098e276fdedf5b6fd8f10f82cd1`, protocol SHA-256 `b6ce46be5c825ae8fd19bd23b042c5f36fb4cc3b6933e36ad62d1c274d6da687`, stored `scenes.json` SHA-256 `d5a86fcdf2d34d35600b409854bed813182ea51a6e9422bedb810aeda80f1284`, and all frozen F3/F2/F2-R source/config hashes.
- Policy, controller, navigation, manipulation skill, scene layout, physics/collision parameters, commands, safety termination and success criteria were **not modified**. Historical `output/F3/` artifacts and state were **not modified**; all new work is isolated under `output/F3_DEMO/` plus the new recording-only script `scripts/f3_demo_record.py`.
