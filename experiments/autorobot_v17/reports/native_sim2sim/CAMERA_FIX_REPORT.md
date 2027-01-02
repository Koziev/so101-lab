# CAMERA FIX REPORT — V17-SIM2SIM-C01 (revision camera-fix-1)

## Bug and fix
- **Found in `autorobot_v17/sim2sim/video.py`:** MuJoCo free-camera elevation sign was inverted and azimuth was 180° opposite. With positive computed elevation the camera was placed below the look-at point (through the floor).
- **Correct MuJoCo convention (verified empirically against `Renderer.scene.camera`):**
  `camera_pos = lookat + distance * (-cos(el)cos(az), -cos(el)sin(az), -sin(el))`.
  Therefore `el = -asin((eye_z-target_z)/distance)` (negative = above look-at) and `az = atan2(-v_y, -v_x)` for desired eye-target vector `v`.
- **World-up tracking camera restored:** `NativeCameraTracker.camera_pose` uses yaw-only horizontal heading/left vectors and explicit world `+Z` for up/look-up offsets (`behind=2.5 m`, `side=1.4 m`, `up=1.2 m`, `look_forward=0.10 m`, `look_up=0.15 m`), never body-local vertical.
- **Per-frame safety check added:** every rendered frame reads actual `Renderer.scene.camera[0/1].pos`, verifies stereo midpoint matches requested eye (<1e-4 m) and both stereo eyes remain above ground; per-frame audit tracks saved under `camera_tracks/`.

## Pre-full-video verification
- `test_frames/` contains 4 standing orientations (yaw 0°, +90°, 180°, -90°), fallen back and fallen side-right frames, plus `standing_orientations_contact_sheet.png`.
- Test frames: all above ground, min actual stereo-eye z = 1.257 m, max position error 1.1e-7 m, elevation -19.57° (above look-at).
- `preview_2s_standing.mp4` (61 frames, 2.033 s, 1280×720@30fps H.264 yuv420p, verified) recorded before full re-records; camera min z 1.460 m, all above ground.

## Re-recorded primary videos (same closed-loop implementation)
Saved separately in `output/V17-SIM2SIM-C01/videos_camera_fixed/`:
| Case | Video | Frames / duration | Outcome (unchanged vs original) | Camera min z | Max position err |
| --- | --- | --- | --- | ---: | ---: |
| back_171003 | `back_recovery_full_sequence.mp4` | 2171 / 72.367 s | `benign_timeout_not_ready` / `keep_pose_timeout_not_ready:13_pose_sit_final` | 1.257 m | 2.32e-07 m |
| side_right_171022 | `side_right_171022_full_sequence.mp4` | 1201 / 40.034 s | `benign_timeout_not_ready` / `recovery_timeout_not_stable_guard` | 1.281 m | 1.22e-07 m |
| side_left_171011 | `side_left_171011_full_sequence.mp4` | 2223 / 74.100 s | `success` / `END` | 1.307 m | 2.32e-07 m |

## Verification that physical behavior is unchanged
- Episode outcomes, segment success/durations/failure causes, final state snapshots and retry budgets are identical for all three cases.
- Archived physical trace fields (87 fields per case: q, dq, quat, root pose/velocities, applied/requested targets, actor actions, contacts/forces, flags, WALK/pose metrics) are bit-exact equal to the original rendered runs (max abs diff 0.0, NaN matches NaN).
- Per-skill camera audit across recovery, stabilization, walking and posing: all frames above ground; elevation constant -19.57° (camera above look-at); see each `comparison_*.json` `camera_summary.by_skill`.
- Original experiment artifacts preserved: all 116 original output files and 3 original config files unchanged (see `camera_fix_manifest.json`); original `videos/` and `videos_runs/` untouched. Only source file intentionally changed is `autorobot_v17/sim2sim/video.py` (before/fixed hashes and diff preserved in this directory); new helper `camera_fix_rerecord.py` added.
- No policies, Scheduler, physics parameters, actuator settings, initial states, success criteria or models were modified or retrained.
