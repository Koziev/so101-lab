# Experiment 16: the wrist camera as the policy's third image

Experiment 15 found that the policy does not align the wrist roll with the object's faces: its roll at the end of
the approach is unrelated to the object's orientation, and its grasp barely turns the wrist. Cubes turned more
than 30° are then grasped across their diagonal and fail. From the two fixed cameras the object's orientation
relative to the jaws is a small cue; from the wrist camera, the jaws and the object's faces are in the same picture.
Experiment 16 renders the wrist camera, records a new dataset with it and trains SmolVLA with three images.

Code changes are against exp15; everything else (commands, expert, chains, evaluation) is unchanged.

## Wrist camera image (`simulator/so101_sim/wrist_view.py`)

- **Pose:** the hand-eye calibration in the setup's `wrist_mount.json` (`R_cam2gripper`, `t_cam2gripper_m`, OpenCV
  axes), carried by the physical robot's `gripper_link`, the same transform that places the camera's mount and board
  on the arm since exp14.
- **Intrinsics:** `wrist_calib.json` (K, k1, k2 at 1280 × 720), searched in the setup folder, then at the path that
  `wrist_mount.json` names (`wrist_calib`); otherwise the values of the 11 Nov 2026 calibration of the
  HBV-W202012HD (fx = fy = 1291 px, 52.7° × 31.2°). Rendered at 640 × 360 (`--wrist-size`), K scaled to it.
- **Lens distortion:** the pinhole image is rendered on a slightly larger canvas and resampled through k1, k2.
- **Look:** the arm and objects get the episode's look of the stereo images (arm level and tint, painted jaw tips,
  gain, white balance, blur, noise), plus the wrist camera's own exposure (×0.8–1.2) and white balance (± 3 %) per
  episode. The background is the simulator's board, desk and backdrop with their per-episode textures, not the
  real cell's photograph: that picture is taken from the fixed camera and cannot be reprojected to a moving one.
  This is the main expected gap between the simulated and the real wrist image.
- **Near plane** 6 mm, beyond the lens barrel's front: the camera's own board and frame do not appear; the jaws do.

`common.make_env(..., wrist_view=True)` attaches it (sim v14 only); `env.observe()` then returns
`images["wrist"]` after the stereo pair.

## Recording, export, training, evaluation

| Stage | Change |
|---|---|
| `dataset/record_commands.py` | `--wrist-camera` (default on; `--no-wrist-camera` for the old two-camera layout), `--wrist-size 640x360`. Episodes get a `wrist/` folder; `meta.json` has `cameras` and `wrist_camera` (size, K, distortion, field of view, calibration source, mount transform). |
| `dataset/export_lerobot.py` | Cameras taken from the recording (`observation.images.wrist`, its own size); all episodes must have the same cameras. `--cameras left,right` exports a control without the wrist camera. |
| `training/train_approach.sh` | `WRIST=1`: `observation.images.wrist` becomes SmolVLA's `camera3` and `empty_cameras=0` (before: `camera3` empty). |
| `evaluation/eval_commands.py`, `eval_sequence.py` | `--wrist-camera`: render the wrist camera and map it to `observation.images.camera3`. Only for policies trained with it: an exp14/15 policy was trained with a blank `camera3`. Videos show left \| right \| wrist. |
| `dataset/preview_raw.py` | Previews show every recorded camera. |
| `tools/check_wrist_v16.py` | Contact sheets of the three images during approach and grasp, the target's position in the wrist image, the jaws' share of it, the render cost, and a real frame next to a simulated one. |
| `run_v16.sh` | Stages as run_v14.sh, TAG `v16*`, wrist camera everywhere; `export_nowrist` and `NOWRIST=1` for the control. |

## Dataset v16a (from scratch)

`NUM_PER_COMMAND=approach=500,grasp=500,lift=150,lower=150,release=150` (1,450 episodes), the default of
`run_v16.sh record`. Chains as in exp15:

| Command | Episodes | Variants |
|---|---|---|
| approach | 500 | from rest, workspace (50 %) or near (12 %) starts |
| grasp | 500 | after a clean approach ~250, after a rough approach ~250 (v15b ranges: 0.3–3.0 cm across, roll anywhere in ±45° cubes / ±30° prisms) |
| lift | 150 | holding ~105, empty ~45 |
| lower | 150 | holding ~105, empty ~45 |
| release | 150 | low ~105, lifted ~45 |

A seed cycle in proportion to the totals interleaves the commands (seed → command is deterministic, so an
interrupted recording resumes). About 5 % of the episodes are held out by a hash of the seed.

Three images per recorded step instead of two: recording takes longer and uses about 1.5 times the disk per
episode (`check` prints the render time per step with and without the wrist camera).

## Order

```bash
export SETUP=setups/2026-11_12v_stereo28mm_wrist TAG=v16a
./run_v16.sh check            # look at outputs/check_wrist_v16/sheet_*.png before recording
./run_v16.sh smoke            # 2 episodes per command; outputs/smoke_v16/preview/*.mp4
./run_v16.sh record           # 1,450 episodes
./run_v16.sh preview
./run_v16.sh export
./run_v16.sh train            # EPOCHS=5 by default
./run_v16.sh eval
SEQUENCE=approach,grasp ./run_v16.sh sequence     # wrist roll and grasp by roll error (tools/sequence_report.py)
# control, same episodes without the wrist camera:
./run_v16.sh export_nowrist && NOWRIST=1 ./run_v16.sh train && NOWRIST=1 ./run_v16.sh eval
```
