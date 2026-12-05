---
date: 2026-12-05
categories:
  - Project
  - Lab notes
tags:
  - SO-101
  - SmolVLA
  - PyBullet
  - imitation learning
  - vision-language-action
  - wrist camera
  - sequential manipulation
---
# Experiment 16: adding the wrist camera and composing manipulation skills

## Goals

Experiment 15 exposed a specific visual limitation. SmolVLA could execute the five atomic commands—approach, grasp, lift, lower and release—but it did not reliably align the wrist roll with the faces of cubes and hexagonal prisms. The wrist roll at the end of approach was largely unrelated to the object's orientation, and the grasp command barely corrected it. For cubes turned by more than 30°, the jaws could close across the diagonal and fail.

The fixed stereo cameras see the object and gripper from a distance. The relative orientation of the jaws and the object's faces is only a small cue in those images. The wrist camera provides a more direct view: the jaws and the object are visible together.

Experiment 16 introduces that wrist view as the policy's third image input. It also tests whether increasing the training set and training budget improves the five commands, and—most importantly—whether the learned commands compose into a complete **approach → grasp → lift** trajectory.

All results in this post are from the simulator. The videos below show simulated episodes; the policy was not evaluated on the physical arm.

Code: [experiments/exp16](https://github.com/Koziev/so101-lab/tree/main/experiments/exp16).

## Main change: the wrist camera becomes camera3

The robot already carried a wrist camera, and the simulator had represented its physical mount. Until this experiment, however, the policy received only the two fixed stereo images; its third camera input was blank.

Experiment 16 renders the wrist camera using the setup's hand-eye calibration and camera intrinsics, and supplies its image to SmolVLA as `observation.images.camera3`. The two stereo images remain unchanged.

The wrist image is rendered at 640 × 360. Its pose follows the calibrated camera-to-gripper transform, and its lens distortion is applied using the calibration parameters. The episode's appearance randomisation is shared with the stereo images, with additional wrist-camera exposure and white-balance variation.

The resulting policy input contains:
- the left fixed-camera image;
- the right fixed-camera image;
- the wrist-camera image;
- the six servo readings;
- the natural-language command.

This is the key difference from experiment 15. The command definitions, expert, command chains and evaluation logic otherwise remain based on the previous experiment.

One simulation-to-reality limitation remains: the wrist-camera background is rendered from the simulator's board, desk and backdrop textures. The real cell's fixed-camera photograph cannot be reprojected consistently into a moving wrist-camera view.

## Datasets: v16a and v16b

### v16a: first dataset with three cameras

The v16a dataset was recorded from scratch with the wrist camera enabled. It contains 1,450 episodes:

| Command | Episodes | Variants |
|---|---:|---|
| Approach | 500 | Rest, workspace and near-goal starts |
| Grasp | 500 | Approximately half after clean approaches, half after rough approaches |
| Lift | 150 | Holding an object / empty gripper |
| Lower | 150 | Holding an object / empty gripper |
| Release | 150 | Low / lifted release |
| **Total** | **1,450** | |

The rough-approach grasp examples extend the idea from experiment 15: the grasp policy sees imperfect starting states instead of learning only from an ideal approach. Across-approach offsets range from 0.3 to 3.0 cm; wrist-roll variation spans ±45° for cubes and ±30° for prisms.

The dataset preserves the five command types and the chain-based preparation of their starting states. About 5 % of the episodes are held out by a deterministic hash of the seed.

### v16b: doubling the training data

The first evaluation showed that the added camera alone did not remove the performance bottleneck. We therefore increased the recording budget, giving more examples to the two most data-hungry commands—approach and grasp—and expanding the remaining commands as well.

The v16b generation quotas were:

| Command | v16a | Additional v16b quota | Combined target |
|---|---:|---:|---:|
| Approach | 500 | 1,000 | 1,500 |
| Grasp | 500 | 1,000 | 1,500 |
| Lift | 150 | 200 | 350 |
| Lower | 150 | 200 | 350 |
| Release | 150 | 300 | 450 |
| **Total** | **1,450** | **2,700** | **4,150** |

The exported combined dataset contained 2,650 raw episodes, 2,513 training episodes and 137 held-out episodes. The exported count is lower than the nominal quota sum because the quota is a generation target, not a guarantee that every attempted episode becomes a valid exported sample.

This is a substantial increase in training data, with a deliberately higher allocation to approach and grasp.

## Model and training

Both variants fine-tune `lerobot/smolvla_base` using the three camera images, servo state and command instruction. The setup uses 50-action chunks.

The principal checkpoints are:

- **v16a:** `outputs/train/smolvla_commands_v16a/checkpoints/last/pretrained_model` (5 epochs).
- **v16b:** `outputs/train/smolvla_commands_v16b/checkpoints/last/pretrained_model` (5 epochs).

We also ran a two-epoch v16a ablation. It performed worse than the five-epoch v16a model across the command categories. This does not support the idea that the initial results were simply caused by training too long; in this setup, reducing the training duration hurt performance.

The comparison between v16a and v16b changes dataset volume and composition together. It is therefore evidence for the benefit of a larger, differently balanced dataset, not a perfectly isolated causal test of dataset size alone.

## Independent command evaluation

We first evaluated each command separately, using the established command evaluator. For each test episode, the simulator and preceding command chain prepare the start state; the learned policy then executes the command being evaluated. This measures the individual skills from controlled, expert-prepared starting states.

The evaluation includes T0, T1 and held-out splits. The results below aggregate all three splits.

### v16a versus v16b

| Command | v16a, 5 epochs | v16b, 5 epochs | Change |
|---|---:|---:|---:|
| Approach | 35/85 (41.2%) | 65/109 (59.6%) | **+18.4 pp** |
| Grasp | 67/80 (83.8%) | 93/108 (86.1%) | +2.4 pp |
| Lift | 45/48 (93.8%) | 48/51 (94.1%) | +0.4 pp |
| Lower | 34/46 (73.9%) | 42/47 (89.4%) | **+15.4 pp** |
| Release | 32/48 (66.7%) | 50/60 (83.3%) | **+16.7 pp** |

The clearest improvement is in approach: its success rate rises by 18.4 percentage points, from 41.2% to 59.6%. Lower and release also improve substantially. Grasp and lift were already strong and remain at approximately the same high level.

Approach improvement appears across all three splits:

| Split | v16a | v16b |
|---|---:|---:|
| T0 | 10/28 (35.7%) | 17/28 (60.7%) |
| T1 | 12/29 (41.4%) | 18/29 (62.1%) |
| Held-out | 13/28 (46.4%) | 30/52 (57.7%) |

The held-out sample sizes are not identical, so these numbers should not be treated as a strictly paired comparison. Still, the improvement is not confined to T0 or T1; it is also present on held-out scenes.

The overall result is encouraging: adding training data and increasing its coverage improved the weakest command without degrading grasp or lift. The two-epoch v16a ablation also suggests that merely shortening training is not a useful substitute for a better dataset.

## Sequential evaluation: approach → grasp → lift

Independent command evaluation does not answer the most important practical question: can the policy execute a complete manipulation sequence when each command starts from the state left by the previous one?

Experiment 16 therefore finishes with a stateful sequential evaluation. Each episode runs three commands in order:

1. **Approach:** move to the target object.
2. **Grasp:** execute from the policy's actual approach endpoint.
3. **Lift:** execute from the state left by the policy's grasp.

There is no expert intervention and no reset between these commands. The simulator scene and object remain the same throughout the sequence. A failed command does not terminate the sequence: the next command is still issued from the resulting state. This lets us measure both strict end-to-end success and how well later commands cope with an imperfect earlier stage.

The evaluation uses 109 sequences in total: 28 in T0, 29 in T1 and 52 in the held-out split. Each sequence is counted as a complete success only when **all three commands succeed**.

This distinction matters. The per-command success percentages in a sequential rollout include attempts where an earlier command failed. We therefore report both the unconditional stage rates and conditional rates, which reveal how reliably the next command works when its prerequisite succeeded.

### Sequential results

| Split | Approach | Grasp | Lift | Full sequence |
|---|---:|---:|---:|---:|
| T0 | 17/28 (61%) | 23/28 (82%) | 22/28 (79%) | **13/28 (46%)** |
| T1 | 18/29 (62%) | 22/29 (76%) | 21/29 (72%) | **13/29 (45%)** |
| Held-out | 30/52 (58%) | 47/52 (90%) | 45/52 (87%) | **26/52 (50%)** |
| **All** | **65/109 (60%)** | **92/109 (84%)** | **88/109 (81%)** | **52/109 (48%)** |

The full-sequence success rate is consistent across the splits: 46% on T0, 45% on T1 and 50% on held-out scenes. The held-out result is comparable to the other splits; there is no apparent collapse in generalisation.

### Conditional transition success

| Transition | Success |
|---|---:|
| Grasp, given successful approach | 59/65 (**90.8%**) |
| Lift, given successful grasp | 82/92 (**89.1%**) |
| Lift, given both approach and grasp succeeded | 52/59 (**88.1%**) |

The final row is particularly informative. Of the 65 sequences with a successful approach, 59 also have a successful grasp; of those 59, 52 complete the lift. Thus, once the policy reaches a state in which the first two stages have succeeded, the lift succeeds in about 88% of cases.

This shows that the skills do compose. Most of the end-to-end loss originates in the approach stage, rather than a general inability to perform the grasp or lift after a good preceding action.

### Approach precision and downstream grasping

The strict approach evaluator requires more than simply getting near the object. A useful additional diagnostic is the distance across the approach direction.

| Approach endpoint | Count | Subsequent grasp success |
|---|---:|---:|
| Within 1.5 cm across | 85/109 (78%) | 76/85 (89%) |
| Outside 1.5 cm across | 24/109 (22%) | 16/24 (67%) |

The policy finishes within 1.5 cm across the object in 78% of sequences, even though strict approach success is only 60%. This means some approaches that fail the strict criterion still leave the arm in a position from which grasping is possible.

Grasp success falls sharply for the largest lateral errors:

| Across error | Grasp success |
|---|---:|
| 0–0.5 cm | 21/25 (84%) |
| 0.5–1.0 cm | 42/44 (95%) |
| 1.0–1.5 cm | 19/22 (86%) |
| 1.5–2.0 cm | 6/7 (86%) |
| 2.0–3.0 cm | 3/6 (50%) |
| Over 3.0 cm | 1/5 (20%) |

The bins above 1.5 cm are small, so their exact percentages are noisy. The general pattern is nevertheless clear: large approach errors make the subsequent grasp much less reliable.

### Grasp and lift failure analysis

There were 17 grasp failures in the 109 sequences:
- 8 empty closes;
- 6 cases where the object was knocked over;
- 3 board-contact failures.

The approach itself did not move the object by more than 3 mm in any of the 109 sequences. Thus, the dominant issue is not accidental displacement of the object during approach; it is the arm's final geometry and alignment relative to the object.

Lifting succeeds in 82/92 cases when the grasp succeeded, compared with 6/17 after a failed grasp. This is expected, but it confirms that the lift command is substantially more reliable when the object is actually secured.

## Videos

The videos below are from the sequential evaluation. Each shows one complete three-command rollout, with no reset or expert action between approach, grasp and lift.

### Successful approach → grasp → lift

<video src="https://github.com/Koziev/so101-lab/blob/main/docs/assets/exp16/successfull_trajectory_in_simulation.recoded.mp4" controls width="100%"></video>

[Open video on GitHub](https://github.com/Koziev/so101-lab/blob/main/docs/assets/exp16/successfull_trajectory_in_simulation.recoded.mp4)

### Failed approach → grasp → lift (grasping failed)

<video src="https://github.com/Koziev/so101-lab/blob/main/docs/assets/exp16/failed_trajectory_in_simulation.recoded.mp4" controls width="100%"></video>

[Open video on GitHub](https://github.com/Koziev/so101-lab/blob/main/docs/assets/exp16/failed_trajectory_in_simulation.recoded.mp4)

The successful example demonstrates the intended composition of all three skills. The failed example is also useful: it shows why independent command scores are insufficient. Even with a capable lift policy, an unsuccessful grasp prevents the complete task from succeeding.

## Results in brief

- **The main change from experiment 15 is the wrist camera as a genuine third policy image.** The policy now receives a view in which the jaws and object geometry appear together; the third camera input is no longer blank.
- **Doubling the training budget was productive.** v16b improves approach by 18.4 percentage points, lower by 15.4 points and release by 16.7 points compared with v16a. Grasp and lift remain strong.
- **The sequential rollout reaches 52/109 complete successes (47.7%).** This is the first result in this series that measures approach, grasp and lift as one uninterrupted policy-controlled trajectory.
- **The policy composes its skills reasonably well.** Grasp succeeds in 90.8% of cases after a successful approach; lift succeeds in 89.1% of cases after a successful grasp.
- **Approach remains the main bottleneck.** Strict approach success is 60%, but 78% of approaches end within 1.5 cm across, and grasp succeeds after 89% of those near approaches.
- **Held-out performance is encouraging.** The full sequence succeeds in 50% of held-out scenes, comparable to T0 and T1.

The comparison between v16a and v16b changes both the amount and the distribution of training data, so it does not isolate dataset size as the only cause of improvement. The results nevertheless provide positive evidence that expanding the command-specific dataset is a more productive direction than simply changing the number of training epochs on the original v16a data.

## Conclusion

Experiment 16 advances the project from isolated command execution toward chained manipulation. The wrist camera addresses a concrete perceptual weakness identified in experiment 15, and the expanded v16b dataset produces measurable improvements in approach, lower and release without sacrificing grasp or lift.

Most importantly, the final sequential evaluation demonstrates that the policy can carry out an approach–grasp–lift trajectory in a single uninterrupted rollout, with a 47.7% end-to-end success rate across 109 scenes and comparable results on held-out scenes.

The next improvement should target approach precision and recovery from imperfect approach states. The current policy already performs grasping and lifting reliably when their prerequisites are satisfied; making the first stage more consistent offers the clearest path to a higher complete-trajectory success rate.

## Code and reproducibility

The experiment implementation, recording pipeline, training scripts, camera rendering, evaluation and reports are available in [the Experiment 16 directory](https://github.com/Koziev/so101-lab/tree/main/experiments/exp16). The primary experiment description is [README_v16.md](https://github.com/Koziev/so101-lab/blob/main/experiments/exp16/README_v16.md).
