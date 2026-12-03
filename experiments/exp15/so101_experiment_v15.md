# Experiment 15: more data for approach and grasp, and where the approach error goes

## Goals

In experiment 14, one SmolVLA policy learned five atomic commands (approach, grasp, lift, lower, release). Grasp, lift, lower and release succeeded in 83–93 % of the episodes, approach in only 36 %. Experiment 15 asked three questions:

1. Does a larger dataset and training budget, with 50 % more approach episodes, make the approach more precise?
2. Can the grasp be made robust to an imprecise approach by training it from deliberately rough starts?
3. Where does the approach error come from, and how much does it cost the grasp when the commands run one after another?

All results are from the simulator. Nothing was run on the real arm.

Code: [experiments/exp15](https://github.com/Koziev/so101-lab/experiments/exp15).

## Changes

### Grasp from a rough approach

A new chain variant for the grasp, `after_rough_approach`, makes up 50 % of the new grasp episodes. The approach played before the grasp ends at a goal moved away from the expert's:
- 0.3–2.0 cm across the pointing direction;
- −0.4…+0.5 cm along it;
- the axis up to 4° off;
- the wrist roll up to ±15° off the object's faces (cubes and hexagonal prisms).

The moved goal still keeps every link 3 mm from the object and the gripper 3 mm above the board. The expert's grasp starts from there and corrects the start during its sideways shift:
- it turns the wrist roll onto the nearest pair of faces;
- it centres the jaws along the faces.

From a clean approach, both corrections are close to zero.

### Start poses

Approaches already start from random poses of the taught workspace (50 %), from the rest pose, or near the goal (12 %), not only from the rest pose. This was checked and left unchanged.

### Evaluation

- **Videos per chain variant.** Experiment 14's videos showed no held lower. The generator was correct: the first evaluation seeds (920000000–02) happened to draw the minority variants (empty lift, empty lower, release after a lift). Videos are now chosen per command and chain variant.
- **Direction of the approach error.** Every approach record now splits the tip error two ways:
  - along the pointing direction;
  - across it, on the stereo camera's line of sight (depth) and perpendicular to it (side), and radially from the pan axis and around it (tangential).
- **Command sequences.** A new evaluation gives the policy a list of commands one after another, each starting where the previous one stopped, with no expert in between.
- **Wrist roll.** Every command records the angle between the jaws' closing axis and the nearest pair of faces of the object, the object's width along the jaws, and the joint states at its start and end.

## Data

The v14c recording was extended into v15a. The new episodes were recorded with the exp15 code (rough grasp variant, same simulator and expert otherwise):

| Command | v14c | v15a | Added |
|---|---|---|---|
| approach | 4,000 | 6,000 | 2,000 |
| grasp | 2,000 (all after a clean approach) | 3,000 | 1,000, all after a rough approach |
| lift | 500 | 600 | 100 |
| lower | 500 | 600 | 100 |
| release | 500 | 600 | 100 |
| **total** | **7,500** | **10,800** | **3,300** |

The 100 extra lifts, lowers and releases keep those commands from losing ground to approach and grasp in the larger mix. About 5 % of the episodes are held out by a hash of the seed, as in experiment 14.

## Model

SmolVLA fine-tuned from `lerobot/smolvla_base` with LeRobot 0.6, with the same inputs and chunking as v14c: the stereo pair as two cameras, the six servo readings, the instruction, and 50-action chunks.

- **v15a:** batch 32, **[epochs, training time on the RTX 5080]** over the v15a training split.

## Evaluation

As in experiment 14: 30 new scenes per command at T0 (calibrated camera) and T1 (randomised camera), plus the held-out recording seeds. Each command starts from the expert's state. Grasps are evaluated in both chain variants.

### SmolVLA v15a against v14c

| Command | v14c | v15a |
|---|---|---|
| approach | 93/259 (36 %) | 123/366 (34 %) |
| grasp after a clean approach | 130/146 (89 %) | 58/61 (95 %) |
| grasp after a rough approach | — | 93/137 (68 %) |
| lift | 62/67 (93 %) | 66/72 (92 %) |
| lower | 57/69 (83 %) | 59/77 (77 %) |
| release | 59/65 (91 %) | 69/73 (95 %) |
| episodes ending at rest | 567/606 (94 %) | 701/786 (89 %) |

All splits pooled. v15a was evaluated on more held-out seeds, because the held-out split grows with the dataset.

- **Approach did not improve.** On the 259 scenes that both models were evaluated on, v15a succeeds in 83 against 93 for v14c. The median error across the pointing direction on the held-out seeds is 1.25 cm, against 1.29 cm.
- **Grasp after a clean approach** is at 95 %.
- **Grasp after a rough approach** succeeds in 68 % of the episodes. Most of the 44 failures close on nothing (32) or knock the object over (22); the groups overlap.
- **Lift, lower and release** stay at the v14c level, within a few episodes.

### Direction of the approach error

The same 366 approach scenes were run again with the error components logged; the success count was identical (123/366).

| Component, all splits | Mean (95 % CI) | Median absolute value | RMS |
|---|---|---|---|
| along the pointing direction | +0.13 cm (+0.08…+0.18) | 0.33 cm | 0.51 cm |
| depth (camera line of sight) | −0.12 cm (−0.23…0.00) | 0.73 cm | 1.16 cm |
| side (across the line of sight) | +0.05 cm (−0.06…+0.16) | 0.75 cm | 1.07 cm |
| radial (from the pan axis) | +0.01 cm (−0.10…+0.13) | 0.79 cm | 1.13 cm |
| tangential (around the pan axis) | −0.02 cm (−0.13…+0.10) | 0.69 cm | 1.09 cm |

- **No preferred direction.** The error across the pointing direction splits 54 % / 46 % between depth and side, and 52 % / 48 % between radial and tangential. A limit in stereo depth would show up as a clearly larger depth share.
- **No systematic offset.** All mean components across the pointing direction are within ±0.17 cm, about a tenth of the spread. The pull towards the centre of the workspace is 6 % of the object's offset in x and 2 % in y.
- **Little dependence on camera distance.** From the nearest quarter of the objects (33–40 cm from the camera) to the farthest (over 46 cm), the median error grows from 1.21 to 1.35 cm, and success falls from 35/92 to 23/92.
- **Start pose:** near the goal 17/34 (median 1.03 cm), rest pose 47/126 (1.20 cm), workspace pose 59/206 (1.40 cm).
- **Tilt:** tilted approaches succeed in 45/159 (28 %), vertical ones in 78/207 (38 %).
- **Failure reason:** the across error is among the reasons for 237 of the 243 failures.

The approach error is a round scatter of about 1.1 cm RMS per axis around the goal, which is about the size of the 1 cm tolerance. The successes are the part of that scatter that happens to land within 1 cm, which is consistent with 50 % more approach data not changing the success rate.

### Approach → grasp → lift with the policy

The policy ran all three commands one after another on the same 366 scenes, each starting where the previous one stopped. The expert ran the same sequence as a reference.

| Step | Policy | Given the previous step succeeded | Expert |
|---|---|---|---|
| approach | 123/366 (34 %) | — | 364/366 |
| grasp | 210/366 (57 %) | 92/123 (75 %) | 342/366 |
| lift | 197/366 (54 %) | 185/210 (88 %) | 289/366 |
| all three | 83/366 (23 %) | — | 278/366 (76 %) |

**The expert cannot lift everywhere.** In 65 scenes the expert could not plan the lift at all. 62 of them are vertical approaches to objects within 20 cm of the robot base, where the straight 10 cm rise with a vertical gripper is not feasible. The recorder drops such chains, so these lifts are missing from the dataset. The policy nevertheless lifted 30 of the 34 objects it had grasped in those scenes. In the 301 scenes where the expert can plan every step, all three commands succeed for the policy in 68 (23 %) and for the expert in 278 (92 %).

**Grasp success by the approach's across error:**

| Across error after the approach | Grasp |
|---|---|
| under 0.5 cm | 30/39 (77 %) |
| 0.5–1.0 cm | 65/90 (72 %) |
| 1.0–1.5 cm | 73/103 (71 %) |
| 1.5–2.0 cm | 31/71 (44 %) |
| 2.0–3.0 cm | 11/51 (22 %) |
| over 3 cm | 0/12 |

- **The grasp tolerates up to about 1.5 cm.** Up to that point the grasp succeeds about 72 % of the time whatever the approach error, and 118 of the 243 failed approaches (49 %) still led to a successful grasp.
- **A better split at 1.5 cm.** With 1.5 cm as the approach tolerance, 220 approaches pass and 74 % of the grasps after them succeed, against 32 % after the other 146. With 1.0 cm, the figures are 75 % and 48 %. The rough starts in the training data went up to 2.0 cm, roughly where the grasp starts to fail.
- **The sideways error around the arm matters most.** The median tangential error before failed grasps was 1.13 cm, against 0.52 cm before successful ones. The error along the pointing direction was the same for both.

**Lift after a successful grasp: 185/210 (88 %).** Of the 25 failures:
- 16 held the object but rose too high: 11.3–12.8 cm, against 10 ± 1.5 cm;
- 9 dropped the object during the lift.

### Cubes and the wrist roll

Even after a near-perfect approach, the policy's grasp stayed around 75 %, against the expert's 94 %. The shortfall is almost entirely in cubes. Grasp success after an approach within 1 cm:

| Shape | Grasp |
|---|---|
| cylinder | 39/43 (91 %) |
| hexagonal prism | 39/48 (81 %) |
| cube | 17/38 (45 %) |

The expert's grasp failures are spread evenly over the shapes.

The roll log, from a further run of approach → grasp on the same scenes, explains the difference:

| | Cube | Hexagonal prism |
|---|---|---|
| Roll error quartiles, policy | 8.9 / 22.6 / 35.2° | 7.2 / 13.6 / 21.3° |
| Roll error quartiles of a random roll | 11.3 / 22.5 / 33.8° | 7.5 / 15.0 / 22.5° |
| Roll error, expert (median) | 0.9° | 0.6° |

**The approach doesn't line the jaws up with the faces.** The policy's roll errors match a random roll almost exactly, in every split.
- The policy does turn the wrist for objects with faces: the spread of its final wrist roll is 17.5° for cubes and 11.4° for prisms, against 2.9° for cylinders.
- But that roll is unrelated to the object's orientation. Its correlation with the expert's roll in the same scene is 0.15 for cubes and −0.12 for prisms.
- This also holds for cubes whose correct roll is far from the ±45° ambiguity: the policy's roll follows the correct one by 0.23° per degree.
- The policy has learned that objects with faces need a roll, but not which roll.

**The grasp doesn't correct the roll.** The policy's grasp turns the wrist by a median 1–3°, whatever the starting error. The expert turns it by the full error, up to 46°.

**Why this costs cubes and not prisms.** Grasp success after an approach within 1.5 cm, by roll error:

| Roll error | Cube | Hexagonal prism |
|---|---|---|
| 0–10° | 11/20 | 21/30 |
| 10–20° | 8/14 | 22/27 |
| 20–30° | 9/13 | 21/24 |
| 30–45° | 8/27 (30 %) | — (not possible) |

- **A prism can't be more than 30° off,** and at that angle it is only about 15 % wider along the jaws. Its grasp success does not depend on the roll.
- **A cube more than 30° off** is 1.3–1.4 times wider along the jaws, up to 5.9 cm against a jaw gap of 6.0 cm. The jaws then close on its edges, and the cube-specific failures follow:
  - board contacts (8 cubes, no prisms);
  - cubes knocked onto their side;
  - empty closes.

**A failure common to all shapes.** Failed grasps end with the tip about 2 cm above the board, against 0.8 cm for successful ones: some grasps of every shape close too high.

### Wider rough starts (prepared, not recorded)

For a planned v15b extension, the rough starts were widened:
- across the pointing direction: 0.3–3.0 cm instead of 0.3–2.0 cm;
- wrist roll: the full range of ±45° for cubes and ±30° for prisms, instead of ±15°.

The expert grasped from them in 34/37 cases (92 %), against 31/33 from clean approaches:
- It grasped all 12 cubes, at roll errors up to 44°, turning the wrist by the full error each time.
- Its 3 failures were 2 cylinders and 1 prism, none related to the roll.

The extension was not recorded. The roll diagnosis showed that the policy does not see how the object is turned, so more examples of turning would probably not help.

## Results in brief

- A 44 % larger dataset (10,800 episodes, of which 6,000 are approaches) did not make the approach more precise: 34 % success against 36 %, and a median error across of 1.25 cm against 1.29 cm on the held-out seeds.
- The approach error is a round scatter of about 1.1 cm per axis, with no preferred direction and no offset. Neither stereo depth nor a calibration offset explains it.
- Grasps from rough starts were learned in part: 68 % against 95 % from clean starts. In the chained run, the grasp is barely affected by approach errors up to about 1.5 cm, and fails beyond 2 cm.
- In the chained run, the whole approach → grasp → lift sequence succeeds in 23 % of the scenes, against 92 % for the expert where it can plan every step.
- The policy does not align the wrist roll with the object's faces, in either the approach or the grasp. For cubes, which are up to 1.4 times wider across the diagonal, this halves the grasp success.

### Negative results

- **The larger training budget did not improve the approach.** 50 % more approach episodes left the success rate and the error unchanged.
- **The grasp from rough starts did not learn the wrist turn** the expert demonstrates.
- **Roll alignment was not learned at all,** despite being in every approach and grasp of the expert since experiment 14.
- **The expert's lift is infeasible for objects close to the base** (65 of 366 scenes), so the dataset lacks these lifts.
- **Lift height varies more than in the data:** 16 of 210 held lifts ended 1.3–2.8 cm too high.

## Open questions and next steps

- **Wrist camera.** The real arm and simulator v14 carry a wrist camera, but its image has not been used: the policy's third camera input is fed a blank image. From the wrist, the jaws and the object's faces are in the same picture, so the roll error should be directly visible. Experiment 16 records the wrist camera and trains with three cameras.
- **Tests not run:** the planned repeats of the same scenes (sampling noise against scene-bound error) and a second approach from where the first one stopped.
- **Lift near the base:** a lift the expert can plan there, for example one that lets the gripper tilt.
- **Tolerance in chains:** a 1.5 cm approach tolerance, where the grasp starts to fail, for evaluating commands run in sequence.

## Files

| Path | Content |
|---|---|
| `approach.py` | `rough_goal` and its presets, `error_components`, `roll_metrics` |
| `commands.py` | Grasp chain variant `after_rough_approach`, the grasp shift that turns the roll and centres the jaws |
| `dataset/record_commands.py` | `--only-variant` for extensions, `--rough-preset` |
| `evaluation/eval_commands.py` | Per-variant videos, joint states and wrist roll per command |
| `evaluation/eval_sequence.py` | Commands run one after another, repeats, expert baseline |
| `tools/approach_error.py` | Bias and spread of the approach error by axis and group |
| `tools/sequence_report.py` | Sequence report: success per step, grasp by approach error, wrist roll |
| `run_v14.sh` | Stages: check, smoke, expert, record, preview, export, train, eval, sequence |
| `README_v14.md` | Details of every change |
