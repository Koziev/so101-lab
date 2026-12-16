---
title: "Probing Numerical Fidelity in CLIP Text Embeddings for Robotic Control"
date: 2026-12-16
slug: clip-numerical-fidelity
categories:
  - Robotics
  - Vision-Language-Action
---

Can a relatively lightweight text encoder preserve precise numerical instructions for a robot, without a general-purpose language model in the control loop?

In preparation for our next SO-101 experiments, we tested whether three-dimensional coordinates could be recovered from frozen CLIP text embeddings. With 300,000 synthetic instructions and a small neural network, we achieved a mean reconstruction error of **1.287 mm**. However, extrapolation beyond the training coordinate range remained difficult.

<!-- more -->

## Why investigate CLIP?

Our earlier SO-101 experiments used [SmolVLA](https://huggingface.co/docs/lerobot/en/smolvla), a vision-language-action policy. For the next series of experiments, we are considering [Multi-task DiT](https://huggingface.co/docs/lerobot/en/multi_task_dit) as a lighter alternative.

A positioning command can specify the desired location directly:

```text
Move to x=0.215, y=-0.083, z=0.142.
```

The numbers are coordinates in meters. A text encoder must preserve small differences between such instructions if a downstream policy is to use them for precise positioning.

[CLIP](https://huggingface.co/docs/transformers/en/model_doc/clip) was developed to connect visual and textual representations, rather than to perform numerical calculations. Does its text representation retain enough information to distinguish nearby target coordinates?

## A simple experiment without a robot

We generated unique coordinate triplets on a one-millimeter grid and converted them into instructions using the same template. The frozen CLIP ViT-B/16 text encoder converted each instruction into a 512-dimensional vector.

A small multilayer perceptron (MLP) then learned to recover the original three coordinates from that vector. The best-performing architecture in our largest run had 427,267 trainable parameters. CLIP itself was never fine-tuned.

We deliberately excluded the upper 15% of the X-coordinate range from training. This gave us two distinct tests: reconstruction of unseen coordinate combinations within the training distribution, and extrapolation into an unseen spatial region.

No camera images, robot trajectories, simulator or physical robot were needed for this experiment.

## Results: more data helps

![Mean coordinate reconstruction error versus training dataset size](../../assets/clip_xyz/coordinate_scaling.svg)

The figure shows the Wide decoder results for the v2 and v3 experiments. The original v1 experiment achieved 3.781 mm mean error.

| Total generated prompts | Training samples | Mean 3D error | 95th percentile error |
|---:|---:|---:|---:|
| 30,000 | 20,385 | 3.781 mm | 7.530 mm |
| 120,000 | 40,770 | 2.475 mm | 4.936 mm |
| 120,000 | 81,471 | 1.708 mm | 3.315 mm |
| 300,000 | 203,868 | **1.287 mm** | **2.531 mm** |

The 120,000-prompt experiment also included a 20,385-sample training subset, yielding 3.699 mm mean error. Its subsets shared the same validation and test sets; v1 and v3 used separately generated datasets.

At the largest dataset size, the mean absolute errors along X, Y and Z were 0.413, 0.844 and 0.620 mm respectively. Approximately 99.996% of in-distribution test predictions were within 10 mm of the original coordinates.

We also tested larger decoders with approximately 1.21 million and 3.84 million parameters. Neither consistently improved reconstruction under the tested training settings. Increasing the amount of training data was more effective than increasing decoder capacity.

## Where the approach fails

The results change dramatically outside the training coordinate range. In the largest experiment, the mean error in the held-out X region was 44.573 mm, compared with 1.287 mm inside the training distribution.

Increasing the amount of training data did not solve this problem. The decoder appears to learn accurate interpolation, but the experiment does not demonstrate a general ability to interpret arbitrary numerical values.

For a robot with a bounded workspace, this suggests covering the entire operational coordinate range when training a numerical decoder.

## What comes next?

These findings motivate a comparison between native Multi-task DiT conditioning and a modified version that supplements the text embedding with coordinates recovered by a pretrained MLP. Such a decoder could be trained using inexpensive synthetic instructions before collecting robot demonstrations.

We will also compare against deterministic extraction of coordinates from structured instructions. For a fixed command format, parsing the numbers directly is simpler and exact, making it an important control.

Before integrating the MLP, we need to verify that Multi-task DiT uses a compatible CLIP representation. The current research checkpoint also needs full-workspace training before deployment.

The experiment establishes numerical decodability for one CLIP checkpoint, one instruction template and one random seed. Training runs were not compute-matched, and larger decoders were not independently tuned. **Millimeter-scale reconstruction of text coordinates is not evidence of millimeter-scale robot positioning accuracy.** That question belongs to the next robotic experiment.

## Code and reproducibility

The [experiment directory](https://github.com/Koziev/so101-lab/tree/main/experiments/CLIP_text_check) contains the Python probes, reproduction commands, detailed results and technical documentation.

- [Experiment README and complete results](https://github.com/Koziev/so101-lab/blob/main/experiments/CLIP_text_check/README.md)
- [Technical report for subsequent Multi-task DiT experiments](https://github.com/Koziev/so101-lab/blob/main/experiments/CLIP_text_check/CLIP_XYZ_EMBEDDING_EXPERIMENT_REPORT.md)
- [Raw JSON results](https://github.com/Koziev/so101-lab/tree/main/experiments/CLIP_text_check/results)
