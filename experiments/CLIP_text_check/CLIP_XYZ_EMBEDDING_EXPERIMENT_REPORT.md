# Numerical fidelity of CLIP text embeddings

Technical report and implementation handoff for SO101-lab / Multi-task DiT experiments

**Date:** 2026-12-16  
**Status:** Coordinate probing completed (v1–v3); robotic policy integration proposed, not yet validated.

## 1. Motivation and conclusion

The SO-101 `move_to` task uses textual instructions containing explicit 3D target coordinates. Replacing SmolVLA with a lightweight Multi-task DiT policy raises the question of whether CLIP's text representation preserves numerical information sufficiently well for precise control.

A frozen CLIP encoder followed by a 427,267-parameter MLP achieved **1.287 mm mean Euclidean reconstruction error**, 2.531 mm P95 error and 99.996% of IID predictions within 10 mm. Per-axis MAE was below 1 mm. However, the mean error in a held-out spatial region was 44.573 mm. The tested representation is therefore promising for interpolation within a covered workspace, not reliable for numerical extrapolation.

This is a text-only probing result, not a robotic positioning result. Native Multi-task DiT may need substantially more numerical supervision than the available independent robot trajectories provide. Pretraining a numerical decoder on cheap synthetic text is a candidate remedy; deterministic coordinate parsing is an essential simpler control.

## 2. Reproducible probing methodology

- Encoder: Hugging Face `openai/clip-vit-base-patch16`, `CLIPTokenizer` and `CLIPTextModelWithProjection`, evaluation mode, frozen parameters, inference without gradients.
- Representation: `model(**tokens).text_embeds`, 512-dimensional projected embedding, **without L2 normalization**. Default model precision (no explicit mixed precision in the script); cached embeddings converted to float32. Tokenization uses padding, no truncation; reject prompts exceeding model context.
- Exact prompt template: `Move to x={x:.3f}, y={y:.3f}, z={z:.3f}.` Example: `Move to x=0.215, y=-0.083, z=0.142.`
- Coordinates in meters, sampled on an integer millimeter grid: X [0.100, 0.350], Y [-0.200, 0.200], Z [0.020, 0.300]. Unique triplets and unique formatted prompts; not restricted to physically reachable positions.
- Hold out upper 15% of X range (X >= 0.3125 m, effectively 0.313 m on the grid). Split remaining samples randomly into 80% train, 10% validation, 10% IID test. v2 uses nested training subsets and common evaluation sets.
- Seed 42 for Python, NumPy and PyTorch. No guarantee of bitwise CUDA determinism.
- Standardize each embedding feature and each target coordinate using training-only means and sample standard deviations, clamped to at least 1e-6.
- MLP: linear layers with biases, GELU after each hidden layer, linear output; no output clipping. AdamW (lr 0.001, other defaults), normalized-coordinate MSE, batch 256, shuffled batches, 100 epochs, no LR schedule. Select checkpoint by minimum validation normalized MSE, not final epoch.
- Metrics: Euclidean distance in mm (mean, median, P95), per-axis MAE in mm, fraction with Euclidean error <= 10 mm. Mean-coordinate predictor as baseline. Cosine sensitivity to 1/5/10/50 mm perturbations on up to 256 IID anchors.

## 3. Measured results

| Version | Generated prompts | Train | Validation | IID test | Held-out slab |
|---|---:|---:|---:|---:|---:|
| v1 | 30,000 | 20,385 | 2,548 | 2,549 | 4,518 |
| v2 | 120,000 | 20,385 / 40,770 / 81,471 | 10,184 | 10,184 | 18,161 |
| v3 | 300,000 | 203,868 | 25,483 | 25,484 | 45,165 |

### v1 decoder comparison (IID)

| Decoder | Parameters | Mean mm | P95 mm | Within 10 mm |
|---|---:|---:|---:|---:|
| Mean baseline | — | 146.062 | 220.497 | 0.039% |
| Linear | 1,539 | 18.434 | 35.767 | 17.889% |
| Small | 66,051 | 7.142 | 13.930 | 81.169% |
| Medium | 164,611 | 4.896 | 9.533 | 96.038% |
| Wide | 427,267 | 3.781 | 7.530 | 98.509% |

### v2 capacity ablation (IID mean error, mm)

| Training samples | Wide (427,267) | Large (1,214,723) | XL (3,838,211) |
|---:|---:|---:|---:|
| 20,385 | 3.699 | 3.857 | 3.539 |
| 40,770 | 2.475 | 2.822 | 2.993 |
| 81,471 | 1.708 | 1.868 | 2.004 |

Wide architecture: 512 → 512 → 256 → 128 → 3. Large adds a 1024-wide first hidden layer; XL adds 2048 and 1024 before the Wide hidden layers. Larger models did not consistently improve accuracy under the shared optimization settings.

### Wide decoder scaling

| Run | Train | IID mean mm | Median mm | P95 mm | Within 10 mm | Slab mean mm |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 20,385 | 3.781 | 3.348 | 7.530 | 98.509% | 46.032 |
| v2 | 20,385 | 3.699 | 3.350 | 7.333 | 98.812% | 46.746 |
| v2 | 40,770 | 2.475 | 2.257 | 4.936 | 99.921% | 45.796 |
| v2 | 81,471 | 1.708 | 1.554 | 3.315 | 99.961% | 43.275 |
| v3 | 203,868 | 1.287 | 1.176 | 2.531 | 99.996% | 44.573 |

v3 per-axis IID MAE: X 0.413, Y 0.844, Z 0.620 mm. Slab MAE: X 44.182, Y 2.191, Z 3.032 mm; slab P95 67.691 mm; within 10 mm 7.783%. One IID sample exceeded 10 mm. Mean IID error fell 66% relative to v1. The latest 2.5× data increase reduced error 24.6%, less than the earlier scaling trend predicted. No intrinsic representation floor has been established.

## 4. Checkpoint integration contract

Preserve `outputs/clip_xyz_v3/train_203868/wide.pt`. The source script saves a dictionary containing `state_dict`, `x_mean`, `x_std`, `y_mean`, `y_std`, `widths`, `args`. The checkpoint itself was not supplied for inspection; this contract is verified against the saving code.

Reference inference implementation (load only trusted local checkpoints):

```python
import torch
from torch import nn

ck = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
layers = []
prev = 512
for width in ck['widths']:
    layers.extend([nn.Linear(prev, width), nn.GELU()])
    prev = width
layers.append(nn.Linear(prev, 3))
decoder = nn.Sequential(*layers)
decoder.load_state_dict(ck['state_dict'], strict=True)
decoder.eval().requires_grad_(False)

# Move decoder and normalization tensors to the policy device once at initialization.
# e: raw projected CLIP text embedding, shape [B, 512], NOT L2-normalized.
@torch.no_grad()
def decode_xyz(e):
    e = e.float()
    mu, sd, ym, ys = (ck[k].to(e.device, dtype=torch.float32)
                      for k in ('x_mean', 'x_std', 'y_mean', 'y_std'))
    return decoder((e - mu) / sd) * ys + ym  # [B, 3], meters
```

Keep the decoder in float32 and disable autocast around this branch when reproducing the probe. Register normalization tensors as buffers in the production module. Use a separate policy-side normalization for XYZ if necessary; do not confuse it with the probe's output denormalization. Preserve batch ordering and coordinate axes. Do not silently clamp predictions to the workspace.

## 5. Required checks before policy implementation

1. Inspect the installed `env_lerobot06` Multi-task DiT source and configuration. Record LeRobot version/commit, exact CLIP checkpoint/revision, tokenizer, pooling/projection, L2 normalization, text feature shape, dtype, freezing behavior and conditioning injection point. Do not assume the native pathway matches the probe.
2. Compare native embeddings with probe embeddings on identical prompts. If incompatible, use a matching separately extracted representation or retrain the decoder on the native representation; do not feed arbitrary 512-dimensional features into the existing checkpoint.
3. Inspect actual Exp17d instructions, coordinate frame, units, precision and full target ranges. The probe template and positive X/Z ranges are provisional; do not assume they match Exp17d. The existing decoder excludes X >= 0.3125 m from training. For deployment train a new decoder covering the complete operational range plus a margin, with separate IID and OOD diagnostics. The current script always reserves an upper X slab, so a full-coverage deployment training mode must be added explicitly.
4. Verify numerical reconstruction on actual unique robotic prompts before integrating. Test sign changes, axis order, formatting, boundaries and malformed or missing coordinates. Reject invalid instructions or use an explicit validity mask; do not interpret an arbitrary semantic instruction as XYZ.
5. Confirm checkpoint round-trip and reproduce reported probe metrics using the original embedding cache. Record software versions and artifact hashes.

## 6. Proposed Multi-task DiT experiment

Use the same SO-101 trajectories, camera inputs, robot state, action representation, action horizon, train/eval episode splits and simulator settings across policy variants. Retain the trained SmolVLA baseline. The `move_to` task should preserve the existing gripper-state semantics and coordinate convention from Exp17; verify these in the actual dataset and simulator.

| ID | Conditioning | Purpose |
|---|---|---|
| A | Native CLIP text conditioning | Unmodified Multi-task DiT baseline |
| B | Native CLIP + frozen pretrained XYZ MLP | Test numerical pretraining as an auxiliary conditioning branch |
| C | Decoded XYZ only | Isolate numerical target conditioning for move_to |
| D | Native CLIP + deterministically parsed XYZ | Exact numerical extraction control |
| E | Parsed XYZ only | Isolate explicit numerical conditioning without language embedding |

For B/D, retain native text features and append or separately project the 3D numerical vector at the conditioning fusion point. For C/E, replace only the text conditioning branch, not visual or robot-state inputs. Use comparable conditioning widths and report parameter counts. A simple parser should enforce the actual prompt grammar, finite values, units and axis order. For fixed structured prompts it is preferable in practical accuracy and simplicity; the learned branch is a research ablation, not a presumed improvement.

Freeze the CLIP and pretrained decoder initially; optionally test joint fine-tuning separately. Cache text embeddings or decoded XYZ per unique instruction where compatible with training and inference. Ensure the same preprocessing is used at evaluation. No privileged simulator target information may enter a text-conditioned policy except through the declared instruction.

Start with one supported Multi-task DiT size and objective, then compare conditioning variants before scaling architecture or changing generative objectives. Verify native diffusion/flow-matching configuration in the installed code. A later objective ablation should keep architecture and conditioning fixed, compare DDPM/DDIM and flow matching at matched network evaluation counts, and train separate weights for different objectives.

### Evaluation and acceptance

- Primary: fraction of episodes with end-effector target distance <= 10 mm; mean, median and P95 terminal distance. Use existing Exp17 success semantics and report collision rate separately.
- Secondary: per-axis error, target selection, collision-free completion, trajectory duration, action inference latency, peak VRAM, training GPU-hours and trainable/total parameter counts.
- Use identical held-out simulator episodes and seeds across variants; include unseen coordinate combinations within the workspace, held-out spatial regions, obstacle and distractor conditions. Report sample counts and uncertainty; repeat seeds where feasible.
- Compare reconstruction on unique instructions, not repeated frames. Report native text vs augmented vs parsed conditions to separate numerical representation issues from action generation and control errors.
- Smoke test shapes, device/dtype, gradients, checkpoint loading and simulator execution before full training. Do not claim improved robot control until measured.

## 7. Reproduction commands and artifacts

Run in `env_lerobot06` with PyTorch, Transformers and NumPy. Original scripts: `clip_xyz_probe.py` (v1), `clip_xyz_probe_v2.py` (v2/v3).

```bash
CUDA_VISIBLE_DEVICES=0 python -u clip_xyz_probe.py --samples 30000 --epochs 100 --out outputs/clip_xyz_v1
CUDA_VISIBLE_DEVICES=0 python -u clip_xyz_probe_v2.py --samples 120000 --train-sizes 20385 40770 81471 --decoders wide large xl --epochs 100 --out outputs/clip_xyz_v2
CUDA_VISIBLE_DEVICES=0 python -u clip_xyz_probe_v2.py --samples 300000 --decoders wide --epochs 100 --out outputs/clip_xyz_v3 2>&1 | tee clip_xyz_v3.log
```

Defaults in the inspected v2 script supply model, template, bounds, seed, batch sizes and projected pooling as described above. Omit `--train-sizes` to use the entire training split; fixed sizes may fail if the random slab count changes. The script writes `embeddings.pt` but does not reload it automatically on rerun.

Preserve the scripts, `results.json` files, logs, v3 checkpoint and optionally embedding cache. Source evidence for this report: uploaded v1 `results(1).json`, `clip_xyz_v2_results.tar.gz`, `clip_xyz_v3_results.tar.gz`, and both probe scripts. Results are rounded for presentation.

## 8. Limitations and next decision

Only one CLIP checkpoint, projected representation, fixed prompt template and random seed were tested. Across versions the evaluation sets differ; v2 comparisons are paired. Fixed epochs mean larger datasets receive more optimizer updates, so data and compute effects are not isolated. Larger decoders were not independently tuned. The extrapolation failure cannot be uniquely attributed to CLIP rather than the downstream decoder. The v3 checkpoint is not a full-workspace deployment checkpoint. No Multi-task DiT robotic training or native embedding equivalence has yet been verified.

Proceed with the native Multi-task DiT baseline and numerical conditioning ablations after the compatibility checks. Further probe scaling is optional, not a prerequisite. The key finding is that numerical information is accessible from frozen CLIP embeddings with sufficient synthetic supervision; whether that helps robotic imitation learning is the next experimental question.
