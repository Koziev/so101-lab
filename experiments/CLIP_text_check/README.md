# Probing Numerical Fidelity in CLIP Text Embeddings for Robotic Control

Part of [SO101-lab](https://koziev.github.io/so101-lab/).

## Motivation

Can a lightweight text encoder preserve precise numerical target coordinates for a robotic policy without a general-purpose language model? This experiment investigates that question in preparation for replacing [SmolVLA](https://huggingface.co/docs/lerobot/en/smolvla) with [Multi-task DiT](https://huggingface.co/docs/lerobot/en/multi_task_dit) in [SO-101](https://huggingface.co/docs/lerobot/en/so101) positioning tasks.

We freeze [CLIP](https://huggingface.co/docs/transformers/en/model_doc/clip) and train small regression networks to recover XYZ coordinates from its text embeddings. No robot trajectories, images, simulator or physical robot are required. The experiment measures numerical decodability, not robotic positioning accuracy or general numerical reasoning.

## Method

- Encoder: `openai/clip-vit-base-patch16`, using `CLIPTextModelWithProjection` and `CLIPTokenizer` from Hugging Face Transformers.
- Representation: 512-dimensional projected text embedding, without L2 normalization.
- Example instruction: `Move to x=0.215, y=-0.083, z=0.142.`
- Unique coordinate triplets sampled on a 1 mm grid, in meters: X [0.100, 0.350], Y [-0.200, 0.200], Z [0.020, 0.300]. These are numerical bounds, not a verified reachable workspace.
- Hold out the upper 15% of the X range (X >= 0.3125 m) for extrapolation testing. Split the remaining points into 80% training, 10% validation and 10% IID testing.
- Standardize embeddings and coordinates using training-only statistics. Train biased linear layers with GELU hidden activations using AdamW (learning rate 0.001), normalized-coordinate MSE, batch size 256 and 100 epochs. Select the checkpoint with minimum validation MSE.
- Random seed: 42. Metrics: Euclidean error in millimeters, per-axis MAE, and fraction of predictions within 10 mm. A mean-coordinate baseline and cosine sensitivity measurements are also recorded.

## Results

The Wide decoder (512 → 512 → 256 → 128 → 3; 427,267 parameters) achieved the following results:

![CLIP XYZ numerical reconstruction results: data scaling, decoder capacity and held-out range generalization](figures/clip_xyz_results.svg)

*Mean IID error decreases from 3.78 mm (v1) to 1.29 mm (v3), while reconstruction outside the training X range remains difficult. These are text-embedding reconstruction errors, not robotic positioning errors.*

| Run | Total prompts | Training samples | IID mean (mm) | IID P95 (mm) | Within 10 mm | Held-out slab mean (mm) |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 30,000 | 20,385 | 3.781 | 7.530 | 98.509% | 46.032 |
| v2 | 120,000 | 20,385 | 3.699 | 7.333 | 98.812% | 46.746 |
| v2 | 120,000 | 40,770 | 2.475 | 4.936 | 99.921% | 45.796 |
| v2 | 120,000 | 81,471 | 1.708 | 3.315 | 99.961% | 43.275 |
| v3 | 300,000 | 203,868 | **1.287** | **2.531** | **99.996%** | 44.573 |

The v2 subsets share validation and test sets. The v1 and v3 runs use separately generated datasets. The v3 IID per-axis MAE is 0.413, 0.844 and 0.620 mm for X, Y and Z respectively.

### Decoder capacity ablation (v2)

IID mean Euclidean error in mm:

| Training samples | Wide (427K) | Large (1.21M) | XL (3.84M) |
|---:|---:|---:|---:|
| 20,385 | 3.699 | 3.857 | 3.539 |
| 40,770 | 2.475 | 2.822 | 2.993 |
| 81,471 | 1.708 | 1.868 | 2.004 |

Data scaling substantially improved IID reconstruction, while increasing decoder capacity did not consistently help under the tested training settings. Extrapolation remains poor despite scaling.

## Reproduction

Run from this directory. Python dependencies are PyTorch, NumPy and Transformers. Install a PyTorch build compatible with your CUDA driver, then install NumPy and Transformers in the same environment. Exact historical package versions were not recorded in the supplied results. The first run downloads the CLIP checkpoint from Hugging Face. A CUDA GPU is recommended; the probes also support CPU execution.

```bash
# Activate your existing Python environment first.
python -m pip install numpy transformers

# Run one experiment, or all three sequentially.
CUDA_VISIBLE_DEVICES=0 bash run_experiments.sh v1
CUDA_VISIBLE_DEVICES=0 bash run_experiments.sh v2
CUDA_VISIBLE_DEVICES=0 bash run_experiments.sh v3
# Alternatively, on a clean output directory:
CUDA_VISIBLE_DEVICES=0 bash run_experiments.sh all
```

The launcher uses `python` by default (override with `PYTHON=/path/to/python`). It refuses to overwrite existing output directories or logs. Move previous artifacts before rerunning. The v2 experiment trains nine models; v3 trains only the Wide decoder. All embeddings are computed once per invocation and saved locally. Allow sufficient RAM, GPU memory and disk space; the v3 embedding tensor alone occupies approximately 586 MiB in float32.

## Repository contents and generated artifacts

- `clip_xyz_probe.py`: original v1 probe (linear, Small, Medium and Wide decoders).
- `clip_xyz_probe_v2.py`: extended probe used for v2 and v3, supporting nested training subsets and decoder selection.
- `run_experiments.sh`: reproduction commands.
- [Technical report](CLIP_XYZ_EMBEDDING_EXPERIMENT_REPORT.md): full methodology, checkpoint contract and proposed Multi-task DiT integration.
- `results/`: published JSON reports, organized by version and training subset.
- `checkpoints/clip_xyz_wide_v3.pt`: research decoder checkpoint, if included in the repository.

Generated results are written to `outputs/clip_xyz_v1/results.json` and `outputs/clip_xyz_v{2,3}/train_*/results.json`. Each run also writes `embeddings.pt`, decoder checkpoints and a console log (`clip_xyz_v1.log`, etc.). These generated artifacts need not be committed. Published JSON reports are snapshots of the original runs, not overwritten by the launcher.

## Implications for Multi-task DiT

The results motivate comparing native CLIP conditioning with CLIP augmented by a pretrained numerical decoder, decoder-only conditioning, and deterministic XYZ parsing controls. The latter provides exact numerical extraction for the fixed instruction grammar. Before reusing the MLP, verify that the policy uses the same encoder, tokenization and raw projected embedding representation; otherwise retrain the decoder for the actual representation. Preserve its training normalization statistics and coordinate units. The published research checkpoint deliberately excludes part of the X range, so train a separate decoder covering the complete operational workspace before deployment.

## Limitations

This is a single-checkpoint, single-template, single-seed study. Dataset scaling is not compute-matched, and larger decoders were not independently tuned. The held-out slab tests spatial extrapolation, not arbitrary numerical reasoning or instruction paraphrases. Exact bitwise reproduction is not guaranteed across hardware and software versions. Multi-task DiT compatibility and actual robotic performance remain unverified.
