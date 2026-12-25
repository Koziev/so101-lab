# AutoRobot v9 — Environment setup

This guide describes a clean installation for the AutoRobot v9 Unitree Go2 locomotion experiments on Linux (Ubuntu 22.04/24.04, x86-64). It is based on the environment used for the successful v9 campaign, the earlier reproduction audit, and the dependency declarations at the exact Isaac Lab Git revision recorded in `pip freeze`.

## 1. Which simulator is required?

AutoRobot v9 uses **Isaac Lab 3.0 in Kit-less mode, with the Newton/MuJoCo-Warp (MJWarp) physics backend and RSL-RL PPO**. It does not require the separate full NVIDIA Isaac Sim application, its Kit runtime, or a separately installed CUDA Toolkit. Isaac Lab is the robotics framework; Newton provides the physics simulation. The CUDA-enabled PyTorch and Warp wheels provide their required runtime components. The NVIDIA GPU driver must already be compatible.

### Reference environment

| Component | Version used in the original environment |
| --- | --- |
| OS | Ubuntu 22.04 LTS, x86-64 |
| GPU | NVIDIA RTX 5080 (16 GB VRAM); a single GPU |
| Python | 3.12.16 (Isaac Lab requires Python 3.12) |
| Isaac Lab source revision | `0e073af84d22439a71dcbb5078d37e354673c058` |
| Isaac Lab core distribution | `28.0.2` (Isaac Lab 3.0 source checkout) |
| PyTorch / torchvision | `2.11.0+cu130` / `0.26.0+cu130` |
| Newton | `1.6.1` |
| MuJoCo / MuJoCo-Warp | `3.12.0` / `3.12.0` |
| NVIDIA Warp (`warp-lang`) | `1.17.0` |
| RSL-RL (`rsl-rl-lib`) | `5.5.1` |
| USD provider (`usd-exchange`) | `3.0.1` |
| NumPy / Gymnasium | `2.5.4` / `1.4.0` |
| SciPy / Matplotlib | `1.18.1` / `3.11.2` |
| FFmpeg / ffprobe | 4.4.2 in the original audit |

Use the exact source revision rather than the latest Isaac Lab branch or an older Isaac Lab 2.x/Isaac Sim tutorial. The repository at this commit declares Python `>=3.12,<3.13` and the CUDA 13.0 PyTorch wheel index. Its `pyproject.toml` and `uv.lock` are the installation source of truth. The observed installed versions above are a comparison target, not a second independently resolved dependency list.

## 2. System prerequisites (one-time, performed by the human)

The pinned Isaac Lab documentation specifies Ubuntu 22.04+ and NVIDIA driver 580.65.06 or newer on Linux for its default CUDA 13 stack. Use a current production driver supporting your card. The RTX 5080 was the hardware used in the original campaign; other compatible GPUs may require a smaller number of training environments and a separately documented performance comparison.

Check the driver and GPU:

```bash
nvidia-smi
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv
```

Install missing system utilities. Run these commands yourself, outside an autonomous training campaign:

```bash
sudo apt update
sudo apt install --no-install-recommends \
    git git-lfs curl ca-certificates ffmpeg \
    libgl1 libegl1 libglfw3
```

FFmpeg and ffprobe are needed for encoding and verifying the required videos. OpenGL/GLFW libraries are useful for visualization; headless physics alone does not need a display. Desktop or headless rendering may require further system libraries depending on the recording implementation; diagnose missing libraries rather than installing another simulator.

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) if it is not already available:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# Open a new shell (or follow the installer's PATH instructions).
uv --version
```

Do not change a functioning existing `env_isaaclab`. The steps below create a separate environment for a clean reproduction.

## 3. Install Isaac Lab at the pinned revision

Use a new directory. The location below is an example; it can be placed on a larger disk if needed. Allow disk space for the source checkout, Git LFS assets, CUDA wheels, Python packages, downloaded robot assets and training outputs.

```bash
mkdir -p "$HOME/robotics"
cd "$HOME/robotics"

git clone --no-checkout https://github.com/isaac-sim/IsaacLab.git IsaacLab-v9
cd IsaacLab-v9
git lfs install --local
git checkout --detach 0e073af84d22439a71dcbb5078d37e354673c058
git lfs pull
git rev-parse HEAD
```

The final command must print the exact revision in the table above. Git LFS is needed for tracked binary assets. The Go2 USD asset may also be fetched from Isaac Lab's configured asset server on first use; access to that server is required unless you already have the exact asset locally. Do not silently substitute another robot model if access fails.

Create and populate the Python environment using the pinned checkout's existing lockfile:

```bash
export ISAACLAB_PATH="$PWD"
export UV_PROJECT_ENVIRONMENT="$ISAACLAB_PATH/env_isaaclab"

uv python install 3.12.16
uv sync --locked --no-dev --python 3.12.16

source "$UV_PROJECT_ENVIRONMENT/bin/activate"
python --version
```

If the exact Python patch is not available from uv on your platform, use `uv python install 3.12` and replace `--python 3.12.16` with `--python 3.12`; record the actual patch. If the lockfile cannot be resolved or an archived wheel is unavailable, stop and investigate rather than silently updating the pinned checkout or installing the latest versions. Keep `uv.lock` unchanged for a controlled reproduction.

The default installation is sufficient for Newton and RSL-RL. In particular:

- No `--extra isaacsim`, `--extra all`, `--extra ov`, `--extra skrl` or `--extra rl-games` is necessary.
- There is no need to manually install the individual editable Isaac Lab modules. The root workspace declares them, and uv installs them from the checked-out `source/` directory.
- There is no need to manually install the individual NVIDIA CUDA libraries listed in `pip freeze`. They are resolved as dependencies of the selected GPU-enabled packages.
- Do not install another complete OpenUSD provider on top of `usd-exchange`; competing `pxr` providers can overwrite the same files.

The `env_isaaclab` directory in this guide is inside the pinned Isaac Lab checkout. To activate it from another terminal or from the AutoRobot workspace:

```bash
source "$HOME/robotics/IsaacLab-v9/env_isaaclab/bin/activate"
```

After setup, use the activated environment's `python` / `isaaclab` executables directly. Avoid automatic `uv run` synchronization or `uv sync` during an experiment: it can install/remove packages. If using uv as a launcher from the checkout, set the same `UV_PROJECT_ENVIRONMENT` and use `uv run --no-sync`.

## 4. Additional video and analysis dependencies

The default Isaac Lab installation already includes NumPy, SciPy, Matplotlib, Pillow, Gymnasium, TensorBoard, Hydra, HDF5 and the Newton interactive visualizer dependencies. Some less obvious packages (e.g. Transformers, Open3D, Pinocchio and USD/mesh import tools) are also explicitly declared by upstream Isaac Lab; do not remove them from the base installation merely because PPO does not directly import them.

The original environment additionally contains `opencv-python==5.1.0.95` and `ImageIO==2.38.2`. If the actual AutoRobot recording or post-processing scripts import `cv2` or `imageio`, install the corresponding packages during the human setup phase, not during the experiment. To supply both for reproducing the video workflow while protecting the base package versions:

```bash
# Run inside the activated env_isaaclab, outside the agentic campaign.
uv pip freeze --exclude-editable > "$ISAACLAB_PATH/base-constraints.txt"
uv pip install --constraint "$ISAACLAB_PATH/base-constraints.txt" \
    'opencv-python==5.1.0.95' 'ImageIO==2.38.2'
uv pip check
```

If the exact upstream lock already includes an incompatible version, or a wheel is not available, resolve the issue explicitly before changing any pins. The v9 freeze did not contain MoviePy, so do not install Isaac Lab's optional `video` extra by default; the inherited AutoRobot recorder and FFmpeg are used for v9. If trying upstream's own recording CLI separately, explicitly use a Newton capture source (`--viz newton_gl`), because `--video` without a configured visualizer can select Kit. That is a different recording workflow.

Packages such as PyBullet, LPIPS, ONNX Script, notebook widgets and unrelated UI/research tools do not need to be installed separately for the v9 PPO experiment. Some may already appear as transitive dependencies; their presence is harmless if the locked environment requires them. This is not a recommendation to uninstall packages from the original working environment.

## 5. Verify the environment before launching AutoRobot

### GPU selection and import checks

On a multi-GPU machine, identify the intended GPU, then expose only its actual UUID (replace the placeholder with the UUID printed by `nvidia-smi`):

```bash
# Example for a workstation with multiple GPUs:
export CUDA_VISIBLE_DEVICES='GPU-REPLACE-WITH-ACTUAL-UUID'
```

On a single-GPU machine, omit that export. The selected GPU normally appears as `cuda:0` inside the process. Do not copy the original author's GPU UUID to another machine.

```bash
python - <<'PY'
import sys
from importlib.metadata import version
import torch
import warp as wp
import newton
import mujoco
import mujoco_warp
import rsl_rl

assert sys.version_info[:2] == (3, 12), sys.version
assert torch.cuda.is_available(), 'CUDA GPU not available'
assert torch.cuda.device_count() == 1, 'Expected exactly one visible GPU'
assert torch.__version__ == '2.11.0+cu130', torch.__version__
assert torch.version.cuda == '13.0', torch.version.cuda

expected = {
    'isaaclab': '28.0.2',
    'rsl-rl-lib': '5.5.1',
    'newton': '1.6.1',
    'mujoco': '3.12.0',
    'mujoco-warp': '3.12.0',
    'warp-lang': '1.17.0',
    'usd-exchange': '3.0.1',
}
for name, wanted in expected.items():
    actual = version(name)
    print(f'{name}: {actual}')
    assert actual == wanted, (name, actual, wanted)

for name in ['torchvision', 'numpy', 'gymnasium', 'scipy', 'matplotlib']:
    print(f'{name}: {version(name)}')
print('Python:', sys.version)
print('GPU:', torch.cuda.get_device_name(0))
print('GPU test:', (torch.ones(8, device='cuda:0') * 2).sum().item())
wp.init()
print('Warp devices:', wp.get_devices())
PY

uv pip check
ffmpeg -version | head -n 1
ffprobe -version | head -n 1
ffmpeg -hide_banner -encoders 2>/dev/null | grep libx264
```

A failing assertion indicates that the reference environment has not been reproduced. Do not ignore it. Auxiliary package versions printed without assertions should be compared against the reference table and recorded in the experiment audit.

### Registered Go2 task and bounded training smoke test

With the environment active, return to the Isaac Lab source directory:

```bash
cd "$HOME/robotics/IsaacLab-v9"
isaaclab list_envs --show_presets
```

The exact pinned checkout registers the native tasks `Isaac-Velocity-Flat-UnitreeGo2` and `Isaac-Velocity-Rough-UnitreeGo2`. Older documented task IDs (such as `Isaac-Velocity-Flat-Unitree-Go2-v0`) belong to different versions.

Test a small, native flat-terrain task with Newton/MJWarp and RSL-RL before executing the custom AutoRobot campaign:

```bash
isaaclab train --task Isaac-Velocity-Flat-UnitreeGo2 \
    --rl_library rsl_rl --device cuda:0 --viz none \
    --num_envs 16 --max_iterations 2 --seed 45 \
    physics=newton_mjwarp
```

This exercises the actual robot asset, physics, vectorized environment, GPU kernels and PPO optimization. The first run may take longer because assets and kernels are initialized. Ensure there are no import, asset, CUDA, contact or training failures and that the small run terminates with checkpoint/log artifacts. Two iterations are an installation test, not a locomotion-quality test. These smoke-test weights must never initialize a measured AutoRobot seed.

If needed, test the native Newton viewer on a machine with a supported display:

```bash
isaaclab play --task Isaac-Velocity-Flat-UnitreeGo2 \
    --rl_library rsl_rl --checkpoint latest --num_envs 1 \
    --viz newton_gl physics=newton_mjwarp
```

Stop playback manually. This does not substitute for testing the inherited AutoRobot recording scripts. Before a measured campaign, also perform a short recording using the exact custom recorder, verify H.264/yuv420p encoding, frame count and duration with ffprobe, and ensure the robot is visible. Headless GLFW/OpenGL failures require a supported rendering context, not a change to the physics backend.

## 6. Start the AutoRobot experiment

The [AutoRobot v9 directory](https://github.com/Koziev/so101-lab/tree/main/experiments/autorobot_v9) in the SO-101 Lab repository contains the modular agent specifications. Copy it to a dedicated working directory, e.g. `~/polygon/autorobot_v9`. You can obtain it from a checkout of the SO-101 Lab repository. Do not overwrite an existing campaign.

**Important reproducibility limitation:** the published v9 specification directory is not a complete standalone training implementation. `BASELINE_RECIPE.md` expects read-only sources from the original AutoRobot v5.2 exp006 and v8 fixed800/curriculum workspaces (environment/oracle/reward code, configs, evaluation and recording implementations, and historical diagnostic checkpoint). To independently reproduce V9-C01, obtain these exact artifacts and hashes as well. The native Go2 smoke test above is not a reproduction of the custom v9 arena/reward/curriculum. A native reference-policy experiment or a reimplementation without those artifacts must be labeled as a new study.

Once dependencies and inputs are available:

```bash
source "$HOME/robotics/IsaacLab-v9/env_isaaclab/bin/activate"
cd "$HOME/polygon/autorobot_v9"
# Start your already-configured OpenCode session here.
opencode
```

Submit the prompt from the project's README:

> Read TASK.md, follow all referenced specification modules and the current campaign manifest, then execute the authorized campaign. Preserve all artifacts and respect the approved budgets.

OpenCode is the research-agent harness, not a dependency of the trained policy. Install/configure it separately if needed using its own official instructions; no particular paid LLM provider is required by the simulator. The agent must not install or upgrade packages, drivers or system software, or edit the shared Isaac Lab checkout during a campaign. Limit writes, logs and caches to the authorized workspace as described by `RESOURCES_AND_CONSTRAINTS.md`. Count any GPU preflight/smoke work performed **as part of the campaign** toward its authorized cap.

## 7. Save a reproducibility record

Keep the original `uv.lock` and record the actual environment after setup. Run the following from the AutoRobot working directory with the environment active and `ISAACLAB_PATH` set to the pinned checkout:

```bash
mkdir -p environment_provenance
python --version > environment_provenance/python_version.txt
uv pip freeze > environment_provenance/pip_freeze.txt
nvidia-smi > environment_provenance/nvidia_smi.txt
ffmpeg -version > environment_provenance/ffmpeg_version.txt
git -C "$ISAACLAB_PATH" rev-parse HEAD > environment_provenance/isaaclab_commit.txt
git -C "$ISAACLAB_PATH" status --porcelain > environment_provenance/isaaclab_git_status.txt
cp "$ISAACLAB_PATH/uv.lock" environment_provenance/uv.lock
sha256sum environment_provenance/uv.lock > environment_provenance/uv.lock.sha256
```

Retain the actual robot asset revision/hash, resolved training/evaluation configs and source hashes as required in the task specifications. A freeze is valuable for documenting what was installed, but installing every entry from a freeze is not the recommended way to create a clean environment.

## References

- [Isaac Lab — exact source revision](https://github.com/isaac-sim/IsaacLab/tree/0e073af84d22439a71dcbb5078d37e354673c058)
- [Installation instructions at that revision](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/docs/source/isaaclab/installation.rst)
- [Quickstart and backend selection](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/docs/source/isaaclab/quickstart.rst)
- [Upstream dependency declaration](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/pyproject.toml)
- [Go2 task registration at the pinned revision](https://github.com/isaac-sim/IsaacLab/blob/0e073af84d22439a71dcbb5078d37e354673c058/source/isaaclab_tasks/isaaclab_tasks/core/velocity/config/go2/__init__.py)
- [uv locking and syncing](https://docs.astral.sh/uv/concepts/projects/sync/)

**Validation status:** this guide was checked against the pinned source, official installation and CLI instructions, and the original environment audit and freeze. It has not yet been executed end-to-end on a clean RTX 5080 workstation. Run the verification and smoke steps before treating it as a tested installation recipe.
