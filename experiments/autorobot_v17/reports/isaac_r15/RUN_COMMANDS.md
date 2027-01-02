# Run commands — V17-SWITCH-R01_5

```bash
cd <WORKSPACE_ROOT>/autorobot_v17
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=GPU-66251a8f-65de-f508-e71c-e225a16d7f90
export TMPDIR=$PWD/.cache/tmp TEMP=$TMPDIR TMP=$TMPDIR
export XDG_CACHE_HOME=$PWD/.cache/xdg TORCH_HOME=$PWD/.cache/torch MPLCONFIGDIR=$PWD/.cache/matplotlib
export WARP_CACHE_PATH=$PWD/.cache/warp CUDA_CACHE_PATH=$PWD/.cache/cuda
export PYTHONPYCACHEPREFIX=$PWD/.cache/pycache TORCH_EXTENSIONS_DIR=$PWD/.cache/torch_extensions TRITON_CACHE_DIR=$PWD/.cache/triton
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$MPLCONFIGDIR" "$WARP_CACHE_PATH" "$CUDA_CACHE_PATH" "$PYTHONPYCACHEPREFIX" "$TORCH_EXTENSIONS_DIR" "$TRITON_CACHE_DIR"
PY=<HOME>/anaconda3/envs/env_isaaclab/bin/python
$PY -m autorobot_v17.run_r15 --stage audit
$PY -m autorobot_v17.run_r15 --stage forensic
$PY -m autorobot_v17.run_r15 --stage tests
$PY -m autorobot_v17.run_r15 --stage freeze
$PY -m autorobot_v17.run_r15 --stage preflight --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage main_back_video --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage main_side_right_video --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage main_side_left_video --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage control_back_045_video --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage headless_pairs --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage recovery_regression --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage recovery_regression_video_optional --gpu-budget-seconds 1200
$PY -m autorobot_v17.run_r15 --stage report
```

Note: freeze stage writes `configs/manifest_frozen_r15.json` before GPU stages (run after forensic/tests, before preflight).
