"""Native CPU MuJoCo sim2sim transfer package (campaign V17-SIM2SIM-C01).

Importing this package first forces all controllable cache/temp/bytecode paths
inside autorobot_v17, independently of any inherited shell environment, and
hides CUDA devices from the native runtime.  Public submodules are imported
lazily by callers.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

V17_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = V17_ROOT / ".cache" / "sim2sim"
TMP_ROOT = CACHE_ROOT / "tmp"


def configure_env() -> dict:
    """Force all runtime caches/temp/bytecode inside v17; no GPU visibility."""
    for d in (
        CACHE_ROOT, TMP_ROOT, CACHE_ROOT / "xdg", CACHE_ROOT / "torch",
        CACHE_ROOT / "matplotlib", CACHE_ROOT / "cuda", CACHE_ROOT / "pycache",
        CACHE_ROOT / "torch_extensions", CACHE_ROOT / "triton", CACHE_ROOT / "warp",
        CACHE_ROOT / "mujoco", CACHE_ROOT / "numba",
    ):
        d.mkdir(parents=True, exist_ok=True)
    forced = {
        "XDG_CACHE_HOME": CACHE_ROOT / "xdg",
        "TORCH_HOME": CACHE_ROOT / "torch",
        "MPLCONFIGDIR": CACHE_ROOT / "matplotlib",
        "WARP_CACHE_PATH": CACHE_ROOT / "warp",
        "CUDA_CACHE_PATH": CACHE_ROOT / "cuda",
        "TMPDIR": TMP_ROOT,
        "TEMP": TMP_ROOT,
        "TMP": TMP_ROOT,
        "PYTHONPYCACHEPREFIX": CACHE_ROOT / "pycache",
        "TORCH_EXTENSIONS_DIR": CACHE_ROOT / "torch_extensions",
        "TRITON_CACHE_DIR": CACHE_ROOT / "triton",
        "NUMBA_CACHE_DIR": CACHE_ROOT / "numba",
        "MUJOCO_HOME": CACHE_ROOT / "mujoco",
    }
    for k, v in forced.items():
        os.environ[k] = str(v)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    # Verified software Mesa llvmpipe via hidden GLFW context (no EGL/GPU path).
    os.environ["MUJOCO_GL"] = "glfw"
    os.environ["LIBGL_ALWAYS_SOFTWARE"] = "1"
    os.environ["GALLIUM_DRIVER"] = "llvmpipe"
    os.environ["MESA_LOADER_DRIVER_OVERRIDE"] = "llvmpipe"
    sys.dont_write_bytecode = True
    return {k: os.environ[k] for k in list(forced) + ["MUJOCO_GL", "LIBGL_ALWAYS_SOFTWARE"] if k in os.environ}


configure_env()

__all__ = ["V17_ROOT", "CACHE_ROOT", "TMP_ROOT", "configure_env"]
