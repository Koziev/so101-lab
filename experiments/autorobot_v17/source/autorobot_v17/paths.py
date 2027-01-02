"""Paths and read-only source resolution for AutoRobot v17."""
from __future__ import annotations

import os
import sys
from pathlib import Path

V17_ROOT = Path(__file__).resolve().parents[1]
POLYGON_ROOT = V17_ROOT.parent

V13_ROOT = POLYGON_ROOT / "autorobot_v13"
V14_ROOT = POLYGON_ROOT / "autorobot_v14"
V15_ROOT = POLYGON_ROOT / "autorobot_v15"
V16_ROOT = POLYGON_ROOT / "autorobot_v16"

SOURCE_PATHS = [
    V13_ROOT / "src",
    V14_ROOT / "src",
    V15_ROOT / "src",
    V16_ROOT / "src",
    V16_ROOT / "afr_round3",
    V16_ROOT / "afr_stabilize",
    V16_ROOT / "afr_stabilize_r3",
    V16_ROOT / "afr_round3_5",
    V16_ROOT / "go2_recovery_lab_v3",
]

OUTPUT_ROOT = V17_ROOT / "output" / "V17_SWITCH_R01"


def add_source_paths() -> None:
    for p in SOURCE_PATHS:
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)


def configure_local_caches() -> None:
    """Keep controllable bytecode/cache writes inside v17."""
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    cache = V17_ROOT / ".cache"
    cache.mkdir(parents=True, exist_ok=True)
    for k in ("XDG_CACHE_HOME", "TORCH_HOME", "MPLCONFIGDIR"):
        os.environ.setdefault(k, str(cache / k.lower().replace("_", "-")))
