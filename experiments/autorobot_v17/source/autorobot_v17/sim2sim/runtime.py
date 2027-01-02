"""CPU actor assembly for the native MuJoCo runtime (no Isaac imports)."""
from __future__ import annotations

import torch

from ..adapters import RecoveryAdapter, StabilizeAdapter, WalkAdapter
from ..r15.adapter_r15 import build_candidate_keep_adapter_r15
from ..util import sha256_file


def set_cpu_threads(n: int = 1):
    try:
        torch.set_num_threads(int(n))
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def verify_actor_hashes() -> dict:
    from ..constants import REGISTRY, MOVE_FEET
    from ..r15.protocol_r15 import (
        C03_CHECKPOINT_PATH, C03_CHECKPOINT_SHA, C03_ADAPTER_PATH, C03_ADAPTER_SHA,
        C03_ACTION_CODEC_PATH, C03_ACTION_CODEC_SHA,
    )
    checks = {}
    for k in ("WALK_DPVC", "RECOVER_BACK", "RECOVER_LEFT", "RECOVER_RIGHT", "RECOVERY_STABILIZE"):
        p = REGISTRY[k]["path"]; exp = REGISTRY[k]["sha256"]
        act = sha256_file(p) if p.is_file() else None
        checks[k] = {"path": str(p), "expected": exp, "actual": act, "ok": bool(act == exp)}
    for name, p, exp in (
        ("KEEP_POSE_C03_B", C03_CHECKPOINT_PATH, C03_CHECKPOINT_SHA),
        ("C03_ADAPTER", C03_ADAPTER_PATH, C03_ADAPTER_SHA),
        ("C03_ACTION_CODEC", C03_ACTION_CODEC_PATH, C03_ACTION_CODEC_SHA),
    ):
        act = sha256_file(p) if p.is_file() else None
        checks[name] = {"path": str(p), "expected": exp, "actual": act, "ok": bool(act == exp)}
    # DLC deferred-only hash (never executed)
    p = MOVE_FEET["path"]; exp = MOVE_FEET["sha256"]
    act = sha256_file(p) if p.is_file() else None
    checks["MOVE_FEET_DEFERRED_ONLY"] = {"path": str(p), "expected": exp, "actual": act,
                                         "ok": bool(act == exp), "executed": False}
    return checks


def build_adapters_cpu(logging: bool = False) -> dict:
    """Load the exact six unchanged actors on CPU; optionally add R1.5 telemetry wrappers."""
    set_cpu_threads(1)
    recover = {
        "back": RecoveryAdapter("back", device="cpu"),
        "side_left": RecoveryAdapter("side_left", device="cpu"),
        "side_right": RecoveryAdapter("side_right", device="cpu"),
    }
    stabilize = StabilizeAdapter(device="cpu")
    keep = build_candidate_keep_adapter_r15(device="cpu")
    walk = WalkAdapter(device="cpu")
    meta = {"WALK_DPVC": walk, "KEEP_POSE": keep, "RECOVERY_STABILIZE": stabilize,
            "RECOVER_BACK": recover["back"], "RECOVER_LEFT": recover["side_left"],
            "RECOVER_RIGHT": recover["side_right"]}
    out = {"recover": recover, "stabilize": stabilize, "keep": keep, "walk": walk, "meta": meta}
    if logging:
        from ..r15.scheduler_r15 import LoggingWalkAdapterR15
        logw = LoggingWalkAdapterR15(walk)
        out["walk"] = logw
        out["meta"]["WALK_DPVC"] = logw
        out["cand"] = keep
        out["logw"] = logw
    return out


def adapter_device_report(adapters: dict) -> dict:
    """Confirm all actor parameters/state reside on CPU; no CUDA tensors."""
    out = {}
    for name, ad in adapters["meta"].items():
        devices = set()
        params = 0

        def walk_obj(obj, depth=0):
            nonlocal params
            if depth > 6:
                return
            if torch.is_tensor(obj):
                devices.add(obj.device.type)
            elif isinstance(obj, torch.nn.Module):
                for _, v in obj.named_parameters():
                    if torch.is_tensor(v):
                        devices.add(v.device.type); params += 1
                for _, v in obj.named_buffers():
                    if torch.is_tensor(v):
                        devices.add(v.device.type)
            elif isinstance(obj, dict):
                for v in obj.values():
                    walk_obj(v, depth + 1)
            elif isinstance(obj, (list, tuple)):
                for v in obj:
                    walk_obj(v, depth + 1)
            elif hasattr(obj, "__dict__") and not isinstance(obj, (str, bytes, int, float, bool)):
                for k, v in vars(obj).items():
                    if k in ("session", "actor", "net", "ad", "mod", "config", "checkpoint_info", "meta"):
                        walk_obj(v, depth + 1)
        walk_obj(ad)
        out[name] = {"devices": sorted(devices), "all_cpu": bool(devices <= {"cpu"}), "param_tensors": params}
    return out
