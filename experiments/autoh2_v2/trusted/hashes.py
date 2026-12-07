#!/usr/bin/env python3
"""File hashes and protocol-freeze verification for the trusted layer."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable

ROOT = Path(__file__).resolve().parents[1]

# Files covered by the freeze.  The evaluator, metrics, runner, plant, model
# loader and protocol are trusted; controller code is intentionally excluded.
TRUSTED_FILES = [
    "trusted/__init__.py",
    "trusted/model.py",
    "trusted/protocol.py",
    "trusted/hashes.py",
    "trusted/plant.py",
    "trusted/actuation.py",
    "trusted/metrics.py",
    "trusted/evaluator.py",
    "trusted/telemetry.py",
    "trusted/video.py",
    "trusted/runner.py",
    "scripts/run_trial.py",
    "scripts/__init__.py",
    "scripts/state.py",
    "scripts/audit_m0.py",
    "scripts/freeze_protocol.py",
    "scripts/evaluator_selftest.py",
    "scripts/supervisor_selftest.py",
    "scripts/supervisor.py",
    "visualize_unitree_URDF.py",
]

MODEL_FILES = ["config/protocol.json", "artifacts/model_audit.json"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def relative_hashes(paths: Iterable[str | Path]) -> Dict[str, str]:
    out = {}
    for rel in paths:
        path = ROOT / rel
        if path.exists():
            out[str(rel)] = sha256_file(path)
        else:
            out[str(rel)] = None
    return out


def compute_hashes(protocol: dict) -> dict:
    trusted = relative_hashes(TRUSTED_FILES)
    model = relative_hashes(MODEL_FILES)
    urdf = Path(protocol["model"]["urdf_root"]) / protocol["model"]["urdf_rel"]
    urdf_hash = sha256_file(urdf) if urdf.exists() else None
    return {
        "protocol_version": protocol.get("protocol_version"),
        "trusted": trusted,
        "model": model,
        "urdf": {"path": str(urdf), "sha256": urdf_hash},
    }


def write_json_atomic(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def verify_frozen(protocol: dict, hashes_path: Path) -> tuple[bool, list[str]]:
    """Return (ok, problems).  Hash equality is not a sandbox."""
    if not protocol.get("frozen"):
        return False, ["protocol is not frozen"]
    if not hashes_path.exists():
        return False, [f"missing freeze manifest {hashes_path}"]
    with open(hashes_path, "r", encoding="utf-8") as f:
        expected = json.load(f)
    actual = compute_hashes(protocol)
    problems = []
    for group in ("trusted", "model", "urdf"):
        exp = expected.get(group, {})
        act = actual.get(group, {})
        if group == "urdf":
            if exp.get("sha256") != act.get("sha256"):
                problems.append(f"urdf hash mismatch: {exp.get('sha256')} != {act.get('sha256')}")
            continue
        for key, value in exp.items():
            if act.get(key) != value:
                problems.append(f"{group}/{key} changed")
        for key in act:
            if key not in exp:
                problems.append(f"{group}/{key} added after freeze")
    return (not problems), problems
