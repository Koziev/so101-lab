#!/usr/bin/env python3
"""Protocol loading and workspace paths for AutoH2 v2."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_PATH = ROOT / "config" / "protocol.json"
HASHES_PATH = ROOT / "artifacts" / "protocol_hashes.json"
AUDIT_PATH = ROOT / "artifacts" / "model_audit.json"
STATE_PATH = ROOT / "artifacts" / "state.json"
LOG_PATH = ROOT / "artifacts" / "experiment_log.jsonl"

JOINT_GROUPS = {
    "left_leg": [
        "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
        "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
    ],
    "right_leg": [
        "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
        "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
    ],
    "waist": ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"],
    "head": ["head_pitch_joint", "head_yaw_joint"],
    "left_arm": [
        "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint", "left_elbow_joint",
        "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    ],
    "right_arm": [
        "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint", "right_elbow_joint",
        "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
    ],
}


def load_protocol(path: Optional[Path] = None) -> dict:
    path = path or PROTOCOL_PATH
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_protocol(protocol: dict, path: Optional[Path] = None) -> None:
    path = path or PROTOCOL_PATH
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(protocol, f, indent=2)
        f.write("\n")
    tmp.replace(path)


def model_constants(protocol: dict) -> dict:
    m = protocol["model"]
    return {
        "h0_pelvis_m": float(m["h0_pelvis_m"]),
        "loaded_mass_kg": float(m["loaded_mass_kg"]),
        "weight_n": float(m["weight_n"]),
        "foot_sole_offset_m": float(m["foot_sole_offset_m"]),
        "pelvis_inertial_offset_m": list(m["pelvis_inertial_offset_m"]),
        "foot_links": dict(m["foot_links"]),
        "urdf_root": m["urdf_root"],
        "urdf_rel": m["urdf_rel"],
    }


def require_frozen(protocol: dict) -> None:
    if not protocol.get("frozen"):
        raise RuntimeError(
            "protocol is not frozen; run scripts/freeze_protocol.py after the "
            "model audit and evaluator tests and obtain human approval before tuning"
        )
