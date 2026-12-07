#!/usr/bin/env python3
"""Compressed per-step CSV telemetry with named units."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
from typing import Sequence

import numpy as np


def _fmt(x) -> str:
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if not np.isfinite(v):
            return ""
        return f"{v:.9g}"
    return str(x)


def _json_points(points: Sequence[np.ndarray]) -> str:
    if not points:
        return ""
    return ";".join(",".join(f"{float(v):.6g}" for v in pt) for pt in points)


class TelemetryWriter:
    def __init__(self, path: Path, movable_names: Sequence[str], metadata: dict):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.movable_names = list(movable_names)
        self.metadata = metadata
        self.f = gzip.open(path, "wt", newline="", encoding="utf-8")
        self.writer = csv.writer(self.f)
        self.header = self._header()
        self.writer.writerow(self.header)
        self.rows = 0

    def _base_header(self) -> list:
        return [
            "t_sim", "stage_phase", "controller_phase",
            "pelvis_x", "pelvis_y", "pelvis_z",
            "pelvis_qx", "pelvis_qy", "pelvis_qz", "pelvis_qw",
            "base_com_x", "base_com_y", "base_com_z",
            "base_vx", "base_vy", "base_vz", "base_wx", "base_wy", "base_wz",
            "roll_deg", "pitch_deg", "yaw_deg",
            "com_x", "com_y", "com_z", "com_vx", "com_vy", "com_vz",
            "cop_x", "cop_y", "com_margin_m", "support_area_m2", "support_valid",
            "capture_x", "capture_y", "capture_valid",
            "left_frame_x", "left_frame_y", "left_frame_z",
            "left_frame_qx", "left_frame_qy", "left_frame_qz", "left_frame_qw",
            "left_aabb_min_z", "left_clearance_m",
            "left_n_contacts", "left_normal_force_n", "left_loaded",
            "left_cop_x", "left_cop_y", "left_contact_points", "left_contact_forces",
            "right_frame_x", "right_frame_y", "right_frame_z",
            "right_frame_qx", "right_frame_qy", "right_frame_qz", "right_frame_qw",
            "right_aabb_min_z", "right_clearance_m",
            "right_n_contacts", "right_normal_force_n", "right_loaded",
            "right_cop_x", "right_cop_y", "right_contact_points", "right_contact_forces",
            "total_normal_force_n", "total_normal_force_frac",
            "nonfoot_contacts", "nonfoot_links", "self_contacts",
            "support_polygon", "fall_flag", "nonfoot_flag",
            "attitude_fall_flag", "height_fall_flag",
            "m1_attitude_flag", "m1_height_flag",
            "m2_attitude_flag", "m2_height_flag",
            "actuator_position_violation_rad",
            "actuator_target_violation_rad",
            "actuator_velocity_violation_rad_s",
            "actuator_effort_violation_nm",
            "effort_saturation_any",
            "left_foot_drift_m", "right_foot_drift_m",
            "pelvis_drift_m",
        ]

    def _header(self) -> list:
        h = self._base_header()
        for prefix in ("q", "qd", "qdes", "tau_cmd", "tau_applied"):
            h += [f"{prefix}_{n}" for n in self.movable_names]
        for prefix in ("lim_lower", "lim_upper", "lim_effort", "lim_velocity"):
            h += [f"{prefix}_{n}" for n in self.movable_names]
        return h

    def write(self, row: dict) -> None:
        vals = [row.get(k, "") for k in self._base_header()]
        for prefix in ("q", "qd", "qdes", "tau_cmd", "tau_applied"):
            vals += [row.get(prefix, [])[i] for i in range(len(self.movable_names))]
        for prefix in ("lim_lower", "lim_upper", "lim_effort", "lim_velocity"):
            vals += [row.get(prefix, [])[i] for i in range(len(self.movable_names))]
        self.writer.writerow([_fmt(v) for v in vals])
        self.rows += 1

    def close(self) -> None:
        self.f.close()

    def write_metadata(self) -> None:
        meta_path = self.path.with_suffix(".meta.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump({**self.metadata, "rows": self.rows, "telemetry": str(self.path)}, f, indent=2)
            f.write("\n")
