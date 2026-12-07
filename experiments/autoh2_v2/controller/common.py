#!/usr/bin/env python3
"""Shared controller-side geometry and policy interface.

Controller code receives a read-only URDF model and plain observation
dictionaries.  It never receives the PyBullet plant or evaluator.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

from trusted.model import H2Urdf, make_transform


def load_json(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class PolicyBase:
    name = "base"

    def __init__(self, cfg: dict, model: H2Urdf, constants: dict):
        self.cfg = cfg
        self.model = model
        self.constants = constants
        self.h0 = float(constants["h0_pelvis_m"])
        self.sole_offset = float(constants["foot_sole_offset_m"])
        self.weight = float(constants["weight_n"])
        self.joint_names = [j.name for j in model.actuated_joints()]
        self.q_seed = {
            "left": np.array([-0.30, 0.0, 0.0, 0.50, 0.0, -0.25]),
            "right": np.array([-0.30, 0.0, 0.0, 0.50, 0.0, -0.25]),
        }
        self.last_q: Dict[str, float] = {}

    # ------------------------------------------------------------------
    def solve_legs(
        self,
        base_link_pos: np.ndarray,
        base_R: np.ndarray,
        foot_pos: Dict[str, np.ndarray],
        foot_R: Optional[Dict[str, np.ndarray]] = None,
    ) -> Dict[str, float]:
        q_out: Dict[str, float] = {}
        for side in ("left", "right"):
            R = np.eye(3) if foot_R is None else foot_R[side]
            q, ok, res = self.model.leg_ik_world(
                side, base_link_pos, base_R, foot_pos[side], R,
                q_seed=self.q_seed[side], max_iters=80,
            )
            if ok:
                self.q_seed[side] = q
            for name, value in zip(self.model.leg_joint_names[side], q):
                q_out[name] = float(value)
        return q_out

    def nominal_pose(self) -> tuple:
        margin = float(self.cfg.get("base_height_margin_m", -0.03))
        base_z = self.h0 + margin
        base_link = np.array([0.0, 0.0, base_z], dtype=float)
        y0 = float(self.cfg.get("stance_y_m", 0.09))
        x0 = float(self.cfg.get("foot_x_m", 0.0))
        clearance = float(self.cfg.get("foot_clearance_margin_m", 0.001))
        zf = self.sole_offset + clearance
        foot = {
            "left": np.array([x0, y0, zf], dtype=float),
            "right": np.array([x0, -y0, zf], dtype=float),
        }
        q = self.solve_legs(base_link, np.eye(3), foot)
        return base_link, foot, q

    def initial_state(self) -> dict:
        base_link, foot, q = self.nominal_pose()
        for name, value in q.items():
            self.last_q[name] = value
        return {
            "q": {name: float(self.last_q.get(name, 0.0)) for name in self.joint_names},
            "base_link_position": [float(v) for v in base_link],
            "base_orientation": [0.0, 0.0, 0.0, 1.0],
            "foot_targets": {k: [float(x) for x in v] for k, v in foot.items()},
        }

    def act(self, obs: dict) -> dict:
        raise NotImplementedError

    def command(
        self,
        q_des: Dict[str, float],
        phase: str,
        tau_ff: Optional[Dict[str, float]] = None,
    ) -> dict:
        q_all = {name: float(q_des.get(name, self.last_q.get(name, 0.0))) for name in self.joint_names}
        self.last_q.update(q_all)
        out = {
            "q_des": q_all,
            "phase": phase,
            "tau_ff": tau_ff or {},
        }
        out.update(self.actuation_settings())
        return out

    def actuation_settings(self) -> dict:
        return {
            "mode": self.cfg.get("actuation", "position"),
            "position_gain": float(self.cfg.get("position_gain", 2.0)),
            "velocity_gain": float(self.cfg.get("velocity_gain", 0.5)),
        }
