#!/usr/bin/env python3
"""Bounded actuator interfaces and model-based gravity feed-forward.

The plant remains free-floating.  The gravity compensator uses a *separate*
fixed-base PyBullet instance of the same unmodified URDF only to evaluate the
joint-space gravity torque at the current configuration.  It does not touch the
plant, the evaluator state or the measured trial.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import pybullet as p
import pybullet_data

from .model import quat_to_matrix


class GravityCompensator:
    def __init__(self, urdf_root: str, urdf_rel: str, gravity: Sequence[float]):
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setAdditionalSearchPath(urdf_root)
        self.gravity_world = np.array(gravity, dtype=float)
        p.setGravity(*[float(v) for v in self.gravity_world])
        self.rid = p.loadURDF(
            urdf_rel, basePosition=[0.0, 0.0, 0.0], useFixedBase=True,
            flags=p.URDF_USE_INERTIA_FROM_FILE,
        )
        self.movable = [
            i for i in range(p.getNumJoints(self.rid))
            if p.getJointInfo(self.rid, i)[2] != p.JOINT_FIXED
        ]
        self.names = [p.getJointInfo(self.rid, i)[1].decode() for i in self.movable]
        self.name_to_local = {n: k for k, n in enumerate(self.names)}

    def close(self) -> None:
        try:
            p.disconnect(self.client)
        except Exception:
            pass

    def compute(self, q_by_name: Dict[str, float], base_R: Optional[np.ndarray] = None) -> np.ndarray:
        if base_R is not None:
            g_local = np.asarray(base_R, dtype=float).T @ self.gravity_world
            p.setGravity(*[float(v) for v in g_local])
        else:
            p.setGravity(*[float(v) for v in self.gravity_world])
        q = [float(q_by_name.get(name, 0.0)) for name in self.names]
        for joint_idx, value in zip(self.movable, q):
            p.resetJointState(self.rid, joint_idx, value, 0.0)
        zeros = [0.0] * len(q)
        tau = p.calculateInverseDynamics(self.rid, q, zeros, zeros)
        return np.asarray(tau, dtype=float)


def gains_to_array(
    gains: dict,
    movable_names: Sequence[str],
) -> np.ndarray:
    """Resolve a gain dict with ``default`` and per-joint or per-group keys."""
    default = float(gains.get("default", 0.0))
    out = np.full(len(movable_names), default, dtype=float)
    groups = gains.get("groups", {})
    for k, name in enumerate(movable_names):
        if name in gains:
            out[k] = float(gains[name])
            continue
        for prefix, value in groups.items():
            if name.startswith(prefix):
                out[k] = float(value)
                break
    return out


def pd_torque(
    q: np.ndarray,
    qd: np.ndarray,
    q_des: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    tau_ff: Optional[np.ndarray],
    effort: np.ndarray,
) -> np.ndarray:
    tau = kp * (q_des - q) - kd * qd
    if tau_ff is not None:
        tau = tau + tau_ff
    return np.clip(tau, -effort, effort)
