#!/usr/bin/env python3
"""Quasi-static lateral load-transfer policy (M2 candidate).

Both feet stay fixed on the ground.  The pelvis is translated laterally by leg
IK; the measured foot normal forces drive a bounded slow correction so the
target foot actually carries the requested load fraction.  No swing trajectory
is produced by this policy.
"""

from __future__ import annotations

import math
from typing import Dict

import numpy as np

from trusted.model import axis_angle_matrix

from .common import PolicyBase


def smoothstep5(x: float) -> float:
    x = min(1.0, max(0.0, float(x)))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


class TransferPolicy(PolicyBase):
    name = "transfer_m2"

    def __init__(self, cfg: dict, model, constants: dict):
        super().__init__(cfg, model, constants)
        base_link, foot, q = self.nominal_pose()
        self.initial_shift = float(cfg.get("initial_base_lateral_shift_m", 0.0))
        base_link[1] += self.initial_shift
        if abs(self.initial_shift) > 1e-9:
            q.update(self.solve_legs(base_link, np.eye(3), foot))
        self.base_link0 = base_link
        self.foot = foot
        self.q_nom = dict(q)
        self.lateral = float(cfg.get("lateral_shift_m", 0.06))
        self.T_shift = float(cfg.get("shift_time_s", 1.5))
        self.T_hold = float(cfg.get("hold_time_s", 0.7))
        self.T_return = float(cfg.get("return_time_s", 1.0))
        self.T_balance = float(cfg.get("balanced_time_s", 0.5))
        self.T_initial = float(cfg.get("initial_balanced_time_s", 0.5))
        self.cycles = int(cfg.get("cycles", 3))
        self.target_load = float(cfg.get("target_load_frac", 0.85))
        self.force_gain = float(cfg.get("force_feedback_gain", 0.0))
        self.force_limit = float(cfg.get("force_feedback_limit_m", 0.02))
        self.base_feedback_gain = float(cfg.get("base_feedback_gain", 0.0))
        self.foot_z_offset = float(cfg.get("target_foot_z_offset_m", 0.0))
        self.z_gain = float(cfg.get("load_feedback_gain_z", 0.0))
        self.z_limit = float(cfg.get("load_feedback_limit_z_m", 0.008))
        self.base_roll_rad = float(np.radians(cfg.get("base_roll_deg", 0.0)))
        self.waist_roll_rad = float(np.radians(cfg.get("waist_roll_deg", 0.0)))
        self.base_height_drop = float(cfg.get("base_height_drop_m", 0.0))
        self.foot_roll_rad = float(np.radians(cfg.get("target_foot_roll_deg", 0.0)))
        self.foot_roll_sign = float(cfg.get("target_foot_roll_sign", 1.0))
        self.roll_damp_gain = float(cfg.get("roll_damp_gain", 0.0))
        self.com_damp_gain = float(cfg.get("com_damp_gain", 0.0))
        self.waist_rate_gain = float(cfg.get("waist_rate_gain", 0.0))
        self._dz_feedback = 0.0

        # Schedule: initial balance, then [left hold, right hold] * cycles.
        self.segments = [("balance", self.T_initial, 0.0)]
        for _ in range(self.cycles):
            self.segments += [
                ("to_left", self.T_shift, +1.0),
                ("hold_left", self.T_hold, +1.0),
                ("return_left", self.T_return, +1.0),
                ("balance", self.T_balance, 0.0),
                ("to_right", self.T_shift, -1.0),
                ("hold_right", self.T_hold, -1.0),
                ("return_right", self.T_return, -1.0),
                ("balance", self.T_balance, 0.0),
            ]
        self.total_time = sum(s[1] for s in self.segments)
        self._feedback = 0.0
        self._last_t = None

    def initial_state(self) -> dict:
        q = {name: float(self.q_nom.get(name, 0.0)) for name in self.joint_names}
        return {
            "q": q,
            "base_link_position": [float(v) for v in self.base_link0],
            "base_orientation": [0.0, 0.0, 0.0, 1.0],
            "foot_targets": {
                side: [float(x) for x in self.foot[side]] for side in ("left", "right")
            },
        }

    def _segment(self, t: float):
        acc = 0.0
        for name, duration, direction in self.segments:
            if t < acc + duration:
                return name, direction, (t - acc) / max(duration, 1e-9), acc, duration
            acc += duration
        return "done", 0.0, 1.0, acc, 0.0

    def act(self, obs: dict) -> dict:
        t = float(obs["t_meas"])
        if self._last_t is None:
            self._last_t = t
        dt = max(0.0, min(0.02, t - self._last_t))
        self._last_t = t
        name, direction, u, seg_start, seg_dur = self._segment(t)

        # Smooth lateral reference.  Holds stay at the endpoint.
        if name == "balance" or name == "done":
            y_ref = 0.0
        elif name.startswith("to_"):
            y_ref = direction * self.lateral * smoothstep5(u)
        elif name.startswith("hold_"):
            y_ref = direction * self.lateral
        elif name.startswith("return_"):
            y_ref = direction * self.lateral * (1.0 - smoothstep5(u))
        else:
            y_ref = 0.0

        # Slow measured-force correction during holds.  Bounded and disabled
        # by default until tuned.
        if self.force_gain and name.startswith("hold_"):
            fl = float(obs["foot"]["left"]["normal_force"])
            fr = float(obs["foot"]["right"]["normal_force"])
            total = fl + fr
            if total > 1e-6:
                side_frac = fl / total if direction > 0 else fr / total
                err = self.target_load - side_frac
                self._feedback += self.force_gain * err * dt
                self._feedback = float(
                    np.clip(self._feedback, -self.force_limit, self.force_limit)
                )
        if name not in ("hold_left", "hold_right"):
            self._feedback *= max(0.0, 1.0 - 0.5 * dt)

        # Differential target-foot height bias.  During a transfer, the target
        # foot is commanded slightly lower while the other foot stays at the
        # same world target; measured load can be fed back into this bias.
        if name in ("to_left", "hold_left", "return_left"):
            target_side = "left"
        elif name in ("to_right", "hold_right", "return_right"):
            target_side = "right"
        else:
            target_side = None
        if target_side is None:
            z_scale = 0.0
        elif name.startswith("to_"):
            z_scale = smoothstep5(u)
        elif name.startswith("hold_"):
            z_scale = 1.0
        else:
            z_scale = 1.0 - smoothstep5(u)

        if self.z_gain and target_side is not None and name.startswith(("to_", "hold_")):
            fl = float(obs["foot"]["left"]["normal_force"])
            fr = float(obs["foot"]["right"]["normal_force"])
            total = fl + fr
            if total > 1e-6:
                side_frac = fl / total if target_side == "left" else fr / total
                err = self.target_load - side_frac
                self._dz_feedback += self.z_gain * err * dt
                self._dz_feedback = float(
                    np.clip(self._dz_feedback, 0.0, self.z_limit)
                )
        if not (target_side is not None and name.startswith(("to_", "hold_"))):
            self._dz_feedback *= max(0.0, 1.0 - 0.5 * dt)

        foot_target = self.foot
        if target_side is not None:
            dz = (self.foot_z_offset + self._dz_feedback) * z_scale
            if dz > 0:
                foot_target = {
                    "left": self.foot["left"].copy(),
                    "right": self.foot["right"].copy(),
                }
                foot_target[target_side][2] -= dz

        roll_rad = 0.0
        if target_side is not None and self.base_roll_rad:
            roll_rad = -direction * self.base_roll_rad * z_scale
        base_R = axis_angle_matrix((1.0, 0.0, 0.0), roll_rad)

        wx = float(obs["base_ang_vel"][0])
        com_vy = float(obs["com_vel"][1])
        y_target = (
            y_ref
            + direction * self._feedback
            + self.roll_damp_gain * wx
            - self.com_damp_gain * com_vy
        )
        base_link = self.base_link0.copy()
        base_link[1] = float(y_target)
        if target_side is not None:
            base_link[2] -= self.base_height_drop * z_scale

        # Optional measured-base correction: keep the requested foot targets
        # fixed in the world while biasing the IK base toward the target.
        if self.base_feedback_gain:
            actual = obs["pelvis_pos"]
            base_link[0:2] = actual[0:2] + self.base_feedback_gain * (
                base_link[0:2] - actual[0:2]
            )
            base_link[2] = actual[2] + self.base_feedback_gain * (
                self.base_link0[2] - actual[2]
            )

        foot_R = {"left": np.eye(3), "right": np.eye(3)}
        if target_side is not None and self.foot_roll_rad:
            foot_R[target_side] = axis_angle_matrix(
                (1.0, 0.0, 0.0),
                self.foot_roll_sign * self.foot_roll_rad * z_scale,
            )
        q = self.solve_legs(base_link, base_R, foot_target, foot_R)
        # Keep the upper body/arms near the nominal pose, except for an
        # optional lateral waist compensation that shifts upper-body COM.
        for joint, value in self.q_nom.items():
            q.setdefault(joint, value)
        if target_side is not None and self.waist_roll_rad:
            q["waist_roll_joint"] = -direction * self.waist_roll_rad * z_scale
        if self.waist_rate_gain:
            q["waist_roll_joint"] = q.get("waist_roll_joint", 0.0) - self.waist_rate_gain * float(obs["base_ang_vel"][0])
        return self.command(q, name)

    def schedule_summary(self) -> dict:
        return {
            "segments": [{"name": n, "duration": d, "direction": dr} for n, d, dr in self.segments],
            "total_time_s": self.total_time,
            "lateral_shift_m": self.lateral,
            "target_load_frac": self.target_load,
        }
