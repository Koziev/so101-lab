#!/usr/bin/env python3
"""Unsupported two-foot standing policy (M1 candidate).

The policy holds a geometric crouch computed by analytic leg IK.  Optional
attitude feedback adjusts the ankle-roll/ankle-pitch targets; the feedback
gains are controller parameters and are not part of the trusted evaluator.
"""

from __future__ import annotations

import numpy as np

from .common import PolicyBase


class HoldPolicy(PolicyBase):
    name = "stand_m1"

    def __init__(self, cfg: dict, model, constants: dict):
        super().__init__(cfg, model, constants)
        base_link, foot, q = self.nominal_pose()
        self.base_link = base_link
        self.foot = foot
        self.q_nom = dict(q)
        self.roll_gain = float(cfg.get("roll_gain", 0.0))
        self.pitch_gain = float(cfg.get("pitch_gain", 0.0))
        self.roll_damp = float(cfg.get("roll_damp", 0.0))
        self.pitch_damp = float(cfg.get("pitch_damp", 0.0))
        self.load_balance_gain = float(cfg.get("load_balance_gain", 0.0))
        self.base_lateral_shift = float(cfg.get("base_lateral_shift_m", 0.0))
        self.load_shift_gain = float(cfg.get("load_shift_gain", 0.0))
        self.load_shift_limit = float(cfg.get("load_shift_limit_m", 0.02))
        self._dy = self.base_lateral_shift
        self._last_t = None

    def act(self, obs: dict) -> dict:
        # Optional very slow lateral pelvis shift driven by measured foot load.
        # This is a standing balance aid, not a gait: both feet remain planted.
        t = float(obs.get("t_meas", 0.0))
        dt = 0.0 if self._last_t is None else max(0.0, min(0.02, t - self._last_t))
        self._last_t = t
        if self.load_shift_gain:
            fl = float(obs["foot"]["left"]["normal_force"])
            fr = float(obs["foot"]["right"]["normal_force"])
            total = fl + fr
            if total > 1e-6:
                err = 0.5 - fl / total
                self._dy += self.load_shift_gain * err * dt
                self._dy = float(np.clip(
                    self._dy, -self.load_shift_limit, self.load_shift_limit
                ))
        if self.load_shift_gain or abs(self._dy) > 1e-9:
            base = self.base_link.copy()
            base[1] += self._dy
            q = dict(self.q_nom)
            q.update(self.solve_legs(base, np.eye(3), self.foot))
        else:
            q = dict(self.q_nom)
        # Attitude feedback on the ankles.  Signs are controller parameters and
        # are documented/verified in the experiment log when enabled.
        roll = obs["roll"] if "roll" in obs else 0.0
        pitch = obs["pitch"] if "pitch" in obs else 0.0
        wx, wy = float(obs["base_ang_vel"][0]), float(obs["base_ang_vel"][1])
        if self.roll_gain or self.roll_damp:
            corr = self.roll_gain * roll + self.roll_damp * wx
            q["left_ankle_roll_joint"] = q.get("left_ankle_roll_joint", 0.0) + corr
            q["right_ankle_roll_joint"] = q.get("right_ankle_roll_joint", 0.0) + corr
        if self.pitch_gain or self.pitch_damp:
            corr = self.pitch_gain * pitch + self.pitch_damp * wy
            q["left_ankle_pitch_joint"] = q.get("left_ankle_pitch_joint", 0.0) + corr
            q["right_ankle_pitch_joint"] = q.get("right_ankle_pitch_joint", 0.0) + corr
        # Optional differential load balancing by tiny ankle-roll offsets.
        if self.load_balance_gain:
            fl = obs["foot"]["left"]["normal_force"]
            fr = obs["foot"]["right"]["normal_force"]
            total = fl + fr
            if total > 1e-6:
                err = (fr - fl) / total
                corr = self.load_balance_gain * err
                q["left_ankle_roll_joint"] = q.get("left_ankle_roll_joint", 0.0) + corr
                q["right_ankle_roll_joint"] = q.get("right_ankle_roll_joint", 0.0) - corr
        return self.command(q, "hold")
