#!/usr/bin/env python3
"""Contact-aware M2 controller (M2-WBC).

The reference configurations are the statically feasible poses found by the
separate equilibrium study (narrow stance, COM over the target foot).  Both
feet stay fixed on the ground.  A smooth schedule moves the pelvis, waist and
arms between a balanced pose and left/right transfer poses, and leg IK keeps
both feet planted.

Modes
-----
static   : hold one pose (used to establish unsupported standing).
transfer : balanced -> left hold -> balanced -> right hold -> ... cycles.

Optional measured-force correction and joint torque feed-forward are bounded
controller parameters.  The controller never touches the plant.
"""

from __future__ import annotations

import math

import numpy as np

from trusted.model import axis_angle_matrix

from .common import PolicyBase


def smoothstep5(x: float) -> float:
    x = min(1.0, max(0.0, float(x)))
    return x * x * x * (10.0 - 15.0 * x + 6.0 * x * x)


def quat_from_rpy(roll: float, pitch: float, yaw: float = 0.0) -> list[float]:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


class WBCPolicy(PolicyBase):
    name = "wbc_m2"

    def __init__(self, cfg: dict, model, constants: dict):
        super().__init__(cfg, model, constants)
        self.mode = str(cfg.get("mode", "static"))
        self.static_side = str(cfg.get("static_side", "balanced"))
        self.stance = float(cfg.get("stance_y_m", 0.06))
        self.foot_x = float(cfg.get("foot_x_m", 0.0))
        self.foot_yaw = math.radians(float(cfg.get("foot_yaw_deg", 0.0)))
        self.crouch = float(cfg.get("crouch_m", 0.03))
        self.base_lift = float(cfg.get("base_lift_m", 0.0))
        self.base_roll = math.radians(float(cfg.get("base_roll_deg", 0.0)))
        self.base_pitch = math.radians(float(cfg.get("base_pitch_deg", 0.0)))
        self.waist_pitch = math.radians(float(cfg.get("waist_pitch_deg", 0.0)))
        self.arm_pitch = math.radians(float(cfg.get("arm_pitch_deg", 0.0)))
        self.elbow = math.radians(float(cfg.get("elbow_deg", 0.0)))
        self.foot_clearance = float(cfg.get("foot_clearance_margin_m", 0.001))
        # transfer amplitudes (left side; right is the mirror)
        self.transfer_y = float(cfg.get("transfer_y_m", 0.06))
        self.transfer_waist = math.radians(float(cfg.get("transfer_waist_roll_deg", -4.0)))
        self.transfer_arm = math.radians(float(cfg.get("transfer_arm_roll_deg", -10.0)))
        self.balanced_y = float(cfg.get("balanced_y_m", 0.0))
        self.balanced_waist = math.radians(float(cfg.get("balanced_waist_roll_deg", 0.0)))
        self.balanced_arm = math.radians(float(cfg.get("balanced_arm_roll_deg", 0.0)))
        self.tau_static = {k: float(v) for k, v in cfg.get("tau_ff_static", {}).items()}
        self.tau_left = {k: float(v) for k, v in cfg.get("tau_ff_left", {}).items()}
        self.tau_right = {k: float(v) for k, v in cfg.get("tau_ff_right", {}).items()}
        self.tau_balanced = {k: float(v) for k, v in cfg.get("tau_ff_balanced", {}).items()}

        self.T_shift = float(cfg.get("shift_time_s", 1.8))
        self.T_hold = float(cfg.get("hold_time_s", 0.9))
        self.T_return = float(cfg.get("return_time_s", 1.5))
        self.T_balance = float(cfg.get("balanced_time_s", 0.6))
        self.T_initial = float(cfg.get("initial_balanced_time_s", 0.6))
        self.cycles = int(cfg.get("cycles", 3))
        self.total_time = self.T_initial + self.cycles * (
            2.0 * (self.T_shift + self.T_hold + self.T_return) + 2.0 * self.T_balance
        )
        self.segments = []
        self._build_schedule()

        if self.mode == "static":
            self.initial = self._static_pose()
        else:
            self.initial = self._pose("balanced", 0.0, self.balanced_y, self.balanced_waist, self.balanced_arm)
        self._q_initial = self._solve(self.initial)
        self._last_t = None
        self.ff_gain = float(cfg.get("force_feedback_gain", 0.0))
        self.ff_damp = float(cfg.get("force_feedback_damp", 0.0))
        self.ff_limit = float(cfg.get("force_feedback_limit_m", 0.01))
        self.ff_filter = float(cfg.get("force_feedback_filter_s", 0.02))
        self.ff_target = float(cfg.get("target_load_frac", 0.85))
        self._frac_f = 0.5
        self._frac_prev = None

    # ------------------------------------------------------------------
    def _build_schedule(self) -> None:
        segs = [("balance", self.T_initial, 0.0)]
        for _ in range(self.cycles):
            segs += [
                ("to_left", self.T_shift, +1.0),
                ("hold_left", self.T_hold, +1.0),
                ("return_left", self.T_return, +1.0),
                ("balance", self.T_balance, 0.0),
                ("to_right", self.T_shift, -1.0),
                ("hold_right", self.T_hold, -1.0),
                ("return_right", self.T_return, -1.0),
                ("balance", self.T_balance, 0.0),
            ]
        self.segments = segs

    def _segment(self, t: float):
        acc = 0.0
        for name, dur, direction in self.segments:
            if t < acc + dur:
                return name, direction, (t - acc) / max(dur, 1e-9)
            acc += dur
        return "done", 0.0, 1.0

    def _pose(self, kind: str, amp: float, y: float, waist: float, arm: float) -> dict:
        return {"kind": kind, "amp": amp, "y": y, "waist": waist, "arm": arm}

    def _static_pose(self) -> dict:
        if self.static_side == "left":
            return self._pose("left", 1.0, self.transfer_y, self.transfer_waist, self.transfer_arm)
        if self.static_side == "right":
            return self._pose("right", 1.0, -self.transfer_y, -self.transfer_waist, -self.transfer_arm)
        return self._pose("balanced", 0.0, self.balanced_y, self.balanced_waist, self.balanced_arm)

    def _targets(self, y: float, waist: float, arm: float) -> tuple[np.ndarray, np.ndarray]:
        zf = self.sole_offset + self.foot_clearance
        base_link = np.array([0.0, y, self.h0 - self.crouch + self.base_lift], dtype=float)
        Rx = axis_angle_matrix((1.0, 0.0, 0.0), self.base_roll)
        Ry = axis_angle_matrix((0.0, 1.0, 0.0), self.base_pitch)
        R = Ry @ Rx
        foot_R = {
            "left": axis_angle_matrix((0.0, 0.0, 1.0), self.foot_yaw),
            "right": axis_angle_matrix((0.0, 0.0, 1.0), -self.foot_yaw),
        }
        foot = {
            "left": np.array([self.foot_x, +self.stance, zf], dtype=float),
            "right": np.array([self.foot_x, -self.stance, zf], dtype=float),
        }
        return base_link, R, foot, foot_R, waist, arm

    def _solve(self, pose: dict) -> dict:
        y = pose["y"]
        waist = pose["waist"]
        arm = pose["arm"]
        base_link, R, foot, foot_R, waist_roll, arm_roll = self._targets(y, waist, arm)
        qlegs = self.solve_legs(base_link, R, foot, foot_R)
        q = {name: 0.0 for name in self.joint_names}
        q.update(qlegs)
        q["waist_roll_joint"] = waist_roll
        q["waist_pitch_joint"] = self.waist_pitch
        q["waist_yaw_joint"] = 0.0
        for s, sign in (("left", 1.0), ("right", -1.0)):
            q[f"{s}_shoulder_pitch_joint"] = self.arm_pitch
            q[f"{s}_shoulder_roll_joint"] = sign * arm_roll
            q[f"{s}_shoulder_yaw_joint"] = 0.0
            q[f"{s}_elbow_joint"] = self.elbow
        return {"q": q, "base_link": base_link, "R": R, "foot": foot, "foot_R": foot_R}

    def initial_state(self) -> dict:
        out = self._q_initial
        return {
            "q": {name: float(out["q"].get(name, 0.0)) for name in self.joint_names},
            "base_link_position": [float(v) for v in out["base_link"]],
            "base_orientation": quat_from_rpy(self.base_roll, self.base_pitch),
            "foot_targets": {s: [float(x) for x in out["foot"][s]] for s in ("left", "right")},
        }

    # ------------------------------------------------------------------
    def act(self, obs: dict) -> dict:
        t = max(0.0, float(obs.get("t_meas", 0.0)))
        if self.mode == "static":
            pose = self._static_pose()
            name = f"static_{self.static_side}"
        else:
            name, direction, u = self._segment(t)
            if name in ("balance", "done"):
                pose = self._pose("balanced", 0.0, self.balanced_y, self.balanced_waist, self.balanced_arm)
            else:
                if name.startswith("to_"):
                    s = smoothstep5(u)
                elif name.startswith("hold_"):
                    s = 1.0
                else:
                    s = 1.0 - smoothstep5(u)
                y = self.balanced_y + direction * (self.transfer_y - self.balanced_y) * s
                waist = self.balanced_waist + direction * (self.transfer_waist - self.balanced_waist) * s
                arm = self.balanced_arm + direction * (self.transfer_arm - self.balanced_arm) * s
                pose = self._pose(name, s, y, waist, arm)

        # Contact-force feedback: filtered PD on the measured target-side
        # normal-load fraction, applied to the lateral reference.  Active in
        # the static hold and in transfer holds.
        if self.ff_gain or self.ff_damp:
            t_now = float(obs.get("t_meas", 0.0))
            dt = 0.0 if self._last_t is None else max(0.0, min(0.02, t_now - self._last_t))
            self._last_t = t_now
            fl = float(obs["foot"]["left"]["normal_force"])
            fr = float(obs["foot"]["right"]["normal_force"])
            total = fl + fr
            if total > 1e-6:
                side = "left" if (self.mode == "static" and self.static_side == "left") or name.startswith("hold_left") or name.startswith("to_left") or name.startswith("return_left") else "right"
                frac = (fl if side == "left" else fr) / total
                a = dt / (self.ff_filter + dt) if self.ff_filter > 0 else 1.0
                self._frac_f += a * (frac - self._frac_f)
                fdot = 0.0 if self._frac_prev is None else (self._frac_f - self._frac_prev) / max(dt, 1e-6)
                self._frac_prev = self._frac_f
                dy = self.ff_gain * (self.ff_target - self._frac_f) - self.ff_damp * fdot
                dy = float(np.clip(dy, -self.ff_limit, self.ff_limit))
                direction = 1.0 if side == "left" else -1.0
                pose = dict(pose)
                pose["y"] = float(pose["y"]) + direction * dy
        out = self._solve(pose)
        q = dict(out["q"])
        amp = float(pose.get("amp", 0.0))
        # Optional measured-force correction (bounded, off by default).
        gain = float(self.cfg.get("force_feedback_gain", 0.0))
        if gain and name.startswith("hold_"):
            fl = float(obs["foot"]["left"]["normal_force"])
            fr = float(obs["foot"]["right"]["normal_force"])
            total = fl + fr
            if total > 1e-6:
                direction = 1.0 if name == "hold_left" else -1.0
                frac = (fl if direction > 0 else fr) / total
                err = float(self.cfg.get("target_load_frac", 0.85)) - frac
                dy = float(np.clip(gain * err, -0.02, 0.02))
                pose2 = dict(pose)
                pose2["y"] = pose["y"] + direction * dy
                q = self._solve(pose2)["q"]
        # Contact-aware feed-forward joint torque (from the equilibrium LP).
        if self.mode == "static":
            tau_ff = dict(self.tau_static)
        elif name in ("balance", "done"):
            tau_ff = dict(self.tau_balanced)
        elif name.startswith("hold_left") or name.startswith("to_left") or name.startswith("return_left"):
            tau_ff = {k: self.tau_balanced.get(k, 0.0) + amp * (self.tau_left.get(k, 0.0) - self.tau_balanced.get(k, 0.0))
                      for k in self.joint_names}
        else:
            tau_ff = {k: self.tau_balanced.get(k, 0.0) + amp * (self.tau_right.get(k, 0.0) - self.tau_balanced.get(k, 0.0))
                      for k in self.joint_names}
        return self.command(q, name, tau_ff=tau_ff)

    def schedule_summary(self) -> dict:
        return {"segments": [{"name": n, "duration": d, "direction": dr} for n, d, dr in self.segments],
                "total_time_s": self.total_time, "mode": self.mode}
