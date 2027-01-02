"""Exact source DC-motor actuator model port (Isaac Lab DCMotor, CPU numpy).

Source semantics (isaaclab/actuators/actuator_pd.py DCMotor + IdealPDActuator):
  tau_computed = kp * (target - q) + kd * (0 - dq)
  dq_clip = clip(dq, -vel_at_effort_lim, +vel_at_effort_lim)
  tau_top = saturation_effort * (1 - dq_clip / velocity_limit)
  tau_bottom = saturation_effort * (-1 - dq_clip / velocity_limit)
  max_effort = min(tau_top, actuator_effort_limit)
  min_effort = max(tau_bottom, -actuator_effort_limit)
  tau_applied = clip(tau_computed, min_effort, max_effort)

Parameters are joint-side values from stock UNITREE_GO2_CFG.  Recomputed at
every 0.005 s physics substep while holding the 50 Hz joint target constant.
"""
from __future__ import annotations

import numpy as np

KP = 25.0
KD = 0.5
EFFORT_LIMITS = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)
VELOCITY_LIMITS = np.array([30.1, 30.1, 15.7] * 4, dtype=np.float64)
SATURATION_EFFORT = np.array([23.7, 23.7, 45.43] * 4, dtype=np.float64)


def dc_motor_torque_np(q, dq, target, kp=KP, kd=KD,
                       effort_limits=EFFORT_LIMITS, velocity_limits=VELOCITY_LIMITS,
                       saturation_effort=SATURATION_EFFORT):
    q = np.asarray(q, dtype=np.float32).reshape(12)
    dq = np.asarray(dq, dtype=np.float32).reshape(12)
    target = np.asarray(target, dtype=np.float32).reshape(12)
    el = np.asarray(effort_limits, dtype=np.float32).reshape(12)
    vl = np.asarray(velocity_limits, dtype=np.float32).reshape(12)
    se = np.asarray(saturation_effort, dtype=np.float32).reshape(12)
    vel_at_effort = vl * (np.float32(1.0) + el / se)
    computed = np.float32(kp) * (target - q) - np.float32(kd) * dq
    dq_c = np.clip(dq, -vel_at_effort, vel_at_effort)
    top = se * (np.float32(1.0) - dq_c / vl)
    bottom = se * (np.float32(-1.0) - dq_c / vl)
    max_eff = np.minimum(top, el)
    min_eff = np.maximum(bottom, -el)
    return np.clip(computed, min_eff, max_eff).astype(np.float32)
