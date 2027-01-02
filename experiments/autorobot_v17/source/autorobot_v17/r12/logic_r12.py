"""Pure, CPU-testable Round 1.2 logic: P4 guard, timed arcs, fall detection,
bounded retry budget, wait-for-admissibility and task-pointer resumption."""
from __future__ import annotations

import math
from typing import Any

# Explicit outcome classes required by the R1.2 FSM.
OUTCOME_SUCCESS = "success"
OUTCOME_BENIGN_TIMEOUT = "benign_timeout_not_ready"
OUTCOME_RECOVERABLE_FALL = "recoverable_fall"
OUTCOME_TERMINAL_UNSAFE = "terminal_unsafe"
OUTCOME_NUMERICAL_INFRA = "numerical_infrastructure_error"
OUTCOME_RETRY_EXHAUSTED = "retry_limit_exhausted"
OUTCOMES = (OUTCOME_SUCCESS, OUTCOME_BENIGN_TIMEOUT, OUTCOME_RECOVERABLE_FALL,
            OUTCOME_TERMINAL_UNSAFE, OUTCOME_NUMERICAL_INFRA, OUTCOME_RETRY_EXHAUSTED)

# Actual v15 eval_v15.py P4 / handover pose readiness contract (frozen values).
P4_GUARD_CFG = {
    "name": "source_v15_p4_pose_ready_v1",
    "source": "autorobot_v15/scripts/v15/eval_v15.py handover P4 path (STAND 0.278,0.278; 25 ticks; 8 s)",
    "stand_h_front_m": 0.278,
    "stand_h_rear_m": 0.278,
    "height_abs_tol_m": 0.03,
    "pitch_abs_tol_deg": 5.0,
    "roll_abs_tol_deg": 5.0,
    "yaw_abs_tol_deg": 5.0,
    "root_speed_max_mps": 0.05,
    "drift_max_m": 0.05,
    "base_contact_max_n": 1.0,
    "h_mid_min_m": 0.10,
    "dwell_ticks": 25,
    "timeout_s": 8.0,
    "requires_all_four_paws": False,
}

# Old R1/R1.1 four-paw walking readiness (diagnostic counterfactual only in R1.2).
OLD_R1_FOUR_PAW_CFG = {
    "requires_all_four_paws_contact": True,
    "pose_tolerance_height_m": 0.03,
    "pose_tolerance_orient_deg": 5.0,
    "pose_tolerance_speed_mps": 0.05,
    "pose_tolerance_drift_m": 0.05,
    "base_contact_max_n": 1.0,
    "dwell_ticks": 50,  # 1.0 s continuous in R1.1
}

# Fall detection: native fall latch is tilt>60 deg or root_h<0.06 m.
# Recoverable orientation-loss candidate adds support/contact evidence and
# requires 2 consecutive 50 Hz observations (debounce), so normal gait support
# loss or an isolated noisy sample cannot trigger recovery.
FALL_DETECTOR_CFG = {
    "name": "recoverable_fall_orientation_loss_v1",
    "tilt_candidate_deg": 55.0,
    "native_fall_tilt_deg": 60.0,
    "native_fall_root_h_m": 0.06,
    "low_body_root_h_m": 0.08,
    "support_lost_loaded_paws_max": 1,
    "support_lost_total_foot_fraction_max": 0.35,
    "support_lost_base_contact_n": 1.0,
    "low_support_tilt_deg": 40.0,
    "low_support_lin_speed_mps": 0.50,
    "low_support_root_h_m": 0.18,
    "debounce_ticks": 2,
    "monitored_phases": ["KEEP_POSE", "WALK", "STABILIZE"],
}

WAIT_CFG = {
    "name": "wait_for_admissible_recovery_start_v1",
    "max_wait_s": 3.0,
    "max_wait_ticks": 150,
    "action": "hold last applied physical target clipped inside hardware limits (no stand-up/roll/scripted target)",
}

RETRY_CFG = {
    "initial_planned_recovery_count_starting_fallen": 1,
    "initial_planned_recovery_count_upright": 0,
    "max_retriggered_recovery_cycles": 2,
    "max_total_recovery_entries_starting_fallen": 3,
    "max_total_recovery_entries_upright_fall": 2,
    "recovery_timeout_s": 40.0,
    "stabilization_timeout_s": 10.0,
    "stand_timeout_s": 8.0,
    "global_sim_cap_s": 240.0,
    "pose_stand_timeout_retries": 1,
    "stabilize_timeout_retries_without_fall": 0,
    "pose_stand_timeout_retry_policy": "On a safe non-fall STAND P4 timeout (state finite, no fatal episode flag, not falling), report the timeout explicitly and reissue STAND in the same active KEEP_POSE phase from actual state for one bounded 8 s retry; never invoke a lying-recovery actor on an upright robot; if the retry also times out, fail benignly.",
}

# Timed 2-second curved motion commands (100 ticks at 50 Hz).
ARC_CFG = {
    "name": "compact_timed_circle_arc_v1",
    "window_ticks": 100,
    "duration_s": 2.0,
    "forward_vx_mps": 0.45,
    "radius_m": 1.5,
    "slew_lin_mps2": 1.5,
    "slew_yaw_radps2": 4.0,
    "expected_abs_yaw_rad": 0.58875,  # integral of min(0.30, 4.0*t) over 2 s
    "expected_path_len_m": 0.8325,    # integral of min(0.45, 1.5*t) over 2 s
    "signed_yaw_abs_tol_rad": 0.175,  # 10 deg, same angular tol as prior full circle
    "min_forward_displacement_m": 0.55,  # >70% of ramp-corrected expected forward progression
    "fit_radius_min_m": 0.75,
    "fit_radius_max_m": 2.60,
    "fit_rms_max_m": 0.30,
    "note": "Expected values integrate the frozen source slew ramp from the first command tick; complete circle coverage/closure is NOT required.",
}


def ramped_integral(cmd: float, slew: float, duration_s: float) -> float:
    """Integral of sign(cmd)*min(|cmd|, slew*t) dt over [0,duration]."""
    c = float(cmd)
    s = float(slew)
    T = float(duration_s)
    if T <= 0.0 or c == 0.0:
        return 0.0
    a = abs(c)
    sign = 1.0 if c > 0 else -1.0
    if s <= 0.0:
        return sign * a * T
    tr = a / s
    if tr >= T:
        # Slew ramp does not reach the commanded value within T.
        return sign * 0.5 * s * T * T
    return sign * a * (T - 0.5 * tr)


def expected_arc_yaw_rad(direction: str, vx: float, radius: float, duration_s: float,
                         slew_yaw: float) -> float:
    """Signed expected unwrapped yaw delta for the timed circle command."""
    sign = -1.0 if str(direction).lower() == "cw" else 1.0
    wz_cmd = sign * abs(float(vx)) / abs(float(radius))
    return ramped_integral(wz_cmd, slew_yaw, duration_s)


def expected_arc_path_len_m(vx: float, duration_s: float, slew_lin: float) -> float:
    return abs(ramped_integral(abs(float(vx)), slew_lin, duration_s))


def evaluate_timed_arc(metrics: dict, seg: dict, cfg: dict = ARC_CFG) -> tuple[bool, str | None, dict]:
    """Evaluate a 2 s timed arc. metrics are measured from the active command window only."""
    dur = float(cfg["duration_s"])
    win = int(cfg["window_ticks"])
    direction = str(seg.get("direction", "")).lower()
    sign = -1.0 if direction == "cw" else 1.0
    vx = float(seg.get("vx_cmd_mps", cfg["forward_vx_mps"]))
    radius = float(seg.get("radius_m", cfg["radius_m"]))
    exp_yaw = expected_arc_yaw_rad(direction, vx, radius, dur, float(cfg["slew_yaw_radps2"]))
    yaw = float(metrics.get("signed_yaw_rad", float("nan")))
    fwd = float(metrics.get("forward_displacement_m", float("nan")))
    fit_r = float(metrics.get("fit_radius_m", float("nan")))
    fit_rms = float(metrics.get("fit_rms_residual_m", float("nan")))
    ticks = int(metrics.get("active_ticks", -1))
    active_s = float(metrics.get("active_duration_s", float("nan")))
    safety_ok = bool(metrics.get("safety_ok", False))
    checks = {
        "window_ticks_exact": bool(ticks == win),
        "duration_exact": bool(abs(active_s - dur) <= 1e-6),
        "direction_sign_ok": bool((sign * yaw) >= 0.0 and abs(yaw) >= 0.20 and sign * yaw > 0.0),
        "signed_yaw_in_tol": bool(math.isfinite(yaw) and abs(yaw - exp_yaw) <= float(cfg["signed_yaw_abs_tol_rad"])),
        "forward_displacement_ok": bool(math.isfinite(fwd) and fwd >= float(cfg["min_forward_displacement_m"])),
        "fit_radius_ok": bool(math.isfinite(fit_r) and float(cfg["fit_radius_min_m"]) <= fit_r <= float(cfg["fit_radius_max_m"])),
        "fit_rms_ok": bool(math.isfinite(fit_rms) and 0.0 <= fit_rms <= float(cfg["fit_rms_max_m"])),
        "safety_ok": safety_ok,
    }
    ok = all(checks.values())
    if ok:
        reason = None
    elif not checks["safety_ok"]:
        reason = "safety_failure"
    elif not checks["window_ticks_exact"] or not checks["duration_exact"]:
        reason = "window_not_exact_2s"
    elif not checks["direction_sign_ok"]:
        reason = "direction_sign_or_magnitude_failure"
    elif not checks["signed_yaw_in_tol"]:
        reason = f"signed_yaw_error:{yaw:.4f}_expected:{exp_yaw:.4f}"
    elif not checks["forward_displacement_ok"]:
        reason = f"forward_displacement_below_min:{fwd:.4f}"
    elif not checks["fit_radius_ok"]:
        reason = f"fit_radius_out_of_range:{fit_r:.4f}"
    else:
        reason = f"fit_rms_too_large:{fit_rms:.4f}"
    out = {"pass": bool(ok), "failure_cause": reason, "checks": checks,
           "expected_signed_yaw_rad": float(exp_yaw), "expected_path_len_m": expected_arc_path_len_m(
               vx, dur, float(cfg["slew_lin_mps2"])), "target_vx_mps": sign * 0.0 + float(vx),
           "target_wz_radps": sign * abs(float(vx)) / abs(float(radius))}
    return bool(ok), reason, out


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def p4_gate_tick(pm: dict, safety_clean: bool, phase_r2_clean: bool = True,
                 cfg: dict = P4_GUARD_CFG) -> dict:
    """Per-tick v15 P4 pose-ready condition. Four-paw contact is NOT required.

    Safety predicate `safety_clean` must come from the current measured safety
    state (finite, no severe hazard, not falling, safe_pose); phase_r2_clean is
    the current-phase R2 latch cleanliness. Contact count is logged, not gated.
    """
    needed = ("err_front", "err_rear", "pitch_err_deg", "roll_err_deg", "yaw_err_deg",
              "speed_mps", "anchor_drift_m", "base_contact_force_n", "h_mid")
    measured = all(k in pm and _finite(pm[k]) for k in needed)
    if not measured:
        return {"pass": False, "checks": {"measured": False}, "contact_count": None, "loaded_paws": pm.get("loaded_paws")}
    height_ok = bool(abs(float(pm["err_front"])) <= cfg["height_abs_tol_m"]
                     and abs(float(pm["err_rear"])) <= cfg["height_abs_tol_m"])
    orient_ok = bool(abs(float(pm["pitch_err_deg"])) <= cfg["pitch_abs_tol_deg"]
                     and abs(float(pm["roll_err_deg"])) <= cfg["roll_abs_tol_deg"]
                     and abs(float(pm["yaw_err_deg"])) <= cfg["yaw_abs_tol_deg"])
    speed_ok = bool(float(pm["speed_mps"]) <= cfg["root_speed_max_mps"])
    drift_ok = bool(float(pm["anchor_drift_m"]) <= cfg["drift_max_m"])
    base_ok = bool(float(pm["base_contact_force_n"]) <= cfg["base_contact_max_n"])
    hmid_ok = bool(float(pm["h_mid"]) > cfg["h_mid_min_m"])
    checks = {
        "measured": True,
        "height_ok": height_ok,
        "orientation_ok": orient_ok,
        "speed_ok": speed_ok,
        "drift_ok": drift_ok,
        "base_contact_ok": base_ok,
        "h_mid_ok": hmid_ok,
        "safety_clean": bool(safety_clean),
        "phase_r2_clean": bool(phase_r2_clean),
    }
    ok = all(checks.values())
    return {
        "pass": bool(ok), "checks": checks,
        "contact_count": int(pm.get("contact_count", sum(bool(x) for x in pm.get("foot_contact", [])))),
        "loaded_paws": pm.get("loaded_paws"),
        "requires_all_four_paws": False,
        "stand_target_m": [cfg["stand_h_front_m"], cfg["stand_h_rear_m"]],
        "values": {k: float(pm[k]) for k in needed},
    }


def old_r1_four_paw_ready_tick(pm: dict, safety_clean: bool, phase_r2_clean: bool = True,
                               cfg: dict = OLD_R1_FOUR_PAW_CFG) -> dict:
    """R1.1 four-paw walking readiness counterfactual (diagnostic only, never controlling)."""
    needed = ("err_front", "err_rear", "pitch_err_deg", "roll_err_deg", "yaw_err_deg",
              "speed_mps", "anchor_drift_m", "base_contact_force_n", "h_mid")
    measured = all(k in pm and _finite(pm[k]) for k in needed)
    if not measured:
        return {"pass": False, "checks": {"measured": False}}
    in_tol = bool(abs(float(pm["err_front"])) <= 0.03 and abs(float(pm["err_rear"])) <= 0.03
                  and abs(float(pm["pitch_err_deg"])) <= 5.0 and abs(float(pm["roll_err_deg"])) <= 5.0
                  and abs(float(pm["yaw_err_deg"])) <= 5.0 and float(pm["speed_mps"]) <= 0.05
                  and float(pm["anchor_drift_m"]) <= 0.05)
    all4 = bool(pm.get("all_four_paws", sum(bool(x) for x in pm.get("foot_contact", [])) == 4))
    base_ok = bool(float(pm["base_contact_force_n"]) <= 1.0)
    contact_ok = bool(pm.get("contact_ok", True))
    safe_pose = bool(pm.get("safe_pose", True))
    ok = bool(in_tol and all4 and base_ok and contact_ok and safe_pose and safety_clean and phase_r2_clean)
    return {"pass": ok, "checks": {"measured": True, "in_tol": in_tol, "all_four_paws": all4,
                                   "base_contact_ok": base_ok, "contact_ok": contact_ok,
                                   "safe_pose": safe_pose, "safety_clean": bool(safety_clean),
                                   "phase_r2_clean": bool(phase_r2_clean)}}


class DwellCounter:
    """Causal consecutive-observation dwell counter (no switching at timeout)."""
    def __init__(self, window: int, name: str = ""):
        self.window = int(window)
        self.name = name
        self.reset()

    def reset(self):
        self.dwell = 0
        self.max_dwell = 0
        self.ready_event = False
        self.ready_tick = None

    def observe(self, tick: int, ok: bool) -> bool:
        if ok:
            self.dwell += 1
            self.max_dwell = max(self.max_dwell, self.dwell)
        else:
            self.dwell = 0
        if (not self.ready_event) and self.dwell >= self.window:
            self.ready_event = True
            self.ready_tick = int(tick)
        return self.ready_event


def p4_timeout_ticks(cfg: dict = P4_GUARD_CFG) -> int:
    return int(round(float(cfg["timeout_s"]) / 0.02))


class FallDetectorR12:
    """Debounced recoverable orientation-loss detector.

    Fatal safety faults take precedence and are reported separately (never
    suppressed by entering recovery). A candidate requires orientation loss
    (or low body / low-support tilt threshold) plus contact/support evidence;
    debounce=2 consecutive 50 Hz observations. Intentional SIT/SNIFF/LOW poses
    (tilt below 40 deg, normal height) and normal walking support alternation do
    not trigger.
    """
    def __init__(self, cfg: dict = FALL_DETECTOR_CFG):
        self.cfg = dict(cfg)
        self.reset()

    def reset(self):
        self.streak = 0
        self.max_streak = 0
        self.last = None

    def observe(self, tick: int, tilt_deg: float, root_h_m: float, loaded_paws: int,
                total_foot_vertical_fraction: float, base_contact_force_n: float,
                lin_speed: float, fatal_safety: bool, phase: str,
                intentional_pose: bool = False, measured: bool = True) -> dict:
        cfg = self.cfg
        finite_ok = bool(measured and all(_finite(v) for v in (
            tilt_deg, root_h_m, loaded_paws, total_foot_vertical_fraction,
            base_contact_force_n, lin_speed)))
        if fatal_safety or not finite_ok:
            self.streak = 0
            out = {"status": "fatal", "candidate": False, "triggered": False, "streak": 0,
                   "tick": int(tick), "phase": phase, "fatal_safety": bool(fatal_safety),
                   "measured_finite": finite_ok,
                   "evidence": self._evidence(tilt_deg, root_h_m, loaded_paws,
                                              total_foot_vertical_fraction, base_contact_force_n, lin_speed)}
            self.last = out
            return out
        if phase not in cfg["monitored_phases"]:
            self.streak = 0
            out = {"status": "inactive", "candidate": False, "triggered": False, "streak": 0,
                   "tick": int(tick), "phase": phase,
                   "evidence": self._evidence(tilt_deg, root_h_m, loaded_paws,
                                              total_foot_vertical_fraction, base_contact_force_n, lin_speed)}
            self.last = out
            return out
        tilt = float(tilt_deg)
        rh = float(root_h_m)
        loaded = int(loaded_paws)
        frac = float(total_foot_vertical_fraction)
        base_f = float(base_contact_force_n)
        lin = float(lin_speed)
        support_lost = bool(loaded <= int(cfg["support_lost_loaded_paws_max"])
                            or frac < float(cfg["support_lost_total_foot_fraction_max"])
                            or (base_f > float(cfg["support_lost_base_contact_n"])
                                and phase in ("KEEP_POSE", "WALK")))
        orientation_loss = bool(tilt >= float(cfg["tilt_candidate_deg"]))
        low_body = bool(rh <= float(cfg["low_body_root_h_m"]))
        native_fall = bool(tilt >= float(cfg["native_fall_tilt_deg"])
                           or rh <= float(cfg["native_fall_root_h_m"]))
        low_support_tilt = bool(tilt >= float(cfg["low_support_tilt_deg"])
                                and support_lost and lin >= float(cfg["low_support_lin_speed_mps"])
                                and rh <= float(cfg["low_support_root_h_m"]))
        # Intended low/sniff/sit poses in this stack stay below 40 deg tilt and keep
        # body height >0.10 m; explicitly suppress candidate below native fall while
        # in an intentionally commanded low posture.
        intended_safe = bool(intentional_pose and not native_fall)
        candidate = bool(not intended_safe and (
            (orientation_loss and (support_lost or tilt >= float(cfg["native_fall_tilt_deg"])))
            or low_body or native_fall or low_support_tilt))
        self.streak = self.streak + 1 if candidate else 0
        self.max_streak = max(self.max_streak, self.streak)
        triggered = bool(candidate and self.streak >= int(cfg["debounce_ticks"]))
        ev = self._evidence(tilt, rh, loaded, frac, base_f, lin)
        ev.update({"support_lost": support_lost, "orientation_loss": orientation_loss,
                   "low_body": low_body, "native_fall_condition": native_fall,
                   "low_support_tilt": low_support_tilt, "intentional_pose": bool(intentional_pose)})
        out = {"status": "fall" if triggered else ("candidate" if candidate else "none"),
               "candidate": candidate, "triggered": triggered, "streak": self.streak,
               "max_streak": self.max_streak, "tick": int(tick), "phase": phase,
               "debounce_ticks": int(cfg["debounce_ticks"]), "evidence": ev}
        self.last = out
        return out

    @staticmethod
    def _evidence(tilt, rh, loaded, frac, base_f, lin):
        return {"tilt_deg": float(tilt), "root_height_m": float(rh), "loaded_paws": int(loaded),
                "total_foot_vertical_fraction": float(frac), "base_contact_force_n": float(base_f),
                "lin_speed_mps": float(lin)}


def classify_orientation(tilt_deg: float, side_dot: float, nonfoot_force: float,
                         back_support_force: float, lin_speed: float, ang_speed: float,
                         max_joint_vel: float, safe_now: bool) -> dict:
    """Pure copy of the frozen v16 R3.5 current-state classifier/validator."""
    tilt = float(tilt_deg)
    sd = float(side_dot)
    nonfoot = float(nonfoot_force)
    back = float(back_support_force)
    lin = float(lin_speed)
    ang = float(ang_speed)
    maxjv = float(max_joint_vel)
    gyro_ok = bool(lin < 0.12 and ang < 0.6 and maxjv < 1.0)
    safe = bool(safe_now)
    cands = []
    if tilt >= 165.0 and back > 1.0:
        cands.append("back")
    if 75.0 <= tilt <= 105.0 and sd < -0.5 and nonfoot > 1.0:
        cands.append("side_left")
    if 75.0 <= tilt <= 105.0 and sd > 0.5 and nonfoot > 1.0:
        cands.append("side_right")
    actual = cands[0] if len(cands) == 1 else None
    valid = bool(actual is not None and gyro_ok and safe)
    return {"actual_class": actual, "candidate_classes": cands, "valid_start": valid,
            "gyro_ok": gyro_ok, "safe_now": safe, "tilt_deg": tilt, "side_dot": sd,
            "lin_speed": lin, "ang_speed": ang, "max_joint_vel": maxjv,
            "nonfoot_force": nonfoot, "back_support_force": back}


class WaitObserverR12:
    """Bounded settle wait; triggers immediately on first valid current-state classification."""
    def __init__(self, max_wait_ticks: int = 150):
        self.max_wait_ticks = int(max_wait_ticks)
        self.ticks = 0
        self.history = []

    def observe(self, tilt_deg: float, side_dot: float, nonfoot_force: float,
                back_support_force: float, lin_speed: float, ang_speed: float,
                max_joint_vel: float, safe_now: bool, fatal_safety: bool = False) -> dict:
        self.ticks += 1
        if fatal_safety:
            return {"status": "fatal", "valid": False, "ticks": self.ticks,
                    "classification": None, "reason": "terminal_fault_during_wait"}
        cls = classify_orientation(tilt_deg, side_dot, nonfoot_force, back_support_force,
                                   lin_speed, ang_speed, max_joint_vel, safe_now)
        self.history.append({"ticks": self.ticks, **cls})
        if cls["valid_start"]:
            return {"status": "valid", "valid": True, "ticks": self.ticks, "classification": cls,
                    "reason": None}
        if self.ticks >= self.max_wait_ticks:
            return {"status": "timeout", "valid": False, "ticks": self.ticks,
                    "classification": cls, "reason": "bounded_wait_3s_exhausted_unsupported_recovery_start"}
        return {"status": "waiting", "valid": False, "ticks": self.ticks, "classification": cls,
                "reason": None}


class RetryBudget:
    """Counts every recovery entry, including the initial planned one and failures."""
    def __init__(self, initial_planned_recovery_count: int = 0, max_retriggered: int = 2):
        self.initial_planned = int(initial_planned_recovery_count)
        self.max_retriggered = int(max_retriggered)
        self.entries = 0

    @property
    def max_total(self) -> int:
        return self.initial_planned + self.max_retriggered

    def can_enter(self) -> bool:
        return self.entries < self.max_total

    def record_entry(self) -> int:
        if not self.can_enter():
            return -1
        self.entries += 1
        return self.entries

    def retriggered_used(self) -> int:
        return max(0, self.entries - self.initial_planned)

    def remaining_total(self) -> int:
        return max(0, self.max_total - self.entries)


def resume_decision(item: dict, interrupted: dict | None = None) -> dict:
    """Explicit pending-command resumption decision after recovery.

    Interrupted segment is never marked complete. For all item types the command
    is reissued from actual post-recovery state because fall/recovery changes the
    physical heading/position; log nominal remaining progress when meaningful.
    """
    item = dict(item or {})
    interrupted = dict(interrupted or {})
    kind = item.get("kind") or item.get("type")
    r = {
        "pending_item": item,
        "interrupted_completed": False,
        "decision": "reissue_full_command_from_actual_state",
        "reason": "orientation_and_position_altered_by_fall_and_recovery; restart deliberately from actual state",
        "item_type": kind,
        "item_id": item.get("id") or item.get("case_id"),
        "interrupted_evidence": interrupted,
    }
    seg = item.get("segment") or item.get("seg") or {}
    if kind == "walk_segment":
        r["nominal_remaining_m_or_rad"] = interrupted.get("nominal_remaining")
        r["reissue_window_ticks"] = (int(seg.get("window_ticks")) if seg.get("kind") == "timed_circle" else None)
    elif kind == "pose":
        r["reissue_hold_s"] = item.get("hold_s", seg.get("hold_s"))
    return r
