#!/usr/bin/env python3
"""Stage evaluators M0/M1/M2 for AutoH2 v2.

The evaluator is a pure function of :class:`TrialData` and the frozen protocol.
It never imports PyBullet and never runs a controller.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .metrics import (
    TelemetryError,
    TrialData,
    find_after,
    first_sustained,
    mask_intervals,
)


def _criterion(passed: bool, value=None, required=None, detail: str = "") -> dict:
    out = {"pass": bool(passed), "value": value, "required": required}
    if detail:
        out["detail"] = detail
    return out


def _first_time(mask: np.ndarray, t: np.ndarray) -> Optional[float]:
    idx = np.flatnonzero(np.asarray(mask, dtype=bool))
    return float(t[idx[0]]) if len(idx) else None


def _first_at_least(values: np.ndarray, t: np.ndarray, threshold: float) -> Optional[float]:
    idx = np.flatnonzero(values > threshold)
    return float(t[idx[0]]) if len(idx) else None


def _first_at_most(values: np.ndarray, t: np.ndarray, threshold: float) -> Optional[float]:
    idx = np.flatnonzero(values < threshold)
    return float(t[idx[0]]) if len(idx) else None


def _longest_interval(intervals: List[dict]) -> Optional[dict]:
    if not intervals:
        return None
    return max(intervals, key=lambda iv: iv["duration"])


def _detect_m2_cycles(
    left_holds: List[dict],
    right_holds: List[dict],
    balanced: List[dict],
) -> List[dict]:
    """Build chronological, non-overlapping M2 cycles.

    One cycle is:
      target-side hold -> balanced double support -> opposite-side hold ->
      balanced double support.

    A new cycle may start only after the previous cycle has ended.  Candidate
    intervals that overlap an accepted cycle are not reused.  This prevents
    overlapping transfer events from being counted as separate cycles.
    """
    labelled = (
        [dict(iv, side="left") for iv in left_holds]
        + [dict(iv, side="right") for iv in right_holds]
    )
    labelled.sort(key=lambda iv: (iv["start"], iv["end"]))
    used: set = set()
    cycles: List[dict] = []
    last_end = -1e18
    eps = 1e-9

    for hold1 in labelled:
        if hold1["start"] < last_end - eps:
            continue
        side = hold1["side"]
        start_key = "L" if side == "left" else "R"
        other_key = "R" if side == "left" else "L"
        other = right_holds if side == "left" else left_holds
        # Find the interval index for this hold1 (by identity fields).
        start_idx = None
        for i, iv in enumerate(left_holds if side == "left" else right_holds):
            if iv["start"] == hold1["start"] and iv["end"] == hold1["end"]:
                start_idx = i
                break
        if start_idx is None or (start_key, start_idx) in used:
            continue
        b1 = find_after(balanced, hold1["end"], used, "B")
        if b1 is None:
            continue
        j, bal1 = b1
        if bal1["start"] < hold1["end"] - eps:
            continue
        o = find_after(other, bal1["end"], used, other_key)
        if o is None:
            continue
        k, hold2 = o
        if hold2["start"] < bal1["end"] - eps:
            continue
        b2 = find_after(balanced, hold2["end"], used, "B")
        if b2 is None:
            continue
        m, bal2 = b2
        if bal2["start"] < hold2["end"] - eps:
            continue
        cycle = {
            "start_side": side,
            "hold1": hold1,
            "balance1": bal1,
            "hold2": hold2,
            "balance2": bal2,
            "start": float(hold1["start"]),
            "end": float(bal2["end"]),
        }
        if cycle["start"] < last_end - eps:
            continue
        cycles.append(cycle)
        last_end = cycle["end"]
        used.update(
            {(start_key, start_idx), ("B", j), (other_key, k), ("B", m)}
        )
    return cycles


def _actuator_checks(data: TrialData, protocol: dict) -> dict:
    d = protocol["definitions"]
    pos_tol = float(d["position_limit_tolerance_rad"])
    vel_tol = float(d["velocity_limit_tolerance_rad_s"])
    eff_tol = float(d["effort_limit_tolerance_nm"])

    pos_over = np.maximum(data.q - data.upper, data.lower - data.q)
    pos_over = np.maximum(pos_over, 0.0)
    target_over = np.maximum(data.q_des - data.upper, data.lower - data.q_des)
    target_over = np.maximum(target_over, 0.0)
    vel_over = np.maximum(np.abs(data.qd) - data.vel_limit, 0.0)
    eff_cmd_over = np.maximum(np.abs(data.tau_cmd) - data.effort, 0.0)
    eff_app_over = np.maximum(np.abs(data.tau_applied) - data.effort, 0.0)

    max_pos = float(np.max(pos_over)) if pos_over.size else 0.0
    max_target = float(np.max(target_over)) if target_over.size else 0.0
    max_vel = float(np.max(vel_over)) if vel_over.size else 0.0
    max_eff_cmd = float(np.max(eff_cmd_over)) if eff_cmd_over.size else 0.0
    max_eff_app = float(np.max(eff_app_over)) if eff_app_over.size else 0.0
    peak_cmd = float(np.max(np.abs(data.tau_cmd))) if data.tau_cmd.size else 0.0
    peak_app = float(np.max(np.abs(data.tau_applied))) if data.tau_applied.size else 0.0
    sat = np.abs(data.tau_cmd) >= (data.effort[None, :] - 1e-6)
    sat_steps = int(np.any(sat, axis=1).sum())

    checks = {
        "position_limits": _criterion(
            max_pos <= pos_tol, round(max_pos, 8), pos_tol,
            "max measured joint position outside URDF limits",
        ),
        "target_limits": _criterion(
            max_target <= pos_tol, round(max_target, 8), pos_tol,
            "max commanded joint target outside URDF limits",
        ),
        "velocity_limits": _criterion(
            max_vel <= vel_tol, round(max_vel, 8), vel_tol,
            "max measured |qd| above URDF velocity limit",
        ),
        "effort_limits": _criterion(
            max_eff_cmd <= eff_tol and max_eff_app <= eff_tol,
            {
                "peak_commanded_nm": round(peak_cmd, 4),
                "peak_applied_measured_nm": round(peak_app, 4),
                "max_excess_commanded_nm": round(max_eff_cmd, 6),
                "max_excess_applied_nm": round(max_eff_app, 6),
            },
            eff_tol,
            "commanded and measured motor effort above URDF effort limit",
        ),
        "saturation": {
            "steps": sat_steps,
            "fraction": round(float(sat_steps) / max(len(data.t), 1), 5),
            "note": "saturation is reported, not by itself a violation; commands are clamped",
        },
    }
    checks["pass"] = all(bool(checks[k]["pass"]) for k in (
        "position_limits", "target_limits", "velocity_limits", "effort_limits"
    ))
    checks["max_position_violation_rad"] = round(max_pos, 8)
    checks["max_target_violation_rad"] = round(max_target, 8)
    checks["max_velocity_violation_rad_s"] = round(max_vel, 8)
    checks["max_effort_violation_nm"] = round(max(max_eff_cmd, max_eff_app), 8)
    return checks


def _common_checks(data: TrialData, protocol: dict) -> Tuple[dict, dict]:
    d = protocol["definitions"]
    h0 = float(protocol["model"]["h0_pelvis_m"])
    t = data.t
    height_ratio = data.pelvis_pos[:, 2] / h0
    roll = np.abs(data.roll)
    pitch = np.abs(data.pitch)
    nonfoot = data.nonfoot_contacts > 0

    attitude_fall = (roll > float(d["fall_roll_pitch_deg"])) | (
        pitch > float(d["fall_roll_pitch_deg"])
    )
    height_fall = height_ratio < float(d["fall_pelvis_fraction_h0"])
    attitude_iv = first_sustained(attitude_fall, t, float(d["fall_persistence_s"]))
    height_iv = first_sustained(height_fall, t, float(d["fall_persistence_s"]))
    nonfoot_time = _first_time(nonfoot, t)

    fall_times = []
    if nonfoot_time is not None:
        fall_times.append(("nonfoot_contact", nonfoot_time))
    if attitude_iv is not None:
        fall_times.append(("attitude", attitude_iv["start"]))
    if height_iv is not None:
        fall_times.append(("height", height_iv["start"]))
    fall = bool(fall_times)
    first_fall = min(fall_times, key=lambda x: x[1]) if fall_times else None

    duration = data.duration()
    required = float(d["duration_s"].get(data.stage, d["duration_s"].get("M1", 30.0)))
    duration_ok = duration >= required - float(d["duration_tolerance_s"])

    actuators = _actuator_checks(data, protocol)
    flags = data.integrity_flags
    trust = flags.get("trust_boundary", {}) if isinstance(flags.get("trust_boundary"), dict) else {}
    static_ok = bool(flags.get("static_scan_ok", False))
    trusted_runner_owns_client = bool(trust.get("trusted_runner_owns_client", False))
    independent_runtime = bool(trust.get("runtime_prohibited_api_verified", False))
    integrity_ok = static_ok and trusted_runner_owns_client
    integrity = _criterion(
        integrity_ok,
        {
            "static_scan_ok": static_ok,
            "trusted_runner_owns_client": trusted_runner_owns_client,
            "controller_isolated": bool(trust.get("controller_isolated", False)),
            "independent_runtime_verification": independent_runtime,
            "prohibited_api_calls": "unverified",
            "trust_boundary": trust.get("note", "in-process; no OS sandbox"),
        },
        {
            "static_scan_ok": True,
            "trusted_runner_owns_client": True,
        },
        "Declared in-process trust boundary; static source scan only. Runtime prohibited-API calls are not independently verified.",
    )

    enforced = bool(data.metadata.get("enforce_telemetry_integrity", False))
    telemetry_integrity = _criterion(
        True,
        {
            "enforced": enforced,
            "dt_s": round(float(data.dt), 9),
            "expected_dt_s": data.metadata.get("expected_dt_s"),
            "samples": int(len(data.t)),
            "expected_samples": data.metadata.get("expected_samples"),
            "timestamp_continuity": True,
        },
        {"fixed_timestep": True, "sample_count": True, "timestamp_continuity": True},
        (
            "fixed timestep, sample count and timestamp continuity enforced by TrialData.validate"
            if enforced else
            "synthetic fixture: timestep/sample enforcement not requested"
        ),
    )

    common = {
        "duration": _criterion(duration_ok, round(duration, 4), required),
        "falls": _criterion(
            not fall,
            {
                "fall": fall,
                "first_fall": (
                    {"kind": first_fall[0], "t": round(first_fall[1], 4)}
                    if first_fall is not None else None
                ),
                "nonfoot_contact_steps": int(nonfoot.sum()),
                "nonfoot_links": data.nonfoot_links,
                "self_contact_steps": int((data.self_contacts > 0).sum()),
            },
            0,
        ),
        "nonfoot_contacts": _criterion(
            not bool(nonfoot.any()),
            {
                "steps": int(nonfoot.sum()),
                "links": data.nonfoot_links,
                "first_t": nonfoot_time,
            },
            0,
        ),
        "actuators": actuators,
        "telemetry_integrity": telemetry_integrity,
        "physical_integrity": integrity,
    }
    diag = {
        "duration_s": round(duration, 4),
        "measured_steps": int(len(t)),
        "dt_s": round(float(data.dt), 8),
        "pelvis_height_ratio_min": round(float(np.min(height_ratio)), 5),
        "pelvis_height_ratio_max": round(float(np.max(height_ratio)), 5),
        "roll_max_deg": round(float(np.max(roll)), 4),
        "pitch_max_deg": round(float(np.max(pitch)), 4),
        "attitude_fall_interval": attitude_iv,
        "height_fall_interval": height_iv,
        "nonfoot_first_t": nonfoot_time,
        "end_effort_saturation_fraction": actuators["saturation"]["fraction"],
    }
    return common, diag


def _evaluate_m1(data: TrialData, protocol: dict) -> dict:
    d = protocol["definitions"]
    h0 = float(protocol["model"]["h0_pelvis_m"])
    weight = float(protocol["model"]["weight_n"])
    t = data.t
    height_ratio = data.pelvis_pos[:, 2] / h0
    roll = np.abs(data.roll)
    pitch = np.abs(data.pitch)
    common, diag = _common_checks(data, protocol)

    attitude_ok = bool(np.max(np.maximum(roll, pitch)) <= float(d["m1_roll_pitch_deg"]))
    attitude_first = None
    if not attitude_ok:
        bad = (roll > float(d["m1_roll_pitch_deg"])) | (pitch > float(d["m1_roll_pitch_deg"]))
        attitude_first = _first_time(bad, t)

    height_ok = bool(np.min(height_ratio) >= float(d["m1_height_fraction_h0"]))
    height_first = _first_at_most(height_ratio, t, float(d["m1_height_fraction_h0"])) if not height_ok else None

    xy = data.pelvis_pos[:, :2]
    pelvis_drift = np.linalg.norm(xy - xy[0], axis=1)
    drift_ok = bool(np.max(pelvis_drift) <= float(d["m1_pelvis_drift_max_m"]))
    drift_first = _first_at_least(pelvis_drift, t, float(d["m1_pelvis_drift_max_m"])) if not drift_ok else None

    left_loaded = data.foot["left"]["normal_force"] > float(d["foot_loaded_fraction_of_weight"]) * weight
    right_loaded = data.foot["right"]["normal_force"] > float(d["foot_loaded_fraction_of_weight"]) * weight
    both_loaded = left_loaded & right_loaded
    both_frac = float(np.mean(both_loaded))
    both_ok = both_frac >= float(d["m1_both_loaded_fraction"])
    unloaded_iv = mask_intervals(~both_loaded, t)
    longest_unloaded = _longest_interval(unloaded_iv)
    both_first = longest_unloaded["start"] if (not both_ok and longest_unloaded) else None

    foot_drift = {side: data.foot_drift(side) for side in ("left", "right")}
    max_foot_drift = max(float(np.max(v)) for v in foot_drift.values())

    slip_ivs = {}
    sustained_slip = False
    for side, drift in foot_drift.items():
        ivs = mask_intervals(drift > float(d["slip_threshold_m"]), t, float(d["slip_sustained_s"]))
        slip_ivs[side] = ivs
        if ivs:
            sustained_slip = True
    slip_first = None
    if sustained_slip:
        slip_first = min(iv["start"] for ivs in slip_ivs.values() for iv in ivs)
    foot_first = slip_first

    criteria = dict(common)
    criteria.update(
        {
            "attitude": _criterion(
                attitude_ok,
                {"roll_max_deg": round(float(np.max(roll)), 4), "pitch_max_deg": round(float(np.max(pitch)), 4)},
                {"roll": float(d["m1_roll_pitch_deg"]), "pitch": float(d["m1_roll_pitch_deg"])},
            ),
            "pelvis_height": _criterion(
                height_ok, round(float(np.min(height_ratio)), 5), float(d["m1_height_fraction_h0"])
            ),
            "pelvis_drift": _criterion(
                drift_ok, round(float(np.max(pelvis_drift)), 5), float(d["m1_pelvis_drift_max_m"])
            ),
            "both_feet_loaded": _criterion(
                both_ok,
                {
                    "fraction": round(both_frac, 5),
                    "longest_unloaded": longest_unloaded,
                    "unloaded_intervals": len(unloaded_iv),
                },
                float(d["m1_both_loaded_fraction"]),
            ),
            "foot_drift": _criterion(
                not sustained_slip,
                {side: round(float(np.max(v)), 5) for side, v in foot_drift.items()},
                {
                    "threshold_m": float(d["slip_threshold_m"]),
                    "sustained_s": float(d["slip_sustained_s"]),
                },
                "M1 fails only on sustained slip; maximum drift is reported",
            ),
            "sustained_slip": _criterion(
                not sustained_slip,
                {side: len(ivs) for side, ivs in slip_ivs.items()},
                0,
                f"drift > {d['slip_threshold_m']} m for >= {d['slip_sustained_s']} s",
            ),
        }
    )

    failures = []
    if not criteria["duration"]["pass"]:
        failures.append(("duration", float(t[-1]), "trial interrupted"))
    if not criteria["falls"]["pass"]:
        failures.append(("fall", common["falls"]["value"]["first_fall"]["t"], "fall"))
    if not criteria["attitude"]["pass"]:
        failures.append(("attitude", attitude_first, "roll/pitch > M1 limit"))
    if not criteria["pelvis_height"]["pass"]:
        failures.append(("pelvis_height", height_first, "pelvis height < 0.85 H0"))
    if not criteria["pelvis_drift"]["pass"]:
        failures.append(("pelvis_drift", drift_first, "pelvis drift > 0.10 m"))
    if not criteria["both_feet_loaded"]["pass"]:
        failures.append(("both_feet_loaded", both_first, "both feet loaded < 95% of interval"))
    if not criteria["foot_drift"]["pass"]:
        failures.append(("foot_drift", foot_first, "foot drift > 0.03 m"))
    if not criteria["sustained_slip"]["pass"]:
        failures.append(("sustained_slip", slip_first, "sustained foot slip"))
    if not criteria["nonfoot_contacts"]["pass"]:
        failures.append(("nonfoot_contacts", diag["nonfoot_first_t"], "non-foot contact"))
    if not criteria["actuators"]["pass"]:
        failures.append(("actuators", None, "actuator limit violation"))
    if not criteria["physical_integrity"]["pass"]:
        failures.append(("physical_integrity", None, "prohibited API call"))

    passed = all(bool(criteria[k]["pass"]) for k in criteria)
    return {
        "trial_id": data.trial_id,
        "stage": "M1",
        "status": "valid",
        "passed": bool(passed),
        "criteria": criteria,
        "first_failure": _pick_first_failure(failures),
        "diagnostics": diag,
        "details": {
            "both_loaded_fraction": round(both_frac, 5),
            "max_pelvis_drift_m": round(float(np.max(pelvis_drift)), 5),
            "max_foot_drift_m": round(max_foot_drift, 5),
            "unloaded_intervals": unloaded_iv,
            "slip_intervals": slip_ivs,
        },
    }


def _evaluate_m2(data: TrialData, protocol: dict) -> dict:
    d = protocol["definitions"]
    h0 = float(protocol["model"]["h0_pelvis_m"])
    weight = float(protocol["model"]["weight_n"])
    t = data.t
    height_ratio = data.pelvis_pos[:, 2] / h0
    roll = np.abs(data.roll)
    pitch = np.abs(data.pitch)
    common, diag = _common_checks(data, protocol)

    attitude_ok = bool(np.max(np.maximum(roll, pitch)) <= float(d["m2_roll_pitch_deg"]))
    attitude_first = None
    if not attitude_ok:
        bad = (roll > float(d["m2_roll_pitch_deg"])) | (pitch > float(d["m2_roll_pitch_deg"]))
        attitude_first = _first_time(bad, t)

    height_ok = bool(np.min(height_ratio) >= float(d["m2_height_fraction_h0"]))
    height_first = _first_at_most(height_ratio, t, float(d["m2_height_fraction_h0"])) if not height_ok else None

    foot_drift = {side: data.foot_drift(side) for side in ("left", "right")}
    max_foot_drift = max(float(np.max(v)) for v in foot_drift.values())
    foot_drift_ok = max_foot_drift <= float(d["m2_foot_drift_max_m"])
    foot_first = None
    if not foot_drift_ok:
        times = [_first_at_least(v, t, float(d["m2_foot_drift_max_m"])) for v in foot_drift.values()]
        times = [x for x in times if x is not None]
        foot_first = min(times) if times else None

    total = data.total_normal_force()
    frac_l = data.load_fraction("left")
    frac_r = data.load_fraction("right")
    valid_total = total >= float(d["transfer_total_force_min_fraction_of_weight"]) * weight
    contact_l = data.foot["left"]["normal_force"] > float(d["foot_contact_fraction_of_weight"]) * weight
    contact_r = data.foot["right"]["normal_force"] > float(d["foot_contact_fraction_of_weight"]) * weight
    hold_l = (frac_l >= float(d["target_load_frac"])) & valid_total & contact_r
    hold_r = (frac_r >= float(d["target_load_frac"])) & valid_total & contact_l
    balanced = (
        (frac_l >= float(d["balanced_load_min_frac"]))
        & (frac_l <= float(d["balanced_load_max_frac"]))
        & valid_total & contact_l & contact_r
    )

    left_holds = mask_intervals(hold_l, t, float(d["target_hold_s"]))
    right_holds = mask_intervals(hold_r, t, float(d["target_hold_s"]))
    balanced_iv = mask_intervals(balanced, t, float(d["balanced_hold_s"]))
    cycles = _detect_m2_cycles(left_holds, right_holds, balanced_iv)
    required_cycles = int(d["m2_cycles_required"])
    cycles_within_time = all(c["end"] <= float(d["duration_s"]["M2"]) + 1e-6 for c in cycles)
    cycles_non_overlapping = all(
        cycles[i]["start"] >= cycles[i - 1]["end"] - 1e-9
        for i in range(1, len(cycles))
    )
    cycles_ok = bool(
        len(cycles) >= required_cycles
        and cycles_within_time
        and cycles_non_overlapping
    )
    cycles_first = None
    if not cycles_ok:
        cycles_first = float(t[-1])

    loss_l = mask_intervals(~contact_l, t)
    loss_r = mask_intervals(~contact_r, t)
    max_loss_s = max(
        [iv["duration"] for iv in loss_l + loss_r] or [0.0]
    )
    debounce_s = float(d.get("m2_contact_debounce_s", 0.05))
    no_swing_ok = max_loss_s <= debounce_s + 1e-9
    no_swing_first = None
    if not no_swing_ok:
        bad = [iv for iv in loss_l + loss_r if iv["duration"] > debounce_s + 1e-9]
        if bad:
            no_swing_first = min(iv["start"] for iv in bad)

    # Worst measured values inside the accepted holds/balanced intervals.
    def worst_hold(intervals, frac, other_side):
        if not intervals:
            return None
        vals = []
        for iv in intervals:
            sl = slice(iv["start_idx"], iv["end_idx"] + 1)
            vals.append(
                {
                    "start": round(iv["start"], 4),
                    "end": round(iv["end"], 4),
                    "duration": round(iv["duration"], 4),
                    "min_load_frac": round(float(np.min(frac[sl])), 5),
                    "min_total_force_n": round(float(np.min(total[sl])), 3),
                    "min_other_force_n": round(
                        float(np.min(data.foot[other_side]["normal_force"][sl])), 3
                    ),
                }
            )
        return vals

    criteria = dict(common)
    criteria.update(
        {
            "attitude": _criterion(
                attitude_ok,
                {"roll_max_deg": round(float(np.max(roll)), 4), "pitch_max_deg": round(float(np.max(pitch)), 4)},
                {"roll": float(d["m2_roll_pitch_deg"]), "pitch": float(d["m2_roll_pitch_deg"])},
            ),
            "pelvis_height": _criterion(
                height_ok, round(float(np.min(height_ratio)), 5), float(d["m2_height_fraction_h0"])
            ),
            "foot_drift": _criterion(
                foot_drift_ok,
                {side: round(float(np.max(v)), 5) for side, v in foot_drift.items()},
                float(d["m2_foot_drift_max_m"]),
            ),
            "load_transfer_cycles": _criterion(
                cycles_ok,
                {
                    "cycles": len(cycles),
                    "required": required_cycles,
                    "left_holds": len(left_holds),
                    "right_holds": len(right_holds),
                    "balanced_intervals": len(balanced_iv),
                    "cycle_details": [
                        {
                            "start_side": c["start_side"],
                            "start": round(c["start"], 4),
                            "end": round(c["end"], 4),
                            "left_hold": [round(c["hold1"]["start"], 4), round(c["hold1"]["end"], 4)]
                            if c["start_side"] == "left"
                            else [round(c["hold2"]["start"], 4), round(c["hold2"]["end"], 4)],
                            "right_hold": [round(c["hold1"]["start"], 4), round(c["hold1"]["end"], 4)]
                            if c["start_side"] == "right"
                            else [round(c["hold2"]["start"], 4), round(c["hold2"]["end"], 4)],
                        }
                        for c in cycles
                    ],
                },
                required_cycles,
            ),
            "target_holds": _criterion(
                bool(left_holds and right_holds),
                {
                    "left": worst_hold(left_holds, frac_l, "right"),
                    "right": worst_hold(right_holds, frac_r, "left"),
                },
                {
                    "load_frac": float(d["target_load_frac"]),
                    "duration_s": float(d["target_hold_s"]),
                    "total_force_fraction": float(d["transfer_total_force_min_fraction_of_weight"]),
                    "opposite_foot_contact_fraction": float(d["foot_contact_fraction_of_weight"]),
                },
            ),
            "cycle_order": _criterion(
                cycles_non_overlapping,
                {
                    "non_overlapping": cycles_non_overlapping,
                    "cycles": [
                        {"start": round(c["start"], 4), "end": round(c["end"], 4)}
                        for c in cycles
                    ],
                },
                True,
                "accepted cycles must be chronological and non-overlapping",
            ),
            "no_swing": _criterion(
                no_swing_ok,
                {
                    "max_continuous_no_contact_s": round(float(max_loss_s), 5),
                    "debounce_s": debounce_s,
                    "left_loss_intervals": loss_l,
                    "right_loss_intervals": loss_r,
                },
                {"max_continuous_no_contact_s": debounce_s},
                "both feet must remain in contact throughout M2; only contact jitter up to the documented debounce is allowed",
            ),
            "balanced_return": _criterion(
                len(balanced_iv) >= (2 * required_cycles),
                len(balanced_iv),
                2 * required_cycles,
                "balanced 35-65% double support after each transfer",
            ),
        }
    )

    failures = []
    if not criteria["duration"]["pass"]:
        failures.append(("duration", float(t[-1]), "trial interrupted"))
    if not criteria["falls"]["pass"]:
        failures.append(("fall", common["falls"]["value"]["first_fall"]["t"], "fall"))
    if not criteria["attitude"]["pass"]:
        failures.append(("attitude", attitude_first, "roll/pitch > M2 limit"))
    if not criteria["pelvis_height"]["pass"]:
        failures.append(("pelvis_height", height_first, "pelvis height < 0.85 H0"))
    if not criteria["foot_drift"]["pass"]:
        failures.append(("foot_drift", foot_first, "foot drift > 0.03 m"))
    if not criteria["load_transfer_cycles"]["pass"]:
        failures.append(("load_transfer_cycles", cycles_first, "fewer than 3 complete cycles"))
    if not criteria["cycle_order"]["pass"]:
        failures.append(("cycle_order", cycles_first, "overlapping/non-chronological cycles"))
    if not criteria["no_swing"]["pass"]:
        failures.append(("no_swing", no_swing_first, "foot lost contact during M2"))
    if not criteria["balanced_return"]["pass"]:
        failures.append(("balanced_return", cycles_first, "insufficient balanced returns"))
    if not criteria["nonfoot_contacts"]["pass"]:
        failures.append(("nonfoot_contacts", diag["nonfoot_first_t"], "non-foot contact"))
    if not criteria["actuators"]["pass"]:
        failures.append(("actuators", None, "actuator limit violation"))
    if not criteria["physical_integrity"]["pass"]:
        failures.append(("physical_integrity", None, "prohibited API call"))

    passed = all(bool(criteria[k]["pass"]) for k in criteria)
    return {
        "trial_id": data.trial_id,
        "stage": "M2",
        "status": "valid",
        "passed": bool(passed),
        "criteria": criteria,
        "first_failure": _pick_first_failure(failures),
        "diagnostics": diag,
        "details": {
            "max_foot_drift_m": round(max_foot_drift, 5),
            "max_load_frac_left": round(float(np.nanmax(frac_l)), 5),
            "max_load_frac_right": round(float(np.nanmax(frac_r)), 5),
            "total_force_min_n": round(float(np.min(total)), 3),
            "left_holds": left_holds,
            "right_holds": right_holds,
            "balanced_intervals": balanced_iv,
            "cycles": cycles,
            "cycles_non_overlapping": cycles_non_overlapping,
            "max_continuous_no_contact_s": round(float(max_loss_s), 5),
            "contact_debounce_s": debounce_s,
            "left_no_contact_intervals": loss_l,
            "right_no_contact_intervals": loss_r,
        },
    }


def _evaluate_smoke(data: TrialData, protocol: dict) -> dict:
    common, diag = _common_checks(data, protocol)
    criteria = dict(common)
    passed = all(bool(v.get("pass")) for v in criteria.values())
    failures = []
    if not criteria["duration"]["pass"]:
        failures.append(("duration", float(data.t[-1]), "interrupted"))
    if not criteria["falls"]["pass"]:
        failures.append(("fall", common["falls"]["value"]["first_fall"]["t"], "fall"))
    if not criteria["nonfoot_contacts"]["pass"]:
        failures.append(("nonfoot_contacts", diag["nonfoot_first_t"], "non-foot contact"))
    if not criteria["actuators"]["pass"]:
        failures.append(("actuators", None, "actuator violation"))
    return {
        "trial_id": data.trial_id,
        "stage": data.stage,
        "status": "valid",
        "passed": bool(passed),
        "criteria": criteria,
        "first_failure": _pick_first_failure(failures),
        "diagnostics": diag,
        "details": {},
    }


def _pick_first_failure(failures: List[Tuple[str, Optional[float], str]]) -> Optional[dict]:
    if not failures:
        return None
    timed = [f for f in failures if f[1] is not None]
    if timed:
        name, t, detail = min(timed, key=lambda f: f[1])
        return {"criterion": name, "t": round(float(t), 4), "detail": detail}
    name, _, detail = failures[0]
    return {"criterion": name, "t": None, "detail": detail}


def _invalid_result(trial_id: str, stage: str, exc: Exception) -> dict:
    return {
        "trial_id": trial_id,
        "stage": stage,
        "status": "invalid",
        "passed": False,
        "error": str(exc),
        "criteria": {},
        "first_failure": {"criterion": "telemetry", "t": None, "detail": str(exc)},
    }


def evaluate_records(
    trial_id: str,
    stage: str,
    records,
    movable_names,
    lower,
    upper,
    effort,
    vel_limit,
    integrity_flags=None,
    metadata=None,
    protocol=None,
) -> dict:
    """Build TrialData and evaluate, returning an invalid result for bad data."""
    try:
        data = TrialData.from_records(
            trial_id=trial_id,
            stage=stage,
            records=records,
            movable_names=movable_names,
            lower=lower,
            upper=upper,
            effort=effort,
            vel_limit=vel_limit,
            integrity_flags=integrity_flags or {},
            metadata=metadata or {},
        )
        return evaluate(data, protocol)
    except TelemetryError as exc:
        return _invalid_result(trial_id, stage, exc)


def evaluate(data: TrialData, protocol: dict) -> dict:
    try:
        if data.stage == "M1":
            return _evaluate_m1(data, protocol)
        if data.stage == "M2":
            return _evaluate_m2(data, protocol)
        return _evaluate_smoke(data, protocol)
    except TelemetryError as exc:
        return {
            "trial_id": data.trial_id,
            "stage": data.stage,
            "status": "invalid",
            "passed": False,
            "error": str(exc),
            "criteria": {},
            "first_failure": {"criterion": "telemetry", "t": None, "detail": str(exc)},
        }
