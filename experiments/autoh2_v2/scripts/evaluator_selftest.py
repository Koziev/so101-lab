#!/usr/bin/env python3
"""Synthetic evaluator tests required by the AutoH2 v2 protocol.

These tests exercise the trusted evaluator with known good and known bad
telemetry.  They do not run PyBullet and do not claim controller success.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trusted.evaluator import _detect_m2_cycles, evaluate_records
from trusted.hashes import verify_frozen
from trusted.metrics import (
    convex_hull_2d,
    point_in_polygon,
    polygon_area,
    weighted_centroid_xy,
)
from trusted.protocol import HASHES_PATH, load_protocol


NAMES = [f"j{i}" for i in range(31)]
LOWER = np.full(31, -3.0)
UPPER = np.full(31, 3.0)
EFFORT = np.full(31, 100.0)
VEL = np.full(31, 20.0)
Y0 = 0.09
FOOT_Z = 0.071


def make_records(
    protocol: dict,
    duration: float = 30.0,
    dt: float = 0.01,
    load_frac=None,
    loss_contact_other: bool = False,
    nonfoot_at=None,
    limit_at=None,
    vel_at=None,
    fall_at=None,
    left_foot_shift_at=None,
    right_foot_shift_at=None,
):
    h0 = float(protocol["model"]["h0_pelvis_m"])
    weight = float(protocol["model"]["weight_n"])
    n = int(round(duration / dt))
    records = []
    for k in range(n):
        t = k * dt
        frac = 0.5 if load_frac is None else float(load_frac(t))
        fl = frac * weight
        fr = (1.0 - frac) * weight
        if loss_contact_other and abs(frac - 0.5) > 1e-6:
            if frac > 0.5:
                fr = 0.0
            else:
                fl = 0.0
        q = np.zeros(31)
        qd = np.zeros(31)
        if limit_at is not None and abs(t - limit_at) < dt / 2:
            q[0] = UPPER[0] + 0.01
        if vel_at is not None and abs(t - vel_at) < dt / 2:
            qd[0] = VEL[0] + 1.0
        z = 0.95 * h0
        if fall_at is not None and fall_at <= t <= fall_at + 0.3:
            z = 0.60 * h0
        lx = 0.0
        rx = 0.0
        if left_foot_shift_at is not None and t >= left_foot_shift_at:
            lx = 0.05
        if right_foot_shift_at is not None and t >= right_foot_shift_at:
            rx = 0.05
        records.append(
            {
                "t": t,
                "pelvis_pos": np.array([0.0, 0.0, z]),
                "pelvis_orn": np.array([0.0, 0.0, 0.0, 1.0]),
                "base_com_pos": np.array([0.0, 0.0, z - 0.0145]),
                "base_lin_vel": np.zeros(3),
                "base_ang_vel": np.zeros(3),
                "com_pos": np.array([0.0, 0.0, z]),
                "com_vel": np.zeros(3),
                "q": q,
                "qd": qd,
                "q_des": q.copy(),
                "tau_cmd": np.zeros(31),
                "tau_applied": np.zeros(31),
                "foot": {
                    "left": {
                        "frame_pos": np.array([lx, Y0, FOOT_Z]),
                        "frame_orn": np.array([0.0, 0.0, 0.0, 1.0]),
                        "frame_lin_vel": np.zeros(3),
                        "aabb_min_z": 0.0,
                        "n_contacts": 4,
                        "normal_force": fl,
                    },
                    "right": {
                        "frame_pos": np.array([rx, -Y0, FOOT_Z]),
                        "frame_orn": np.array([0.0, 0.0, 0.0, 1.0]),
                        "frame_lin_vel": np.zeros(3),
                        "aabb_min_z": 0.0,
                        "n_contacts": 4,
                        "normal_force": fr,
                    },
                },
                "nonfoot_contacts": 1 if (nonfoot_at is not None and abs(t - nonfoot_at) < dt / 2) else 0,
                "nonfoot_links": ["torso_link"] if (nonfoot_at is not None and abs(t - nonfoot_at) < dt / 2) else [],
                "self_contacts": 0,
            }
        )
    return records


def evaluate(protocol, records, stage="M1", metadata_extra=None):
    h0 = float(protocol["model"]["h0_pelvis_m"])
    weight = float(protocol["model"]["weight_n"])
    hull = np.array([[-0.08, 0.18], [0.17, 0.18], [0.17, -0.18], [-0.08, -0.18]])
    metadata = {
        "weight_n": weight,
        "support_polygons": [hull] * len(records),
        "enforce_telemetry_integrity": False,
    }
    if metadata_extra:
        metadata.update(metadata_extra)
    return evaluate_records(
        trial_id="synthetic",
        stage=stage,
        records=records,
        movable_names=NAMES,
        lower=LOWER,
        upper=UPPER,
        effort=EFFORT,
        vel_limit=VEL,
        integrity_flags={
            "static_scan_ok": True,
            "trust_boundary": {
                "trusted_runner_owns_client": True,
                "controller_isolated": False,
                "runtime_prohibited_api_verified": False,
                "note": "synthetic in-process fixture",
            },
        },
        metadata=metadata,
        protocol=protocol,
    )


def m2_frac_schedule(t: float, cycles: int = 3, hold_s: float = 0.7, balance_s: float = 0.6) -> float:
    initial = 0.6
    if t < initial:
        return 0.5
    t2 = t - initial
    cycle = 2.0 * (hold_s + balance_s)
    c = int(t2 // cycle)
    if c >= cycles:
        return 0.5
    u = t2 - c * cycle
    if u < hold_s:
        return 0.9
    if u < hold_s + balance_s:
        return 0.5
    if u < 2 * hold_s + balance_s:
        return 0.1
    return 0.5


def main() -> int:
    protocol = load_protocol()
    tests = []

    def add(name, expected_pass, result):
        tests.append(
            {
                "name": name,
                "expected_pass": bool(expected_pass),
                "actual_pass": bool(result.get("passed")),
                "status": result.get("status"),
                "first_failure": result.get("first_failure"),
                "ok": bool(result.get("passed")) == bool(expected_pass),
            }
        )

    # 1. Valid M1 fixture.
    add("m1_pass_synthetic", True, evaluate(protocol, make_records(protocol), "M1"))

    # 2. Non-foot contact.
    add(
        "m1_nonfoot_contact_fails", False,
        evaluate(protocol, make_records(protocol, nonfoot_at=5.0), "M1"),
    )

    # 3. Joint limit violation.
    add(
        "m1_position_limit_fails", False,
        evaluate(protocol, make_records(protocol, limit_at=10.0), "M1"),
    )

    # 4. Velocity limit violation.
    add(
        "m1_velocity_limit_fails", False,
        evaluate(protocol, make_records(protocol, vel_at=10.0), "M1"),
    )

    # 5. Fall by height.
    add(
        "m1_fall_height_fails", False,
        evaluate(protocol, make_records(protocol, fall_at=15.0), "M1"),
    )

    # 6. Interrupted trial.
    add(
        "m1_interrupted_fails", False,
        evaluate(protocol, make_records(protocol, duration=20.0), "M1"),
    )

    # 7. Both feet not loaded for 95% of interval.
    def unload_right(t):
        return 0.5 if not (5.0 <= t <= 8.0) else 1.0

    add(
        "m1_both_feet_loaded_fails", False,
        evaluate(protocol, make_records(protocol, load_frac=unload_right), "M1"),
    )

    # 8. Sustained foot slip.
    add(
        "m1_sustained_slip_fails", False,
        evaluate(protocol, make_records(protocol, left_foot_shift_at=10.0), "M1"),
    )

    # 9. Stationary no-progress: for M2 this is no load transfer.
    add(
        "m2_stationary_no_progress_fails", False,
        evaluate(protocol, make_records(protocol, load_frac=lambda t: 0.5), "M2"),
    )

    # 10. Valid M2 load-transfer fixture.
    add(
        "m2_pass_synthetic", True,
        evaluate(protocol, make_records(protocol, load_frac=m2_frac_schedule), "M2"),
    )

    # 11. Unloaded foot loses contact.
    add(
        "m2_unloaded_foot_loses_contact_fails", False,
        evaluate(
            protocol,
            make_records(protocol, load_frac=m2_frac_schedule, loss_contact_other=True),
            "M2",
        ),
    )

    # 12. Insufficient hold duration.
    add(
        "m2_short_hold_fails", False,
        evaluate(
            protocol,
            make_records(protocol, load_frac=lambda t: m2_frac_schedule(t, hold_s=0.3, balance_s=0.9)),
            "M2",
        ),
    )

    # 13. Insufficient number of cycles.
    add(
        "m2_two_cycles_fails", False,
        evaluate(
            protocol,
            make_records(protocol, load_frac=lambda t: m2_frac_schedule(t, cycles=2)),
            "M2",
        ),
    )

    # 14. Foot drift above 3 cm.
    add(
        "m2_foot_drift_fails", False,
        evaluate(
            protocol,
            make_records(protocol, load_frac=m2_frac_schedule, right_foot_shift_at=5.0),
            "M2",
        ),
    )

    # 15. Missing data.
    missing = evaluate_records(
        trial_id="missing",
        stage="M1",
        records=[],
        movable_names=NAMES,
        lower=LOWER,
        upper=UPPER,
        effort=EFFORT,
        vel_limit=VEL,
        protocol=protocol,
    )
    tests.append(
        {
            "name": "missing_data_invalid",
            "expected_pass": False,
            "actual_pass": bool(missing.get("passed")),
            "status": missing.get("status"),
            "first_failure": missing.get("first_failure"),
            "ok": missing.get("status") == "invalid" and not missing.get("passed"),
        }
    )

    # 16. Convex hull / support-margin regression (the r1 implementation
    # preserved input order instead of lexicographic order and could return a
    # non-convex polygon with a false negative COM margin).
    square = convex_hull_2d(np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0.5, 0.5]]))
    feet_points = np.array([
        [-0.1032, 0.0828], [0.1523, 0.0828], [0.1523, 0.1774], [-0.1032, 0.1774],
        [-0.1003, -0.1724], [0.1553, -0.1724], [0.1553, -0.0777], [-0.1003, -0.0777],
    ])
    feet_hull = convex_hull_2d(feet_points)
    hull_ok = (
        len(square) == 4
        and abs(polygon_area(square) - 1.0) < 1e-9
        and point_in_polygon(np.array([0.5, 0.5]), square)
        and len(feet_hull) >= 5
        and point_in_polygon(np.array([0.0412, 0.0015]), feet_hull)
    )
    tests.append(
        {
            "name": "convex_hull_and_support_margin_regression",
            "expected_pass": True,
            "actual_pass": bool(hull_ok),
            "status": "geometry",
            "first_failure": None if hull_ok else {
                "square_hull": square.tolist(),
                "square_area": polygon_area(square),
                "feet_hull": feet_hull.tolist(),
                "feet_area": polygon_area(feet_hull),
            },
            "ok": bool(hull_ok),
        }
    )

    # 17. Freeze manifest is not accepted before the protocol is frozen.
    ok, problems = verify_frozen({**protocol, "frozen": False}, HASHES_PATH)
    tests.append(
        {
            "name": "unfrozen_protocol_rejected",
            "expected_pass": False,
            "actual_pass": bool(ok),
            "status": "unfrozen",
            "first_failure": problems,
            "ok": (not ok),
        }
    )

    # 18. Overlapping M2 transfer cycles must not be counted as distinct.
    def iv(start, end):
        return {
            "start": float(start), "end": float(end),
            "start_idx": int(round(start / 0.01)),
            "end_idx": int(round(end / 0.01)),
            "duration": float(end - start + 0.01),
        }

    left_holds = [iv(0.0, 0.6), iv(1.0, 1.6)]
    right_holds = [iv(1.2, 1.8), iv(3.0, 3.6)]
    balanced_ivs = [iv(0.6, 1.2), iv(1.8, 2.4), iv(2.4, 3.0), iv(3.6, 4.2)]
    cycles = _detect_m2_cycles(left_holds, right_holds, balanced_ivs)
    non_overlap = all(
        cycles[i]["start"] >= cycles[i - 1]["end"] - 1e-9
        for i in range(1, len(cycles))
    )
    overlap_ok = len(cycles) == 1 and non_overlap
    tests.append(
        {
            "name": "m2_overlapping_cycles_not_counted",
            "expected_pass": True,
            "actual_pass": bool(overlap_ok),
            "status": "geometry",
            "first_failure": None if overlap_ok else {
                "cycles": cycles,
                "count": len(cycles),
                "non_overlap": non_overlap,
            },
            "ok": bool(overlap_ok),
        }
    )

    # 19. Unauthorized foot lift during an otherwise valid M2 interval.
    lift_records = make_records(protocol, load_frac=m2_frac_schedule)
    for rec in lift_records:
        if 9.0 <= float(rec["t"]) <= 9.2:
            rec["foot"]["right"]["normal_force"] = 0.0
    lift_res = evaluate(protocol, lift_records, "M2")
    lift_ok = (
        lift_res.get("status") == "valid"
        and not lift_res.get("passed")
        and lift_res.get("criteria", {}).get("no_swing", {}).get("pass") is False
    )
    tests.append(
        {
            "name": "m2_unauthorized_foot_lift_fails",
            "expected_pass": False,
            "actual_pass": bool(lift_res.get("passed")),
            "status": lift_res.get("status"),
            "first_failure": lift_res.get("first_failure"),
            "ok": bool(lift_ok),
        }
    )

    # 20. Missing samples must be rejected.
    missing_samples = make_records(protocol, duration=30.0, dt=0.01)[:-1]
    missing_res = evaluate(
        protocol, missing_samples, "M1",
        metadata_extra={
            "enforce_telemetry_integrity": True,
            "expected_dt_s": 0.01,
            "expected_samples": 3000,
            "dt_tolerance_s": 1e-9,
            "timestamp_tolerance_s": 1e-6,
        },
    )
    tests.append(
        {
            "name": "missing_samples_rejected",
            "expected_pass": False,
            "actual_pass": bool(missing_res.get("passed")),
            "status": missing_res.get("status"),
            "first_failure": missing_res.get("first_failure"),
            "ok": missing_res.get("status") == "invalid" and not missing_res.get("passed"),
        }
    )

    # 21. Irregular timestamps must be rejected.
    irregular = make_records(protocol, duration=30.0, dt=0.01)
    irregular[100]["t"] = float(irregular[100]["t"]) + 0.005
    irregular_res = evaluate(
        protocol, irregular, "M1",
        metadata_extra={
            "enforce_telemetry_integrity": True,
            "expected_dt_s": 0.01,
            "expected_samples": 3000,
            "dt_tolerance_s": 1e-9,
            "timestamp_tolerance_s": 1e-6,
        },
    )
    tests.append(
        {
            "name": "irregular_timestamps_rejected",
            "expected_pass": False,
            "actual_pass": bool(irregular_res.get("passed")),
            "status": irregular_res.get("status"),
            "first_failure": irregular_res.get("first_failure"),
            "ok": irregular_res.get("status") == "invalid" and not irregular_res.get("passed"),
        }
    )

    # 22. Missing required telemetry field must be rejected.
    missing_field = make_records(protocol, duration=30.0, dt=0.01)
    del missing_field[10]["com_vel"]
    missing_field_res = evaluate(protocol, missing_field, "M1")
    tests.append(
        {
            "name": "missing_required_field_rejected",
            "expected_pass": False,
            "actual_pass": bool(missing_field_res.get("passed")),
            "status": missing_field_res.get("status"),
            "first_failure": missing_field_res.get("first_failure"),
            "ok": missing_field_res.get("status") == "invalid" and not missing_field_res.get("passed"),
        }
    )

    # 23. Per-foot/global CoP must be normal-force weighted, not a simple mean.
    cop = weighted_centroid_xy(np.array([[0.0, 0.0], [1.0, 0.0]]), np.array([1.0, 3.0]))
    cop_ok = cop is not None and abs(float(cop[0]) - 0.75) < 1e-12
    tests.append(
        {
            "name": "force_weighted_cop",
            "expected_pass": True,
            "actual_pass": bool(cop_ok),
            "status": "geometry",
            "first_failure": None if cop_ok else {"cop": None if cop is None else cop.tolist()},
            "ok": bool(cop_ok),
        }
    )

    all_ok = all(t["ok"] for t in tests)
    out = {
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "all_tests_ok": bool(all_ok),
        "tests": tests,
    }
    outpath = ROOT / "artifacts" / "tests" / "evaluator_selftest.json"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
