"""Generate frozen scheduler/logic golden fixtures from native v17 R12/R15 source."""
from __future__ import annotations
import json, shutil, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import autorobot_v17.sim2sim  # noqa
from autorobot_v17.paths import add_source_paths
add_source_paths()
import math
from autorobot_v17.r12.logic_r12 import (
    FallDetectorR12, WaitObserverR12, RetryBudget, classify_orientation,
    evaluate_timed_arc, ARC_CFG,
)
from autorobot_v17.metrics import wrap_angle

FIX = ROOT / "web/assets/fixtures"
SRC_PARITY = ROOT / "output/V17-SIM2SIM-C01/scheduler_parity/scheduler.json"
shutil.copyfile(SRC_PARITY, FIX / "scheduler_golden_native.json")
prot = json.loads((ROOT / "configs/protocol_frozen_r12.json").read_text())
out = {
    "schema": "autorobot_v17.web.scheduler_logic_golden.v1",
    "source_native_parity_fixture": "scheduler_golden_native.json",
    "classifier_cases": [], "fall_sequence": [], "wait_sequence": [], "retry_sequence": [],
    "wrap_cases": [], "timed_arc_cases": [],
}
# classifier pure cases
cls_inputs = [
    ("back_valid", 180.0, 0.0, 5.0, 100.0, 0.01, 0.01, 0.01, True),
    ("side_left_valid", 90.0, -1.0, 50.0, 0.0, 0.02, 0.02, 0.02, True),
    ("side_right_valid", 90.0, 1.0, 50.0, 0.0, 0.02, 0.02, 0.02, True),
    ("upright_invalid", 5.0, 0.0, 50.0, 0.0, 0.0, 0.0, 0.0, True),
    ("side_ambiguous", 90.0, 0.0, 50.0, 0.0, 0.01, 0.01, 0.01, True),
    ("unsafe_invalid", 180.0, 0.0, 5.0, 100.0, 0.01, 0.01, 0.01, False),
    ("gyro_invalid", 180.0, 0.0, 5.0, 100.0, 0.2, 0.01, 0.01, True),
]
for name, tilt, sd, nf, bs, lin, ang, mjv, safe in cls_inputs:
    out["classifier_cases"].append({"id": name, "input": [tilt, sd, nf, bs, lin, ang, mjv, bool(safe)],
        "expected": classify_orientation(tilt, sd, nf, bs, lin, ang, mjv, safe)})
# fall detector sequence
det = FallDetectorR12(prot["reactive_scheduler"]["fall_detector"])
det.reset()
seq = [
    {"tilt_deg": 56.0, "root_height_m": 0.15, "loaded_paws": 0, "total_foot_vertical_fraction": 0.1,
     "base_contact_force_n": 2.0, "lin_speed": 0.1, "fatal": False, "phase": "WALK",
     "intentional": False, "measured": True},
    {"tilt_deg": 56.0, "root_height_m": 0.15, "loaded_paws": 0, "total_foot_vertical_fraction": 0.1,
     "base_contact_force_n": 2.0, "lin_speed": 0.1, "fatal": False, "phase": "WALK",
     "intentional": False, "measured": True},
    {"tilt_deg": 20.0, "root_height_m": 0.25, "loaded_paws": 4, "total_foot_vertical_fraction": 0.9,
     "base_contact_force_n": 0.0, "lin_speed": 0.05, "fatal": False, "phase": "WALK",
     "intentional": False, "measured": True},
    {"tilt_deg": 70.0, "root_height_m": 0.10, "loaded_paws": 4, "total_foot_vertical_fraction": 1.0,
     "base_contact_force_n": 0.0, "lin_speed": 0.05, "fatal": True, "phase": "WALK",
     "intentional": False, "measured": True},
    {"tilt_deg": 70.0, "root_height_m": 0.05, "loaded_paws": 4, "total_foot_vertical_fraction": 1.0,
     "base_contact_force_n": 0.0, "lin_speed": 0.05, "fatal": False, "phase": "WALK",
     "intentional": False, "measured": True},
    {"tilt_deg": 70.0, "root_height_m": 0.05, "loaded_paws": 4, "total_foot_vertical_fraction": 1.0,
     "base_contact_force_n": 0.0, "lin_speed": 0.05, "fatal": False, "phase": "WALK",
     "intentional": False, "measured": True},
    {"tilt_deg": 20.0, "root_height_m": 0.25, "loaded_paws": 4, "total_foot_vertical_fraction": 0.9,
     "base_contact_force_n": 0.0, "lin_speed": 0.05, "fatal": False, "phase": "STABILIZE",
     "intentional": True, "measured": True},
    {"tilt_deg": 56.0, "root_height_m": 0.15, "loaded_paws": 0, "total_foot_vertical_fraction": 0.1,
     "base_contact_force_n": 2.0, "lin_speed": 0.1, "fatal": False, "phase": "RECOVER",
     "intentional": False, "measured": True},
]
for i, s in enumerate(seq):
    r = det.observe(100 + i, s["tilt_deg"], s["root_height_m"], s["loaded_paws"],
                    s["total_foot_vertical_fraction"], s["base_contact_force_n"], s["lin_speed"],
                    s["fatal"], s["phase"], intentional_pose=s["intentional"], measured=s["measured"])
    out["fall_sequence"].append({"input": s, "expected": {k: r.get(k) for k in
        ("status", "candidate", "triggered", "streak", "max_streak", "fatal_safety", "measured_finite")}})
# wait observer sequence
waiter = WaitObserverR12(max_wait_ticks=5)
wseq = [
    (5.0, 0.0, 50, 0, 0.0, 0.0, 0.0, True),
    (90.0, 1.0, 50, 0, 0.0, 0.0, 0.0, True),
    (90.0, 1.0, 0, 0, 0.0, 0.0, 0.0, False),
]
for i, (tilt, sd, nf, bs, lin, ang, mjv, safe) in enumerate(wseq):
    r = waiter.observe(tilt, sd, nf, bs, lin, ang, mjv, safe, fatal_safety=False)
    out["wait_sequence"].append({"input": [tilt, sd, nf, bs, lin, ang, mjv, bool(safe)],
        "expected": {"status": r["status"], "valid": r["valid"], "ticks": r["ticks"],
                     "reason": r["reason"], "actual_class": (r["classification"] or {}).get("actual_class")}})
# timeout case with max 5
for i in range(5):
    r = waiter.observe(180.0, 0.0, 5.0, 100.0, 0.01, 0.01, 0.01, True)
out["wait_sequence"].append({"input": None, "expected": {"status": r["status"], "valid": r["valid"],
    "ticks": r["ticks"], "reason": r["reason"], "actual_class": (r["classification"] or {}).get("actual_class")}})
# retry budget
rb = RetryBudget(1, 2)
ops = []
for act in ("can", "rec", "can", "rec", "can", "rec", "can", "rec"):
    if act == "can":
        ops.append({"op": "can", "expected": rb.can_enter()})
    else:
        ops.append({"op": "record", "expected": rb.record_entry()})
out["retry_sequence"] = {"initial_planned": 1, "max_retriggered": 2, "ops": ops,
    "final": {"entries": rb.entries, "max_total": rb.max_total, "retriggered_used": rb.retriggered_used(),
              "remaining_total": rb.remaining_total()}}
# wrap cases
for x in [0.0, 0.1, math.pi - 0.01, math.pi + 0.01, -math.pi - 0.01, 7.0, -7.0, 3 * math.pi]:
    out["wrap_cases"].append({"x": x, "expected": math.atan2(math.sin(x), math.cos(x))})
# timed arc cases
base = {"signed_yaw_rad": -0.588, "forward_displacement_m": 0.85, "fit_radius_m": 1.5,
        "fit_rms_residual_m": 0.05, "active_ticks": 100, "active_duration_s": 2.0, "safety_ok": True}
seg_cw = {"direction": "cw", "vx_cmd_mps": 0.45, "radius_m": 1.5}
variants = [
    ("pass_cw", base, seg_cw),
    ("wrong_sign", {**base, "signed_yaw_rad": 0.588}, seg_cw),
    ("yaw_error", {**base, "signed_yaw_rad": -0.2}, seg_cw),
    ("forward_too_small", {**base, "forward_displacement_m": 0.3}, seg_cw),
    ("fit_radius_high", {**base, "fit_radius_m": 3.0}, seg_cw),
    ("fit_rms_high", {**base, "fit_rms_residual_m": 0.5}, seg_cw),
    ("safety_false", {**base, "safety_ok": False}, seg_cw),
    ("short_window", {**base, "active_ticks": 99, "active_duration_s": 1.98}, seg_cw),
]
for name, m, seg in variants:
    ok, reason, info = evaluate_timed_arc(m, seg, ARC_CFG)
    out["timed_arc_cases"].append({"id": name, "metrics": m, "seg": seg,
        "expected": {"ok": bool(ok), "reason": reason, "info": info}})
(FIX / "scheduler_logic_golden.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote scheduler fixtures", len(out["timed_arc_cases"]), "arc cases")
