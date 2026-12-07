#!/usr/bin/env python3
"""Diagnose the preserved exp1 H2 failure from telemetry and the reproduction.

This script intentionally separates observed facts from hypotheses.  It does
not modify the exp1 workspace and does not score exp1 against the v2 gates as
if the old controller had been run under the v2 protocol.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trusted.protocol import load_protocol


def load_csv(path: Path) -> list:
    with open(path, "r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def f(row: dict, key: str) -> float:
    return float(row[key])


def first_gt(rows, key, threshold, absval=True):
    for r in rows:
        v = f(r, key)
        if (abs(v) if absval else v) > threshold:
            return {"t": f(r, "t_sim"), "value": v}
    return None


def first_lt(rows, key, threshold):
    for r in rows:
        v = f(r, key)
        if v < threshold:
            return {"t": f(r, "t_sim"), "value": v}
    return None


def sustained_first(mask, t, min_duration):
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if t[i - 1] - t[start] + dt >= min_duration - 1e-9:
                return {"t": float(t[start]), "duration": float(t[i - 1] - t[start] + dt)}
            start = None
    if start is not None and t[-1] - t[start] + dt >= min_duration - 1e-9:
        return {"t": float(t[start]), "duration": float(t[-1] - t[start] + dt)}
    return None


def intervals(mask, t):
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    out = []
    start = None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append({"start": float(t[start]), "end": float(t[i - 1]), "duration": float(t[i - 1] - t[start] + dt)})
            start = None
    if start is not None:
        out.append({"start": float(t[start]), "end": float(t[-1]), "duration": float(t[-1] - t[start] + dt)})
    return out


def analyze_walk(rows, h0, weight, urdf_effort):
    t = np.array([f(r, "t_sim") for r in rows])
    pitch = np.array([f(r, "pitch_deg") for r in rows])
    roll = np.array([f(r, "roll_deg") for r in rows])
    base_z = np.array([f(r, "base_z") for r in rows])
    pelvis_z = base_z - (-0.01452551)
    height_ratio = pelvis_z / h0
    other = np.array([int(r["other_contacts"]) for r in rows])
    nonfoot_mask = other > 0

    attitude_fall = (np.abs(pitch) > 45.0) | (np.abs(roll) > 45.0)
    height_fall = height_ratio < 0.70
    fall_candidates = []
    if nonfoot_mask.any():
        i = int(np.flatnonzero(nonfoot_mask)[0])
        fall_candidates.append(("nonfoot_contact", float(t[i])))
    a = sustained_first(attitude_fall, t, 0.20)
    if a:
        fall_candidates.append(("attitude_45deg_0.20s", a["t"]))
    h = sustained_first(height_fall, t, 0.20)
    if h:
        fall_candidates.append(("pelvis_below_0.70H0_0.20s", h["t"]))
    fall_time = min(fall_candidates, key=lambda x: x[1]) if fall_candidates else None
    fall_idx = int(np.searchsorted(t, fall_time[1])) if fall_time else len(t) - 1

    detail = {
        "rows": len(rows),
        "duration_s": float(t[-1]),
        "first_pitch_gt_deg": {thr: first_gt(rows, "pitch_deg", thr) for thr in (2, 3, 5, 7, 10, 15, 20, 30, 45)},
        "first_roll_gt_deg": {thr: first_gt(rows, "roll_deg", thr) for thr in (2, 5, 10, 15, 20, 30, 45)},
        "first_base_z_below_m": {thr: first_lt(rows, "base_z", thr) for thr in (0.95, 0.90, 0.85, 0.80, 0.75, 0.70)},
        "first_nonfoot_contact": None if not nonfoot_mask.any() else {
            "t": float(t[int(np.flatnonzero(nonfoot_mask)[0])]),
            "other_contacts": int(other[int(np.flatnonzero(nonfoot_mask)[0])]),
        },
        "fall": {
            "candidates": [{"kind": k, "t": round(v, 4)} for k, v in fall_candidates],
            "first": None if fall_time is None else {"kind": fall_time[0], "t": round(fall_time[1], 4)},
            "first_pitch_gt_5": first_gt(rows, "pitch_deg", 5),
            "first_roll_gt_5": first_gt(rows, "roll_deg", 5),
        },
    }

    # Weight transfer / contacts.
    phase = np.array([int(r["phase"]) for r in rows])
    left_force = np.array([f(r, "left_normal_force") for r in rows])
    right_force = np.array([f(r, "right_normal_force") for r in rows])
    both_loaded = (left_force > 0.01 * weight) & (right_force > 0.01 * weight)
    before = slice(0, fall_idx + 1)
    detail["weight_transfer"] = {
        "initial_left_force_n": float(left_force[0]),
        "initial_right_force_n": float(right_force[0]),
        "initial_left_load_frac": float(left_force[0] / max(left_force[0] + right_force[0], 1e-9)),
        "both_loaded_fraction_before_fall": float(np.mean(both_loaded[before])),
        "single_support_intervals": [
            iv for iv in intervals((phase == 0) | (phase == 1), t)
            if iv["end"] <= (fall_time[1] if fall_time else t[-1])
        ],
        "double_support_intervals": [
            iv for iv in intervals(phase == 2, t)
            if iv["start"] <= (fall_time[1] if fall_time else t[-1])
        ],
        "max_left_force_n_before_fall": float(np.max(left_force[before])),
        "max_right_force_n_before_fall": float(np.max(right_force[before])),
    }

    # Stance slip: only while the foot has contact and is near the ground.
    slip = {}
    for side in ("left", "right"):
        x = np.array([f(r, f"{side}_foot_x") for r in rows])
        y = np.array([f(r, f"{side}_foot_y") for r in rows])
        z = np.array([f(r, f"{side}_foot_z") for r in rows])
        contact = np.array([int(r[f"{side}_contacts"]) > 0 for r in rows])
        stance = contact & (z < 0.085)
        ivs = intervals(stance, t)
        max_slip = 0.0
        max_at = None
        first_iv = None
        first_slip = 0.0
        for iv in ivs:
            sl = slice(int(np.searchsorted(t, iv["start"])), int(np.searchsorted(t, iv["end"])) + 1)
            if sl.stop - sl.start < 2:
                continue
            d = np.sqrt((x[sl] - x[sl.start]) ** 2 + (y[sl] - y[sl.start]) ** 2)
            if first_iv is None:
                first_iv = iv
                first_slip = float(np.max(d))
            if float(np.max(d)) > max_slip:
                max_slip = float(np.max(d))
                max_at = float(t[sl.start + int(np.argmax(d))])
        slip[side] = {
            "stance_intervals": len(ivs),
            "first_stance_interval": first_iv,
            "first_stance_max_drift_m": round(first_slip, 5),
            "max_horizontal_drift_m": round(max_slip, 5),
            "max_drift_t": max_at,
        }
    detail["stance_slip"] = slip

    # Joint tracking and saturation before the fall.
    joints = [k[len("qdes_"):] for k in rows[0] if k.startswith("qdes_")]
    tracking = {}
    sat = {}
    for joint in joints:
        err = np.array([abs(f(r, "qdes_" + joint) - f(r, "q_" + joint)) for r in rows])[before]
        tau = np.array([abs(f(r, "tau_" + joint)) for r in rows])[before]
        limit = float(urdf_effort.get(joint, 1e9))
        tracking[joint] = float(np.max(err))
        sat[joint] = {
            "steps": int(np.sum(tau >= limit - 1e-6)),
            "first_t": None,
            "limit_nm": limit,
        }
        idx = np.flatnonzero(tau >= limit - 1e-6)
        if len(idx):
            sat[joint]["first_t"] = float(t[before][idx[0]])
    detail["tracking"] = {
        "max_tracking_error_rad": dict(sorted(tracking.items(), key=lambda kv: -kv[1])[:12]),
        "saturation_before_fall": {
            k: v for k, v in sorted(sat.items(), key=lambda kv: -kv[1]["steps"]) if v["steps"] > 0
        },
    }
    return detail


def analyze_stand(rows, h0, weight):
    t = np.array([f(r, "t_sim") for r in rows])
    lf = np.array([f(r, "left_normal_force") for r in rows])
    rf = np.array([f(r, "right_normal_force") for r in rows])
    both = (lf > 0.01 * weight) & (rf > 0.01 * weight)
    pelvis_z = np.array([f(r, "base_z") for r in rows]) - (-0.01452551)
    drift = {}
    for side in ("left", "right"):
        x = np.array([f(r, f"{side}_foot_x") for r in rows])
        y = np.array([f(r, f"{side}_foot_y") for r in rows])
        drift[side] = float(np.max(np.sqrt((x - x[0]) ** 2 + (y - y[0]) ** 2)))
    return {
        "duration_s": float(t[-1]),
        "both_loaded_fraction": float(np.mean(both)),
        "left_force_min_max_n": [float(np.min(lf)), float(np.max(lf))],
        "right_force_min_max_n": [float(np.min(rf)), float(np.max(rf))],
        "height_ratio_min": float(np.min(pelvis_z / h0)),
        "max_roll_deg": float(np.max(np.abs([f(r, "roll_deg") for r in rows]))),
        "max_pitch_deg": float(np.max(np.abs([f(r, "pitch_deg") for r in rows]))),
        "max_foot_drift_m": drift,
        "note": "This is the preserved 10 s exp1 stand, not a v2 M1 30 s validation.",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp1-dir", type=Path, default=ROOT.parent / "exp1")
    ap.add_argument("--repro", type=Path, default=ROOT / "artifacts" / "baseline" / "exp1_reproduction")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "baseline" / "exp1_diagnosis.json")
    ap.add_argument("--md", type=Path, default=ROOT / "artifacts" / "baseline" / "exp1_diagnosis.md")
    args = ap.parse_args(argv)

    protocol = load_protocol()
    h0 = float(protocol["model"]["h0_pelvis_m"])
    weight = float(protocol["model"]["weight_n"])
    import xml.etree.ElementTree as ET

    urdf_path = Path(protocol["model"]["urdf_root"]) / protocol["model"]["urdf_rel"]
    root = ET.parse(urdf_path).getroot()
    urdf_effort = {}
    for j in root.findall("joint"):
        limit = j.find("limit")
        if limit is not None and limit.get("effort") is not None:
            urdf_effort[j.get("name")] = float(limit.get("effort"))

    walk_path = args.exp1_dir / "artifacts" / "telemetry" / "trial_001.csv"
    stand_path = args.exp1_dir / "artifacts" / "standing" / "telemetry" / "trial_001.csv"
    results_path = args.exp1_dir / "artifacts" / "results.json"
    audit_path = args.exp1_dir / "artifacts" / "model_audit.json"
    repro_path = args.repro / "telemetry" / "trial_001.csv"

    if not walk_path.exists():
        raise SystemExit(f"missing prior walk telemetry {walk_path}")
    walk_rows = load_csv(walk_path)
    walk = analyze_walk(walk_rows, h0, weight, urdf_effort)
    stand = analyze_stand(load_csv(stand_path), h0, weight) if stand_path.exists() else None

    results = json.load(open(results_path)) if results_path.exists() else None
    exp1_audit = json.load(open(audit_path)) if audit_path.exists() else None

    repro_diff = None
    if repro_path.exists():
        repro_rows = load_csv(repro_path)
        keys = ["base_x", "base_y", "base_z", "roll_deg", "pitch_deg",
                "left_normal_force", "right_normal_force", "left_foot_x", "right_foot_x"]
        n = min(len(walk_rows), len(repro_rows))
        repro_diff = {
            "rows": [len(walk_rows), len(repro_rows)],
            "max_abs_diff": {
                k: float(max(abs(float(walk_rows[i][k]) - float(repro_rows[i][k])) for i in range(n)))
                for k in keys
            },
            "note": "Zero difference confirms deterministic reproduction of the preserved exp1 trial.",
        }

    # Prior code/asset issues verified from code inspection and the v2 audit.
    model_issues = {
        "urdf_sha256": protocol["model"]["urdf_sha256"],
        "urdf_sum_mass_kg": None if exp1_audit is None else exp1_audit.get("urdf_total_mass_kg"),
        "pybullet_loaded_mass_kg": None if exp1_audit is None else exp1_audit.get("urdf_total_mass_kg", 0) + 3.0,
        "implicit_mass_kg": 3.0,
        "massless_links": ["camera", "imu_in_torso", "imu_in_pelvis"],
        "prior_com_helper_double_offset": {
            "fact": "exp1 _compute_com added R @ localInertialPosition to getBasePositionAndOrientation, which already returns the base COM.",
            "estimated_com_z_error_m": round(8.5477 / 78.5874563 * 0.01452551, 6),
        },
        "prior_initial_foot_target_z_m": 0.098,
        "verified_foot_sole_offset_m": float(protocol["model"]["foot_sole_offset_m"]),
        "estimated_startup_foot_drop_m": round(0.098 - float(protocol["model"]["foot_sole_offset_m"]), 6),
        "prior_reset_base_semantics": {
            "fact": "resetBasePositionAndOrientation sets the base COM while loadURDF(basePosition=...) sets the link frame; exp1 reset with the load value, raising the link frame by one pelvis inertial offset.",
            "offset_m": 0.01452551,
        },
        "foot_contact_mesh": "left/right_ankle_pitch_link.stl; ankle_roll_link collision is absent",
    }

    facts = {
        "human_observation": "one half-step then tipping/falling in all three clips",
        "facts": [
            f"exp1 walk trial_001 falls; first non-foot contact at t={walk['first_nonfoot_contact']['t'] if walk['first_nonfoot_contact'] else None} s.",
            f"First |pitch| > 5 deg at t={walk['fall']['first_pitch_gt_5']['t'] if walk['fall']['first_pitch_gt_5'] else None} s; first |roll| > 5 deg at t={walk['fall']['first_roll_gt_5']['t'] if walk['fall']['first_roll_gt_5'] else None} s.",
            f"First base_z < 0.90 m at t={walk['first_base_z_below_m'][0.9]['t'] if walk['first_base_z_below_m'][0.9] else None} s.",
            f"In the first stance interval, maximum horizontal foot drift was left {walk['stance_slip']['left']['first_stance_max_drift_m']} m and right {walk['stance_slip']['right']['first_stance_max_drift_m']} m; over all near-ground stance intervals it was left {walk['stance_slip']['left']['max_horizontal_drift_m']} m and right {walk['stance_slip']['right']['max_horizontal_drift_m']} m. The large 0.15-0.32 m displacements are intended swing/post-fall motion, not stance slip.",
            f"Both feet were loaded (>1% weight) for {100*walk['weight_transfer']['both_loaded_fraction_before_fall']:.1f}% of the pre-fall interval; this low fraction is consistent with intentional single-support phases. The robot did perform load-transfer phases (see single-support intervals).",
            f"Ankle-pitch torque saturation begins at t={walk['tracking']['saturation_before_fall'].get('right_ankle_pitch_joint', {}).get('first_t')} s (right) and t={walk['tracking']['saturation_before_fall'].get('left_ankle_pitch_joint', {}).get('first_t')} s (left).",
            f"Maximum pre-fall hip-pitch tracking error is {walk['tracking']['max_tracking_error_rad'].get('left_hip_pitch_joint', 0):.4f} rad; ankle-pitch tracking error is {walk['tracking']['max_tracking_error_rad'].get('left_ankle_pitch_joint', 0):.4f} rad.",
            "The reproduced baseline telemetry is bit-identical to the preserved exp1 telemetry for the checked columns." if repro_diff and all(v == 0.0 for v in repro_diff["max_abs_diff"].values()) else "Reproduction comparison is incomplete.",
        ],
        "hypotheses": [
            "H1 (primary): the fall is a loss of balance during the second/third diagonal double-support transfer and swing, not a simple foot-slip event. The first clear pitch growth occurs during/after the right single-support phase around 3.95-4.0 s, before the large roll.",
            "H2: low ankle-roll effort (19 N.m) and ankle-pitch saturation prevent the position servo from rejecting the swing-leg reaction; the tracking errors and saturation times support this as a contributing factor, not a proven sole cause.",
            "H3: the 2.7 cm initial foot drop (target foot z 0.098 vs verified sole offset 0.071) and the 1.45 cm reset/link-frame mismatch injected an avoidable startup transient; the telemetry shows early load oscillation and ankle saturation, but a causal link to the 4.59 s fall is not proven.",
            "H4: the exp1 controller has no explicit measured COM/CoP or normal-force feedback; its diagonal transfer is open-loop. This is consistent with the observed load oscillation, but the v2 experiment has not yet demonstrated a better closed-loop alternative.",
        ],
        "not_supported": [
            "The prior controller did not fail because it never transferred weight: it did transfer load and produce single-support phases.",
            "The prior robot did not simply slip on both feet during the initial stance: initial stance drift was small.",
            "The prior fall cannot be attributed to a single actuator limit without a controlled ablation.",
        ],
    }

    diagnosis = {
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "inputs_inspected": {
            "exp1_readme": str(args.exp1_dir / "README.md"),
            "exp1_task_spec": str(args.exp1_dir / "h2_opencode_task_specification.md"),
            "exp1_model": str(args.exp1_dir / "h2_model.py"),
            "exp1_locomotion": str(args.exp1_dir / "h2_locomotion.py"),
            "exp1_config": str(args.exp1_dir / "config" / "h2_walk.json"),
            "exp1_audit": str(audit_path),
            "exp1_results": str(results_path),
            "exp1_walk_telemetry": str(walk_path),
            "exp1_stand_telemetry": str(stand_path),
            "exp1_videos_present": [str(p.name) for p in sorted((args.exp1_dir / "artifacts" / "videos").glob("*.mp4"))],
            "reproduction_telemetry": str(repro_path),
        },
        "v2_definitions": {"h0_pelvis_m": h0, "weight_n": weight},
        "walk": walk,
        "stand": stand,
        "reproduction": repro_diff,
        "exp1_results_summary": None if results is None else results.get("summary"),
        "model_issues": model_issues,
        "diagnosis": facts,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(diagnosis, f, indent=2)
        f.write("\n")

    md = []
    md.append("# exp1 H2 failure diagnosis (preserved negative baseline)\n")
    md.append(f"Generated: {diagnosis['generated_utc']}\n")
    md.append("## Facts\n")
    for fact in facts["facts"]:
        md.append(f"- {fact}")
    md.append("\n## Hypotheses (not proven by this analysis)\n")
    for hyp in facts["hypotheses"]:
        md.append(f"- {hyp}")
    md.append("\n## Interpretations not supported by the telemetry\n")
    for item in facts["not_supported"]:
        md.append(f"- {item}")
    md.append("\n## Prior model/asset issues\n")
    md.append(f"- URDF SHA-256: `{model_issues['urdf_sha256']}`")
    md.append(f"- Implicit mass: {model_issues['implicit_mass_kg']} kg from `{', '.join(model_issues['massless_links'])}`")
    md.append(f"- Prior COM helper double-offset estimate: {model_issues['prior_com_helper_double_offset']['estimated_com_z_error_m']} m")
    md.append(f"- Prior initial foot target 0.098 m vs verified sole offset {model_issues['verified_foot_sole_offset_m']:.5f} m -> about {model_issues['estimated_startup_foot_drop_m']} m startup drop")
    md.append("- `resetBasePositionAndOrientation` sets the base COM; `loadURDF(basePosition=...)` sets the link frame. exp1 reset with the load value, shifting the link frame by one pelvis inertial offset (0.0145 m).")
    md.append("\n## Reproduction\n")
    if repro_diff:
        md.append(f"- Original/reproduction rows: {repro_diff['rows']}")
        md.append(f"- Max absolute difference over checked columns: {repro_diff['max_abs_diff']}")
        md.append(f"- {repro_diff['note']}")
    md.append("\n## Preserved exp1 stand (not v2 M1)\n")
    if stand:
        md.append(f"- Duration {stand['duration_s']} s; both feet loaded {100*stand['both_loaded_fraction']:.1f}% of the interval; max roll {stand['max_roll_deg']:.2f} deg, max pitch {stand['max_pitch_deg']:.2f} deg; max foot drift {stand['max_foot_drift_m']} m.")
        md.append("- This 10 s stand does not satisfy the v2 M1 30 s interval or the 95% both-loaded criterion.")
    md.append("\n## Interpretation for v2\n")
    md.append("- The prior failure is a negative baseline, not a verified root-cause diagnosis.")
    md.append("- v2 M1/M2 must use measured load/attitude feedback and must not assume that an open-loop joint trajectory transfers weight.")
    md.append("- The v2 evaluator measures actual normal forces, foot drift, attitude, height and actuator limits independently of the controller.")
    args.md.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "wrote": str(args.out),
        "markdown": str(args.md),
        "fall": walk["fall"]["first"],
        "first_pitch_gt_5": walk["fall"]["first_pitch_gt_5"],
        "first_roll_gt_5": walk["fall"]["first_roll_gt_5"],
        "both_loaded_fraction_before_fall": walk["weight_transfer"]["both_loaded_fraction_before_fall"],
        "stance_slip": {k: v["max_horizontal_drift_m"] for k, v in walk["stance_slip"].items()},
        "repro_max_abs_diff": None if repro_diff is None else repro_diff["max_abs_diff"],
        "stand": stand,
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
