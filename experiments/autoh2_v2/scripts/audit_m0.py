#!/usr/bin/env python3
"""M0 asset, actuator and initial-contact audit for the unmodified H2.urdf.

Writes artifacts/model_audit.json and fills the measured model constants in
config/protocol.json (leaving the protocol unfrozen).  No controller tuning is
performed here.  The settle check is an initialization/contact sanity check,
not a measured milestone trial.
"""

from __future__ import annotations

import argparse
import copy
import datetime as _dt
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trusted.hashes import sha256_file, write_json_atomic
from trusted.metrics import convex_hull_2d, polygon_area, signed_com_margin
from trusted.model import H2Urdf, euler_from_quat, quat_to_matrix, rpy_to_matrix
from trusted.plant import H2Plant
from trusted.protocol import PROTOCOL_PATH, load_protocol, save_protocol


def _git_revision(repo: Path) -> dict:
    out = {"path": str(repo), "commit": None, "date": None, "remote": None}
    if not (repo / ".git").exists():
        return out
    try:
        out["commit"] = subprocess.check_output(
            ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
        ).strip()
        out["date"] = subprocess.check_output(
            ["git", "-C", str(repo), "log", "-1", "--format=%cI"], text=True
        ).strip()
        out["remote"] = subprocess.check_output(
            ["git", "-C", str(repo), "remote", "get-url", "origin"], text=True
        ).strip()
    except Exception as exc:
        out["error"] = repr(exc)
    return out


def _loaded_link_masses(plant: H2Plant) -> dict:
    out = {}
    d = p.getDynamicsInfo(plant.rid, -1)
    out["pelvis"] = {"mass": float(d[0]), "inertia": [float(v) for v in d[2]],
                     "local_inertial_pos": [float(v) for v in d[3]]}
    for i in range(plant.num_joints):
        d = p.getDynamicsInfo(plant.rid, i)
        name = plant.link_name[i]
        out[name] = {"mass": float(d[0]), "inertia": [float(v) for v in d[2]],
                     "local_inertial_pos": [float(v) for v in d[3]]}
    return out


def _joint_audit(plant: H2Plant, model: H2Urdf) -> dict:
    rows = []
    for name in plant.mov_name:
        idx = plant.joint_index_by_name[name]
        info = p.getJointInfo(plant.rid, idx)
        urdf = model.joints[name]
        loaded_axis_field = [float(v) for v in info[13]]
        row = {
            "name": name,
            "type": "revolute",
            "parent": urdf.parent,
            "child": urdf.child,
            "urdf_axis": list(urdf.axis) if urdf.axis else None,
            "pybullet_axis_field": loaded_axis_field,
            "urdf_lower": urdf.lower,
            "urdf_upper": urdf.upper,
            "loaded_lower": float(info[8]),
            "loaded_upper": float(info[9]),
            "limits_match": bool(
                urdf.lower is not None and urdf.upper is not None
                and abs(urdf.lower - float(info[8])) < 1e-6
                and abs(urdf.upper - float(info[9])) < 1e-6
            ),
            "urdf_effort_nm": urdf.effort,
            "loaded_effort_nm": float(info[10]),
            "effort_match": bool(urdf.effort is not None and abs(urdf.effort - float(info[10])) < 1e-6),
            "urdf_velocity_rad_s": urdf.velocity,
            "loaded_velocity_rad_s": float(info[11]),
            "velocity_match": bool(
                urdf.velocity is not None and abs(urdf.velocity - float(info[11])) < 1e-6
            ),
        }
        rows.append(row)
    return {
        "joints": rows,
        "all_limits_match": all(r["limits_match"] for r in rows),
        "all_efforts_match": all(r["effort_match"] for r in rows),
        "all_velocities_match": all(r["velocity_match"] for r in rows),
        "note": "Axis/sign is verified numerically by perturbing each joint; the raw PyBullet axis field is retained for reference.",
    }


def _numerical_axis_check(plant: H2Plant, model: H2Urdf, eps: float = 0.1) -> dict:
    """Verify each loaded joint's rotation axis and sign against the URDF."""
    rows = []
    for i in plant.movable:
        name = plant.urdf_joint_name[i]
        j = model.joints[name]
        parent_idx = int(p.getJointInfo(plant.rid, i)[16])
        p.resetJointState(plant.rid, i, 0.0, 0.0)
        R0 = quat_to_matrix(p.getLinkState(plant.rid, i, computeForwardKinematics=True)[5])
        p.resetJointState(plant.rid, i, float(eps), 0.0)
        R1 = quat_to_matrix(p.getLinkState(plant.rid, i, computeForwardKinematics=True)[5])
        Rrel = R1 @ R0.T
        angle = float(np.arccos(np.clip((np.trace(Rrel) - 1.0) / 2.0, -1.0, 1.0)))
        if angle < 1e-9:
            actual = np.zeros(3)
        else:
            actual = np.array(
                [Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]]
            ) / (2.0 * np.sin(angle))
        if parent_idx == -1:
            R_parent = quat_to_matrix(p.getBasePositionAndOrientation(plant.rid)[1])
        else:
            R_parent = quat_to_matrix(
                p.getLinkState(plant.rid, parent_idx, computeForwardKinematics=True)[5]
            )
        expected = R_parent @ rpy_to_matrix(j.rpy) @ np.array(j.axis)
        dot = float(np.dot(actual, expected))
        rows.append(
            {
                "name": name,
                "child_link_index": int(i),
                "parent_link_index": parent_idx,
                "actual_axis_world": [float(v) for v in actual],
                "expected_axis_world": [float(v) for v in expected],
                "dot": dot,
                "ok": bool(dot > 0.999),
            }
        )
        p.resetJointState(plant.rid, i, 0.0, 0.0)
    return {
        "eps_rad": float(eps),
        "joints": rows,
        "all_axes_and_signs_ok": all(r["ok"] for r in rows),
    }


def _support_at(plant: H2Plant, weight: float) -> dict:
    contacts = plant.contacts()
    pts_all = []
    forces_all = []
    pts_loaded = []
    foot_force = {"left": 0.0, "right": 0.0}
    foot_n = {"left": 0, "right": 0}
    for side in ("left", "right"):
        cl = contacts["feet"][side]
        foot_n[side] = len(cl)
        foot_force[side] = float(sum(float(c[9]) for c in cl))
        for c in cl:
            pt = np.array(c[5], dtype=float)
            f = float(c[9])
            pts_all.append(pt)
            forces_all.append(f)
            if foot_force[side] > 0.01 * weight:
                pts_loaded.append(pt)
    total_force = float(sum(forces_all))
    if total_force > 1e-9:
        cop = np.average(np.array(pts_all)[:, :2], axis=0, weights=np.array(forces_all))
    else:
        cop = None
    hull = convex_hull_2d(np.array(pts_loaded)[:, :2]) if pts_loaded else np.zeros((0, 2))
    com, _, total_mass = plant.compute_com()
    margin = signed_com_margin(com[:2], hull) if len(hull) >= 3 else None
    return {
        "left_foot_contacts": foot_n["left"],
        "right_foot_contacts": foot_n["right"],
        "left_normal_force_n": foot_force["left"],
        "right_normal_force_n": foot_force["right"],
        "total_normal_force_n": total_force,
        "total_normal_force_frac_weight": total_force / weight,
        "cop_xy": None if cop is None else [float(cop[0]), float(cop[1])],
        "support_polygon_xy": hull.tolist(),
        "support_area_m2": float(polygon_area(hull)),
        "support_valid": bool(len(hull) >= 3 and polygon_area(hull) > 1e-8),
        "com_xy": [float(com[0]), float(com[1])],
        "com_z": float(com[2]),
        "com_margin_m": None if margin is None else float(margin),
        "nonfoot_contacts": len(contacts["nonfoot"]),
        "nonfoot_links": sorted(
            {plant.link_name.get(int(c[3]), str(c[3])) for c in contacts["nonfoot"]}
        ),
        "self_contacts": len(contacts["self"]),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "model_audit.json")
    ap.add_argument("--settle-s", type=float, default=2.0)
    args = ap.parse_args(argv)

    protocol = load_protocol(args.protocol)
    urdf_path = Path(protocol["model"]["urdf_root"]) / protocol["model"]["urdf_rel"]
    model = H2Urdf(urdf_path)
    asset_summary = model.asset_hash_summary()

    # The plant needs a provisional H0 only for its initial load pose; the
    # audit measures the real H0 below.
    temp = copy.deepcopy(protocol)
    temp["model"]["h0_pelvis_m"] = 1.0413
    plant = H2Plant(temp, gui=False, with_ground_markers=False)
    try:
        base_com0, base_orn0 = p.getBasePositionAndOrientation(plant.rid)
        R0 = quat_to_matrix(base_orn0)
        pelvis_link_from_com = np.array(base_com0) - R0 @ plant.pelvis_offset
        requested_load_link = np.array([0.0, 0.0, 1.0413 + float(protocol["model"]["initial_base_height_margin_m"])])
        load_semantics = {
            "requested_load_base_position": requested_load_link.tolist(),
            "reported_base_com_at_load": [float(v) for v in base_com0],
            "pelvis_link_from_reported_com": pelvis_link_from_com.tolist(),
            "getBasePositionAndOrientation_returns_com": bool(
                np.linalg.norm(pelvis_link_from_com[:2]) < 1e-3
                and abs(pelvis_link_from_com[2] - requested_load_link[2]) < 1e-3
            ),
        }
        # Verify resetBasePositionAndOrientation semantics (initialization only).
        p.resetBasePositionAndOrientation(plant.rid, [0.0, 0.0, 2.0], [0.0, 0.0, 0.0, 1.0])
        reset_com, _ = p.getBasePositionAndOrientation(plant.rid)
        reset_link = np.array(reset_com) - plant.pelvis_offset
        load_semantics.update(
            {
                "reset_requested_z": 2.0,
                "reset_reported_com_z": float(reset_com[2]),
                "reset_implied_link_z": float(reset_link[2]),
                "reset_sets_com": bool(abs(float(reset_com[2]) - 2.0) < 1e-6),
            }
        )

        # ------------------------------------------------------------------
        # Neutral geometry: all joints zero, pelvis link frame at 2.0 m.
        # Gravity is temporarily disabled only in this audit client so the
        # static geometry is measured exactly; it is restored before the
        # settle/contact sanity check and is never changed in a measured trial.
        # ------------------------------------------------------------------
        saved_gravity = [float(v) for v in protocol["simulation"]["gravity"]]
        p.setGravity(0.0, 0.0, 0.0)
        for i in plant.movable:
            p.resetJointState(plant.rid, i, 0.0, 0.0)
        p.resetBasePositionAndOrientation(
            plant.rid,
            [0.0, 0.0, 2.0 + plant.pelvis_offset[2]],
            [0.0, 0.0, 0.0, 1.0],
        )
        p.stepSimulation()
        base_com, base_orn = p.getBasePositionAndOrientation(plant.rid)
        link_z = float(base_com[2] - plant.pelvis_offset[2])
        neutral = {}
        sole_min = {}
        for side in ("left", "right"):
            fs = plant.foot_state(side)
            aabb = p.getAABB(plant.rid, plant.foot_link[side])
            sole_min[side] = float(aabb[0][2])
            neutral[side] = {
                "ankle_pitch_link_frame_pos_world": fs["frame_pos"].tolist(),
                "ankle_pitch_frame_pos_relative_pelvis": (
                    fs["frame_pos"] - np.array([0.0, 0.0, link_z])
                ).tolist(),
                "foot_aabb_min": [float(v) for v in aabb[0]],
                "foot_aabb_max": [float(v) for v in aabb[1]],
                "foot_center_xy": [float((aabb[0][0] + aabb[1][0]) / 2), float((aabb[0][1] + aabb[1][1]) / 2)],
                "foot_size_xyz": [float(aabb[1][k] - aabb[0][k]) for k in range(3)],
                "sole_offset_below_ankle_frame_m": float(fs["frame_pos"][2] - aabb[0][2]),
            }
        h0_left = link_z - sole_min["left"]
        h0_right = link_z - sole_min["right"]
        p.setGravity(*saved_gravity)
        h0 = float((h0_left + h0_right) / 2.0)
        foot_sole_offset = float(
            (neutral["left"]["sole_offset_below_ankle_frame_m"]
             + neutral["right"]["sole_offset_below_ankle_frame_m"]) / 2.0
        )
        neutral_com, _, neutral_mass = plant.compute_com()
        neutral_geom = {
            "definition": "All 31 actuated joints at 0 rad, pelvis link frame at z=2.0 m, feet in free space.",
            "h0_left_m": h0_left,
            "h0_right_m": h0_right,
            "h0_pelvis_m": h0,
            "foot_sole_offset_m": foot_sole_offset,
            "feet": neutral,
            "neutral_com_world": neutral_com.tolist(),
            "neutral_mass_kg": neutral_mass,
            "foot_centers_separation_m": abs(
                neutral["left"]["foot_center_xy"][1] - neutral["right"]["foot_center_xy"][1]
            ),
            "foot_center_mean_y_m": float(
                (neutral["left"]["foot_center_xy"][1] + neutral["right"]["foot_center_xy"][1]) / 2
            ),
        }

        # Initial pose with no embedded foot: feet 1 mm above the plane.
        base_z = h0 - 0.03
        y0 = 0.09
        foot_z = foot_sole_offset + 0.001
        q_init = {}
        for side, sy in (("left", 1.0), ("right", -1.0)):
            q, ok, res = model.leg_ik_world(
                side,
                np.array([0.0, 0.0, base_z]),
                np.eye(3),
                np.array([0.0, sy * y0, foot_z]),
                np.eye(3),
                q_seed=np.array([-0.3, 0.0, 0.0, 0.5, 0.0, -0.25]),
            )
            for name, value in zip(model.leg_joint_names[side], q):
                q_init[name] = float(value)
        for name in model.actuated_joints():
            q_init.setdefault(name.name, 0.0)
        plant.reset(
            q_init,
            np.array([0.0, 0.0, base_z]) + plant.pelvis_offset,
            [0.0, 0.0, 0.0, 1.0],
        )
        initial_feet = {}
        for side in ("left", "right"):
            aabb = p.getAABB(plant.rid, plant.foot_link[side])
            initial_feet[side] = {
                "aabb_min_z": float(aabb[0][2]),
                "aabb_min": [float(v) for v in aabb[0]],
                "aabb_max": [float(v) for v in aabb[1]],
            }
        initial_pose = {
            "base_link_z_m": base_z,
            "base_height_ratio_h0": base_z / h0,
            "foot_ankle_target_z_m": foot_z,
            "stance_y_m": y0,
            "ik_q": q_init,
            "feet": initial_feet,
            "no_initial_embed": bool(min(v["aabb_min_z"] for v in initial_feet.values()) > -0.005),
        }

        # ------------------------------------------------------------------
        # Settle sanity check with finite-effort position motors.
        # ------------------------------------------------------------------
        q_arr = np.array([q_init[n] for n in plant.mov_name])
        p.setJointMotorControlArray(
            plant.rid, plant.movable, p.POSITION_CONTROL,
            targetPositions=[float(v) for v in q_arr],
            forces=[float(v) for v in plant.effort],
            positionGains=[2.0] * len(plant.movable),
            velocityGains=[0.5] * len(plant.movable),
        )
        n_settle = int(round(float(args.settle_s) / plant.dt))
        max_sat = 0
        max_track = 0.0
        for _ in range(n_settle):
            p.stepSimulation()
            q, qd, tau = plant.joint_state()
            max_track = max(max_track, float(np.max(np.abs(q - q_arr))))
            max_sat = max(max_sat, int(np.sum(np.abs(tau) >= plant.effort - 1e-6)))
        bp, bo = p.getBasePositionAndOrientation(plant.rid)
        rpy = np.degrees(euler_from_quat(bo))
        weight = float(neutral_mass * 9.81)
        support = _support_at(plant, weight)
        q_settled, qd_settled, tau_settled = plant.joint_state()
        settle_check = {
            "duration_s": float(args.settle_s),
            "control": "PyBullet POSITION_CONTROL, force=URDF effort, positionGain=2.0, velocityGain=0.5",
            "base_com_world": [float(v) for v in bp],
            "pelvis_link_z_m": float(bp[2] - plant.pelvis_offset[2]),
            "base_height_ratio_h0": float((bp[2] - plant.pelvis_offset[2]) / h0),
            "roll_deg": float(rpy[0]),
            "pitch_deg": float(rpy[1]),
            "yaw_deg": float(rpy[2]),
            "max_joint_tracking_error_rad": max_track,
            "max_torque_saturation_joints": max_sat,
            "support": support,
            "no_ground_contact_except_feet": support["nonfoot_contacts"] == 0,
            "foot_aabb_min_z": {
                side: float(p.getAABB(plant.rid, plant.foot_link[side])[0][2])
                for side in ("left", "right")
            },
        }

        loaded_masses = _loaded_link_masses(plant)
        loaded_total_mass = sum(v["mass"] for v in loaded_masses.values())
        urdf_total_mass = model.urdf_mass()
        per_link_diff = {}
        for name, info in loaded_masses.items():
            if name in model.links:
                diff = float(info["mass"] - model.links[name].mass)
                if abs(diff) > 1e-9 or not model.links[name].has_inertial:
                    per_link_diff[name] = {
                        "loaded_mass_kg": info["mass"],
                        "urdf_mass_kg": model.links[name].mass,
                        "difference_kg": diff,
                        "has_urdf_inertial": model.links[name].has_inertial,
                    }
        joint_audit = _joint_audit(plant, model)
        axis_check = _numerical_axis_check(plant, model)
        joint_audit["axis_and_sign_check"] = axis_check
        joint_audit["all_axes_match"] = axis_check["all_axes_and_signs_ok"]
        foot_links = {
            side: {
                "urdf_link": protocol["model"]["foot_links"][side],
                "pybullet_link_index": int(plant.foot_link[side]),
                "urdf_collision_geometries": model.links[protocol["model"]["foot_links"][side]].collisions,
                "ankle_roll_collision_geometries": model.links[
                    f"{side}_ankle_roll_link"
                ].collisions,
            }
            for side in ("left", "right")
        }

        audit = {
            "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "asset_hashes": asset_summary,
            "agent_model": {
                "provider": "deepseek",
                "model": "deepseek-flash",
                "reported_name": "DeepSeek V4.1 Flash 1017",
            },
            "environment": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "pybullet_api": p.getAPIVersion(),
            },
            "urdf": {
                **model.audit_dict(),
                "source_repository": protocol["model"]["source_repository"],
                "upstream_revision": protocol["model"]["upstream_revision"],
                "local_repository_git": _git_revision(Path(protocol["model"]["urdf_root"]).parents[0]),
                "file_sha256": sha256_file(urdf_path),
                "file_sha256_matches_protocol": sha256_file(urdf_path) == protocol["model"]["urdf_sha256"],
            },
            "mass_audit": {
                "urdf_sum_mass_kg": urdf_total_mass,
                "pybullet_loaded_mass_kg": loaded_total_mass,
                "implicit_mass_kg": loaded_total_mass - urdf_total_mass,
                "massless_urdf_links": model.massless_links(),
                "links_with_mass_difference": per_link_diff,
                "loaded_link_masses": loaded_masses,
                "note": "PyBullet assigns default mass=1 kg and identity inertia to links without an inertial element. The nominal model is NOT repaired; all results include this defect.",
            },
            "joint_audit": joint_audit,
            "foot_links": foot_links,
            "neutral_geometry": neutral_geom,
            "base_frame_semantics": load_semantics,
            "initial_pose_sanity": initial_pose,
            "settle_contact_sanity": settle_check,
            "actuator_bounds_status": {
                "verified_against_loaded_joints": bool(
                    joint_audit["all_efforts_match"]
                    and joint_audit["all_velocities_match"]
                    and joint_audit["all_limits_match"]
                    and joint_audit["all_axes_match"]
                ),
                "independent_manufacturer_datasheet": False,
                "status": "URDF-only verification; no independent H2 datasheet was obtained in this session. Nominal simulation commands are clamped to the loaded URDF limits. Hardware feasibility is unresolved and is not claimed.",
                "low_effort_joints": [
                    r["name"] for r in joint_audit["joints"]
                    if r["urdf_effort_nm"] is not None and r["urdf_effort_nm"] < 25.0
                ],
            },
            "model_constants": {
                "h0_pelvis_m": h0,
                "foot_sole_offset_m": foot_sole_offset,
                "loaded_mass_kg": loaded_total_mass,
                "weight_n": loaded_total_mass * 9.81,
                "foot_centers_separation_m": neutral_geom["foot_centers_separation_m"],
                "foot_center_mean_y_m": neutral_geom["foot_center_mean_y_m"],
            },
            "notes": [
                "The URDF is used unmodified for every nominal trial.",
                "getBasePositionAndOrientation returns the base centre of mass; resetBasePositionAndOrientation sets the base centre of mass. loadURDF(basePosition=...) sets the link frame. This distinction was verified numerically and documented so initialization cannot silently shift the pelvis by 1.45 cm.",
                "getLinkState indices 4/5 are the link frame; indices 0/1 are the link centre of mass. Foot drift uses the link-frame origin.",
                "The previous experiment's COM helper added R*local_inertial_offset to the base COM a second time; the v2 audit uses getBasePositionAndOrientation as the base COM directly.",
                "The three fixed sensor links receive implicit mass; this is reported, not repaired.",
                "The foot ground contact link is the ankle_pitch_link mesh; ankle_roll_link has no collision geometry.",
            ],
        }

        write_json_atomic(args.out, audit)

        # Fill measured constants into the provisional protocol (still unfrozen).
        protocol["model"]["h0_pelvis_m"] = float(h0)
        protocol["model"]["loaded_mass_kg"] = float(loaded_total_mass)
        protocol["model"]["weight_n"] = float(loaded_total_mass * 9.81)
        protocol["model"]["foot_sole_offset_m"] = float(foot_sole_offset)
        protocol["model"]["collision_assets_sha256"] = asset_summary["collision_assets_sha256"]
        protocol["model"]["all_assets_sha256"] = asset_summary["all_assets_sha256"]
        protocol["model"]["collision_mesh_count"] = asset_summary["collision_mesh_count"]
        protocol["model"]["all_mesh_count"] = asset_summary["all_mesh_count"]
        save_protocol(protocol, args.protocol)
        print(json.dumps({
            "wrote": str(args.out),
            "h0_pelvis_m": h0,
            "foot_sole_offset_m": foot_sole_offset,
            "loaded_mass_kg": loaded_total_mass,
            "implicit_mass_kg": loaded_total_mass - urdf_total_mass,
            "settle_no_nonfoot": support["nonfoot_contacts"] == 0,
            "settle_roll_pitch_deg": [float(rpy[0]), float(rpy[1])],
            "settle_foot_penetration_m": settle_check["foot_aabb_min_z"],
        }, indent=2))
    finally:
        plant.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
