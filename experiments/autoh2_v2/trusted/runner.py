#!/usr/bin/env python3
"""Fixed-step trial runner: policy -> bounded actuation -> physics -> telemetry.

The controller only receives observation dictionaries.  This module owns the
PyBullet client, the gravity feed-forward helper, the telemetry recorder and
the evaluator hand-off.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pybullet as p

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from .actuation import GravityCompensator, gains_to_array, pd_torque
from .evaluator import evaluate
from .hashes import compute_hashes, sha256_file, verify_frozen, write_json_atomic
from .metrics import (
    TelemetryError,
    TrialData,
    convex_hull_2d,
    polygon_area,
    signed_com_margin,
    weighted_centroid_xy,
)
from .model import (
    ModelVerificationError,
    euler_from_quat,
    quat_to_matrix,
    verify_model_assets,
)
from .plant import H2Plant
from .protocol import (
    HASHES_PATH, LOG_PATH, PROTOCOL_PATH, load_protocol, model_constants, ROOT,
)
from .telemetry import TelemetryWriter
from .video import Camera, VideoWriter
from scripts.state import (
    STATE_PATH,
    authorize_trial,
    budget_exhausted,
    fail_validation_launch,
    is_duplicate_trial_id,
    load_state,
    record_resource_use,
    register_validation_launch,
    save_state,
    verify_approved_manifest,
)


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _hash_obj(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode("utf-8")).hexdigest()


def controller_code_hash(root: Path = ROOT) -> str:
    """Hash the agent-editable controller package (not a trust boundary)."""
    h = hashlib.sha256()
    for path in sorted((root / "controller").glob("*.py")):
        h.update(path.name.encode("utf-8"))
        h.update(path.read_bytes())
    return h.hexdigest()


FORBIDDEN_CONTROLLER_TOKENS = (
    "import pybullet",
    "from pybullet",
    "applyExternalForce",
    "applyExternalTorque",
    "createConstraint",
    "changeDynamics",
    "resetBasePositionAndOrientation",
    "resetBaseVelocity",
    "resetJointState",
    "setGravity",
    "setPhysicsEngineParameter",
)


def controller_static_scan(root: Path = ROOT) -> dict:
    """Static text scan of agent-editable controller sources.

    This is not a runtime sandbox.  It only catches obvious forbidden API use
    in the controller package and is reported as part of the declared trust
    boundary.
    """
    findings = []
    for path in sorted((root / "controller").glob("*.py")):
        text = path.read_text(encoding="utf-8", errors="replace")
        for token in FORBIDDEN_CONTROLLER_TOKENS:
            if token in text:
                findings.append({"file": str(path), "token": token})
    return {
        "ok": not findings,
        "findings": findings,
        "note": "static text scan only; not independent runtime verification",
    }


def _trust_boundary(static_scan: dict) -> dict:
    return {
        "trusted_runner_owns_client": True,
        "controller_isolated": False,
        "runtime_prohibited_api_verified": False,
        "static_scan_ok": bool(static_scan.get("ok", False)),
        "note": (
            "Controller runs in-process and is not OS-isolated. The trusted "
            "runner owns the PyBullet client and statically scans controller "
            "sources, but runtime prohibited-API calls are not independently "
            "verified. Hash equality is not a sandbox."
        ),
    }


def _verify_loaded_foot_meshes(plant: H2Plant, protocol: dict) -> dict:
    out = {}
    for side in ("left", "right"):
        shapes = p.getCollisionShapeData(plant.rid, plant.foot_link[side])
        meshes = []
        for d in shapes:
            filename = d[4].decode() if isinstance(d[4], bytes) else d[4]
            meshes.append(str(filename))
        expected = protocol["model"]["foot_links"][side]
        out[side] = {
            "link": expected,
            "link_index": int(plant.foot_link[side]),
            "collision_shape_count": len(shapes),
            "collision_meshes": meshes,
            "expected_mesh_basename": f"{expected}.stl",
            "matches_expected": bool(
                len(shapes) >= 1
                and any(Path(m).name == f"{expected}.stl" for m in meshes)
            ),
        }
    return out


def _q_array(q_by_name: Dict[str, float], names: Sequence[str]) -> np.ndarray:
    return np.array([float(q_by_name.get(n, 0.0)) for n in names], dtype=float)


def _q_dict(q: np.ndarray, names: Sequence[str]) -> Dict[str, float]:
    return {n: float(v) for n, v in zip(names, q)}


def _contact_points_and_forces(obs: dict) -> tuple:
    pts: List[np.ndarray] = []
    forces: List[float] = []
    for side in ("left", "right"):
        for cp in obs["foot"][side].get("contact_points", []):
            pts.append(np.asarray(cp, dtype=float))
            forces.append(1.0)
    # Contact point normals are not returned individually by the plant; use
    # per-foot force distributed uniformly over that foot's contact points.
    pts2 = []
    forces2 = []
    for side in ("left", "right"):
        foot = obs["foot"][side]
        cps = foot.get("contact_points", [])
        if not cps:
            continue
        per = float(foot["normal_force"]) / max(len(cps), 1)
        for cp in cps:
            pts2.append(np.asarray(cp, dtype=float))
            forces2.append(per)
    return pts2, forces2


def _support_diagnostics(obs: dict, weight: float) -> dict:
    loaded_pts: List[np.ndarray] = []
    all_pts: List[np.ndarray] = []
    all_forces: List[float] = []
    foot_cop = {}
    for side in ("left", "right"):
        foot = obs["foot"][side]
        cps = [np.asarray(c, dtype=float) for c in foot.get("contact_points", [])]
        forces = [float(v) for v in foot.get("contact_forces", [])]
        if len(cps) != len(forces):
            raise RuntimeError(
                f"contact point/force length mismatch for {side}: {len(cps)} != {len(forces)}"
            )
        if cps:
            all_pts.extend(cps)
            all_forces.extend(forces)
            foot_cop[side] = weighted_centroid_xy(cps, forces)
            if foot["normal_force"] > 0.01 * weight:
                loaded_pts.extend(cps)
        else:
            foot_cop[side] = None
    total_force = float(sum(all_forces))
    cop = weighted_centroid_xy(all_pts, all_forces) if all_pts else None
    hull = convex_hull_2d(np.array(loaded_pts)[:, :2]) if loaded_pts else np.zeros((0, 2))
    area = polygon_area(hull)
    valid = len(hull) >= 3 and area > 1e-8
    margin = signed_com_margin(obs["com"][:2], hull) if valid else None
    capture = None
    capture_valid = False
    h = float(obs["com"][2])
    if h > 0.10:
        omega = math.sqrt(9.81 / h)
        capture = obs["com"][:2] + obs["com_vel"][:2] / omega
        capture_valid = True
    return {
        "cop": cop,
        "cop_x": None if cop is None else float(cop[0]),
        "cop_y": None if cop is None else float(cop[1]),
        "foot_cop": foot_cop,
        "support_polygon": hull,
        "support_area": float(area),
        "support_valid": bool(valid),
        "com_margin": margin,
        "capture": capture,
        "capture_valid": bool(capture_valid),
    }


def _points_string(points) -> str:
    if points is None:
        return ""
    arr = np.asarray(points, dtype=float)
    if arr.size == 0:
        return ""
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return ";".join(",".join(f"{float(v):.6g}" for v in row) for row in arr)


def _trial_dir(outdir: Path, trial_id: str) -> Path:
    return outdir / trial_id


def assert_new_trial_dir(tdir: Path) -> None:
    """Reject a trial directory that already contains artifacts."""
    if tdir.exists() and any(tdir.iterdir()):
        raise FileExistsError(f"trial directory already exists and is not empty: {tdir}")


def run_trial(
    stage: str,
    controller_name: str,
    controller_config_path: Path,
    protocol: dict,
    duration: Optional[float] = None,
    settle: Optional[float] = None,
    outdir: Path = ROOT / "artifacts" / "trials",
    trial_id: Optional[str] = None,
    video: bool = True,
    video_views: Sequence[str] = ("front", "side"),
    gui: bool = False,
    allow_unfrozen: bool = False,
    urdf_root: Optional[str] = None,
    urdf_rel: Optional[str] = None,
    seed: int = 0,
    parent_checkpoint: Optional[str] = None,
    hypothesis: str = "",
    notes: str = "",
    trial_mode: Optional[str] = None,
    batch_id: Optional[str] = None,
) -> dict:
    started = time.time()
    stage = stage.upper()
    if stage not in ("M1", "M2", "SMOKE"):
        raise ValueError(f"unsupported stage {stage}")
    trial_mode = (trial_mode or ("smoke" if stage == "SMOKE" else "tuning")).lower()
    if trial_mode not in ("smoke", "tuning", "validation"):
        raise ValueError(f"unsupported trial_mode {trial_mode}")
    if stage == "SMOKE" and trial_mode != "smoke":
        raise ValueError("SMOKE stage requires trial_mode=smoke")
    if stage in ("M1", "M2") and trial_mode == "smoke":
        raise ValueError("M1/M2 require trial_mode=tuning or validation")
    if trial_mode == "validation" and not batch_id:
        raise ValueError("validation trials require --batch-id")

    trial_id = trial_id or f"{stage.lower()}_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}"
    state = load_state()
    if stage in ("M1", "M2"):
        if allow_unfrozen:
            raise PermissionError("M1/M2 cannot use --allow-unfrozen")
        approved_ok, approved_reason = verify_approved_manifest(
            state, HASHES_PATH, PROTOCOL_PATH
        )
        if not approved_ok:
            raise PermissionError(
                "approved manifest integrity check failed: " + approved_reason
            )
        canonical_protocol = load_protocol(PROTOCOL_PATH)
        if json.dumps(protocol, sort_keys=True) != json.dumps(
            canonical_protocol, sort_keys=True
        ):
            raise PermissionError(
                "M1/M2 must use the canonical approved protocol; "
                "an alternative protocol path/content is not authorized"
            )
    ok, reason = authorize_trial(state, stage, trial_mode, batch_id, protocol)
    if not ok:
        raise PermissionError(reason)
    if budget_exhausted(state):
        raise PermissionError("resource budget exhausted; trial launch rejected")
    if is_duplicate_trial_id(state, trial_id):
        raise PermissionError(f"duplicate trial_id {trial_id} already recorded")

    if not allow_unfrozen:
        ok, problems = verify_frozen(protocol, HASHES_PATH)
        if not ok:
            raise RuntimeError("trusted protocol freeze check failed: " + "; ".join(problems))

    # Verify the actual model/assets before creating any trial artifacts.
    model_verification = verify_model_assets(protocol, urdf_root, urdf_rel)
    static_scan = controller_static_scan(ROOT)
    if not static_scan["ok"]:
        raise PermissionError(
            "controller static integrity scan found forbidden API tokens: "
            + json.dumps(static_scan["findings"])
        )

    if trial_mode == "validation":
        launch_ok, launch_reason = register_validation_launch(
            state, stage, batch_id, trial_id
        )
        if not launch_ok:
            raise PermissionError(launch_reason)
        save_state(state)

    with open(controller_config_path, "r", encoding="utf-8") as f:
        controller_cfg = json.load(f)
    cfg_hash_before = sha256_file(controller_config_path)
    code_hash_before = controller_code_hash(ROOT)
    constants = model_constants(protocol)
    d = protocol["definitions"]
    if duration is None:
        duration = float(d["duration_s"][stage])
    if settle is None:
        settle = float(d["settle_s"])
    dt = float(protocol["simulation"]["timestep_s"])
    n_settle = int(round(settle / dt))
    n_meas = int(round(duration / dt))

    tdir = _trial_dir(outdir, trial_id)
    assert_new_trial_dir(tdir)
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "videos").mkdir(exist_ok=True)
    with open(tdir / "controller_config.json", "w", encoding="utf-8") as f:
        json.dump(controller_cfg, f, indent=2)
        f.write("\n")

    plant = H2Plant(
        protocol, urdf_root=urdf_root, urdf_rel=urdf_rel,
        gui=gui, with_ground_markers=video,
    )
    loaded_foot_meshes = _verify_loaded_foot_meshes(plant, protocol)
    if not all(v["matches_expected"] for v in loaded_foot_meshes.values()):
        plant.close()
        raise ModelVerificationError(
            f"loaded foot collision meshes do not match protocol: {loaded_foot_meshes}"
        )
    model_verification["loaded_foot_meshes"] = loaded_foot_meshes
    gc = None
    result = None
    try:
        # Import controller only after the trusted check.  The policy receives
        # a read-only URDF model and plain observation dicts, never the plant.
        from controller.registry import POLICIES

        if controller_name not in POLICIES:
            raise KeyError(f"unknown controller {controller_name}; have {sorted(POLICIES)}")
        policy = POLICIES[controller_name](controller_cfg, plant.model, constants)
        init = policy.initial_state()
        initialization_hash = _hash_obj(
            {
                "controller": controller_name,
                "initial_q": init["q"],
                "base_link_position": init["base_link_position"],
                "base_orientation": init["base_orientation"],
                "foot_targets": init.get("foot_targets"),
                "settle_s": float(settle),
                "duration_s": float(duration),
                "timestep_s": float(dt),
                "procedure": "reset policy initial_state, then settle under finite-effort command; no resets after settle",
            }
        )
        q0 = _q_array(init["q"], plant.mov_name)
        base_link = np.asarray(init["base_link_position"], dtype=float)
        base_orn = np.asarray(init["base_orientation"], dtype=float)
        R0 = quat_to_matrix(base_orn)
        base_com = base_link + R0 @ plant.pelvis_offset
        plant.reset(_q_dict(q0, plant.mov_name), base_com, base_orn)

        kp = gains_to_array(controller_cfg.get("kp", {}), plant.mov_name)
        kd = gains_to_array(controller_cfg.get("kd", {}), plant.mov_name)
        gravity = bool(controller_cfg.get("gravity_compensation", False))
        gc = None
        if gravity:
            gc = GravityCompensator(
                plant.urdf_root, plant.urdf_rel, protocol["simulation"]["gravity"]
            )
        gravity_period = max(1, int(controller_cfg.get("gravity_update_period_steps", 4)))
        tau_ff_cache = np.zeros(len(plant.movable))
        tau_ff_step = -10**9

        # --------------------------------------------------------------
        # Settle phase (documented initialization, not measured)
        # --------------------------------------------------------------
        for k in range(n_settle):
            t_sim = k * dt
            obs = plant.observation(-settle + t_sim, t_sim, "settle", protocol)
            cmd = policy.act(obs)
            q_des_raw = _q_array(cmd["q_des"], plant.mov_name)
            q_des = np.clip(q_des_raw, plant.lower + 5e-4, plant.upper - 5e-4)
            mode = cmd.get("mode", controller_cfg.get("actuation", "position"))
            tau_cmd = None
            if mode == "position":
                plant.apply_position(
                    q_des, float(cmd.get("position_gain", 2.0)),
                    float(cmd.get("velocity_gain", 0.5)),
                )
            else:
                if gc is not None and (k - tau_ff_step) >= gravity_period:
                    tau_ff_cache = gc.compute(_q_dict(obs["q"], plant.mov_name), obs["pelvis_R"])
                    tau_ff_step = k
                tau_ff = tau_ff_cache.copy()
                for name, value in (cmd.get("tau_ff") or {}).items():
                    if name in plant.name_to_idx:
                        tau_ff[plant.name_to_idx[name]] += float(value)
                tau_cmd = pd_torque(obs["q"], obs["qd"], q_des, kp, kd, tau_ff, plant.effort)
                plant.apply_torque(tau_cmd)
            plant.step()
        settle_end = plant.base_state()
        start_obs = plant.observation(0.0, settle, "measure", protocol)

        # --------------------------------------------------------------
        # Measured phase
        # --------------------------------------------------------------
        telemetry = TelemetryWriter(
            tdir / "telemetry.csv.gz", plant.mov_name,
            {
                "trial_id": trial_id,
                "stage": stage,
                "trial_mode": trial_mode,
                "validation_batch_id": batch_id,
                "controller": controller_name,
                "controller_config_sha256": cfg_hash_before,
                "protocol_version": protocol.get("protocol_version"),
                "dt_s": dt,
                "settle_s": settle,
                "duration_s": duration,
                "actuation_mode": controller_cfg.get("actuation", "position"),
                "note": "t_sim is measured interval time; state is pre-step, tau_applied is post-step",
            },
        )
        records: List[dict] = []
        support_polygons: List[np.ndarray] = []
        start_pelvis_xy = start_obs["pelvis_pos"][:2].copy()
        start_foot_xy = {
            side: start_obs["foot"][side]["frame_pos"][:2].copy() for side in ("left", "right")
        }
        video_writers: Dict[str, VideoWriter] = {}
        cameras: Dict[str, Camera] = {}
        if video:
            vcfg = controller_cfg.get("video", {})
            fps = int(vcfg.get("fps", 30))
            width = int(vcfg.get("width", 640))
            height = int(vcfg.get("height", 480))
            render_every = max(1, int(round(1.0 / (fps * dt))))
            for view in video_views:
                cameras[view] = Camera(view, width=width, height=height)
                video_writers[view] = VideoWriter(
                    tdir / "videos" / f"{view}.mp4", width, height, fps
                )
        else:
            fps = 30
            render_every = 1

        for k in range(n_meas):
            t_meas = k * dt
            t_sim = settle + t_meas
            obs = plant.observation(t_meas, t_sim, "measure", protocol)
            diag = _support_diagnostics(obs, float(protocol["model"]["weight_n"]))
            cmd = policy.act(obs)
            q_des_raw = _q_array(cmd["q_des"], plant.mov_name)
            q_des = np.clip(q_des_raw, plant.lower + 5e-4, plant.upper - 5e-4)
            mode = cmd.get("mode", controller_cfg.get("actuation", "position"))
            if mode == "position":
                plant.apply_position(
                    q_des, float(cmd.get("position_gain", 2.0)),
                    float(cmd.get("velocity_gain", 0.5)),
                )
                tau_cmd = None
            else:
                if gc is not None and (k - tau_ff_step) >= gravity_period:
                    tau_ff_cache = gc.compute(_q_dict(obs["q"], plant.mov_name), obs["pelvis_R"])
                    tau_ff_step = k
                tau_ff = tau_ff_cache.copy()
                for name, value in (cmd.get("tau_ff") or {}).items():
                    if name in plant.name_to_idx:
                        tau_ff[plant.name_to_idx[name]] += float(value)
                tau_cmd = pd_torque(obs["q"], obs["qd"], q_des, kp, kd, tau_ff, plant.effort)
                plant.apply_torque(tau_cmd)
            plant.step()
            tau_applied = plant.joint_state()[2]
            if tau_cmd is None:
                tau_cmd = tau_applied.copy()

            # Per-step derived diagnostics from the pre-step state.
            total_force = obs["foot"]["left"]["normal_force"] + obs["foot"]["right"]["normal_force"]
            pelvis_drift = float(np.linalg.norm(obs["pelvis_pos"][:2] - start_pelvis_xy))
            foot_drift = {
                side: float(np.linalg.norm(obs["foot"][side]["frame_pos"][:2] - start_foot_xy[side]))
                for side in ("left", "right")
            }
            pos_over = np.maximum(obs["q"] - plant.upper, plant.lower - obs["q"])
            pos_over = float(np.max(np.maximum(pos_over, 0.0)))
            target_over = np.maximum(q_des_raw - plant.upper, plant.lower - q_des_raw)
            target_over = float(np.max(np.maximum(target_over, 0.0)))
            vel_over = float(np.max(np.maximum(np.abs(obs["qd"]) - plant.vel_limit, 0.0)))
            eff_over = float(
                np.max(
                    np.maximum(
                        np.maximum(np.abs(tau_cmd) - plant.effort, np.abs(tau_applied) - plant.effort),
                        0.0,
                    )
                )
            )
            sat_any = bool(np.any(np.abs(tau_cmd) >= plant.effort - 1e-6))
            h_ratio = float(obs["pelvis_pos"][2] / float(protocol["model"]["h0_pelvis_m"]))
            roll = float(np.degrees(euler_from_quat(obs["base_orn"])[0]))
            pitch = float(np.degrees(euler_from_quat(obs["base_orn"])[1]))
            nonfoot_flag = bool(obs["nonfoot_contacts"] > 0)
            attitude_fall = bool(max(abs(roll), abs(pitch)) > float(d["fall_roll_pitch_deg"]))
            height_fall = bool(h_ratio < float(d["fall_pelvis_fraction_h0"]))
            m1_attitude = bool(max(abs(roll), abs(pitch)) > float(d["m1_roll_pitch_deg"]))
            m1_height = bool(h_ratio < float(d["m1_height_fraction_h0"]))
            m2_attitude = bool(max(abs(roll), abs(pitch)) > float(d["m2_roll_pitch_deg"]))
            m2_height = bool(h_ratio < float(d["m2_height_fraction_h0"]))

            record = {
                "t": t_meas,
                "stage_phase": "measure",
                "controller_phase": cmd.get("phase", ""),
                "pelvis_pos": obs["pelvis_pos"].copy(),
                "pelvis_orn": obs["base_orn"].copy(),
                "base_com_pos": obs["base_com_pos"].copy(),
                "base_lin_vel": obs["base_lin_vel"].copy(),
                "base_ang_vel": obs["base_ang_vel"].copy(),
                "com_pos": obs["com"].copy(),
                "com_vel": obs["com_vel"].copy(),
                "q": obs["q"].copy(),
                "qd": obs["qd"].copy(),
                "q_des": q_des_raw.copy(),
                "tau_cmd": tau_cmd.copy(),
                "tau_applied": tau_applied.copy(),
                "foot": {
                    side: {
                        "frame_pos": obs["foot"][side]["frame_pos"].copy(),
                        "frame_orn": obs["foot"][side]["frame_orn"].copy(),
                        "frame_lin_vel": obs["foot"][side]["frame_lin_vel"].copy(),
                        "aabb_min_z": float(obs["foot"][side]["aabb_min_z"]),
                        "n_contacts": int(obs["foot"][side]["n_contacts"]),
                        "normal_force": float(obs["foot"][side]["normal_force"]),
                    }
                    for side in ("left", "right")
                },
                "nonfoot_contacts": int(obs["nonfoot_contacts"]),
                "nonfoot_links": list(obs["nonfoot_links"]),
                "self_contacts": int(obs["self_contacts"]),
                "support": diag,
                "pelvis_drift": pelvis_drift,
                "foot_drift": foot_drift,
                "flags": {
                    "nonfoot": nonfoot_flag,
                    "attitude_fall": attitude_fall,
                    "height_fall": height_fall,
                    "m1_attitude": m1_attitude,
                    "m1_height": m1_height,
                    "m2_attitude": m2_attitude,
                    "m2_height": m2_height,
                    "effort_saturation_any": sat_any,
                },
                "actuator": {
                    "position_violation_rad": pos_over,
                    "target_violation_rad": target_over,
                    "velocity_violation_rad_s": vel_over,
                    "effort_violation_nm": eff_over,
                },
                "total_normal_force": float(total_force),
            }
            records.append(record)
            support_polygons.append(diag["support_polygon"].copy())

            # Telemetry row (flat, named joints).
            row = {
                "t_sim": t_meas,
                "stage_phase": "measure",
                "controller_phase": cmd.get("phase", ""),
                "pelvis_x": obs["pelvis_pos"][0],
                "pelvis_y": obs["pelvis_pos"][1],
                "pelvis_z": obs["pelvis_pos"][2],
                "pelvis_qx": obs["base_orn"][0],
                "pelvis_qy": obs["base_orn"][1],
                "pelvis_qz": obs["base_orn"][2],
                "pelvis_qw": obs["base_orn"][3],
                "base_com_x": obs["base_com_pos"][0],
                "base_com_y": obs["base_com_pos"][1],
                "base_com_z": obs["base_com_pos"][2],
                "base_vx": obs["base_lin_vel"][0],
                "base_vy": obs["base_lin_vel"][1],
                "base_vz": obs["base_lin_vel"][2],
                "base_wx": obs["base_ang_vel"][0],
                "base_wy": obs["base_ang_vel"][1],
                "base_wz": obs["base_ang_vel"][2],
                "roll_deg": roll,
                "pitch_deg": pitch,
                "yaw_deg": float(np.degrees(euler_from_quat(obs["base_orn"])[2])),
                "com_x": obs["com"][0],
                "com_y": obs["com"][1],
                "com_z": obs["com"][2],
                "com_vx": obs["com_vel"][0],
                "com_vy": obs["com_vel"][1],
                "com_vz": obs["com_vel"][2],
                "cop_x": diag["cop_x"] if diag["cop_x"] is not None else "",
                "cop_y": diag["cop_y"] if diag["cop_y"] is not None else "",
                "com_margin_m": diag["com_margin"] if diag["com_margin"] is not None else "",
                "support_area_m2": diag["support_area"],
                "support_valid": int(diag["support_valid"]),
                "capture_x": diag["capture"][0] if diag["capture"] is not None else "",
                "capture_y": diag["capture"][1] if diag["capture"] is not None else "",
                "capture_valid": int(diag["capture_valid"]),
                "total_normal_force_n": total_force,
                "total_normal_force_frac": total_force / float(protocol["model"]["weight_n"]),
                "nonfoot_contacts": obs["nonfoot_contacts"],
                "nonfoot_links": ";".join(obs["nonfoot_links"]),
                "self_contacts": obs["self_contacts"],
                "support_polygon": _points_string(diag["support_polygon"]),
                "fall_flag": int(nonfoot_flag or attitude_fall or height_fall),
                "nonfoot_flag": int(nonfoot_flag),
                "attitude_fall_flag": int(attitude_fall),
                "height_fall_flag": int(height_fall),
                "m1_attitude_flag": int(m1_attitude),
                "m1_height_flag": int(m1_height),
                "m2_attitude_flag": int(m2_attitude),
                "m2_height_flag": int(m2_height),
                "actuator_position_violation_rad": pos_over,
                "actuator_target_violation_rad": target_over,
                "actuator_velocity_violation_rad_s": vel_over,
                "actuator_effort_violation_nm": eff_over,
                "effort_saturation_any": int(sat_any),
                "left_foot_drift_m": foot_drift["left"],
                "right_foot_drift_m": foot_drift["right"],
                "pelvis_drift_m": pelvis_drift,
                "q": obs["q"],
                "qd": obs["qd"],
                "qdes": q_des_raw,
                "tau_cmd": tau_cmd,
                "tau_applied": tau_applied,
                "lim_lower": plant.lower,
                "lim_upper": plant.upper,
                "lim_effort": plant.effort,
                "lim_velocity": plant.vel_limit,
            }
            for side in ("left", "right"):
                f = obs["foot"][side]
                row[f"{side}_frame_x"] = f["frame_pos"][0]
                row[f"{side}_frame_y"] = f["frame_pos"][1]
                row[f"{side}_frame_z"] = f["frame_pos"][2]
                row[f"{side}_frame_qx"] = f["frame_orn"][0]
                row[f"{side}_frame_qy"] = f["frame_orn"][1]
                row[f"{side}_frame_qz"] = f["frame_orn"][2]
                row[f"{side}_frame_qw"] = f["frame_orn"][3]
                row[f"{side}_aabb_min_z"] = f["aabb_min_z"]
                row[f"{side}_clearance_m"] = f["aabb_min_z"]
                row[f"{side}_n_contacts"] = f["n_contacts"]
                row[f"{side}_normal_force_n"] = f["normal_force"]
                row[f"{side}_loaded"] = int(f["normal_force"] > 0.01 * float(protocol["model"]["weight_n"]))
                cps = [np.asarray(c) for c in f.get("contact_points", [])]
                forces = [float(v) for v in f.get("contact_forces", [])]
                fcop = diag["foot_cop"].get(side)
                if fcop is not None:
                    row[f"{side}_cop_x"] = float(fcop[0])
                    row[f"{side}_cop_y"] = float(fcop[1])
                else:
                    row[f"{side}_cop_x"] = ""
                    row[f"{side}_cop_y"] = ""
                row[f"{side}_contact_points"] = _points_string(cps)
                row[f"{side}_contact_forces"] = ",".join(f"{v:.6g}" for v in forces)
            telemetry.write(row)

            if video and k % render_every == 0:
                target_xy = obs["pelvis_pos"][:2]
                renderer = p.ER_BULLET_HARDWARE_OPENGL if gui else p.ER_TINY_RENDERER
                for view, cam in cameras.items():
                    video_writers[view].add(cam.render(target_xy, renderer=renderer))

        telemetry.close()
        telemetry.write_metadata()
        video_meta = {}
        for view, writer in video_writers.items():
            video_meta[view] = writer.close()

        # --------------------------------------------------------------
        # Evaluate
        # --------------------------------------------------------------
        data = TrialData.from_records(
            trial_id=trial_id,
            stage=stage,
            records=records,
            movable_names=plant.mov_name,
            lower=plant.lower,
            upper=plant.upper,
            effort=plant.effort,
            vel_limit=plant.vel_limit,
            integrity_flags={
                "static_scan_ok": bool(static_scan["ok"]),
                "trust_boundary": _trust_boundary(static_scan),
            },
            metadata={
                "weight_n": float(protocol["model"]["weight_n"]),
                "support_polygons": support_polygons,
                "seed": seed,
                "enforce_telemetry_integrity": True,
                "expected_dt_s": dt,
                "expected_samples": n_meas,
                "dt_tolerance_s": float(d.get("telemetry_dt_tolerance_s", 1e-9)),
                "timestamp_tolerance_s": float(
                    d.get("telemetry_timestamp_tolerance_s", 1e-6)
                ),
            },
        )
        result = evaluate(data, protocol)
        result.update(
            {
                "trial_id": trial_id,
                "stage": stage,
                "trial_mode": trial_mode,
                "validation_batch_id": batch_id,
                "controller": controller_name,
                "controller_config": str(controller_config_path),
                "controller_config_sha256": cfg_hash_before,
                "controller_config_hash_after": sha256_file(controller_config_path),
                "controller_code_sha256": code_hash_before,
                "controller_code_hash_after": controller_code_hash(ROOT),
                "actuation_mode": controller_cfg.get("actuation", "position"),
                "protocol_version": protocol.get("protocol_version"),
                "protocol_frozen": bool(protocol.get("frozen")),
                "protocol_hashes": compute_hashes(protocol),
                "urdf_sha256": protocol["model"]["urdf_sha256"],
                "collision_assets_sha256": protocol["model"].get("collision_assets_sha256"),
                "all_assets_sha256": protocol["model"].get("all_assets_sha256"),
                "model_verification": model_verification,
                "controller_static_scan": static_scan,
                "trust_boundary": _trust_boundary(static_scan),
                "seed": int(seed),
                "parent_checkpoint": parent_checkpoint,
                "hypothesis": hypothesis,
                "notes": notes,
                "settle_s": float(settle),
                "duration_requested_s": float(duration),
                "simulation_timestep_s": float(dt),
                "initialization_hash": initialization_hash,
                "initialization_procedure": (
                    "policy initial_state reset before settle; finite-effort "
                    "command during settle; no resets after settle"
                ),
                "wall_time_s": round(time.time() - started, 3),
                "video": video_meta,
                "telemetry": str(tdir / "telemetry.csv.gz"),
                "trial_dir": str(tdir),
                "settle_end_base_com": [float(v) for v in settle_end["com"]],
                "settle_end_rpy_deg": [
                    float(v) for v in np.degrees(euler_from_quat(settle_end["orn"]))
                ],
                "start_pelvis_z": float(start_obs["pelvis_pos"][2]),
                "start_base_com_z": float(start_obs["base_com_pos"][2]),
            }
        )
        if cfg_hash_before != result["controller_config_hash_after"]:
            result["passed"] = False
            result["status"] = "invalid"
            result["error"] = "controller config changed during trial"
        if code_hash_before != result["controller_code_hash_after"]:
            result["passed"] = False
            result["status"] = "invalid"
            result["error"] = "controller code changed during trial"
        if protocol.get("frozen") and not allow_unfrozen:
            ok, problems = verify_frozen(protocol, HASHES_PATH)
            if not ok:
                result["passed"] = False
                result["status"] = "invalid"
                result["error"] = "trusted hash changed during trial: " + "; ".join(problems)

        # Resource accounting is idempotent by trial_id.  It is recorded for
        # both passing and failing outcomes; the supervisor will not double
        # count if it ingests the same result later.
        state_after = load_state()
        record_resource_use(state_after, result, str(tdir / "result.json"))
        save_state(state_after)
        result["budget_exhausted_after"] = (
            state_after.get("status") == "BUDGET_EXHAUSTED"
        )
        write_json_atomic(tdir / "result.json", result)
    finally:
        plant.close()
        if gc is not None:
            gc.close()
        if result is None:
            # Count an aborted attempt even when no result artifact was written.
            try:
                state_abort = load_state()
                if trial_mode == "validation" and batch_id:
                    fail_validation_launch(
                        state_abort, stage, batch_id, trial_id,
                        "trial aborted before a result was written",
                    )
                record_resource_use(
                    state_abort,
                    {
                        "trial_id": trial_id,
                        "stage": stage,
                        "trial_mode": trial_mode,
                        "status": "invalid",
                        "passed": False,
                        "criteria": {},
                        "wall_time_s": round(time.time() - started, 3),
                    },
                    None,
                )
                save_state(state_abort)
            except Exception:
                pass

    if result is None:
        raise RuntimeError("trial ended without a result")
    log_record = {
        "time_utc": _now_iso(),
        "trial_id": result["trial_id"],
        "stage": result["stage"],
        "trial_mode": result.get("trial_mode"),
        "validation_batch_id": result.get("validation_batch_id"),
        "controller": result["controller"],
        "passed": result["passed"],
        "status": result.get("status"),
        "first_failure": result.get("first_failure"),
        "duration_s": result.get("diagnostics", {}).get("duration_s"),
        "config_sha256": result.get("controller_config_sha256"),
        "controller_code_sha256": result.get("controller_code_sha256"),
        "actuation_mode": result.get("actuation_mode"),
        "protocol_version": result.get("protocol_version"),
        "wall_time_s": result.get("wall_time_s"),
        "hypothesis": hypothesis,
        "parent_checkpoint": parent_checkpoint,
        "notes": notes,
        "result": str(tdir / "result.json"),
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_record, sort_keys=True) + "\n")
    return result
