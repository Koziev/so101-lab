"""Pure geometry, command conversion and evaluation metrics for v17."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from .constants import (
    DPPC_TARGETS, FOOT_RADIUS_M, JOINT_POS_LIMITS, TARGET_POSE_R3_PATH,
    SUCCESS_SPEC_R3_PATH,
)
from .paths import add_source_paths
add_source_paths()
from v15skills.geometry import quat_to_matrix_t, dppc_pitch_from_heights, dppc_domain_violation
from v15skills.obs import dppc_state_features

# v13/v14 frozen DPVC geometry
VREF = 1.0
D_HALF = 0.20
HEAD_X_M = 0.289
HEAD_Y_M = 0.0
HEAD_Z_M = -0.025
REAR_PIVOT_M = -0.20
C15_FOOT_RADIUS_M = 0.022

LO = np.asarray([r[0] for r in JOINT_POS_LIMITS], dtype=np.float64)
HI = np.asarray([r[1] for r in JOINT_POS_LIMITS], dtype=np.float64)


def wrap_angle(x):
    if torch.is_tensor(x):
        return torch.atan2(torch.sin(x), torch.cos(x))
    return math.atan2(math.sin(x), math.cos(x))


def unwrap_step(prev_unwrapped: float, yaw_wrapped: float) -> float:
    return prev_unwrapped + wrap_angle(yaw_wrapped - wrap_angle(prev_unwrapped))


def yaw_from_quat_np(quat_xyzw) -> float:
    q = np.asarray(quat_xyzw, dtype=np.float64)
    x, y, z, w = q
    # projected body forward heading yaw: atan2(R[1,0], R[0,0])
    r10 = 2.0 * (x * y + z * w)
    r00 = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(r10, r00)


def encode_dpvc_from_twist(vx: float, vy: float, wz: float, d: float = D_HALF, vref: float = VREF):
    """DPVC 4-vector [Fx,Fy,Rx,Ry]/Vref from canonical twist (vx,vy,wz)."""
    return [vx / vref, (vy + d * wz) / vref, vx / vref, (vy - d * wz) / vref]


def twist_from_point_velocities(v_front_xy, v_rear_xy, d: float = D_HALF, vref: float = VREF):
    """Invert exact consistent front/rear point velocity pair (task formula)."""
    fx, fy = float(v_front_xy[0]), float(v_front_xy[1])
    rx, ry = float(v_rear_xy[0]), float(v_rear_xy[1])
    if abs(fx - rx) > 1e-9:
        raise ValueError(f"inconsistent DPVC pair: Fx={fx} Rx={rx}")
    vx = fx
    vy = 0.5 * (fy + ry)
    wz = (fy - ry) / (2.0 * d)
    return [vx / vref * vref, vy, wz]


def point_velocities_from_twist(vx: float, vy: float, wz: float, d: float = D_HALF, vref: float = VREF):
    """v_front = v + omega*(z x r_front), r_front=(+d,0); v_rear with r_rear=(-d,0)."""
    return [vx, vy + d * wz], [vx, vy - d * wz]


def twist_for_pivot(point_x_m: float, wz: float, d: float = D_HALF):
    """Rotation about fixed body point p=(point_x,0,0): v = -wz*(z_hat x r_p) = (0,-wz*point_x)."""
    return [0.0, -float(wz) * float(point_x_m), float(wz)]


def pivot_point_world_xy(root_pos_xyz, quat_xyzw, point_local_xyz) -> np.ndarray:
    q = torch.as_tensor(np.asarray(quat_xyzw, dtype=np.float32).reshape(1, 4))
    R = quat_to_matrix_t(q)[0].numpy().astype(np.float64)
    p = np.asarray(root_pos_xyz, dtype=np.float64).reshape(3)
    local = np.asarray(point_local_xyz, dtype=np.float64).reshape(3)
    return (p + R @ local)[:2]


def joint_target_from_raw_action(raw, default=None, scale: float = 0.25):
    if torch.is_tensor(raw):
        d = torch.as_tensor(default, dtype=raw.dtype, device=raw.device) if default is not None else None
        return d + scale * raw
    arr = np.asarray(raw, dtype=np.float64)
    d = np.asarray(default, dtype=np.float64) if default is not None else 0.0
    return d + scale * arr


def raw_action_from_joint_target(target, default, scale: float = 0.25):
    if torch.is_tensor(target):
        return (target - torch.as_tensor(default, dtype=target.dtype, device=target.device)) / scale
    return (np.asarray(target, dtype=np.float64) - np.asarray(default, dtype=np.float64)) / scale


def circular_mean_heading(vectors) -> tuple[float, float]:
    """Circular mean of unit 2-D vectors [(cos,sin),...] -> (atan2 yaw, resultant)."""
    if len(vectors) == 0:
        return float("nan"), 0.0
    arr = np.asarray(vectors, dtype=np.float64)
    ms = float(arr[:, 0].mean())
    mn = float(arr[:, 1].mean())
    return math.atan2(mn, ms), math.hypot(ms, mn)


# ------------------------------------------------------------------ R3 C15 target config
def load_r3_target_cfg() -> dict:
    tp = json.loads(Path(TARGET_POSE_R3_PATH).read_text())
    q_goal = np.asarray(tp["target_joint_configuration_q_star_measured_rad"], dtype=np.float64)
    q_cmd = np.asarray(tp["target_static_servo_command_q_cmd_rad"], dtype=np.float64)
    h_star = float(tp["target_body_height_h_star_m"])
    paw_goal = np.asarray([tp["target_paw_centers_torso_local_m"][n]
                           for n in ("FL_foot", "FR_foot", "RL_foot", "RR_foot")], dtype=np.float64)
    tol = tp.get("target_tolerances", {})
    return {"target_pose": tp, "q_goal": q_goal, "q_cmd": q_cmd, "h_star": h_star,
            "paw_goal": paw_goal, "tolerances": tol,
            "success_spec": json.loads(Path(SUCCESS_SPEC_R3_PATH).read_text())
            if Path(SUCCESS_SPEC_R3_PATH).exists() else {}}


def paw_local_from_state(st: dict) -> torch.Tensor:
    quat = st["root_quat_w"]
    x, y, z, w = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    R = torch.empty((quat.shape[0], 3, 3), device=quat.device, dtype=torch.float32)
    R[:, 0, 0] = 1 - 2 * (y * y + z * z); R[:, 0, 1] = 2 * (x * y - z * w); R[:, 0, 2] = 2 * (x * z + y * w)
    R[:, 1, 0] = 2 * (x * y + z * w); R[:, 1, 1] = 1 - 2 * (x * x + z * z); R[:, 1, 2] = 2 * (y * z - x * w)
    R[:, 2, 0] = 2 * (x * z - y * w); R[:, 2, 1] = 2 * (y * z + x * w); R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    rel = st["foot_pos_w"] - st["root_pos_w"][:, None, :]
    return torch.einsum("nji,nkj->nki", R, rel)


def c15_metrics(st: dict, cfg: dict, prev_target: torch.Tensor | None = None,
                com_xy_local: torch.Tensor | None = None, anchor_xy: torch.Tensor | None = None) -> dict:
    q = st["joint_pos"].float()
    dq = st["joint_vel"].float()
    quat = st["root_quat_w"].float()
    dev = q.device
    q_goal = torch.as_tensor(cfg["q_goal"], dtype=torch.float32, device=dev).reshape(1, 12)
    paw_goal = torch.as_tensor(cfg["paw_goal"], dtype=torch.float32, device=dev).reshape(1, 4, 3)
    qerr = q - q_goal
    q_dev_max = qerr.abs().amax(dim=-1)
    q_rmse = torch.sqrt((qerr ** 2).mean(dim=-1))
    paw = paw_local_from_state(st)
    paw_err = torch.linalg.norm(paw - paw_goal, dim=-1)
    paw_err_max = paw_err.amax(dim=-1)
    h = st["local_pos"][:, 2]
    h_err = (h - float(cfg["h_star"])).abs()
    up = (1.0 - 2.0 * (quat[:, 0].square() + quat[:, 1].square())).clamp(-1.0, 1.0)
    tilt_deg = torch.rad2deg(torch.acos(up))
    lin = torch.linalg.norm(st["root_lin_vel_w"], dim=-1)
    ang = torch.linalg.norm(st["root_ang_vel_b"], dim=-1)
    max_dq = dq.abs().amax(dim=-1)
    foot_bottom_max = (st["foot_pos_w"][..., 2] - C15_FOOT_RADIUS_M).amax(dim=-1)
    td = None
    if prev_target is not None and "applied_target" in st:
        td = (st["applied_target"] - prev_target).abs().amax(dim=-1)
    ok = ((q_dev_max <= 0.15) & (q_rmse <= 0.10) & (paw_err_max <= 0.06) &
          (foot_bottom_max <= 0.03) & (h_err <= 0.03) & (tilt_deg <= 10.0) &
          (lin < 0.10) & (ang < 0.50) & (max_dq <= 0.50))
    if td is not None:
        ok = ok & (td <= 0.24)
    out = {
        "q_dev_max": float(q_dev_max[0].item()), "q_rmse": float(q_rmse[0].item()),
        "paw_err_max": float(paw_err_max[0].item()),
        "paw_err_by_paw": paw_err[0].detach().cpu().numpy().tolist(),
        "h_err": float(h_err[0].item()), "h": float(h[0].item()),
        "tilt_deg": float(tilt_deg[0].item()),
        "lin_speed": float(lin[0].item()), "ang_speed": float(ang[0].item()),
        "max_joint_speed": float(max_dq[0].item()),
        "foot_bottom_max": float(foot_bottom_max[0].item()),
        "target_delta": float(td[0].item()) if td is not None else None,
        "terminal_tick_ok": bool(ok[0].item()),
    }
    if com_xy_local is not None and anchor_xy is not None:
        d = torch.linalg.norm(com_xy_local.float().reshape(1, 2) - anchor_xy.float().reshape(1, 2), dim=-1)
        out["com_displacement_m"] = float(d[0].item())
    return out


# ------------------------------------------------------------------ takeover gate (pure)
def evaluate_takeover_gate(st: dict, gate_cfg: dict, weight_n: float) -> dict:
    dev = st["root_pos_w"].device
    q = st["joint_pos"].float()
    dq = st["joint_vel"].float()
    quat = st["root_quat_w"].float()
    x, y = quat[:, 0], quat[:, 1]
    up = (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0)
    tilt_deg = torch.rad2deg(torch.acos(up))
    lin = torch.linalg.norm(st["root_lin_vel_w"], dim=-1)
    ang = torch.linalg.norm(st["root_ang_vel_b"], dim=-1)
    max_dq = dq.abs().amax(dim=-1)
    h = st["local_pos"][:, 2]
    lo = torch.as_tensor(LO, dtype=torch.float32, device=dev).reshape(1, 12)
    hi = torch.as_tensor(HI, dtype=torch.float32, device=dev).reshape(1, 12)
    jlim_tol = float(gate_cfg.get("joint_limit_numerical_tolerance_rad", 0.001))
    limits_ok = ((q >= lo - jlim_tol) & (q <= hi + jlim_tol)).all(dim=-1)
    # vertical upward contact force on each foot; world +z is up
    if "foot_force_w" not in st:
        measured = torch.zeros(1, dtype=torch.bool, device=dev)
        return {"pass": False, "reason": "missing_foot_force", "measured": False}
    foot_fz = st["foot_force_w"][..., 2].float()
    measured = torch.isfinite(foot_fz).all(dim=-1) & torch.isfinite(q).all(dim=-1) & torch.isfinite(dq).all(dim=-1) \
        & torch.isfinite(quat).all(dim=-1) & torch.isfinite(st["root_lin_vel_w"]).all(dim=-1) \
        & torch.isfinite(st["root_ang_vel_b"]).all(dim=-1)
    if "state_finite" in st:
        measured = measured & st["state_finite"].bool()
    load_thr = max(1.0, 0.05 * float(weight_n))
    loaded = (foot_fz.clamp_min(0.0) >= load_thr)
    n_loaded = int(loaded.sum().item())
    total_fz = float(foot_fz.clamp_min(0.0).sum().item())
    total_frac = total_fz / max(1e-9, float(weight_n))
    max_nonfoot = float(st["body_force_norm"][:, st["_not_foot_ids"]].amax().item()) if st.get("_not_foot_ids") else 0.0
    r2_safe = bool(st.get("safe_tick", torch.tensor([False], device=dev))[0].item())
    checks = {
        "measured": bool(measured[0].item()),
        "tilt_ok": bool(float(tilt_deg[0].item()) < float(gate_cfg["tilt_max_deg"])),
        "lin_ok": bool(float(lin[0].item()) < float(gate_cfg["root_linear_speed_max_mps"])),
        "ang_ok": bool(float(ang[0].item()) < float(gate_cfg["root_angular_speed_max_radps"])),
        "joint_speed_ok": bool(float(max_dq[0].item()) <= float(gate_cfg["max_joint_speed_radps"])),
        "height_ok": bool(float(gate_cfg["root_height_local_min_m"]) <= float(h[0].item()) <= float(gate_cfg["root_height_local_max_m"])),
        "paws_ok": bool(n_loaded >= int(gate_cfg["min_loaded_paws"])),
        "support_fraction_ok": bool(total_frac >= float(gate_cfg["min_total_foot_vertical_force_fraction_of_weight"])),
        "nonfoot_contact_ok": bool(max_nonfoot <= float(gate_cfg["unsafe_nonfoot_body_force_max_n"])),
        "joint_limits_ok": bool(limits_ok[0].item()),
        "r2_safe_ok": r2_safe,
        "finite": bool(st.get("state_finite", torch.tensor([False], device=dev))[0].item()),
    }
    ok = all(checks.values())
    return {
        "pass": bool(ok), "checks": checks,
        "tilt_deg": float(tilt_deg[0].item()),
        "lin_speed": float(lin[0].item()), "ang_speed": float(ang[0].item()),
        "max_joint_speed": float(max_dq[0].item()), "root_height": float(h[0].item()),
        "loaded_paws": n_loaded, "loaded_threshold_n": float(load_thr),
        "foot_vertical_forces_n": foot_fz[0].detach().cpu().numpy().tolist(),
        "total_foot_vertical_fraction": total_frac,
        "max_nonfoot_force_n": max_nonfoot,
    }


# ------------------------------------------------------------------ DPPC pose evaluation
def pose_metrics(st: dict, cmd_hf: float, cmd_hr: float, heading_yaw: float, anchor_xy_world,
                 target_name: str | None = None) -> dict:
    dev = st["root_pos_w"].device
    n = 1
    plane_origin = st["env_origin"]
    plane_normal = torch.tensor([[0.0, 0.0, 1.0]], device=dev, dtype=torch.float32)
    heading_t = torch.tensor([heading_yaw], device=dev, dtype=torch.float32)
    cmd_hf_t = torch.tensor([cmd_hf], device=dev, dtype=torch.float32)
    cmd_hr_t = torch.tensor([cmd_hr], device=dev, dtype=torch.float32)
    anchor_t = torch.as_tensor(anchor_xy_world, device=dev, dtype=torch.float32).reshape(1, 2)
    prev0 = torch.zeros((1, 12), device=dev, dtype=torch.float32)
    feats = dppc_state_features(
        st["root_pos_w"], st["root_quat_w"], st["root_lin_vel_w"], st["root_ang_vel_b"],
        st["joint_pos"], st["joint_vel"], prev0,
        plane_origin, plane_normal, heading_t, cmd_hf_t, cmd_hr_t, anchor_t,
        st["foot_pos_w"], st["foot_contact"])
    speed = float(torch.linalg.norm(st["root_lin_vel_w"]).item())
    drift = float(torch.linalg.norm(feats["drift_t"]).item())
    base_f = float(st["base_contact_force_n"][0].item())
    weight = float(st.get("weight_measured_n", torch.tensor([147.3]))[0].item())
    pitch_cmd_deg = math.degrees(math.asin(max(-1.0, min(1.0, (cmd_hf - cmd_hr) / 0.40))))
    actual_pitch_deg = math.degrees(float(feats["pitch"][0].item()))
    sit_allowed = (pitch_cmd_deg > 22.0) and (actual_pitch_deg > 12.0)
    base_contact_allowed = bool(sit_allowed and base_f < 0.80 * weight)
    # non-foot contacts
    leg_contact = float(st["leg_force"][0].item()) if "leg_force" in st else 0.0
    head_aux_contact = float(st["head_aux_force"][0].item()) if "head_aux_force" in st else 0.0
    nonfoot_max = float(st["body_force_norm"][:, st["_not_foot_ids"]].amax().item()) if st.get("_not_foot_ids") else 0.0
    h_mid = float(0.5 * (float(feats["h_front"][0]) + float(feats["h_rear"][0])))
    up = feats["R_body"][:, :, 2] * plane_normal
    tilt = float(torch.rad2deg(torch.acos(up.sum(-1).clamp(-1, 1)))[0].item())
    out = {
        "target_name": target_name,
        "h_front": float(feats["h_front"][0]), "h_rear": float(feats["h_rear"][0]),
        "h_mid": h_mid, "cmd_h_front": float(cmd_hf), "cmd_h_rear": float(cmd_hr),
        "err_front": float(feats["err_front"][0]), "err_rear": float(feats["err_rear"][0]),
        "pitch_deg": math.degrees(float(feats["pitch"][0])),
        "pitch_cmd_deg": pitch_cmd_deg,
        "pitch_err_deg": math.degrees(float(feats["pitch_err"][0])),
        "roll_err_deg": math.degrees(float(feats["roll_err"][0])),
        "yaw_err_deg": math.degrees(float(feats["yaw_err"][0])),
        "speed_mps": speed, "anchor_drift_m": drift,
        "base_contact_force_n": base_f, "weight_n": weight,
        "base_contact_allowed": base_contact_allowed,
        "leg_contact_force_n": leg_contact, "head_aux_contact_force_n": head_aux_contact,
        "max_nonfoot_contact_force_n": nonfoot_max,
        "tilt_deg": tilt,
        "foot_contact": st["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
        "all_four_paws": bool(st["foot_contact"][0].bool().all().item()),
    }
    # per-tick pose tolerance (v15 source P_HEIGHT/P_ORIENT/P_ROOT_SPEED/P_DRIFT)
    in_tol = (abs(out["err_front"]) <= 0.03 and abs(out["err_rear"]) <= 0.03 and
              abs(out["pitch_err_deg"]) <= 5.0 and abs(out["roll_err_deg"]) <= 5.0 and
              abs(out["yaw_err_deg"]) <= 5.0 and out["speed_mps"] <= 0.05 and
              out["anchor_drift_m"] <= 0.05)
    is_sit = bool(target_name == "SIT" or ((cmd_hf - cmd_hr) / 0.40 > math.sin(math.radians(22.0))))
    if is_sit:
        contact_ok = (head_aux_contact <= 1.0 and leg_contact <= 1.0 and
                      ((base_f <= 1.0) or base_contact_allowed))
    else:
        contact_ok = (base_f <= 1.0 and nonfoot_max <= 1.0 and leg_contact <= 1.0 and head_aux_contact <= 1.0)
    safe_pose = (h_mid > 0.10 and tilt <= 60.0 and abs(out["pitch_deg"]) <= 60.0
                 and float(st["wall_contact_force_n"][0]) <= 1.0
                 and bool(st["state_finite"][0].item()))
    out["in_tol"] = bool(in_tol)
    out["contact_ok"] = bool(contact_ok)
    out["safe_pose"] = bool(safe_pose)
    out["pose_ok"] = bool(in_tol and contact_ok and safe_pose)
    return out
