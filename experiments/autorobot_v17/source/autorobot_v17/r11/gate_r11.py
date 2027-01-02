"""Revised functional stabilization readiness gate STABILIZE_READY_R1_1."""
from __future__ import annotations

import math

import torch

from ..paths import add_source_paths
add_source_paths()
from ..metrics import evaluate_takeover_gate


class ReadinessDwell:
    """Continuous causal dwell counter for STABILIZE_READY_R1_1."""
    def __init__(self, window_observations: int = 101):
        self.window = int(window_observations)
        self.dwell = 0
        self.max_dwell = 0
        self.ready_event = False
        self.ready_tick = None

    def reset(self):
        self.dwell = 0
        self.max_dwell = 0
        self.ready_event = False
        self.ready_tick = None

    def update(self, tick: int, gate_pass: bool) -> bool:
        if gate_pass:
            self.dwell += 1
            self.max_dwell = max(self.max_dwell, self.dwell)
        else:
            self.dwell = 0
        if (not self.ready_event) and self.dwell >= self.window:
            self.ready_event = True
            self.ready_tick = int(tick)
        return self.ready_event


def evaluate_stabilize_ready_r11(st: dict, cfg: dict, weight_n: float,
                                 root_xy_drift_2s_m: float | None,
                                 phase_r2_ok: bool,
                                 body_names: list[str] | None = None,
                                 extra_flags_zero: bool = True) -> dict:
    dev = st["root_pos_w"].device if "root_pos_w" in st else torch.device("cpu")
    required_ok = all(k in st for k in (
        "joint_pos", "joint_vel", "root_quat_w", "root_pos_w", "root_lin_vel_w",
        "root_ang_vel_b", "foot_force_w", "body_force_norm", "local_pos",
        "foot_surface_clearance", "state_finite", "_not_foot_ids"))
    if not required_ok:
        return {"pass": False, "checks": {"measured": False}, "theoretical": "missing_measurement"}
    q = st["joint_pos"].float()
    dq = st["joint_vel"].float()
    quat = st["root_quat_w"].float()
    x, y = quat[:, 0], quat[:, 1]
    up = (1.0 - 2.0 * (x * x + y * y)).clamp(-1.0, 1.0)
    tilt_deg = torch.rad2deg(torch.acos(up))
    lin = torch.linalg.norm(st["root_lin_vel_w"].float(), dim=-1)
    ang = torch.linalg.norm(st["root_ang_vel_b"].float(), dim=-1)
    max_dq = dq.abs().amax(dim=-1)
    foot_fz = st["foot_force_w"][..., 2].float()
    foot_fz_up = foot_fz.clamp_min(0.0)
    load_thr = max(float(cfg.get("min_per_paw_load_n", 1.0)),
                   float(cfg.get("per_paw_load_fraction_of_weight", 0.05)) * float(weight_n))
    foot_contact = st.get("foot_contact", torch.zeros_like(foot_fz_up)).bool()
    loaded = (foot_fz_up >= load_thr) & foot_contact
    n_loaded = int(loaded.sum().item())
    total_fz = float(foot_fz_up.sum().item())
    total_frac = total_fz / max(1e-9, float(weight_n))
    bfn = st["body_force_norm"].float()
    nf_ids = list(st["_not_foot_ids"])
    if nf_ids:
        nf_norm = bfn[:, nf_ids]
        max_nf = float(nf_norm.amax().item())
        total_nf = float(nf_norm.sum().item())
        top_idx = int(nf_norm.argmax(dim=-1)[0].item())
        top_body_id = nf_ids[top_idx]
        top_name = body_names[top_body_id] if body_names and top_body_id < len(body_names) else str(top_body_id)
        nonfoot_contacts = []
        for j, bid in enumerate(nf_ids):
            fv = float(nf_norm[0, j].item())
            if fv > 0.0:
                nonfoot_contacts.append({
                    "body_id": int(bid),
                    "body_name": body_names[bid] if body_names and bid < len(body_names) else str(bid),
                    "force_norm_n": fv,
                    "vertical_z_n": float(st["body_forces"][0, bid, 2].item()) if "body_forces" in st else None,
                })
        nonfoot_contacts.sort(key=lambda d: -d["force_norm_n"])
    else:
        max_nf = total_nf = 0.0
        top_name = None
        nonfoot_contacts = []
    clearance = st["foot_surface_clearance"].float()
    min_clr = float(clearance.min().item())
    root_h = float(st["local_pos"][0, 2].item())
    drift = root_xy_drift_2s_m
    drift_ok = bool(drift is not None and math.isfinite(float(drift))
                    and float(drift) <= float(cfg.get("max_root_xy_drift_2s_m", 0.05)))
    measured_fin = bool(st["state_finite"][0].item()
                        and torch.isfinite(foot_fz).all().item()
                        and torch.isfinite(q).all().item()
                        and torch.isfinite(dq).all().item()
                        and torch.isfinite(quat).all().item()
                        and torch.isfinite(st["root_lin_vel_w"]).all().item()
                        and torch.isfinite(st["root_ang_vel_b"]).all().item()
                        and math.isfinite(min_clr))
    safe_tick = bool(st.get("safe_tick", torch.tensor([False], device=dev))[0].item())
    admissible = bool(st.get("admissible_latch", torch.tensor([False], device=dev))[0].item())
    flags_zero = bool(st.get("flags_zero", torch.tensor([False], device=dev))[0].item()) and bool(extra_flags_zero)
    checks = {
        "measured": measured_fin,
        "tilt_ok": bool(float(tilt_deg[0].item()) < float(cfg.get("tilt_max_deg", 20.0))),
        "all_four_paws_loaded": bool(n_loaded == 4 and (not cfg.get("require_all_four_paws_loaded", True) or n_loaded >= 4)),
        "total_foot_support_ok": bool(total_frac >= float(cfg.get("min_total_foot_vertical_fraction_of_weight", 0.80))),
        "lin_speed_ok": bool(float(lin[0].item()) < float(cfg.get("root_linear_speed_max_mps", 0.10))),
        "ang_speed_ok": bool(float(ang[0].item()) < float(cfg.get("root_angular_speed_max_radps", 0.50))),
        "joint_speed_ok": bool(float(max_dq[0].item()) <= float(cfg.get("max_joint_speed_radps", 0.50))),
        "drift_2s_ok": drift_ok,
        "nonfoot_total_ok": bool(total_nf <= float(cfg.get("max_nonfoot_total_force_fraction_of_weight", 0.25)) * float(weight_n)),
        "nonfoot_single_ok": bool(max_nf <= float(cfg.get("max_nonfoot_single_body_force_fraction_of_weight", 0.25)) * float(weight_n)),
        "penetration_ok": bool(min_clr >= float(cfg.get("min_foot_surface_clearance_m", -0.015))),
        "r2_tick_safe": bool(safe_tick and admissible and flags_zero),
        "phase_r2_ok": bool(phase_r2_ok),
    }
    ok = all(checks.values())
    return {
        "pass": bool(ok),
        "checks": checks,
        "tilt_deg": float(tilt_deg[0].item()),
        "lin_speed": float(lin[0].item()),
        "ang_speed": float(ang[0].item()),
        "max_joint_speed": float(max_dq[0].item()),
        "root_height_m": root_h,
        "root_xy_drift_2s_m": None if drift is None else float(drift),
        "foot_vertical_forces_n": foot_fz_up[0].detach().cpu().numpy().tolist(),
        "per_paw_threshold_n": float(load_thr),
        "loaded_paws": n_loaded,
        "loaded_mask": loaded[0].detach().cpu().numpy().astype(bool).tolist(),
        "total_foot_vertical_n": total_fz,
        "total_foot_vertical_fraction": total_frac,
        "weight_n": float(weight_n),
        "max_nonfoot_body_force_n": max_nf,
        "total_nonfoot_force_n": total_nf,
        "max_nonfoot_body_name": top_name,
        "nonfoot_contacts": nonfoot_contacts,
        "nonfoot_total_fraction": total_nf / max(1e-9, float(weight_n)),
        "min_foot_surface_clearance_m": min_clr,
        "r2_safe_tick": safe_tick,
        "r2_admissible_latch": admissible,
        "r2_flags_zero": flags_zero,
        "phase_r2_ok": bool(phase_r2_ok),
        "finite": measured_fin,
    }


def evaluate_old_r1_gate_counterfactual(st: dict, old_cfg: dict, weight_n: float) -> dict:
    """Same measured state evaluated with obsolete R1 gate; diagnostic only."""
    try:
        return evaluate_takeover_gate(st, old_cfg, weight_n)
    except Exception as e:
        return {"pass": False, "error": repr(e), "checks": {}}
