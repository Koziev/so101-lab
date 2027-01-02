"""Round 1.2 reactive scheduler and compact continuous demonstration.

Extends the verified R1.1 EpisodeRunnerR11 (and therefore reuses R1/R1.1
adapters, probes, clone-anchor fix, camera/trace infrastructure) with:
  - main source-compatible v15 P4 pose->walk guard (25 ticks / 8 s, no 4-paw)
  - compact 2.0 s (100-tick) CW/CCW timed arcs with slew-aware measurement
  - debounced recoverable-fall detection, bounded WAIT settle, current-state
    reclassification, bounded automatic recovery/stabilize/stand/P4/resume
  - immutable incident log, phase-local recovery latch, retry cap (2 re-entries)
  - explicit outcome classes and task-pointer resumption.
"""
from __future__ import annotations

import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..paths import add_source_paths
add_source_paths()
from ..constants import (
    ACTION_SCALE_RAD, CONTROL_DT, DPPC_TARGETS, MAX_EPISODE_TICKS,
    DETECTOR_CONFIG_PATH, DETECTOR_R3_PATH,
)
from ..metrics import (
    c15_metrics, load_r3_target_cfg, pose_metrics, yaw_from_quat_np, wrap_angle,
    twist_for_pivot, HEAD_X_M, HEAD_Y_M, HEAD_Z_M, REAR_PIVOT_M,
)
from ..scheduler import EpisodeRunner, TraceBuffer, make_v15_state, SKILL_CODE, SUBPHASE_CODE
from ..r11.scheduler_r11 import EpisodeRunnerR11, TraceBufferR11, torso_heights_r11
from ..r11.gate_r11 import (
    ReadinessDwell, evaluate_stabilize_ready_r11, evaluate_old_r1_gate_counterfactual,
)
from ..util import read_json, sha256_file, utc_now
from .logic_r12 import (
    ARC_CFG, FALL_DETECTOR_CFG, P4_GUARD_CFG, OLD_R1_FOUR_PAW_CFG, RETRY_CFG, WAIT_CFG,
    OUTCOME_SUCCESS, OUTCOME_BENIGN_TIMEOUT, OUTCOME_RECOVERABLE_FALL,
    OUTCOME_TERMINAL_UNSAFE, OUTCOME_NUMERICAL_INFRA, OUTCOME_RETRY_EXHAUSTED,
    FallDetectorR12, DwellCounter, WaitObserverR12, RetryBudget,
    p4_gate_tick, old_r1_four_paw_ready_tick, p4_timeout_ticks, evaluate_timed_arc,
    expected_arc_yaw_rad, expected_arc_path_len_m, classify_orientation, resume_decision,
)
from .protocol_r12 import R1_PROTOCOL_EXPECTED_SHA, R11_PROTOCOL_EXPECTED_SHA

# Extend in-process trace code maps (does not write R1 scheduler source).
SKILL_CODE.update({"WAIT": 7})
SUBPHASE_CODE.update({"WAIT_FOR_ADMISSIBLE_RECOVERY_START": 6, "FALL_DETECTED": 7,
                      "RESUME": 8})

GLOBAL_SIM_CAP_TICKS_R12 = int(round(float(RETRY_CFG["global_sim_cap_s"]) / CONTROL_DT))


class TraceBufferR12(TraceBufferR11):
    SCALARS = TraceBufferR11.SCALARS + [
        "r12_incident_count", "r12_fall_candidate", "r12_fall_streak",
        "r12_retry_entries", "r12_phase_latch", "r12_p4_guard_pass",
        "r12_p4_dwell", "r12_old_r1_gate_pass", "r12_old_r1_dwell",
        "r12_wait_ticks", "r12_arc_active_ticks", "r12_arc_signed_yaw",
        "r12_arc_forward_m", "r12_arc_fit_radius",
    ]


def _fit_circle_points(points: list) -> dict:
    """Kasa algebraic circle fit in local xy; returns center/radius/RMS."""
    arr = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if arr.shape[0] < 4:
        return {"fit_radius_m": float("nan"), "fit_rms_residual_m": float("nan"),
                "fit_center_xy": None, "n_points": int(arr.shape[0])}
    x = arr[:, 0]; y = arr[:, 1]
    A = np.column_stack([2.0 * x, 2.0 * y, np.ones_like(x)])
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = c + cx * cx + cy * cy
        if not math.isfinite(r2) or r2 <= 0.0:
            raise ValueError("nonpositive r2")
        r = math.sqrt(r2)
        resid = np.sqrt((x - cx) ** 2 + (y - cy) ** 2) - r
        rms = float(np.sqrt(np.mean(resid ** 2)))
        return {"fit_radius_m": float(r), "fit_rms_residual_m": rms,
                "fit_center_xy": [cx, cy], "n_points": int(arr.shape[0])}
    except Exception:
        return {"fit_radius_m": float("nan"), "fit_rms_residual_m": float("nan"),
                "fit_center_xy": None, "n_points": int(arr.shape[0])}


class EpisodeRunnerR12(EpisodeRunnerR11):
    def __init__(self, session, prot: dict, adapters: dict, render: bool = False,
                 video_capture=None, heartbeat=None, wall_deadline_monotonic=None):
        super().__init__(session, prot, adapters, render=render, video_capture=video_capture,
                         heartbeat=heartbeat, wall_deadline_monotonic=wall_deadline_monotonic)
        # Replace R11 trace with R12 trace (no ticks written yet).
        self.trace = TraceBufferR12(session.device, MAX_EPISODE_TICKS + 5)
        # R1.2 orchestration state
        self.fall_cfg = copy.deepcopy(prot.get("reactive_scheduler", {}).get("fall_detector", FALL_DETECTOR_CFG))
        self.retry_cfg = copy.deepcopy(prot.get("reactive_scheduler", {}).get("retry_budget", RETRY_CFG))
        self.wait_cfg = copy.deepcopy(prot.get("reactive_scheduler", {}).get("wait_for_admissible_recovery_start", WAIT_CFG))
        self.p4_cfg = copy.deepcopy(prot.get("pose_to_walk_main", {}).get("effective_values", P4_GUARD_CFG))
        self.old_r1_cfg = copy.deepcopy(prot.get("pose_to_walk_main", {}).get("old_r1_four_paw_gate_counterfactual", OLD_R1_FOUR_PAW_CFG))
        self.arc_cfg = copy.deepcopy(prot["walk"].get("arc_criteria", ARC_CFG))
        self.retry_budget = RetryBudget(0, int(self.retry_cfg.get("max_retriggered_recovery_cycles", 2)))
        self.fall_detector = FallDetectorR12(self.fall_cfg)
        self.incidents: list[dict] = []
        self.incident_followups: list[dict] = []
        self.incident_counter = 0
        self.phase_ctx = {"latch": False, "entry_index": 0}
        self.fatal_ever: list[str] = []
        self.recovery_entries: list[dict] = []
        self.resume_log: list[dict] = []
        self.failure_list: list[dict] = []
        self._keep_active = False
        self._walk_entered = False
        self._wait_ticks_total = 0
        self._arc_trace_vals = {}
        self._p4_trace_vals = {}
        self._fall_trace_vals = {}
        self.r12_summary = {}
        self.strict_ok = True
        self.stand_retry_count = 0

    # ------------------------------------------------------------ helpers
    def event(self, event_kind: str, **kwargs):
        if "kind" in kwargs:
            kwargs["segment_kind"] = kwargs.pop("kind")
        return super().event(event_kind, **kwargs)

    def _check_global_cap(self) -> bool:
        return self.s.tick >= GLOBAL_SIM_CAP_TICKS_R12

    def _fall_signals(self, st: dict) -> dict:
        weight = float(st["weight_measured_n"][0].item())
        thr = max(1.0, 0.05 * weight)
        fz = st["foot_force_w"][..., 2].reshape(-1, 4).clamp_min(0.0)
        contact = st["foot_contact"].reshape(-1, 4).bool()
        loaded_mask = (fz >= thr) & contact
        loaded = int(loaded_mask[0].sum().item())
        contact_count = int(contact[0].sum().item())
        total_fz = float(fz.sum().item())
        support_frac = total_fz / max(1e-9, weight)
        q = st["root_quat_w"][0]
        x, y = float(q[0]), float(q[1])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))
        lin = float(torch.linalg.norm(st["root_lin_vel_w"]).item())
        ang = float(torch.linalg.norm(st["root_ang_vel_b"]).item())
        return {
            "tilt_deg": tilt,
            "root_height_m": float(st["local_pos"][0, 2].item()),
            "loaded_paws": loaded,
            "contact_count": contact_count,
            "loaded_mask": loaded_mask[0].detach().cpu().numpy().astype(bool).tolist(),
            "foot_contact": contact[0].detach().cpu().numpy().astype(bool).tolist(),
            "total_foot_vertical_fraction": support_frac,
            "total_foot_vertical_n": total_fz,
            "base_contact_force_n": float(st["base_contact_force_n"][0].item()),
            "lin_speed_mps": lin,
            "ang_speed_radps": ang,
            "foot_vertical_forces_n": fz[0].detach().cpu().numpy().tolist(),
            "weight_n": weight,
            "per_paw_load_threshold_n": thr,
        }

    def _fatal_names_from_sf(self, sf: dict) -> list[str]:
        names = []
        for k in ("nonfinite", "severe_base_head", "severe_leg", "severe_impact",
                  "out_of_arena_low_z", "out_of_arena_high_z", "wall_or_fence_contact",
                  "torque_sat_fraction"):
            if bool(sf.get(k, False)):
                names.append(k)
        return names

    def _record_fatal(self, names: list[str]):
        for n in names:
            if n not in self.fatal_ever:
                self.fatal_ever.append(n)

    def _fatal_names_flags_out(self, st: dict) -> list[str]:
        fo = st.get("flags_out", {})
        flags = fo.get("flags", {})
        names = []
        for k in ("finite", "severe_base_head", "severe_leg", "severe_impact", "joint_limit",
                  "out_of_arena_low_z", "out_of_arena_high_z", "torque_sat_fraction"):
            try:
                v = bool(flags[k][0].item())
            except Exception:
                v = False
            if v:
                names.append(k)
        try:
            if float(st["wall_contact_force_n"][0].item()) > 1.0:
                names.append("wall_or_fence_contact")
        except Exception:
            pass
        return names

    def _phase_safe_now(self, st: dict) -> bool:
        fo = st.get("flags_out", {})
        flags = fo.get("flags", {})
        def fl(k):
            try:
                return bool(flags[k][0].item())
            except Exception:
                return False
        finite = bool(st["state_finite"][0].item())
        wall_ok = float(st["wall_contact_force_n"][0].item()) <= 1.0
        safe = bool(finite and not fl("severe_base_head") and not fl("severe_leg")
                    and not fl("severe_impact") and not fl("joint_limit")
                    and not fl("out_of_arena_low_z") and not fl("out_of_arena_high_z")
                    and wall_ok)
        return safe

    def _augment_pose_metrics(self, pm: dict, sig: dict) -> dict:
        out = dict(pm)
        out["loaded_paws"] = int(sig["loaded_paws"])
        out["contact_count"] = int(sig["contact_count"])
        out["loaded_mask"] = sig["loaded_mask"]
        out["total_foot_vertical_fraction"] = float(sig["total_foot_vertical_fraction"])
        out["total_foot_vertical_n"] = float(sig["total_foot_vertical_n"])
        out["foot_vertical_forces_n"] = sig["foot_vertical_forces_n"]
        out["weight_n_measured"] = float(sig["weight_n"])
        out["base_contact_force_n"] = float(sig["base_contact_force_n"])
        out["foot_contact"] = sig["foot_contact"]
        out["all_four_paws"] = bool(sum(bool(x) for x in sig["foot_contact"]) == 4)
        return out

    def _observe_fall_tick(self, st: dict, phase: str, intentional_pose: bool = False):
        sig = self._fall_signals(st)
        sf = self.base_safety_flags(st)
        fatal_names = self._fatal_names_from_sf(sf)
        if fatal_names:
            self._record_fatal(fatal_names)
        res = self.fall_detector.observe(self.s.tick, sig["tilt_deg"], sig["root_height_m"],
                                         sig["loaded_paws"], sig["total_foot_vertical_fraction"],
                                         sig["base_contact_force_n"], sig["lin_speed_mps"],
                                         bool(fatal_names), phase,
                                         intentional_pose=intentional_pose,
                                         measured=bool(st["state_finite"][0].item()))
        self._fall_trace_vals = {
            "r12_fall_candidate": float(res.get("candidate", False)),
            "r12_fall_streak": float(res.get("streak", 0)),
        }
        return res, sf, sig, fatal_names

    def _base_trace_vals_r12(self) -> dict:
        return {
            "r12_incident_count": float(len(self.incidents)),
            "r12_fall_candidate": float(self._fall_trace_vals.get("r12_fall_candidate", 0.0)),
            "r12_fall_streak": float(self._fall_trace_vals.get("r12_fall_streak", 0.0)),
            "r12_retry_entries": float(self.retry_budget.entries),
            "r12_phase_latch": float(bool(self.phase_ctx.get("latch", False))),
            "r12_p4_guard_pass": float(self._p4_trace_vals.get("p4_pass", 0.0)),
            "r12_p4_dwell": float(self._p4_trace_vals.get("p4_dwell", 0.0)),
            "r12_old_r1_gate_pass": float(self._p4_trace_vals.get("old_pass", 0.0)),
            "r12_old_r1_dwell": float(self._p4_trace_vals.get("old_dwell", 0.0)),
            "r12_wait_ticks": float(self._wait_ticks_total),
            "r12_arc_active_ticks": float(self._arc_trace_vals.get("arc_active_ticks", 0.0)),
            "r12_arc_signed_yaw": float(self._arc_trace_vals.get("arc_signed_yaw", 0.0)),
            "r12_arc_forward_m": float(self._arc_trace_vals.get("arc_forward_m", 0.0)),
            "r12_arc_fit_radius": float(self._arc_trace_vals.get("arc_fit_radius", 0.0)),
        }

    def _trace_r12(self, st: dict, values: dict | None = None, vectors: dict | None = None):
        v = dict(values or {})
        v.update(self._base_trace_vals_r12())
        return self.trace_tick(st, values=v, vectors=vectors)

    def _with_phase_latch(self, st: dict) -> dict:
        out = dict(st)
        out["admissible_latch_session_original"] = st.get("admissible_latch")
        out["admissible_latch"] = torch.tensor([bool(self.phase_ctx.get("latch", False))],
                                               dtype=torch.bool, device=self.s.device)
        return out

    # ------------------------------------------------------------ current classification / wait
    def _current_classification(self, st: dict) -> dict:
        safe_now = self._phase_safe_now(st) and not self.fatal_ever
        cls = self.s.classify_and_validate_start(st, safe_now)
        cls = dict(cls)
        cls["phase_safe_now"] = bool(safe_now)
        cls["fatal_ever"] = list(self.fatal_ever)
        return cls

    def _wait_for_admissible_recovery_start(self, st: dict, incident_id: str):
        """Bounded 3 s WAIT using hold-last-applied-target clipped to hardware limits."""
        self.skill = "WAIT"
        self.subphase = "WAIT_FOR_ADMISSIBLE_RECOVERY_START"
        self.segment_label = f"wait_after_fall_{incident_id}"
        max_ticks = int(self.wait_cfg.get("max_wait_ticks", 150))
        obs = WaitObserverR12(max_wait_ticks=max_ticks)
        # Hold the actual applied physical target at detection, clipped inside limits (no new motion/scripted pose).
        margin = 0.02
        lo = self.s.lo + margin
        hi = self.s.hi - margin
        hold_target = torch.maximum(lo, torch.minimum(hi, st["applied_target"].detach().clone()))
        start_tick = self.s.tick
        self.event("wait_for_admissible_recovery_start_entered", incident_id=incident_id,
                   hold_target=hold_target[0].detach().cpu().numpy().tolist(),
                   hold_policy="clip(hold_last_applied_target, hardware_limits+margin); no stand-up/roll targets",
                   max_wait_s=float(self.wait_cfg.get("max_wait_s", 3.0)))
        st_cur = st
        while True:
            if self.check_episode_deadline() or self._check_global_cap():
                return OUTCOME_BENIGN_TIMEOUT, st_cur, {
                    "cause": "episode_or_global_cap_during_wait", "incident_id": incident_id,
                    "wait_ticks": obs.ticks}
            st_new = self.s.step(hold_target)
            if float(st_new["abi_max_abs_err"]) > 1e-5:
                return OUTCOME_NUMERICAL_INFRA, st_new, {
                    "cause": "abi_mismatch_during_wait", "error": float(st_new["abi_max_abs_err"]),
                    "incident_id": incident_id}
            self._wait_ticks_total += 1
            self.trace_tick(st_new, values={
                "gate_accept": 0.0, "r12_wait_ticks": float(self._wait_ticks_total),
                "seg_metric_a": float(obs.ticks * CONTROL_DT),
            }, vectors={"requested_target": hold_target,
                        "actor_action": torch.zeros((1, 12), device=self.s.device)})
            fatal_names = self._fatal_names_flags_out(st_new)
            if fatal_names:
                self._record_fatal(fatal_names)
                self.event("wait_fatal_abort", incident_id=incident_id, fatal_flags=fatal_names,
                           wait_ticks=obs.ticks)
                self.segments.append({
                    "skill": "WAIT", "segment": self.segment_label, "success": False,
                    "failure_cause": "terminal_fault_during_wait",
                    "duration_s": obs.ticks * CONTROL_DT, "fatal_flags": fatal_names,
                    "incident_id": incident_id,
                })
                return OUTCOME_TERMINAL_UNSAFE, st_new, {
                    "cause": "terminal_fault_during_wait", "fatal_flags": fatal_names,
                    "incident_id": incident_id, "wait_ticks": obs.ticks}
            # classification inputs from actual current physics
            q = st_new["root_quat_w"][0]
            x, y, z, w = [float(v) for v in q.detach().cpu().tolist()]
            up = 1.0 - 2.0 * (x * x + y * y)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
            side_dot = 2.0 * (y * z + w * x)
            nonfoot = float(st_new["nonfoot_force"][0].item())
            back_support = float(st_new["back_support_force"][0].item())
            lin = float(torch.linalg.norm(st_new["root_lin_vel_w"]).item())
            ang = float(torch.linalg.norm(st_new["root_ang_vel_b"]).item())
            maxjv = float(st_new["joint_vel"].abs().amax().item())
            safe_now = self._phase_safe_now(st_new)
            wr = obs.observe(tilt, side_dot, nonfoot, back_support, lin, ang, maxjv, safe_now, fatal_safety=False)
            st_cur = st_new
            if wr["status"] == "valid":
                cls = dict(wr["classification"])
                cls["wait_ticks"] = obs.ticks
                cls["wait_duration_s"] = obs.ticks * CONTROL_DT
                cls["start_tick"] = start_tick
                self.event("wait_admissible_recovery_start_reached", incident_id=incident_id,
                           classification=cls, wait_ticks=obs.ticks,
                           wait_duration_s=obs.ticks * CONTROL_DT)
                return OUTCOME_SUCCESS, st_new, {
                    "incident_id": incident_id, "classification": cls,
                    "wait_ticks": obs.ticks, "wait_duration_s": obs.ticks * CONTROL_DT,
                    "hold_target": hold_target[0].detach().cpu().numpy().tolist(),
                    "wait_history_len": len(obs.history)}
            if wr["status"] == "timeout":
                self.event("wait_unsupported_recovery_start_abort", incident_id=incident_id,
                           wait_ticks=obs.ticks, last_classification=wr["classification"])
                self.segments.append({
                    "skill": "WAIT", "segment": self.segment_label, "success": False,
                    "failure_cause": "unsupported_recovery_start_after_bounded_wait",
                    "duration_s": obs.ticks * CONTROL_DT, "incident_id": incident_id,
                    "last_classification": wr["classification"],
                })
                return OUTCOME_BENIGN_TIMEOUT, st_new, {
                    "cause": "unsupported_recovery_start_after_bounded_wait",
                    "incident_id": incident_id, "wait_ticks": obs.ticks,
                    "last_classification": wr["classification"]}

    # ------------------------------------------------------------ recovery (phase-local latch)
    def run_recover_r12(self, st: dict, entry_index: int, cls: dict, incident_id: str | None = None):
        self.skill = "RECOVER"
        self.subphase = "ACTIVE"
        actual = cls["actual_class"]
        self.segment_label = f"recover_{actual}_entry{entry_index}"
        self.event("recovery_entry_started", entry_index=entry_index, incident_id=incident_id,
                   classification=cls, retry_budget_entries=self.retry_budget.entries,
                   max_total_entries=self.retry_budget.max_total,
                   phase_local_latch=bool(self.phase_ctx.get("latch", False)))
        if not cls.get("valid_start", False) or not self.phase_ctx.get("latch", False):
            self.subphase = "FAILED"
            self.event("recovery_rejected_invalid_start", entry_index=entry_index,
                       classification=cls)
            return OUTCOME_BENIGN_TIMEOUT, st, {"cause": "invalid_recovery_start",
                                                "classification": cls, "entry_index": entry_index}
        # Shallow copy used only to present current-state classification/latch to the frozen adapter/detector
        st_in = dict(st)
        st_in["start_classification"] = cls
        st_in["start_valid"] = bool(cls["valid_start"])
        st_in["initial_admissible"] = bool(self.phase_ctx["latch"])
        st_in["requested_pose"] = cls.get("actual_class")
        st_in["requested_pose_matches_actual"] = True
        st_in["admissible_latch"] = torch.tensor([bool(self.phase_ctx["latch"])],
                                                 dtype=torch.bool, device=self.s.device)
        actor = self.adapters["recover"][actual]
        actor.enter(st_in, None)
        if self._det_mod is None:
            from ..scheduler import _load_module
            self._det_mod = _load_module("v17_frozen_detector_r3_r12", Path(DETECTOR_R3_PATH))
        det_cfg = read_json(DETECTOR_CONFIG_PATH)
        det = self._det_mod.RecoveryCompletionDetector(det_cfg)
        init_adm = bool(st_in["initial_admissible"])
        det.reset(start_valid=bool(st_in["start_valid"]), init_admissible=init_adm, safe_now=init_adm)
        rec_tick = 0
        rec_start_tick = self.s.tick
        flag_counts = {k: 0 for k in ("finite", "severe_base_head", "severe_leg", "severe_impact",
                                      "joint_limit", "out_of_arena_radius", "out_of_arena_low_z",
                                      "out_of_arena_high_z", "torque_sat_fraction")}
        max_tilt = 0.0
        max_target_delta = 0.0
        prev_target = st["applied_target"].clone()
        switch_info = None
        while True:
            if self.check_episode_deadline() or self._check_global_cap():
                self.subphase = "FAILED"
                self.event("episode_deadline", phase="RECOVER")
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": "episode_or_global_cap_during_recover",
                                                    "entry_index": entry_index}
            rec_tick += 1
            tgt = actor.infer(st)
            req_tgt = actor.last_action["requested_target"] if actor.last_action else tgt
            act_norm = actor.last_action["normalized_action"] if actor.last_action else torch.zeros((1, 12), device=self.s.device)
            st_new = self.s.step(tgt)
            if float(st_new["abi_max_abs_err"]) > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", phase="RECOVER", error=float(st_new["abi_max_abs_err"]))
                return OUTCOME_NUMERICAL_INFRA, st_new, {"cause": "abi_mismatch_recover",
                                                         "error": float(st_new["abi_max_abs_err"])}
            td = float((st_new["applied_target"] - prev_target).abs().max().item())
            max_target_delta = max(max_target_delta, td)
            prev_target = st_new["applied_target"].clone()
            actor.observe_post_physics(st_new, st_new["applied_target"])
            fo = st_new["flags_out"]
            for fn in flag_counts:
                flag_counts[fn] += int(bool(fo["flags"][fn][0].item()))
            # phase-local admissibility latch: legal new phase latch, not clearing episode fatal history
            safe_phase_tick = bool(fo["safe"][0].item()) and bool(st_new["state_finite"][0].item())
            self.phase_ctx["latch"] = bool(self.phase_ctx["latch"] and safe_phase_tick)
            q = st_new["root_quat_w"][0]
            up = 1.0 - 2.0 * (float(q[0]) ** 2 + float(q[1]) ** 2)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
            max_tilt = max(max_tilt, tilt)
            lin = float(torch.linalg.norm(st_new["root_lin_vel_w"]).item())
            ang = float(torch.linalg.norm(st_new["root_ang_vel_b"]).item())
            q_np = st_new["joint_pos"][0].detach().cpu().numpy().astype(np.float64)
            pf = bool(st_new["state_finite"][0].item())
            anyflag = bool(fo["any_flag"][0].item())
            ok_tick = bool(pf and self.phase_ctx["latch"])
            flags_dict = {fn: bool(fo["flags"][fn][0].item()) for fn in fo["flags"]}
            det_out = det.observe(rec_tick, q_np, float(up), lin, ang, safe_now=pf,
                                  admissible_latch=ok_tick, flags_zero=(not anyflag),
                                  flags=flags_dict, finite=pf)
            st_show = self._with_phase_latch(st_new)
            self.trace_tick(st_show,
                            values={"gate_accept": 1.0, "gate_ready": float(bool(det_out.get("transition", False))),
                                    "c15_tick_ok": 0.0, "pose_ok": 0.0,
                                    "seg_metric_a": rec_tick * CONTROL_DT,
                                    "seg_metric_b": float(det.q_span_last if det.q_span_last is not None else float("nan")),
                                    "seg_metric_c": float(up)},
                            vectors={"requested_target": req_tgt, "actor_action": act_norm})
            st = st_show if False else st_new  # keep actual measured state; latch is separate phase state
            if det_out.get("event") == "FAILED":
                reason = det_out.get("reason", det.failure_cause)
                self.subphase = "FAILED"
                admissible_timeout = bool(reason == "timeout_not_stable_guard" and not self.fatal_ever)
                # reclassify actual current state for retry eligibility reports
                cur_cls = self._current_classification(st_new) if admissible_timeout else None
                self.event("recovery_failed", entry_index=entry_index, reason=reason,
                           detector_snapshot=det.snapshot(), flag_tick_counts=flag_counts,
                           max_tilt_deg=max_tilt, max_target_delta_rad=max_target_delta,
                           admissible_timeout=admissible_timeout,
                           current_classification=cur_cls)
                self.segments.append({
                    "skill": "RECOVER", "actual_class": actual, "success": False,
                    "failure_cause": reason, "recovery_ticks": rec_tick,
                    "duration_s": rec_tick * CONTROL_DT, "flag_tick_counts": flag_counts,
                    "max_tilt_deg": max_tilt, "max_target_delta_rad": max_target_delta,
                    "entry_index": entry_index, "incident_id": incident_id,
                    "detector_snapshot": det.snapshot(),
                    "admissible_timeout": admissible_timeout,
                })
                if reason in ("timeout_not_stable_guard",) and not any(flag_counts.values()):
                    return OUTCOME_BENIGN_TIMEOUT, st_new, {
                        "cause": "recovery_timeout_not_stable_guard",
                        "recovery_timeout_admissible": bool(cur_cls and cur_cls.get("valid_start")),
                        "current_classification": cur_cls, "entry_index": entry_index,
                        "flag_tick_counts": flag_counts}
                return OUTCOME_TERMINAL_UNSAFE, st_new, {
                    "cause": f"recovery_failed:{reason}", "flag_tick_counts": flag_counts,
                    "entry_index": entry_index, "detector_snapshot": det.snapshot()}
            if det_out.get("event") == "SWITCH":
                switch_info = {
                    "t_switch_tick": det.t_switch_tick, "t_switch_s": det.t_switch_s,
                    "recovery_ticks": rec_tick, "recovery_duration_s": rec_tick * CONTROL_DT,
                    "q_span_max_rad": det.q_span_last, "detector_snapshot": det.snapshot(),
                    "flag_tick_counts": flag_counts, "max_tilt_deg": max_tilt,
                    "max_target_delta_rad": max_target_delta,
                    "prev_applied_target": st_new["applied_target"][0].detach().cpu().numpy().tolist(),
                    "hist_shape": list(actor.hist.shape),
                    "hist_sha256": hashlib.sha256(np.ascontiguousarray(actor.hist[0].detach().cpu().numpy().astype(np.float32)).tobytes()).hexdigest(),
                    "com_anchor_xy_local_m": st_new["com_xy_local"][0].detach().cpu().numpy().tolist(),
                    "entry_tilt_deg": tilt, "entry_lin_speed": lin, "entry_ang_speed": ang,
                    "entry_index": entry_index, "incident_id": incident_id,
                    "actual_class_current_state": actual,
                    "phase_local_latch": bool(self.phase_ctx["latch"]),
                }
                self.event("recovery_to_stabilize_switch", gate="SWITCH", **switch_info)
                self.segments.append({
                    "skill": "RECOVER", "actual_class": actual, "success": True,
                    "failure_cause": None, "recovery_ticks": rec_tick,
                    "duration_s": rec_tick * CONTROL_DT, "flag_tick_counts": flag_counts,
                    "max_tilt_deg": max_tilt, "max_target_delta_rad": max_target_delta,
                    "switch": switch_info, "entry_index": entry_index,
                    "incident_id": incident_id, "success_outcome": OUTCOME_SUCCESS,
                })
                return OUTCOME_SUCCESS, st_new, {
                    "actor": actor, "actual_class": actual, "switch": switch_info,
                    "entry_index": entry_index, "incident_id": incident_id}

    # ------------------------------------------------------------ stabilization with fall monitor + phase latch
    def run_stabilize_r12(self, st: dict, rec_actor, entry_index: int, incident_id: str | None = None):
        self.skill = "STABILIZE"
        self.subphase = "ACTIVE"
        self.segment_label = f"stabilize_entry{entry_index}"
        anchor = st["com_xy_local"].clone()
        self.anchor_xy = anchor
        history = rec_actor.hist[0].detach().cpu().numpy().astype(np.float64)
        prev_applied = st["applied_target"][0].detach().cpu().numpy().astype(np.float64)
        ad_stab = self.adapters["stabilize"]
        is_learned = hasattr(ad_stab, "ad") and hasattr(ad_stab, "mod")
        cmd = {"history_frames": history, "prev_applied_target_rad": prev_applied,
               "com_anchor_xy_local_m": anchor[0].detach().cpu().numpy().astype(np.float64)}
        enter_info = ad_stab.enter(st, cmd, {"from": "RECOVER"})
        self.event("stabilize_entered", anchor=cmd["com_anchor_xy_local_m"], enter_info=enter_info,
                   actor_kind="learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
                   entry_index=entry_index, incident_id=incident_id,
                   phase_local_latch=bool(self.phase_ctx.get("latch", False)))
        cfg_gate = self.r11_gate_cfg
        old_cfg = self.old_gate_cfg
        phase_flag_counts = {k: 0 for k in ("finite", "severe_base_head", "severe_leg", "severe_impact",
                                            "joint_limit", "out_of_arena_radius", "out_of_arena_low_z",
                                            "out_of_arena_high_z", "torque_sat_fraction")}
        prev_target = st["applied_target"].clone()
        c15_dwell = 0; c15_max_dwell = 0; first_terminal_tick = None
        dwell = ReadinessDwell(int(cfg_gate["continuous_window_observations"]))
        old_gate_max_dwell = 0; old_dwell_run = 0; old_gate_ever = False
        com_hist = []
        root_xy_hist = __import__("collections").deque(maxlen=int(cfg_gate["continuous_window_observations"]))
        stab_ticks = 0
        max_tilt = 0.0; max_target_delta = 0.0
        first_stab_info = None
        last_gate = None; last_old_gate = None; last_cm = None; last_torso = None; last_drift = None
        self.fall_detector.reset()
        while stab_ticks < int(self.prot["stabilize"]["max_horizon_ticks"]):
            if self.check_episode_deadline() or self._check_global_cap():
                self.subphase = "FAILED"
                self.event("episode_deadline", phase="STABILIZE")
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": "episode_or_global_cap_stabilize",
                                                    "entry_index": entry_index}
            stab_ticks += 1
            first_tick_obs = None
            if stab_ticks == 1 and is_learned:
                try:
                    quat_np = st["root_quat_w"][0].detach().cpu().numpy().astype(np.float64)
                    com_np = st["com_xy_local"][0].detach().cpu().numpy().astype(np.float64)
                    obs_t, _ = ad_stab.ad.observation(quat_np, com_np)
                    first_tick_obs = obs_t[0].detach().cpu().numpy().astype(float).tolist()
                except Exception:
                    first_tick_obs = None
            tgt = ad_stab.infer(st)
            li = getattr(ad_stab, "last_info", {}) or {}
            req = torch.as_tensor(li.get("requested_target_rad", tgt[0].detach().cpu().numpy().tolist()),
                                  dtype=torch.float32, device=self.s.device).reshape(1, 12)
            na = li.get("normalized_action", None)
            act_norm = (torch.zeros((1, 12), device=self.s.device, dtype=torch.float32) if na is None
                        else torch.as_tensor(na, dtype=torch.float32, device=self.s.device).reshape(1, 12))
            prev_for_td = prev_target.clone()
            if stab_ticks == 1:
                first_stab_info = {
                    "hist_at_switch_sha256": hashlib.sha256(np.ascontiguousarray(history.astype(np.float32)).tobytes()).hexdigest(),
                    "history_frames_135": history.reshape(-1).astype(float).tolist(),
                    "observation_137": first_tick_obs,
                    "observation_137_sha256": hashlib.sha256(np.ascontiguousarray(np.asarray(first_tick_obs, dtype=np.float32)).tobytes()).hexdigest() if first_tick_obs is not None else None,
                    "prev_target": prev_target[0].detach().cpu().numpy().tolist(),
                    "requested_target": req[0].detach().cpu().numpy().tolist(),
                    "attempted_applied_target": tgt[0].detach().cpu().numpy().tolist(),
                    "pre_foot_contact": st["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
                    "pre_foot_force_w": st["foot_force_w"][0].detach().cpu().numpy().tolist(),
                    "anchor_xy_local": anchor[0].detach().cpu().numpy().tolist(),
                    "actor_kind": "learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
                    "phase_local_latch_initial": bool(self.phase_ctx["latch"]),
                }
            st_new = self.s.step(tgt)
            err_abi = float(st_new["abi_max_abs_err"])
            if err_abi > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", phase="STABILIZE", error=err_abi)
                return OUTCOME_NUMERICAL_INFRA, st_new, {"cause": "abi_mismatch_stabilize", "error": err_abi}
            td = float((st_new["applied_target"] - prev_for_td).abs().max().item())
            max_target_delta = max(max_target_delta, td)
            prev_target = st_new["applied_target"].clone()
            ad_stab.observe_post_physics(st_new, st_new["applied_target"], st_new["com_xy_local"][0])
            fo = st_new["flags_out"]
            anyflag = bool(fo["any_flag"][0].item())
            for fn in phase_flag_counts:
                phase_flag_counts[fn] += int(bool(fo["flags"][fn][0].item()))
            pf = bool(st_new["state_finite"][0].item())
            safe_tick_now = bool(fo["safe"][0].item())
            self.phase_ctx["latch"] = bool(self.phase_ctx.get("latch", False) and safe_tick_now and pf)
            adm_latch = bool(self.phase_ctx["latch"])
            phase_r2_ok = bool(adm_latch and pf and (not anyflag))
            st_show = self._with_phase_latch(st_new)
            # fall detection (recoverable orientation loss) on measured state; R2 flags remain terminal
            fall_res, sf, sig, fatal_names = self._observe_fall_tick(st_new, "STABILIZE", intentional_pose=False)
            # fatal R2 flags / severe faults terminate, not cleared by recovery
            if fatal_names or anyflag or not pf or not adm_latch:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="STABILIZE",
                           flags={k: int(bool(v[0].item())) for k, v in fo["flags"].items()},
                           flag_bits=int(fo["flag_bits"]), phase_flag_counts=phase_flag_counts,
                           fatal_names=fatal_names, phase_local_latch=adm_latch,
                           entry_index=entry_index, incident_id=incident_id)
                self.segments.append({
                    "skill": "STABILIZE", "success": False, "failure_cause": "r2_safety_violation",
                    "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
                    "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
                    "functional_readiness": last_gate, "old_r1_gate_counterfactual": last_old_gate,
                    "c15_last": last_cm, "first_step": first_stab_info,
                    "fatal_names": fatal_names, "entry_index": entry_index,
                    "incident_id": incident_id, "outcome": OUTCOME_TERMINAL_UNSAFE,
                    "actor_kind": "learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
                })
                return OUTCOME_TERMINAL_UNSAFE, st_show, {
                    "cause": "r2_safety_violation_stabilize", "fatal_names": fatal_names,
                    "phase_flag_counts": phase_flag_counts, "entry_index": entry_index}
            if fall_res.get("triggered"):
                self.subphase = "FAILED"
                self.event("stabilize_interrupted_by_recoverable_fall",
                           fall_evidence=fall_res.get("evidence"), fall_detector=fall_res,
                           entry_index=entry_index, incident_id=incident_id)
                self.segments.append({
                    "skill": "STABILIZE", "success": False, "failure_cause": "recoverable_fall",
                    "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
                    "fall_evidence": fall_res.get("evidence"), "fall_detector": fall_res,
                    "functional_readiness": last_gate, "old_r1_gate_counterfactual": last_old_gate,
                    "entry_index": entry_index, "incident_id": incident_id,
                    "outcome": OUTCOME_RECOVERABLE_FALL, "interrupted": True,
                    "actor_kind": "learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
                })
                return OUTCOME_RECOVERABLE_FALL, st_new, {
                    "fall_detector": fall_res, "fall_evidence": fall_res.get("evidence"),
                    "signals": sig, "entry_index": entry_index,
                    "interrupted_skill": "STABILIZE"}
            cm = c15_metrics(st_new, self._c15_cfg, prev_target=prev_for_td,
                             com_xy_local=st_new["com_xy_local"], anchor_xy=anchor)
            last_cm = cm
            c15_ok_tick = bool(cm["terminal_tick_ok"] and pf and adm_latch and not anyflag)
            if c15_ok_tick:
                c15_dwell += 1
                if first_terminal_tick is None:
                    first_terminal_tick = stab_ticks
            else:
                c15_dwell = 0
            c15_max_dwell = max(c15_max_dwell, c15_dwell)
            com_hist.append(st_new["com_xy_local"][0].detach().cpu().numpy().astype(np.float64))
            if len(com_hist) >= 101:
                last2s_exc = float(np.max(np.linalg.norm(np.asarray(com_hist[-100:]) - np.asarray(com_hist[-101]), axis=-1)))
            else:
                last2s_exc = None
            torso = torso_heights_r11(st_new)
            last_torso = torso
            root_xy_hist.append(st_new["local_pos"][0, :2].detach().cpu().numpy().astype(np.float64).copy())
            if len(root_xy_hist) >= int(cfg_gate["continuous_window_observations"]):
                arr_xy = np.asarray(root_xy_hist)
                last_drift = float(np.max(np.linalg.norm(arr_xy - arr_xy[0], axis=-1)))
            else:
                last_drift = None
            q = st_new["root_quat_w"][0]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (float(q[0]) ** 2 + float(q[1]) ** 2)))))
            max_tilt = max(max_tilt, tilt)
            weight = float(st_new["weight_measured_n"][0].item())
            gate = evaluate_stabilize_ready_r11(st_show, cfg_gate, weight, last_drift, phase_r2_ok,
                                                self.s.body_names, extra_flags_zero=not anyflag)
            old_gate = evaluate_old_r1_gate_counterfactual(st_new, old_cfg, weight)
            last_gate = gate; last_old_gate = old_gate
            gate_full_pass = bool(gate["pass"] and pf and adm_latch and phase_r2_ok and not anyflag)
            dwell.update(stab_ticks, gate_full_pass)
            if old_gate.get("pass", False) and pf and adm_latch and phase_r2_ok and not anyflag:
                old_dwell_run += 1; old_gate_max_dwell = max(old_gate_max_dwell, old_dwell_run); old_gate_ever = True
            else:
                old_dwell_run = 0
            self.trace_tick(st_show, values={
                "gate_accept": float(gate["pass"]),
                "gate_ready": float(dwell.dwell >= int(cfg_gate["continuous_window_observations"])),
                "takeover_pass": float(gate["pass"]), "gate_dwell": float(dwell.dwell),
                "loaded_paws": float(gate["loaded_paws"]),
                "total_foot_vertical_fraction": float(gate["total_foot_vertical_fraction"]),
                "com_disp_anchor": float(cm.get("com_displacement_m", float("nan"))),
                "seg_metric_a": float(torso["h_mid"]),
                "seg_metric_b": float(gate["max_joint_speed"]),
                "seg_metric_c": float(last2s_exc if last2s_exc is not None else float("nan")),
                "r11_gate_pass": float(gate["pass"]), "r11_gate_ready": float(dwell.ready_event),
                "r11_dwell": float(dwell.dwell), "old_gate_pass": float(bool(old_gate.get("pass", False))),
                "r11_loaded_paws": float(gate["loaded_paws"]),
                "r11_total_foot_fraction": float(gate["total_foot_vertical_fraction"]),
                "r11_max_nonfoot_n": float(gate["max_nonfoot_body_force_n"]),
                "r11_total_nonfoot_n": float(gate["total_nonfoot_force_n"]),
                "r11_min_clearance": float(gate["min_foot_surface_clearance_m"]),
                "r11_drift_2s": float(last_drift if last_drift is not None else float("nan")),
                "r11_root_height": float(torso["root_height_m"]),
                "r11_h_front": float(torso["h_front"]), "r11_h_rear": float(torso["h_rear"]),
                "r11_h_mid": float(torso["h_mid"]),
                "c15_tick_ok": float(cm["terminal_tick_ok"]), "c15_dwell": float(c15_dwell),
                **self._base_trace_vals_r12(),
            }, vectors={
                "requested_target": req, "actor_action": act_norm,
                "r11_foot_vertical_force": st_new["foot_force_w"][..., 2].reshape(1, 4),
                "r11_nonfoot_force_norm": st_new["body_force_norm"].reshape(1, -1),
            })
            st = st_new
            if dwell.ready_event:
                strict_at_switch = bool(phase_r2_ok and c15_dwell >= 101)
                enhanced_at_switch = bool(strict_at_switch and cm.get("com_displacement_m", 1e9) <= 0.10
                                          and last2s_exc is not None and last2s_exc <= 0.02)
                readiness_info = {
                    "switch_tick": stab_ticks, "switch_time_s_from_stabilize": stab_ticks * CONTROL_DT,
                    "functional_readiness": gate, "dwell_observations": dwell.dwell,
                    "dwell_max": dwell.max_dwell, "readiness_event_tick": dwell.ready_tick,
                    "old_r1_gate_counterfactual": old_gate,
                    "old_r1_gate_max_dwell_s": max(0, old_gate_max_dwell - 1) * CONTROL_DT,
                    "strict_c15_at_switch": strict_at_switch, "enhanced_c15_at_switch": enhanced_at_switch,
                    "c15_last": cm, "last2s_com_excursion_m": last2s_exc,
                    "com_displacement_m": cm.get("com_displacement_m"),
                    "torso_reference_heights": torso,
                    "anchor_xy_local": anchor[0].detach().cpu().numpy().tolist(),
                    "first_step": first_stab_info,
                    "actor_kind": "learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
                    "switch_target": "KEEP_POSE(STAND) at next control tick",
                    "entry_index": entry_index, "incident_id": incident_id,
                    "phase_local_latch": adm_latch,
                }
                self.event("stabilize_to_keep_pose_switch", gate="STABILIZE_READY_R1_1", **readiness_info)
                self.segments.append({
                    "skill": "STABILIZE", "success": True, "failure_cause": None,
                    "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
                    "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
                    "strict_c15_at_switch": strict_at_switch, "enhanced_c15_at_switch": enhanced_at_switch,
                    "c15_max_terminal_dwell_s": max(0, c15_max_dwell - 1) * CONTROL_DT,
                    "c15_last": cm, "functional_readiness": gate,
                    "old_r1_gate_counterfactual": old_gate,
                    "old_r1_gate_max_dwell_s": max(0, old_gate_max_dwell - 1) * CONTROL_DT,
                    "dwell_max_s": max(0, dwell.max_dwell - 1) * CONTROL_DT,
                    "takeover_switch_tick": stab_ticks,
                    "last2s_com_excursion_m": last2s_exc,
                    "com_final_displacement_m": cm.get("com_displacement_m"),
                    "max_tilt_deg": max_tilt, "max_target_delta_rad": max_target_delta,
                    "first_step": first_stab_info, "torso_reference_heights": torso,
                    "actor_kind": "learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
                    "entry_index": entry_index, "incident_id": incident_id,
                    "phase_local_latch": adm_latch, "outcome": OUTCOME_SUCCESS,
                })
                return OUTCOME_SUCCESS, st_show, {
                    "switch": readiness_info, "entry_index": entry_index,
                    "phase_local_latch": adm_latch}
            st = st_show
        # timeout: no late handoff
        strict_end = bool(phase_r2_ok and c15_dwell >= 101)
        enhanced_end = bool(strict_end and last_cm is not None and last_cm.get("com_displacement_m", 1e9) <= 0.10
                            and len(com_hist) >= 101 and
                            float(np.max(np.linalg.norm(np.asarray(com_hist[-100:]) - com_hist[-101], axis=-1))) <= 0.02)
        self.subphase = "FAILED"
        self.event("stabilize_timeout_no_takeover", stab_ticks=stab_ticks,
                   dwell_max_s=max(0, dwell.max_dwell - 1) * CONTROL_DT,
                   strict_c15_at_timeout=strict_end, enhanced_c15_at_timeout=enhanced_end,
                   old_r1_gate_counterfactual=last_old_gate,
                   functional_readiness=last_gate, torso_reference_heights=last_torso,
                   no_late_handoff=True, entry_index=entry_index, incident_id=incident_id)
        self.segments.append({
            "skill": "STABILIZE", "success": False, "failure_cause": "timeout_no_safe_takeover",
            "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
            "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
            "strict_c15_at_timeout": strict_end, "enhanced_c15_at_timeout": enhanced_end,
            "strict_c15_at_switch": False, "enhanced_c15_at_switch": False,
            "takeover_ready": False, "first_step": first_stab_info,
            "functional_readiness": last_gate, "old_r1_gate_counterfactual": last_old_gate,
            "dwell_max_s": max(0, dwell.max_dwell - 1) * CONTROL_DT,
            "torso_reference_heights": last_torso,
            "actor_kind": "learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED",
            "entry_index": entry_index, "incident_id": incident_id,
            "outcome": OUTCOME_BENIGN_TIMEOUT,
        })
        return OUTCOME_BENIGN_TIMEOUT, st, {
            "cause": "stabilize_timeout_no_safe_takeover", "entry_index": entry_index,
            "nonfall_timeout": True}

    # ------------------------------------------------------------ pose (KEEP_POSE) segment
    def _stand_p4_seg(self, seg_id: str = "recovery_stand_ready", hold_s: float = 0.5,
                      timeout_s: float | None = None) -> dict:
        return {"id": seg_id, "target_name": "STAND",
                "target_pair": DPPC_TARGETS["STAND"], "hold_s": float(hold_s),
                "timeout_s": float(timeout_s if timeout_s is not None else self.p4_cfg["timeout_s"]),
                "require_ready_for_walk": True, "guard": "p4_source_compatible_25ticks_8s"}

    def _pose_defs_r12(self, lst: list[dict]) -> list[dict]:
        out = []
        for s in lst:
            name = s["target"]
            pair = DPPC_TARGETS[name]
            d = {"id": s["id"], "target_name": name, "target_pair": pair,
                 "hold_s": float(s["hold_s"]), "timeout_s": float(s["timeout_s"])}
            if s.get("require_ready_for_walk"):
                d["require_ready_for_walk"] = True
                d["guard"] = s.get("guard", "p4_source_compatible_25ticks_8s")
            out.append(d)
        return out

    def run_pose_segment_r12(self, st: dict, seg: dict, phase_label: str, enter: bool,
                             p4_guard: bool = False, item_id: str | None = None):
        """Run one KEEP_POSE segment with P4 main guard and recoverable-fall detection."""
        self.skill = "KEEP_POSE"
        self.subphase = "ACTIVE"
        self.segment_label = seg["id"]
        self.fall_detector.reset()
        self._p4_trace_vals = {"p4_pass": 0.0, "p4_dwell": 0.0, "old_pass": 0.0, "old_dwell": 0.0}
        ad = self.adapters["keep"]
        target_pair = tuple(seg["target_pair"])
        target_name = seg["target_name"]
        if enter:
            status = ad.enter(make_v15_state(st, self.s, prev_joint_target=st["applied_target"]),
                              target_pair, {"from": phase_label})
            if not status.get("accepted", False):
                self.subphase = "FAILED"
                self.event("keep_pose_rejected_on_enter", status=status, segment=seg["id"])
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": f"keep_pose_rejected:{status.get('reason')}",
                                                    "segment": seg["id"]}
            self._keep_active = True
            self.event("keep_pose_entered", command=target_pair, status=status,
                       prev_applied_target=st["applied_target"][0].detach().cpu().numpy().tolist(),
                       anchor_cloned=getattr(status, "get", lambda *_: None)("anchor_cloned_in_r11"),
                       phase_label=phase_label, item_id=item_id)
        else:
            st_update = ad.update_command(target_pair, make_v15_state(st, self.s))
            if not st_update.get("accepted", False):
                self.subphase = "FAILED"
                self.event("keep_pose_command_rejected", segment=seg["id"], status=st_update)
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": f"keep_pose_command_rejected:{seg['id']}"}
            self.event("keep_pose_command_changed", segment=seg["id"], command=target_pair,
                       status=st_update)
        hold_ticks = int(self.p4_cfg["dwell_ticks"]) if p4_guard else int(round(float(seg["hold_s"]) / CONTROL_DT))
        timeout_ticks = p4_timeout_ticks(self.p4_cfg) if p4_guard else int(round(float(seg.get("timeout_s", 10.0)) / CONTROL_DT))
        seg_start_tick = self.s.tick
        dwell = 0
        max_dwell = 0
        p4_dwell = DwellCounter(int(self.p4_cfg["dwell_ticks"]), "p4")
        old_dwell = DwellCounter(int(self.old_r1_cfg["dwell_ticks"]), "old_r1")
        p4_max_dwell = 0
        old_max_dwell = 0
        last_p4 = None
        last_old = None
        max_err = {"err_front": 0.0, "err_rear": 0.0, "pitch_err_deg": 0.0, "roll_err_deg": 0.0,
                   "yaw_err_deg": 0.0, "speed_mps": 0.0, "anchor_drift_m": 0.0}
        last_pm = None
        entry_pos = st["local_pos"][0, :2].clone()
        while True:
            if self.check_episode_deadline() or self._check_global_cap():
                self.subphase = "FAILED"
                self.event("episode_deadline", phase="KEEP_POSE")
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": "episode_or_global_cap_keep_pose",
                                                    "segment": seg["id"]}
            seg_ticks = self.s.tick - seg_start_tick
            if seg_ticks >= timeout_ticks:
                ev = {"skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                      "success": False, "failure_cause": "timeout_not_ready",
                      "duration_s": seg_ticks * CONTROL_DT,
                      "dwell_s": (max(0, dwell) if not p4_guard else max(0, p4_dwell.dwell)) * CONTROL_DT,
                      "max_dwell_s": max(0, (max_dwell if not p4_guard else p4_dwell.max_dwell) - 1) * CONTROL_DT,
                      "ready_dwell_s": max(0, p4_dwell.dwell - 1) * CONTROL_DT if p4_guard else None,
                      "max_ready_dwell_s": max(0, p4_dwell.max_dwell - 1) * CONTROL_DT if p4_guard else None,
                      "old_r1_four_paw_gate_would_pass": bool(old_dwell.ready_event),
                      "old_r1_four_paw_max_dwell_s": max(0, old_dwell.max_dwell - 1) * CONTROL_DT,
                      "old_r1_gate_counterfactual_last": last_old,
                      "p4_guard_last": last_p4, "max_errors": max_err,
                      "last_pose_metrics": last_pm, "guard": "p4_source_compatible_25ticks_8s" if p4_guard else "pose_hold",
                      "outcome": OUTCOME_BENIGN_TIMEOUT, "not_a_fall": True,
                      "timeout_s": timeout_ticks * CONTROL_DT}
                self.segments.append(ev)
                self.event("keep_pose_segment_timeout", **ev)
                self.subphase = "FAILED"
                return OUTCOME_BENIGN_TIMEOUT, st, {
                    "cause": f"keep_pose_timeout_not_ready:{seg['id']}",
                    "segment": seg["id"], "not_a_fall": True,
                    "p4_max_dwell_s": max(0, p4_dwell.max_dwell - 1) * CONTROL_DT if p4_guard else None,
                    "old_r1_four_paw_ever_pass": bool(old_dwell.ready_event),
                    "last_pose_metrics": last_pm}
            v15 = make_v15_state(st, self.s)
            tgt = ad.infer(v15)
            st_new = self.s.step(tgt)
            err_abi = float(st_new["abi_max_abs_err"])
            if err_abi > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", phase="KEEP_POSE", error=err_abi)
                return OUTCOME_NUMERICAL_INFRA, st_new, {"cause": "abi_mismatch_keep_pose", "error": err_abi}
            sig = self._fall_signals(st_new)
            pm = pose_metrics(st_new, target_pair[0], target_pair[1],
                              float(ad.ad.heading_yaw[0].item()),
                              ad.ad.anchor_xy[0].detach().cpu().numpy(), target_name=target_name)
            pm_aug = self._augment_pose_metrics(pm, sig)
            sf = self.base_safety_flags(st_new)
            fatal_names = self._fatal_names_from_sf(sf)
            if fatal_names:
                self._record_fatal(fatal_names)
            fall_res = self.fall_detector.observe(
                self.s.tick, sig["tilt_deg"], sig["root_height_m"], sig["loaded_paws"],
                sig["total_foot_vertical_fraction"], sig["base_contact_force_n"],
                sig["lin_speed_mps"], bool(fatal_names), "KEEP_POSE",
                intentional_pose=False, measured=bool(st_new["state_finite"][0].item()))
            self._fall_trace_vals = {
                "r12_fall_candidate": float(fall_res.get("candidate", False)),
                "r12_fall_streak": float(fall_res.get("streak", 0)),
            }
            last_pm = pm_aug
            for k in max_err:
                if k in pm_aug:
                    max_err[k] = max(max_err[k], abs(float(pm_aug[k])))
            phase_r2_clean = bool((not self.fatal_ever) and
                                  (self.phase_ctx.get("latch", True) if self.phase_ctx.get("entry_index", 0) > 0 else True))
            safety_clean = bool((not fatal_names) and (not sf.get("fall", False))
                                and pm_aug.get("safe_pose", False)
                                and bool(st_new["state_finite"][0].item()) and (not self.fatal_ever))
            if p4_guard:
                p4_res = p4_gate_tick(pm_aug, safety_clean, phase_r2_clean, self.p4_cfg)
                old_res = old_r1_four_paw_ready_tick(pm_aug, safety_clean, phase_r2_clean, self.old_r1_cfg)
                last_p4 = p4_res; last_old = old_res
                p4_dwell.observe(self.s.tick, bool(p4_res["pass"]))
                old_dwell.observe(self.s.tick, bool(old_res["pass"]))
                p4_max_dwell = max(p4_max_dwell, p4_dwell.dwell)
                old_max_dwell = max(old_max_dwell, old_dwell.dwell)
                self._p4_trace_vals = {
                    "p4_pass": float(p4_res["pass"]), "p4_dwell": float(p4_dwell.dwell),
                    "old_pass": float(old_res["pass"]), "old_dwell": float(old_dwell.dwell),
                }
                gate_accept_this = float(p4_res["pass"])
                gate_ready_this = float(p4_res["pass"] and p4_dwell.dwell >= int(self.p4_cfg["dwell_ticks"]))
            else:
                if pm_aug["pose_ok"]:
                    dwell += 1
                    max_dwell = max(max_dwell, dwell)
                else:
                    dwell = 0
                gate_accept_this = float(pm_aug["pose_ok"])
                gate_ready_this = float(dwell >= hold_ticks)
            self.trace_tick(st_new, values={
                "gate_accept": gate_accept_this,
                "gate_ready": gate_ready_this,
                "pose_ok": float(pm_aug["pose_ok"]),
                "ready_dwell": float(p4_dwell.dwell if p4_guard else 0.0),
                "cmd_hf": target_pair[0], "cmd_hr": target_pair[1],
                "seg_metric_a": float(pm_aug["h_front"]),
                "seg_metric_b": float(pm_aug["h_rear"]),
                "seg_metric_c": float(pm_aug["err_front"]),
                **self._base_trace_vals_r12(),
            }, vectors={"requested_target": tgt,
                        "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
            st = st_new
            # 1) fatal terminal safety always wins (never cleared by recovery)
            if fatal_names:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="KEEP_POSE", segment=seg["id"],
                           safety=sf, pose_metrics=pm_aug, fatal_names=fatal_names,
                           outcome=OUTCOME_TERMINAL_UNSAFE)
                self.segments.append({
                    "skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                    "success": False, "failure_cause": "terminal_safety_violation",
                    "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                    "safety": sf, "fatal_names": fatal_names, "last_pose_metrics": pm_aug,
                    "outcome": OUTCOME_TERMINAL_UNSAFE,
                })
                return OUTCOME_TERMINAL_UNSAFE, st, {
                    "cause": f"keep_pose_terminal_safety:{','.join(fatal_names)}",
                    "fatal_names": fatal_names, "sf": sf, "signals": sig}
            # 2) recoverable physical fall (debounced orientation/support loss)
            if fall_res.get("triggered"):
                self.subphase = "FAILED"
                self.event("keep_pose_interrupted_by_recoverable_fall", segment=seg["id"],
                           fall_evidence=fall_res.get("evidence"), fall_detector=fall_res,
                           pose_metrics=pm_aug, interrupted_command=list(target_pair))
                self.segments.append({
                    "skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                    "success": False, "failure_cause": "recoverable_fall",
                    "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                    "dwell_s": max(0, dwell) * CONTROL_DT,
                    "max_errors": max_err, "last_pose_metrics": pm_aug,
                    "fall_evidence": fall_res.get("evidence"), "fall_detector": fall_res,
                    "interrupted": True, "completion_claimed": False,
                    "outcome": OUTCOME_RECOVERABLE_FALL,
                })
                return OUTCOME_RECOVERABLE_FALL, st, {
                    "fall_detector": fall_res, "fall_evidence": fall_res.get("evidence"),
                    "signals": sig, "interrupted_skill": "KEEP_POSE",
                    "interrupted_segment": seg["id"], "pose_metrics": pm_aug,
                    "interrupted_command": list(target_pair)}
            # 3) non-fall safety / posture-contact violation (unless fall candidate is debouncing)
            is_sit = bool(target_name == "SIT" or ((target_pair[0] - target_pair[1]) / 0.40 > math.sin(math.radians(22.0))))
            base_f = float(pm_aug["base_contact_force_n"])
            sit_allowed = bool(is_sit and pm_aug["pitch_deg"] > 12.0 and base_f < 0.80 * pm_aug["weight_n"])
            base_bad = bool(base_f > 1.0 and not sit_allowed)
            nonfall_bad = bool(base_bad or (not pm_aug["safe_pose"]))
            if nonfall_bad and not fall_res.get("candidate", False):
                self.subphase = "FAILED"
                self.event("safety_violation", phase="KEEP_POSE", segment=seg["id"],
                           safety=sf, pose_metrics=pm_aug, base_bad=base_bad,
                           outcome=OUTCOME_TERMINAL_UNSAFE)
                self.segments.append({
                    "skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                    "success": False, "failure_cause": "safety_violation_nonfall",
                    "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                    "safety": sf, "base_bad": base_bad, "last_pose_metrics": pm_aug,
                    "outcome": OUTCOME_TERMINAL_UNSAFE,
                })
                return OUTCOME_TERMINAL_UNSAFE, st, {"cause": f"keep_pose_safety_violation:{seg['id']}",
                                                     "sf": sf, "base_bad": base_bad}
            # 4) completion (source P4 25 tick dwell or original pose dwell)
            complete = bool(p4_dwell.ready_event) if p4_guard else bool(dwell >= hold_ticks)
            if complete:
                duration = (self.s.tick - seg_start_tick) * CONTROL_DT
                displacement = float(torch.linalg.norm(st["local_pos"][0, :2] - entry_pos).item())
                ev = {
                    "skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                    "success": True, "failure_cause": None, "duration_s": duration,
                    "dwell_ticks": (p4_dwell.dwell if p4_guard else dwell),
                    "dwell_s": ((p4_dwell.dwell if p4_guard else dwell) - 1) * CONTROL_DT,
                    "max_dwell_s": ((p4_dwell.max_dwell if p4_guard else max_dwell) - 1) * CONTROL_DT,
                    "ready_dwell_s": (p4_dwell.dwell - 1) * CONTROL_DT if p4_guard and p4_dwell.dwell > 0 else None,
                    "max_ready_dwell_s": (p4_dwell.max_dwell - 1) * CONTROL_DT if p4_guard and p4_dwell.max_dwell > 0 else None,
                    "max_errors": max_err, "final_pose_metrics": pm_aug,
                    "root_displacement_during_segment_m": displacement,
                    "guard": "p4_source_compatible_25ticks_8s" if p4_guard else "pose_hold",
                    "p4_guard": last_p4 if p4_guard else None,
                    "old_r1_four_paw_gate_counterfactual": last_old if p4_guard else None,
                    "old_r1_four_paw_ever_ready": bool(old_dwell.ready_event) if p4_guard else None,
                    "old_r1_four_paw_max_dwell_s": max(0, old_dwell.max_dwell - 1) * CONTROL_DT if p4_guard else None,
                    "total_foot_vertical_fraction": sig["total_foot_vertical_fraction"],
                    "contact_count": sig["contact_count"], "loaded_paws": sig["loaded_paws"],
                    "foot_vertical_forces_n": sig["foot_vertical_forces_n"],
                    "pose_ok": bool(pm_aug["pose_ok"]),
                    "outcome": OUTCOME_SUCCESS,
                }
                self.segments.append(ev)
                self.event("keep_pose_segment_complete", **ev)
                if p4_guard:
                    self.event("p4_source_guard_ready_to_walk",
                               tick=int(self.s.tick), time_s=float(self.s.tick * CONTROL_DT),
                               segment=seg["id"], target_m=list(target_pair),
                               p4_guard=last_p4, p4_dwell_ticks=p4_dwell.dwell,
                               p4_ready_tick=p4_dwell.ready_tick,
                               old_r1_four_paw_gate_counterfactual=last_old,
                               old_r1_four_paw_ever_ready=bool(old_dwell.ready_event),
                               old_r1_four_paw_max_dwell_s=max(0, old_dwell.max_dwell - 1) * CONTROL_DT,
                               contact_count=sig["contact_count"], loaded_paws=sig["loaded_paws"],
                               foot_contact=sig["foot_contact"], foot_vertical_forces_n=sig["foot_vertical_forces_n"],
                               total_foot_vertical_fraction=sig["total_foot_vertical_fraction"],
                               all_four_paws_loaded=False if sig["loaded_paws"] < 4 else True,
                               safety_clean=True, phase_r2_clean=phase_r2_clean)
                return OUTCOME_SUCCESS, st, ev

    # ------------------------------------------------------------ WALK segment
    def _seg_target_twist(self, seg, speeds):
        if seg.get("kind") == "timed_circle":
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            v = float(speeds["circle_vx_mps"])
            R = float(seg["radius_m"])
            return [v, 0.0, sign * v / R]
        return super()._seg_target_twist(seg, speeds)

    def run_walk_segment_r12(self, st: dict, seg: dict, enter: bool, item_id: str | None = None):
        self.skill = "WALK"
        self.subphase = "ACTIVE"
        self.segment_label = seg["label"]
        self.fall_detector.reset()
        self._arc_trace_vals = {"arc_active_ticks": 0.0, "arc_signed_yaw": 0.0,
                                "arc_forward_m": 0.0, "arc_fit_radius": 0.0}
        ad = self.adapters["walk"]
        walk_prot = self.prot["walk"]
        speeds = walk_prot["command_speeds"]
        tol = walk_prot["tolerances"]
        label = seg["label"]
        kind = seg["kind"]
        timed = bool(kind == "timed_circle")
        target_twist = self._seg_target_twist(seg, speeds)
        yaw_raw = yaw_from_quat_np(st["root_quat_w"][0].detach().cpu().numpy())
        yaw_unwrapped = yaw_raw
        prev_yaw_raw = yaw_raw
        prev_pos_xy = st["local_pos"][0, :2].clone()
        entry_pos = st["local_pos"][0, :2].clone()
        entry_yaw_unwrapped = yaw_unwrapped
        entry_yaw_raw = yaw_raw
        c, s_ = math.cos(entry_yaw_raw), math.sin(entry_yaw_raw)
        fwd = torch.tensor([c, s_], dtype=torch.float32, device=self.s.device)
        left = torch.tensor([-s_, c], dtype=torch.float32, device=self.s.device)
        pivot_local = None
        seg_pivot_entry = None
        if kind == "pivot":
            pivot_local = ([HEAD_X_M, HEAD_Y_M, HEAD_Z_M] if seg["point"] == "front"
                           else [REAR_PIVOT_M, 0.0, 0.0])
            seg_pivot_entry = torch.as_tensor(self._pivot_xy(st, pivot_local),
                                              dtype=torch.float32, device=self.s.device)
        v15 = self.make_walk_state(st)
        if enter:
            status = ad.enter(v15, target_twist, {"from": "KEEP_POSE"})
            self._walk_entered = True
            self.event("walk_entered", command=target_twist, segment=label,
                       entry_heading_yaw=entry_yaw_raw,
                       entry_pos_local=entry_pos.detach().cpu().numpy().tolist(), status=status,
                       item_id=item_id)
        else:
            status = ad.update_command(target_twist, v15)
            self.event("walk_segment_started", command=target_twist, segment=label,
                       entry_heading_yaw=entry_yaw_raw,
                       entry_pos_local=entry_pos.detach().cpu().numpy().tolist(), status=status)
        seg_start_tick = self.s.tick
        timeout_ticks = int(round(float(seg["timeout_s"]) / CONTROL_DT))
        window_ticks = int(seg.get("window_ticks", 100)) if timed else None
        active_ticks = 0
        path_len_active = 0.0
        max_cross = 0.0
        max_disp = 0.0
        prev_xy = prev_pos_xy.clone()
        stop_info = None
        active_yaw_delta = 0.0
        active_radius_est = float("nan")
        max_pivot_drift = 0.0
        last_metrics = {}
        reached_stop = False
        arc_points = [entry_pos.detach().cpu().numpy().astype(float).tolist()] if timed else []
        delivered_hist = []
        arc_window = None
        command_first_tick = int(self.s.tick) + 1
        # ---------------- active command phase
        while True:
            if self.check_episode_deadline() or self._check_global_cap():
                self.subphase = "FAILED"
                self.event("episode_deadline", phase="WALK", segment=label)
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": "episode_or_global_cap_walk",
                                                    "segment": label}
            if active_ticks >= timeout_ticks:
                self.subphase = "FAILED"
                ev = {"skill": "WALK", "segment": label, "kind": kind,
                      "success": False, "failure_cause": "timeout",
                      "duration_s": active_ticks * CONTROL_DT, "metrics": last_metrics,
                      "outcome": OUTCOME_BENIGN_TIMEOUT}
                self.segments.append(ev)
                self.event("walk_segment_timeout", **ev)
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": f"walk_timeout:{label}",
                                                    "segment": label, "metrics": last_metrics}
            v15 = self.make_walk_state(st)
            tgt = ad.infer(v15)
            deliv = ad.delivered()[0].detach().cpu().numpy().tolist()
            if timed:
                delivered_hist.append([float(x) for x in deliv])
            st_new = self.s.step(tgt)
            if float(st_new["abi_max_abs_err"]) > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", phase="WALK", error=float(st_new["abi_max_abs_err"]))
                return OUTCOME_NUMERICAL_INFRA, st_new, {"cause": "abi_mismatch_walk",
                                                         "error": float(st_new["abi_max_abs_err"])}
            active_ticks += 1
            new_raw = yaw_from_quat_np(st_new["root_quat_w"][0].detach().cpu().numpy())
            yaw_unwrapped = yaw_unwrapped + wrap_angle(new_raw - prev_yaw_raw)
            prev_yaw_raw = new_raw
            yaw_raw = new_raw
            cur_xy = st_new["local_pos"][0, :2]
            dxy = cur_xy - entry_pos
            step_xy = cur_xy - prev_xy
            path_len_active += float(torch.linalg.norm(step_xy).item())
            yaw_delta = yaw_unwrapped - entry_yaw_unwrapped
            active_yaw_delta = yaw_delta
            m = {"yaw_delta_rad": yaw_delta, "yaw_delta_deg": math.degrees(yaw_delta),
                 "path_len_m": path_len_active}
            if kind == "straight":
                fwd_disp = float(torch.dot(dxy, fwd).item())
                lat_disp = float(torch.dot(dxy, left).item())
                direction = seg["direction"]
                if direction == "forward":
                    progress, cross = fwd_disp, lat_disp
                elif direction == "backward":
                    progress, cross = -fwd_disp, lat_disp
                elif direction == "right":
                    progress, cross = -lat_disp, fwd_disp
                else:
                    progress, cross = lat_disp, fwd_disp
                max_cross = max(max_cross, abs(cross))
                m.update({"progress_m": progress, "cross_track_m": cross,
                          "signed_forward_m": fwd_disp, "signed_left_m": lat_disp,
                          "max_cross_track_abs_m": max_cross})
                if progress >= float(seg["target_m"]) - float(seg.get("stop_lead_m", 0.10)):
                    stop_info = {"reason": "target_reached", "active_ticks": active_ticks,
                                 "stop_progress_m": progress,
                                 "stop_elapsed_s": active_ticks * CONTROL_DT}
                    reached_stop = True
            elif kind == "timed_circle":
                sign = -1.0 if seg["direction"] == "cw" else 1.0
                coverage = sign * yaw_delta
                fwd_disp = float(torch.dot(dxy, fwd).item())
                lat_disp = float(torch.dot(dxy, left).item())
                active_radius_est = path_len_active / max(abs(yaw_delta), 1e-6)
                m.update({"coverage_rad": coverage, "coverage_deg": math.degrees(coverage),
                          "signed_yaw_rad": yaw_delta,
                          "forward_displacement_m": fwd_disp,
                          "left_displacement_m": lat_disp,
                          "radius_estimate_m": active_radius_est,
                          "path_len_m": path_len_active,
                          "window_ticks_target": window_ticks})
                if cur_xy is not None:
                    arc_points.append(cur_xy.detach().cpu().numpy().astype(float).tolist())
                if active_ticks >= window_ticks:
                    stop_info = {"reason": "timed_window_complete",
                                 "active_ticks": active_ticks,
                                 "window_ticks": window_ticks,
                                 "stop_elapsed_s": active_ticks * CONTROL_DT,
                                 "command_first_tick": command_first_tick,
                                 "command_last_tick": int(self.s.tick),
                                 "effective_window_s": active_ticks * CONTROL_DT}
                    arc_window = {
                        "active_ticks": active_ticks,
                        "active_duration_s": active_ticks * CONTROL_DT,
                        "signed_yaw_rad": float(yaw_delta),
                        "signed_coverage_dir": float(coverage),
                        "forward_displacement_m": fwd_disp,
                        "left_displacement_m": lat_disp,
                        "path_len_m": path_len_active,
                        "radius_estimate_m": active_radius_est,
                        "arc_points": [list(p) for p in arc_points],
                        "delivered_hist": [list(x) for x in delivered_hist],
                        "command_first_tick": command_first_tick,
                        "command_last_tick": int(self.s.tick),
                    }
                    reached_stop = True
            elif kind == "inplace_turn":
                sign = -1.0 if seg["direction"] == "cw" else 1.0
                coverage = sign * yaw_delta
                target_cov = abs(math.radians(float(seg["angle_deg"])))
                disp_norm = float(torch.linalg.norm(dxy).item())
                max_disp = max(max_disp, disp_norm)
                m.update({"coverage_rad": coverage, "coverage_deg": math.degrees(coverage),
                          "inplace_translation_m": disp_norm, "max_inplace_displacement_m": max_disp})
                if coverage >= target_cov - float(seg.get("stop_lead_rad", 0.16)):
                    stop_info = {"reason": "target_reached", "active_ticks": active_ticks,
                                 "stop_coverage_rad": coverage,
                                 "stop_elapsed_s": active_ticks * CONTROL_DT}
                    reached_stop = True
            elif kind == "pivot":
                sign = -1.0 if seg["direction"] == "cw" else 1.0
                coverage = sign * yaw_delta
                target_cov = abs(math.radians(float(seg["angle_deg"])))
                pxy = torch.as_tensor(self._pivot_xy(st_new, pivot_local), dtype=torch.float32,
                                      device=self.s.device)
                drift = float(torch.linalg.norm(pxy - seg_pivot_entry).item())
                max_pivot_drift = max(max_pivot_drift, drift)
                m.update({"coverage_rad": coverage, "coverage_deg": math.degrees(coverage),
                          "pivot_drift_m": drift, "max_pivot_drift_m": max_pivot_drift})
                if coverage >= target_cov - float(seg.get("stop_lead_rad", 0.12)):
                    stop_info = {"reason": "target_reached", "active_ticks": active_ticks,
                                 "stop_coverage_rad": coverage,
                                 "stop_elapsed_s": active_ticks * CONTROL_DT}
                    reached_stop = True
            last_metrics = dict(m)
            if timed:
                self._arc_trace_vals = {
                    "arc_active_ticks": float(active_ticks),
                    "arc_signed_yaw": float(yaw_delta),
                    "arc_forward_m": float(m.get("forward_displacement_m", 0.0)),
                    "arc_fit_radius": float("nan"),
                }
            # fall / safety observation
            fall_res, sf, sig, fatal_names = self._observe_fall_tick(st_new, "WALK", intentional_pose=False)
            walk_bad = (sf["nonfinite"] or sf["severe_base_head"] or sf["severe_leg"]
                        or sf["severe_impact"] or sf["out_of_arena_low_z"] or sf["out_of_arena_high_z"]
                        or sf["wall_or_fence_contact"] or sf["base_contact"] or sf["fall"])
            self.trace_tick(st_new, values={
                "gate_accept": float(not walk_bad), "cmd_vx": target_twist[0],
                "cmd_vy": target_twist[1], "cmd_wz": target_twist[2],
                "deliv_vx": deliv[0], "deliv_vy": deliv[1], "deliv_wz": deliv[2],
                "yaw_unwrapped": yaw_unwrapped,
                "seg_metric_a": float(m.get("progress_m", m.get("coverage_rad", 0.0))),
                "seg_metric_b": float(m.get("cross_track_m", m.get("radius_estimate_m", m.get("pivot_drift_m", 0.0)))),
                "seg_metric_c": float(m.get("pivot_drift_m", m.get("inplace_translation_m", m.get("path_len_m", 0.0)))),
                **self._base_trace_vals_r12(),
            }, vectors={"requested_target": tgt,
                        "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
            st = st_new
            prev_xy = cur_xy.clone()
            if fatal_names:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="WALK", segment=label, safety=sf,
                           fatal_names=fatal_names, metrics=m, outcome=OUTCOME_TERMINAL_UNSAFE)
                self.segments.append({
                    "skill": "WALK", "segment": label, "kind": kind, "success": False,
                    "failure_cause": "terminal_safety_violation",
                    "duration_s": active_ticks * CONTROL_DT, "metrics": m,
                    "safety": sf, "fatal_names": fatal_names, "outcome": OUTCOME_TERMINAL_UNSAFE,
                })
                return OUTCOME_TERMINAL_UNSAFE, st, {
                    "cause": f"walk_terminal_safety:{label}", "fatal_names": fatal_names,
                    "sf": sf, "metrics": m, "segment": label}
            if fall_res.get("triggered"):
                self.subphase = "FAILED"
                nominal = None
                if kind == "straight":
                    nominal = float(seg.get("target_m", 0.0)) - float(m.get("progress_m", 0.0))
                elif kind == "timed_circle":
                    nominal = (window_ticks - active_ticks) * CONTROL_DT
                elif kind in ("inplace_turn", "pivot"):
                    nominal = math.radians(float(seg["angle_deg"])) - float(m.get("coverage_rad", 0.0))
                self.event("walk_interrupted_by_recoverable_fall", segment=label, kind=kind,
                           fall_evidence=fall_res.get("evidence"), fall_detector=fall_res,
                           metrics=m, interrupted_command=target_twist)
                self.segments.append({
                    "skill": "WALK", "segment": label, "kind": kind, "success": False,
                    "failure_cause": "recoverable_fall", "duration_s": active_ticks * CONTROL_DT,
                    "metrics": m, "fall_evidence": fall_res.get("evidence"),
                    "fall_detector": fall_res, "interrupted": True,
                    "completion_claimed": False, "outcome": OUTCOME_RECOVERABLE_FALL,
                })
                return OUTCOME_RECOVERABLE_FALL, st, {
                    "fall_detector": fall_res, "fall_evidence": fall_res.get("evidence"),
                    "signals": sig, "metrics": m, "interrupted_skill": "WALK",
                    "interrupted_segment": label, "interrupted_kind": kind,
                    "interrupted_command": target_twist,
                    "nominal_remaining": nominal, "active_ticks": active_ticks}
            # nonfall walk safety (base contact); allow only while fall candidate is debouncing
            if walk_bad and not fall_res.get("candidate", False):
                self.subphase = "FAILED"
                self.event("safety_violation", phase="WALK", segment=label, safety=sf, metrics=m,
                           outcome=OUTCOME_TERMINAL_UNSAFE)
                self.segments.append({
                    "skill": "WALK", "segment": label, "kind": kind, "success": False,
                    "failure_cause": "safety_violation",
                    "duration_s": active_ticks * CONTROL_DT, "metrics": m, "safety": sf,
                    "outcome": OUTCOME_TERMINAL_UNSAFE,
                })
                return OUTCOME_TERMINAL_UNSAFE, st, {"cause": f"walk_safety_violation:{label}",
                                                     "sf": sf, "metrics": m}
            if reached_stop:
                break
        # ---------------- zero-command brake / inter-segment pause
        self.subphase = "BRAKE"
        ad.update_command([0.0, 0.0, 0.0], self.make_walk_state(st))
        brake_cfg = walk_prot["between_segment_zero"]
        brake_max_ticks = int(round(float(brake_cfg["max_wait_s"]) / CONTROL_DT))
        brake_ticks = 0
        brake_stop = None
        while True:
            if self.check_episode_deadline() or self._check_global_cap():
                self.subphase = "FAILED"
                self.event("episode_deadline", phase="WALK_BRAKE", segment=label)
                return OUTCOME_BENIGN_TIMEOUT, st, {"cause": "episode_or_global_cap_walk_brake",
                                                    "segment": label}
            v15 = self.make_walk_state(st)
            tgt = ad.infer(v15)
            deliv = ad.delivered()[0].detach().cpu().numpy().tolist()
            speed_now = float(torch.linalg.norm(st["root_lin_vel_w"]).item())
            if brake_ticks > 0 and (abs(deliv[0]) + abs(deliv[1]) + abs(deliv[2]) <= 1e-6
                                    and speed_now <= float(brake_cfg["speed_threshold_mps"])):
                brake_stop = {"reason": "low_speed_delivered_zero", "brake_ticks": brake_ticks,
                              "elapsed_s": brake_ticks * CONTROL_DT}
                break
            if brake_ticks >= brake_max_ticks:
                brake_stop = {"reason": "brake_timeout", "brake_ticks": brake_ticks,
                              "elapsed_s": brake_ticks * CONTROL_DT, "speed": speed_now}
                break
            st_new = self.s.step(tgt)
            if float(st_new["abi_max_abs_err"]) > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", phase="WALK_BRAKE", error=float(st_new["abi_max_abs_err"]))
                return OUTCOME_NUMERICAL_INFRA, st_new, {"cause": "abi_mismatch_walk_brake",
                                                         "error": float(st_new["abi_max_abs_err"])}
            brake_ticks += 1
            new_raw = yaw_from_quat_np(st_new["root_quat_w"][0].detach().cpu().numpy())
            yaw_unwrapped = yaw_unwrapped + wrap_angle(new_raw - prev_yaw_raw)
            prev_yaw_raw = new_raw
            yaw_raw = new_raw
            cur_xy = st_new["local_pos"][0, :2]
            step_len = float(torch.linalg.norm(cur_xy - prev_xy).item())
            path_len_active += step_len
            fall_res_b, sf_b, sig_b, fatal_b = self._observe_fall_tick(st_new, "WALK", intentional_pose=False)
            self.trace_tick(st_new, values={
                "gate_accept": 0.0, "cmd_vx": 0.0, "cmd_vy": 0.0, "cmd_wz": 0.0,
                "deliv_vx": deliv[0], "deliv_vy": deliv[1], "deliv_wz": deliv[2],
                "yaw_unwrapped": yaw_unwrapped,
                **self._base_trace_vals_r12(),
            }, vectors={"requested_target": tgt,
                        "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
            st = st_new
            prev_xy = cur_xy.clone()
            if fatal_b:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="WALK_BRAKE", segment=label, safety=sf_b,
                           fatal_names=fatal_b, outcome=OUTCOME_TERMINAL_UNSAFE)
                self.segments.append({
                    "skill": "WALK", "segment": label, "kind": kind, "success": False,
                    "failure_cause": "terminal_safety_violation_during_brake",
                    "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                    "safety": sf_b, "fatal_names": fatal_b, "outcome": OUTCOME_TERMINAL_UNSAFE,
                })
                return OUTCOME_TERMINAL_UNSAFE, st, {
                    "cause": f"walk_brake_terminal_safety:{label}", "fatal_names": fatal_b,
                    "sf": sf_b, "segment": label}
            if fall_res_b.get("triggered"):
                self.subphase = "FAILED"
                self.event("walk_brake_interrupted_by_recoverable_fall", segment=label,
                           fall_evidence=fall_res_b.get("evidence"), fall_detector=fall_res_b)
                self.segments.append({
                    "skill": "WALK", "segment": label, "kind": kind, "success": False,
                    "failure_cause": "recoverable_fall_during_brake",
                    "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                    "fall_evidence": fall_res_b.get("evidence"), "fall_detector": fall_res_b,
                    "interrupted": True, "completion_claimed": False,
                    "outcome": OUTCOME_RECOVERABLE_FALL,
                })
                return OUTCOME_RECOVERABLE_FALL, st, {
                    "fall_detector": fall_res_b, "fall_evidence": fall_res_b.get("evidence"),
                    "signals": sig_b, "interrupted_skill": "WALK",
                    "interrupted_segment": label, "interrupted_kind": kind,
                    "interrupted_command": target_twist, "nominal_remaining": None,
                    "phase": "WALK_BRAKE"}
            sf_bad_nonfall = bool((sf_b["base_contact"] or sf_b["nonfinite"] or sf_b["severe_base_head"]
                                   or sf_b["severe_leg"] or sf_b["severe_impact"]
                                   or sf_b["out_of_arena_low_z"] or sf_b["out_of_arena_high_z"]
                                   or sf_b["wall_or_fence_contact"]) and not fall_res_b.get("candidate", False))
            if sf_bad_nonfall:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="WALK_BRAKE", segment=label, safety=sf_b,
                           outcome=OUTCOME_TERMINAL_UNSAFE)
                self.segments.append({"skill": "WALK", "segment": label, "kind": kind,
                                      "success": False, "failure_cause": "safety_violation_during_brake",
                                      "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                                      "safety": sf_b, "outcome": OUTCOME_TERMINAL_UNSAFE})
                return OUTCOME_TERMINAL_UNSAFE, st, {"cause": f"walk_brake_safety_violation:{label}"}
        # ---------------- final segment evaluation
        total_duration = (self.s.tick - seg_start_tick) * CONTROL_DT
        closure_m = float(torch.linalg.norm(st["local_pos"][0, :2] - entry_pos).item())
        final_yaw_delta = float(yaw_unwrapped - entry_yaw_unwrapped)
        if timed and arc_window is not None:
            fit = _fit_circle_points(arc_window["arc_points"])
            dh = np.asarray(arc_window["delivered_hist"], dtype=np.float64).reshape(-1, 3)
            dur = float(arc_window["active_duration_s"])
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            arc_metrics = {
                "active_ticks": int(arc_window["active_ticks"]),
                "active_duration_s": dur,
                "signed_yaw_rad": float(arc_window["signed_yaw_rad"]),
                "signed_yaw_delta_rad": float(arc_window["signed_yaw_rad"]),
                "coverage_rad": float(arc_window["signed_yaw_rad"]),
                "coverage_deg": math.degrees(float(arc_window["signed_yaw_rad"])),
                "forward_displacement_m": float(arc_window["forward_displacement_m"]),
                "left_displacement_m": float(arc_window["left_displacement_m"]),
                "path_len_m": float(arc_window["path_len_m"]),
                "radius_estimate_m": float(arc_window["radius_estimate_m"]),
                "mean_forward_speed_mps": float(arc_window["path_len_m"] / max(dur, 1e-9)),
                "mean_yaw_rate_radps": float(arc_window["signed_yaw_rad"] / max(dur, 1e-9)),
                "delivered_mean_vx_mps": float(dh[:, 0].mean()) if dh.size else float("nan"),
                "delivered_mean_vy_mps": float(dh[:, 1].mean()) if dh.size else float("nan"),
                "delivered_mean_wz_radps": float(dh[:, 2].mean()) if dh.size else float("nan"),
                "target_vx_mps": float(seg.get("vx_cmd_mps", speeds["circle_vx_mps"])),
                "target_wz_radps": float(seg.get("wz_cmd_radps", target_twist[2])),
                "fit_radius_m": float(fit["fit_radius_m"]),
                "fit_rms_residual_m": float(fit["fit_rms_residual_m"]),
                "fit_center_xy": fit.get("fit_center_xy"),
                "n_fit_points": fit.get("n_points"),
                "curvature_1_per_m": (1.0 / fit["fit_radius_m"]) if math.isfinite(fit["fit_radius_m"]) and fit["fit_radius_m"] > 0 else float("nan"),
                "radius_error_vs_cmd_m": abs(fit["fit_radius_m"] - float(seg.get("radius_m", 1.5))) if math.isfinite(fit["fit_radius_m"]) else float("nan"),
                "safety_ok": True,
                "command_first_tick": arc_window["command_first_tick"],
                "command_last_tick": arc_window["command_last_tick"],
                "effective_steady_duration_note": "window includes native source slew ramp from first command tick; expected values integrate ramp exactly",
            }
            seg_ok, seg_fail_reason, eval_info = evaluate_timed_arc(arc_metrics, seg, self.arc_cfg)
            arc_metrics["evaluation"] = eval_info
            arc_metrics["expected_signed_yaw_rad"] = eval_info["expected_signed_yaw_rad"]
            arc_metrics["expected_path_len_m"] = eval_info["expected_path_len_m"]
            arc_metrics["closure_m_after_brake"] = closure_m
            arc_metrics["total_yaw_delta_after_brake_rad"] = final_yaw_delta
            arc_metrics["total_duration_s"] = total_duration
            arc_metrics["stop"] = stop_info
            arc_metrics["brake"] = brake_stop
            arc_metrics["braking"] = True
            last_metrics = arc_metrics
            self._arc_trace_vals["arc_fit_radius"] = float(arc_metrics["fit_radius_m"])
        else:
            last_metrics = dict(last_metrics)
            last_metrics["closure_m"] = closure_m
            last_metrics["final_yaw_delta_rad"] = final_yaw_delta
            last_metrics["braking"] = True
            last_metrics["stop"] = stop_info
            last_metrics["brake"] = brake_stop
            seg_ok, seg_fail_reason = self._evaluate_walk_segment(
                seg, last_metrics, active_radius_est, max_cross, max_disp, max_pivot_drift,
                active_yaw_delta, final_yaw_delta, path_len_active, tol)
        seg_ev = {
            "skill": "WALK", "segment": label, "kind": kind,
            "success": bool(seg_ok), "failure_cause": seg_fail_reason,
            "active_duration_s": active_ticks * CONTROL_DT,
            "total_duration_s": total_duration,
            "entry_pos_local": entry_pos.detach().cpu().numpy().tolist(),
            "entry_yaw_rad": float(entry_yaw_raw),
            "final_pos_local": st["local_pos"][0].detach().cpu().numpy().tolist(),
            "final_yaw_rad": float(yaw_raw),
            "stop": stop_info, "brake": brake_stop,
            "metrics": last_metrics,
            "item_id": item_id,
            "outcome": OUTCOME_SUCCESS if seg_ok else OUTCOME_BENIGN_TIMEOUT,
            "arc_window_timed": timed,
            "command_first_tick": command_first_tick if timed else None,
            "command_last_tick": (arc_window["command_last_tick"] if timed and arc_window else None),
        }
        self.segments.append(seg_ev)
        self.event("walk_segment_complete", **seg_ev)
        if not seg_ok:
            self.event("walk_segment_accuracy_failed", segment=label, reason=seg_fail_reason)
            self.subphase = "FAILED"
            return OUTCOME_BENIGN_TIMEOUT, st, {
                "cause": f"walk_segment_failed:{label}:{seg_fail_reason}",
                "segment": label, "failure_cause": seg_fail_reason,
                "metrics": last_metrics, "outcome": OUTCOME_BENIGN_TIMEOUT}
        self.subphase = "ACTIVE"
        return OUTCOME_SUCCESS, st, seg_ev

    # ------------------------------------------------------------ incidents / retries / resumption
    def _create_incident(self, st: dict, interrupted_skill: str, pending_item: dict | None,
                         detail: dict, phase_at_detection: str | None = None) -> dict:
        self.incident_counter += 1
        inc_id = f"inc{self.incident_counter:03d}"
        fd = detail.get("fall_detector") or {}
        ev = detail.get("fall_evidence") or fd.get("evidence") or {}
        sig = detail.get("signals") or self._fall_signals(st)
        if not ev:
            ev = {"tilt_deg": sig["tilt_deg"], "root_height_m": sig["root_height_m"],
                  "loaded_paws": sig["loaded_paws"], "total_foot_vertical_fraction": sig["total_foot_vertical_fraction"],
                  "base_contact_force_n": sig["base_contact_force_n"], "lin_speed_mps": sig["lin_speed_mps"]}
        inc = {
            "incident_id": inc_id,
            "detected_tick": int(self.s.tick),
            "detected_time_s": float(self.s.tick * CONTROL_DT),
            "interrupted_skill": interrupted_skill,
            "interrupted_item": copy.deepcopy(pending_item),
            "phase_at_detection": phase_at_detection or interrupted_skill,
            "fall_evidence": copy.deepcopy(ev),
            "fall_detector_status": fd.get("status"),
            "fall_streak": fd.get("streak"),
            "fall_debounce_ticks": fd.get("debounce_ticks"),
            "all_measured_signals": copy.deepcopy(sig),
            "classification_before_wait": self._current_classification(st),
            "retry_entries_before_this_incident": int(self.retry_budget.entries),
            "retry_budget_max_total": int(self.retry_budget.max_total),
            "max_retriggered_recovery_cycles": int(self.retry_budget.max_retriggered),
            "fatal_ever_at_detection": list(self.fatal_ever),
            "fatal_terminal_cleared": False,
            "resume_after_recovery_planned": True,
        }
        self.incidents.append(inc)  # append-only immutable incident record
        self.event("fall_incident_recorded", incident_id=inc_id,
                   interrupted_skill=interrupted_skill,
                   interrupted_item_id=(pending_item or {}).get("id"),
                   fall_evidence=inc["fall_evidence"],
                   retry_entries_before=self.retry_budget.entries,
                   retry_budget_max_total=self.retry_budget.max_total)
        return inc

    def _append_followup(self, incident_id: str, kind: str, data: dict):
        rec = {"incident_id": incident_id, "tick": int(self.s.tick),
               "time_s": float(self.s.tick * CONTROL_DT), "kind": kind, "data": copy.deepcopy(data)}
        self.incident_followups.append(rec)
        self.event("incident_followup", incident_id=incident_id, followup_kind=kind,
                   followup_data=data)

    def _log_recovery_entry(self, entry_index: int, initial_planned: bool, pending_item: dict | None,
                            cls: dict, incident_id: str | None, reason: str):
        rec = {
            "entry_index": int(entry_index), "tick": int(self.s.tick),
            "time_s": float(self.s.tick * CONTROL_DT),
            "initial_planned": bool(initial_planned),
            "retriggered_index": int(max(0, entry_index - self.retry_budget.initial_planned)),
            "retry_budget_max_total": int(self.retry_budget.max_total),
            "max_retriggered_cycles": int(self.retry_budget.max_retriggered),
            "reason": reason, "incident_id": incident_id,
            "pending_item_id": (pending_item or {}).get("id"),
            "actual_class_current_state": cls.get("actual_class"),
            "classification": copy.deepcopy(cls),
        }
        self.recovery_entries.append(rec)
        self.event("recovery_cycle_entry", **rec)

    def _start_recovery_chain(self, st: dict, pending_item: dict | None, incident_id: str | None,
                              pending_reason: str = "initial_planned_recovery"):
        """Loop bounded recovery entries -> stabilize -> STAND P4, handling timeouts/falls inside."""
        cur_incident = incident_id
        while True:
            if self.fatal_ever:
                return OUTCOME_TERMINAL_UNSAFE, st, {
                    "cause": "fatal_episode_flag_present_cannot_enter_recovery",
                    "fatal_ever": list(self.fatal_ever), "incident_id": cur_incident}
            if not self.retry_budget.can_enter():
                self.event("retry_limit_exhausted", incident_id=cur_incident,
                           entries=self.retry_budget.entries, max_total=self.retry_budget.max_total,
                           max_retriggered=self.retry_budget.max_retriggered)
                self.segments.append({
                    "skill": "RETRY_BUDGET", "success": False,
                    "failure_cause": "retry_limit_exhausted",
                    "entries": self.retry_budget.entries,
                    "max_total_entries": self.retry_budget.max_total,
                    "max_retriggered_cycles": self.retry_budget.max_retriggered,
                    "outcome": OUTCOME_RETRY_EXHAUSTED,
                })
                return OUTCOME_RETRY_EXHAUSTED, st, {
                    "cause": "retry_limit_exhausted",
                    "entries_used": self.retry_budget.entries,
                    "max_total_entries": self.retry_budget.max_total,
                    "max_retriggered_cycles": self.retry_budget.max_retriggered,
                    "incident_id": cur_incident}
            cls = self._current_classification(st)
            safe_now_phase = bool(cls.get("phase_safe_now", False) and not self.fatal_ever)
            latch = bool(cls.get("valid_start", False) and safe_now_phase)
            self.phase_ctx = {"latch": latch, "entry_index": int(self.retry_budget.entries) + 1}
            if not latch:
                self.event("recovery_start_invalid_or_unsafe", incident_id=cur_incident,
                           classification=cls, phase_safe_now=safe_now_phase,
                           fatal_ever=list(self.fatal_ever))
                return OUTCOME_BENIGN_TIMEOUT, st, {
                    "cause": "invalid_or_unsafe_recovery_start",
                    "classification": cls, "incident_id": cur_incident,
                    "unsupported_recovery_start": True}
            entry_idx = self.retry_budget.record_entry()
            self.phase_ctx["entry_index"] = entry_idx
            initial_planned_entry = bool(entry_idx <= self.retry_budget.initial_planned)
            self._log_recovery_entry(entry_idx, initial_planned_entry, pending_item, cls,
                                     cur_incident, pending_reason)
            out_r, st_r, det_r = self.run_recover_r12(st, entry_idx, cls, cur_incident)
            if out_r == OUTCOME_BENIGN_TIMEOUT and det_r.get("recovery_timeout_admissible"):
                self._append_followup(cur_incident or f"entry{entry_idx}", "recovery_timeout_admissible", {
                    "entry_index": entry_idx, "reason": det_r.get("cause"),
                    "flag_tick_counts": det_r.get("flag_tick_counts"),
                    "classification": det_r.get("current_classification"),
                    "retry_remaining": self.retry_budget.remaining_total(),
                })
                self.event("recovery_timeout_retry_decision", entry_index=entry_idx,
                           retry_remaining=self.retry_budget.remaining_total(),
                           admissible_timeout=True)
                if not self.retry_budget.can_enter():
                    continue  # top loop emits retry_limit_exhausted
                w_out, st_w, w_det = self._wait_for_admissible_recovery_start(
                    st_r, cur_incident or f"entry{entry_idx}")
                self._append_followup(cur_incident or f"entry{entry_idx}", "wait_after_recovery_timeout", {
                    "outcome": w_out, "detail": w_det})
                if w_out != OUTCOME_SUCCESS:
                    return w_out, st_w, w_det
                self._record_fatal([])
                st = st_w
                pending_reason = "retry_after_recovery_timeout_in_admissible_fallen_orientation"
                continue
            if out_r != OUTCOME_SUCCESS:
                if out_r in (OUTCOME_TERMINAL_UNSAFE, OUTCOME_NUMERICAL_INFRA):
                    self._record_fatal([str(k) for k, v in (det_r.get("flag_tick_counts") or {}).items() if v])
                return out_r, st_r, det_r
            # recovery succeeded -> stabilize (R1.1 gate unchanged)
            rec_actor = det_r.get("actor")
            if rec_actor is None:
                rec_actor = self.adapters["recover"][det_r.get("actual_class", cls["actual_class"])]
            out_s, st_s, det_s = self.run_stabilize_r12(st_r, rec_actor, entry_idx, cur_incident)
            if out_s == OUTCOME_RECOVERABLE_FALL:
                inc2 = self._create_incident(st_s, "STABILIZE", pending_item, det_s, "STABILIZE")
                self._append_followup(inc2["incident_id"], "stabilize_fall_wait_started", {
                    "entry_index": entry_idx, "fall_evidence": det_s.get("fall_evidence")})
                w_out, st_w, w_det = self._wait_for_admissible_recovery_start(st_s, inc2["incident_id"])
                self._append_followup(inc2["incident_id"], "wait_result_after_stabilize_fall", {
                    "outcome": w_out, "detail": w_det})
                if w_out != OUTCOME_SUCCESS:
                    return w_out, st_w, w_det
                cur_incident = inc2["incident_id"]
                st = st_w
                pending_reason = "retry_after_recoverable_fall_during_stabilize"
                continue
            if out_s != OUTCOME_SUCCESS:
                if out_s in (OUTCOME_TERMINAL_UNSAFE, OUTCOME_NUMERICAL_INFRA):
                    self._record_fatal(list((det_s.get("fatal_names") or [])))
                return out_s, st_s, det_s
            # stabilized -> KEEP_POSE(STAND) with main P4 guard
            self._keep_active = False
            self._walk_entered = False
            stand_seg = self._stand_p4_seg("recovery_stand_ready", 0.5, self.p4_cfg["timeout_s"])
            max_stand_retries = int(self.retry_cfg.get("pose_stand_timeout_retries", 0))
            stand_retries_used = 0
            stand_attempt = 0
            while True:
                stand_attempt += 1
                out_p, st_p, det_p = self.run_pose_segment_r12(
                    st_s if stand_attempt == 1 else st_p, stand_seg, "RECOVER",
                    enter=(stand_attempt == 1), p4_guard=True,
                    item_id=("recovery_stand_ready" if stand_attempt == 1
                             else f"recovery_stand_retry{stand_attempt - 1}"))
                if out_p == OUTCOME_BENIGN_TIMEOUT and isinstance(det_p, dict) and det_p.get("not_a_fall"):
                    sf_t = self.base_safety_flags(st_p)
                    safe_timeout = bool(st_p["state_finite"][0].item() and not self._fatal_names_from_sf(sf_t)
                                        and not sf_t.get("fall", False) and not self.fatal_ever
                                        and self._phase_safe_now(st_p))
                    if safe_timeout and stand_retries_used < max_stand_retries:
                        stand_retries_used += 1
                        self.stand_retry_count += 1
                        self.event("stand_timeout_bounded_retry", entry_index=entry_idx,
                                   incident_id=cur_incident, stand_attempt=stand_attempt,
                                   retries_used=stand_retries_used,
                                   max_retries=max_stand_retries,
                                   reason=det_p.get("cause"), safe_timeout=True,
                                   policy=self.retry_cfg.get("pose_stand_timeout_retry_policy"),
                                   state_tilt_deg=self._fall_signals(st_p)["tilt_deg"],
                                   state_finite=True)
                        self._append_followup(cur_incident or f"entry{entry_idx}",
                                              "stand_timeout_bounded_retry", {
                                                  "entry_index": entry_idx,
                                                  "stand_attempt": stand_attempt,
                                                  "retries_used": stand_retries_used,
                                                  "timeout_cause": det_p.get("cause"),
                                                  "state_tilt_deg": self._fall_signals(st_p)["tilt_deg"],
                                                  "policy": self.retry_cfg.get("pose_stand_timeout_retry_policy")})
                        continue
                break
            if out_p == OUTCOME_RECOVERABLE_FALL:
                inc3 = self._create_incident(st_p, "KEEP_POSE", pending_item, det_p, "KEEP_POSE")
                self._append_followup(inc3["incident_id"], "recovery_stand_fall_wait_started", {
                    "entry_index": entry_idx, "fall_evidence": det_p.get("fall_evidence")})
                w_out, st_w, w_det = self._wait_for_admissible_recovery_start(st_p, inc3["incident_id"])
                self._append_followup(inc3["incident_id"], "wait_result_after_stand_fall", {
                    "outcome": w_out, "detail": w_det})
                if w_out != OUTCOME_SUCCESS:
                    return w_out, st_w, w_det
                cur_incident = inc3["incident_id"]
                st = st_w
                pending_reason = "retry_after_recoverable_fall_during_recovery_stand"
                continue
            self._keep_active = True
            self._walk_entered = False
            if out_p != OUTCOME_SUCCESS:
                return out_p, st_p, det_p
            self._append_followup(cur_incident or f"entry{entry_idx}", "recovery_chain_success", {
                "entry_index": entry_idx, "classification_at_start": cls,
                "stabilize_duration_s": (det_s or {}).get("switch", {}).get("switch_time_s_from_stabilize") if isinstance(det_s, dict) else None,
                "stand_p4_dwell_ticks": (det_p or {}).get("dwell_ticks"),
                "stand_contact_count": (det_p or {}).get("contact_count"),
                "stand_loaded_paws": (det_p or {}).get("loaded_paws"),
            })
            self.event("recovery_chain_stand_ready", entry_index=entry_idx,
                       incident_id=cur_incident, classification_at_start=cls,
                       phase_local_latch=bool(self.phase_ctx.get("latch", False)))
            return OUTCOME_SUCCESS, st_p, {
                "stand_fulfilled": True, "entry_index": entry_idx,
                "classification_at_start": cls, "incident_id": cur_incident,
                "stabilize_detail": det_s, "stand_detail": det_p,
                "phase_local_latch": bool(self.phase_ctx.get("latch", False))}

    def _handle_recoverable_fall(self, st: dict, pending_item: dict, detail: dict,
                                 interrupted_skill: str):
        inc = self._create_incident(st, interrupted_skill, pending_item, detail, interrupted_skill)
        inc_id = inc["incident_id"]
        w_out, st_w, w_det = self._wait_for_admissible_recovery_start(st, inc_id)
        self._append_followup(inc_id, "wait_for_admissible_result", {
            "outcome": w_out, "detail": w_det})
        if w_out != OUTCOME_SUCCESS:
            return w_out, st_w, {"cause": w_det.get("cause"), "incident_id": inc_id,
                                 "wait_detail": w_det}
        self._append_followup(inc_id, "classification_after_wait", {
            "classification": w_det.get("classification"),
            "wait_ticks": w_det.get("wait_ticks"), "wait_duration_s": w_det.get("wait_duration_s"),
            "hold_target": w_det.get("hold_target")})
        cls_after = w_det.get("classification")
        self.event("recovery_dispatch_after_wait", incident_id=inc_id,
                   actual_class_current_state=cls_after.get("actual_class") if cls_after else None,
                   classification=cls_after,
                   retry_entries_before=self.retry_budget.entries,
                   retry_remaining=self.retry_budget.remaining_total())
        out, st2, det2 = self._start_recovery_chain(
            st_w, pending_item, inc_id,
            pending_reason="automatic_retry_after_recoverable_fall")
        self._append_followup(inc_id, "recovery_chain_result", {
            "outcome": out, "stand_fulfilled": bool(det2.get("stand_fulfilled")) if isinstance(det2, dict) else False,
            "entry_index": (det2 or {}).get("entry_index") if isinstance(det2, dict) else None,
            "cause": (det2 or {}).get("cause") if isinstance(det2, dict) else None,
            "retry_entries_now": self.retry_budget.entries,
            "retry_remaining_now": self.retry_budget.remaining_total(),
        })
        return out, st2, {"incident_id": inc_id, "chain_detail": det2,
                          "classification_after_wait": cls_after}

    # ------------------------------------------------------------ scenario execution
    def _initial_snapshot_r12(self, st, case, scenario, initial_class):
        return {
            "case_id": case.get("case_id"), "scenario": scenario,
            "requested_pose": case.get("pose"), "actual_class": initial_class,
            "start_valid": bool(st.get("start_valid", True)),
            "initial_admissible": bool(st.get("initial_admissible", True)),
            "classification": st.get("start_classification"),
            "initial_q_rad": st["joint_pos"][0].detach().cpu().numpy().tolist(),
            "initial_quat_xyzw": st["root_quat_w"][0].detach().cpu().numpy().tolist(),
            "initial_pos_local": st["local_pos"][0].detach().cpu().numpy().tolist(),
            "initial_lin_vel_w": st["root_lin_vel_w"][0].detach().cpu().numpy().tolist(),
            "initial_ang_vel_b": st["root_ang_vel_b"][0].detach().cpu().numpy().tolist(),
            "initial_foot_forces": st["foot_force_w"][0].detach().cpu().numpy().tolist(),
            "initial_com_xy_local": st["com_xy_local"][0].detach().cpu().numpy().tolist(),
            "friction_requested": case.get("friction"), "friction_readback": st.get("friction_readback"),
            "settle_ticks": case.get("settle_ticks"), "case": case,
        }

    def _make_walk_items(self):
        out = []
        for seg in self.prot["walk"]["segments"]:
            sg = copy.deepcopy(seg)
            out.append({"kind": "walk_segment", "id": sg["label"], "seg": sg, "attempts": 0})
        return out

    def _make_pose_items(self, seg_defs, phase_label, p4_default=False):
        out = []
        for s in seg_defs:
            sg = copy.deepcopy(s)
            is_p4 = bool(sg.get("require_ready_for_walk", False) or p4_default)
            out.append({"kind": "pose", "id": sg["id"], "seg": sg, "p4_guard": is_p4,
                        "phase_label": phase_label, "attempts": 0})
        return out

    def run_scenario(self, case: dict, opts: dict | None = None) -> dict:
        opts = opts or {}
        scenario = opts.get("scenario") or case.get("scenario") or "A_compact"
        self.episode_case = case
        t0_wall = time.monotonic()
        self.fall_detector.reset()
        self.incidents = []; self.incident_followups = []; self.incident_counter = 0
        self.fatal_ever = []; self.recovery_entries = []; self.resume_log = []
        self.failure_list = []; self.item_history = []; self.item_final_ok = {}
        self.strict_ok = True
        self.stand_retry_count = 0
        self.phase_ctx = {"latch": False, "entry_index": 0}
        self._keep_active = False; self._walk_entered = False
        self._wait_ticks_total = 0; self._arc_trace_vals = {}; self._p4_trace_vals = {}; self._fall_trace_vals = {}
        final_outcome = OUTCOME_SUCCESS
        fail_cause = None
        queue = []
        pending_stand_item = None
        initial_class = None
        if scenario in ("A_compact",):
            st = self.s.reset_standing(root_z=0.30, yaw=0.0, settle_ticks=40, friction=1.0)
            initial_class = "upright"
            self.skill = "NONE"; self.subphase = "INIT"; self.segment_label = ""
            self.trace_tick(st, values={"gate_accept": 0.0})
            self.initial_snapshot = self._initial_snapshot_r12(st, case, scenario, initial_class)
            self.event("upright_reset_physically_settled", initial_state=self.initial_snapshot)
            self.retry_budget = RetryBudget(
                initial_planned_recovery_count=int(self.retry_cfg.get("initial_planned_recovery_count_upright", 0)),
                max_retriggered=int(self.retry_cfg.get("max_retriggered_recovery_cycles", 2)))
            pose_defs = self._pose_defs_r12(self.prot["tests"]["A_compact"]["pose_sequence"])
            final_defs = self._pose_defs_r12(self.prot["tests"]["A_compact"]["final_pose_sequence"])
            pose_items = self._make_pose_items(pose_defs, "RESET")
            for it in pose_items:
                if it["p4_guard"]:
                    it["phase_label"] = "RESET"
            walk_items = self._make_walk_items()
            final_items = self._make_pose_items(final_defs, "WALK")
            queue = pose_items + walk_items + final_items
            script_items = len(queue)
        elif scenario in ("B_learned", "C_direct"):
            st = self.s.reset_fallen_request(case)
            initial_class = st["start_classification"]["actual_class"]
            self.skill = "NONE"; self.subphase = "INIT"; self.segment_label = ""
            self.trace_tick(st, values={"gate_accept": 0.0})
            self.initial_snapshot = self._initial_snapshot_r12(st, case, scenario, initial_class)
            self.event("reset_classified", actual_class=initial_class,
                       requested_pose=case.get("pose"),
                       requested_matches_actual=(initial_class == case.get("pose")),
                       classification=st["start_classification"],
                       start_valid=bool(st["start_valid"]),
                       initial_admissible=bool(st["initial_admissible"]),
                       friction=st.get("friction_readback"), settle_ticks=case.get("settle_ticks"))
            if scenario == "C_direct":
                self.event("direct_comparator_label",
                           label="DIRECT COMPARATOR / NOT ALL-LEARNED",
                           note="v16 procedural C15 stabilizer only in this C comparator; never used in B/main chain")
            if not st["start_valid"]:
                final_outcome = OUTCOME_BENIGN_TIMEOUT
                fail_cause = "invalid_start"
                self.failure_list.append({"cause": fail_cause, "kind": "initial_reset"})
                self.strict_ok = False
            else:
                self.retry_budget = RetryBudget(
                    initial_planned_recovery_count=int(self.retry_cfg.get("initial_planned_recovery_count_starting_fallen", 1)),
                    max_retriggered=int(self.retry_cfg.get("max_retriggered_recovery_cycles", 2)))
                stand_id = "B_pose_stand_ready" if scenario == "B_learned" else "C_pose_stand_ready"
                stand_seg = self._stand_p4_seg(stand_id, 0.5, self.p4_cfg["timeout_s"])
                pending_stand_item = {"kind": "pose", "id": stand_id, "seg": stand_seg,
                                      "p4_guard": True, "phase_label": "STABILIZE", "attempts": 1}
                # Initial planned recovery->stabilize->STAND/P4 chain; task pointer held at STAND/first next command.
                out0, st, det0 = self._start_recovery_chain(
                    st, pending_stand_item, "initial_planned",
                    pending_reason="initial_planned_recovery_starting_fallen")
                self._append_followup("initial_planned", "initial_chain_result", {
                    "outcome": out0, "stand_fulfilled": bool((det0 or {}).get("stand_fulfilled")),
                    "entry_index": (det0 or {}).get("entry_index"),
                    "cause": (det0 or {}).get("cause")})
                if out0 != OUTCOME_SUCCESS:
                    final_outcome = out0
                    fail_cause = (det0 or {}).get("cause") or f"initial_chain_failed:{out0}"
                    self.failure_list.append({"cause": fail_cause, "kind": "initial_chain"})
                    self.strict_ok = False
                    self.item_final_ok[stand_id] = False
                else:
                    self.item_final_ok[stand_id] = True
                    self.event("initial_recovery_stabilize_stand_chain_complete",
                               stand_id=stand_id, classification_at_start=(det0 or {}).get("classification_at_start"))
                    walk_items = self._make_walk_items()
                    final_defs = self._pose_defs_r12(self.prot["tests"]["A_compact"]["final_pose_sequence"])
                    final_items = self._make_pose_items(final_defs, "WALK")
                    queue = walk_items + final_items
                    script_items = len(queue) + 1  # include initial stand pointer
        else:
            raise ValueError(f"unknown R1.2 scenario {scenario}")

        if not queue and final_outcome == OUTCOME_SUCCESS and scenario in ("B_learned", "C_direct"):
            # should never happen; walk items always present
            pass

        # ---------------- main item queue with task-pointer preservation + retries
        qi = 0
        script_items = script_items if 'script_items' in locals() else len(queue)
        while qi < len(queue) and final_outcome == OUTCOME_SUCCESS:
            item = queue[qi]
            item["attempts"] = int(item.get("attempts", 0)) + 1
            attempt = item["attempts"]
            if item["kind"] == "pose":
                enter = not self._keep_active
                out, st, det = self.run_pose_segment_r12(
                    st, item["seg"], item.get("phase_label", "WALK"), enter,
                    p4_guard=bool(item.get("p4_guard", False)), item_id=item["id"])
                self.item_history.append({"item_id": item["id"], "kind": "pose",
                                          "attempt": attempt, "outcome": out,
                                          "cause": (det or {}).get("cause") if isinstance(det, dict) else None,
                                          "tick": int(self.s.tick)})
                if out == OUTCOME_SUCCESS:
                    self._keep_active = True
                    self.item_final_ok[item["id"]] = True
                    self.event("script_item_complete", item_id=item["id"], kind="pose",
                               attempt=attempt)
                    qi += 1
                    continue
                if out == OUTCOME_RECOVERABLE_FALL:
                    out_h, st, det_h = self._handle_recoverable_fall(st, item, det, "KEEP_POSE")
                    if out_h != OUTCOME_SUCCESS:
                        final_outcome = out_h
                        fail_cause = (det_h.get("chain_detail") or {}).get("cause") if isinstance(det_h, dict) and isinstance(det_h.get("chain_detail"), dict) else (det_h or {}).get("cause")
                        fail_cause = fail_cause or f"recovery_after_fall_failed:{out_h}"
                        self.failure_list.append({"cause": fail_cause, "kind": "fall_recovery",
                                                  "item_id": item["id"]})
                        self.strict_ok = False
                        self.item_final_ok[item["id"]] = False
                        break
                    # Recovery ended in KEEP_POSE(STAND) with P4 ready
                    self._keep_active = True
                    self._walk_entered = False
                    if item.get("p4_guard", False):
                        rlog = {
                            "incident_id": (det_h or {}).get("incident_id"),
                            "pending_item": item["id"], "decision": "pending_standing_pointer_fulfilled_by_recovery_stand_p4_handover",
                            "interrupted_segment_completed": False,
                            "recovery_stand_segment_completed": True,
                            "reason": "task pointer for STAND/first walking entry completed by post-recovery KEEP_POSE(STAND)+P4; interrupted segment itself not claimed complete",
                        }
                        self.resume_log.append(rlog)
                        self.event("resume_pending_item", **rlog)
                        self.item_final_ok[item["id"]] = True
                        self.event("script_item_complete_after_retry_via_recovery_stand",
                                   item_id=item["id"], kind="pose")
                        qi += 1
                    else:
                        rdec = resume_decision(item, det)
                        rdec["incident_id"] = (det_h or {}).get("incident_id")
                        self.resume_log.append(rdec)
                        self.event("resume_pending_item", **rdec)
                        # keep same qi, reissue full pose command from actual standing state via update_command
                    continue
                if out == OUTCOME_BENIGN_TIMEOUT:
                    if bool(item.get("p4_guard", False)) and isinstance(det, dict) and det.get("not_a_fall"):
                        sf_t = self.base_safety_flags(st)
                        safe_timeout = bool(st["state_finite"][0].item()
                                            and not self._fatal_names_from_sf(sf_t)
                                            and not sf_t.get("fall", False)
                                            and not self.fatal_ever and self._phase_safe_now(st))
                        used = int(item.get("stand_timeout_retries_used", 0))
                        max_r = int(self.retry_cfg.get("pose_stand_timeout_retries", 0))
                        if safe_timeout and used < max_r:
                            item["stand_timeout_retries_used"] = used + 1
                            self.stand_retry_count += 1
                            self.event("stand_timeout_bounded_retry", item_id=item["id"],
                                       stand_attempt=attempt, retries_used=used + 1,
                                       max_retries=max_r, reason=det.get("cause"),
                                       safe_timeout=True,
                                       policy=self.retry_cfg.get("pose_stand_timeout_retry_policy"),
                                       state_tilt_deg=self._fall_signals(st)["tilt_deg"],
                                       state_finite=True)
                            # keep same qi; self._keep_active is True -> update_command reissues STAND
                            continue
                    self.strict_ok = False
                    cause = (det or {}).get("cause") if isinstance(det, dict) else None
                    cause = cause or f"pose_benign_timeout:{item['id']}"
                    self.failure_list.append({"cause": cause, "kind": "pose_timeout",
                                              "item_id": item["id"]})
                    self.item_final_ok[item["id"]] = False
                    self.event("script_item_failed", item_id=item["id"], kind="pose",
                               failure_cause=cause, outcome=out,
                               signaled_not_a_fall=bool((det or {}).get("not_a_fall")))
                    final_outcome = out
                    fail_cause = cause
                    break
                else:
                    self.strict_ok = False
                    self.item_final_ok[item["id"]] = False
                    cause = (det or {}).get("cause") if isinstance(det, dict) else f"pose_outcome:{out}"
                    self.failure_list.append({"cause": cause, "kind": "pose_terminal",
                                              "item_id": item["id"]})
                    final_outcome = out; fail_cause = cause or f"pose_outcome:{out}"
                    break
            else:  # walk_segment
                enter = not self._walk_entered
                out, st, det = self.run_walk_segment_r12(
                    st, item["seg"], enter, item_id=item["id"])
                self.item_history.append({"item_id": item["id"], "kind": "walk_segment",
                                          "attempt": attempt, "outcome": out,
                                          "cause": (det or {}).get("cause") if isinstance(det, dict) else None,
                                          "tick": int(self.s.tick)})
                if out == OUTCOME_SUCCESS:
                    self._walk_entered = True
                    self._keep_active = False
                    self.item_final_ok[item["id"]] = True
                    self.event("script_item_complete", item_id=item["id"], kind="walk_segment",
                               attempt=attempt)
                    qi += 1
                    continue
                if out == OUTCOME_RECOVERABLE_FALL:
                    out_h, st, det_h = self._handle_recoverable_fall(st, item, det, "WALK")
                    if out_h != OUTCOME_SUCCESS:
                        final_outcome = out_h
                        fail_cause = (det_h or {}).get("incident_id") and f"recovery_after_walk_fall_failed:{out_h}" or f"recovery_after_walk_fall_failed:{out_h}"
                        if isinstance(det_h, dict):
                            chain = det_h.get("chain_detail")
                            if isinstance(chain, dict) and chain.get("cause"):
                                fail_cause = chain.get("cause")
                            elif det_h.get("cause"):
                                fail_cause = det_h.get("cause")
                        self.failure_list.append({"cause": fail_cause, "kind": "fall_recovery",
                                                  "item_id": item["id"]})
                        self.strict_ok = False
                        self.item_final_ok[item["id"]] = False
                        break
                    # after recovery stand P4, WALK must re-enter fresh with prev target from actual applied target
                    self._keep_active = False
                    self._walk_entered = False
                    rdec = resume_decision(item, det)
                    rdec["incident_id"] = (det_h or {}).get("incident_id")
                    rdec["pending_walk_enter_fresh"] = True
                    self.resume_log.append(rdec)
                    self.event("resume_pending_item", **rdec)
                    # keep same qi -> reissue whole walk segment from actual post-recovery state
                    continue
                if out == OUTCOME_BENIGN_TIMEOUT:
                    self.strict_ok = False
                    cause = (det or {}).get("cause") if isinstance(det, dict) else None
                    cause = cause or f"walk_segment_benign_failure:{item['id']}"
                    self.failure_list.append({"cause": cause, "kind": "walk_segment_failure",
                                              "item_id": item["id"],
                                              "failure_cause": (det or {}).get("failure_cause") if isinstance(det, dict) else None})
                    self.event("script_item_failed", item_id=item["id"], kind="walk_segment",
                               failure_cause=cause, outcome=out)
                    self.item_final_ok[item["id"]] = False
                    if bool(opts.get("continue_walk_after_accuracy_failure", True)):
                        self.event("diagnostic_continue_after_walk_accuracy_failure",
                                   item_id=item["id"], failure_cause=cause,
                                   label="NOT STRICT SUCCESS; safe subsequent repertoire diagnostic")
                        qi += 1
                        continue
                    final_outcome = out; fail_cause = cause
                    break
                else:
                    self.strict_ok = False
                    self.item_final_ok[item["id"]] = False
                    cause = (det or {}).get("cause") if isinstance(det, dict) else f"walk_outcome:{out}"
                    self.failure_list.append({"cause": cause, "kind": "walk_terminal",
                                              "item_id": item["id"]})
                    final_outcome = out; fail_cause = cause or f"walk_outcome:{out}"
                    break

        script_all_items_done = bool(qi >= len(queue) and final_outcome == OUTCOME_SUCCESS)
        strict_success = bool(script_all_items_done and self.strict_ok and final_outcome == OUTCOME_SUCCESS)
        if final_outcome == OUTCOME_SUCCESS and not strict_success:
            final_outcome = OUTCOME_BENIGN_TIMEOUT
            fail_cause = fail_cause or "strict_script_failure"
        ok = bool(strict_success)
        if ok:
            self.skill = "END"; self.subphase = "END"
            try:
                self.event("episode_complete", success=True,
                           success_after_retry=bool(self.incidents),
                           flawed_episode=bool(self.incidents),
                           strict_script_completed=True)
            except Exception:
                pass
        else:
            self.subphase = "FAILED"; self.skill = "FAIL"
            self.event("episode_failed", cause=fail_cause or str(final_outcome),
                       outcome=final_outcome, strict_script_completed=False,
                       incidents=len(self.incidents), retry_entries=self.retry_budget.entries)
        arrays = self.trace.arrays()
        probes = self._finalize_probes(arrays)
        wall_s = time.monotonic() - t0_wall
        walk_segs = [s for s in self.segments if s.get("skill") == "WALK"]
        pose_segs = [s for s in self.segments if s.get("skill") == "KEEP_POSE"]
        self.r12_summary.update({
            "success_without_incidents": bool(ok and not self.incidents),
            "success_after_retry": bool(ok and bool(self.incidents)),
            "flawless_episode": bool(ok and not self.incidents),
            "flawed_episode_with_recovered_fall": bool(ok and bool(self.incidents)),
            "strict_script_completed": bool(ok),
            "repertoire_demonstrated": {
                "walk_segments_ok": sum(1 for x in walk_segs if x.get("success")),
                "walk_segments_total": len(walk_segs),
                "walk_segments_accuracy_ok": sum(1 for x in walk_segs
                                                 if x.get("success") or (x.get("outcome") == OUTCOME_SUCCESS)),
                "pose_segments_ok": sum(1 for x in pose_segs if x.get("success")),
                "pose_segments_total": len(pose_segs),
                "final_low_success": next((bool(x.get("success")) for x in pose_segs
                                           if x.get("segment") == "14_pose_low_final"), None),
                "short_arcs_ok": sum(1 for x in walk_segs if x.get("kind") == "timed_circle" and x.get("success")),
                "short_arcs_total": sum(1 for x in walk_segs if x.get("kind") == "timed_circle"),
            },
            "incidents_count": len(self.incidents),
            "stand_timeout_retries_used": int(self.stand_retry_count),
            "recovery_entries_total": int(self.retry_budget.entries),
            "initial_planned_recovery_count": int(self.retry_budget.initial_planned),
            "retriggered_recovery_cycles_used": int(self.retry_budget.retriggered_used()),
            "max_retriggered_recovery_cycles": int(self.retry_budget.max_retriggered),
            "max_total_recovery_entries": int(self.retry_budget.max_total),
            "retry_limit_exhausted": bool(final_outcome == OUTCOME_RETRY_EXHAUSTED),
            "failure_list": copy.deepcopy(self.failure_list),
            "item_history": copy.deepcopy(self.item_history),
            "item_final_ok": copy.deepcopy(self.item_final_ok),
            "script_items_total": int(script_items),
            "script_items_final_ok": int(sum(1 for v in self.item_final_ok.values() if v)),
            "fatal_ever": list(self.fatal_ever),
            "final_outcome": final_outcome,
            "p4_guard_main": "source_v15_p4_25ticks_8s_no_four_paw_requirement",
            "arc_compact": copy.deepcopy(self.arc_cfg),
            "resume_log": copy.deepcopy(self.resume_log),
        })
        result = {
            "schema": "autorobot_v17.r12.episode.v1", "campaign": "V17-SWITCH-R01_2",
            "scenario": scenario, "case_id": case.get("case_id"),
            "requested_pose": case.get("pose"), "actual_class": initial_class,
            "seed": case.get("request_seed", case.get("seed")),
            "success": bool(ok), "end_reason": "END" if ok else str(fail_cause or final_outcome),
            "failure_cause": None if ok else str(fail_cause or final_outcome),
            "outcome_final": final_outcome,
            "success_without_incidents": bool(ok and not self.incidents),
            "success_after_retry": bool(ok and bool(self.incidents)),
            "flawless_episode": bool(ok and not self.incidents),
            "control_ticks": int(self.s.tick),
            "sim_duration_s": float(self.s.tick * CONTROL_DT),
            "wall_s": float(wall_s),
            "initial_state": self.initial_snapshot,
            "events": self.events,
            "segments": self.segments,
            "transition_probes": probes,
            "incidents": copy.deepcopy(self.incidents),
            "incident_followups": copy.deepcopy(self.incident_followups),
            "recovery_entries_log": copy.deepcopy(self.recovery_entries),
            "resume_log": copy.deepcopy(self.resume_log),
            "failure_list": copy.deepcopy(self.failure_list),
            "r12_summary": copy.deepcopy(self.r12_summary),
            "final_state_snapshot": {
                "tick": int(self.s.tick), "time_s": float(self.s.tick * CONTROL_DT),
                "pos_local": st["local_pos"][0].detach().cpu().numpy().tolist(),
                "quat_xyzw": st["root_quat_w"][0].detach().cpu().numpy().tolist(),
                "lin_vel_w": st["root_lin_vel_w"][0].detach().cpu().numpy().tolist(),
                "ang_vel_b": st["root_ang_vel_b"][0].detach().cpu().numpy().tolist(),
                "joint_pos": st["joint_pos"][0].detach().cpu().numpy().tolist(),
                "foot_contact": st["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
                "foot_force_w": st["foot_force_w"][0].detach().cpu().numpy().tolist(),
                "applied_target": st["applied_target"][0].detach().cpu().numpy().tolist(),
            },
            "retry_budget_final": {"entries": int(self.retry_budget.entries),
                                   "initial_planned": int(self.retry_budget.initial_planned),
                                   "max_total": int(self.retry_budget.max_total),
                                   "max_retriggered": int(self.retry_budget.max_retriggered),
                                   "retriggered_used": int(self.retry_budget.retriggered_used())},
            "trace_n": int(self.trace.n),
            "trace_fields": sorted(arrays.keys()),
            "trace_arrays": arrays, "case": case, "opts": opts,
            "actors": {k: (v.manifest() if hasattr(v, "manifest") else None)
                       for k, v in self.adapters["meta"].items()},
            "protocol_camera": self.prot.get("camera"),
        }
        return result
