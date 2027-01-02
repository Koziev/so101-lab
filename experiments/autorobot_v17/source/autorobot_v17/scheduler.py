"""Deterministic finite-state scheduler and episode execution for V17-SWITCH-R01."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .paths import add_source_paths
add_source_paths()

from .constants import (
    ACTION_SCALE_RAD, CONTROL_DT, DETECTOR_CONFIG_PATH, DETECTOR_R3_PATH,
    DPPC_TARGETS, JOINT_POS_LIMITS, MAX_EPISODE_TICKS,
)
from .metrics import (
    HEAD_X_M, HEAD_Y_M, HEAD_Z_M, REAR_PIVOT_M, c15_metrics, evaluate_takeover_gate,
    load_r3_target_cfg, pose_metrics, twist_for_pivot, yaw_from_quat_np, wrap_angle,
)
from .util import read_json, sha256_file, utc_now

SKILL_CODE = {"NONE": 0, "RECOVER": 1, "STABILIZE": 2, "KEEP_POSE": 3, "WALK": 4, "END": 5, "FAIL": 6}
SUBPHASE_CODE = {"INIT": 0, "ACTIVE": 1, "BRAKE": 2, "PAUSE": 3, "END": 4, "FAILED": 5}


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TraceBuffer:
    SCALARS = [
        "tick", "time_s", "skill_code", "subphase_code", "segment_code", "gate_accept",
        "gate_ready", "cmd_vx", "cmd_vy", "cmd_wz", "deliv_vx", "deliv_vy", "deliv_wz",
        "cmd_hf", "cmd_hr", "flags_bits", "safe_tick", "admissible_latch", "tilt_deg",
        "yaw_unwrapped", "root_height", "lin_speed", "ang_speed", "base_contact_force_n",
        "max_nonfoot_force_n", "leg_contact_force_n", "head_aux_contact_force_n",
        "wall_force_n", "loaded_paws", "total_foot_vertical_fraction", "gate_dwell",
        "takeover_pass", "c15_tick_ok", "c15_dwell", "pose_ok", "ready_dwell",
        "seg_metric_a", "seg_metric_b", "seg_metric_c", "com_disp_anchor",
    ]
    VECTORS = {
        "q": 12, "dq": 12, "quat": 4, "pos_local": 3, "lin_vel_w": 3, "ang_vel_w": 3,
        "ang_vel_b": 3, "applied_target": 12, "requested_target": 12, "actor_action": 12,
        "foot_pos_w": 12, "foot_force_w": 12, "foot_contact": 4, "foot_clearance": 4,
        "com_xy": 2, "anchor_xy": 2, "foot_vertical_force": 4,
    }

    def __init__(self, device, max_ticks: int):
        self.device = device
        self.max_ticks = int(max_ticks)
        self.buf = {}
        for k in self.SCALARS:
            self.buf[k] = torch.zeros((self.max_ticks,), dtype=torch.float32, device=device)
        for k, n in self.VECTORS.items():
            self.buf[k] = torch.zeros((self.max_ticks, n), dtype=torch.float32, device=device)
        self.n = 0

    def write(self, tick: int, scalars: dict, vectors: dict):
        if tick < 0 or tick >= self.max_ticks:
            raise IndexError(f"trace tick {tick} out of range {self.max_ticks}")
        for k, v in scalars.items():
            if k not in self.buf:
                continue
            self.buf[k][tick] = torch.as_tensor(v, dtype=torch.float32, device=self.device)
        for k, v in vectors.items():
            if k not in self.buf:
                continue
            t = torch.as_tensor(v, dtype=torch.float32, device=self.device).reshape(-1)
            if t.numel() != self.VECTORS[k]:
                raise ValueError(f"trace field {k} length {t.numel()} != {self.VECTORS[k]}")
            self.buf[k][tick] = t
        self.n = max(self.n, int(tick) + 1)

    def arrays(self):
        return {k: v[: self.n].detach().cpu().numpy() for k, v in self.buf.items()}


def make_v15_state(st: dict, session, prev_joint_target=None) -> dict:
    """State dict accepted by source v15 WalkDPVCAdapter / KeepPoseAdapter."""
    dev = session.device
    out = {
        "root_pos_w": st["root_pos_w"],
        "root_quat_w": st["root_quat_w"],
        "root_lin_vel_w": st["root_lin_vel_w"],
        "root_ang_vel_b": st["root_ang_vel_b"],
        "root_lin_vel_b": st["root_lin_vel_b"],
        "projected_gravity_b": st["projected_gravity_b"],
        "joint_pos": st["joint_pos"],
        "joint_vel": st["joint_vel"],
        "foot_pos_w": st["foot_pos_w"],
        "foot_contact": st["foot_contact"],
        "plane_origin_w": st["env_origin"],
        "plane_normal": torch.tensor([[0.0, 0.0, 1.0]], device=dev, dtype=torch.float32),
        "foot_surface_clearance": st["foot_surface_clearance"],
    }
    if prev_joint_target is not None:
        out["prev_joint_target"] = prev_joint_target
    return out


class EpisodeRunner:
    def __init__(self, session, prot: dict, adapters: dict, render: bool = False,
                 video_capture=None, heartbeat=None, wall_deadline_monotonic=None):
        self.s = session
        self.prot = prot
        self.adapters = adapters
        self.render = bool(render)
        self.video_capture = video_capture
        self.heartbeat = heartbeat
        self.wall_deadline_monotonic = wall_deadline_monotonic
        self._last_hb = time.monotonic()
        self.deadline_reason = "episode_deadline"
        self.trace = TraceBuffer(session.device, MAX_EPISODE_TICKS + 5)
        self.events = []
        self.segments = []
        self.phase_records = []
        self.last_applied_target = None
        self.episode_case = None
        self.skill = "NONE"
        self.subphase = "INIT"
        self.segment_label = ""
        self.segment_code_map = {}
        self._seg_code_counter = 1
        self.anchor_xy = None
        self._det_mod = None
        self._c15_cfg = load_r3_target_cfg()
        self.result = {}

    def code_for_segment(self, label: str) -> int:
        if label not in self.segment_code_map:
            self.segment_code_map[label] = self._seg_code_counter
            self._seg_code_counter += 1
        return self.segment_code_map[label]

    def event(self, kind: str, **kwargs):
        e = {"utc": utc_now(), "tick": int(self.s.tick), "time_s": float(self.s.tick * CONTROL_DT),
             "kind": kind, "skill": self.skill, "subphase": self.subphase,
             "segment": self.segment_label}
        e.update(kwargs)
        self.events.append(e)
        return e

    def tors(self, v):
        if torch.is_tensor(v):
            return v.detach().to(self.s.device, torch.float32)
        return torch.as_tensor(v, dtype=torch.float32, device=self.s.device)

    def trace_tick(self, st: dict, values: dict | None = None, vectors: dict | None = None):
        v = values or {}
        vec = vectors or {}
        sc = {
            "tick": self.s.tick, "time_s": self.s.tick * CONTROL_DT,
            "skill_code": SKILL_CODE.get(self.skill, 0),
            "subphase_code": SUBPHASE_CODE.get(self.subphase, 0),
            "segment_code": self.code_for_segment(self.segment_label) if self.segment_label else 0,
            "flags_bits": float(st.get("flags_out", {}).get("flag_bits", 0)) if st else 0.0,
            "safe_tick": float(bool(st["safe_tick"][0].item())) if st is not None and "safe_tick" in st else 0.0,
            "admissible_latch": float(bool(st["admissible_latch"][0].item())) if st is not None and "admissible_latch" in st else 0.0,
        }
        if st is not None:
            q = st["root_quat_w"][0]
            lx, ly = float(q[0]), float(q[1])
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (lx * lx + ly * ly)))))
            sc.update({
                "tilt_deg": tilt,
                "root_height": float(st["local_pos"][0, 2]),
                "lin_speed": float(torch.linalg.norm(st["root_lin_vel_w"]).item()),
                "ang_speed": float(torch.linalg.norm(st["root_ang_vel_b"]).item()),
                "base_contact_force_n": float(st["base_contact_force_n"][0]),
                "max_nonfoot_force_n": float(st["max_nonfoot_force_n"][0]),
                "leg_contact_force_n": float(st["leg_force"][0]),
                "head_aux_contact_force_n": float(st["head_aux_force"][0]),
                "wall_force_n": float(st["wall_contact_force_n"][0]),
            })
            vec.update({
                "q": st["joint_pos"], "dq": st["joint_vel"], "quat": st["root_quat_w"],
                "pos_local": st["local_pos"], "lin_vel_w": st["root_lin_vel_w"],
                "ang_vel_w": st["root_ang_vel_w"], "ang_vel_b": st["root_ang_vel_b"],
                "applied_target": st.get("applied_target", self.s.last_applied_target),
                "foot_pos_w": st["foot_pos_w"].reshape(1, 12),
                "foot_force_w": st["foot_force_w"].reshape(1, 12),
                "foot_contact": st["foot_contact"].reshape(1, 4),
                "foot_clearance": st["foot_surface_clearance"].reshape(1, 4),
                "foot_vertical_force": st["foot_force_w"][..., 2].reshape(1, 4),
                "com_xy": st["com_xy_local"],
                "anchor_xy": self.anchor_xy if self.anchor_xy is not None else torch.zeros((1, 2), device=self.s.device),
            })
        vec.setdefault("requested_target", self.last_applied_target if self.last_applied_target is not None else torch.zeros((1, 12), device=self.s.device))
        vec.setdefault("actor_action", torch.zeros((1, 12), device=self.s.device))
        sc.update(v)
        vec.update(vec)
        self.trace.write(self.s.tick, sc, vec)
        if self.video_capture is not None:
            self.video_capture.capture_tick(self.s, st, self.skill, self.segment_label, self.s.tick * CONTROL_DT, self.subphase)
        if self.heartbeat is not None and (time.monotonic() - self._last_hb) >= 10.0:
            self._last_hb = time.monotonic()
            self.heartbeat(self.skill, self.segment_label, self.s.tick * CONTROL_DT, self.s.tick)

    def check_episode_deadline(self) -> bool:
        if self.s.tick >= MAX_EPISODE_TICKS:
            self.deadline_reason = "episode_deadline"
            return True
        if self.wall_deadline_monotonic is not None and time.monotonic() >= self.wall_deadline_monotonic:
            self.deadline_reason = "budget_deadline"
            return True
        return False

    def base_safety_flags(self, st: dict) -> dict:
        f = st.get("flags_out", {}).get("flags", {})
        wall = bool(st["wall_contact_force_n"][0].item() > 1.0)
        nonfinite = not bool(st["state_finite"][0].item())
        base_f = float(st["base_contact_force_n"][0].item())
        q = st["root_quat_w"][0]
        x, y = float(q[0]), float(q[1])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))))
        root_h = float(st["local_pos"][0, 2])
        return {
            "nonfinite": nonfinite,
            "joint_limit": bool(f.get("joint_limit", torch.tensor([False]))[0].item()),
            "severe_base_head": bool(f.get("severe_base_head", torch.tensor([False]))[0].item()),
            "severe_leg": bool(f.get("severe_leg", torch.tensor([False]))[0].item()),
            "severe_impact": bool(f.get("severe_impact", torch.tensor([False]))[0].item()),
            "out_of_arena_low_z": bool(f.get("out_of_arena_low_z", torch.tensor([False]))[0].item()),
            "out_of_arena_high_z": bool(f.get("out_of_arena_high_z", torch.tensor([False]))[0].item()),
            "wall_or_fence_contact": wall,
            "base_contact": bool(base_f > 1.0),
            "tilt": tilt, "root_h": root_h,
            "fall": bool(tilt > 60.0 or root_h < 0.06),
            "any_flag_tick": bool(st.get("flags_out", {}).get("any_flag", torch.tensor([False]))[0].item()),
            "torque_sat_fraction": bool(f.get("torque_sat_fraction", torch.tensor([False]))[0].item()),
            "out_of_arena_radius_old9m": bool(f.get("out_of_arena_radius", torch.tensor([False]))[0].item()),
        }

    # ------------------------------------------------------------------ RECOVER
    def run_recover(self, st: dict):
        self.skill = "RECOVER"
        self.subphase = "ACTIVE"
        cls = st["start_classification"]
        actual = cls["actual_class"]
        self.event("reset_classified", actual_class=actual, requested_pose=st.get("requested_pose"),
                   requested_matches_actual=st.get("requested_pose_matches_actual"),
                   classification=cls, start_valid=st["start_valid"],
                   initial_admissible=st["initial_admissible"], friction=st.get("friction_readback"),
                   settle_ticks=st.get("settle_ticks"))
        if not st["start_valid"]:
            self.subphase = "FAILED"
            return False, st, "invalid_start"
        self.segment_label = f"recover_{actual}"
        actor = self.adapters["recover"][actual]
        actor.enter(st, None)
        if self._det_mod is None:
            self._det_mod = _load_module("v17_frozen_detector_r3", Path(DETECTOR_R3_PATH))
        det_cfg = read_json(DETECTOR_CONFIG_PATH)
        det = self._det_mod.RecoveryCompletionDetector(det_cfg)
        init_adm = bool(st["initial_admissible"])
        det.reset(start_valid=bool(st["start_valid"]), init_admissible=init_adm, safe_now=init_adm)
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
            if self.check_episode_deadline():
                self.subphase = "FAILED"
                self.event("episode_deadline")
                return False, st, "episode_deadline"
            rec_tick += 1
            # inference (deterministic frozen actor)
            tgt = actor.infer(st)
            req_tgt = actor.last_action["requested_target"] if actor.last_action else tgt
            act_norm = actor.last_action["normalized_action"] if actor.last_action else torch.zeros((1, 12), device=self.s.device)
            st_new = self.s.step(tgt)
            if float(st_new["abi_max_abs_err"]) > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", error=st_new["abi_max_abs_err"])
                return False, st_new, "abi_mismatch"
            td = float((st_new["applied_target"] - prev_target).abs().max().item())
            max_target_delta = max(max_target_delta, td)
            prev_target = st_new["applied_target"].clone()
            actor.observe_post_physics(st_new, st_new["applied_target"])
            fo = st_new["flags_out"]
            for fn in flag_counts:
                flag_counts[fn] += int(bool(fo["flags"][fn][0].item()))
            q = st_new["root_quat_w"][0]
            up = 1.0 - 2.0 * (float(q[0]) ** 2 + float(q[1]) ** 2)
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
            max_tilt = max(max_tilt, tilt)
            lin = float(torch.linalg.norm(st_new["root_lin_vel_w"]).item())
            ang = float(torch.linalg.norm(st_new["root_ang_vel_b"]).item())
            q_np = st_new["joint_pos"][0].detach().cpu().numpy().astype(np.float64)
            pf = bool(st_new["state_finite"][0].item())
            anyflag = bool(fo["any_flag"][0].item())
            bits = int(fo["flag_bits"])
            ok_tick = bool(pf and bool(st_new["admissible_latch"][0].item()))
            flags_dict = {fn: bool(fo["flags"][fn][0].item()) for fn in fo["flags"]}
            det_out = det.observe(rec_tick, q_np, float(up), lin, ang, safe_now=pf,
                                  admissible_latch=ok_tick, flags_zero=(not anyflag),
                                  flags=flags_dict, finite=pf)
            self.trace_tick(st_new,
                            values={"gate_accept": 1.0, "gate_ready": float(bool(det_out.get("transition", False))),
                                    "c15_tick_ok": 0.0, "pose_ok": 0.0,
                                    "seg_metric_a": rec_tick * CONTROL_DT,
                                    "seg_metric_b": float(det.q_span_last if det.q_span_last is not None else float("nan")),
                                    "seg_metric_c": float(up)},
                            vectors={"requested_target": req_tgt, "actor_action": act_norm})
            st = st_new
            if det_out.get("event") == "FAILED":
                self.subphase = "FAILED"
                self.event("recovery_failed", cause=det_out.get("reason", det.failure_cause),
                           detector_snapshot=det.snapshot(), flag_tick_counts=flag_counts,
                           max_tilt_deg=max_tilt, max_target_delta=max_target_delta)
                self.segment_metrics = {
                    "skill": "RECOVER", "actual_class": actual, "requested_pose": st.get("requested_pose"),
                    "success": False, "failure_cause": det_out.get("reason", det.failure_cause),
                    "recovery_ticks": rec_tick, "duration_s": rec_tick * CONTROL_DT,
                    "flag_tick_counts": flag_counts, "max_tilt_deg": max_tilt,
                    "max_target_delta_rad": max_target_delta,
                        "detector_snapshot": det.snapshot(),
                }
                return False, st, f"recovery_failed:{det_out.get('reason', det.failure_cause)}"
            if det_out.get("event") == "SWITCH":
                switch_info = {
                    "t_switch_tick": det.t_switch_tick, "t_switch_s": det.t_switch_s,
                    "recovery_ticks": rec_tick, "recovery_duration_s": rec_tick * CONTROL_DT,
                    "q_span_max_rad": det.q_span_last, "detector_snapshot": det.snapshot(),
                    "flag_tick_counts": flag_counts, "max_tilt_deg": max_tilt,
                    "max_target_delta_rad": max_target_delta,
                    "prev_applied_target": st["applied_target"][0].detach().cpu().numpy().tolist(),
                    "hist_shape": list(actor.hist.shape),
                    "hist_sha256": __import__("hashlib").sha256(
                        np.ascontiguousarray(actor.hist[0].detach().cpu().numpy().astype(np.float32)).tobytes()).hexdigest(),
                    "com_anchor_xy_local_m": st["com_xy_local"][0].detach().cpu().numpy().tolist(),
                    "entry_tilt_deg": tilt, "entry_lin_speed": lin, "entry_ang_speed": ang,
                }
                self.event("recovery_to_stabilize_switch", gate="SWITCH", **switch_info)
                self.segments.append({
                    "skill": "RECOVER", "actual_class": actual, "requested_pose": st.get("requested_pose"),
                    "success": True, "failure_cause": None, "recovery_ticks": rec_tick,
                    "duration_s": rec_tick * CONTROL_DT, "flag_tick_counts": flag_counts,
                    "max_tilt_deg": max_tilt, "max_target_delta_rad": max_target_delta,
                    "switch": switch_info,
                })
                break
        return True, st, None

    # ------------------------------------------------------------------ STABILIZE
    def run_stabilize(self, st: dict, rec_actor):
        self.skill = "STABILIZE"
        self.subphase = "ACTIVE"
        self.segment_label = "stabilize"
        anchor = st["com_xy_local"].clone()
        self.anchor_xy = anchor
        history = rec_actor.hist[0].detach().cpu().numpy().astype(np.float64)  # [3,45]
        prev_applied = st["applied_target"][0].detach().cpu().numpy().astype(np.float64)
        cmd = {"history_frames": history, "prev_applied_target_rad": prev_applied,
               "com_anchor_xy_local_m": anchor[0].detach().cpu().numpy().astype(np.float64)}
        enter_info = self.adapters["stabilize"].enter(st, cmd, {"from": "RECOVER"})
        self.event("stabilize_entered", anchor=cmd["com_anchor_xy_local_m"], enter_info=enter_info)
        gate_cfg = self.prot["stabilize"]["takeover_gate"]
        cfg_c15 = self._c15_cfg
        init_adm = bool(st["admissible_latch"][0].item())
        phase_r2_ok = bool(init_adm and not bool(st["flags_out"]["any_flag"][0].item()) and st["state_finite"][0].item())
        phase_flag_counts = {k: 0 for k in ("finite", "severe_base_head", "severe_leg", "severe_impact",
                                            "joint_limit", "out_of_arena_radius", "out_of_arena_low_z",
                                            "out_of_arena_high_z", "torque_sat_fraction")}
        prev_target = st["applied_target"].clone()
        c15_dwell = 0
        c15_max_dwell = 0
        first_terminal_tick = None
        gate_dwell = 0
        gate_max_dwell = 0
        com_hist = []
        stab_ticks = 0
        max_tilt = 0.0
        max_target_delta = 0.0
        max_gate_tilt = 0.0
        first_stab_info = None
        takeover_info = None
        c15_last = None
        while stab_ticks < int(self.prot["stabilize"]["max_horizon_ticks"]):
            if self.check_episode_deadline():
                self.subphase = "FAILED"
                self.event("episode_deadline")
                return False, st, "episode_deadline"
            stab_ticks += 1
            # pre-step action
            tgt = self.adapters["stabilize"].infer(st)
            req = None
            act_norm = None
            li = self.adapters["stabilize"].last_info
            if li:
                req = torch.as_tensor(li.get("requested_target_rad", tgt[0].detach().cpu().numpy().tolist()),
                                      dtype=torch.float32, device=self.s.device).reshape(1, 12)
                na = li.get("normalized_action", None)
                if na is None:
                    act_norm = torch.zeros((1, 12), device=self.s.device, dtype=torch.float32)
                else:
                    act_norm = torch.as_tensor(na, dtype=torch.float32, device=self.s.device).reshape(1, 12)
            prev_for_td = prev_target.clone()
            if stab_ticks == 1:
                first_stab_info = {
                    "hist_at_switch_sha256": __import__("hashlib").sha256(
                        np.ascontiguousarray(history.astype(np.float32)).tobytes()).hexdigest(),
                    "prev_target": prev_target[0].detach().cpu().numpy().tolist(),
                    "requested_target": req[0].detach().cpu().numpy().tolist() if req is not None else None,
                    "applied_target": tgt[0].detach().cpu().numpy().tolist(),
                }
            st_new = self.s.step(tgt)
            err_abi = float(st_new["abi_max_abs_err"])
            if err_abi > 1e-5:
                self.subphase = "FAILED"
                self.event("abi_mismatch", error=err_abi)
                return False, st_new, "abi_mismatch"
            td = float((st_new["applied_target"] - prev_for_td).abs().max().item())
            max_target_delta = max(max_target_delta, td)
            prev_target = st_new["applied_target"].clone()
            if stab_ticks == 1 and first_stab_info is not None:
                first_stab_info["actual_prev_target_used"] = first_stab_info["prev_target"]
                first_stab_info["actual_applied_target"] = st_new["applied_target"][0].detach().cpu().numpy().tolist()
                first_stab_info["actual_target_delta"] = td
                first_stab_info["within_slew"] = bool(td <= 0.24 + 1e-6)
                first_stab_info["post_step_count"] = int(st_new["step_ticks"])
            self.adapters["stabilize"].observe_post_physics(st_new, st_new["applied_target"], st_new["com_xy_local"][0])
            fo = st_new["flags_out"]
            anyflag = bool(fo["any_flag"][0].item())
            for fn in phase_flag_counts:
                phase_flag_counts[fn] += int(bool(fo["flags"][fn][0].item()))
            pf = bool(st_new["state_finite"][0].item())
            adm_latch = bool(st_new["admissible_latch"][0].item())
            phase_r2_ok = bool(phase_r2_ok and adm_latch and pf and not anyflag)
            cm = c15_metrics(st_new, cfg_c15, prev_target=prev_for_td,
                             com_xy_local=st_new["com_xy_local"], anchor_xy=anchor)
            c15_last = cm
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
                ref = com_hist[-101]
                last2s_exc = float(np.max(np.linalg.norm(np.asarray(com_hist[-100:]) - ref, axis=-1)))
            else:
                last2s_exc = None
            q = st_new["root_quat_w"][0]
            tilt = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - 2.0 * (float(q[0]) ** 2 + float(q[1]) ** 2)))))
            max_tilt = max(max_tilt, tilt)
            gate = evaluate_takeover_gate(st_new, gate_cfg, float(st_new["weight_measured_n"][0].item()))
            gate_full_pass = bool(gate["pass"] and pf and adm_latch and phase_r2_ok and not anyflag)
            if gate_full_pass:
                gate_dwell += 1
                gate_max_dwell = max(gate_max_dwell, gate_dwell)
            else:
                gate_dwell = 0
            max_gate_tilt = max(max_gate_tilt, float(gate["tilt_deg"]))
            self.trace_tick(st_new,
                            values={
                                "gate_accept": float(gate_full_pass), "gate_ready": float(gate_dwell >= 101),
                                "c15_tick_ok": float(cm["terminal_tick_ok"]),
                                "c15_dwell": float(c15_dwell), "gate_dwell": float(gate_dwell),
                                "takeover_pass": float(gate["pass"]),
                                "loaded_paws": float(gate["loaded_paws"]),
                                "total_foot_vertical_fraction": float(gate["total_foot_vertical_fraction"]),
                                "com_disp_anchor": float(cm.get("com_displacement_m", float("nan"))),
                                "seg_metric_a": float(gate["root_height"]),
                                "seg_metric_b": float(gate["max_joint_speed"]),
                                "seg_metric_c": float(last2s_exc if last2s_exc is not None else float("nan")),
                            },
                            vectors={"requested_target": req if req is not None else st_new["applied_target"],
                                     "actor_action": act_norm if act_norm is not None else torch.zeros((1, 12), device=self.s.device)})
            st = st_new
            # failure on safety violation during stabilization (R2 predicates)
            if not pf or anyflag or not adm_latch:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="STABILIZE",
                           flags={k: int(bool(v[0].item())) for k, v in fo["flags"].items()},
                           flag_bits=int(fo["flag_bits"]), phase_flag_counts=phase_flag_counts)
                self.segments.append({
                    "skill": "STABILIZE", "success": False, "failure_cause": "r2_safety_violation",
                    "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
                    "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
                    "strict_c15_at_end_or_switch": False, "enhanced_c15": False,
                    "takeover_ready": False, "first_step": first_stab_info,
                })
                return False, st, "r2_safety_violation_stabilize"
            # c15 strict metrics recorded independently
            if gate_dwell >= int(gate_cfg["requires_continuous_window_observations"]):
                strict_at_switch = bool(phase_r2_ok and c15_dwell >= 101)
                enhanced_at_switch = bool(strict_at_switch and cm.get("com_displacement_m", 1e9) <= 0.10
                                          and last2s_exc is not None and last2s_exc <= 0.02)
                takeover_info = {
                    "switch_tick": stab_ticks, "switch_time_s_from_stabilize": stab_ticks * CONTROL_DT,
                    "gate": gate, "gate_dwell": gate_dwell,
                    "strict_c15_at_switch": strict_at_switch,
                    "enhanced_c15_at_switch": enhanced_at_switch,
                    "c15_last": cm, "last2s_com_excursion_m": last2s_exc,
                    "com_displacement_m": cm.get("com_displacement_m"),
                    "anchor_xy_local": anchor[0].detach().cpu().numpy().tolist(),
                    "first_step": first_stab_info,
                }
                self.event("stabilize_to_keep_pose_switch", gate="FIRST_CONTINUOUS_2S_TAKEOVER",
                           **takeover_info)
                self.segments.append({
                    "skill": "STABILIZE", "success": True, "failure_cause": None,
                    "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
                    "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
                    "strict_c15_at_switch": strict_at_switch, "enhanced_c15_at_switch": enhanced_at_switch,
                    "c15_max_terminal_dwell_s": max(0, c15_max_dwell - 1) * CONTROL_DT,
                    "c15_last": cm, "gate_max_dwell_s": max(0, gate_max_dwell - 1) * CONTROL_DT,
                    "takeover_gate": gate, "takeover_switch_tick": stab_ticks,
                    "last2s_com_excursion_m": last2s_exc,
                    "com_final_displacement_m": cm.get("com_displacement_m"),
                    "max_tilt_deg": max_tilt, "max_target_delta_rad": max_target_delta,
                    "first_step": first_stab_info,
                })
                return True, st, None
            if stab_ticks >= int(self.prot["stabilize"]["max_horizon_ticks"]):
                break
        # timeout at max horizon without turnover readiness
        strict_end = bool(phase_r2_ok and c15_dwell >= 101)
        enhanced_end = bool(strict_end and c15_last is not None and c15_last.get("com_displacement_m", 1e9) <= 0.10
                            and len(com_hist) >= 101 and
                            float(np.max(np.linalg.norm(np.asarray(com_hist[-100:]) - com_hist[-101], axis=-1))) <= 0.02)
        self.subphase = "FAILED"
        self.event("stabilize_timeout_no_takeover", stab_ticks=stab_ticks, gate_max_dwell_s=max(0, gate_max_dwell - 1) * CONTROL_DT,
                   strict_c15_at_timeout=strict_end, enhanced_c15_at_timeout=enhanced_end,
                   last_gate=gate if 'gate' in locals() else None)
        self.segments.append({
            "skill": "STABILIZE", "success": False, "failure_cause": "timeout_no_safe_takeover",
            "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
            "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
            "strict_c15_at_timeout": strict_end, "enhanced_c15_at_timeout": enhanced_end,
            "strict_c15_at_switch": False, "enhanced_c15_at_switch": False,
            "takeover_ready": False, "first_step": first_stab_info,
            "last_gate": gate if "gate" in locals() else None,
        })
        return False, st, "stabilize_timeout_no_safe_takeover"

    # ------------------------------------------------------------------ KEEP_POSE
    def run_keep_pose(self, st: dict, segment_defs: list[dict], phase_label: str,
                      require_enter: bool = True):
        self.skill = "KEEP_POSE"
        self.subphase = "ACTIVE"
        ad = self.adapters["keep"]
        if require_enter:
            first_cmd = segment_defs[0]["target_pair"]
            status = ad.enter(make_v15_state(st, self.s, prev_joint_target=st["applied_target"]),
                              first_cmd, {"from": phase_label})
            if not status.get("accepted", False):
                self.subphase = "FAILED"
                self.event("keep_pose_rejected_on_enter", status=status)
                return False, st, f"keep_pose_rejected:{status.get('reason')}"
            self.event("keep_pose_entered", command=first_cmd, status=status,
                       prev_applied_target=st["applied_target"][0].detach().cpu().numpy().tolist())
            self.segment_label = segment_defs[0]["id"]
        for si, seg in enumerate(segment_defs):
            if si > 0 or not require_enter:
                st_update = ad.update_command(seg["target_pair"], make_v15_state(st, self.s))
                if not st_update.get("accepted", False):
                    self.subphase = "FAILED"
                    self.event("keep_pose_command_rejected", segment=seg["id"], status=st_update)
                    return False, st, f"keep_pose_command_rejected:{seg['id']}"
                self.event("keep_pose_command_changed", segment=seg["id"], command=seg["target_pair"],
                           status=st_update)
            self.segment_label = seg["id"]
            self.subphase = "ACTIVE"
            target_pair = tuple(seg["target_pair"])
            target_name = seg["target_name"]
            hold_ticks = int(round(float(seg["hold_s"]) / CONTROL_DT))
            timeout_ticks = int(round(float(seg.get("timeout_s", 10.0)) / CONTROL_DT))
            seg_start_tick = self.s.tick
            dwell = 0
            max_dwell = 0
            ready_dwell = 0
            max_ready_dwell = 0
            req_ready = bool(seg.get("require_ready_for_walk", False))
            ready_ticks = int(round(float(self.prot["keep_pose"]["ready_to_walk"]["continuous_dwell_s"]) / CONTROL_DT))
            max_err = {"err_front": 0.0, "err_rear": 0.0, "pitch_err_deg": 0.0, "roll_err_deg": 0.0,
                       "yaw_err_deg": 0.0, "speed_mps": 0.0, "anchor_drift_m": 0.0}
            last_pm = None
            entry_pos = st["local_pos"][0, :2].clone()
            while True:
                if self.check_episode_deadline():
                    self.subphase = "FAILED"
                    self.event("episode_deadline")
                    return False, st, "episode_deadline"
                seg_ticks = self.s.tick - seg_start_tick
                if seg_ticks >= timeout_ticks:
                    self.subphase = "FAILED"
                    ev = {"skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                          "success": False, "failure_cause": "timeout",
                          "duration_s": seg_ticks * CONTROL_DT, "dwell_s": max(0, dwell) * CONTROL_DT,
                          "max_dwell_s": max(0, max_dwell - 1) * CONTROL_DT,
                          "ready_dwell_s": max(0, ready_dwell) * CONTROL_DT,
                          "max_ready_dwell_s": max(0, max_ready_dwell - 1) * CONTROL_DT,
                          "max_errors": max_err, "last_pose_metrics": last_pm}
                    self.segments.append(ev)
                    self.event("keep_pose_segment_timeout", segment=seg["id"], **ev)
                    return False, st, f"keep_pose_timeout:{seg['id']}"
                v15 = make_v15_state(st, self.s)
                tgt = ad.infer(v15)
                st_new = self.s.step(tgt)
                err_abi = float(st_new["abi_max_abs_err"])
                if err_abi > 1e-5:
                    self.subphase = "FAILED"
                    self.event("abi_mismatch", error=err_abi)
                    return False, st_new, "abi_mismatch"
                # per-tick safety (v15 DPPC semantics + hazardous contact checks)
                pm = pose_metrics(st_new, target_pair[0], target_pair[1],
                                  float(ad.ad.heading_yaw[0].item()),
                                  ad.ad.anchor_xy[0].detach().cpu().numpy(),
                                  target_name=target_name)
                last_pm = pm
                sf = self.base_safety_flags(st_new)
                base_f = pm["base_contact_force_n"]
                weight = pm["weight_n"]
                is_sit = bool(target_name == "SIT" or ((target_pair[0] - target_pair[1]) / 0.40 > math.sin(math.radians(22.0))))
                sit_allowed = bool(is_sit and pm["pitch_deg"] > 12.0 and base_f < 0.80 * weight)
                base_bad = bool(base_f > 1.0 and not sit_allowed)
                unsafe = (sf["nonfinite"] or sf["joint_limit"] or sf["severe_base_head"] or sf["severe_leg"]
                          or sf["severe_impact"] or sf["out_of_arena_low_z"] or sf["out_of_arena_high_z"]
                          or sf["wall_or_fence_contact"] or base_bad or (not pm["safe_pose"]))
                for k in max_err:
                    if k in pm:
                        max_err[k] = max(max_err[k], abs(float(pm[k])))
                if pm["pose_ok"]:
                    dwell += 1
                    max_dwell = max(max_dwell, dwell)
                else:
                    dwell = 0
                if req_ready:
                    rcond = bool(pm["pose_ok"] and pm["all_four_paws"] and base_f <= 1.0 and pm["contact_ok"]
                                 and not sf["any_flag_tick"])
                    if rcond:
                        ready_dwell += 1
                        max_ready_dwell = max(max_ready_dwell, ready_dwell)
                    else:
                        ready_dwell = 0
                self.trace_tick(st_new,
                                values={
                                    "gate_accept": float(pm["pose_ok"]), "gate_ready": float(dwell >= hold_ticks),
                                    "pose_ok": float(pm["pose_ok"]), "ready_dwell": float(ready_dwell),
                                    "cmd_hf": target_pair[0], "cmd_hr": target_pair[1],
                                    "seg_metric_a": float(pm["h_front"]), "seg_metric_b": float(pm["h_rear"]),
                                    "seg_metric_c": float(pm["err_front"]),
                                },
                                vectors={"requested_target": tgt, "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
                st = st_new
                if unsafe:
                    self.subphase = "FAILED"
                    self.event("safety_violation", phase="KEEP_POSE", segment=seg["id"],
                               safety=sf, pose_metrics=pm, base_bad=base_bad)
                    self.segments.append({
                        "skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                        "success": False, "failure_cause": "safety_violation",
                        "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                        "dwell_s": max(0, dwell) * CONTROL_DT, "max_errors": max_err,
                        "last_pose_metrics": pm, "safety": sf,
                    })
                    return False, st, f"keep_pose_safety_violation:{seg['id']}"
                seg_ticks = self.s.tick - seg_start_tick
                complete = bool(dwell >= hold_ticks and (not req_ready or ready_dwell >= ready_ticks))
                if complete:
                    # include one extra? dwell counts current tick including hold period; exact duration >= hold_s
                    duration = seg_ticks * CONTROL_DT
                    displacement = float(torch.linalg.norm(st["local_pos"][0, :2] - entry_pos).item())
                    ev = {
                        "skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                        "success": True, "failure_cause": None, "duration_s": duration,
                        "dwell_ticks": dwell, "dwell_s": (dwell - 1) * CONTROL_DT,
                        "max_dwell_s": (max_dwell - 1) * CONTROL_DT,
                        "ready_dwell_s": (ready_dwell - 1) * CONTROL_DT if req_ready and ready_dwell > 0 else None,
                        "max_ready_dwell_s": (max_ready_dwell - 1) * CONTROL_DT if max_ready_dwell > 0 else None,
                        "max_errors": max_err, "final_pose_metrics": pm,
                        "root_displacement_during_segment_m": displacement,
                    }
                    self.segments.append(ev)
                    self.event("keep_pose_segment_complete", **ev)
                    break
        return True, st, None

    # ------------------------------------------------------------------ WALK
    def make_walk_state(self, st):
        return make_v15_state(st, self.s)

    def _seg_target_twist(self, seg, speeds):
        kind = seg["kind"]
        if kind == "straight":
            d = seg["direction"]
            if d == "forward":
                return [float(speeds["forward_vx_mps"]), 0.0, 0.0]
            if d == "backward":
                return [float(speeds["backward_vx_mps"]), 0.0, 0.0]
            if d == "right":
                return [0.0, -float(speeds["strafe_vy_mps"]), 0.0]
            if d == "left":
                return [0.0, float(speeds["strafe_vy_mps"]), 0.0]
        if kind == "circle":
            v = float(speeds["circle_vx_mps"])
            R = float(seg["radius_m"])
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            return [v, 0.0, sign * v / R]
        if kind == "inplace_turn":
            w = float(speeds["turn_wz_radps"])
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            return [0.0, 0.0, sign * w]
        if kind == "pivot":
            w = float(speeds["pivot_wz_radps"])
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            px = HEAD_X_M if seg["point"] == "front" else REAR_PIVOT_M
            return twist_for_pivot(px, sign * w)
        raise ValueError(f"unsupported walk segment {seg}")

    def run_walk(self, st: dict):
        self.skill = "WALK"
        self.subphase = "ACTIVE"
        ad = self.adapters["walk"]
        walk_prot = self.prot["walk"]
        speeds = walk_prot["command_speeds"]
        tol = walk_prot["tolerances"]
        seg_defs = walk_prot["segments"]
        yaw_raw = yaw_from_quat_np(st["root_quat_w"][0].detach().cpu().numpy())
        yaw_unwrapped = yaw_raw
        prev_yaw_raw = yaw_raw
        prev_pos_xy = st["local_pos"][0, :2].clone()
        first_seg = True
        seg_results = []
        for seg in seg_defs:
            label = seg["label"]
            self.segment_label = label
            self.subphase = "ACTIVE"
            target_twist = self._seg_target_twist(seg, speeds)
            # capture entry frame at current post-step state
            entry_pos = st["local_pos"][0, :2].clone()
            entry_yaw_unwrapped = yaw_unwrapped
            entry_yaw_raw = yaw_raw
            c, s_ = math.cos(entry_yaw_raw), math.sin(entry_yaw_raw)
            fwd = torch.tensor([c, s_], dtype=torch.float32, device=self.s.device)
            left = torch.tensor([-s_, c], dtype=torch.float32, device=self.s.device)
            pivot_local = None
            seg_pivot_entry = None
            if seg["kind"] == "pivot":
                if seg["point"] == "front":
                    pivot_local = [HEAD_X_M, HEAD_Y_M, HEAD_Z_M]
                else:
                    pivot_local = [REAR_PIVOT_M, 0.0, 0.0]
                seg_pivot_entry = torch.as_tensor(
                    self._pivot_xy(st, pivot_local), dtype=torch.float32, device=self.s.device)
            v15 = self.make_walk_state(st)
            if first_seg:
                status = ad.enter(v15, target_twist, {"from": "KEEP_POSE"})
                first_seg = False
                self.event("walk_entered", command=target_twist, segment=label,
                           entry_heading_yaw=entry_yaw_raw, entry_pos_local=entry_pos.detach().cpu().numpy().tolist(),
                           status=status)
            else:
                status = ad.update_command(target_twist, v15)
                self.event("walk_segment_started", command=target_twist, segment=label,
                           entry_heading_yaw=entry_yaw_raw,
                           entry_pos_local=entry_pos.detach().cpu().numpy().tolist(), status=status)
            seg_start_tick = self.s.tick
            timeout_ticks = int(round(float(seg["timeout_s"]) / CONTROL_DT))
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
            # ---- active phase
            while True:
                if self.check_episode_deadline():
                    self.subphase = "FAILED"
                    self.event("episode_deadline")
                    return False, st, "episode_deadline"
                if active_ticks >= timeout_ticks:
                    self.subphase = "FAILED"
                    ev = {"skill": "WALK", "segment": label, "kind": seg["kind"],
                          "success": False, "failure_cause": "timeout",
                          "duration_s": active_ticks * CONTROL_DT, "metrics": last_metrics}
                    self.segments.append(ev)
                    self.event("walk_segment_timeout", segment=label, **ev)
                    return False, st, f"walk_timeout:{label}"
                v15 = self.make_walk_state(st)
                tgt = ad.infer(v15)
                deliv = ad.delivered()[0].detach().cpu().numpy().tolist()
                st_new = self.s.step(tgt)
                if float(st_new["abi_max_abs_err"]) > 1e-5:
                    self.subphase = "FAILED"
                    self.event("abi_mismatch", error=st_new["abi_max_abs_err"])
                    return False, st_new, "abi_mismatch"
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
                kind = seg["kind"]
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
                                     "stop_progress_m": progress, "stop_elapsed_s": active_ticks * CONTROL_DT}
                        reached_stop = True
                elif kind == "circle":
                    sign = -1.0 if seg["direction"] == "cw" else 1.0
                    coverage = sign * yaw_delta
                    target_cov = 2.0 * math.pi * float(seg["revolutions"])
                    active_radius_est = path_len_active / max(abs(yaw_delta), 1e-6)
                    m.update({"coverage_rad": coverage, "coverage_deg": math.degrees(coverage),
                              "radius_estimate_m": active_radius_est, "path_len_m": path_len_active})
                    if coverage >= target_cov - float(seg.get("stop_lead_rad", 0.14)):
                        stop_info = {"reason": "target_reached", "active_ticks": active_ticks,
                                     "stop_coverage_rad": coverage, "active_radius_estimate_m": active_radius_est,
                                     "stop_elapsed_s": active_ticks * CONTROL_DT}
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
                                     "stop_coverage_rad": coverage, "stop_elapsed_s": active_ticks * CONTROL_DT}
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
                                     "stop_coverage_rad": coverage, "stop_elapsed_s": active_ticks * CONTROL_DT}
                        reached_stop = True
                # per-tick walking safety
                sf = self.base_safety_flags(st_new)
                walk_bad = (sf["nonfinite"] or sf["joint_limit"] or sf["severe_base_head"] or sf["severe_leg"]
                            or sf["severe_impact"] or sf["out_of_arena_low_z"] or sf["out_of_arena_high_z"]
                            or sf["wall_or_fence_contact"] or sf["base_contact"] or sf["fall"])
                last_metrics = m
                self.trace_tick(st_new,
                                values={
                                    "gate_accept": float(not walk_bad), "cmd_vx": target_twist[0],
                                    "cmd_vy": target_twist[1], "cmd_wz": target_twist[2],
                                    "deliv_vx": deliv[0], "deliv_vy": deliv[1], "deliv_wz": deliv[2],
                                    "yaw_unwrapped": yaw_unwrapped,
                                    "seg_metric_a": float(m.get("progress_m", m.get("coverage_rad", 0.0))),
                                    "seg_metric_b": float(m.get("cross_track_m", m.get("radius_estimate_m", m.get("pivot_drift_m", 0.0)))),
                                    "seg_metric_c": float(m.get("pivot_drift_m", m.get("inplace_translation_m", m.get("path_len_m", 0.0)))),
                                },
                                vectors={"requested_target": tgt,
                                         "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
                st = st_new
                prev_xy = cur_xy.clone()
                if walk_bad:
                    self.subphase = "FAILED"
                    self.event("safety_violation", phase="WALK", segment=label, safety=sf, metrics=m)
                    self.segments.append({
                        "skill": "WALK", "segment": label, "kind": kind, "success": False,
                        "failure_cause": "safety_violation", "duration_s": active_ticks * CONTROL_DT,
                        "metrics": m, "safety": sf,
                    })
                    return False, st, f"walk_safety_violation:{label}"
                if reached_stop:
                    break
            # ---- zero-command braking / inter-segment pause
            self.subphase = "BRAKE"
            zero_status = ad.update_command([0.0, 0.0, 0.0], self.make_walk_state(st))
            brake_start_tick = self.s.tick
            brake_cfg = walk_prot["between_segment_zero"]
            brake_max_ticks = int(round(float(brake_cfg["max_wait_s"]) / CONTROL_DT))
            brake_ticks = 0
            brake_stop = None
            while True:
                if self.check_episode_deadline():
                    self.subphase = "FAILED"
                    self.event("episode_deadline")
                    return False, st, "episode_deadline"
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
                    self.event("abi_mismatch", error=st_new["abi_max_abs_err"])
                    return False, st_new, "abi_mismatch"
                brake_ticks += 1
                new_raw = yaw_from_quat_np(st_new["root_quat_w"][0].detach().cpu().numpy())
                yaw_unwrapped = yaw_unwrapped + wrap_angle(new_raw - prev_yaw_raw)
                prev_yaw_raw = new_raw
                yaw_raw = new_raw
                cur_xy = st_new["local_pos"][0, :2]
                dxy = cur_xy - entry_pos
                step_len = float(torch.linalg.norm(cur_xy - prev_xy).item())
                path_len_active += step_len
                yaw_delta = yaw_unwrapped - entry_yaw_unwrapped
                kind = seg["kind"]
                m = {"yaw_delta_rad": yaw_delta, "yaw_delta_deg": math.degrees(yaw_delta),
                     "path_len_m": path_len_active, "braking": True}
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
                              "max_cross_track_abs_m": max_cross})
                elif kind in ("circle", "inplace_turn", "pivot"):
                    sign = -1.0 if seg["direction"] == "cw" else 1.0
                    coverage = sign * yaw_delta
                    m.update({"coverage_rad": coverage, "coverage_deg": math.degrees(coverage)})
                    if kind == "inplace_turn":
                        disp_norm = float(torch.linalg.norm(dxy).item())
                        max_disp = max(max_disp, disp_norm)
                        m.update({"inplace_translation_m": disp_norm, "max_inplace_displacement_m": max_disp})
                    elif kind == "pivot":
                        pxy = torch.as_tensor(self._pivot_xy(st_new, pivot_local), dtype=torch.float32,
                                              device=self.s.device)
                        drift = float(torch.linalg.norm(pxy - seg_pivot_entry).item())
                        max_pivot_drift = max(max_pivot_drift, drift)
                        m.update({"pivot_drift_m": drift, "max_pivot_drift_m": max_pivot_drift})
                last_metrics = m
                self.trace_tick(st_new,
                                values={
                                    "gate_accept": 0.0, "cmd_vx": 0.0, "cmd_vy": 0.0, "cmd_wz": 0.0,
                                    "deliv_vx": deliv[0], "deliv_vy": deliv[1], "deliv_wz": deliv[2],
                                    "yaw_unwrapped": yaw_unwrapped,
                                    "seg_metric_a": float(m.get("progress_m", m.get("coverage_rad", 0.0))),
                                    "seg_metric_b": float(m.get("cross_track_m", m.get("pivot_drift_m", 0.0))),
                                    "seg_metric_c": float(m.get("max_pivot_drift_m", m.get("max_inplace_displacement_m", 0.0))),
                                },
                                vectors={"requested_target": tgt,
                                         "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
                st = st_new
                prev_xy = cur_xy.clone()
                # safety during brake
                sf = self.base_safety_flags(st)
                if (sf["nonfinite"] or sf["joint_limit"] or sf["severe_base_head"] or sf["severe_leg"]
                        or sf["severe_impact"] or sf["out_of_arena_low_z"] or sf["out_of_arena_high_z"]
                        or sf["wall_or_fence_contact"] or sf["base_contact"] or sf["fall"]):
                    self.subphase = "FAILED"
                    self.event("safety_violation", phase="WALK_BRAKE", segment=label, safety=sf, metrics=m)
                    self.segments.append({"skill": "WALK", "segment": label, "kind": kind,
                                          "success": False, "failure_cause": "safety_violation_during_brake",
                                          "duration_s": (self.s.tick - seg_start_tick) * CONTROL_DT,
                                          "metrics": m, "safety": sf})
                    return False, st, f"walk_brake_safety_violation:{label}"
            # ---- evaluate final segment metrics after brake
            total_duration = (self.s.tick - seg_start_tick) * CONTROL_DT
            closure_m = float(torch.linalg.norm(st["local_pos"][0, :2] - entry_pos).item())
            last_metrics["closure_m"] = closure_m
            last_metrics["final_yaw_delta_rad"] = float(yaw_unwrapped - entry_yaw_unwrapped)
            seg_ok, seg_fail_reason = self._evaluate_walk_segment(seg, last_metrics, active_radius_est,
                                                                   max_cross, max_disp, max_pivot_drift,
                                                                   active_yaw_delta, yaw_unwrapped - entry_yaw_unwrapped,
                                                                   path_len_active, tol)
            seg_ev = {
                "skill": "WALK", "segment": label, "kind": seg["kind"],
                "success": bool(seg_ok), "failure_cause": seg_fail_reason,
                "active_duration_s": active_ticks * CONTROL_DT,
                "total_duration_s": total_duration,
                "entry_pos_local": entry_pos.detach().cpu().numpy().tolist(),
                "entry_yaw_rad": float(entry_yaw_raw),
                "final_pos_local": st["local_pos"][0].detach().cpu().numpy().tolist(),
                "final_yaw_rad": float(yaw_raw),
                "stop": stop_info, "brake": brake_stop,
                "metrics": last_metrics,
            }
            self.segments.append(seg_ev)
            self.event("walk_segment_complete", **seg_ev)
            if not seg_ok:
                self.subphase = "FAILED"
                return False, st, f"walk_segment_failed:{label}:{seg_fail_reason}"
            # final segment extra brake if speed still above final threshold
            if seg is seg_defs[-1]:
                fb = walk_prot.get("final_brake", {})
                fb_max = int(round(float(fb.get("max_wait_s", 2.5)) / CONTROL_DT))
                fb_thr = float(fb.get("speed_threshold_mps", 0.20))
                extra = 0
                while extra < fb_max:
                    speed_now = float(torch.linalg.norm(st["root_lin_vel_w"]).item())
                    deliv = ad.delivered()[0].detach().cpu().numpy().tolist()
                    if abs(deliv[0]) + abs(deliv[1]) + abs(deliv[2]) <= 1e-6 and speed_now <= fb_thr:
                        break
                    v15 = self.make_walk_state(st)
                    tgt = ad.infer(v15)
                    st_new = self.s.step(tgt)
                    extra += 1
                    new_raw = yaw_from_quat_np(st_new["root_quat_w"][0].detach().cpu().numpy())
                    yaw_unwrapped = yaw_unwrapped + wrap_angle(new_raw - prev_yaw_raw)
                    prev_yaw_raw = new_raw
                    yaw_raw = new_raw
                    self.trace_tick(st_new, values={"cmd_vx": 0.0, "cmd_vy": 0.0, "cmd_wz": 0.0,
                                                    "deliv_vx": deliv[0], "deliv_vy": deliv[1], "deliv_wz": deliv[2],
                                                    "yaw_unwrapped": yaw_unwrapped},
                                    vectors={"requested_target": tgt, "actor_action": ((st_new["applied_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)})
                    st = st_new
                self.event("final_walk_brake", extra_ticks=extra,
                           final_speed_mps=float(torch.linalg.norm(st["root_lin_vel_w"]).item()))
                self.final_walk_handover_pos = st["local_pos"][0, :2].clone()
                self.final_walk_handover_tick = self.s.tick
            prev_pos_xy = st["local_pos"][0, :2].clone()
        return True, st, None

    def _pivot_xy(self, st, pivot_local):
        from .metrics import pivot_point_world_xy
        return pivot_point_world_xy(st["root_pos_w"][0].detach().cpu().numpy(),
                                    st["root_quat_w"][0].detach().cpu().numpy(), pivot_local)

    def _evaluate_walk_segment(self, seg, m, active_radius, max_cross, max_disp, max_pivot_drift,
                               active_yaw_delta, final_yaw_delta, path_len, tol):
        kind = seg["kind"]
        if kind == "straight":
            target = float(seg["target_m"])
            tol_m = max(float(tol["translation_abs_m"]), float(tol["translation_frac"]) * abs(target))
            progress = float(m.get("progress_m", 0.0))
            err = abs(progress - target)
            ok = (err <= tol_m and float(m.get("max_cross_track_abs_m", max_cross)) <= float(tol["straight_lateral_dev_max_m"]))
            m["final_translation_error_m"] = err
            m["translation_tolerance_m"] = tol_m
            return ok, None if ok else f"translation_error_{err:.3f}_or_lateral_{max_cross:.3f}"
        if kind == "circle":
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            target_cov = 2.0 * math.pi * float(seg["revolutions"])
            target_yaw = sign * target_cov
            yaw_err = abs(final_yaw_delta - target_yaw)
            coverage_deg_err = abs(math.degrees(final_yaw_delta - target_yaw))
            radius_err = abs(float(active_radius) - float(seg["radius_m"])) if math.isfinite(active_radius) else float("inf")
            # closure: distance from entry to final position is not stored in m directly; compute via caller?
            closure = float(m.get("closure_m", float("nan")))
            m["circle_yaw_error_deg"] = math.degrees(yaw_err)
            m["circle_radius_error_m"] = radius_err
            ok = (math.degrees(yaw_err) <= float(tol["circle_angular_coverage_abs_deg"])
                  and radius_err <= float(tol["circle_radius_abs_err_m"])
                  and (not math.isfinite(closure) or closure <= float(tol["circle_closure_max_m"])))
            return ok, None if ok else (f"yaw_err_deg={math.degrees(yaw_err):.2f},radius_err={radius_err:.3f},closure={closure:.3f}")
        if kind == "inplace_turn":
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            target_yaw = sign * abs(math.radians(float(seg["angle_deg"])))
            yaw_err = abs(final_yaw_delta - target_yaw)
            trans = float(m.get("max_inplace_displacement_m", max_disp))
            m["turn_yaw_error_deg"] = math.degrees(yaw_err)
            m["inplace_translation_m"] = float(m.get("inplace_translation_m", 0.0))
            m["max_inplace_translation_m"] = trans
            ok = (math.degrees(yaw_err) <= float(tol["turn_abs_deg"])
                  and trans <= float(tol["inplace_translation_max_m"]))
            return ok, None if ok else f"yaw_err_deg={math.degrees(yaw_err):.2f},trans={trans:.3f}"
        if kind == "pivot":
            sign = -1.0 if seg["direction"] == "cw" else 1.0
            target_yaw = sign * abs(math.radians(float(seg["angle_deg"])))
            yaw_err = abs(final_yaw_delta - target_yaw)
            drift = float(m.get("max_pivot_drift_m", max_pivot_drift))
            m["pivot_yaw_error_deg"] = math.degrees(yaw_err)
            m["pivot_drift_max_m"] = drift
            ok = (math.degrees(yaw_err) <= float(tol["pivot_yaw_abs_deg"])
                  and drift <= float(tol["pivot_point_drift_max_m"]))
            return ok, None if ok else f"yaw_err_deg={math.degrees(yaw_err):.2f},pivot_drift={drift:.3f}"
        return False, "unknown_segment_kind"

    # ------------------------------------------------------------------ top-level episode
    def run(self, case: dict) -> dict:
        self.episode_case = case
        t0_wall = time.monotonic()
        st = self.s.reset_fallen_request(case)
        initial_class = st["start_classification"]["actual_class"]
        # tick 0 trace entry
        self.skill = "NONE"
        self.subphase = "INIT"
        self.segment_label = ""
        self.trace_tick(st, values={"gate_accept": 0.0})
        init_snapshot = {
            "case_id": case["case_id"], "requested_pose": case.get("pose"),
            "actual_class": initial_class,
            "start_valid": bool(st["start_valid"]), "initial_admissible": bool(st["initial_admissible"]),
            "classification": st["start_classification"],
            "initial_q_rad": st["joint_pos"][0].detach().cpu().numpy().tolist(),
            "initial_quat_xyzw": st["root_quat_w"][0].detach().cpu().numpy().tolist(),
            "initial_pos_local": st["local_pos"][0].detach().cpu().numpy().tolist(),
            "initial_lin_vel_w": st["root_lin_vel_w"][0].detach().cpu().numpy().tolist(),
            "initial_ang_vel_b": st["root_ang_vel_b"][0].detach().cpu().numpy().tolist(),
            "initial_foot_forces": st["foot_force_w"][0].detach().cpu().numpy().tolist(),
            "initial_com_xy_local": st["com_xy_local"][0].detach().cpu().numpy().tolist(),
            "friction_requested": case.get("friction"), "friction_readback": st.get("friction_readback"),
            "settle_ticks": case.get("settle_ticks", 75),
        }
        self.initial_snapshot = init_snapshot
        ok = True
        fail_cause = None
        if not st["start_valid"]:
            self.subphase = "FAILED"
            self.skill = "FAIL"
            fail_cause = "invalid_start"
            ok = False
            self.event("episode_failed", cause=fail_cause)
        else:
            ok, st, cause = self.run_recover(st)
            if not ok:
                fail_cause = cause
            if ok:
                # recovery actor reference is the one selected for this episode
                rec_actor = self.adapters["recover"][initial_class]
                ok, st, cause = self.run_stabilize(st, rec_actor)
                if not ok:
                    fail_cause = cause
            if ok:
                pose_segments_1 = self._pose_segment_defs_main()
                ok, st, cause = self.run_keep_pose(st, pose_segments_1, phase_label="STABILIZE",
                                                   require_enter=True)
                if not ok:
                    fail_cause = cause
            if ok:
                ok, st, cause = self.run_walk(st)
                if not ok:
                    fail_cause = cause
            if ok:
                pose_segments_2 = self._pose_segment_defs_final()
                ok, st, cause = self.run_keep_pose(st, pose_segments_2, phase_label="WALK",
                                                   require_enter=True)
                if not ok:
                    fail_cause = cause
        if ok:
            self.skill = "END"
            self.subphase = "END"
            self.event("episode_complete", success=True)
        else:
            self.subphase = "FAILED"
            self.skill = "FAIL"
            self.event("episode_failed", cause=fail_cause, final_admissible=bool(self.s.admissible_latch))
        wall_s = time.monotonic() - t0_wall
        arrays = self.trace.arrays()
        result = {
            "schema": "autorobot_v17.episode.v1",
            "case_id": case["case_id"],
            "requested_pose": case.get("pose"),
            "actual_class": initial_class,
            "seed": case.get("request_seed"),
            "success": bool(ok),
            "end_reason": "END" if ok else str(fail_cause),
            "failure_cause": None if ok else str(fail_cause),
            "control_ticks": int(self.s.tick),
            "sim_duration_s": float(self.s.tick * CONTROL_DT),
            "wall_s": float(wall_s),
            "initial_state": init_snapshot,
            "events": self.events,
            "segments": self.segments,
            "trace_n": int(self.trace.n),
            "trace_fields": sorted(arrays.keys()),
            "trace_shape": [int(self.trace.n)],
            "trace_arrays": arrays,
            "case": case,
            "actors": {k: (v.manifest() if hasattr(v, "manifest") else None) for k, v in self.adapters["meta"].items()},
            "protocol_camera": self.prot.get("camera"),
            "physical_action_bus": {
                "max_abi_error_rad": None,
                "note": "per-tick ABI error checked <=1e-5; trace contains applied_target and requested_target",
            },
        }
        return result

    def _pose_segment_defs_main(self):
        T = DPPC_TARGETS
        hold = self.prot["keep_pose"]["hold_s"]
        to = 10.0
        return [
            {"id": "3_pose_sit", "target_name": "SIT", "target_pair": T["SIT"],
             "hold_s": hold["SIT"], "timeout_s": to},
            {"id": "4_pose_stand_ready", "target_name": "STAND", "target_pair": T["STAND"],
             "hold_s": hold["READY"], "timeout_s": to},
            {"id": "5a_pose_sniff", "target_name": "SNIFF", "target_pair": T["SNIFF"],
             "hold_s": hold["SNIFF"], "timeout_s": to},
            {"id": "5b_pose_look_up", "target_name": "LOOK_UP", "target_pair": T["LOOK_UP"],
             "hold_s": hold["LOOK_UP"], "timeout_s": to},
            {"id": "5c_pose_ready", "target_name": "STAND", "target_pair": T["STAND"],
             "hold_s": hold["READY"], "timeout_s": to, "require_ready_for_walk": True},
        ]

    def _pose_segment_defs_final(self):
        T = DPPC_TARGETS
        hold = self.prot["keep_pose"]["hold_s"]
        return [
            {"id": "13_pose_sit_final", "target_name": "SIT", "target_pair": T["SIT"],
             "hold_s": hold["FINAL_SIT"], "timeout_s": 10.0},
            {"id": "14_pose_low_final", "target_name": "LOW", "target_pair": T["LOW"],
             "hold_s": hold["FINAL_LOW"], "timeout_s": 12.0},
        ]
