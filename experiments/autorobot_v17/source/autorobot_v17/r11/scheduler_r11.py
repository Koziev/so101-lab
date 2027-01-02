"""Round 1.1 scheduler: revised functional stabilization gate and scenarios A/B/C."""
from __future__ import annotations

import copy
import hashlib
import math
import time
from collections import deque

import numpy as np
import torch

from ..paths import add_source_paths
add_source_paths()
from ..constants import ACTION_SCALE_RAD, CONTROL_DT, DPPC_TARGETS, MAX_EPISODE_TICKS
from ..metrics import (
    c15_metrics, load_r3_target_cfg, pose_metrics, yaw_from_quat_np, wrap_angle,
    twist_for_pivot, HEAD_X_M, HEAD_Y_M, HEAD_Z_M, REAR_PIVOT_M,
)
from ..scheduler import EpisodeRunner, TraceBuffer, make_v15_state
from ..util import read_json, sha256_file, utc_now
from .gate_r11 import (
    ReadinessDwell, evaluate_old_r1_gate_counterfactual, evaluate_stabilize_ready_r11,
)
from .protocol_r11 import R1_PROTOCOL_PATH, R1_PROTOCOL_EXPECTED_SHA


class TraceBufferR11(TraceBuffer):
    SCALARS = TraceBuffer.SCALARS + [
        "r11_gate_pass", "r11_gate_ready", "r11_dwell", "old_gate_pass",
        "r11_loaded_paws", "r11_total_foot_fraction", "r11_max_nonfoot_n",
        "r11_total_nonfoot_n", "r11_min_clearance", "r11_drift_2s",
        "r11_root_height", "r11_h_front", "r11_h_rear", "r11_h_mid",
        "c15_dwell", "c15_tick_ok",
    ]
    VECTORS = dict(TraceBuffer.VECTORS)
    VECTORS["r11_foot_vertical_force"] = 4
    VECTORS["r11_nonfoot_force_norm"] = 19


def torso_heights_r11(st: dict) -> dict:
    root_pos = st["root_pos_w"][0].detach().cpu().numpy().astype(np.float64)
    quat = st["root_quat_w"][0].detach().cpu().numpy().astype(np.float64)
    from v15skills.geometry import quat_to_matrix_np
    R = quat_to_matrix_np(quat)
    origin = st["env_origin"][0].detach().cpu().numpy().astype(np.float64)
    pf = root_pos + R @ np.array([0.20, 0.0, 0.0])
    pr = root_pos + R @ np.array([-0.20, 0.0, 0.0])
    n = np.array([0.0, 0.0, 1.0])
    hf = float(np.dot(pf - origin, n)); hr = float(np.dot(pr - origin, n))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, (hf - hr) / 0.40))))
    return {"h_front": hf, "h_rear": hr, "h_mid": 0.5 * (hf + hr), "pitch_deg": pitch,
            "root_height_m": float(root_pos[2] - origin[2])}


def _keep_obs_probe(state: dict, base) -> list[float]:
    from v15skills.obs import dppc_state_features
    try:
        feats = dppc_state_features(
            state["root_pos_w"], state["root_quat_w"], state["root_lin_vel_w"],
            state["root_ang_vel_b"], state["joint_pos"], state["joint_vel"],
            base.ad.prev_action, state["plane_origin_w"], state["plane_normal"],
            base.ad.heading_yaw, base.ad.cmd_hf, base.ad.cmd_hr, base.ad.anchor_xy,
            state["foot_pos_w"], state["foot_contact"])
        return feats["obs"][0].detach().cpu().numpy().astype(float).tolist()
    except Exception as e:
        return [float("nan")]


def _walk_obs_probe(state: dict, base, prev_before, delivered) -> list[float]:
    from ..metrics import twist_for_pivot
    from v15skills.obs import walk_dpvc_observation
    try:
        obs = walk_dpvc_observation(
            state["root_lin_vel_b"], state["root_ang_vel_b"], state["projected_gravity_b"],
            delivered[0], delivered[1], delivered[2],
            state["joint_pos"], state["joint_vel"], prev_before)
        return obs[0].detach().cpu().numpy().astype(float).tolist()
    except Exception:
        return [float("nan")]


class ProbeKeepAdapter:
    def __init__(self, base, owner):
        self._base = base
        self._owner = owner
        self._pending = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def enter(self, state, command, transition_context=None):
        res = self._base.enter(state, command, transition_context)
        if res.get("accepted", False):
            # Integration bugfix (R1.1, documented): the source v15 KeepPoseAdapter captures
            # anchor_xy as a slice/view of root_pos_w.  In v17 the state tensor is a zero-copy
            # view of the simulator buffer mutated in place each physics step, so the stored
            # anchor tracked the current root instead of the activation anchor (drift=0 always,
            # actor never received anchor-restoration signal).  Clone to preserve the v15
            # capture-on-activate contract without modifying the frozen actor or source code.
            try:
                if getattr(self._base.ad, "anchor_xy", None) is not None and torch.is_tensor(self._base.ad.anchor_xy):
                    self._base.ad.anchor_xy = self._base.ad.anchor_xy.detach().clone()
                    res["captured_anchor_xy"] = self._base.ad.anchor_xy[0].detach().cpu().numpy().tolist()
                    res["anchor_cloned_in_r11"] = True
            except Exception:
                pass
            self._owner._begin_probe("KEEP_POSE", state, command, res, self._base)
            self._pending = True
        return res

    def update_command(self, command, state):
        return self._base.update_command(command, state)

    def infer(self, state, state_history=None):
        obs = None
        if self._pending:
            obs = _keep_obs_probe(state, self._base)
            self._owner._note_probe_obs("KEEP_POSE", obs)
        tgt = self._base.infer(state, state_history)
        if self._pending:
            self._owner._end_probe("KEEP_POSE", tgt)
            self._pending = False
        return tgt

    def status(self, state):
        return self._base.status(state)

    def manifest(self):
        return self._base.manifest()


class ProbeWalkAdapter:
    def __init__(self, base, owner):
        self._base = base
        self._owner = owner
        self._pending = False

    def __getattr__(self, name):
        return getattr(self._base, name)

    def enter(self, state, command, transition_context=None):
        res = self._base.enter(state, command, transition_context)
        if res is not None:
            self._owner._begin_probe("WALK_DPVC", state, command, res, self._base)
            self._pending = True
        return res

    def update_command(self, command, state):
        return self._base.update_command(command, state)

    def infer(self, state, state_history=None):
        prev_before = self._base.ad.prev_action.clone() if self._base.ad.prev_action is not None else torch.zeros((1, 12), device=self._owner.s.device)
        tgt = self._base.infer(state, state_history)
        if self._pending:
            deliv = self._base.delivered()[0].detach().cpu().numpy().astype(float).tolist()
            obs = _walk_obs_probe(state, self._base, prev_before, deliv)
            self._owner._note_probe_obs("WALK_DPVC", obs)
            self._owner._end_probe("WALK_DPVC", tgt)
            self._pending = False
        return tgt

    def delivered(self):
        return self._base.delivered()

    def status(self, state):
        return self._base.status(state)

    def manifest(self):
        return self._base.manifest()


class EpisodeRunnerR11(EpisodeRunner):
    def __init__(self, session, prot: dict, adapters: dict, render: bool = False,
                 video_capture=None, heartbeat=None, wall_deadline_monotonic=None):
        super().__init__(session, prot, adapters, render=render, video_capture=video_capture,
                         heartbeat=heartbeat, wall_deadline_monotonic=wall_deadline_monotonic)
        self.trace = TraceBufferR11(session.device, MAX_EPISODE_TICKS + 5)
        # Probe wrappers for transition observation/action continuity records
        ad_copy = dict(self.adapters)
        ad_copy["keep"] = ProbeKeepAdapter(adapters["keep"], self)
        ad_copy["walk"] = ProbeWalkAdapter(adapters["walk"], self)
        self.adapters = ad_copy
        self.probes = []
        self._active_probe = None
        self.r11_gate_cfg = prot["stabilize"]["functional_readiness_gate"]
        r1p = read_json(R1_PROTOCOL_PATH) if R1_PROTOCOL_PATH.exists() else None
        if r1p is not None:
            if sha256_file(R1_PROTOCOL_PATH) != R1_PROTOCOL_EXPECTED_SHA:
                # R1 frozen protocol must not change; fail fast if tampered
                raise RuntimeError("R1 frozen protocol SHA mismatch")
            self.old_gate_cfg = r1p["stabilize"]["takeover_gate"]
        else:
            self.old_gate_cfg = {
                "tilt_max_deg": 20.0, "root_linear_speed_max_mps": 0.10,
                "root_angular_speed_max_radps": 0.50, "max_joint_speed_radps": 0.50,
                "root_height_local_min_m": 0.16, "root_height_local_max_m": 0.38,
                "min_loaded_paws": 3, "min_total_foot_vertical_force_fraction_of_weight": 0.80,
                "unsafe_nonfoot_body_force_max_n": 1.0, "joint_limit_numerical_tolerance_rad": 0.001,
            }
        self._c15_cfg = load_r3_target_cfg()
        self.r11_summary = {}

    def event(self, event_kind: str, **kwargs):
        # R1 run_walk passes seg["kind"] via **seg_ev; map it to avoid clashing with event()'s kind parameter.
        if "kind" in kwargs:
            kwargs["segment_kind"] = kwargs.pop("kind")
        return super().event(event_kind, **kwargs)

    def base_safety_flags(self, st: dict) -> dict:
        """Source-faithful safety for KEEP_POSE/WALK.

        Recovery and stabilization use the exact v16 R2 flag/latch predicates in
        their own methods.  For KEEP_POSE/WALK, original v15/v14 source safety
        did not terminate on hardware joint-limit excursions (native DPPC raw
        action targets exceed limits in 5.2% of prior v15 holdout rows and are
        penalized, not terminated).  Keep them as diagnostics and retain all
        hazardous-contact/fall/finite/fence/penetration semantics.
        """
        flags = dict(BaseRunnerBaseSafety(self, st)) if False else super().base_safety_flags(st)
        actual_jl = bool(flags.get("joint_limit", False))
        flags["joint_limit"] = False
        flags["r2_joint_limit_diagnostic"] = actual_jl
        flags["any_flag_tick"] = bool(flags.get("nonfinite") or flags.get("severe_base_head")
                                      or flags.get("severe_leg") or flags.get("severe_impact")
                                      or flags.get("out_of_arena_low_z") or flags.get("out_of_arena_high_z")
                                      or flags.get("wall_or_fence_contact"))
        return flags

    # ------------------------------------------------------------ probes
    def _begin_probe(self, skill, state, command, enter_res, base):
        pre_tick = int(self.s.tick)
        st_summary = {
            "tick": pre_tick, "time_s": pre_tick * CONTROL_DT,
            "skill": skill, "command": command if not isinstance(command, dict) else "dict",
            "enter_result": enter_res,
            "pre_q": state["joint_pos"][0].detach().cpu().numpy().tolist(),
            "pre_quat": state["root_quat_w"][0].detach().cpu().numpy().tolist(),
            "pre_pos_local": (state["root_pos_w"][0] - state["plane_origin_w"][0]).detach().cpu().numpy().tolist(),
            "pre_lin_vel_w": state["root_lin_vel_w"][0].detach().cpu().numpy().tolist(),
            "pre_ang_vel_b": state["root_ang_vel_b"][0].detach().cpu().numpy().tolist(),
            "pre_foot_contact": state["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
            "pre_applied_target": state.get("prev_joint_target", self.s.last_applied_target)[0].detach().cpu().numpy().tolist(),
        }
        if skill == "KEEP_POSE":
            st_summary.update({
                "prev_raw_action_codec": ((state["prev_joint_target"] - self.s.default_joint_pos) / ACTION_SCALE_RAD)[0].detach().cpu().numpy().tolist() if "prev_joint_target" in state else None,
                "captured_heading_yaw": enter_res.get("captured_heading"),
                "captured_anchor_xy": enter_res.get("captured_anchor_xy"),
                "cmd_hf_cmd_hr": list(command) if not isinstance(command, str) else str(command),
            })
        self._active_probe = st_summary

    def _note_probe_obs(self, skill, obs):
        if self._active_probe is not None:
            self._active_probe["observation_dim"] = len(obs) if obs is not None else None
            self._active_probe["observation"] = obs
            if obs:
                self._active_probe["observation_sha256"] = hashlib.sha256(
                    np.ascontiguousarray(np.asarray(obs, dtype=np.float32)).tobytes()).hexdigest()

    def _end_probe(self, skill, target):
        if self._active_probe is None:
            return
        p = dict(self._active_probe)
        p["attempted_target"] = target[0].detach().cpu().numpy().tolist()
        p["first_action_trace_tick"] = int(self.s.tick) + 1
        p["target_delta_from_prev_applied"] = float(
            (target[0] - torch.as_tensor(p.get("pre_applied_target", target[0].detach().cpu().numpy().tolist()),
                                          device=target.device, dtype=torch.float32)).abs().max().item())
        self.probes.append(p)
        self.event("transition_probe_first_tick", **{
            k: p[k] for k in ("skill", "tick", "time_s", "observation_dim", "observation_sha256",
                              "target_delta_from_prev_applied", "first_action_trace_tick")
            if k in p})
        self._active_probe = None

    def _finalize_probes(self, arrays: dict):
        for p in self.probes:
            pre = int(p["tick"]); post = pre + 1
            if post < len(arrays.get("tick", [])):
                p["post_q"] = arrays["q"][post].tolist() if post < len(arrays["q"]) else None
                p["post_applied_target"] = arrays["applied_target"][post].tolist() if "applied_target" in arrays else None
                p["post_foot_contact"] = arrays["foot_contact"][post].astype(bool).tolist() if "foot_contact" in arrays else None
                p["post_foot_force_w"] = arrays["foot_force_w"][post].tolist() if "foot_force_w" in arrays else None
                p["post_lin_vel_w"] = arrays["lin_vel_w"][post].tolist() if "lin_vel_w" in arrays else None
                p["post_ang_vel_b"] = arrays["ang_vel_b"][post].tolist() if "ang_vel_b" in arrays else None
                p["applied_target_abi_error_rad"] = float(max(abs(np.asarray(p["post_applied_target"]) - np.asarray(p["attempted_target"])))) if p.get("post_applied_target") is not None else None
                p["contact_changed"] = bool(p.get("pre_foot_contact") != p.get("post_foot_contact"))
            # remove very long q/list duplicates? keep observation vector (required)
        return self.probes

    # ------------------------------------------------------------ stabilize with R1.1 gate
    def run_stabilize_r11(self, st: dict, rec_actor):
        self.skill = "STABILIZE"
        self.subphase = "ACTIVE"
        self.segment_label = "stabilize"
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
                   actor_kind="learned_R3" if is_learned else "DIRECT_COMPARATOR_NOT_ALL_LEARNED")
        cfg_gate = self.r11_gate_cfg
        old_cfg = self.old_gate_cfg
        init_adm = bool(st["admissible_latch"][0].item())
        phase_r2_ok = bool(init_adm and not bool(st["flags_out"]["any_flag"][0].item()) and st["state_finite"][0].item())
        phase_flag_counts = {k: 0 for k in ("finite", "severe_base_head", "severe_leg", "severe_impact",
                                            "joint_limit", "out_of_arena_radius", "out_of_arena_low_z",
                                            "out_of_arena_high_z", "torque_sat_fraction")}
        prev_target = st["applied_target"].clone()
        c15_dwell = 0; c15_max_dwell = 0; first_terminal_tick = None
        dwell = ReadinessDwell(int(cfg_gate["continuous_window_observations"]))
        old_gate_max_dwell = 0; old_dwell_run = 0; old_gate_ever = False
        com_hist = []
        root_xy_hist = deque(maxlen=int(cfg_gate["continuous_window_observations"]))
        stab_ticks = 0
        max_tilt = 0.0; max_target_delta = 0.0
        first_stab_info = None
        last_gate = None; last_old_gate = None; last_cm = None; last_torso = None
        last_drift = None
        while stab_ticks < int(self.prot["stabilize"]["max_horizon_ticks"]):
            if self.check_episode_deadline():
                self.subphase = "FAILED"
                self.event("episode_deadline")
                return False, st, "episode_deadline"
            stab_ticks += 1
            # first-tick learned observation probe before action
            first_tick_obs = None
            if stab_ticks == 1 and is_learned:
                try:
                    quat_np = st["root_quat_w"][0].detach().cpu().numpy().astype(np.float64)
                    com_np = st["com_xy_local"][0].detach().cpu().numpy().astype(np.float64)
                    obs_t, disp_t = ad_stab.ad.observation(quat_np, com_np)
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
                first_stab_info.update({
                    "post_foot_contact": st_new["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
                    "post_foot_force_w": st_new["foot_force_w"][0].detach().cpu().numpy().tolist(),
                    "actual_applied_target": st_new["applied_target"][0].detach().cpu().numpy().tolist(),
                    "actual_target_delta": td, "within_slew": bool(td <= 0.24 + 1e-6),
                    "post_step_count": int(st_new["step_ticks"]),
                })
            ad_stab.observe_post_physics(st_new, st_new["applied_target"], st_new["com_xy_local"][0])
            fo = st_new["flags_out"]
            anyflag = bool(fo["any_flag"][0].item())
            for fn in phase_flag_counts:
                phase_flag_counts[fn] += int(bool(fo["flags"][fn][0].item()))
            pf = bool(st_new["state_finite"][0].item())
            adm_latch = bool(st_new["admissible_latch"][0].item())
            phase_r2_ok = bool(phase_r2_ok and adm_latch and pf and not anyflag)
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
                last2s_exc = float(np.max(np.linalg.norm(np.asarray(com_hist[-100:]) - com_hist[-101], axis=-1)))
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
            gate = evaluate_stabilize_ready_r11(st_new, cfg_gate, weight, last_drift, phase_r2_ok,
                                                self.s.body_names, extra_flags_zero=not anyflag)
            old_gate = evaluate_old_r1_gate_counterfactual(st_new, old_cfg, weight)
            last_gate = gate; last_old_gate = old_gate
            gate_full_pass = bool(gate["pass"] and pf and adm_latch and phase_r2_ok and not anyflag)
            dwell.update(stab_ticks, gate_full_pass)
            if old_gate.get("pass", False) and pf and adm_latch and phase_r2_ok and not anyflag:
                old_dwell_run += 1; old_gate_max_dwell = max(old_gate_max_dwell, old_dwell_run); old_gate_ever = True
            else:
                old_dwell_run = 0
            # trace
            self.trace_tick(st_new, values={
                "gate_accept": float(gate["pass"]), "gate_ready": float(dwell.dwell >= int(cfg_gate["continuous_window_observations"])),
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
            }, vectors={
                "requested_target": req, "actor_action": act_norm,
                "r11_foot_vertical_force": st_new["foot_force_w"][..., 2].reshape(1, 4),
                "r11_nonfoot_force_norm": st_new["body_force_norm"].reshape(1, -1),
            })
            st = st_new
            if not pf or anyflag or not adm_latch:
                self.subphase = "FAILED"
                self.event("safety_violation", phase="STABILIZE",
                           flags={k: int(bool(v[0].item())) for k, v in fo["flags"].items()},
                           flag_bits=int(fo["flag_bits"]), phase_flag_counts=phase_flag_counts)
                self.segments.append({
                    "skill": "STABILIZE", "success": False, "failure_cause": "r2_safety_violation",
                    "stab_ticks": stab_ticks, "duration_s": stab_ticks * CONTROL_DT,
                    "phase_r2_flag_tick_counts": phase_flag_counts, "phase_admissible_all": phase_r2_ok,
                    "strict_c15_at_switch": False, "enhanced_c15_at_switch": False,
                    "functional_readiness": last_gate, "old_r1_gate_counterfactual": last_old_gate,
                    "c15_last": last_cm, "first_step": first_stab_info,
                })
                return False, st, "r2_safety_violation_stabilize"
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
                })
                return True, st, None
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
                   no_late_handoff=True)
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
        })
        return False, st, "stabilize_timeout_no_safe_takeover"

    # ------------------------------------------------------------ protocol-driven pose/walk helpers
    def _pose_defs_from_list(self, lst):
        out = []
        for s in lst:
            name = s["target"]
            pair = DPPC_TARGETS[name]
            d = {"id": s["id"], "target_name": name, "target_pair": pair,
                 "hold_s": float(s["hold_s"]), "timeout_s": float(s["timeout_s"])}
            if s.get("require_ready_for_walk"):
                d["require_ready_for_walk"] = True
            out.append(d)
        return out

    def _with_walk_segments(self, segments, fn):
        old = self.prot
        prot2 = copy.deepcopy(old)
        prot2["walk"]["segments"] = segments
        self.prot = prot2
        try:
            return fn()
        finally:
            self.prot = old

    def make_walk_state(self, st):
        # Ensure source WalkDPVCAdapter initializes its previous action codec from the
        # actual last applied target at every KEEP_POSE->WALK activation.
        return make_v15_state(st, self.s, prev_joint_target=st.get("applied_target"))

    def run_keep_pose_r11(self, st, segments, phase_label, continue_on_accuracy_failure=False,
                          source_p4_ready=False):
        return self.run_keep_pose(st, segments, phase_label, require_enter=True,
                                  continue_on_accuracy_failure=continue_on_accuracy_failure,
                                  source_p4_ready=source_p4_ready)

    def _initial_snapshot_r11(self, st, case, scenario):
        return {
            "case_id": case.get("case_id"), "scenario": scenario,
            "requested_pose": case.get("pose"), "actual_class": st.get("start_classification", {}).get("actual_class", "upright"),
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
            "case": case,
        }

    def run_keep_pose(self, st: dict, segment_defs: list[dict], phase_label: str,
                      require_enter: bool = True, continue_on_accuracy_failure: bool = False,
                      source_p4_ready: bool = False):
        self.skill = "KEEP_POSE"
        self._r11_pose_failures = []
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
            if source_p4_ready:
                # v15 P4 source handover contract: 25-tick (0.5 s) in-tolerance dwell, no all-four-paw requirement.
                ready_ticks = 25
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
                    ev = {"skill": "KEEP_POSE", "segment": seg["id"], "target": target_name,
                          "success": False, "failure_cause": "timeout",
                          "duration_s": seg_ticks * CONTROL_DT, "dwell_s": max(0, dwell) * CONTROL_DT,
                          "max_dwell_s": max(0, max_dwell - 1) * CONTROL_DT,
                          "ready_dwell_s": max(0, ready_dwell) * CONTROL_DT,
                          "max_ready_dwell_s": max(0, max_ready_dwell - 1) * CONTROL_DT,
                          "max_errors": max_err, "last_pose_metrics": last_pm}
                    self.segments.append(ev)
                    self.event("keep_pose_segment_timeout", **ev)
                    if continue_on_accuracy_failure:
                        self._r11_pose_failures.append(seg["id"] + ":timeout")
                        break
                    self.subphase = "FAILED"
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
                    if source_p4_ready:
                        rcond = bool(pm["in_tol"] and base_f <= 1.0 and pm["h_mid"] > 0.10
                                     and pm["safe_pose"] and not sf["any_flag_tick"])
                    else:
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
        if self._r11_pose_failures:
            self.subphase = "FAILED"
            return False, st, "keep_pose_accuracy_failures:" + ",".join(self._r11_pose_failures)
        return True, st, None
    def run_walk(self, st: dict, continue_on_accuracy_failure: bool = False):
        self.skill = "WALK"
        self.subphase = "ACTIVE"
        self._r11_walk_failures = []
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
                    if continue_on_accuracy_failure:
                        stop_info = {"reason": "timeout", "active_ticks": active_ticks,
                                     "stop_elapsed_s": active_ticks * CONTROL_DT}
                        break
                    self.subphase = "FAILED"
                    ev = {"skill": "WALK", "segment": label, "kind": seg["kind"],
                          "success": False, "failure_cause": "timeout",
                          "duration_s": active_ticks * CONTROL_DT, "metrics": last_metrics}
                    self.segments.append(ev)
                    self.event("walk_segment_timeout", **ev)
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
                if continue_on_accuracy_failure:
                    self._r11_walk_failures.append(f"{label}:{seg_fail_reason}")
                    self.event("walk_segment_accuracy_failed", segment=label, reason=seg_fail_reason)
                else:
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
        if self._r11_walk_failures:
            self.subphase = "FAILED"
            return False, st, "walk_segments_accuracy_failures:" + ";".join(self._r11_walk_failures)
        return True, st, None
    def run_scenario(self, case: dict, opts: dict | None = None) -> dict:
        opts = opts or {}
        scenario = opts.get("scenario") or case.get("scenario") or "A_upright"
        self.episode_case = case
        t0_wall = time.monotonic()
        initial_class = None
        ok = True; fail_cause = None
        if scenario in ("A_upright", "A_walk_first", "A_upright_p4_source_guard_diag"):
            st = self.s.reset_standing(root_z=0.30, yaw=0.0, settle_ticks=40, friction=1.0)
            initial_class = "upright"
            self.skill = "NONE"; self.subphase = "INIT"; self.segment_label = ""
            self.trace_tick(st, values={"gate_accept": 0.0})
            self.initial_snapshot = self._initial_snapshot_r11(st, case, scenario)
            self.event("upright_reset_physically_settled", initial_state=self.initial_snapshot)
            pose_segs_main = self._pose_defs_from_list(self.prot["tests"]["A_upright"]["pose_sequence"])
            pose_segs_final = self._pose_defs_from_list(self.prot["tests"]["A_upright"]["final_pose_sequence"])
            if scenario in ("A_upright", "A_upright_p4_source_guard_diag"):
                src_p4 = bool(scenario == "A_upright_p4_source_guard_diag")
                if src_p4:
                    self.event("p4_source_contract_diagnostic_label",
                               label="SOURCE-CONTRACT DIAGNOSTIC / NOT STRICT R1 GATE",
                               source_v15_p4_ready_ticks=25,
                               source_v15_p4_requirements="height <=0.03 m, pitch/roll/heading <=5 deg, speed<=0.05, drift<=0.05, base_contact<=1 N, h_mid>0.10; NO all-four-paw contact requirement",
                               v17_r1_ready_requirements="all_four_paws contact + 1.0 s dwell + R2 safe + 2.0 s pose dwell")
                ok, st, cause = self.run_keep_pose_r11(st, pose_segs_main, "RESET",
                                                       source_p4_ready=src_p4)
                if not ok: fail_cause = cause
                if ok:
                    if src_p4:
                        # capture measured v17 vs source readiness evidence at handover
                        ad_keep = self.adapters["keep"]
                        pm_now = pose_metrics(st, DPPC_TARGETS["STAND"][0], DPPC_TARGETS["STAND"][1],
                                              float(ad_keep.ad.heading_yaw[0].item()),
                                              ad_keep.ad.anchor_xy[0].detach().cpu().numpy(),
                                              target_name="STAND")
                        self.event("p4_source_guard_switch_to_walk", measured_pose_metrics=pm_now,
                                   all_four_paws_at_switch=pm_now["all_four_paws"],
                                   v17_r1_gate_would_pass=bool(pm_now["all_four_paws"] and pm_now["pose_ok"]
                                                               and pm_now["contact_ok"]
                                                               and pm_now["base_contact_force_n"] <= 1.0),
                                   source_v15_p4_guard_pass=bool(pm_now["in_tol"]
                                                                 and pm_now["base_contact_force_n"] <= 1.0
                                                                 and pm_now["h_mid"] > 0.10))
                    ok, st, cause = self.run_walk(st)
                    if not ok: fail_cause = cause
                if ok:
                    ok, st, cause = self.run_keep_pose_r11(st, pose_segs_final, "WALK")
                    if not ok: fail_cause = cause
            else:
                # walking-first diagnostic; continue through commands if safe when enabled
                cont = bool(opts.get("continue_on_accuracy_failure", True))
                ok1, st, cause1 = self.run_walk(st, continue_on_accuracy_failure=cont)
                self.r11_summary["walk_first_walk_ok"] = bool(ok1)
                if not ok1: fail_cause = cause1
                # attempt pose sequence if safe (state finite and no severe flags)
                safe_after = bool(st["state_finite"][0].item() and not bool(st["flags_out"]["any_flag"][0].item()))
                ok2 = False; cause2 = "not_attempted_unsafe_after_walk"
                if safe_after:
                    ok2, st, cause2 = self.run_keep_pose_r11(st, pose_segs_main, "WALK",
                                                              continue_on_accuracy_failure=cont)
                self.r11_summary["walk_first_poses_ok"] = bool(ok2)
                if not ok2 and fail_cause is None: fail_cause = cause2
                ok3 = False; cause3 = "not_attempted_unsafe_after_poses"
                safe_for_return = bool(st["state_finite"][0].item() and not bool(st["flags_out"]["any_flag"][0].item())
                                       and not bool(self.base_safety_flags(st).get("fall", True)))
                ad_keep = self.adapters["keep"]
                pm_ret = pose_metrics(st, DPPC_TARGETS["STAND"][0], DPPC_TARGETS["STAND"][1],
                                      float(ad_keep.ad.heading_yaw[0].item()),
                                      ad_keep.ad.anchor_xy[0].detach().cpu().numpy(), target_name="STAND")
                r1_ready_ret = bool(pm_ret["pose_ok"] and pm_ret["all_four_paws"]
                                    and pm_ret["base_contact_force_n"] <= 1.0 and pm_ret["contact_ok"]
                                    and not bool(self.base_safety_flags(st).get("any_flag_tick", False)))
                self.event("walk_first_return_walk_guard_check", measured_pose_metrics=pm_ret,
                           r1_ready_to_walk=r1_ready_ret, all_four_paws=pm_ret["all_four_paws"])
                if safe_after and safe_for_return and r1_ready_ret:
                    fwd = copy.deepcopy([s for s in self.prot["walk"]["segments"] if s["id"] == "walk_forward"][0])
                    fwd["target_m"] = float(opts.get("return_walk_target_m", 1.0))
                    ok3, st, cause3 = self._with_walk_segments([fwd], lambda: self.run_walk(st, continue_on_accuracy_failure=cont))
                elif safe_after and safe_for_return and not r1_ready_ret:
                    cause3 = "return_walk_blocked_by_r1_ready_gate:all_four_paws_or_pose_not_ready"
                    self.r11_summary["walk_first_return_walk_blocked"] = True
                self.r11_summary["walk_first_return_walk_ok"] = bool(ok3)
                if not ok3 and fail_cause is None: fail_cause = cause3
                ok = bool(ok1 and ok2 and ok3)
                if not ok and fail_cause is None:
                    fail_cause = "walk_first_phase_failed"
        elif scenario == "walk_calibration":
            st = self.s.reset_standing(root_z=0.30, yaw=0.0, settle_ticks=40, friction=1.0)
            initial_class = "upright"
            self.skill = "NONE"; self.subphase = "INIT"; self.segment_label = ""
            self.trace_tick(st, values={"gate_accept": 0.0})
            self.initial_snapshot = self._initial_snapshot_r11(st, case, scenario)
            self.event("walk_calibration_reset", ids=opts.get("segment_ids"))
            ids = set(opts.get("segment_ids", ["strafe_right", "strafe_left"]))
            segs = [copy.deepcopy(s) for s in self.prot["walk"]["segments"] if s["id"] in ids]
            ok, st, cause = self._with_walk_segments(segs, lambda: self.run_walk(st, continue_on_accuracy_failure=bool(opts.get("continue_on_accuracy_failure", True))))
            if not ok: fail_cause = cause
        elif scenario in ("B_learned", "C_direct"):
            st = self.s.reset_fallen_request(case)
            initial_class = st["start_classification"]["actual_class"]
            self.skill = "NONE"; self.subphase = "INIT"; self.segment_label = ""
            self.trace_tick(st, values={"gate_accept": 0.0})
            self.initial_snapshot = self._initial_snapshot_r11(st, case, scenario)
            self.event("reset_classified", actual_class=initial_class,
                       requested_pose=case.get("pose"), classification=st["start_classification"],
                       start_valid=bool(st["start_valid"]), initial_admissible=bool(st["initial_admissible"]),
                       friction=st.get("friction_readback"), settle_ticks=case.get("settle_ticks"))
            if not st["start_valid"]:
                ok = False; fail_cause = "invalid_start"
            else:
                ok, st, cause = self.run_recover(st)
                if not ok: fail_cause = cause
                if ok:
                    rec_actor = self.adapters["recover"][initial_class]
                    ok, st, cause = self.run_stabilize_r11(st, rec_actor)
                    if not ok: fail_cause = cause
                if ok:
                    stand_seg = [{"id": "B_pose_stand_ready", "target_name": "STAND",
                                  "target_pair": DPPC_TARGETS["STAND"], "hold_s": 2.0,
                                  "timeout_s": float(opts.get("stand_timeout_s", 10.0)),
                                  "require_ready_for_walk": True}]
                    ok, st, cause = self.run_keep_pose_r11(st, stand_seg, "STABILIZE")
                    if not ok: fail_cause = cause
                if ok:
                    walk_mode = opts.get("walk_mode", "forward")
                    if walk_mode == "full":
                        ok, st, cause = self.run_walk(st)
                        if not ok: fail_cause = cause
                        if ok and opts.get("include_final_poses", False):
                            finals = self._pose_defs_from_list(self.prot["tests"]["A_upright"]["final_pose_sequence"])
                            ok, st, cause = self.run_keep_pose_r11(st, finals, "WALK")
                            if not ok: fail_cause = cause
                    else:
                        fwd = copy.deepcopy([s for s in self.prot["walk"]["segments"] if s["id"] == "walk_forward"][0])
                        fwd["target_m"] = float(opts.get("forward_target_m", 2.0))
                        ok, st, cause = self._with_walk_segments([fwd], lambda: self.run_walk(st))
                        if not ok: fail_cause = cause
        else:
            raise ValueError(f"unknown scenario {scenario}")
        if ok:
            self.skill = "END"; self.subphase = "END"
            self.event("episode_complete", success=True)
        else:
            self.subphase = "FAILED"; self.skill = "FAIL"
            self.event("episode_failed", cause=fail_cause, final_admissible=bool(self.s.admissible_latch))
        arrays = self.trace.arrays()
        probes = self._finalize_probes(arrays)
        wall_s = time.monotonic() - t0_wall
        result = {
            "schema": "autorobot_v17.r11.episode.v1", "campaign": "V17-SWITCH-R01_1",
            "scenario": scenario, "case_id": case.get("case_id"),
            "requested_pose": case.get("pose"), "actual_class": initial_class,
            "seed": case.get("request_seed", case.get("seed")),
            "success": bool(ok), "end_reason": "END" if ok else str(fail_cause),
            "failure_cause": None if ok else str(fail_cause),
            "control_ticks": int(self.s.tick), "sim_duration_s": float(self.s.tick * CONTROL_DT),
            "wall_s": float(wall_s), "initial_state": self.initial_snapshot,
            "events": self.events, "segments": self.segments,
            "transition_probes": probes,
            "r11_summary": self.r11_summary,
            "trace_n": int(self.trace.n), "trace_fields": sorted(arrays.keys()),
            "trace_arrays": arrays, "case": case,
            "opts": opts,
            "actors": {k: (v.manifest() if hasattr(v, "manifest") else None) for k, v in self.adapters["meta"].items()},
            "protocol_camera": self.prot.get("camera"),
        }
        return result
