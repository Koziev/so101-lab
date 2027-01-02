"""R1.5 scheduler wrapper and observation-only telemetry.

The R1.2 FSM/scheduler is unchanged.  EpisodeRunnerR15 only overrides the
requested body-frame twist for pure in-place 360 segments
(``turn_cw`` / ``turn_ccw`` -> 11a / 11b) to the campaign-selected rate.
All other segments delegate unchanged to the frozen R1.2 implementation.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch

from ..r12.scheduler_r12 import EpisodeRunnerR12
from ..util import sha256_file
from .protocol_r15 import (
    INPLACE_TURN_SEGMENT_IDS, INPLACE_TURN_WZ_MAIN_RADPS,
)


class EpisodeRunnerR15(EpisodeRunnerR12):
    """Exact R1.2 reactive scheduler with ONLY pure in-place turn rate override."""

    def __init__(self, session, prot: dict, adapters: dict, render: bool = False,
                 video_capture=None, heartbeat=None, wall_deadline_monotonic=None,
                 inplace_turn_wz_radps: float = INPLACE_TURN_WZ_MAIN_RADPS):
        super().__init__(session, prot, adapters, render=render, video_capture=video_capture,
                         heartbeat=heartbeat, wall_deadline_monotonic=wall_deadline_monotonic)
        self.inplace_turn_wz_radps = float(inplace_turn_wz_radps)

    def _seg_target_twist(self, seg, speeds):
        sid = seg.get("id")
        kind = seg.get("kind")
        if kind == "inplace_turn" and sid in INPLACE_TURN_SEGMENT_IDS:
            sign = -1.0 if seg.get("direction") == "cw" else 1.0
            return [0.0, 0.0, sign * self.inplace_turn_wz_radps]
        return super()._seg_target_twist(seg, speeds)


class TelemetryWrapperR15:
    """Observation-only per-tick telemetry around SimSession.step.

    Calls the original step unchanged and records post-step physical quantities.
    Never modifies targets, state, timing, or scheduler decisions.
    """
    FLAG_NAMES = ["finite", "severe_base_head", "severe_leg", "severe_impact", "joint_limit",
                  "out_of_arena_radius", "out_of_arena_low_z", "out_of_arena_high_z",
                  "torque_sat_fraction"]

    def __init__(self, session):
        self.session = session
        self.holder = {"runner": None}
        self.rows = []
        self._orig = session.step

    def install(self):
        def logged_step(target_abs):
            st = self._orig(target_abs)
            try:
                self._record(st)
            except Exception:
                pass
            return st
        self.session.step = logged_step
        return self

    def restore(self):
        try:
            self.session.step = self._orig
        except Exception:
            pass

    def _record(self, st):
        runner = self.holder.get("runner")
        tick = int(self.session.tick)
        flags = st.get("flags_out", {}).get("flags", {})
        rec = {
            "tick": tick,
            "skill": getattr(runner, "skill", ""),
            "segment": getattr(runner, "segment_label", ""),
            "subphase": getattr(runner, "subphase", ""),
            "joint_pos": st["joint_pos"][0].detach().cpu().numpy().astype(np.float32),
            "joint_vel": st["joint_vel"][0].detach().cpu().numpy().astype(np.float32),
            "applied_target": st["applied_target"][0].detach().cpu().numpy().astype(np.float32),
            "motor_torque": st["motor_torque"][0].detach().cpu().numpy().astype(np.float32),
            "root_quat_w": st["root_quat_w"][0].detach().cpu().numpy().astype(np.float32),
            "local_pos": st["local_pos"][0].detach().cpu().numpy().astype(np.float32),
            "root_lin_vel_w": st["root_lin_vel_w"][0].detach().cpu().numpy().astype(np.float32),
            "root_ang_vel_b": st["root_ang_vel_b"][0].detach().cpu().numpy().astype(np.float32),
            "com_xy_local": st["com_xy_local"][0].detach().cpu().numpy().astype(np.float32),
            "foot_force_w": st["foot_force_w"][0].detach().cpu().numpy().astype(np.float32).reshape(-1),
            "foot_contact": st["foot_contact"][0].detach().cpu().numpy().astype(np.float32),
            "foot_pos_w": st["foot_pos_w"][0].detach().cpu().numpy().astype(np.float32).reshape(-1),
            "foot_vel_w": st["foot_vel_w"][0].detach().cpu().numpy().astype(np.float32).reshape(-1),
            "foot_clearance": st["foot_surface_clearance"][0].detach().cpu().numpy().astype(np.float32),
            "base_contact_force_n": float(st["base_contact_force_n"][0].item()),
            "nonfoot_force": float(st["nonfoot_force"][0].item()),
            "max_nonfoot_force": float(st["max_nonfoot_force_n"][0].item()),
            "leg_force": float(st["leg_force"][0].item()),
            "head_aux_force": float(st["head_aux_force"][0].item()),
            "wall_contact_force_n": float(st["wall_contact_force_n"][0].item()),
            "weight_measured_n": float(st["weight_measured_n"][0].item()),
            "abi_max_abs_err": float(st.get("abi_max_abs_err", 0.0)),
            "state_finite": float(bool(st["state_finite"][0].item())),
            "safe_tick": float(bool(st["safe_tick"][0].item())),
            "admissible_latch": float(bool(st["admissible_latch"][0].item())),
            "flag_bits": float(st.get("flags_out", {}).get("flag_bits", 0.0)),
        }
        for fn in self.FLAG_NAMES:
            try:
                rec[f"flag_{fn}"] = float(bool(flags[fn][0].item()))
            except Exception:
                rec[f"flag_{fn}"] = 0.0
        self.rows.append(rec)

    def save(self, path: Path) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        n = len(self.rows)
        arrays = {}
        scalar_keys = ("tick", "base_contact_force_n", "nonfoot_force", "max_nonfoot_force",
                       "leg_force", "head_aux_force", "wall_contact_force_n", "weight_measured_n",
                       "abi_max_abs_err", "state_finite", "safe_tick", "admissible_latch", "flag_bits")
        for k in scalar_keys:
            arrays[k] = np.asarray([r.get(k, np.nan) for r in self.rows], dtype=np.float32)
        for fn in self.FLAG_NAMES:
            k = f"flag_{fn}"
            arrays[k] = np.asarray([r.get(k, 0.0) for r in self.rows], dtype=np.float32)
        for k in ("joint_pos", "joint_vel", "applied_target", "motor_torque", "root_quat_w",
                  "local_pos", "root_lin_vel_w", "root_ang_vel_b", "com_xy_local", "foot_force_w",
                  "foot_contact", "foot_pos_w", "foot_vel_w", "foot_clearance"):
            if n == 0:
                arrays[k] = np.zeros((0,), dtype=np.float32)
            else:
                arrays[k] = np.stack([np.asarray(r[k], dtype=np.float32).reshape(-1)
                                      for r in self.rows])
        arrays["skill"] = np.asarray([r.get("skill", "") for r in self.rows], dtype="U24")
        arrays["segment"] = np.asarray([r.get("segment", "") for r in self.rows], dtype="U40")
        arrays["subphase"] = np.asarray([r.get("subphase", "") for r in self.rows], dtype="U24")
        np.savez_compressed(path, **arrays)
        return {"file": str(path), "sha256": sha256_file(path), "n_ticks_logged": n,
                "fields": sorted(arrays.keys())}


class LoggingWalkAdapterR15:
    """Observation-only delegating proxy around v17 WalkAdapter.

    Captures the exact 49-D actor observation, raw action, target, delivered
    twist, previous action and requested command per infer call.  Does not alter
    adapter behavior or scheduler state.
    """

    skill_id = "WALK_DPVC"

    def __init__(self, base, session=None):
        self._base = base
        self.ad = base.ad
        self.session = session
        self.rows = []
        self.enters = []
        self._command = [0.0, 0.0, 0.0]

    def __getattr__(self, name):
        return getattr(self._base, name)

    def enter(self, state, command, transition_context=None):
        res = self._base.enter(state, command, transition_context)
        self._command = [float(x) for x in command]
        self._record_transition("enter", state, command, res)
        self.enters.append(dict(self._last_transition))
        return res

    def update_command(self, command, state):
        res = self._base.update_command(command, state)
        self._command = [float(x) for x in command]
        return res

    def _record_transition(self, kind, state, command, res):
        self._last_transition = {
            "kind": kind,
            "session_tick": int(self.session.tick) if self.session is not None else None,
            "command": [float(x) for x in command],
            "transition_context": None,
            "prev_action_after_enter": (
                self.ad.prev_action[0].detach().cpu().numpy().astype(float).tolist()
                if self.ad.prev_action is not None else None),
            "prev_joint_target_supplied": (
                state.get("prev_joint_target")[0].detach().cpu().numpy().astype(float).tolist()
                if state is not None and state.get("prev_joint_target") is not None else None),
            "result": res if isinstance(res, dict) else None,
        }

    def infer(self, state, state_history=None):
        from v15skills.obs import walk_dpvc_observation
        prev_act = (self._base.ad.prev_action.detach().clone().cpu().numpy()[0].astype(float).tolist()
                    if self._base.ad.prev_action is not None else [0.0] * 12)
        pre_tick = int(self.session.tick) if self.session is not None else -1
        tgt = self._base.infer(state, state_history)
        delivered = self._base.ad.delivered[0].detach().cpu().numpy().astype(float).tolist()
        raw_after = self._base.ad.prev_action[0].detach().cpu().numpy().astype(float).tolist()
        obs_t = walk_dpvc_observation(
            state["root_lin_vel_b"], state["root_ang_vel_b"], state["projected_gravity_b"],
            self._base.ad.delivered[:, 0], self._base.ad.delivered[:, 1], self._base.ad.delivered[:, 2],
            state["joint_pos"], state["joint_vel"],
            torch.tensor(prev_act, dtype=torch.float32,
                         device=state["joint_pos"].device).reshape(1, 12))
        obs = obs_t[0].detach().cpu().numpy().astype(float).tolist()
        self.rows.append({
            "tick_pre": pre_tick, "tick_post": pre_tick + 1,
            "requested_twist": list(self._command),
            "delivered_twist": delivered,
            "obs": obs, "action_raw": raw_after,
            "target": tgt[0].detach().cpu().numpy().astype(float).tolist(),
            "prev_action": prev_act,
        })
        return tgt

    def delivered(self):
        return self._base.delivered()

    def status(self, state):
        return self._base.status(state)

    def manifest(self):
        return self._base.manifest()

    def save_telemetry(self, path: Path) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.rows
        n = len(rows)
        arrays = {
            "tick_pre": np.asarray([r["tick_pre"] for r in rows], dtype=np.int64),
            "tick_post": np.asarray([r["tick_post"] for r in rows], dtype=np.int64),
            "requested_twist": np.asarray([r["requested_twist"] for r in rows], dtype=np.float32).reshape(n, 3),
            "delivered_twist": np.asarray([r["delivered_twist"] for r in rows], dtype=np.float32).reshape(n, 3),
            "obs": np.asarray([r["obs"] for r in rows], dtype=np.float32).reshape(n, 49),
            "action_raw": np.asarray([r["action_raw"] for r in rows], dtype=np.float32).reshape(n, 12),
            "target": np.asarray([r["target"] for r in rows], dtype=np.float32).reshape(n, 12),
            "prev_action": np.asarray([r["prev_action"] for r in rows], dtype=np.float32).reshape(n, 12),
        }
        np.savez_compressed(path, **arrays)
        return {"file": str(path), "sha256": sha256_file(path), "n_ticks_logged": n,
                "last_transition": getattr(self, "_last_transition", None),
                "enters": self.enters}
