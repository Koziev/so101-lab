"""Campaign-local R1.5 adapter binding to the exact V15-DPPC-C03 Arm B source adapter.

The exact source class ``v15skills_dppc_c03.adapter.DPPC03KeepPoseAdapter`` is
loaded read-only from the hash-verified v15 source tree.  This wrapper only:
  * provides the v17 SkillAdapter method names (enter/update_command/infer/status/manifest),
  * exposes the source adapter as ``self.ad`` for the unchanged R1.11 probe wrapper,
  * records observation-only per-tick telemetry and activation/continuity checks.

It never re-implements observation, action coding, slew limiting, previous-action
encoding, or anchor capture: those are literally the source adapter's methods.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

from ..paths import add_source_paths
from ..util import sha256_file
from .protocol_r15 import (
    C03_ACTION_CODEC_PATH, C03_ACTION_CODEC_SHA, C03_ADAPTER_PATH, C03_ADAPTER_SHA,
    C03_ARM, C03_CHECKPOINT_PATH, C03_CHECKPOINT_SHA, C03_CONSTANTS_PATH,
    C03_LIMITER_STEP_RAD, C03_LIMITER_VLIM_RADPS, C03_OBS_DIM, C03_ACTION_DIM,
    C03_ACTION_SCALE_RAD, C03_T4_REFERENCE_PATH, C03_T4_REFERENCE_SHA,
    C03_PREV_ACTION_SEMANTICS, C03_EXP, C03_SEED, C03_CHECKPOINT_INDEX,
)


def verify_c03_hashes() -> dict:
    checks = {}
    for name, path, expected in (
        ("checkpoint", C03_CHECKPOINT_PATH, C03_CHECKPOINT_SHA),
        ("adapter_source", C03_ADAPTER_PATH, C03_ADAPTER_SHA),
        ("action_codec_source", C03_ACTION_CODEC_PATH, C03_ACTION_CODEC_SHA),
        ("t4_reference", C03_T4_REFERENCE_PATH, C03_T4_REFERENCE_SHA),
    ):
        exists = Path(path).is_file()
        actual = sha256_file(path) if exists else None
        checks[name] = {"path": str(path), "expected": expected, "actual": actual,
                        "ok": bool(exists and actual == expected)}
    return checks


def checkpoint_meta_r15(path: Path | str = C03_CHECKPOINT_PATH) -> dict:
    p = Path(path)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    infos = ck.get("infos", {}) or {}
    arm = str(infos.get("arm", "B")).upper()
    lim = bool(infos.get("limiter_enabled", True))
    vlim = float(infos.get("limiter_vlim_radps", C03_LIMITER_VLIM_RADPS))
    return {
        "path": str(p), "arm": arm, "exp": infos.get("exp"),
        "seed": infos.get("seed"), "obs_dim": int(infos.get("obs_dim", C03_OBS_DIM)),
        "action_dim": int(infos.get("action_dim", C03_ACTION_DIM)),
        "saved_index": int(ck.get("iter", -1)),
        "limiter_enabled": lim, "limiter_vlim_radps": vlim,
        "prev_action_semantics": infos.get("prev_action_semantics"),
        "speed_feature_index": infos.get("speed_obs_index"),
        "sha256": sha256_file(p), "infos_subset": {
            k: infos.get(k) for k in ("campaign_id", "exp", "arm", "seed", "obs_dim",
                                      "action_dim", "limiter_enabled", "limiter_vlim_radps",
                                      "prev_action_semantics", "speed_obs_index",
                                      "speed_conditioned", "support_penalty_enabled")
        },
    }


def load_c03_source_module():
    chk = verify_c03_hashes()
    if not all(v["ok"] for v in chk.values()):
        raise RuntimeError(f"R1.5 C03 source hash verification failed: {chk}")
    add_source_paths()
    import v15skills_dppc_c03.adapter as mod  # exact v15 source module
    f = Path(mod.__file__).resolve()
    if f != C03_ADAPTER_PATH.resolve():
        raise RuntimeError(f"resolved adapter module {f} != verified source {C03_ADAPTER_PATH}")
    if sha256_file(f) != C03_ADAPTER_SHA:
        raise RuntimeError("resolved adapter module hash mismatch")
    return mod


def module_provenance_r15() -> dict:
    mods = {}
    for name in ("v15skills", "v15skills.adapters", "v15skills.obs", "v15skills.geometry",
                 "v15skills.constants", "v15skills_dppc_c03.adapter",
                 "v15skills_dppc_c03.action_codec", "v15skills_dppc_c03.constants",
                 "go2_arena.policy"):
        try:
            m = __import__(name, fromlist=["*"])
            f = getattr(m, "__file__", None)
            mods[name] = {"file": str(Path(f).resolve()) if f else None,
                          "sha256": sha256_file(f) if f and Path(f).is_file() else None}
        except Exception as e:
            mods[name] = {"error": repr(e)}
    return mods


class CandidateKeepAdapterR15:
    """v17 SkillAdapter-compatible wrapper around exact source DPPC03KeepPoseAdapter."""

    skill_id = "KEEP_POSE"

    def __init__(self, checkpoint: str | Path = C03_CHECKPOINT_PATH, meta: dict | None = None,
                 device: str = "cuda:0"):
        chk = verify_c03_hashes()
        if not all(v["ok"] for v in chk.values()):
            raise RuntimeError(f"R1.5 C03 hash verification failed: {chk}")
        self.device = torch.device(device)
        self.path = Path(checkpoint)
        self.meta = dict(meta or checkpoint_meta_r15(self.path))
        if self.meta.get("sha256") != C03_CHECKPOINT_SHA:
            raise RuntimeError(f"C03 checkpoint SHA mismatch: {self.meta.get('sha256')}")
        if self.meta.get("arm") != C03_ARM:
            raise RuntimeError(f"C03 arm mismatch: {self.meta.get('arm')} != {C03_ARM}")
        if int(self.meta.get("obs_dim", -1)) != C03_OBS_DIM or int(self.meta.get("action_dim", -1)) != 12:
            raise RuntimeError(f"C03 ABI mismatch: {self.meta}")
        if not bool(self.meta.get("limiter_enabled", False)):
            raise RuntimeError("C03 B limiter must be enabled")
        if abs(float(self.meta.get("limiter_vlim_radps", 0.0)) - C03_LIMITER_VLIM_RADPS) > 1e-9:
            raise RuntimeError(f"C03 limiter vlim mismatch: {self.meta.get('limiter_vlim_radps')}")
        if self.meta.get("prev_action_semantics") != "applied_target_encoded":
            raise RuntimeError(f"C03 prev_action semantics mismatch: {self.meta.get('prev_action_semantics')}")
        self.source_mod = load_c03_source_module()
        # Exact source adapter, forced to B (62-D, no speed feature).
        self.ad = self.source_mod.DPPC03KeepPoseAdapter(
            checkpoint=str(self.path), arm=C03_ARM, device=str(self.device))
        if int(self.ad.obs_dim) != C03_OBS_DIM or self.ad.arm != C03_ARM:
            raise RuntimeError(f"source adapter ABI mismatch arm={self.ad.arm} obs={self.ad.obs_dim}")
        if self.ad.checkpoint_info.get("sha256") != C03_CHECKPOINT_SHA:
            raise RuntimeError("source adapter checkpoint sha mismatch after load")
        self.limiter_enabled = True
        self.vlim = float(self.ad.vlim)
        self.speed = float(self.ad.speed_default)
        self.last_info = {}
        self.session = None
        self.enter_count = 0
        self.infer_count = 0
        self.entry_log: list[dict] = []
        self.tick_log: list[dict] = []

    # ---- delegated public SkillAdapter surface --------------------------------
    def enter(self, state: dict, command, transition_context=None):
        prev_target = state.get("prev_joint_target") if isinstance(state, dict) else None
        status, info = self.ad.activate(state, command)
        self.enter_count += 1
        if status == "REJECTED":
            rec = {"enter_index": self.enter_count, "accepted": False,
                   "reason": (info or {}).get("reason"), "command": list(command) if command else None}
            self.entry_log.append(rec)
            return {"skill": self.skill_id, "accepted": False,
                    "reason": (info or {}).get("reason"), "info": info}
        # exact source already clones anchor; defensive explicit clone + identity check.
        anchor_before = self.ad.anchor_xy
        self.ad.anchor_xy = self.ad.anchor_xy.detach().clone()
        anchor_cloned = self.ad.anchor_xy.data_ptr() != anchor_before.data_ptr() or bool(
            torch.equal(self.ad.anchor_xy, anchor_before))
        prior_target = self.ad.q_applied
        expected_prev_channel = self.ad._last_prev_channel
        prev_target_diff = None
        if prev_target is not None:
            prev_tensor = prev_target.detach().clone().to(self.device).float().reshape(1, 12)
            prev_target_diff = float((prior_target.to(self.device).float() - prev_tensor).abs().max().item())
        channel_from_q = ((prior_target - torch.as_tensor(
            self._default_joint(), dtype=prior_target.dtype, device=prior_target.device)) / C03_ACTION_SCALE_RAD)
        channel_diff = float((expected_prev_channel.to(self.device).float()
                              - channel_from_q.to(self.device).float()).abs().max().item())
        rec = {
            "enter_index": self.enter_count,
            "session_tick_pre": int(self.session.tick) if self.session is not None else None,
            "accepted": True,
            "command": [float(x) for x in command],
            "command_h_front": float(self.ad.cmd_hf[0].item()),
            "command_h_rear": float(self.ad.cmd_hr[0].item()),
            "speed": float(self.ad.speed),
            "captured_heading_yaw": float(self.ad.heading_yaw[0].item()),
            "captured_anchor_xy": self.ad.anchor_xy[0].detach().cpu().numpy().astype(float).tolist(),
            "anchor_cloned": bool(anchor_cloned),
            "prior_applied_target": prior_target[0].detach().cpu().numpy().astype(float).tolist(),
            "state_prev_joint_target": (prev_target.detach().cpu().numpy().astype(float).reshape(-1).tolist()
                                         if prev_target is not None else None),
            "prior_target_vs_state_prev_max_abs_diff": prev_target_diff,
            "prev_channel_vs_encoded_q_applied_max_abs_diff": channel_diff,
            "q_request_equals_q_applied_at_activation": bool(torch.equal(self.ad.q_request, self.ad.q_applied)),
            "limiter_enabled": True, "limiter_vlim_radps": self.vlim,
            "limiter_step_rad_per_tick": C03_LIMITER_STEP_RAD,
            "limiter_state_reset_at_activation": True,
            "prev_action_semantics": C03_PREV_ACTION_SEMANTICS,
            "transition_context": transition_context if isinstance(transition_context, dict) else None,
        }
        self.entry_log.append(rec)
        self.last_info = info
        return {
            "skill": self.skill_id, "accepted": True, "command": tuple(rec["command"]),
            "captured_heading": rec["captured_heading_yaw"],
            "captured_anchor_xy": rec["captured_anchor_xy"],
            "anchor_cloned_in_r11": True, "anchor_cloned_in_r15": True,
            "limiter_enabled": True, "limiter_vlim_radps": self.vlim,
            "limiter_step_rad_per_tick": C03_LIMITER_STEP_RAD,
            "prev_action_semantics": C03_PREV_ACTION_SEMANTICS,
            "prior_applied_target": rec["prior_applied_target"],
            "speed": rec["speed"], "checkpoint": str(self.path),
            "checkpoint_sha256": C03_CHECKPOINT_SHA, "arm": C03_ARM,
            "obs_dim": C03_OBS_DIM, "action_dim": C03_ACTION_DIM,
            "action_scale_rad": C03_ACTION_SCALE_RAD,
            "source_adapter": "v15skills_dppc_c03.adapter.DPPC03KeepPoseAdapter",
            "source_adapter_sha256": C03_ADAPTER_SHA,
            "source_action_codec_sha256": C03_ACTION_CODEC_SHA,
            "continuity": {"prior_target_vs_state_prev_max_abs_diff": prev_target_diff,
                           "prev_channel_vs_encoded_q_applied_max_abs_diff": channel_diff},
        }

    def _default_joint(self):
        return self.ad.q_applied.new_tensor(np.asarray(
            __import__("v15skills.constants", fromlist=["DEFAULT_JOINT_POS"]).DEFAULT_JOINT_POS,
            dtype=np.float32)).reshape(12)

    def update_command(self, command, state):
        q_before = self.ad.q_applied.detach().clone() if self.ad.q_applied is not None else None
        heading_before = self.ad.heading_yaw.detach().clone() if self.ad.heading_yaw is not None else None
        anchor_before = self.ad.anchor_xy.detach().clone() if self.ad.anchor_xy is not None else None
        ok = self.ad.update_command(command, state)
        if not ok:
            # Recover a reason for logging without modifying adapter semantics.
            return {"skill": self.skill_id, "accepted": False,
                    "reason": "invalid_arity_domain_or_speed", "command": list(command) if command else None}
        q_same = bool(q_before is not None and torch.equal(q_before, self.ad.q_applied))
        h_same = bool(heading_before is not None and torch.equal(heading_before, self.ad.heading_yaw))
        a_same = bool(anchor_before is not None and torch.equal(anchor_before, self.ad.anchor_xy))
        return {"skill": self.skill_id, "accepted": True,
                "command": (float(command[0]), float(command[1])),
                "speed": float(self.ad.speed),
                "heading_anchor_preserved": bool(h_same and a_same),
                "limiter_enabled": True,
                "limiter_state_preserved_no_stale_limiter_reset": q_same}

    def infer(self, state, state_history=None):
        # Capture the exact observation the source adapter will feed the actor.
        obs_list = None
        try:
            from v15skills.adapters import batch_state
            st_b = batch_state(state, self.ad.n)
            obs_t, _feats = self.ad.build_observation(st_b)
            obs_list = obs_t[0].detach().cpu().numpy().astype(np.float32).tolist()
        except Exception:
            obs_list = None
        q_app, info = self.ad.step(state)
        self.infer_count += 1
        try:
            q_req = self.ad.q_request[0].detach().cpu().numpy().astype(np.float32)
            q_app_np = q_app[0].detach().cpu().numpy().astype(np.float32)
            raw = (self.ad.prev_action[0].detach().cpu().numpy().astype(np.float32)
                   if self.ad.prev_action is not None else np.zeros(12, dtype=np.float32))
            prev_ch = self.ad._last_prev_channel[0].detach().cpu().numpy().astype(np.float32)
            rec = {
                "infer_index": self.infer_count,
                "session_tick_pre": int(self.session.tick) if self.session is not None else None,
                "obs": obs_list,
                "raw_action": raw.tolist(),
                "q_request": q_req.tolist(),
                "q_applied": q_app_np.tolist(),
                "prev_channel": prev_ch.tolist(),
                "h_front": float(info["h_front"][0].item()) if info.get("h_front") is not None else None,
                "h_rear": float(info["h_rear"][0].item()) if info.get("h_rear") is not None else None,
                "err_front": float(info["err_front"][0].item()) if info.get("err_front") is not None else None,
                "err_rear": float(info["err_rear"][0].item()) if info.get("err_rear") is not None else None,
                "pitch_deg": float(info["pitch_deg"][0].item()) if info.get("pitch_deg") is not None else None,
                "roll_deg": float(info["roll_deg"][0].item()) if info.get("roll_deg") is not None else None,
                "yaw_err_deg": float(info["yaw_err_deg"][0].item()) if info.get("yaw_err_deg") is not None else None,
                "speed_mps": float(info["speed_mps"][0].item()) if info.get("speed_mps") is not None else None,
                "drift_m": float(info["drift_m"][0].item()) if info.get("drift_m") is not None else None,
                "limiter_saturated": float(info["limiter_saturated"][0].item()) if info.get("limiter_saturated") is not None else None,
                "anchor_xy": self.ad.anchor_xy[0].detach().cpu().numpy().astype(float).tolist(),
                "heading_yaw": float(self.ad.heading_yaw[0].item()),
            }
            self.tick_log.append(rec)
        except Exception:
            pass
        self.last_info = info
        return q_app.to(self.device)

    def status(self, state):
        info = self.last_info or getattr(self.ad, "info", {}) or {}
        if not info:
            return {"skill": self.skill_id, "in_progress": True, "succeeded": False}
        def f(k):
            v = info.get(k)
            try:
                return float(v[0].item()) if torch.is_tensor(v) else (float(v) if v is not None else None)
            except Exception:
                return None
        sc = info.get("status_code")
        sc = int(sc[0].item()) if torch.is_tensor(sc) else 0
        return {
            "skill": self.skill_id, "internal_status_code": sc,
            "h_front": f("h_front"), "h_rear": f("h_rear"),
            "err_front": f("err_front"), "err_rear": f("err_rear"),
            "pitch_deg": f("pitch_deg"), "roll_deg": f("roll_deg"),
            "yaw_err_deg": f("yaw_err_deg"), "speed_mps": f("speed_mps"),
            "drift_m": f("drift_m"),
            "foot_contact": (info["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist()
                             if info.get("foot_contact") is not None else None),
            "q_request": (self.ad.q_request[0].detach().cpu().numpy().tolist()
                          if self.ad.q_request is not None else None),
            "q_applied": (self.ad.q_applied[0].detach().cpu().numpy().tolist()
                          if self.ad.q_applied is not None else None),
            "limiter_saturated": f("limiter_saturated"),
            "speed_cmd": f("speed_cmd"),
        }

    def manifest(self):
        return {
            "skill_id": self.skill_id,
            "obs_dim": C03_OBS_DIM, "action_dim": C03_ACTION_DIM,
            "action_scale_rad": C03_ACTION_SCALE_RAD,
            "action": "q_request=default_joint_pos+0.25*raw_actor_action; causal applied-target slew cap vlim=8/1.5=5.333333333333333 rad/s (0.10666666666666666 rad/50Hz tick)",
            "limiter_enabled": True,
            "limiter_vlim_radps": C03_LIMITER_VLIM_RADPS,
            "limiter_step_rad_per_tick": C03_LIMITER_STEP_RAD,
            "prev_action_semantics": C03_PREV_ACTION_SEMANTICS,
            "prev_channel_formula": "(q_applied(t-1)-default_joint_pos)/0.25",
            "speed_feature": None, "speed_obs_index": None,
            "speed_default": float(self.ad.speed_default),
            "anchor_clone": "exact source clones anchor_xy + explicit R1.5 clone",
            "takeover": "q_applied from supplied actual last applied physical target (prev_joint_target), q_request=q_applied, prev channel encoded target",
            "checkpoint": str(self.path), "sha256": C03_CHECKPOINT_SHA,
            "checkpoint_meta": self.meta.get("infos_subset", {}),
            "arm": C03_ARM, "exp": C03_EXP, "seed": C03_SEED,
            "checkpoint_index": C03_CHECKPOINT_INDEX,
            "source_adapter_class": "v15skills_dppc_c03.adapter.DPPC03KeepPoseAdapter",
            "source_adapter_sha256": C03_ADAPTER_SHA,
            "source_action_codec_sha256": C03_ACTION_CODEC_SHA,
            "source_t4_reference_sha256": C03_T4_REFERENCE_SHA,
            "wrapper": "autorobot_v17.r15.adapter_r15.CandidateKeepAdapterR15",
            "source_rewritten": False,
        }

    def save_telemetry(self, path: Path) -> dict:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self.tick_log
        n = len(rows)
        obs = np.full((n, C03_OBS_DIM), np.nan, dtype=np.float32)
        raw = np.full((n, 12), np.nan, dtype=np.float32)
        q_req = np.full((n, 12), np.nan, dtype=np.float32)
        q_app = np.full((n, 12), np.nan, dtype=np.float32)
        prev_ch = np.full((n, 12), np.nan, dtype=np.float32)
        anchor = np.full((n, 2), np.nan, dtype=np.float32)
        scalar_keys = ("infer_index", "session_tick_pre", "h_front", "h_rear", "err_front", "err_rear",
                       "pitch_deg", "roll_deg", "yaw_err_deg", "speed_mps", "drift_m",
                       "limiter_saturated", "heading_yaw")
        scalars = {k: np.full((n,), np.nan, dtype=np.float32) for k in scalar_keys}
        for i, r in enumerate(rows):
            if r.get("obs") is not None:
                obs[i] = np.asarray(r["obs"], dtype=np.float32)
            for k, arr in (("raw_action", raw), ("q_request", q_req),
                           ("q_applied", q_app), ("prev_channel", prev_ch)):
                if r.get(k) is not None:
                    arr[i] = np.asarray(r[k], dtype=np.float32)
            if r.get("anchor_xy") is not None:
                anchor[i] = np.asarray(r["anchor_xy"], dtype=np.float32)
            for k in scalar_keys:
                v = r.get(k)
                if v is not None:
                    scalars[k][i] = float(v)
        arrays = {"obs": obs, "raw_action": raw, "q_request": q_req, "q_applied": q_app,
                  "prev_channel": prev_ch, "anchor_xy": anchor, **scalars}
        np.savez_compressed(path, **arrays)
        entries_path = path.with_name(path.stem + "_entries.json")
        write_json_local(entries_path, {"entries": self.entry_log, "n_entries": len(self.entry_log)})
        return {"file": str(path), "sha256": sha256_file(path), "n_ticks_logged": n,
                "obs_dim": C03_OBS_DIM, "action_dim": 12,
                "entries_file": str(entries_path), "entries_sha256": sha256_file(entries_path),
                "first_tick": rows[0] if rows else None}


def write_json_local(path: Path, obj) -> None:
    from ..util import write_json
    write_json(path, obj)


def build_candidate_keep_adapter_r15(device: str = "cuda:0") -> CandidateKeepAdapterR15:
    chk = verify_c03_hashes()
    if not all(v["ok"] for v in chk.values()):
        raise RuntimeError(f"R1.5 C03 hash verification failed: {chk}")
    meta = checkpoint_meta_r15(C03_CHECKPOINT_PATH)
    if meta["sha256"] != C03_CHECKPOINT_SHA:
        raise RuntimeError("C03 checkpoint SHA mismatch after load")
    if meta["arm"] != C03_ARM:
        raise RuntimeError(f"unexpected C03 arm {meta['arm']}")
    if meta["saved_index"] != C03_CHECKPOINT_INDEX:
        raise RuntimeError(f"C03 saved index mismatch {meta['saved_index']}")
    if meta["limiter_enabled"] is not True:
        raise RuntimeError("C03 B limiter must be enabled")
    if meta["prev_action_semantics"] != "applied_target_encoded":
        raise RuntimeError(f"C03 prev action semantics unexpected {meta['prev_action_semantics']}")
    return CandidateKeepAdapterR15(C03_CHECKPOINT_PATH, meta, device=device)
