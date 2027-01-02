"""Typed frozen-policy adapters for AutoRobot v17.

Every adapter consumes measured state and produces absolute physical joint
position targets for the single 12-D actuator bus.  Source observation/action
codecs are preserved per actor; no online learning or weight modification.
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .constants import (
    ACTION_SCALE_RAD, DEFAULT_JOINT_POS, JOINT_POS_LIMITS, POLICY_DIRS,
    REGISTRY, WALK_DPVC, KEEP_POSE, RECOVERY_STABILIZE, MOVE_FEET,
)
from .paths import add_source_paths
from .util import sha256_file

add_source_paths()


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class SkillAdapter:
    """Suggested typed adapter contract (all tensors single-env, shape [1, ...])."""
    skill_id = "BASE"

    def enter(self, measured_state: dict, command: Any, transition_context: dict):
        raise NotImplementedError

    def update_command(self, command: Any, measured_state: dict):
        raise NotImplementedError

    def infer(self, measured_state: dict, state_history: dict | None = None) -> torch.Tensor:
        raise NotImplementedError

    def status(self, measured_state: dict) -> dict:
        raise NotImplementedError

    def exit(self, measured_state: dict) -> dict:
        return {}

    def manifest(self) -> dict:
        return {"skill_id": self.skill_id}


# ------------------------------------------------------------------ WALK_DPVC
class WalkAdapter(SkillAdapter):
    skill_id = "WALK_DPVC"

    def __init__(self, device="cuda:0"):
        from v15skills.adapters import WalkDPVCAdapter
        self.device = torch.device(device)
        self.path = Path(WALK_DPVC["path"])
        if sha256_file(self.path) != WALK_DPVC["sha256"]:
            raise RuntimeError("WALK_DPVC hash mismatch")
        self.ad = WalkDPVCAdapter(str(self.path), device=str(self.device))
        self.target = [0.0, 0.0, 0.0]
        self.last_info = {}

    def enter(self, state, command, transition_context=None):
        self.target = list(map(float, command))
        self.ad.activate(state, self.target)
        self.last_info = {}
        return {"skill": self.skill_id, "target": self.target,
                "delivered": [0.0, 0.0, 0.0]}

    def update_command(self, command, state):
        self.target = list(map(float, command))
        self.ad.command = self.target
        return {"skill": self.skill_id, "target": self.target}

    def infer(self, state, state_history=None):
        targets, info = self.ad.step(state)
        self.last_info = info
        return targets

    def delivered(self):
        if self.ad.delivered is None:
            return torch.zeros((1, 3), device=self.device)
        return self.ad.delivered.detach().clone()

    def status(self, state):
        info = self.last_info or {}
        return {"delivered_twist": (info.get("delivered_twist", torch.zeros((1, 3)))[0].detach().cpu().numpy().tolist()
                                    if torch.is_tensor(info.get("delivered_twist", None)) else list(self.target))}

    def manifest(self):
        return {"skill_id": self.skill_id, "obs_dim": 49, "action": "absolute default+0.25*raw_action",
                "checkpoint": str(self.path), "sha256": WALK_DPVC["sha256"]}


# ------------------------------------------------------------------ KEEP_POSE (DPPC)
class KeepPoseV17Adapter(SkillAdapter):
    skill_id = "KEEP_POSE"

    def __init__(self, device="cuda:0"):
        from v15skills.adapters import KeepPoseAdapter
        self.device = torch.device(device)
        self.path = Path(KEEP_POSE["path"])
        if sha256_file(self.path) != KEEP_POSE["sha256"]:
            raise RuntimeError("KEEP_POSE hash mismatch")
        # Large internal timeout: scheduler owns deadlines/status.
        self.ad = KeepPoseAdapter(str(self.path), device=str(self.device), settle_s=0.5, timeout_s=1.0e6)
        self.command = None
        self.last_info = {}

    def enter(self, state, command, transition_context=None):
        res = self.ad.activate(state, command)
        if isinstance(res, tuple):
            status, info = res
        else:
            status, info = res, getattr(self.ad, "info", {})
        if status == "REJECTED":
            return {"skill": self.skill_id, "accepted": False, "reason": info.get("reason"), "info": info}
        self.command = tuple(float(x) for x in command)
        self.last_info = info
        return {"skill": self.skill_id, "accepted": True, "command": self.command,
                "captured_heading": float(self.ad.heading_yaw[0].item()),
                "captured_anchor_xy": self.ad.anchor_xy[0].detach().cpu().numpy().tolist()}

    def update_command(self, command, state):
        if len(command) != 2:
            return {"accepted": False, "reason": "invalid_arity"}
        from v15skills.geometry import dppc_domain_violation
        for x in command:
            pass
        reason = dppc_domain_violation(float(command[0]), float(command[1]))
        if reason is not None:
            return {"accepted": False, "reason": reason}
        self.command = (float(command[0]), float(command[1]))
        dev = self.ad.cmd_hf.device if self.ad.cmd_hf is not None else self.device
        self.ad.cmd_hf = torch.full_like(self.ad.cmd_hf, self.command[0])
        self.ad.cmd_hr = torch.full_like(self.ad.cmd_hr, self.command[1])
        # documented update path keeps activation heading/anchor; new target restarts dwell
        self.ad.in_tol_steps = torch.zeros_like(self.ad.in_tol_steps)
        self.ad.succeeded = torch.zeros_like(self.ad.succeeded)
        self.ad.elapsed_steps = 0
        return {"accepted": True, "command": self.command, "heading_anchor_preserved": True}

    def infer(self, state, state_history=None):
        targets, info = self.ad.step(state)
        self.last_info = info
        return targets

    def status(self, state):
        info = self.last_info
        if not info:
            return {"in_progress": True, "succeeded": False}
        # KeepPose status_code: 1 success (0.5s internal dwell), 4 timeout, 3 unsafe
        sc = int(info["status_code"][0].item()) if torch.is_tensor(info.get("status_code")) else 0
        return {
            "internal_status_code": sc,
            "h_front": float(info["h_front"][0]),
            "h_rear": float(info["h_rear"][0]),
            "err_front": float(info["err_front"][0]),
            "err_rear": float(info["err_rear"][0]),
            "pitch_deg": float(info["pitch_deg"][0]),
            "roll_deg": float(info["roll_deg"][0]),
            "yaw_err_deg": float(info["yaw_err_deg"][0]),
            "speed_mps": float(info["speed_mps"][0]),
            "drift_m": float(info["drift_m"][0]),
            "foot_contact": info["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
        }

    def manifest(self):
        return {"skill_id": self.skill_id, "obs_dim": 62, "action": "absolute default+0.25*raw_action",
                "checkpoint": str(self.path), "sha256": KEEP_POSE["sha256"]}


# ------------------------------------------------------------------ RECOVER_*
def _invrot_t(quat, v):
    xyz = quat[:, :3]
    w = quat[:, 3:4]
    return v + 2.0 * torch.cross(xyz, torch.cross(xyz, v, dim=-1) - w * v, dim=-1)


def _norm_q(q, lo, hi):
    return 2.0 * (q - lo) / (hi - lo) - 1.0


def frame45_t(quat_xyzw, ang_vel_world, lin_vel_world, q, dq, prev_applied_target, lo, hi):
    quat = quat_xyzw / quat_xyzw.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    g = torch.zeros_like(lin_vel_world)
    g[:, 2] = -1.0
    return torch.cat([
        _invrot_t(quat, g),
        _invrot_t(quat, ang_vel_world) / 5.0,
        _invrot_t(quat, lin_vel_world) / 2.0,
        _norm_q(q, lo, hi),
        dq / 20.0,
        _norm_q(prev_applied_target, lo, hi),
    ], dim=-1)


class RecoveryActorNet(nn.Module):
    def __init__(self):
        super().__init__()
        def mlp(n):
            return nn.Sequential(nn.Linear(135, 256), nn.ELU(), nn.Linear(256, 256), nn.ELU(),
                                 nn.Linear(256, 128), nn.ELU(), nn.Linear(128, n))
        self.actor = mlp(12)
        self.critic = mlp(1)
        self.log_std = nn.Parameter(torch.full((12,), -1.6))

    def forward(self, obs):
        return torch.tanh(self.actor(obs))


class RecoveryAdapter(SkillAdapter):
    skill_id = "RECOVER"

    def __init__(self, pose_key: str, device="cuda:0"):
        """pose_key in {'back','side_left','side_right'}."""
        self.pose_key = pose_key
        self.registry_key = {"back": "RECOVER_BACK", "side_left": "RECOVER_LEFT",
                             "side_right": "RECOVER_RIGHT"}[pose_key]
        rec = REGISTRY[self.registry_key]
        self.path = Path(rec["path"])
        if sha256_file(self.path) != rec["sha256"]:
            raise RuntimeError(f"{self.registry_key} hash mismatch")
        cfg_path = self.path.parent / "config.json"
        self.config = json.loads(cfg_path.read_text())
        if self.config.get("checkpoint_sha256") and self.config["checkpoint_sha256"] != rec["sha256"]:
            raise RuntimeError(f"{self.registry_key} config hash mismatch")
        self.lo = torch.as_tensor(self.config["limits"]["lo"], dtype=torch.float32, device=device).reshape(1, 12)
        self.hi = torch.as_tensor(self.config["limits"]["hi"], dtype=torch.float32, device=device).reshape(1, 12)
        self.slew, self.margin = 0.24, 0.02
        self.device = torch.device(device)
        ck = torch.load(self.path, map_location=self.device, weights_only=True)
        self.net = RecoveryActorNet().to(self.device)
        miss, _ = self.net.load_state_dict(ck["model"], strict=False)
        if any(k.startswith("actor.") or k == "log_std" for k in miss):
            raise RuntimeError(f"recovery checkpoint missing actor keys: {miss}")
        self.net.eval()
        self.prev = None
        self.hist = None
        self.last_action = None

    def reset_state(self, state: dict):
        q = torch.as_tensor(state["joint_pos"], dtype=torch.float32, device=self.device).reshape(1, 12)
        self.prev = torch.clamp(q, self.lo + self.margin, self.hi - self.margin)
        if not torch.isfinite(self.prev).all():
            self.prev = 0.5 * (self.lo + self.hi)
        f = frame45_t(state["root_quat_w"], state["root_ang_vel_w"], state["root_lin_vel_w"],
                      q, state["joint_vel"], self.prev, self.lo, self.hi)
        self.hist = f[:, None, :].repeat(1, 3, 1)
        self.last_action = None
        return {"hist_shape": list(self.hist.shape), "prev_applied_target": self.prev[0].detach().cpu().numpy().tolist()}

    def enter(self, state, command, transition_context=None):
        return {"skill": self.skill_id, "pose": self.pose_key, **self.reset_state(state)}

    def infer(self, state, state_history=None):
        if self.hist is None:
            self.reset_state(state)
        obs = self.hist.flatten(1)
        with torch.no_grad():
            act = self.net(obs)
        requested = self.lo + (act + 1.0) * 0.5 * (self.hi - self.lo)
        p = torch.clamp(self.prev, self.lo + self.margin, self.hi - self.margin)
        applied = torch.clamp(requested, torch.maximum(self.lo + self.margin, p - self.slew),
                              torch.minimum(self.hi - self.margin, p + self.slew))
        self.prev = applied.clone()
        self.last_action = {"normalized_action": act.detach().clone(),
                            "requested_target": requested.detach().clone()}
        return applied

    def observe_post_physics(self, state_post: dict, applied_target: torch.Tensor):
        """Append measured post-step 45-D frame with applied target (v16 exact history)."""
        q = torch.as_tensor(state_post["joint_pos"], dtype=torch.float32, device=self.device).reshape(1, 12)
        at = torch.as_tensor(applied_target, dtype=torch.float32, device=self.device).reshape(1, 12)
        f = frame45_t(state_post["root_quat_w"], state_post["root_ang_vel_w"], state_post["root_lin_vel_w"],
                      q, state_post["joint_vel"], at, self.lo, self.hi)
        self.hist = torch.cat([self.hist[:, 1:, :], f[:, None, :]], dim=1)
        self.prev = at.clone()
        return f

    def exit(self, state):
        return {"hist": self.hist.detach().clone() if self.hist is not None else None,
                "prev_applied_target": self.prev.detach().clone() if self.prev is not None else None}

    def manifest(self):
        return {"skill_id": self.skill_id, "pose": self.pose_key, "obs_dim": 45, "history": 3,
                "action": "absolute normalized target lo+(tanh+1)/2*(hi-lo); 0.24 slew, 0.02 margin",
                "checkpoint": str(self.path), "sha256": REGISTRY[self.registry_key]["sha256"]}


# ------------------------------------------------------------------ RECOVERY_STABILIZE (R3 137-D)
class StabilizeAdapter(SkillAdapter):
    skill_id = "RECOVERY_STABILIZE"

    def __init__(self, device="cuda:0"):
        self.path = Path(RECOVERY_STABILIZE["path"])
        if sha256_file(self.path) != RECOVERY_STABILIZE["sha256"]:
            raise RuntimeError("RECOVERY_STABILIZE hash mismatch")
        mod = _load_module("v17_stab_r3_adapter", self.path.parent / "inference_adapter.py")
        self.mod = mod
        self.ad = mod.StabilizeR3Adapter(str(self.path), str(self.path.parent / "config.json"), device=str(device))
        self.device = torch.device(device)
        self.last_info = {}
        self.anchor = None
        self.prev_target = None

    def enter(self, state, command, transition_context=None):
        """command carries history_frames, prev_applied_target_rad, com_anchor_xy_local_m."""
        cmd = command or {}
        hist = cmd["history_frames"]
        prev = cmd["prev_applied_target_rad"]
        anchor = cmd["com_anchor_xy_local_m"]
        info = self.ad.reset(history_frames=hist, prev_applied_target_rad=prev,
                             com_anchor_xy_local_m=anchor)
        self.anchor = torch.as_tensor(anchor, dtype=torch.float32, device=self.device).reshape(1, 2)
        self.prev_target = torch.as_tensor(prev, dtype=torch.float32, device=self.device).reshape(1, 12)
        return {"skill": self.skill_id, "anchor": list(map(float, anchor)), **info}

    def infer(self, state, state_history=None):
        quat = state["root_quat_w"][0].detach().cpu().numpy().astype(np.float64)
        com = state["com_xy_local_m"][0].detach().cpu().numpy().astype(np.float64)
        out = self.ad.step(quat, com)
        self.last_info = out
        self.prev_target = torch.as_tensor(out["target_rad"], dtype=torch.float32, device=self.device).reshape(1, 12)
        return self.prev_target.clone()

    def observe_post_physics(self, state_post: dict, applied_target, com_xy_local_post):
        proprio = {
            "quaternion_xyzw": np.asarray(state_post["quat"][0].detach().cpu().numpy(), dtype=np.float64),
            "angular_velocity_rad_s": np.asarray(state_post["ang_vel_w"][0].detach().cpu().numpy(), dtype=np.float64),
            "linear_velocity_m_s": np.asarray(state_post["lin_vel_w"][0].detach().cpu().numpy(), dtype=np.float64),
            "joint_position_rad": np.asarray(state_post["joint_pos"][0].detach().cpu().numpy(), dtype=np.float64),
            "joint_velocity_rad_s": np.asarray(state_post["joint_vel"][0].detach().cpu().numpy(), dtype=np.float64),
        }
        if torch.is_tensor(applied_target):
            ap = np.asarray(applied_target.reshape(-1).detach().cpu().numpy(), dtype=np.float64)
        else:
            ap = np.asarray(applied_target, dtype=np.float64).reshape(-1)
        if torch.is_tensor(com_xy_local_post):
            com = np.asarray(com_xy_local_post.reshape(-1).detach().cpu().numpy(), dtype=np.float64).reshape(2)
        else:
            com = np.asarray(com_xy_local_post, dtype=np.float64).reshape(2)
        return self.ad.observe_post_step(proprio, ap, com)

    def status(self, state):
        return dict(self.last_info) if self.last_info else {}

    def manifest(self):
        return {"skill_id": self.skill_id, "obs_dim": 137, "history": 3, "frame_dim": 45,
                "action": "absolute normalized target lo+(tanh+1)/2*(hi-lo); 0.24 slew, 0.02 margin",
                "checkpoint": str(self.path), "sha256": RECOVERY_STABILIZE["sha256"],
                "source_adapter_sha256": sha256_file(self.path.parent / "inference_adapter.py")}


# ------------------------------------------------------------------ MOVE_FEET (v15 DLC C02 109-D)
class MoveFeetC02Adapter(SkillAdapter):
    skill_id = "MOVE_FEET"

    def __init__(self, device="cuda:0"):
        from go2_arena.policy import load_actor
        from v15skills_c02.engine import DLCEngine
        from v15skills_c02.geometry import plane_frame_t_flat, validate_public_command
        from v15skills_c02.constants import ACTION_CLIP
        from v15skills.geometry import quat_to_matrix_t
        self.device = torch.device(device)
        self.path = Path(MOVE_FEET["path"])
        if sha256_file(self.path) != MOVE_FEET["sha256"]:
            raise RuntimeError("MOVE_FEET hash mismatch")
        self.actor, info = load_actor(self.path, device=str(self.device))
        if int(info["obs_dim"]) != 109 or int(info["action_dim"]) != 12:
            raise RuntimeError(f"MOVE_FEET ABI mismatch: {info}")
        self.checkpoint_info = info
        self.actor.eval()
        self.engine = DLCEngine(1, self.device)
        self.ACTION_CLIP = float(ACTION_CLIP)
        self.prev_action = torch.zeros((1, 12), device=self.device)
        self.last_info = {}
        self.cmd_deltas = None
        self.entered = False
        self._validate = validate_public_command
        self._plane_frame = plane_frame_t_flat
        self._quat_to_matrix = quat_to_matrix_t

    def _engine_obs(self, state):
        from v15skills_c02.constants import CONTROL_DT, OBS_DIM
        eng = self.engine
        jpos = state["joint_pos"]
        jvel = state["joint_vel"]
        root_quat = state["root_quat_w"]
        root_lin = state["root_lin_vel_w"]
        root_ang = state["root_ang_vel_b"]
        fp = state["foot_pos_w"]
        fc = state["foot_contact"]
        clr = state["foot_surface_clearance"]
        foot_v = state["foot_vel_w"]
        foot_speed_xy = torch.linalg.norm(foot_v[..., :2], dim=-1)
        R_body = self._quat_to_matrix(root_quat)
        yaw = torch.atan2(R_body[:, 1, 0], R_body[:, 0, 0])
        R_plane = self._plane_frame(yaw)
        n_world = torch.tensor([0.0, 0.0, 1.0], device=self.device).unsqueeze(0).repeat(1, 1)
        n_b = torch.einsum("nji,nj->ni", R_body, n_world)
        v_h = torch.einsum("nji,nj->ni", R_plane, root_lin)
        jdef = torch.as_tensor(DEFAULT_JOINT_POS, device=self.device, dtype=torch.float32).unsqueeze(0)
        resid_w = eng.target_w - fp
        resid_p = torch.einsum("nji,nkj->nki", R_plane, resid_w)
        goal_w = eng.target_w - eng.origin_w
        goal_p = torch.einsum("nji,nkj->nki", R_plane, goal_w)
        foot_feats = []
        pending = eng.pending
        completed = eng.completed_mask
        for leg in range(4):
            foot_feats.extend([
                (resid_p[:, leg, :] / 0.10).clamp(-3.0, 3.0),
                (goal_p[:, leg, :] / 0.10).clamp(-3.0, 3.0),
                eng.nonzero[:, leg].float().unsqueeze(-1),
                eng.active_mask[:, leg].float().unsqueeze(-1),
                pending[:, leg].float().unsqueeze(-1),
                completed[:, leg].float().unsqueeze(-1),
                fc[:, leg].float().unsqueeze(-1),
                (clr[:, leg:leg + 1] / 0.05).clamp(-3.0, 3.0),
                (foot_speed_xy[:, leg:leg + 1] / 0.5).clamp(0.0, 2.0),
            ])
        foot_block = torch.cat(foot_feats, dim=-1)
        ph = eng.phase
        phase_onehot = torch.stack([(ph == 0).float(), (ph == 1).float(), (ph == 2).float(), (ph == 3).float()], dim=-1)
        global_block = torch.cat([
            eng.zero_obs.float().unsqueeze(-1),
            phase_onehot,
            ((eng.cmd_elapsed_steps.float() * CONTROL_DT) / 3.0).clamp(0.0, 2.0).unsqueeze(-1),
            ((eng.leg_elapsed_steps.float() * CONTROL_DT) / 3.0).clamp(0.0, 1.2).unsqueeze(-1),
            (eng.leg_dwell.float() / 25.0).clamp(0.0, 1.0).unsqueeze(-1),
            (eng.final_dwell_count.float() / 25.0).clamp(0.0, 1.0).unsqueeze(-1),
            (pending.float().sum(-1) / 4.0).unsqueeze(-1),
            (completed.float().sum(-1) / 4.0).unsqueeze(-1),
            ((eng.warmup_left.float() * CONTROL_DT) / 0.8).clamp(0.0, 1.0).unsqueeze(-1),
        ], dim=-1)
        obs = torch.cat([
            v_h / 0.5,
            root_ang,
            n_b,
            jpos - jdef,
            jvel / 5.0,
            self.prev_action,
            foot_block,
            global_block,
        ], dim=-1)
        assert obs.shape[-1] == OBS_DIM, obs.shape
        return obs, {"foot_speed_xy": foot_speed_xy, "clearance": clr}

    def enter(self, state, command, transition_context=None):
        """command: dict with deltas (4x3), warmup_s, or list[4][3]."""
        ctx = transition_context or {}
        if isinstance(command, dict):
            deltas = np.asarray(command["deltas"], dtype=np.float64).reshape(4, 3)
            warmup_s = float(command.get("warmup_s", 0.6))
        else:
            deltas = np.asarray(command, dtype=np.float64).reshape(4, 3)
            warmup_s = float(ctx.get("warmup_s", 0.6))
        heading_yaw = float(ctx.get("heading_yaw", 0.0))
        foot_pos = state["foot_pos_w"][0].detach().cpu().numpy().astype(np.float64)
        clr = state["foot_surface_clearance"][0].detach().cpu().numpy().astype(np.float64)
        # Validate with the C02 source validator (flat ground, full measured state)
        reason, detail = self._validate(deltas, foot_pos_w=foot_pos, foot_clearance_m=clr,
                                        heading_yaw=heading_yaw, ground_z=0.0)
        speed = float(torch.linalg.norm(state["root_lin_vel_w"]).item())
        ang = float(torch.linalg.norm(state["root_ang_vel_b"]).item())
        contacts = state["foot_contact"][0].bool().all().item()
        if reason is None and not contacts:
            reason, detail = "not_all_four_paws_contact", {}
        if reason is None and (speed > 0.15 or ang > 1.0):
            reason, detail = "start_not_quasistatic", {"speed": speed, "ang": ang}
        if reason is not None:
            return {"skill": self.skill_id, "accepted": False, "reason": reason, "detail": detail}
        self.cmd_deltas = deltas
        self.prev_action.zero_()
        # C02 reset signature: ids, cmd_deltas, cmd_order, n_cmds, warmup_steps, dynamic,
        # foot_pos, clearance, heading_yaw, root_xy
        warm_ticks = int(round(warmup_s / 0.02))
        eng = self.engine
        eng.reset(torch.tensor([0], device=self.device, dtype=torch.long),
                  torch.as_tensor(deltas, device=self.device, dtype=torch.float32).unsqueeze(0),
                  torch.arange(4, device=self.device, dtype=torch.long).unsqueeze(0).unsqueeze(0),
                  torch.tensor([1], device=self.device, dtype=torch.long),
                  torch.tensor([warm_ticks], device=self.device, dtype=torch.long),
                  torch.tensor([False], device=self.device, dtype=torch.bool),
                  state["foot_pos_w"].to(self.device).float(),
                  state["foot_surface_clearance"].to(self.device).float(),
                  torch.tensor([heading_yaw], device=self.device, dtype=torch.float32),
                  state["root_pos_w"][:, :2].to(self.device).float())
        self.entered = True
        self.last_info = {}
        return {"skill": self.skill_id, "accepted": True, "deltas": deltas.tolist(),
                "warmup_s": warmup_s, "heading_yaw": heading_yaw,
                "checkpoint": {"sha256": self.checkpoint_info["sha256"], "obs_dim": self.checkpoint_info["obs_dim"]}}

    def infer(self, state, state_history=None):
        obs, diag = self._engine_obs(state)
        with torch.no_grad():
            act = self.actor(obs.to(self.device)).to(self.device)
        act = torch.clamp(act, -self.ACTION_CLIP, self.ACTION_CLIP)
        self.prev_action = act.detach().clone()
        self.last_info = {"obs": obs, "raw_action": act, **diag}
        jdef = torch.as_tensor(DEFAULT_JOINT_POS, device=self.device, dtype=torch.float32).unsqueeze(0)
        return jdef + ACTION_SCALE_RAD * act

    def observe_post_physics(self, state_post: dict, applied_target=None):
        from v15skills.geometry import quat_to_matrix_t
        eng = self.engine
        root_pos = state_post["root_pos_w"]
        root_quat = state_post["root_quat_w"]
        root_lin = state_post["root_lin_vel_w"]
        root_ang_b = state_post["root_ang_vel_b"]
        fp = state_post["foot_pos_w"]
        fc = state_post["foot_contact"]
        clr = state_post["foot_surface_clearance"]
        fv = state_post["foot_vel_w"]
        fspd = torch.linalg.norm(fv[..., :2], dim=-1)
        R_body = quat_to_matrix_t(root_quat)
        yaw = torch.atan2(R_body[:, 1, 0], R_body[:, 0, 0])
        tilt_deg = torch.rad2deg(torch.acos(R_body[:, 2, 2].clamp(-1.0, 1.0)))
        root_h = root_pos[:, 2] - state_post["env_origin_z"]
        base_force = state_post["base_contact_force_n"]
        wall_force = state_post["wall_contact_force_n"]
        invalid = ~state_post["state_finite"]
        ids = torch.tensor([0], device=self.device, dtype=torch.long)
        eng.post_step(ids, fp, fc, clr, fspd, root_pos, root_quat, root_lin, root_ang_b,
                      base_force, wall_force, tilt_deg, root_h, invalid, yaw)
        self.last_info = {"engine": self._engine_summary(state_post)}

    def _engine_summary(self, state):
        eng = self.engine
        fp = state["foot_pos_w"]
        resid = torch.linalg.norm((eng.target_w - fp)[..., :2], dim=-1)
        resid_z = (eng.target_w[..., 2] - fp[..., 2]).abs()
        return {
            "phase": int(eng.phase[0].item()), "done": bool(eng.done[0].item()),
            "episode_success": bool(eng.episode_success[0].item()),
            "episode_failure": bool(eng.episode_failure[0].item()),
            "failure_code": int(eng.failure_code[0].item()),
            "active_leg": int(eng.active_leg[0].item()),
            "leg_lifted": eng.leg_lifted[0].detach().cpu().numpy().astype(bool).tolist(),
            "leg_dwell": int(eng.leg_dwell[0].item()),
            "final_dwell_count": int(eng.final_dwell_count[0].item()),
            "final_good": bool(eng.final_good[0].item()),
            "target_w": eng.target_w[0].detach().cpu().numpy().tolist(),
            "origin_w": eng.origin_w[0].detach().cpu().numpy().tolist(),
            "foot_pos_w": fp[0].detach().cpu().numpy().tolist(),
            "resid_xy_m": resid[0].detach().cpu().numpy().tolist(),
            "resid_z_m": resid_z[0].detach().cpu().numpy().tolist(),
            "foot_contact": state["foot_contact"][0].detach().cpu().numpy().astype(bool).tolist(),
            "support_violation": bool(eng.support_violation[0].any().item()),
            "support_lift_violation": bool(eng.support_lift_violation[0].any().item()),
            "support_drag_violation": bool(eng.support_drag_violation[0].any().item()),
            "active_drag_violation": bool(eng.active_drag_violation[0].item()),
            "penetration_violation": bool(eng.penetration_violation[0].item()),
        }

    def status(self, state):
        if not self.entered:
            return {"accepted": False}
        s = self._engine_summary(state)
        return s

    def manifest(self):
        return {"skill_id": self.skill_id, "obs_dim": 109, "action": "C02 raw clamp +/-3.0; target=default+0.25*action",
                "checkpoint": str(self.path), "sha256": MOVE_FEET["sha256"],
                "contract": "v15skills_c02.env/env.py DLCEngine + 109-D observation"}
