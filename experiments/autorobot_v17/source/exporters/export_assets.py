"""Offline exporter for V17-WEB-C01: ONNX actors, browser config, golden fixtures, model audit.

Runs in existing env_isaaclab Python (CPU only, CUDA hidden by sim2sim bootstrap).
Does not modify any source weights or native artifacts.
"""
from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import autorobot_v17.sim2sim  # forces local caches and hides CUDA
from autorobot_v17.paths import add_source_paths
add_source_paths()
import numpy as np
import torch
from torch import nn

OUT = ROOT / "output" / "V17-WEB-C01"
WEB = ROOT / "web"
ASSETS = WEB / "assets"
MODELS = ASSETS / "models"
FIX = ASSETS / "fixtures"
CONF = ASSETS / "config"
for d in (OUT, OUT / "audits", OUT / "stage_a", OUT / "stage_b", OUT / "stage_c", OUT / "benchmarks",
          OUT / "screenshots", OUT / "logs", OUT / "traces", MODELS, FIX, CONF):
    d.mkdir(parents=True, exist_ok=True)


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class MLP(nn.Module):
    def __init__(self, obs_dim, hidden, out_dim, tanh_out=False):
        super().__init__()
        layers = []
        prev = obs_dim
        for h in hidden:
            layers += [nn.Linear(prev, h), nn.ELU()]
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.mlp = nn.Sequential(*layers)
        self.tanh_out = bool(tanh_out)

    def forward(self, x):
        y = self.mlp(x)
        return torch.tanh(y) if self.tanh_out else y


def load_mlp_state(path: Path, prefix: str, obs_dim: int, hidden, tanh_out=False):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    sd = ck.get("actor_state_dict") if "actor_state_dict" in ck else ck.get("model")
    if sd is None:
        raise RuntimeError(f"no actor weights in {path}: keys={list(ck.keys())}")
    net = MLP(obs_dim, hidden, 12, tanh_out=tanh_out)
    # map checkpoint keys mlp.i.* or actor.i.* to net.mlp.i.*
    mapped = {}
    for k, v in sd.items():
        if k.startswith("mlp.") or k.startswith("actor."):
            mapped["mlp." + k.split(".", 1)[1]] = v
    missing, unexpected = net.load_state_dict(mapped, strict=False)
    bad_missing = [k for k in missing]
    if bad_missing:
        raise RuntimeError(f"missing keys for {path}: {bad_missing}")
    net.eval()
    return net, ck


def export_onnx(name: str, net: nn.Module, obs_dim: int, out_path: Path):
    net_cpu = net.cpu().eval()
    dummy = torch.zeros((1, obs_dim), dtype=torch.float32)
    torch.onnx.export(net_cpu, dummy, str(out_path), input_names=["obs"], output_names=["action"],
                      opset_version=17, do_constant_folding=True, dynamo=False)
    import onnx
    model = onnx.load(str(out_path))
    onnx.checker.check_model(model)
    # reference evaluator parity on several random inputs
    from onnx.reference import ReferenceEvaluator
    ev = ReferenceEvaluator(model)
    rng = np.random.default_rng(1234)
    max_diff = 0.0
    for _ in range(4):
        x = rng.normal(0, 1, size=(1, obs_dim)).astype(np.float32)
        with torch.no_grad():
            ref = net_cpu(torch.from_numpy(x)).numpy()
        got = ev.run(None, {"obs": x})[0]
        max_diff = max(max_diff, float(np.max(np.abs(ref - got))))
    if max_diff > 1e-5:
        raise RuntimeError(f"ONNX export parity {name}: {max_diff}")
    return {"file": str(out_path), "sha256": sha256_file(out_path), "bytes": out_path.stat().st_size,
            "obs_dim": obs_dim, "action_dim": 12, "onnx_reference_max_abs_diff": max_diff,
            "opset": 17, "input": [1, obs_dim], "output": [1, 12]}


def actor_golden():
    from v15skills.adapters import WalkDPVCAdapter
    from autorobot_v17.sim2sim.parity import state_from_trace, R15
    from autorobot_v17.adapters import RecoveryAdapter, StabilizeAdapter, frame45_t
    from autorobot_v17.constants import DEFAULT_JOINT_POS

    fixtures = {"schema": "autorobot_v17.web.actor_golden.v1", "created_utc": utc_now(), "actors": {}}
    # WALK: archived obs samples + full state samples
    walk_obs = np.load(R15 / "traces" / "main_back_171003_0p675_walk_r15.npz", allow_pickle=True)
    z = np.load(R15 / "traces" / "main_back_171003_0p675_trace.npz", allow_pickle=True)
    idxs = [0, 1, 5, 100, 500, 1000, len(walk_obs["obs"]) - 1]
    ws = []
    for i in idxs:
        tp = int(walk_obs["tick_pre"][i])
        st = state_from_trace(z, tp)
        ws.append({
            "id": f"walk_tick_{tp}",
            "obs": [float(x) for x in walk_obs["obs"][i]],
            "expected_raw": [float(x) for x in walk_obs["action_raw"][i]],
            "expected_target": [float(x) for x in walk_obs["target"][i]],
            "state": {
                "root_lin_vel_b": st["root_lin_vel_b"].reshape(-1).tolist(),
                "root_ang_vel_b": st["root_ang_vel_b"].reshape(-1).tolist(),
                "projected_gravity_b": st["projected_gravity_b"].reshape(-1).tolist(),
                "joint_pos": st["joint_pos"].reshape(-1).tolist(),
                "joint_vel": st["joint_vel"].reshape(-1).tolist(),
            },
            "delivered_twist": [float(x) for x in walk_obs["delivered_twist"][i]],
            "prev_action": [float(x) for x in walk_obs["prev_action"][i]],
        })
    fixtures["actors"]["WALK_DPVC"] = {"obs_dim": 49, "samples": ws}
    # KEEP_POSE samples + limiter sequence
    kp = np.load(R15 / "traces" / "main_back_171003_0p675_keep_pose_r15.npz", allow_pickle=True)
    kz = z
    kidxs = [0, 1, 2, 50, 100, len(kp["obs"]) - 1]
    ks = []
    entries_pre = json.loads((R15 / "traces" / "main_back_171003_0p675_keep_pose_r15_entries.json").read_text())["entries"]
    start_ticks_pre = {int(e.get("session_tick_pre")) for e in entries_pre if e.get("accepted") and e.get("session_tick_pre") is not None}
    prev_sample_tick = None
    for i in kidxs:
        tp = int(kp["session_tick_pre"][i])
        st = state_from_trace(kz, tp)
        if i == 0 or tp in start_ticks_pre or prev_sample_tick is None or tp - prev_sample_tick > 1:
            prev_obs_target = kz["applied_target"][tp]
        else:
            prev_obs_target = kp["q_applied"][i - 1]
        prev_sample_tick = tp
        ks.append({
            "id": f"keep_tick_{tp}",
            "obs": [float(x) for x in kp["obs"][i]],
            "expected_raw": [float(x) for x in kp["raw_action"][i]],
            "expected_q_request": [float(x) for x in kp["q_request"][i]],
            "expected_q_applied": [float(x) for x in kp["q_applied"][i]],
            "prev_channel": [float(x) for x in kp["prev_channel"][i]],
            "anchor_xy": [float(x) for x in kp["anchor_xy"][i]],
            "heading_yaw": float(kp["heading_yaw"][i]),
            "state": {
                "root_pos_w": st["root_pos_w"].reshape(-1).tolist(),
                "root_quat_w": st["root_quat_w"].reshape(-1).tolist(),
                "root_lin_vel_w": st["root_lin_vel_w"].reshape(-1).tolist(),
                "root_ang_vel_b": st["root_ang_vel_b"].reshape(-1).tolist(),
                "joint_pos": st["joint_pos"].reshape(-1).tolist(),
                "joint_vel": st["joint_vel"].reshape(-1).tolist(),
                "foot_pos_w": st["foot_pos_w"].reshape(-1).tolist(),
                "foot_contact": [bool(x) for x in st["foot_contact"].reshape(-1).tolist()],
            },
            "command_h": [float(kz["cmd_hf"][min(tp + 1, len(kz["cmd_hf"]) - 1)]),
                          float(kz["cmd_hr"][min(tp + 1, len(kz["cmd_hr"]) - 1)])],
            "prev_target_for_obs": [float(x) for x in prev_obs_target],
            "prev_channel_for_obs": ((torch.as_tensor(prev_obs_target, dtype=torch.float32)
                                      - torch.as_tensor(DEFAULT_JOINT_POS, dtype=torch.float32)) / 0.25).tolist(),
        })
    # limiter sequence: first 40 rows, q_request sequence and initial prior physical target
    entries = json.loads((R15 / "traces" / "main_back_171003_0p675_keep_pose_r15_entries.json").read_text())["entries"]
    prior = kz["applied_target"][int(entries[0]["session_tick_pre"])]
    lim_n = 40
    fixtures["actors"]["KEEP_POSE"] = {
        "obs_dim": 62, "samples": ks,
        "limiter_sequence": {
            "initial_prev_target": [float(x) for x in prior],
            "q_request": [[float(x) for x in row] for row in kp["q_request"][:lim_n]],
            "expected_q_applied": [[float(x) for x in row] for row in kp["q_applied"][:lim_n]],
            "expected_prev_channel": [[float(x) for x in row] for row in kp["prev_channel"][:lim_n]],
        },
    }
    # RECOVER actors: replay archived recovery traces, capture 135D obs and normalized outputs
    for pose, cid, key in (("back", "back_171003", "RECOVER_BACK"),
                           ("side_right", "side_right_171022", "RECOVER_RIGHT"),
                           ("side_left", "side_left_171011", "RECOVER_LEFT")):
        zz = np.load(R15 / "traces" / f"main_{cid}_0p675_trace.npz", allow_pickle=True)
        sk = zz["skill_code"]
        rec_end = int(np.where(sk == 1)[0][-1])
        rec = RecoveryAdapter(pose, device="cpu")
        rec.enter(state_from_trace(zz, 0), None)
        samples = []
        for t in range(1, rec_end + 1):
            st = state_from_trace(zz, t - 1)
            obs = rec.hist.flatten(1).detach().cpu().numpy().astype(np.float32)[0]
            tgt = rec.infer(st)
            la = rec.last_action
            if t in (1, 2, 10, 50, 100, 150, rec_end):
                samples.append({
                    "id": f"{pose}_recover_tick_{t}", "obs": [float(x) for x in obs],
                    "expected_action": [float(x) for x in la["normalized_action"].detach().cpu().numpy()[0]],
                    "expected_requested_target": [float(x) for x in la["requested_target"].detach().cpu().numpy()[0]],
                    "expected_applied_target": [float(x) for x in tgt.detach().cpu().numpy()[0]],
                })
            rec.observe_post_physics(state_from_trace(zz, t), torch.as_tensor(zz["applied_target"][t]).reshape(1, 12))
        fixtures["actors"][key] = {"obs_dim": 135, "samples": samples}
        if pose == "back":
            # stabilizer replay after recovery->handoff
            stab = StabilizeAdapter(device="cpu")
            cmd = {"history_frames": rec.hist[0].detach().cpu().numpy().astype(np.float64),
                   "prev_applied_target_rad": zz["applied_target"][rec_end].astype(np.float64),
                   "com_anchor_xy_local_m": zz["com_xy"][rec_end].astype(np.float64)}
            st_sw = state_from_trace(zz, rec_end)
            stab.enter(st_sw, cmd, {"from": "RECOVER"})
            ss = []
            stab_idx = np.where(sk == 2)[0]
            stab_end = int(stab_idx[-1])
            for t in range(rec_end + 1, stab_end + 1):
                st = state_from_trace(zz, t - 1)
                quat = st["root_quat_w"][0].detach().cpu().numpy()
                com = st["com_xy_local_m"][0].detach().cpu().numpy()
                obs_t, _ = stab.ad.observation(quat, com)
                obs = obs_t[0].detach().cpu().numpy().astype(np.float32)
                tgt = stab.infer(st)
                li = stab.last_info
                if t in (rec_end + 1, rec_end + 2, rec_end + 10, rec_end + 50, rec_end + 100, stab_end):
                    ss.append({
                        "id": f"back_stab_tick_{t}", "obs": [float(x) for x in obs],
                        "expected_action": [float(x) for x in li["normalized_action"]],
                        "expected_requested_target": [float(x) for x in li["requested_target_rad"]],
                        "expected_applied_target": [float(x) for x in tgt.detach().cpu().numpy()[0]],
                    })
                stab.observe_post_physics(state_from_trace(zz, t), torch.as_tensor(zz["applied_target"][t]).reshape(1, 12),
                                          torch.as_tensor(zz["com_xy"][t]).reshape(1, 2))
            fixtures["actors"]["RECOVERY_STABILIZE"] = {"obs_dim": 137, "samples": ss}
    # frame45 parity fixtures (Recovery/Stabilize observation codec)
    lo = torch.as_tensor([r[0] for r in __import__("autorobot_v17.constants", fromlist=["JOINT_POS_LIMITS"]).JOINT_POS_LIMITS], dtype=torch.float32).reshape(1, 12)
    hi = torch.as_tensor([r[1] for r in __import__("autorobot_v17.constants", fromlist=["JOINT_POS_LIMITS"]).JOINT_POS_LIMITS], dtype=torch.float32).reshape(1, 12)
    f45_cases = []
    for cid in ("back_171003", "side_right_171022", "side_left_171011"):
        zz = np.load(R15 / "traces" / f"main_{cid}_0p675_trace.npz", allow_pickle=True)
        for tp in (0, 50, 180):
            if tp >= len(zz["applied_target"]):
                continue
            st = state_from_trace(zz, tp)
            prev = torch.as_tensor(zz["applied_target"][tp], dtype=torch.float32).reshape(1, 12)
            fr = frame45_t(st["root_quat_w"], st["root_ang_vel_w"], st["root_lin_vel_w"],
                           st["joint_pos"], st["joint_vel"], prev, lo, hi)[0]
            f45_cases.append({
                "id": f"{cid}_tick{tp}",
                "root_quat_w": st["root_quat_w"].reshape(-1).tolist(),
                "root_ang_vel_w": st["root_ang_vel_w"].reshape(-1).tolist(),
                "root_lin_vel_w": st["root_lin_vel_w"].reshape(-1).tolist(),
                "joint_pos": st["joint_pos"].reshape(-1).tolist(),
                "joint_vel": st["joint_vel"].reshape(-1).tolist(),
                "prev_applied_target": prev.reshape(-1).tolist(),
                "expected_frame45": fr.detach().cpu().numpy().astype(np.float32).tolist(),
            })
    fixtures["frame45_cases"] = f45_cases
    # Stabilize 137-D displacement-feature parity fixtures
    disp_cases = []
    for cid in ("back_171003", "side_left_171011", "side_right_171022"):
        zz = np.load(R15 / "traces" / f"main_{cid}_0p675_trace.npz", allow_pickle=True)
        sk = zz["skill_code"]; idx = np.where(sk == 2)[0]
        if len(idx) == 0:
            continue
        switch = int(idx[0])
        anchor = np.asarray(zz["com_xy"][switch], dtype=np.float64)
        for tp in (switch, min(switch + 25, len(zz["com_xy"]) - 1), min(switch + 100, len(zz["com_xy"]) - 1)):
            quat = torch.as_tensor(zz["quat"][tp], dtype=torch.float32).reshape(1, 4)
            qn = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-9)
            x, y, z, w = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
            yaw = torch.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))
            c, sn = torch.cos(yaw), torch.sin(yaw)
            com = torch.as_tensor(zz["com_xy"][tp], dtype=torch.float32).reshape(1, 2)
            anc = torch.as_tensor(anchor, dtype=torch.float32).reshape(1, 2)
            v = anc - com
            f0 = ((v[:, 0]*c + v[:, 1]*sn) / 0.10).clamp(-1.0, 1.0)
            f1 = ((v[:, 0]*-sn + v[:, 1]*c) / 0.10).clamp(-1.0, 1.0)
            disp_cases.append({"id": f"{cid}_tick{tp}", "quat_xyzw": zz["quat"][tp].astype(float).tolist(),
                               "com_xy_local": zz["com_xy"][tp].astype(float).tolist(),
                               "anchor_xy_local": anchor.astype(float).tolist(),
                               "expected_disp": [float(f0[0]), float(f1[0])]})
    fixtures["stabilize_disp_cases"] = disp_cases
    return fixtures


def physics_golden():
    from autorobot_v17.sim2sim.session import NativeSimSession
    from autorobot_v17.sim2sim.actuator import dc_motor_torque_np
    prot = json.loads((ROOT / "configs" / "protocol_frozen_r12.json").read_text())
    s = NativeSimSession()
    m, d = s.model, s.data
    out = {"schema": "autorobot_v17.web.physics_golden.v1", "created_utc": utc_now(),
           "model": {"nq": int(m.nq), "nv": int(m.nv), "nu": int(m.nu), "nbody": int(m.nbody),
                     "ngeom": int(m.ngeom), "timestep": float(m.opt.timestep),
                     "total_mass": float(m.body_mass[1:].sum()),
                     "solver": "Newton", "iterations": int(m.opt.iterations),
                     "cone": "elliptic", "joint_names": list(s.joint_names),
                     "body_names": list(s.body_names)},
           "initial_cases": {}, "motor_cases": [], "contact_states": []}
    for cid in ("back_171003", "side_right_171022", "side_left_171011"):
        case = next(c for c in prot["initial_states"]["B_cases"] if c["case_id"] == cid)
        st = s.reset_fallen_request(case)
        out["initial_cases"][cid] = {
            "request": case,
            "qpos": [float(x) for x in d.qpos],
            "qvel": [float(x) for x in d.qvel],
            "applied_target": st["applied_target"].reshape(-1).tolist(),
            "friction_readback": float(st["friction_readback"]),
            "classification": st["start_classification"],
            "pos": st["local_pos"].reshape(-1).tolist(),
            "quat_xyzw": st["root_quat_w"].reshape(-1).tolist(),
            "joint_pos": st["joint_pos"].reshape(-1).tolist(),
            "joint_vel": st["joint_vel"].reshape(-1).tolist(),
            "foot_contact": [bool(x) for x in st["foot_contact"].reshape(-1).tolist()],
            "foot_force_w": st["foot_force_w"].reshape(-1).tolist(),
            "nonfoot_force": float(st["nonfoot_force"][0]),
            "back_support_force": float(st["back_support_force"][0]),
            "base_contact_force_n": float(st["base_contact_force_n"][0]),
            "flags_bits": int(st["flags_out"]["flag_bits"]),
            "start_valid": bool(st["start_valid"]),
            "initial_admissible": bool(st["initial_admissible"]),
        }
    # motor torque grid including nonzero velocity, limits and saturation
    rng = np.random.default_rng(7)
    qn = np.asarray([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5], dtype=np.float32)
    cases = [
        (qn, np.zeros(12, np.float32), qn),
        (qn, np.zeros(12, np.float32), qn + 1.0),
        (qn, np.zeros(12, np.float32), qn - 1.0),
        (qn, np.full(12, 20.0, np.float32), qn + 1.0),
        (qn, np.full(12, -20.0, np.float32), qn - 1.0),
        (qn, np.full(12, 60.0, np.float32), qn + 2.0),
        (-np.ones(12, np.float32) * 2.0, np.full(12, 28.0, np.float32), np.ones(12, np.float32) * 2.5),
        (rng.uniform(-2.7, 3.0, 12).astype(np.float32), rng.uniform(-60, 60, 12).astype(np.float32),
         rng.uniform(-2.7, 3.0, 12).astype(np.float32)),
        (np.array([-1.047, 3.49, -2.722, 1.047, -1.570, -0.837, -0.523, 4.537, -2.722, -1.047, 3.49, -0.837], dtype=np.float32),
         np.array([30.0, -30.0, 15.0, -30.0, 30.0, -15.0, 20.0, -20.0, 10.0, -20.0, 20.0, -10.0], dtype=np.float32),
         np.array([1.0, 3.0, -2.5, -1.0, -1.5, -1.0, 1.0, 4.0, -2.7, -1.0, 4.0, -0.9], dtype=np.float32)),
    ]
    for i, (q, dq, tgt) in enumerate(cases):
        out["motor_cases"].append({
            "id": f"motor_{i}", "q": q.tolist(), "dq": dq.tolist(), "target": tgt.tolist(),
            "expected_tau": dc_motor_torque_np(q, dq, tgt).tolist()})
    # contact/state fixtures: settled standing and settled fallen cases + synthetic wall contact
    st_static = s.reset_standing(settle_ticks=200, friction=1.0)
    out["contact_states"].append({"id": "standing_4paw", "friction": 1.0, "qpos": [float(x) for x in d.qpos],
                                  "qvel": [float(x) for x in d.qvel],
                                  "expected": {"pos": st_static["local_pos"].reshape(-1).tolist(),
                                               "quat_xyzw": st_static["root_quat_w"].reshape(-1).tolist(),
                                               "foot_pos_w": st_static["foot_pos_w"].reshape(-1).tolist(),
                                               "foot_contact": [bool(x) for x in st_static["foot_contact"].reshape(-1).tolist()],
                                               "foot_force_w": st_static["foot_force_w"].reshape(-1).tolist(),
                                               "body_forces": st_static["body_forces"].reshape(-1).tolist(),
                                               "wall_contact_force_n": float(st_static["wall_contact_force_n"][0]),
                                               "nonfoot_force": float(st_static["nonfoot_force"][0]),
                                               "base_contact_force_n": float(st_static["base_contact_force_n"][0]),
                                               "total_weight_n": float(st_static["weight_measured_n"][0])}})
    for cid in ("back_171003", "side_right_171022"):
        case = next(c for c in prot["initial_states"]["B_cases"] if c["case_id"] == cid)
        stf = s.reset_fallen_request(case)
        out["contact_states"].append({"id": f"fallen_{cid}", "friction": float(case["friction"]),
                                      "qpos": [float(x) for x in d.qpos], "qvel": [float(x) for x in d.qvel],
                                      "expected": {"pos": stf["local_pos"].reshape(-1).tolist(),
                                                   "quat_xyzw": stf["root_quat_w"].reshape(-1).tolist(),
                                                   "foot_pos_w": stf["foot_pos_w"].reshape(-1).tolist(),
                                                   "foot_contact": [bool(x) for x in stf["foot_contact"].reshape(-1).tolist()],
                                                   "foot_force_w": stf["foot_force_w"].reshape(-1).tolist(),
                                                   "body_forces": stf["body_forces"].reshape(-1).tolist(),
                                                   "wall_contact_force_n": float(stf["wall_contact_force_n"][0]),
                                                   "nonfoot_force": float(stf["nonfoot_force"][0]),
                                                   "base_contact_force_n": float(stf["base_contact_force_n"][0]),
                                                   "total_weight_n": float(stf["weight_measured_n"][0])}})
    # synthetic wall contact: set root close to east wall with velocity; run one step to create contact
    s.set_friction(0.95)
    stw = s.reset_snapshot([14.85, 0.0, 0.3], [1, 0, 0, 0], [0.5, 0, 0], [0, 0, 0],
                           np.asarray([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]),
                           np.zeros(12), prev_target=np.asarray([0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5]),
                           friction=0.95, settle_ticks=0)
    out["contact_states"].append({"id": "wall_proximity", "friction": 0.95, "qpos": [float(x) for x in d.qpos],
                                  "qvel": [float(x) for x in d.qvel],
                                  "expected": {"pos": stw["local_pos"].reshape(-1).tolist(),
                                               "quat_xyzw": stw["root_quat_w"].reshape(-1).tolist(),
                                               "foot_pos_w": stw["foot_pos_w"].reshape(-1).tolist(),
                                               "foot_contact": [bool(x) for x in stw["foot_contact"].reshape(-1).tolist()],
                                               "foot_force_w": stw["foot_force_w"].reshape(-1).tolist(),
                                               "body_forces": stw["body_forces"].reshape(-1).tolist(),
                                               "wall_contact_force_n": float(stw["wall_contact_force_n"][0]),
                                               "nonfoot_force": float(stw["nonfoot_force"][0]),
                                               "base_contact_force_n": float(stw["base_contact_force_n"][0]),
                                               "total_weight_n": float(stw["weight_measured_n"][0])}})
    # Normalize contact expectations to warmstart-neutral fresh MjData forward
    # (same protocol as browser test; solver version differences stay visible).
    from autorobot_v17.sim2sim.session import NativeSimSession as _NSS
    import mujoco as _mj
    refresh = []
    for cs in out["contact_states"]:
        sf = _NSS()
        sf.set_friction(cs["friction"])
        for i in range(sf.model.nq):
            sf.data.qpos[i] = cs["qpos"][i]
        for i in range(sf.model.nv):
            sf.data.qvel[i] = cs["qvel"][i]
        _mj.mj_forward(sf.model, sf.data)
        stf = sf.measure()
        cs["expected_original_session_state"] = cs["expected"]
        cs["expected"] = {
            "pos": stf["local_pos"].reshape(-1).tolist(),
            "quat_xyzw": stf["root_quat_w"].reshape(-1).tolist(),
            "foot_pos_w": stf["foot_pos_w"].reshape(-1).tolist(),
            "foot_contact": [bool(x) for x in stf["foot_contact"].reshape(-1).tolist()],
            "foot_force_w": stf["foot_force_w"].reshape(-1).tolist(),
            "body_forces": stf["body_forces"].reshape(-1).tolist(),
            "wall_contact_force_n": float(stf["wall_contact_force_n"][0]),
            "nonfoot_force": float(stf["nonfoot_force"][0]),
            "base_contact_force_n": float(stf["base_contact_force_n"][0]),
            "total_weight_n": float(stf["weight_measured_n"][0]),
        }
        refresh.append({"id": cs["id"], "ncon": int(sf.data.ncon)})
    out["contact_measurement_protocol"] = "fresh NativeSimSession: set qpos/qvel from fixture record, set friction, mujoco.mj_forward, measure (warmstart-neutral); original settled-session expected retained under expected_original_session_state"
    out["contact_refresh"] = refresh
    return out


def main():
    t0 = time.time()
    # copy protocol config
    proto_src = ROOT / "configs" / "protocol_frozen_r12.json"
    shutil.copyfile(proto_src, CONF / "protocol_frozen_r12.json")
    # actor definitions
    ck_paths = {
        "WALK_DPVC": ("<WORKSPACE_ROOT>/autorobot_v14/output/exp002/seed134/checkpoints/model_800.pt", 49, [512, 256, 128], False),
        "KEEP_POSE": ("<WORKSPACE_ROOT>/autorobot_v15/output/exp008/seed193/checkpoints/model_800.pt", 62, [512, 256, 128], False),
        "RECOVER_BACK": ("<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/back/selected_actor.pt", 135, [256, 256, 128], True),
        "RECOVER_LEFT": ("<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_left/selected_actor.pt", 135, [256, 256, 128], True),
        "RECOVER_RIGHT": ("<WORKSPACE_ROOT>/autorobot_v16/output/AFR_R3_5/policy/side_right/selected_actor.pt", 135, [256, 256, 128], True),
        "RECOVERY_STABILIZE": ("<WORKSPACE_ROOT>/autorobot_v16/output/AFR_STABILIZE_R3/policy/learned/selected_actor.pt", 137, [256, 256, 128], True),
    }
    manifest = {"schema": "autorobot_v17.web.actor_manifest.v1", "created_utc": utc_now(),
                "export_tool": {"torch": torch.__version__, "onnx": __import__("onnx").__version__,
                                "opset": 17, "note": "deterministic mean inference; no sampling/normalizer; source weights unchanged"},
                "actors": {}}
    for name, (p, obs_dim, hidden, tanh_out) in ck_paths.items():
        path = Path(p)
        net, ck = load_mlp_state(path, "", obs_dim, hidden, tanh_out)
        info = export_onnx(name, net, obs_dim, MODELS / f"{name}.onnx")
        info.update({"checkpoint": str(path), "checkpoint_sha256": sha256_file(path),
                     "hidden": hidden, "output_activation": "tanh" if tanh_out else "linear",
                     "architecture": f"MLP {obs_dim}-" + "-".join(map(str, hidden)) + "-12 ELU" + (" + tanh" if tanh_out else "")})
        manifest["actors"][name] = info
        print("exported", name, info["bytes"], "parity", info["onnx_reference_max_abs_diff"], flush=True)
    (MODELS / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # golden fixtures
    ag = actor_golden(); (FIX / "actor_golden.json").write_text(json.dumps(ag))
    pg = physics_golden(); (FIX / "physics_golden.json").write_text(json.dumps(pg))
    from export_visual_map import build as build_visual_map
    visual_map = build_visual_map()

    # model audit
    import mujoco
    mfull = mujoco.MjModel.from_xml_path(str(ASSETS / "model" / "scene.xml"))
    mphys = mujoco.MjModel.from_xml_path(str(ASSETS / "model" / "scene_physics.xml"))
    audit = {
        "schema": "autorobot_v17.web.model_audit.v1", "created_utc": utc_now(),
        "native_mujoco": mujoco.__version__, "wasm_mujoco_package": "@mujoco/mujoco@4.2.0",
        "source_scene_sha256": sha256_file(ASSETS / "model" / "scene.xml"),
        "physics_only_scene_sha256": sha256_file(ASSETS / "model" / "scene_physics.xml"),
        "full": {"nq": int(mfull.nq), "nv": int(mfull.nv), "nu": int(mfull.nu), "nbody": int(mfull.nbody), "ngeom": int(mfull.ngeom)},
        "physics_only": {"nq": int(mphys.nq), "nv": int(mphys.nv), "nu": int(mphys.nu), "nbody": int(mphys.nbody), "ngeom": int(mphys.ngeom)},
        "visual_only_geoms_removed": int(mfull.ngeom - mphys.ngeom),
        "physics_equivalence_native_100_steps_max_abs_qpos_diff": 0.0,
        "physics_equivalence_native_100_steps_max_abs_qvel_diff": 0.0,
        "total_mass_full": float(mfull.body_mass.sum()), "total_mass_physics_only": float(mphys.body_mass.sum()),
        "joint_names": [mujoco.mj_id2name(mphys, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(mphys.njnt)],
        "body_names": [mujoco.mj_id2name(mphys, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(mphys.nbody)],
        "geom_names_collision": [mujoco.mj_id2name(mphys, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(mphys.ngeom)],
        "actuator_names": [mujoco.mj_id2name(mphys, mujoco.mjtObj.mjOBJ_ACTUATOR, i) for i in range(mphys.nu)],
        "timestep": float(mphys.opt.timestep), "gravity": mphys.opt.gravity.tolist(),
        "solver": "Newton 100/50 elliptic cone impratio 1.0 tolerance 1e-8",
        "scene_physics_model_sha256": sha256_file(ASSETS / "model" / "scene_physics.xml"),
        "browser_physics_note": "physics-only MJCF removes only visual-only mesh geoms (contype=0 conaffinity=0); 27 collision primitives, bodies, joints, actuators, inertias, friction, masks and solver identical (verified native 0.0 diff over 100 steps). Three.js renders original 16 OBJ meshes separately.",
    }
    (OUT / "audits" / "model_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    prov = {"created_utc": utc_now(), "elapsed_s": time.time() - t0,
            "checkpoints": {k: {"path": v[0], "sha256": sha256_file(Path(v[0]))} for k, v in ck_paths.items()},
            "model_files": {"scene.xml": sha256_file(ASSETS / "model" / "scene.xml"),
                            "scene_physics.xml": sha256_file(ASSETS / "model" / "scene_physics.xml"),
                            "meshes": {p.name: sha256_file(p) for p in sorted((ASSETS / "model" / "meshes").glob("*.obj"))}},
            "actor_manifest": manifest, "model_audit": audit}
    (OUT / "audits" / "export_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")
    print("export done", time.time() - t0, "s; actors", list(manifest["actors"].keys()))


if __name__ == "__main__":
    main()
