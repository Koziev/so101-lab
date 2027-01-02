"""Stage B CPU actor / state / Scheduler parity tests against archived R1.5 data."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from ..paths import V17_ROOT
from ..util import read_json, sha256_file, utc_now, write_json
from .runtime import build_adapters_cpu, verify_actor_hashes

R15 = V17_ROOT / "output" / "V17_SWITCH_R01_5"
OUT = V17_ROOT / "output" / "V17-SIM2SIM-C01"
MAIN = ["back_171003", "side_right_171022", "side_left_171011"]


def _t(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype)


def _quat_to_mat_np(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def state_from_trace(z, idx: int) -> dict:
    idx = int(idx)
    quat = z["quat"][idx]
    R = _quat_to_mat_np(quat)
    if "projected_gravity_b" in z.files:
        pg = z["projected_gravity_b"][idx]
    else:
        pg = R.T @ np.array([0.0, 0.0, -1.0])
    lin_b = R.T @ np.asarray(z["lin_vel_w"][idx], dtype=np.float64)
    return {
        "root_pos_w": _t(z["pos_local"][idx]).reshape(1, 3),
        "root_quat_w": _t(quat).reshape(1, 4),
        "root_lin_vel_w": _t(z["lin_vel_w"][idx]).reshape(1, 3),
        "root_lin_vel_b": _t(lin_b).reshape(1, 3),
        "root_ang_vel_b": _t(z["ang_vel_b"][idx]).reshape(1, 3),
        "root_ang_vel_w": _t(z["ang_vel_w"][idx]).reshape(1, 3),
        "projected_gravity_b": _t(pg).reshape(1, 3),
        "joint_pos": _t(z["q"][idx]).reshape(1, 12),
        "joint_vel": _t(z["dq"][idx]).reshape(1, 12),
        "foot_pos_w": _t(z["foot_pos_w"][idx]).reshape(1, 4, 3),
        "foot_contact": _t(z["foot_contact"][idx], torch.bool).reshape(1, 4),
        "foot_surface_clearance": _t(z["foot_clearance"][idx]).reshape(1, 4),
        "com_xy_local": _t(z["com_xy"][idx]).reshape(1, 2),
        "com_xy_local_m": _t(z["com_xy"][idx]).reshape(1, 2),
        "quat": _t(quat).reshape(1, 4),
        "ang_vel_w": _t(z["ang_vel_w"][idx]).reshape(1, 3),
        "lin_vel_w": _t(z["lin_vel_w"][idx]).reshape(1, 3),
        "applied_target": _t(z["applied_target"][idx]).reshape(1, 12),
        "requested_target": _t(z["requested_target"][idx]).reshape(1, 12),
        "actor_action": _t(z["actor_action"][idx]).reshape(1, 12),
    }


def walk_actor_parity() -> dict:
    from v15skills.adapters import WalkDPVCAdapter
    from v15skills.obs import walk_dpvc_observation
    from ..constants import DEFAULT_JOINT_POS
    ad = WalkDPVCAdapter(str(V17_ROOT.parent / "autorobot_v14/output/exp002/seed134/checkpoints/model_800.pt"), device="cpu")
    results = []
    for cid in MAIN:
        trace_path = R15 / "traces" / f"main_{cid}_0p675_trace.npz"
        walk_path = R15 / "traces" / f"main_{cid}_0p675_walk_r15.npz"
        z = np.load(trace_path, allow_pickle=True)
        w = np.load(walk_path, allow_pickle=True)
        n = len(w["tick_pre"])
        # archived observation -> actor -> raw action/target parity (vectorized)
        obs = torch.as_tensor(w["obs"], dtype=torch.float32)
        with torch.no_grad():
            raw = ad.actor(obs).numpy()
        target = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[None, :] + 0.25 * raw
        d_raw = float(np.max(np.abs(raw - w["action_raw"])))
        d_tgt = float(np.max(np.abs(target - w["target"])))
        # reconstruct obs from archived measured state + recorded delivered twist + prev action
        rec_max = 0.0
        sample_n = min(n, 600)
        idxs = np.linspace(0, n - 1, sample_n).astype(int)
        dflt = torch.as_tensor(DEFAULT_JOINT_POS, dtype=torch.float32).reshape(1, 12)
        for i in idxs:
            tp = int(w["tick_pre"][i])
            st = state_from_trace(z, tp)
            deliv = torch.as_tensor(w["delivered_twist"][i], dtype=torch.float32).reshape(1, 3)
            prev = torch.as_tensor(w["prev_action"][i], dtype=torch.float32).reshape(1, 12)
            obs_r = walk_dpvc_observation(
                st["root_lin_vel_b"], st["root_ang_vel_b"], st["projected_gravity_b"],
                deliv[:, 0], deliv[:, 1], deliv[:, 2], st["joint_pos"], st["joint_vel"], prev)
            rec_max = max(rec_max, float((obs_r - torch.as_tensor(w["obs"][i])).abs().max()))
        results.append({
            "case_id": cid, "n_ticks": int(n),
            "max_abs_raw_actor_vs_archived_action": d_raw,
            "max_abs_target_vs_archived_target": d_tgt,
            "max_abs_reconstructed_obs_vs_archived_obs": float(rec_max),
            "n_reconstructed": int(sample_n),
            "pass": bool(d_raw <= 1e-5 and d_tgt <= 1e-5 and rec_max <= 1e-5),
        })
    return {"schema": "autorobot_v17.sim2sim.parity.walk.v1", "utc": utc_now(),
            "actor": "WALK_DPVC", "obs_dim": 49, "action_dim": 12,
            "tolerance_max_abs": 1e-5, "rows": results,
            "all_pass": all(r["pass"] for r in results)}


def keep_pose_parity() -> dict:
    from v15skills.obs import dppc_state_features
    from v15skills.constants import DEFAULT_JOINT_POS
    from v15skills_dppc_c03.action_codec import raw_to_target, target_to_raw, slew_limit
    from v15skills_dppc_c03 import constants as C
    from ..r15.adapter_r15 import build_candidate_keep_adapter_r15
    ad = build_candidate_keep_adapter_r15(device="cpu")
    results = []
    for cid in MAIN:
        trace_path = R15 / "traces" / f"main_{cid}_0p675_trace.npz"
        kp_path = R15 / "traces" / f"main_{cid}_0p675_keep_pose_r15.npz"
        z = np.load(trace_path, allow_pickle=True)
        k = np.load(kp_path, allow_pickle=True)
        n = len(k["infer_index"])
        obs = torch.as_tensor(k["obs"], dtype=torch.float32)
        with torch.no_grad():
            raw_ref = ad.ad.actor(obs).numpy()
        qreq_ref = np.asarray(DEFAULT_JOINT_POS, dtype=np.float32)[None, :] + 0.25 * raw_ref
        d_raw = float(np.max(np.abs(raw_ref - k["raw_action"])))
        d_qreq = float(np.max(np.abs(qreq_ref - k["q_request"])))
        # limiter sequence check using archived q_request and actual previous q_applied
        entries = json.loads((R15 / "traces" / f"main_{cid}_0p675_keep_pose_r15_entries.json").read_text())["entries"]
        start_ticks = [e.get("session_tick_pre") for e in entries if e.get("accepted")]
        lim_max = 0.0
        prev_ch_max = 0.0
        prev_q = None
        prev_tick = None
        for i in range(n):
            tp = k["session_tick_pre"][i]
            if prev_tick is None or int(tp) in [int(x) for x in start_ticks] or int(tp) - int(prev_tick) > 1:
                # adapter activation: physical previous applied target at tick_pre
                prior = z["applied_target"][int(tp)]
                prev_q = torch.as_tensor(prior, dtype=torch.float32).reshape(1, 12)
            q_req = torch.as_tensor(k["q_request"][i], dtype=torch.float32).reshape(1, 12)
            q_app_pred = slew_limit(prev_q, q_req, C.LIMITER_VLIM_RADPS, C.CONTROL_DT)
            lim_max = max(lim_max, float((q_app_pred[0] - torch.as_tensor(k["q_applied"][i])).abs().max()))
            ch_pred = target_to_raw(torch.as_tensor(k["q_applied"][i], dtype=torch.float32).reshape(1, 12))
            prev_ch_max = max(prev_ch_max, float((ch_pred[0] - torch.as_tensor(k["prev_channel"][i])).abs().max()))
            prev_q = torch.as_tensor(k["q_applied"][i], dtype=torch.float32).reshape(1, 12)
            prev_tick = tp
        # reconstruct observation from archived measured state at sampled rows
        rec_max = 0.0
        sample_n = min(n, 120)
        for i in np.linspace(0, n - 1, sample_n).astype(int):
            tp = int(k["session_tick_pre"][i])
            st = state_from_trace(z, tp)
            if i == 0 or (int(tp) in [int(x) for x in start_ticks]):
                prior = z["applied_target"][tp]
                prev_ch = target_to_raw(torch.as_tensor(prior, dtype=torch.float32).reshape(1, 12))
            else:
                prev_ch = torch.as_tensor(k["prev_channel"][i - 1], dtype=torch.float32).reshape(1, 12)
            hf = float(z["cmd_hf"][min(tp + 1, z["cmd_hf"].shape[0] - 1)])
            hr = float(z["cmd_hr"][min(tp + 1, z["cmd_hf"].shape[0] - 1)])
            feats = dppc_state_features(
                st["root_pos_w"], st["root_quat_w"], st["root_lin_vel_w"], st["root_ang_vel_b"],
                st["joint_pos"], st["joint_vel"], prev_ch,
                torch.zeros((1, 3), dtype=torch.float32), torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32),
                torch.tensor([float(k["heading_yaw"][i])], dtype=torch.float32),
                torch.tensor([hf], dtype=torch.float32), torch.tensor([hr], dtype=torch.float32),
                torch.as_tensor(k["anchor_xy"][i], dtype=torch.float32).reshape(1, 2),
                st["foot_pos_w"], st["foot_contact"])
            obs_r = feats["obs"].reshape(-1)
            rec_max = max(rec_max, float((obs_r - torch.as_tensor(k["obs"][i])).abs().max()))
        results.append({
            "case_id": cid, "n_ticks": int(n),
            "max_abs_raw_actor_vs_archived_action": d_raw,
            "max_abs_q_request_vs_archived": d_qreq,
            "max_abs_limiter_vs_archived_q_applied": float(lim_max),
            "max_abs_prev_channel_vs_archived": float(prev_ch_max),
            "max_abs_reconstructed_obs_vs_archived_obs": float(rec_max),
            "n_reconstructed": int(sample_n),
            "pass": bool(d_raw <= 1e-5 and d_qreq <= 1e-5 and lim_max <= 1e-5
                         and prev_ch_max <= 1e-5 and rec_max <= 1e-5),
        })
    return {"schema": "autorobot_v17.sim2sim.parity.keep_pose.v1", "utc": utc_now(),
            "actor": "KEEP_POSE", "checkpoint": "C03 exp008 seed193 model_800 arm B",
            "obs_dim": 62, "action_dim": 12, "tolerance_max_abs": 1e-5,
            "rows": results, "all_pass": all(r["pass"] for r in results)}


def _recover_stabilize_parity_case(cid: str) -> dict:
    from ..adapters import RecoveryAdapter, StabilizeAdapter
    z = np.load(R15 / "traces" / f"main_{cid}_0p675_trace.npz", allow_pickle=True)
    sk = z["skill_code"]
    rec_idx = np.where(sk == 1)[0]
    stab_idx = np.where(sk == 2)[0]
    rec_end = int(rec_idx[-1])  # row 0 initial, recover rows 1..rec_end
    stab_end = int(stab_idx[-1])
    pose = "back" if cid.startswith("back") else ("side_right" if cid.startswith("side_right") else "side_left")
    rec = RecoveryAdapter(pose, device="cpu")
    s0 = state_from_trace(z, 0)
    rec.enter(s0, None)
    rec_actions = []
    rec_req = []
    rec_app = []
    for t in range(1, rec_end + 1):
        st_prev = state_from_trace(z, t - 1)
        tgt = rec.infer(st_prev)
        la = rec.last_action
        rec_actions.append(float((la["normalized_action"][0] - torch.as_tensor(z["actor_action"][t])).abs().max()))
        rec_req.append(float((la["requested_target"][0] - torch.as_tensor(z["requested_target"][t])).abs().max()))
        rec_app.append(float((tgt[0] - torch.as_tensor(z["applied_target"][t])).abs().max()))
        rec.observe_post_physics(state_from_trace(z, t), torch.as_tensor(z["applied_target"][t]).reshape(1, 12))
    st_sw = state_from_trace(z, rec_end)
    stab = StabilizeAdapter(device="cpu")
    cmd = {"history_frames": rec.hist[0].detach().cpu().numpy().astype(np.float64),
           "prev_applied_target_rad": z["applied_target"][rec_end].astype(np.float64),
           "com_anchor_xy_local_m": z["com_xy"][rec_end].astype(np.float64)}
    stab.enter(st_sw, cmd, {"from": "RECOVER"})
    stab_actions = []; stab_req = []; stab_app = []
    for t in range(rec_end + 1, stab_end + 1):
        st_prev = state_from_trace(z, t - 1)
        tgt = stab.infer(st_prev)
        li = stab.last_info or {}
        stab_actions.append(float(np.max(np.abs(np.asarray(li.get("normalized_action", [0] * 12), dtype=np.float32) - z["actor_action"][t]))))
        stab_req.append(float(np.max(np.abs(np.asarray(li.get("requested_target_rad", [0] * 12), dtype=np.float32) - z["requested_target"][t]))))
        stab_app.append(float((tgt[0] - torch.as_tensor(z["applied_target"][t])).abs().max()))
        stab.observe_post_physics(state_from_trace(z, t), torch.as_tensor(z["applied_target"][t]).reshape(1, 12),
                                  torch.as_tensor(z["com_xy"][t]).reshape(1, 2))
    out = {
        "case_id": cid, "recover_class": pose,
        "rec_ticks": int(rec_end), "stab_ticks": int(stab_end - rec_end),
        "recover_max_abs_action": float(max(rec_actions) if rec_actions else 0.0),
        "recover_max_abs_requested": float(max(rec_req) if rec_req else 0.0),
        "recover_max_abs_applied": float(max(rec_app) if rec_app else 0.0),
        "stabilize_max_abs_action": float(max(stab_actions) if stab_actions else 0.0),
        "stabilize_max_abs_requested": float(max(stab_req) if stab_req else 0.0),
        "stabilize_max_abs_applied": float(max(stab_app) if stab_app else 0.0),
    }
    out["pass"] = bool(all(out[k] <= 1e-5 for k in (
        "recover_max_abs_action", "recover_max_abs_requested", "recover_max_abs_applied",
        "stabilize_max_abs_action", "stabilize_max_abs_requested", "stabilize_max_abs_applied")))
    return out


def recovery_stabilize_parity() -> dict:
    rows = []
    for cid in MAIN:
        z = np.load(R15 / "traces" / f"main_{cid}_0p675_trace.npz", allow_pickle=True)
        sk = z["skill_code"]
        if not ((sk == 1).any() and (sk == 2).any()):
            rows.append({"case_id": cid, "skipped": "no recover/stabilize ticks"})
            continue
        rows.append(_recover_stabilize_parity_case(cid))
    return {"schema": "autorobot_v17.sim2sim.parity.recover_stabilize.v1", "utc": utc_now(),
            "actors": ["RECOVER_BACK", "RECOVER_LEFT", "RECOVER_RIGHT", "RECOVERY_STABILIZE"],
            "tolerance_max_abs": 1e-5, "rows": rows,
            "all_pass": all(r.get("pass", False) for r in rows)}


def scheduler_parity() -> dict:
    from ..r15.protocol_r15 import load_base_protocol_verified, INPLACE_TURN_WZ_MAIN_RADPS
    from ..r12.scheduler_r12 import EpisodeRunnerR12
    from ..r15.scheduler_r15 import EpisodeRunnerR15
    from ..constants import DPPC_TARGETS, JOINT_POS_LIMITS, DEFAULT_JOINT_POS, ACTION_SCALE_RAD
    from ..metrics import twist_for_pivot, HEAD_X_M, REAR_PIVOT_M, wrap_angle
    from ..r12.logic_r12 import RetryBudget, FallDetectorR12, WaitObserverR12, resume_decision
    prot = load_base_protocol_verified()
    # 1) command sequence all ten WALK segments incl +-0.675 turns
    class DummySession:
        tick = 0
        device = torch.device("cpu")
    # static method binding: construct minimal object with needed attrs
    r = object.__new__(EpisodeRunnerR15)
    r.inplace_turn_wz_radps = INPLACE_TURN_WZ_MAIN_RADPS
    speeds = prot["walk"]["command_speeds"]
    cmds = []
    for seg in prot["walk"]["segments"]:
        tw = EpisodeRunnerR15._seg_target_twist(r, seg, speeds)
        cmds.append({"id": seg["id"], "kind": seg["kind"], "command": [float(x) for x in tw]})
    exp = {
        "walk_forward": [0.35, 0.0, 0.0], "circle_cw": [0.45, 0.0, -0.3],
        "circle_ccw": [0.45, 0.0, 0.3], "walk_backward": [-0.25, 0.0, 0.0],
        "strafe_right": [0.0, -0.3, 0.0], "strafe_left": [0.0, 0.3, 0.0],
        "turn_cw": [0.0, 0.0, -0.675], "turn_ccw": [0.0, 0.0, 0.675],
        "pivot_front_cw": [0.0, -(-0.4) * HEAD_X_M, -0.4],
        "pivot_rear_ccw": [0.0, -(0.4) * REAR_PIVOT_M, 0.4],
    }
    cmd_ok = True
    for c in cmds:
        e = exp[c["id"]]
        if max(abs(a - b) for a, b in zip(c["command"], e)) > 1e-12:
            cmd_ok = False
        c["matches_expected"] = bool(max(abs(a - b) for a, b in zip(c["command"], e)) <= 1e-12)
    # control 0.45 rate command
    r.inplace_turn_wz_radps = 0.45
    ctrl_cmds = {s["id"]: [float(x) for x in EpisodeRunnerR15._seg_target_twist(r, s, speeds)]
                 for s in prot["walk"]["segments"] if s["id"] in ("turn_cw", "turn_ccw")}
    # archived trace command values include exact turn/pivot values and old-rate control
    z = np.load(R15 / "traces" / "main_back_171003_0p675_trace.npz", allow_pickle=True)
    zc = np.load(R15 / "traces" / "control_back_171003_0p45_trace.npz", allow_pickle=True)
    cmd_trace_ok = bool((np.abs(z["cmd_wz"] - 0.675) < 1e-5).any() and (np.abs(z["cmd_wz"] + 0.675) < 1e-5).any())
    cmd_ctrl_ok = bool((np.abs(zc["cmd_wz"] - 0.45) < 1e-5).any() and (np.abs(zc["cmd_wz"] + 0.45) < 1e-5).any()
                       and not (np.abs(zc["cmd_wz"]) > 0.46).any())
    # 2) old-rate failure trace events: 11b CCW and front pivot timeouts
    import csv
    rows = list(csv.DictReader(open(R15 / "events" / "control_back_171003_0p45_events.csv")))
    to_kinds = [(x["kind"], x["segment"], int(x["tick"])) for x in rows if x["kind"] == "walk_segment_timeout"]
    old_fail_ok = bool(any(k == "walk_segment_timeout" and s == "11b_inplace_360_ccw" for k, s, t in to_kinds)
                       and any(k == "walk_segment_timeout" and s == "12a_front_point_pivot_cw90" for k, s, t in to_kinds))
    # 3) start classifier on archived initial states
    cls_rows = []
    from .session import NativeSimSession
    sess = NativeSimSession()
    for cid in MAIN:
        case = next(c for c in prot["initial_states"]["B_cases"] if c["case_id"] == cid)
        ref = json.loads((R15 / "initial_states" / f"main_{cid}_0p675_initial.json").read_text())
        st = sess.reset_fallen_request(case)
        c = st["start_classification"]
        cls_rows.append({"case_id": cid, "actual_class": c["actual_class"],
                         "ref_actual_class": ref["actual_class"],
                         "valid_start": bool(c["valid_start"]), "ref_valid_start": bool(ref.get("start_valid", ref.get("valid_start"))),
                         "tilt_diff_deg": abs(float(c["tilt_deg"]) - float(ref["classification"]["tilt_deg"])),
                         "pass": bool(c["actual_class"] == ref["actual_class"] and c["valid_start"] == bool(ref.get("start_valid", ref.get("valid_start"))))})
    # 4) pure timeout/retry/fall/wrap logic sanity
    rb = RetryBudget(1, 2)
    entries = [rb.record_entry() for _ in range(4)]
    retry_ok = bool(entries == [1, 2, 3, -1] and rb.max_total == 3 and rb.remaining_total() == 0)
    fd = FallDetectorR12()
    o1 = fd.observe(1, 70.0, 0.20, 0, 0.1, 0.0, 0.0, False, "WALK")
    o2 = fd.observe(2, 70.0, 0.20, 0, 0.1, 0.0, 0.0, False, "WALK")
    fall_ok = bool(o1["candidate"] and not o1["triggered"] and o2["triggered"])
    wo = WaitObserverR12(max_wait_ticks=3)
    wout = [wo.observe(90.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, True)["status"] for _ in range(3)]
    wait_ok = bool(wout[-1] == "timeout")
    yaw_ok = bool(abs(wrap_angle(3 * math.pi) - math.pi) < 1e-9 or abs(abs(wrap_angle(3 * math.pi)) - math.pi) < 1e-9)
    # runtime protocol constants/timeouts
    timeouts = {
        "recovery_timeout_s": prot["reactive_scheduler"]["retry_budget"]["recovery_timeout_s"],
        "stabilization_timeout_s": prot["reactive_scheduler"]["retry_budget"]["stabilization_timeout_s"],
        "stand_timeout_s": prot["reactive_scheduler"]["retry_budget"]["stand_timeout_s"],
        "max_retriggered": prot["reactive_scheduler"]["retry_budget"]["max_retriggered_recovery_cycles"],
        "p4_dwell_ticks": prot["pose_to_walk_main"]["effective_values"]["dwell_ticks"],
        "turn_wz_main": INPLACE_TURN_WZ_MAIN_RADPS,
    }
    out = {
        "schema": "autorobot_v17.sim2sim.scheduler_parity.v1", "utc": utc_now(),
        "scheduler_class": "autorobot_v17.r15.scheduler_r15.EpisodeRunnerR15",
        "scheduler_reused_verbatim": True,
        "scheduler_source_sha256": sha256_file(V17_ROOT / "autorobot_v17/r15/scheduler_r15.py"),
        "base_scheduler_sha256": sha256_file(V17_ROOT / "autorobot_v17/r12/scheduler_r12.py"),
        "walk_commands": cmds, "walk_commands_match": cmd_ok,
        "control_045_turn_commands": ctrl_cmds,
        "archived_main_trace_contains_0p675": cmd_trace_ok,
        "archived_control_trace_contains_only_0p45_turns": cmd_ctrl_ok,
        "old_rate_failure_timeouts": to_kinds, "old_rate_failure_trace_ok": old_fail_ok,
        "start_classifier": cls_rows,
        "retry_budget_ok": retry_ok, "fall_debounce_ok": fall_ok,
        "wait_timeout_ok": wait_ok, "yaw_wrap_ok": yaw_ok,
        "protocol_timeouts": timeouts,
        "all_pass": bool(cmd_ok and cmd_trace_ok and cmd_ctrl_ok and old_fail_ok and retry_ok
                         and fall_ok and wait_ok and yaw_ok and all(x["pass"] for x in cls_rows)),
    }
    return out


def run_stage_b() -> dict:
    out_dir = OUT / "actor_parity"; out_dir.mkdir(parents=True, exist_ok=True)
    sched_dir = OUT / "scheduler_parity"; sched_dir.mkdir(parents=True, exist_ok=True)
    hashes = verify_actor_hashes()
    res = {
        "schema": "autorobot_v17.sim2sim.stage_b.v1", "utc": utc_now(),
        "source_actor_hashes": hashes,
        "all_source_actor_hashes_ok": all(v["ok"] for v in hashes.values()),
        "walk": walk_actor_parity(),
        "keep_pose": keep_pose_parity(),
        "recover_stabilize": recovery_stabilize_parity(),
        "scheduler": scheduler_parity(),
    }
    write_json(out_dir / "walk.json", res["walk"])
    write_json(out_dir / "keep_pose.json", res["keep_pose"])
    write_json(out_dir / "recover_stabilize.json", res["recover_stabilize"])
    write_json(sched_dir / "scheduler.json", res["scheduler"])
    res["all_pass"] = bool(res["all_source_actor_hashes_ok"] and res["walk"]["all_pass"]
                           and res["keep_pose"]["all_pass"] and res["recover_stabilize"]["all_pass"]
                           and res["scheduler"]["all_pass"])
    write_json(OUT / "audits" / "stage_b.json", res)
    return res
