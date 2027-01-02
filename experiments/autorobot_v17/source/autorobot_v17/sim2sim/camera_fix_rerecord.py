"""Camera-only correction for V17-SIM2SIM-C01: test frames, preview and re-recorded primary videos.

Original artifacts are read-only; all new outputs go under output/V17-SIM2SIM-C01/videos_camera_fixed/.
Policies, Scheduler, physics, actuator settings, initial states and success criteria are untouched.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import autorobot_v17.sim2sim as _bootstrap
from . import V17_ROOT
from ..paths import add_source_paths
add_source_paths()
from ..util import read_json, sha256_file, utc_now, write_json
from ..constants import REGISTRY
from ..r15.protocol_r15 import (
    load_base_protocol_verified, get_r12_b_case, INPLACE_TURN_WZ_MAIN_RADPS,
    BASE_PROTOCOL_R12_SHA,
)
from ..r15.scheduler_r15 import EpisodeRunnerR15, TelemetryWrapperR15
from ..r15.adapter_r15 import build_candidate_keep_adapter_r15
from .session import NativeSimSession, SCENE_PATH
from .runtime import build_adapters_cpu, adapter_device_report
from .video import NativeCameraTracker, NativeVideoCapture, free_camera_params_for_eye_target

OUT = V17_ROOT / "output" / "V17-SIM2SIM-C01"
FIX = OUT / "videos_camera_fixed"
BASELINE = V17_ROOT / ".cache" / "sim2sim" / "camera_fix_baseline.json"
MAIN_ORDER = ["back_171003", "side_right_171022", "side_left_171011"]
VIDEO_NAMES = {
    "back_171003": "back_recovery_full_sequence.mp4",
    "side_right_171022": "side_right_171022_full_sequence.mp4",
    "side_left_171011": "side_left_171011_full_sequence.mp4",
}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if torch.is_tensor(o):
        return o.detach().cpu().tolist()
    if isinstance(o, (str, int, float, bool)) or o is None:
        return o
    try:
        return float(o)
    except Exception:
        return str(o)


def _ffprobe(path: Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0",
                        "-show_entries", "stream=codec_name,width,height,r_frame_rate,nb_read_frames,pix_fmt",
                        "-show_entries", "format=duration,size,format_name", "-of", "json", str(path)],
                       capture_output=True, text=True)
    dec = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "null", "-"],
                         capture_output=True, text=True)
    info = json.loads(p.stdout) if p.returncode == 0 else {}
    st = (info.get("streams") or [{}])[0]
    fmt = info.get("format", {})
    nb = st.get("nb_read_frames", "-1")
    frames = int(nb) if str(nb).isdigit() else -1
    dur = float(fmt.get("duration", 0.0))
    checks = {
        "exists": path.is_file(), "decode_ok": dec.returncode == 0 and dec.stderr.strip() == "",
        "codec_h264": st.get("codec_name") == "h264",
        "resolution_1280x720": (int(st.get("width", 0)), int(st.get("height", 0))) == (1280, 720),
        "fps_30": st.get("r_frame_rate") == "30/1", "pix_fmt_yuv420p": st.get("pix_fmt") == "yuv420p",
        "frames_positive": frames > 0, "duration_matches_frames": abs(dur - frames / 30.0) < 0.15,
    }
    return {"ok": bool(all(checks.values())), "checks": checks, "sha256": sha256_file(path),
            "frames": frames, "duration_s": dur, "fps": st.get("r_frame_rate"),
            "resolution": [int(st.get("width", 0)), int(st.get("height", 0))],
            "codec": st.get("codec_name"), "pix_fmt": st.get("pix_fmt")}


def _set_and_check_camera(session, camera_cfg, quat, pos):
    tr = NativeCameraTracker(camera_cfg)
    yaw = tr.update(quat, pos)
    eye, target = tr.camera_pose(pos, yaw)
    params = free_camera_params_for_eye_target(eye, target)
    import mujoco
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = params["lookat"]
    cam.distance = params["distance"]
    cam.azimuth = params["azimuth_deg"]
    cam.elevation = params["elevation_deg"]
    session.renderer.update_scene(session.data, camera=cam)
    pos0 = np.asarray(session.renderer.scene.camera[0].pos, dtype=np.float64).reshape(3)
    pos1 = np.asarray(session.renderer.scene.camera[1].pos, dtype=np.float64).reshape(3)
    center = 0.5 * (pos0 + pos1)
    err = float(np.linalg.norm(center - eye))
    if err > 1e-4:
        raise RuntimeError(f"camera position mismatch {err}")
    if not (pos0[2] > 0.10 and pos1[2] > 0.10):
        raise RuntimeError(f"camera below ground: {pos0.tolist()} {pos1.tolist()}")
    return cam, {
        "tracking_yaw_rad": float(yaw), "eye": eye.tolist(), "target": target.tolist(),
        "azimuth_deg": float(params["azimuth_deg"]),
        "elevation_deg": float(params["elevation_deg"]),
        "distance_m": float(params["distance"]),
        "actual_stereo_pos_0": pos0.tolist(), "actual_stereo_pos_1": pos1.tolist(),
        "actual_center": center.tolist(), "min_stereo_z": float(min(pos0[2], pos1[2])),
        "position_error_m": err, "above_ground": bool(pos0[2] > 0.10 and pos1[2] > 0.10),
    }


def make_test_frames(preview: bool = True) -> dict:
    from PIL import Image, ImageDraw, ImageFont
    prot = load_base_protocol_verified()
    cfgs = prot["camera"]
    frames_dir = FIX / "test_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    imgs = []
    specs = [
        ("standing_yaw_0", "standing", 0.0),
        ("standing_yaw_p90", "standing", math.pi / 2),
        ("standing_yaw_180", "standing", math.pi),
        ("standing_yaw_m90", "standing", -math.pi / 2),
    ]
    for name, kind, yaw in specs:
        s = NativeSimSession(render=True)
        st = s.reset_standing(settle_ticks=40, friction=1.0, yaw=float(yaw))
        s.ensure_renderer()
        cam, info = _set_and_check_camera(s, cfgs, st["root_quat_w"][0].numpy(), st["root_pos_w"][0].numpy())
        arr = s.renderer.render()
        if arr.shape != (720, 1280, 3):
            raise RuntimeError(f"bad shape {arr.shape}")
        p = frames_dir / f"{name}.png"
        Image.fromarray(arr).save(p)
        rows.append({"name": name, "kind": kind, "image": str(p), "sha256": sha256_file(p),
                     "shape": list(arr.shape), "mean_luminance": float(arr.mean()),
                     "fraction_nonzero": float((arr.max(axis=-1) > 5).mean()),
                     **info})
        imgs.append((name, arr))
    # fallen recovery-oriented start states (back and side-right)
    for cid in ("back_171003", "side_right_171022"):
        s = NativeSimSession(render=True)
        st = s.reset_fallen_request(get_r12_b_case(cid))
        s.ensure_renderer()
        cam, info = _set_and_check_camera(s, cfgs, st["root_quat_w"][0].numpy(), st["root_pos_w"][0].numpy())
        arr = s.renderer.render()
        p = frames_dir / f"fallen_{cid}.png"
        Image.fromarray(arr).save(p)
        rows.append({"name": f"fallen_{cid}", "kind": "fallen_initial", "case_id": cid,
                     "image": str(p), "sha256": sha256_file(p), "shape": list(arr.shape),
                     "mean_luminance": float(arr.mean()),
                     "fraction_nonzero": float((arr.max(axis=-1) > 5).mean()), **info})
        imgs.append((f"fallen_{cid}", arr))
    # contact sheet of the four standing orientations (labelled)
    h, w = 720, 1280
    tw, th = 640, 360
    sheet = Image.new("RGB", (tw * 2, th * 2), (20, 20, 20))
    for i, (name, arr) in enumerate(imgs[:4]):
        im = Image.fromarray(arr).resize((tw, th))
        dr = ImageDraw.Draw(im)
        dr.rectangle((4, 4, 220, 28), fill=(0, 0, 0))
        dr.text((8, 8), name, fill=(255, 255, 255))
        sheet.paste(im, ((i % 2) * tw, (i // 2) * th))
    sheet_path = frames_dir / "standing_orientations_contact_sheet.png"
    sheet.save(sheet_path)
    preview_info = None
    if preview:
        s = NativeSimSession(render=True)
        st = s.reset_standing(settle_ticks=40, friction=1.0, yaw=0.0)
        s.ensure_renderer()
        vp = FIX / "preview_2s_standing.mp4"
        meta = {"campaign": "V17-SIM2SIM-C01-camera-fix", "case_id": "camera_preview_standing",
                "pose": "upright", "seed": None,
                "overlay_extra": "camera-fix preview | rear-quarter world-up tracking camera (software llvmpipe)"}
        vc = NativeVideoCapture(s, cfgs, vp, meta)
        vc.capture_tick(s, st, "KEEP_POSE", "camera_preview_standing", 0.0, "PREVIEW")
        target = st["applied_target"].clone()
        for i in range(1, 101):
            st = s.step(target)
            vc.capture_tick(s, st, "KEEP_POSE", "camera_preview_standing", i * 0.02, "PREVIEW")
        ver = vc.finish()
        preview_info = {"file": str(vp), "sha256": sha256_file(vp),
                        "verification": {k: v for k, v in ver.items() if k not in ("frame_ticks", "frame_timestamps")},
                        "frames": int(vc.frames_saved), "fps": int(vc.FPS),
                        "duration_s": vc.frames_saved / float(vc.FPS),
                        "sim_duration_s": 2.0,
                        "camera_min_z": vc.camera_min_z, "camera_max_z": vc.camera_max_z,
                        "camera_all_above_ground": bool(vc.camera_all_above_ground),
                        "camera_max_position_error_m": vc.camera_max_position_error_m,
                        "camera_rows": _jsonable(vc.camera_audit_rows[:3])}
        write_json(FIX / "preview_2s_standing.json", preview_info)
    out = {"schema": "autorobot_v17.sim2sim.camera_fix.test_frames.v1", "utc": utc_now(),
           "camera_convention_verified": {
               "mujoco_negative_elevation_above_lookat": True,
               "azimuth_convention": "camera_pos = lookat + dist * (-cos(el)cos(az), -cos(el)sin(az), -sin(el)); az=atan2(-vy,-vx) for desired eye-target vector v",
               "vertical_offset_world_z_up": True,
               "camera_pose_vertical": "eye = root - 2.5*heading_horizontal + 1.4*left_horizontal + 1.2*[0,0,1]; target = root + 0.10*heading_horizontal + 0.15*[0,0,1]"},
           "frames": rows, "contact_sheet": str(sheet_path),
           "contact_sheet_sha256": sha256_file(sheet_path),
           "all_above_ground": all(r["above_ground"] for r in rows),
           "max_position_error_m": max(r["position_error_m"] for r in rows),
           "min_actual_stereo_z": min(r["min_stereo_z"] for r in rows),
           "preview": preview_info}
    write_json(FIX / "test_frames.json", out)
    return out


def _compare_traces(old_path: Path, new_arrays: dict) -> dict:
    old = np.load(old_path, allow_pickle=True)
    common = sorted(set(old.files) & set(new_arrays.keys()))
    max_diffs = {}
    exact = True
    for k in common:
        a = old[k]; b = np.asarray(new_arrays[k])
        if a.shape != b.shape:
            max_diffs[k] = {"shape_mismatch": [list(a.shape), list(b.shape)]}
            exact = False; continue
        if a.dtype.kind in "fc":
            af = a.astype(np.float64); bf = b.astype(np.float64)
            both_nan = np.isnan(af) & np.isnan(bf)
            eq = (af == bf) | both_nan
            if not bool(np.all(eq)):
                d = float(np.nanmax(np.where(both_nan, 0.0, np.abs(af - bf))))
                max_diffs[k] = d
                exact = False
            else:
                max_diffs[k] = 0.0
        elif a.dtype.kind in "iub":
            neq = bool(np.any(a != b))
            max_diffs[k] = 0 if not neq else 1
            if neq:
                exact = False
        else:
            neq = bool(np.any(a.astype(str) != b.astype(str)))
            max_diffs[k] = 0 if not neq else 1
            if neq:
                exact = False
    return {"old_file": str(old_path), "old_sha256": sha256_file(old_path),
            "common_fields": common, "missing_in_new": sorted(set(old.files) - set(new_arrays.keys())),
            "max_abs_diffs": max_diffs,
            "max_abs_diff_overall": max([v for v in max_diffs.values() if isinstance(v, (int, float))], default=0.0),
            "exact_equal": bool(exact)}


def _camera_summary(rows: list[dict]) -> dict:
    by_skill = {}
    for r in rows:
        sk = r.get("skill", "")
        b = by_skill.setdefault(sk, {"frames": 0, "min_z": None, "max_z": None, "all_above_ground": True,
                                     "max_position_error_m": 0.0, "min_elevation_deg": None, "max_elevation_deg": None})
        b["frames"] += 1
        z = float(r["actual_camera_z"])
        b["min_z"] = z if b["min_z"] is None else min(b["min_z"], z)
        b["max_z"] = z if b["max_z"] is None else max(b["max_z"], z)
        b["all_above_ground"] = bool(b["all_above_ground"] and r.get("above_ground", False))
        b["max_position_error_m"] = max(b["max_position_error_m"], float(r.get("position_error_m", 0.0)))
        el = float(r["elevation_deg"])
        b["min_elevation_deg"] = el if b["min_elevation_deg"] is None else min(b["min_elevation_deg"], el)
        b["max_elevation_deg"] = el if b["max_elevation_deg"] is None else max(b["max_elevation_deg"], el)
    return {
        "frames": len(rows),
        "min_actual_camera_z": min((float(r["actual_camera_z"]) for r in rows), default=None),
        "max_actual_camera_z": max((float(r["actual_camera_z"]) for r in rows), default=None),
        "all_above_ground": bool(rows and all(r.get("above_ground") for r in rows)),
        "max_position_error_m": max((float(r.get("position_error_m", 0.0)) for r in rows), default=0.0),
        "min_elevation_deg": min((float(r["elevation_deg"]) for r in rows), default=None),
        "max_elevation_deg": max((float(r["elevation_deg"]) for r in rows), default=None),
        "by_skill": by_skill,
    }


def rerecord_case(cid: str) -> dict:
    prot = load_base_protocol_verified()
    case = copy.deepcopy(get_r12_b_case(cid))
    tag = f"camera_fixed_{cid}_0p675"
    run_dir = FIX / "runs"; run_dir.mkdir(parents=True, exist_ok=True)
    tr_dir = FIX / "traces"; tr_dir.mkdir(parents=True, exist_ok=True)
    cam_dir = FIX / "camera_tracks"; cam_dir.mkdir(parents=True, exist_ok=True)
    video_path = FIX / VIDEO_NAMES[cid]
    t0 = time.time()
    session = NativeSimSession(render=True)
    tele = TelemetryWrapperR15(session).install()
    ads = build_adapters_cpu(logging=True)
    cand = ads["cand"]; cand.session = session
    logw = ads["logw"]; logw.session = session
    vmeta = {
        "campaign": "V17-SIM2SIM-C01-camera-fix", "case_id": case["case_id"],
        "pose": case.get("pose"), "seed": case.get("request_seed", case.get("seed")),
        "scenario": "B_learned", "protocol_sha256": BASE_PROTOCOL_R12_SHA,
        "overlay_extra": f"V17-SIM2SIM-C01 camera-fixed re-record | exp008 C03-B + inplace_turn_wz={INPLACE_TURN_WZ_MAIN_RADPS:.3f} rad/s | world-up rear-quarter camera",
    }
    vc = NativeVideoCapture(session, prot["camera"], video_path, vmeta)
    try:
        runner = EpisodeRunnerR15(session, prot, ads, render=True, video_capture=vc,
                                  inplace_turn_wz_radps=INPLACE_TURN_WZ_MAIN_RADPS)
        tele.holder["runner"] = runner
        opts = {"scenario": "B_learned", "walk_mode": "full",
                "continue_walk_after_accuracy_failure": True}
        res = runner.run_scenario(case, opts)
        ver = vc.finish()
        trace = res.pop("trace_arrays", None)
        tr_path = tr_dir / f"{tag}_trace.npz"
        if trace is not None:
            np.savez_compressed(tr_path, **trace)
        cam_rows = _jsonable(vc.camera_audit_rows)
        write_json(cam_dir / f"{tag}_camera_track.json", cam_rows)
        cam_summary = _camera_summary(vc.camera_audit_rows)
        vid_info = {
            "file": str(video_path), "sha256": sha256_file(video_path),
            "verification": {k: v for k, v in ver.items() if k not in ("frame_ticks", "frame_timestamps")},
            "frames": int(vc.frames_saved), "fps": int(vc.FPS),
            "resolution": [int(vc.W), int(vc.H)],
            "duration_s": vc.frames_saved / float(vc.FPS),
            "sim_duration_s": res.get("sim_duration_s"),
            "duration_sim_diff_s": (vc.frames_saved / float(vc.FPS)) - float(res.get("sim_duration_s", 0.0)),
            "episode_status": "COMPLETE" if res.get("success") else f"FAILED/PARTIAL: {res.get('end_reason')}",
            "success": bool(res.get("success")), "outcome_final": res.get("outcome_final"),
            "end_reason": res.get("end_reason"), "failure_cause": res.get("failure_cause"),
            "camera_summary": cam_summary,
            "renderer": "Mesa llvmpipe software CPU",
            "camera_tracking": "causal rear-quarter heading window 50 ticks; world-up vertical offsets; corrected MuJoCo free-camera azimuth/elevation",
            "uncut": True,
        }
        res["camera_fix_meta"] = {
            "schema": "autorobot_v17.sim2sim.camera_fix.case_meta.v1", "utc": utc_now(),
            "tag": tag, "case_id": cid, "fixture_exact": True,
            "base_protocol_sha256": BASE_PROTOCOL_R12_SHA,
            "video": vid_info,
            "camera_summary": cam_summary,
            "trace_file": str(tr_path), "trace_sha256": sha256_file(tr_path) if tr_path.is_file() else None,
            "actor_devices": adapter_device_report(ads),
            "keep_pose_adapter_manifest": cand.manifest(),
            "walk_adapter_manifest": logw.manifest(),
            "scene_sha256": sha256_file(SCENE_PATH),
            "wall_s": time.time() - t0,
        }
        res_path = run_dir / f"{tag}.json"
        write_json(res_path, _jsonable(res))
        prov = {
            "schema": "autorobot_v17.sim2sim.camera_fix.video_provenance.v1", "utc": utc_now(),
            "campaign": "V17-SIM2SIM-C01-camera-fix", "tag": tag, "case_id": cid,
            "video_file": str(video_path), "video_sha256": vid_info["sha256"],
            "resolution": [1280, 720], "fps": 30, "codec": "h264/yuv420p mp4", "uncut": True,
            "outcome_final": res.get("outcome_final"), "end_reason": res.get("end_reason"),
            "failure_cause": res.get("failure_cause"), "success": bool(res.get("success")),
            "duration_s": res.get("sim_duration_s"), "video_duration_s": vid_info["duration_s"],
            "frame_count": vid_info["frames"], "verification": vid_info["verification"],
            "camera_summary": cam_summary, "case": case,
            "result_json": str(res_path), "trace_file": str(tr_path),
            "original_video_preserved": str(OUT / "videos" / VIDEO_NAMES[cid]),
            "note": "Camera-only re-record after fixing MuJoCo free-camera azimuth/elevation; same frozen implementation/policies/Scheduler/physics/initial states; original artifacts preserved.",
        }
        write_json(video_path.with_suffix(".json"), _jsonable(prov))
        # compare episode outcome and physical behavior to original rendered run
        old_res_path = OUT / "videos_runs" / f"video_{cid}_0p675.json"
        old_res = read_json(old_res_path)
        old_summary = {k: old_res.get(k) for k in ("success", "outcome_final", "end_reason", "failure_cause",
                                                   "sim_duration_s", "control_ticks", "retry_budget_final",
                                                   "final_state_snapshot", "segments")}
        new_summary = {k: res.get(k) for k in ("success", "outcome_final", "end_reason", "failure_cause",
                                               "sim_duration_s", "control_ticks", "retry_budget_final",
                                               "final_state_snapshot", "segments")}
        outcome_equal = bool(
            old_res.get("success") == res.get("success")
            and old_res.get("outcome_final") == res.get("outcome_final")
            and old_res.get("end_reason") == res.get("end_reason")
            and old_res.get("failure_cause") == res.get("failure_cause")
            and old_res.get("sim_duration_s") == res.get("sim_duration_s")
            and old_res.get("control_ticks") == res.get("control_ticks"))
        # segment summaries exact compare
        def seg_compact(r):
            out = []
            for s in r.get("segments", []):
                out.append({k: s.get(k) for k in ("skill", "segment", "target", "actual_class", "kind", "success",
                                                   "failure_cause", "duration_s", "recovery_ticks", "stab_ticks",
                                                   "active_duration_s")})
            return out
        seg_equal = bool(seg_compact(old_res) == seg_compact(res))
        final_equal = bool(old_res.get("final_state_snapshot") == res.get("final_state_snapshot"))
        trace_cmp = _compare_traces(OUT / "traces" / f"video_{cid}_0p675_trace.npz", trace) if trace is not None else {}
        # video verification vs old/new
        old_video_path = OUT / "videos" / VIDEO_NAMES[cid]
        old_video_probe = _ffprobe(old_video_path) if old_video_path.is_file() else None
        new_video_probe = _ffprobe(video_path)
        cmp = {
            "case_id": cid, "original_result": str(old_res_path), "new_result": str(res_path),
            "outcome_equal": outcome_equal,
            "original_outcome": {k: old_res.get(k) for k in ("success", "outcome_final", "end_reason", "failure_cause", "sim_duration_s", "control_ticks")},
            "new_outcome": {k: res.get(k) for k in ("success", "outcome_final", "end_reason", "failure_cause", "sim_duration_s", "control_ticks")},
            "segments_compact_equal": seg_equal,
            "final_state_exact_equal": final_equal,
            "physical_trace_comparison": trace_cmp,
            "physical_behavior_unchanged": bool(outcome_equal and seg_equal and final_equal and trace_cmp.get("exact_equal", False)),
            "original_video_verification": old_video_probe,
            "new_video_verification": new_video_probe,
            "camera_summary": cam_summary,
            "camera_all_above_ground": bool(cam_summary["all_above_ground"]),
            "camera_position_matches_requested_eye": bool(cam_summary["max_position_error_m"] <= 1e-4),
        }
        write_json(FIX / f"comparison_{cid}.json", _jsonable(cmp))
        return {"case_id": cid, "tag": tag, "video": str(video_path), "video_sha256": vid_info["sha256"],
                "result_json": str(res_path), "camera_summary": cam_summary,
                "comparison": cmp}
    finally:
        try:
            tele.restore()
        except Exception:
            pass
        if not vc.finished:
            try:
                vc.finish()
            except Exception:
                pass


def rerecord_all() -> dict:
    FIX.mkdir(parents=True, exist_ok=True)
    rows = []
    for cid in MAIN_ORDER:
        print(f"[camera_fix] re-recording {cid}", flush=True)
        rows.append(rerecord_case(cid))
        print(f"[camera_fix] done {cid} outcome={rows[-1]['comparison']['new_outcome']} "
              f"physical_unchanged={rows[-1]['comparison']['physical_behavior_unchanged']} "
              f"camera_min_z={rows[-1]['camera_summary']['min_actual_camera_z']}", flush=True)
    # baseline preservation check
    base = json.loads(BASELINE.read_text()) if BASELINE.is_file() else {"files": {}}
    changed = []; missing = []
    intentional = {"autorobot_v17/sim2sim/video.py"}
    for rel, h in base.get("files", {}).items():
        p = V17_ROOT / rel
        if not p.is_file():
            missing.append(rel); continue
        actual = sha256_file(p)
        if actual != h and rel not in intentional:
            changed.append({"path": rel, "before": h, "after": actual})
    out = {
        "schema": "autorobot_v17.sim2sim.camera_fix.rerecord.v1", "utc": utc_now(),
        "camera_fix": {
            "changed_source": "autorobot_v17/sim2sim/video.py",
            "original_sha256": base.get("files", {}).get("autorobot_v17/sim2sim/video.py"),
            "fixed_sha256": sha256_file(V17_ROOT / "autorobot_v17/sim2sim/video.py"),
            "bug": "MuJoCo free-camera elevation sign was inverted and azimuth was 180 deg opposite; camera was rendered below the ground plane",
            "fix": "elevation_deg = -asin((eye_z-target_z)/dist); azimuth_deg = atan2(-(eye_y-target_y), -(eye_x-target_x)); verify actual Renderer.scene camera midpoint and stereo camera z > ground on every frame; vertical offset remains world +Z",
            "unchanged": ["policies", "Scheduler", "physics parameters", "actuator settings", "initial states", "success criteria", "base protocol", "frozen manifest", "original output artifacts"],
        },
        "original_artifacts_preserved": bool(not changed and not missing),
        "changed_non_intentional": changed, "missing_baseline_files": missing,
        "originals_unchanged_count": len(base.get("files", {})) - len(changed) - len(missing),
        "cases": rows,
        "all_outcomes_unchanged": all(r["comparison"]["outcome_equal"] for r in rows),
        "all_physical_behavior_unchanged": all(r["comparison"]["physical_behavior_unchanged"] for r in rows),
        "all_camera_above_ground": all(r["comparison"]["camera_all_above_ground"] for r in rows),
        "all_camera_positions_verified": all(r["comparison"]["camera_position_matches_requested_eye"] for r in rows),
        "all_videos_valid": all(r["comparison"]["new_video_verification"]["ok"] for r in rows),
    }
    out["all_pass"] = bool(out["original_artifacts_preserved"] and out["all_outcomes_unchanged"]
                           and out["all_physical_behavior_unchanged"] and out["all_camera_above_ground"]
                           and out["all_camera_positions_verified"] and out["all_videos_valid"])
    write_json(FIX / "camera_fix_verification.json", _jsonable(out))
    return out


def verify_saved() -> dict:
    """Recompute comparison/verification JSON from saved original and camera-fixed outputs."""
    rows = []
    for cid in MAIN_ORDER:
        tag = f"camera_fixed_{cid}_0p675"
        new_res_path = FIX / "runs" / f"{tag}.json"
        old_res_path = OUT / "videos_runs" / f"video_{cid}_0p675.json"
        new_res = read_json(new_res_path); old_res = read_json(old_res_path)
        new_trace_path = FIX / "traces" / f"{tag}_trace.npz"
        trace_cmp = _compare_traces(OUT / "traces" / f"video_{cid}_0p675_trace.npz",
                                    np.load(new_trace_path, allow_pickle=True))
        outcome_equal = bool(
            old_res.get("success") == new_res.get("success")
            and old_res.get("outcome_final") == new_res.get("outcome_final")
            and old_res.get("end_reason") == new_res.get("end_reason")
            and old_res.get("failure_cause") == new_res.get("failure_cause")
            and old_res.get("sim_duration_s") == new_res.get("sim_duration_s")
            and old_res.get("control_ticks") == new_res.get("control_ticks"))
        def seg_compact(r):
            out = []
            for s in r.get("segments", []):
                out.append({k: s.get(k) for k in ("skill", "segment", "target", "actual_class", "kind", "success",
                                                   "failure_cause", "duration_s", "recovery_ticks", "stab_ticks",
                                                   "active_duration_s")})
            return out
        seg_equal = bool(seg_compact(old_res) == seg_compact(new_res))
        final_equal = bool(old_res.get("final_state_snapshot") == new_res.get("final_state_snapshot"))
        old_video_path = OUT / "videos" / VIDEO_NAMES[cid]
        new_video_path = FIX / VIDEO_NAMES[cid]
        cam_summary = (new_res.get("camera_fix_meta") or {}).get("camera_summary") or {}
        cmp = {
            "case_id": cid, "original_result": str(old_res_path), "new_result": str(new_res_path),
            "outcome_equal": outcome_equal,
            "original_outcome": {k: old_res.get(k) for k in ("success", "outcome_final", "end_reason", "failure_cause", "sim_duration_s", "control_ticks")},
            "new_outcome": {k: new_res.get(k) for k in ("success", "outcome_final", "end_reason", "failure_cause", "sim_duration_s", "control_ticks")},
            "segments_compact_equal": seg_equal,
            "final_state_exact_equal": final_equal,
            "physical_trace_comparison": trace_cmp,
            "physical_behavior_unchanged": bool(outcome_equal and seg_equal and final_equal and trace_cmp.get("exact_equal", False)),
            "original_video_verification": _ffprobe(old_video_path) if old_video_path.is_file() else None,
            "new_video_verification": _ffprobe(new_video_path) if new_video_path.is_file() else None,
            "camera_summary": cam_summary,
            "camera_all_above_ground": bool(cam_summary.get("all_above_ground", False)),
            "camera_position_matches_requested_eye": bool(cam_summary.get("max_position_error_m", 1.0) <= 1e-4),
        }
        write_json(FIX / f"comparison_{cid}.json", _jsonable(cmp))
        rows.append({"case_id": cid, "tag": tag, "video": str(new_video_path),
                     "video_sha256": sha256_file(new_video_path) if new_video_path.is_file() else None,
                     "result_json": str(new_res_path), "camera_summary": cam_summary, "comparison": cmp})
    base = json.loads(BASELINE.read_text()) if BASELINE.is_file() else {"files": {}}
    changed = []; missing = []
    intentional = {"autorobot_v17/sim2sim/video.py"}
    for rel, h in base.get("files", {}).items():
        p = V17_ROOT / rel
        if not p.is_file():
            missing.append(rel); continue
        actual = sha256_file(p)
        if actual != h and rel not in intentional:
            changed.append({"path": rel, "before": h, "after": actual})
    out = {
        "schema": "autorobot_v17.sim2sim.camera_fix.rerecord.v1", "utc": utc_now(),
        "camera_fix": {
            "changed_source": "autorobot_v17/sim2sim/video.py",
            "original_sha256": base.get("files", {}).get("autorobot_v17/sim2sim/video.py"),
            "fixed_sha256": sha256_file(V17_ROOT / "autorobot_v17/sim2sim/video.py"),
            "bug": "MuJoCo free-camera elevation sign was inverted and azimuth was 180 deg opposite; camera was rendered below the ground plane",
            "fix": "elevation_deg = -asin((eye_z-target_z)/dist); azimuth_deg = atan2(-(eye_y-target_y), -(eye_x-target_x)); verify actual Renderer.scene camera midpoint and stereo camera z > ground on every frame; vertical offset remains world +Z",
            "unchanged": ["policies", "Scheduler", "physics parameters", "actuator settings", "initial states", "success criteria", "base protocol", "frozen manifest", "original output artifacts"],
        },
        "original_artifacts_preserved": bool(not changed and not missing),
        "changed_non_intentional": changed, "missing_baseline_files": missing,
        "originals_unchanged_count": len(base.get("files", {})) - len(changed) - len(missing),
        "cases": rows,
        "all_outcomes_unchanged": all(r["comparison"]["outcome_equal"] for r in rows),
        "all_physical_behavior_unchanged": all(r["comparison"]["physical_behavior_unchanged"] for r in rows),
        "all_camera_above_ground": all(r["comparison"]["camera_all_above_ground"] for r in rows),
        "all_camera_positions_verified": all(r["comparison"]["camera_position_matches_requested_eye"] for r in rows),
        "all_videos_valid": all(r["comparison"]["new_video_verification"]["ok"] for r in rows),
    }
    out["all_pass"] = bool(out["original_artifacts_preserved"] and out["all_outcomes_unchanged"]
                           and out["all_physical_behavior_unchanged"] and out["all_camera_above_ground"]
                           and out["all_camera_positions_verified"] and out["all_videos_valid"])
    write_json(FIX / "camera_fix_verification.json", _jsonable(out))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="V17-SIM2SIM-C01 camera-fix test frames / preview / re-record")
    ap.add_argument("cmd", choices=["test-frames", "rerecord", "verify-saved", "all"])
    args = ap.parse_args(argv)
    if args.cmd == "test-frames":
        r = make_test_frames(preview=True); print(json.dumps({k: r[k] for k in ("all_above_ground", "max_position_error_m", "min_actual_stereo_z")}, indent=1))
    elif args.cmd == "rerecord":
        r = rerecord_all(); print(json.dumps({k: r[k] for k in ("all_pass", "all_outcomes_unchanged", "all_physical_behavior_unchanged", "all_camera_above_ground", "original_artifacts_preserved")}, indent=1))
    elif args.cmd == "verify-saved":
        r = verify_saved(); print(json.dumps({k: r[k] for k in ("all_pass", "all_outcomes_unchanged", "all_physical_behavior_unchanged", "all_camera_above_ground", "original_artifacts_preserved")}, indent=1))
    else:
        t = make_test_frames(preview=True)
        r = rerecord_all(); print(json.dumps({k: r[k] for k in ("all_pass", "all_outcomes_unchanged", "all_physical_behavior_unchanged", "all_camera_above_ground", "original_artifacts_preserved")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
