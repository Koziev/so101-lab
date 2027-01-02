"""Round 1.5 campaign protocol, frozen manifest and preservation helpers.

Base physical protocol is the frozen R1.2 protocol (configs/protocol_frozen_r12.json,
SHA256 865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518).
Two and only two campaign-local interventions are added in this round:
  1. KEEP_POSE uses the exact V15-DPPC-C03 Arm B (exp008/seed193 model_800)
     source adapter DPPC03KeepPoseAdapter (62-D obs, 12-D action, 0.25 rad scale,
     causal applied-target slew limiter 5.333333333333333 rad/s = 0.1066666667 rad
     per 50 Hz tick, previous-action channel = encoded applied target).
  2. Pure in-place 360 turn segments (turn_cw, turn_ccw) request wz = -/+0.675 rad/s
     (canonical R1.2/R1.3 rate 0.45 rad/s is used for matched 0.45 controls).
No other protocol value, gate threshold, command/order, timeout, camera,
physics, arena or actor binding is changed.  Earlier v17 outputs remain untouched.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from ..constants import (
    GPU_UUID, KEEP_POSE, REGISTRY, V13_ROOT, V14_ROOT, V15_ROOT, V16_ROOT, V17_ROOT,
)
from ..paths import add_source_paths, configure_local_caches
from ..util import atomic_write_text, read_json, sha256_file, utc_now, write_json

CAMPAIGN_ID_R15 = "V17-SWITCH-R01_5"
ROUND_R15 = "Round 1.5 Stable Four-Paw Posing and Reliable Turn Integration"
GPU_BUDGET_R15 = 1200.0
HUMAN_APPROVED_BUDGET_R15 = 1200.0
OUTPUT_ROOT_R15 = V17_ROOT / "output" / "V17_SWITCH_R01_5"
VIDEO_OUTPUT_R15 = OUTPUT_ROOT_R15 / "videos"

BASE_PROTOCOL_R12_PATH = V17_ROOT / "configs" / "protocol_frozen_r12.json"
BASE_PROTOCOL_R12_SHA = "865c080268f48716c001a8ec2a3456e8f32fbf36321999dbfb79e0c6bbdc4518"
R12_OUTPUT_ROOT = V17_ROOT / "output" / "V17_SWITCH_R01_2"
R13_OUTPUT_ROOT = V17_ROOT / "output" / "V17_SWITCH_R01_3"
R14_OUTPUT_ROOT = V17_ROOT / "output" / "V17_SWITCH_R01_4"

# ---- Frozen intervention 1: exact V15-DPPC-C03 Arm B adapter/checkpoint.
C03_ARM = "B"
C03_EXP = "exp008"
C03_SEED = 193
C03_CHECKPOINT_INDEX = 800
C03_CHECKPOINT_PATH = V15_ROOT / "output/exp008/seed193/checkpoints/model_800.pt"
C03_CHECKPOINT_SHA = "86c41f8510401535613f77b98505ba12578b43fded9876d22ecf8e16f412f541"
C03_ADAPTER_PATH = V15_ROOT / "src/v15skills_dppc_c03/adapter.py"
C03_ADAPTER_SHA = "1c2480c25291bc95f4df616a922b79d8f8f9ec716ba00e694654f6e803d057d9"
C03_ACTION_CODEC_PATH = V15_ROOT / "src/v15skills_dppc_c03/action_codec.py"
C03_ACTION_CODEC_SHA = "b1abd4490f55023895417b32b1e8b42a599f86bc790b9dce78263dd35f6d13b2"
C03_T4_REFERENCE_PATH = V15_ROOT / "scripts/v15_dppc_c03/t4_integration_c03.py"
C03_T4_REFERENCE_SHA = "97015b07127aeecc4aa2fae6941ecc7bc205e905248649091be1496cdf41d722"
C03_CONSTANTS_PATH = V15_ROOT / "src/v15skills_dppc_c03/constants.py"
C03_LIMITER_VLIM_RADPS = 8.0 / 1.5
C03_LIMITER_STEP_RAD = C03_LIMITER_VLIM_RADPS * 0.02
C03_PREV_ACTION_SEMANTICS = "applied_target_encoded"
C03_OBS_DIM = 62
C03_ACTION_DIM = 12
C03_ACTION_SCALE_RAD = 0.25

# ---- Frozen intervention 2: in-place turn rate only for 11a / 11b.
INPLACE_TURN_WZ_MAIN_RADPS = 0.675
INPLACE_TURN_WZ_CONTROL_RADPS = 0.45
INPLACE_TURN_SEGMENT_IDS = ("turn_cw", "turn_ccw")
INPLACE_TURN_LABELS = ("11a_inplace_360_cw", "11b_inplace_360_ccw")

# ---- Required / predeclared cases & videos.
MAIN_CASE_ORDER = ["back_171003", "side_right_171022", "side_left_171011"]
MAIN_VIDEO_NAMES = {
    "back_171003": "back_recovery_full_sequence.mp4",
    "side_right_171022": "side_right_171022_full_sequence.mp4",
    "side_left_171011": "side_left_171011_full_sequence.mp4",
}
CONTROL_RENDERED_CASE = "back_171003"
CONTROL_RENDERED_VIDEO_NAME = "back_171003_0p45_control.mp4"
HEADLESS_PAIR_ORDER = [
    ("back_171003", 0.675), ("back_171003", 0.45),
    ("side_right_171022", 0.675), ("side_right_171022", 0.45),
    ("side_left_171011", 0.675), ("side_left_171011", 0.45),
]
RECOVERY_REGRESSION_CASE_ID = "fresh_c03_side_right_c03_holdout_learned_side_right_001"
RECOVERY_REGRESSION_VIDEO_NAME = "fresh_c03_right_recovery_diagnostic.mp4"
C03_T4_MANIFEST_PATH = V15_ROOT / "campaigns/V15-DPPC-C03/frozen/t4_manifest.json"

# ---- Frozen reference sources and artifacts (read-only).
V16_R3_5_SID_RIGHT_POLICY_CARD = V16_ROOT / "output/AFR_R3_5/policy/side_right/policy_card.json"
V16_R3_5_SID_RIGHT_CONFIG = V16_ROOT / "output/AFR_R3_5/policy/side_right/config.json"
V16_R3_5_SUITE_MANIFEST = V16_ROOT / "output/AFR_R3_5/policy/suite_manifest.json"
C03_FINAL_REPORT = V15_ROOT / "campaigns/V15-DPPC-C03/FINAL_REPORT.md"
C03_CANDIDATE_REGISTRY = V15_ROOT / "campaigns/V15-DPPC-C03/skill_registry_candidate.json"
C03_ROOT = V15_ROOT / "campaigns/V15-DPPC-C03"

CONFIG_R15_PATH = V17_ROOT / "configs" / "round1_5.json"
MANIFEST_R15_PATH = V17_ROOT / "configs" / "manifest_frozen_r15.json"
MANIFEST_R15_SHA_PATH = V17_ROOT / "configs" / "manifest_frozen_r15.sha256"

EXTERNAL_HASH_SPECS = [
    ("c03_checkpoint_exp008_seed193_model800", C03_CHECKPOINT_PATH, C03_CHECKPOINT_SHA),
    ("c03_adapter_source", C03_ADAPTER_PATH, C03_ADAPTER_SHA),
    ("c03_action_codec_source", C03_ACTION_CODEC_PATH, C03_ACTION_CODEC_SHA),
    ("c03_t4_integration_reference", C03_T4_REFERENCE_PATH, C03_T4_REFERENCE_SHA),
    ("c03_constants_source", C03_CONSTANTS_PATH, None),
    ("c03_final_report", C03_FINAL_REPORT, None),
    ("c03_candidate_registry", C03_CANDIDATE_REGISTRY, None),
    ("c03_t4_manifest", C03_T4_MANIFEST_PATH, None),
    ("v16_r35_side_right_policy_card", V16_R3_5_SID_RIGHT_POLICY_CARD, None),
    ("v16_r35_side_right_config", V16_R3_5_SID_RIGHT_CONFIG, None),
    ("v16_r35_suite_manifest", V16_R3_5_SUITE_MANIFEST, None),
    ("v17_r12_protocol", BASE_PROTOCOL_R12_PATH, BASE_PROTOCOL_R12_SHA),
    ("v17_r12_protocol_output_copy", R12_OUTPUT_ROOT / "protocol_frozen.json", BASE_PROTOCOL_R12_SHA),
    ("v17_r1_protocol", V17_ROOT / "configs/protocol_frozen.json",
     "6e63df5a13a2e28b349acfb0b9d544dff9db94a5365ca2ff6aefa6cd49ba7c38"),
    ("v17_r11_protocol", V17_ROOT / "configs/protocol_frozen_r11.json",
     "7c1f6b56a775fc9a83df05bde7d704bb79211e98bdc348f6c014280301a8cfee"),
    ("v17_r13_override_manifest", V17_ROOT / "configs/override_manifest_r13.json",
     "55e5cf31d9c985c3fcee761563d69b9a6e92a6416dc92e120694e2225b37a21d"),
    ("v15skills_adapters", V15_ROOT / "src/v15skills/adapters.py", None),
    ("v15skills_obs", V15_ROOT / "src/v15skills/obs.py", None),
    ("v15skills_geometry", V15_ROOT / "src/v15skills/geometry.py", None),
    ("v15skills_constants", V15_ROOT / "src/v15skills/constants.py", None),
    ("v14_walk_checkpoint", V14_ROOT / "output/exp002/seed134/checkpoints/model_800.pt",
     "afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c"),
    ("v16_detector_r3", V16_ROOT / "output/AFR_STABILIZE_R3/policy/detector_r3.py", None),
    ("v16_detector_config", V16_ROOT / "output/AFR_STABILIZE_R3/policy/detector_config.json", None),
]
# Add every active default registry actor (unchanged bindings).
for _k, _v in REGISTRY.items():
    if _k == "KEEP_POSE":
        continue
    EXTERNAL_HASH_SPECS.append((f"unchanged_actor_{_k}", Path(_v["path"]), _v["sha256"]))


def ensure_artifacts_r15() -> None:
    configure_local_caches()
    for d in (
        OUTPUT_ROOT_R15, OUTPUT_ROOT_R15 / "audits", OUTPUT_ROOT_R15 / "audits" / "failed_invocations",
        OUTPUT_ROOT_R15 / "metrics", OUTPUT_ROOT_R15 / "traces", OUTPUT_ROOT_R15 / "videos",
        OUTPUT_ROOT_R15 / "cases", OUTPUT_ROOT_R15 / "phases", OUTPUT_ROOT_R15 / "initial_states",
        OUTPUT_ROOT_R15 / "snapshots", OUTPUT_ROOT_R15 / "plots", OUTPUT_ROOT_R15 / "forensic",
        OUTPUT_ROOT_R15 / "main_rendered", OUTPUT_ROOT_R15 / "control_rendered",
        OUTPUT_ROOT_R15 / "headless", OUTPUT_ROOT_R15 / "recovery_regression",
        OUTPUT_ROOT_R15 / "continuity",
    ):
        d.mkdir(parents=True, exist_ok=True)


def verify_external_hashes_r15() -> dict:
    rows = {}
    all_ok = True
    for name, path, expected in EXTERNAL_HASH_SPECS:
        p = Path(path)
        exists = p.is_file()
        actual = sha256_file(p) if exists else None
        ok = bool(exists and (expected is None or actual == expected))
        if expected is not None:
            all_ok = all_ok and ok
        rows[name] = {"path": str(p), "expected_sha256": expected,
                      "actual_sha256": actual, "exists": exists,
                      "expected_hash_match": bool(ok) if expected is not None else None}
    return {"schema": "autorobot_v17.r15.external_hashes.v1", "utc": utc_now(),
            "campaign": CAMPAIGN_ID_R15, "all_expected_hashes_ok": bool(all_ok),
            "rows": rows}


def load_base_protocol_verified() -> dict:
    if not BASE_PROTOCOL_R12_PATH.is_file():
        raise RuntimeError(f"R1.2 frozen protocol missing: {BASE_PROTOCOL_R12_PATH}")
    actual = sha256_file(BASE_PROTOCOL_R12_PATH)
    if actual != BASE_PROTOCOL_R12_SHA:
        raise RuntimeError(f"R1.2 frozen protocol SHA mismatch: {actual} != {BASE_PROTOCOL_R12_SHA}")
    if R12_OUTPUT_ROOT.joinpath("protocol_frozen.json").is_file():
        if sha256_file(R12_OUTPUT_ROOT / "protocol_frozen.json") != BASE_PROTOCOL_R12_SHA:
            raise RuntimeError("Archived R1.2 output protocol copy hash mismatch")
    return read_json(BASE_PROTOCOL_R12_PATH)


def get_r12_b_case(case_id: str) -> dict:
    prot = load_base_protocol_verified()
    matches = [copy.deepcopy(c) for c in prot["initial_states"]["B_cases"]
               if c.get("case_id") == case_id]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one R1.2 B case {case_id}, found {len(matches)}")
    return matches[0]


def get_c03_fresh_case(case_id: str = RECOVERY_REGRESSION_CASE_ID) -> dict:
    man = read_json(C03_T4_MANIFEST_PATH)
    matches = [copy.deepcopy(c) for c in man.get("fresh_cases", [])
               if c.get("case_id") == case_id]
    if len(matches) != 1:
        raise RuntimeError(f"expected exactly one C03 fresh case {case_id}, found {len(matches)}")
    return matches[0]


def snapshot_previous_v17_r15() -> dict:
    """Hash all pre-existing v17 files, excluding R1.5 additive files/output."""
    ensure_artifacts_r15()
    files = []
    exclude_prefixes = (
        "output/V17_SWITCH_R01_5/", ".cache/", ".opencode/", "__pycache__/",
        "autorobot_v17/r15/",
    )
    exclude_exact = {
        "autorobot_v17/run_r15.py", "tests/test_r15_cpu.py", "configs/round1_5.json",
        "configs/manifest_frozen_r15.json", "configs/manifest_frozen_r15.sha256",
        "README_ROUND1_5.md",
    }
    for p in sorted(V17_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(V17_ROOT).as_posix()
        if any(rel.startswith(x) for x in exclude_prefixes) or rel in exclude_exact:
            continue
        if rel.startswith("output/") and not any(
                rel.startswith(x) for x in (
                    "output/V17_SWITCH_R01/", "output/V17_SWITCH_R01_1/",
                    "output/V17_SWITCH_R01_2/", "output/V17_SWITCH_R01_3/",
                    "output/V17_SWITCH_R01_4/")):
            continue
        files.append({"path": str(p), "rel_path": rel, "bytes": p.stat().st_size,
                      "sha256": sha256_file(p)})
    snap = {"schema": "autorobot_v17.r15.previous_snapshot.v1", "utc": utc_now(),
            "campaign": CAMPAIGN_ID_R15,
            "note": "Hashes of all existing v17 code/configs/tests and R1..R1.4 outputs before R1.5 writes; R1.5 additive files excluded.",
            "n_files": len(files), "files": files}
    write_json(OUTPUT_ROOT_R15 / "snapshots/previous_snapshot.json", snap)
    return snap


def verify_previous_snapshot_r15() -> dict:
    snap_path = OUTPUT_ROOT_R15 / "snapshots/previous_snapshot.json"
    if not snap_path.exists():
        return {"exists": False, "all_unchanged": False, "checked": 0, "changed": []}
    snap = read_json(snap_path)
    changed = []
    for x in snap.get("files", []):
        p = Path(x["path"])
        if not p.exists():
            changed.append({"path": x["path"], "reason": "missing"})
            continue
        h = sha256_file(p)
        if h != x["sha256"]:
            changed.append({"path": x["path"], "reason": "sha_mismatch",
                            "expected": x["sha256"], "actual": h})
    return {"exists": True, "snapshot_path": str(snap_path),
            "snapshot_sha256": sha256_file(snap_path),
            "checked": len(snap.get("files", [])),
            "all_unchanged": len(changed) == 0, "changed": changed}


def make_manifest_r15(forensic_summary: dict | None = None,
                      cpu_parity: dict | None = None,
                      cpu_tests: dict | None = None) -> dict:
    prot = load_base_protocol_verified()
    base_walk = prot["walk"]
    case_defs = {cid: get_r12_b_case(cid) for cid in MAIN_CASE_ORDER}
    rec_case = get_c03_fresh_case()
    main_cases = []
    for cid in MAIN_CASE_ORDER:
        main_cases.append({
            "tag": f"main_{cid}_0p675_rendered",
            "case_id": cid, "scenario": "B_learned", "render": True,
            "inplace_turn_wz_radps": INPLACE_TURN_WZ_MAIN_RADPS,
            "video_path": str(VIDEO_OUTPUT_R15 / MAIN_VIDEO_NAMES[cid]),
            "video_name": MAIN_VIDEO_NAMES[cid],
            "priority": {"back_171003": 1, "side_right_171022": 2, "side_left_171011": 3}[cid],
            "fixture_source": "exact R1.2 protocol_frozen_r12.json initial_states.B_cases",
            "case": case_defs[cid],
        })
    control_rendered = {
        "tag": f"control_{CONTROL_RENDERED_CASE}_0p45_rendered",
        "case_id": CONTROL_RENDERED_CASE, "scenario": "B_learned", "render": True,
        "inplace_turn_wz_radps": INPLACE_TURN_WZ_CONTROL_RADPS,
        "video_path": str(VIDEO_OUTPUT_R15 / CONTROL_RENDERED_VIDEO_NAME),
        "video_name": CONTROL_RENDERED_VIDEO_NAME,
        "fixture_source": "identical R1.2 back_171003 fixture as main back",
        "case": case_defs[CONTROL_RENDERED_CASE],
    }
    headless_pairs = []
    for cid, rate in HEADLESS_PAIR_ORDER:
        headless_pairs.append({
            "tag": f"headless_{cid}_rate{str(rate).replace('.', 'p')}",
            "case_id": cid, "scenario": "B_learned", "render": False,
            "inplace_turn_wz_radps": rate,
            "fixture_source": "identical R1.2 fixture as main paired case",
            "case": case_defs[cid],
        })
    recovery_reg = {
        "tag": "recovery_c03_right_fixture_headless",
        "case_id": RECOVERY_REGRESSION_CASE_ID, "scenario": "B_learned", "render": False,
        "inplace_turn_wz_radps": INPLACE_TURN_WZ_MAIN_RADPS,
        "fixture_source": "exact V15-DPPC-C03 frozen/t4_manifest.json fresh_cases side_right fixture",
        "case": rec_case,
        "note": "Audit/regression of exact failed/40s-timeout fresh C03 right fixture; failure occurs during RECOVER before DPPC activation; stop at genuine terminal outcome.",
    }
    recovery_reg_video = dict(recovery_reg)
    recovery_reg_video.update({
        "tag": "recovery_c03_right_fixture_rendered_optional",
        "render": True,
        "video_path": str(VIDEO_OUTPUT_R15 / RECOVERY_REGRESSION_VIDEO_NAME),
        "video_name": RECOVERY_REGRESSION_VIDEO_NAME,
        "optional": True,
        "requires_remaining_s_at_start": 90.0,
        "note": "Optional rendered diagnostic only if budget remains after mandatory main videos, control, headless pairs and headless recovery regression.",
    })
    manifest = {
        "schema": "autorobot_v17.r15.frozen_manifest.v1",
        "campaign": CAMPAIGN_ID_R15,
        "round": ROUND_R15,
        "created_utc": utc_now(),
        "task": "AUTOROBOT_V17_ROUND1_5_TASK.md",
        "gpu_budget_seconds": GPU_BUDGET_R15,
        "human_approved_budget_seconds": HUMAN_APPROVED_BUDGET_R15,
        "budget_approval_note": "Explicit user approval in launch prompt: 'The GPU budget of 20 minutes is approved.' (1200 GPU-active seconds on approved RTX 5080).",
        "gpu_uuid": GPU_UUID,
        "rtx_3090_forbidden": True,
        "output_root": str(OUTPUT_ROOT_R15),
        "no_training": True,
        "no_policy_promotion": True,
        "writes_outside_v17": False,
        "preserved_prior_campaigns": [
            str(V17_ROOT / "output/V17_SWITCH_R01"),
            str(V17_ROOT / "output/V17_SWITCH_R01_1"),
            str(R12_OUTPUT_ROOT), str(R13_OUTPUT_ROOT), str(R14_OUTPUT_ROOT),
        ],
        "base_protocol": {
            "path": str(BASE_PROTOCOL_R12_PATH), "sha256": BASE_PROTOCOL_R12_SHA,
            "modified": False,
            "verification": "sha256 live file == R1.2 report/archived copy == R1.5 output copy",
        },
        "interventions": {
            "intervention_1_keep_pose": {
                "name": "replace KEEP_POSE with exact V15-DPPC-C03 exp008/seed193 model_800 DPPC03KeepPoseAdapter",
                "skill_id": "KEEP_POSE", "arm": C03_ARM, "exp": C03_EXP, "seed": C03_SEED,
                "checkpoint_index": C03_CHECKPOINT_INDEX,
                "checkpoint_path": str(C03_CHECKPOINT_PATH), "checkpoint_sha256": C03_CHECKPOINT_SHA,
                "adapter_source": str(C03_ADAPTER_PATH), "adapter_source_sha256": C03_ADAPTER_SHA,
                "action_codec": str(C03_ACTION_CODEC_PATH), "action_codec_sha256": C03_ACTION_CODEC_SHA,
                "t4_reference": str(C03_T4_REFERENCE_PATH), "t4_reference_sha256": C03_T4_REFERENCE_SHA,
                "obs_dim": C03_OBS_DIM, "action_dim": C03_ACTION_DIM,
                "action_scale_rad": C03_ACTION_SCALE_RAD,
                "limiter_enabled": True,
                "limiter_vlim_radps": C03_LIMITER_VLIM_RADPS,
                "limiter_step_rad_per_tick_50hz": C03_LIMITER_STEP_RAD,
                "limiter_rule": "q_applied(t)=clip(q_applied(t-1)+clip(q_request-q_applied_prev,-vlim*dt,+vlim*dt), joint_lo+0.02, joint_hi-0.02)",
                "prev_action_semantics": C03_PREV_ACTION_SEMANTICS,
                "prev_channel_formula": "(q_applied(t-1)-default_joint_pos)/0.25",
                "speed_feature_present": False,
                "activation_contract": "q_applied initialized from supplied actual last applied physical joint target; q_request=q_applied; prev channel encoded applied target; captured heading/anchor; anchor clone",
                "wrapper": "autorobot_v17.r15.adapter_r15.CandidateKeepAdapterR15 (delegates exact source DPPC03KeepPoseAdapter, observation-only telemetry)",
                "old_default_registry_keep_pose_unchanged": {
                    "path": str(KEEP_POSE["path"]), "sha256": KEEP_POSE["sha256"],
                },
            },
            "intervention_2_inplace_turn_rate": {
                "name": "increase pure in-place angular rate only for 11a_inplace_360_cw and 11b_inplace_360_ccw",
                "segment_ids": list(INPLACE_TURN_SEGMENT_IDS),
                "segment_labels": list(INPLACE_TURN_LABELS),
                "main_wz_radps": {"11a_inplace_360_cw": -INPLACE_TURN_WZ_MAIN_RADPS,
                                   "11b_inplace_360_ccw": +INPLACE_TURN_WZ_MAIN_RADPS},
                "control_wz_radps": {"11a_inplace_360_cw": -INPLACE_TURN_WZ_CONTROL_RADPS,
                                      "11b_inplace_360_ccw": +INPLACE_TURN_WZ_CONTROL_RADPS},
                "requested_body_twist_main": {
                    "11a_inplace_360_cw": [0.0, 0.0, -0.675],
                    "11b_inplace_360_ccw": [0.0, 0.0, 0.675],
                },
                "dpvc_d_half_m": 0.20,
                "expected_dpvc_F_R_main_ccw_mps": [0.0, 0.135, 0.0, -0.135],
                "expected_dpvc_F_R_main_cw_mps": [0.0, -0.135, 0.0, 0.135],
                "expected_dpvc_F_R_control_ccw_mps": [0.0, 0.09, 0.0, -0.09],
                "expected_dpvc_F_R_control_cw_mps": [0.0, -0.09, 0.0, 0.09],
                "source_wz_turn_domain_radps": [0.15, 0.80],
                "slew_unchanged": {"linear_mps2": base_walk["slew_lin_mps2"], "yaw_radps2": base_walk["slew_yaw_radps2"]},
                "durations_targets_timeouts_tolerances_unchanged": True,
                "finite_goal": {"angle_deg_cw": -360.0, "angle_deg_ccw": 360.0,
                                "timeout_s": 26.0, "stop_lead_rad": 0.16},
                "implementation": "autorobot_v17.r15.scheduler_r15.EpisodeRunnerR15._seg_target_twist override for turn_cw/turn_ccw only; other segments delegate unchanged R1.2 behavior",
            },
            "all_other_bindings_and_protocol_values_unchanged": True,
            "unchanged_protocol_values_verified": {
                "arcs_2s_100ticks": True, "forward_segment": True, "backward_segment": True,
                "strafe_segments": True, "pivot_segments_unchanged": True,
                "pose_sequence_and_final_sit_low": True,
                "P4_guard": prot["pose_to_walk_main"]["effective_values"],
                "reactive_scheduler": prot["reactive_scheduler"],
                "camera": prot["camera"],
            },
            "additional_observation_only_logging": [
                "C03 keep adapter per-tick 62-D obs/raw action/q_request/q_applied/limiter telemetry",
                "WALK adapter per-tick 49-D obs/raw action/delivered/prev_action telemetry",
                "Session.step wrapper extra per-tick torque/contact/positions/velocities/flags telemetry",
                "continuity checks at pose/walk handovers (no control modification)",
            ],
            "no_extra_inference_smoothing": True,
            "no_external_posture_controller_or_teleport": True,
            "no_direct_or_procedural_stabilizer_fallback": True,
            "no_retraining_or_policy_tuning": True,
        },
        "cases_and_ordering": {
            "mandatory_rendered_main": main_cases,
            "paired_control_rendered": control_rendered,
            "matched_headless_pairs": headless_pairs,
            "recovery_specific_regression": recovery_reg,
            "optional_recovery_specific_rendered": recovery_reg_video,
            "execution_order_priority": [
                "preflight (minimal live wiring/hash check)",
                "main_back_video (back_171003, exp008, 0.675)",
                "main_side_right_video (side_right_171022, exp008, 0.675)",
                "main_side_left_video (side_left_171011, exp008, 0.675)",
                "control_back_045_video (back_171003, exp008, 0.45)",
                "headless_pairs (back/right/left at 0.675 and 0.45, in listed order)",
                "recovery_regression (fresh C03 right fixture headless, exp008, 0.675)",
                "recovery_regression_video_optional (only if remaining >=90 s)",
            ],
        },
        "rendering_contract": {
            "camera": "unchanged R1.2/R1.3 causal rear-quarter following camera, 50-control-step averaged heading",
            "resolution": [1280, 720], "fps": 30, "codec": "libx264 yuv420p mp4",
            "natural_simulation_speed": True, "no_cuts": True, "no_speedup": True,
            "retain_failures_uncut": True,
            "optional_labels": "base R1.3 overlay retained (time/sim/skill/segment/subphase/case/pose/seed/config); extra yaw/support/retry labels not added to avoid altering proven capture contract",
            "duration_verification": "ffprobe frame count/duration vs sim duration <=0.20 s; decodable; provenance sha256",
        },
        "metrics_contract": {
            "separate_reporting": [
                "recovery success conditional on valid start; unconditional recovery-chain success denominator includes valid starts including recovery failures",
                "valid learned stabilization (STABILIZE_READY_R1_1)",
                "P4 STAND success and duration/time-to-ready",
                "four-paw quality unfiltered and causal 4-tick filtered (>=5% body weight each paw, >=80% total), load counts, dwell",
                "each pose segment", "each actual WALK segment", "both 2 s arcs", "both finite in-place turns and pivots",
                "final SIT and LOW",
                "full chain success without vs after additional retry/incident",
                "benign timeout vs genuine terminal failure",
                "signed accumulated rotation vs integrated delivered yaw, tracking ratio, planar/pivot drift, stall duration threshold |measured_yaw_rate|<0.05 rad/s while |delivered_wz|>=0.20 rad/s",
                "received/requested rate verification only for 11a/11b active segments",
                "joint target slew, qdot, torque/saturation, slip, safety flags at handovers",
                "active actor and DPVC values",
                "render vs headless initial-state identity and early trajectory divergence",
                "retry classifier and outcomes",
            ],
            "support_penalty_does_not_qualify_recovery": True,
            "strict_final_completion_separate_from_posing_quality": True,
            "p4_guard_remains_authoritative_unchanged": True,
        },
        "stage_a_forensic": {
            "files": [
                "forensic/recovery_start_audit.json",
                "forensic/recovery_start_audit.md",
                "forensic/c03_t4_results_overview.json",
                "audits/cpu_parity_c03_r15.json",
                "audits/cpu_parity_walk_r15.json",
                "audits/cpu_unit_tests_r15.json",
            ],
            "findings_summary": forensic_summary,
        },
        "cpu_parity_reference": {
            "prior_parity_checks_reference": 27,
            "cpu_parity_sha256": {k: (v or {}).get("sha256") for k, v in (cpu_parity or {}).items()},
            "cpu_tests": (cpu_tests or {}).get("summary"),
        },
        "declared_not_run": [
            "no training/PPO/fine-tuning/parameter or seed search",
            "no new recovery policy or recovery predicate relaxation",
            "no direct/procedural stabilizer or posing fallback",
            "no registry promotion or permanent default binding change",
            "no writes outside v17 or to prior campaigns",
            "no extra valid right-side replacement fixture is run in this budget; the main paired side_right_171022 is the independently valid right-side fixture",
        ],
        "stop_condition": "Stop for human review of recordings and report before any training, promotion, report publication or next campaign.",
    }
    return manifest


def freeze_manifest_r15(forensic_summary: dict | None = None,
                        cpu_parity: dict | None = None,
                        cpu_tests: dict | None = None) -> tuple[Path, str]:
    ensure_artifacts_r15()
    man = make_manifest_r15(forensic_summary=forensic_summary,
                            cpu_parity=cpu_parity, cpu_tests=cpu_tests)
    write_json(MANIFEST_R15_PATH, man)
    h = sha256_file(MANIFEST_R15_PATH)
    atomic_write_text(MANIFEST_R15_SHA_PATH, f"{h}  {MANIFEST_R15_PATH.name}\n")
    write_json(OUTPUT_ROOT_R15 / "manifest_frozen.json", man)
    atomic_write_text(OUTPUT_ROOT_R15 / "manifest_frozen.sha256",
                      f"{h}  manifest_frozen.json\n")
    base_copy = OUTPUT_ROOT_R15 / "protocol_frozen_base_r12.json"
    base_copy.write_bytes(BASE_PROTOCOL_R12_PATH.read_bytes())
    if sha256_file(base_copy) != BASE_PROTOCOL_R12_SHA:
        raise RuntimeError("base protocol copy hash mismatch")
    atomic_write_text(OUTPUT_ROOT_R15 / "protocol_frozen_base_r12.sha256",
                      f"{BASE_PROTOCOL_R12_SHA}  protocol_frozen_base_r12.json\n")
    case_manifest = {
        "schema": "autorobot_v17.r15.case_manifest.v1",
        "utc": utc_now(), "campaign": CAMPAIGN_ID_R15,
        "base_protocol_path": str(BASE_PROTOCOL_R12_PATH),
        "base_protocol_sha256": BASE_PROTOCOL_R12_SHA,
        "manifest_path": str(MANIFEST_R15_PATH), "manifest_sha256": h,
        "main_cases": man["cases_and_ordering"]["mandatory_rendered_main"],
        "control_rendered": man["cases_and_ordering"]["paired_control_rendered"],
        "headless_pairs": man["cases_and_ordering"]["matched_headless_pairs"],
        "recovery_regression": man["cases_and_ordering"]["recovery_specific_regression"],
        "optional_recovery_rendered": man["cases_and_ordering"]["optional_recovery_specific_rendered"],
    }
    write_json(OUTPUT_ROOT_R15 / "case_manifest.json", case_manifest)
    return MANIFEST_R15_PATH, h


def code_provenance_files_r15() -> list[dict]:
    rows = []
    files = [
        "autorobot_v17/r15/__init__.py", "autorobot_v17/r15/protocol_r15.py",
        "autorobot_v17/r15/adapter_r15.py", "autorobot_v17/r15/scheduler_r15.py",
        "autorobot_v17/r15/forensic_r15.py", "autorobot_v17/r15/preflight_r15.py",
        "autorobot_v17/r15/runner_r15.py", "autorobot_v17/r15/reporting_r15.py",
        "autorobot_v17/run_r15.py", "tests/test_r15_cpu.py",
        "configs/round1_5.json", "configs/manifest_frozen_r15.json",
        "configs/manifest_frozen_r15.sha256",
    ]
    for rel in files:
        p = V17_ROOT / rel
        if p.is_file():
            rows.append({"path": rel, "bytes": p.stat().st_size, "sha256": sha256_file(p)})
    return rows
