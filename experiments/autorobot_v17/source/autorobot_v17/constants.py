"""Frozen registry, timing, seeds, and interface constants for V17-SWITCH-R01."""
from __future__ import annotations

from .paths import POLYGON_ROOT, V13_ROOT, V14_ROOT, V15_ROOT, V16_ROOT, V17_ROOT, OUTPUT_ROOT

CAMPAIGN_ID = "V17-SWITCH-R01"
GPU_UUID = "GPU-66251a8f-65de-f508-e71c-e225a16d7f90"
GPU_NAME = "NVIDIA GeForce RTX 5080"
GPU_BUDGET_S = 3600.0

CONTROL_HZ = 50.0
CONTROL_DT = 0.02
PHYSICS_DT = 0.005
DECIMATION = 4
MAX_EPISODE_S = 300.0
MAX_EPISODE_TICKS = int(round(MAX_EPISODE_S / CONTROL_DT))

ARENA_HALF_M = 15.0  # 30 m x 30 m usable interior
FENCE_HEIGHT_M = 0.5
FENCE_THICKNESS_M = 0.25

ACTION_SCALE_RAD = 0.25
JOINT_NAMES = (
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
)
LEG_NAMES = ("FL", "FR", "RL", "RR")
DEFAULT_JOINT_POS = (
    0.1, 0.8, -1.5,
    -0.1, 0.8, -1.5,
    0.1, 1.0, -1.5,
    -0.1, 1.0, -1.5,
)
JOINT_POS_LIMITS = (
    (-1.0471998453140259, 1.0471998453140259),
    (-1.5707999467849731, 3.4906997680664062),
    (-2.7227001190185547, -0.8377599120140076),
    (-1.0471998453140259, 1.0471998453140259),
    (-1.5707999467849731, 3.4906997680664062),
    (-2.7227001190185547, -0.8377599120140076),
    (-1.0471998453140259, 1.0471998453140259),
    (-0.5235999226570129, 4.537899494171143),
    (-2.7227001190185547, -0.8377599120140076),
    (-1.0471998453140259, 1.0471998453140259),
    (-0.5235999226570129, 4.537899494171143),
    (-2.7227001190185547, -0.8377599120140076),
)
JOINT_EFFORT_LIMITS = (23.7, 23.7, 45.43) * 4
FOOT_RADIUS_M = 0.02284
TOTAL_MASS_NOMINAL_KG = 15.019001007080078

# Frozen policy registry (task section 3).
WALK_DPVC = {
    "id": "WALK_DPVC",
    "path": V14_ROOT / "output/exp002/seed134/checkpoints/model_800.pt",
    "sha256": "afc1b89cbec595b3b09c0b3c6540314b236bcf4bf1a68df5c832e50fcd925d3c",
    "obs_dim": 49,
    "action_dim": 12,
    "source": "autorobot_v14 planar DPVC exp002 seed134 model_800",
}
KEEP_POSE = {
    "id": "KEEP_POSE",
    "path": V15_ROOT / "output/exp001/seed142/checkpoints/model_800.pt",
    "sha256": "b002749af439edbc577482ddadc4bd1ae5eaa3d49909f683962ba22de752702e",
    "obs_dim": 62,
    "action_dim": 12,
    "source": "autorobot_v15 DPPC exp001 seed142 model_800",
}
RECOVER_BACK = {
    "id": "RECOVER_BACK",
    "path": V16_ROOT / "output/AFR_R3_5/policy/back/selected_actor.pt",
    "sha256": "c1385fc64f712778cb06abd57806dfb0006db76fe6ff12232fd6a00e41df70fb",
    "obs_dim": 45,
    "history": 3,
    "action_dim": 12,
    "source": "autorobot_v16 R3.5 back specialist",
}
RECOVER_LEFT = {
    "id": "RECOVER_LEFT",
    "path": V16_ROOT / "output/AFR_R3_5/policy/side_left/selected_actor.pt",
    "sha256": "f13ae553ecfa2d62bd0a57047bb5bce7af4ffca2117397817d0ab30e070e0a7d",
    "obs_dim": 45,
    "history": 3,
    "action_dim": 12,
    "source": "autorobot_v16 R3.3 frozen side_left specialist",
}
RECOVER_RIGHT = {
    "id": "RECOVER_RIGHT",
    "path": V16_ROOT / "output/AFR_R3_5/policy/side_right/selected_actor.pt",
    "sha256": "c8e1f4270c4b14b8a22407dc1c5cb2797617ce4da6a4bd2db00b2e1077efaa65",
    "obs_dim": 45,
    "history": 3,
    "action_dim": 12,
    "source": "autorobot_v16 R3.3 frozen side_right specialist",
}
RECOVERY_STABILIZE = {
    "id": "RECOVERY_STABILIZE",
    "path": V16_ROOT / "output/AFR_STABILIZE_R3/policy/learned/selected_actor.pt",
    "sha256": "25f2dbdfa421aae6c60ff1b2698c49d37b52c79d638d45f1b321873c46844e13",
    "obs_dim": 137,
    "history": 3,
    "action_dim": 12,
    "source": "autorobot_v16 R3 learned stabilizer seed160753 u200 (diagnostic only, not certified)",
}
MOVE_FEET = {
    "id": "MOVE_FEET",
    "path": V15_ROOT / "output/exp003/seed160/checkpoints/model_250.pt",
    "sha256": "915d8ea7e25350c14ef9599c6c64edbd55c73b99db2cb07893706ac3d019937f",
    "obs_dim": 109,
    "action_dim": 12,
    "source": "autorobot_v15 DLC Round 2 (C02, exp003) seed160 model_250",
}

REGISTRY = {
    "WALK_DPVC": WALK_DPVC,
    "KEEP_POSE": KEEP_POSE,
    "RECOVER_BACK": RECOVER_BACK,
    "RECOVER_LEFT": RECOVER_LEFT,
    "RECOVER_RIGHT": RECOVER_RIGHT,
    "RECOVERY_STABILIZE": RECOVERY_STABILIZE,
    "MOVE_FEET": MOVE_FEET,
}
MANDATORY_SIX = ["WALK_DPVC", "KEEP_POSE", "RECOVER_BACK", "RECOVER_LEFT", "RECOVER_RIGHT", "RECOVERY_STABILIZE"]

POLICY_DIRS = {
    "RECOVER_BACK": V16_ROOT / "output/AFR_R3_5/policy/back",
    "RECOVER_LEFT": V16_ROOT / "output/AFR_R3_5/policy/side_left",
    "RECOVER_RIGHT": V16_ROOT / "output/AFR_R3_5/policy/side_right",
    "RECOVERY_STABILIZE": V16_ROOT / "output/AFR_STABILIZE_R3/policy/learned",
}

DETECTOR_R3_PATH = V16_ROOT / "output/AFR_STABILIZE_R3/policy/detector_r3.py"
DETECTOR_CONFIG_PATH = V16_ROOT / "output/AFR_STABILIZE_R3/policy/detector_config.json"
HANDOVER_CONTRACT_R3_PATH = V16_ROOT / "output/AFR_STABILIZE_R3/policy/handover_contract_r3.json"
TARGET_POSE_R3_PATH = V16_ROOT / "output/AFR_STABILIZE_R3/target/target_pose.json"
SUCCESS_SPEC_R3_PATH = V16_ROOT / "output/AFR_STABILIZE_R3/target/success_spec.json"

# Named KEEP_POSE targets. STAND/SIT/SNIFF/LOW(CROUCH) are exact v15 source
# constants; LOOK_UP is the v13 spatial-pose LOOK_UP definition mapped to the
# v15 support-height convention: nominal mid height 0.278 m, beta=+18 deg ->
# h_front-h_rear = 0.40*sin(18 deg), inside the v15 frozen DPPC domain.
DPPC_TARGETS = {
    "STAND": (0.2780, 0.2780),
    "SIT": (0.3247, 0.0953),
    "SNIFF": (0.1700, 0.2900),
    "LOOK_UP": (0.3398, 0.2162),
    "LOW": (0.2000, 0.2000),  # v15 source named CROUCH; not literal belly contact
}

# Seeds: development panel and frozen evaluation manifest.
DEV_SEEDS = {"back": [170001], "side_left": [170002], "side_right": [170003],
             "all": [170001, 170002, 170003]}
FINAL_SEEDS = {
    "back": [171001, 171002, 171003],
    "side_left": [171011, 171012, 171013],
    "side_right": [171021, 171022, 171023],
}
DEV_BACKEND_SEED = 170900
FINAL_BACKEND_SEED = 171900

DEV_OUTPUT = OUTPUT_ROOT / "dev"
FINAL_OUTPUT = OUTPUT_ROOT / "eval"
VIDEO_OUTPUT = OUTPUT_ROOT / "videos"
