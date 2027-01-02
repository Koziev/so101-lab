// Frozen constants transcribed from V17 source (autorobot_v17/constants.py,
// sim2sim/actuator.py, sim2sim/session.py, afr16/constants.py, v15skills).
export const CONTROL_DT = 0.02;
export const PHYSICS_DT = 0.005;
export const DECIMATION = 4;
export const MAX_EPISODE_S = 300.0;
export const MAX_EPISODE_TICKS = 15000;
export const ACTION_SCALE_RAD = 0.25;
export const FOOT_RADIUS_M = 0.02284299209713936;
export const TOTAL_MASS_NOMINAL_KG = 15.019001007080078;
export const GRAVITY = [0, 0, -9.81];

export const JOINT_NAMES = [
  "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
  "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
  "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
  "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
];
export const FOOT_NAMES = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"];
export const DEFAULT_JOINT_POS = [
  0.1, 0.8, -1.5, -0.1, 0.8, -1.5, 0.1, 1.0, -1.5, -0.1, 1.0, -1.5,
];
export const JOINT_POS_LIMITS = [
  [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 3.4906997680664062],
  [-2.7227001190185547, -0.8377599120140076],
  [-1.0471998453140259, 1.0471998453140259],
  [-1.5707999467849731, 3.4906997680664062],
  [-2.7227001190185547, -0.8377599120140076],
  [-1.0471998453140259, 1.0471998453140259],
  [-0.5235999226570129, 4.537899494171143],
  [-2.7227001190185547, -0.8377599120140076],
  [-1.0471998453140259, 1.0471998453140259],
  [-0.5235999226570129, 4.537899494171143],
  [-2.7227001190185547, -0.8377599120140076],
];
export const LO = JOINT_POS_LIMITS.map(r => r[0]);
export const HI = JOINT_POS_LIMITS.map(r => r[1]);
export const JOINT_EFFORT_LIMITS = [23.7, 23.7, 45.43, 23.7, 23.7, 45.43, 23.7, 23.7, 45.43, 23.7, 23.7, 45.43];
export const JOINT_VEL_LIMITS = [30.1, 30.1, 15.7, 30.1, 30.1, 15.7, 30.1, 30.1, 15.7, 30.1, 30.1, 15.7];
export const SATURATION_EFFORT = JOINT_EFFORT_LIMITS.slice();

// DC motor (Isaac Lab DCMotor) parameters.
export const MOTOR_KP = 25.0;
export const MOTOR_KD = 0.5;

// R2 safety thresholds (afr16.constants).
export const BODY_WEIGHT_N = TOTAL_MASS_NOMINAL_KG * 9.81;
export const HARD_JOINT_LIMIT_TOL_RAD = 0.05;
export const SEVERE_BODY_CONTACT_N = 4.0 * BODY_WEIGHT_N;
export const SEVERE_LEG_CONTACT_N = 12.0 * BODY_WEIGHT_N;
export const SEVERE_IMPACT_FORCE_N = 12.0 * BODY_WEIGHT_N;
export const TORQUE_SATURATION_FRACTION = 0.98;
export const TORQUE_SATURATION_TICK_FRACTION_MAX = 0.50;
export const OUT_OF_ARENA_RADIUS_M = 9.0;
export const MIN_ROOT_HEIGHT_M = 0.01;
export const MAX_ROOT_HEIGHT_M = 2.0;
export const FLAG_NAMES = [
  "finite", "severe_base_head", "severe_leg", "severe_impact", "joint_limit",
  "out_of_arena_radius", "out_of_arena_low_z", "out_of_arena_high_z", "torque_sat_fraction",
];

// DPPC constants (v15skills.constants).
export const DPPC_L_M = 0.40;
export const DPPC_FRONT_X_M = 0.20;
export const DPPC_REAR_X_M = -0.20;
export const DPPC_H_MID_MIN = 0.190;
export const DPPC_H_MID_MAX = 0.310;
export const DPPC_PITCH_MIN_DEG = -22.0;
export const DPPC_PITCH_MAX_DEG = 35.0;
export const DPPC_H_FRONT_MIN = 0.110;
export const DPPC_H_FRONT_MAX = 0.360;
export const DPPC_H_REAR_MIN = 0.080;
export const DPPC_H_REAR_MAX = 0.330;
export const DPPC_TARGETS = {
  STAND: [0.2780, 0.2780],
  SIT: [0.3247, 0.0953],
  SNIFF: [0.1700, 0.2900],
  LOOK_UP: [0.3398, 0.2162],
  LOW: [0.2000, 0.2000],
};
export const LIMITER_VLIM_RADPS = 8.0 / 1.5;
export const LIMITER_STEP_RAD = LIMITER_VLIM_RADPS * CONTROL_DT;
export const LIMITER_TARGET_MARGIN_RAD = 0.02;
export const WALK_SLEW_LIN = 1.5;
export const WALK_SLEW_YAW = 4.0;
export const WALK_D_HALF = 0.20;
export const RECOVERY_SLEW = 0.24;
export const RECOVERY_MARGIN = 0.02;
export const DISP_SCALE_M = 0.10;
export const DISP_CLIP = 1.0;

// Geometry metrics.
export const HEAD_X_M = 0.289;
export const HEAD_Y_M = 0.0;
export const HEAD_Z_M = -0.025;
export const REAR_PIVOT_M = -0.20;
export const C15_FOOT_RADIUS_M = 0.022;

// Detector R3 constants.
export const DETECTOR = {
  control_dt_s: 0.02, max_recovering_ticks: 2000, window_observations: 101,
  joint_span_max_rad_per_joint: 0.10, tilt_max_deg: 20.0,
  lin_speed_max_mps: 0.10, ang_speed_max_radps: 0.50,
};

// Scheduler R12 configuration frozen in protocol; duplicated defaults here so
// scheduler works even if protocol omits them.
export const FALL_DETECTOR_CFG = {
  name: "recoverable_fall_orientation_loss_v1",
  tilt_candidate_deg: 55.0, native_fall_tilt_deg: 60.0, native_fall_root_h_m: 0.06,
  low_body_root_h_m: 0.08, support_lost_loaded_paws_max: 1,
  support_lost_total_foot_fraction_max: 0.35, support_lost_base_contact_n: 1.0,
  low_support_tilt_deg: 40.0, low_support_lin_speed_mps: 0.50,
  low_support_root_h_m: 0.18, debounce_ticks: 2,
  monitored_phases: ["KEEP_POSE", "WALK", "STABILIZE"],
};
export const RETRY_CFG = {
  initial_planned_recovery_count_starting_fallen: 1,
  initial_planned_recovery_count_upright: 0,
  max_retriggered_recovery_cycles: 2,
  max_total_recovery_entries_starting_fallen: 3,
  max_total_recovery_entries_upright_fall: 2,
  recovery_timeout_s: 40.0, stabilization_timeout_s: 10.0, stand_timeout_s: 8.0,
  global_sim_cap_s: 240.0, pose_stand_timeout_retries: 1,
  pose_stand_timeout_retry_policy: "On a safe non-fall STAND P4 timeout (state finite, no fatal episode flag, not falling), report the timeout explicitly and reissue STAND in the same active KEEP_POSE phase from actual state for one bounded 8 s retry; never invoke a lying-recovery actor on an upright robot; if the retry also times out, fail benignly.",
};
export const WAIT_CFG = { name: "wait_for_admissible_recovery_start_v1", max_wait_s: 3.0, max_wait_ticks: 150 };
export const P4_GUARD_CFG = {
  name: "source_v15_p4_pose_ready_v1", stand_h_front_m: 0.278, stand_h_rear_m: 0.278,
  height_abs_tol_m: 0.03, pitch_abs_tol_deg: 5.0, roll_abs_tol_deg: 5.0,
  yaw_abs_tol_deg: 5.0, root_speed_max_mps: 0.05, drift_max_m: 0.05,
  base_contact_max_n: 1.0, h_mid_min_m: 0.10, dwell_ticks: 25, timeout_s: 8.0,
  requires_all_four_paws: false,
};
export const OLD_R1_FOUR_PAW_CFG = {
  requires_all_four_paws_contact: true, pose_tolerance_height_m: 0.03,
  pose_tolerance_orient_deg: 5.0, pose_tolerance_speed_mps: 0.05,
  pose_tolerance_drift_m: 0.05, base_contact_max_n: 1.0, dwell_ticks: 50,
};
export const ARC_CFG = {
  name: "compact_timed_circle_arc_v1", window_ticks: 100, duration_s: 2.0,
  forward_vx_mps: 0.45, radius_m: 1.5, slew_lin_mps2: 1.5, slew_yaw_radps2: 4.0,
  expected_abs_yaw_rad: 0.58875, expected_path_len_m: 0.8325,
  signed_yaw_abs_tol_rad: 0.175, min_forward_displacement_m: 0.55,
  fit_radius_min_m: 0.75, fit_radius_max_m: 2.60, fit_rms_max_m: 0.30,
};
export const INPLACE_TURN_WZ_MAIN_RADPS = 0.675;
export const GLOBAL_SIM_CAP_TICKS_R12 = Math.round(RETRY_CFG.global_sim_cap_s / CONTROL_DT);

export const OUTCOME = {
  SUCCESS: "success", BENIGN_TIMEOUT: "benign_timeout_not_ready",
  RECOVERABLE_FALL: "recoverable_fall", TERMINAL_UNSAFE: "terminal_unsafe",
  NUMERICAL_INFRA: "numerical_infrastructure_error", RETRY_EXHAUSTED: "retry_limit_exhausted",
};
export const SKILL_CODE = { NONE: 0, RECOVER: 1, STABILIZE: 2, KEEP_POSE: 3, WALK: 4, END: 5, FAIL: 6, WAIT: 7 };
export const SUBPHASE_CODE = { INIT: 0, ACTIVE: 1, BRAKE: 2, PAUSE: 3, END: 4, FAILED: 5, WAIT_FOR_ADMISSIBLE_RECOVERY_START: 6, FALL_DETECTED: 7, RESUME: 8 };

// C15 target pose (v16 AFR_STABILIZE_R3/target/target_pose.json) transcribed.
export const C15_TARGET = {
  q_goal: [-0.18168596318452665, 1.3320651054382324, -2.6326045494268437,
           0.1816860394607676, 1.3320650700295324, -2.632604249633185,
           -0.17693911286273806, 1.3310627760273395, -2.6430126416801225,
           0.1769389670969236, 1.331063196210578, -2.643012238020944],
  q_cmd: [-0.25, 1.35, -2.35, 0.25, 1.35, -2.35, -0.25, 1.35, -2.35, 0.25, 1.35, -2.35],
  h_star: 0.14491406658498368,
  paw_goal: [
    [0.19170907729923134, 0.12105230286274807, -0.12272557335914952],
    [0.19170904513632897, -0.12105224635636452, -0.12272563561944679],
    [-0.1944036986863259, 0.1220104177989582, -0.1202652463966077],
    [-0.19440382556750044, -0.12201034639141348, -0.12026531957458741],
  ],
};
export const FALL_DETECTOR_CFG_LOADED = FALL_DETECTOR_CFG;
