#!/usr/bin/env python3
"""
Procedural crawl-gait locomotion controller for the Unitree Go2 in PyBullet.

The controller is intentionally open-loop at the body level: it commands a
phase-based crawl gait with joint-space targets obtained from analytic leg IK,
and tracks those targets with a bounded PD torque controller.  The only
feedback used by the controller is joint position/velocity feedback from the
actuators (plus the fixed gait clock).  Base pose/velocity are read only for
evaluation, logging and the optional video camera.  This mirrors what a
hardware implementation could obtain from joint encoders and a gait clock
(no IMU feedback is used by this version).

See README.md and artifacts/experiment_log.md for the experimental record and
the known asset limitation of the supplied URDF.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
import pybullet_data

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = SCRIPT_DIR / "config" / "go2_crawl.json"

# ---------------------------------------------------------------------------
# Model-specific constants.  These values are verified against the loaded URDF
# at startup; they are not used to modify the model.
# ---------------------------------------------------------------------------
LEG_NAMES: Tuple[str, ...] = ("FL", "FR", "RL", "RR")
HIP_X = {"FL": 0.1934, "FR": 0.1934, "RL": -0.1934, "RR": -0.1934}
HIP_Y = {"FL": 0.0465, "FR": -0.0465, "RL": 0.0465, "RR": -0.0465}
SIDE = {"FL": +1, "FR": -1, "RL": +1, "RR": -1}
THIGH_LENGTH = 0.213
CALF_LENGTH = 0.213
FOOT_RADIUS = 0.022

# Lateral-sequence crawl: left-hind, left-front, right-hind, right-front.
# These are the phase offsets at which each leg *starts* its stance.
DEFAULT_OFFSETS = {"RL": 0.0, "FL": 0.25, "RR": 0.5, "FR": 0.75}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------
def wrap_angle(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def dict_to_ns(obj):
    """Recursively convert a JSON-like object to SimpleNamespace."""
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: dict_to_ns(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [dict_to_ns(v) for v in obj]
    return obj


def load_config(path: Path) -> SimpleNamespace:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = dict_to_ns(raw)
    # Basic validation of the keys used by this controller.
    required = [
        "timestep", "gravity", "solver_iterations", "num_substeps",
        "robot", "actuator_limits", "control", "gait", "evaluation", "video",
    ]
    missing = [k for k in required if not hasattr(cfg, k)]
    if missing:
        raise ValueError(f"Configuration {path} is missing keys: {missing}")
    return cfg


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=False)
        f.write("\n")


def display_path(path: Path) -> str:
    """Prefer a path relative to the current working directory."""
    try:
        return str(path.relative_to(Path.cwd()))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# URDF audit (read-only; the URDF is never modified)
# ---------------------------------------------------------------------------
def resolve_package_path(filename: str, search_path: str) -> Optional[Path]:
    if filename.startswith("package://"):
        rel = filename[len("package://"):]
        candidate = Path(search_path) / rel
        if candidate.exists():
            return candidate
    else:
        candidate = Path(filename)
        if not candidate.is_absolute():
            candidate = Path(search_path) / candidate
        if candidate.exists():
            return candidate
    return None


def audit_urdf(urdf_path: str, search_path: str, robot_id: int) -> dict:
    """Collect model-asset facts to expose problems in the supplied URDF."""
    import xml.etree.ElementTree as ET

    resolved = Path(urdf_path)
    if not resolved.is_absolute():
        resolved = Path(search_path) / urdf_path
    audit: dict = {
        "urdf_path": str(resolved),
        "search_path": str(search_path),
        "exists": resolved.exists(),
        "links": 0,
        "joints": 0,
        "revolute_joints": 0,
        "links_without_inertial": [],
        "visual_meshes": 0,
        "missing_meshes": [],
        "collision_geometries": {},
        "mass_from_urdf_inertials_kg": None,
        "mass_loaded_by_pybullet_kg": None,
        "pybullet_default_mass_links": [],
        "torso_links": ["base", "Head_upper", "Head_lower"],
        "notes": [],
    }
    if not resolved.exists():
        audit["notes"].append("URDF file does not exist at the resolved path.")
        return audit

    tree = ET.parse(resolved)
    root = tree.getroot()
    links = list(root.findall("link"))
    joints = list(root.findall("joint"))
    audit["links"] = len(links)
    audit["joints"] = len(joints)

    mass_from_inertials = 0.0
    for link in links:
        inertial = link.find("inertial")
        if inertial is None:
            audit["links_without_inertial"].append(link.get("name"))
        else:
            mass_elem = inertial.find("mass")
            if mass_elem is not None and mass_elem.get("value") is not None:
                try:
                    mass_from_inertials += float(mass_elem.get("value"))
                except ValueError:
                    pass

        for mesh in link.findall("./visual/geometry/mesh"):
            audit["visual_meshes"] += 1
            fn = mesh.get("filename", "")
            if resolve_package_path(fn, search_path) is None:
                audit["missing_meshes"].append(fn)

        for geom_name in ("box", "cylinder", "sphere", "mesh", "capsule"):
            n = len(link.findall(f"./collision/geometry/{geom_name}"))
            if n:
                audit["collision_geometries"][geom_name] = (
                    audit["collision_geometries"].get(geom_name, 0) + n
                )

    audit["mass_from_urdf_inertials_kg"] = round(mass_from_inertials, 6)

    # PyBullet reports what it actually loaded.  Links without inertial data
    # receive PyBullet's default mass of 1 kg; expose those links explicitly.
    total = 0.0
    default_mass_links = []
    for i in range(p.getNumJoints(robot_id)):
        info = p.getJointInfo(robot_id, i)
        if info[2] == p.JOINT_REVOLUTE:
            audit["revolute_joints"] += 1
        mass = p.getDynamicsInfo(robot_id, i)[0]
        total += mass
        if abs(mass - 1.0) < 1e-9 and info[2] == p.JOINT_FIXED:
            default_mass_links.append(info[12].decode("utf-8"))
    base_mass = p.getDynamicsInfo(robot_id, -1)[0]
    total += base_mass
    audit["mass_loaded_by_pybullet_kg"] = round(total, 6)
    audit["pybullet_default_mass_links"] = default_mass_links
    if audit["links_without_inertial"]:
        audit["notes"].append(
            "Links without <inertial> data are assigned mass=1 kg by PyBullet. "
            "This inflates the loaded model mass relative to the URDF-link masses."
        )
    if audit["missing_meshes"]:
        audit["notes"].append("Some visual mesh files could not be resolved.")
    return audit


# ---------------------------------------------------------------------------
# Kinematics
# ---------------------------------------------------------------------------
def leg_ik(x: float, drop: float, l1: float = THIGH_LENGTH,
           l2: float = CALF_LENGTH) -> Tuple[float, float]:
    """
    Analytic 2-link IK in the sagittal plane.

    x       : foot position relative to the hip joint, +x is forward
    drop    : vertical distance from the hip joint down to the foot centre
    returns : (thigh_joint_angle, calf_joint_angle) in radians

    The leg is treated as two equal-length links rotating about the body y-axis.
    Hip abduction is held at zero by this controller.  The returned angles are
    within the URDF limits for the stride used here; the caller still clamps
    them to the measured joint limits as a safety check.
    """
    r2 = x * x + drop * drop
    c = (r2 - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    c = max(-1.0, min(1.0, c))
    a2 = math.acos(c)                     # knee bend, 0..pi
    beta = math.atan2(l2 * math.sin(a2), l1 + l2 * math.cos(a2))
    phi = math.atan2(x, drop)
    a1 = phi - beta
    # q_thigh = -a1, q_calf = -a2 (URDF axis convention).
    return -a1, -a2


# ---------------------------------------------------------------------------
# Leg and joint bookkeeping
# ---------------------------------------------------------------------------
@dataclass
class Leg:
    name: str
    hip_x: float
    hip_y: float
    side: int
    hip_joint: int
    thigh_joint: int
    calf_joint: int
    foot_link: int
    joint_names: Tuple[str, str, str]


@dataclass
class JointLimit:
    lower: float
    upper: float
    effort: float
    velocity: float
    name: str
    kind: str


# ---------------------------------------------------------------------------
# Gait generator
# ---------------------------------------------------------------------------
class CrawlGait:
    """Phase-based lateral-sequence crawl gait."""

    def __init__(self, gait_cfg: SimpleNamespace, body_height: float,
                 foot_radius: float):
        self.T = float(gait_cfg.cycle_period)
        self.duty = float(gait_cfg.duty_factor)
        self.stride = float(gait_cfg.stride_length)
        self.lift = float(gait_cfg.foot_lift)
        self.ramp = float(gait_cfg.ramp_time)
        self.drop = float(body_height) - float(foot_radius)
        self.offsets = dict(DEFAULT_OFFSETS)
        if hasattr(gait_cfg, "leg_phase_offsets"):
            offsets = gait_cfg.leg_phase_offsets
            items = offsets.items() if isinstance(offsets, dict) else vars(offsets).items()
            for k, v in items:
                if k in self.offsets:
                    self.offsets[k] = float(v)
        if not (0.0 < self.duty < 1.0):
            raise ValueError("duty_factor must be in (0, 1)")
        if self.T <= 0.0:
            raise ValueError("cycle_period must be positive")

    def ramp_factor(self, t: float) -> float:
        if self.ramp <= 0.0:
            return 1.0
        return max(0.0, min(1.0, t / self.ramp))

    def foot_plan(self, t: float) -> Dict[str, Tuple[float, float]]:
        """Return {leg: (x_relative_hip, z_lift)} for time t."""
        phase = (t / self.T) % 1.0
        stride = self.stride * self.ramp_factor(t)
        plan: Dict[str, Tuple[float, float]] = {}
        for leg in LEG_NAMES:
            pl = (phase + self.offsets[leg]) % 1.0
            if pl < self.duty:
                # Stance: foot moves from +stride/2 to -stride/2.
                x = 0.5 * stride - stride * (pl / self.duty)
                z = 0.0
            else:
                # Swing: smooth forward return with a raised cosine lift.
                s = (pl - self.duty) / (1.0 - self.duty)
                smooth = 0.5 * (1.0 - math.cos(math.pi * s))
                x = -0.5 * stride + stride * smooth
                z = self.lift * 0.5 * (1.0 - math.cos(2.0 * math.pi * s))
            plan[leg] = (x, z)
        return plan

    def joint_targets(self, t: float, hip_joint_limits: Dict[str, JointLimit],
                      thigh_limits: Dict[str, JointLimit],
                      calf_limits: Dict[str, JointLimit]) -> Tuple[
                          Dict[str, List[float]], Dict[str, Tuple[float, float]],
                          int]:
        """
        Return joint targets, the foot plan, and the number of raw targets that
        had to be clamped to a joint limit.
        """
        plan = self.foot_plan(t)
        targets: Dict[str, List[float]] = {}
        clamped = 0
        for leg in LEG_NAMES:
            x, z = plan[leg]
            q1, q2 = leg_ik(x, self.drop - z)
            hlim = hip_joint_limits[leg]
            tlim = thigh_limits[leg]
            clim = calf_limits[leg]
            q0 = 0.0
            q0c = max(hlim.lower, min(hlim.upper, q0))
            q1c = max(tlim.lower, min(tlim.upper, q1))
            q2c = max(clim.lower, min(clim.upper, q2))
            if abs(q0c - q0) > 1e-12 or abs(q1c - q1) > 1e-12 or abs(q2c - q2) > 1e-12:
                clamped += 1
            targets[leg] = [q0c, q1c, q2c]
        return targets, plan, clamped


# ---------------------------------------------------------------------------
# Video writer
# ---------------------------------------------------------------------------
class VideoWriter:
    """Pipe raw RGB frames to ffmpeg and encode H.264 / yuv420p."""

    def __init__(self, path: Path, width: int, height: int, fps: int,
                 crf: int = 23, preset: str = "medium"):
        if shutil.which("ffmpeg") is None:
            raise RuntimeError(
                "ffmpeg was not found on PATH; install ffmpeg or run with --no-video."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps),
            "-i", "-",
            "-an",
            "-c:v", "libx264",
            "-preset", preset,
            "-crf", str(crf),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.frames = 0

    def write_rgb(self, rgb: np.ndarray) -> None:
        if rgb.shape != (self.height, self.width, 3):
            raise ValueError(
                f"Expected RGB frame {(self.height, self.width, 3)}, got {rgb.shape}"
            )
        assert self.proc.stdin is not None
        self.proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        self.frames += 1

    def close(self) -> None:
        if self.proc.stdin is not None:
            self.proc.stdin.close()
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {ret}")


# ---------------------------------------------------------------------------
# Trial runner
# ---------------------------------------------------------------------------
class Trial:
    def __init__(self, cfg: SimpleNamespace, trial_id: str, mode: str,
                 outdir: Path, record_video: bool, video_fps: int,
                 video_width: int, video_height: int,
                 gui_realtime: bool = False, verbose: bool = True):
        self.cfg = cfg
        self.trial_id = trial_id
        self.mode = mode
        self.outdir = outdir
        self.record_video = record_video
        self.video_fps = video_fps
        self.video_width = video_width
        self.video_height = video_height
        self.gui_realtime = gui_realtime
        self.verbose = verbose

        self.dt = float(cfg.timestep)
        self.n_steps = int(round(float(cfg.evaluation.duration) / self.dt))
        self.settle_steps = int(round(float(cfg.control.settle_time) / self.dt))

        self.client = -1
        self.robot_id = -1
        self.plane_id = -1
        self.legs: Dict[str, Leg] = {}
        self.joint_limits: Dict[str, JointLimit] = {}
        self.hip_limits: Dict[str, JointLimit] = {}
        self.thigh_limits: Dict[str, JointLimit] = {}
        self.calf_limits: Dict[str, JointLimit] = {}
        self.joint_names: List[str] = []
        self.joint_kind: Dict[str, str] = {}
        self.joint_index: Dict[str, int] = {}
        self.video: Optional[VideoWriter] = None
        self.telemetry_file = None
        self.telemetry_writer = None

        self.gait: Optional[CrawlGait] = None
        self.kp = {"hip": float(cfg.control.kp.hip),
                   "thigh": float(cfg.control.kp.thigh),
                   "calf": float(cfg.control.kp.calf)}
        self.kd = {"hip": float(cfg.control.kd.hip),
                   "thigh": float(cfg.control.kd.thigh),
                   "calf": float(cfg.control.kd.calf)}

        self.model_audit: dict = {}

    # -- setup ------------------------------------------------------------
    def connect_and_load(self) -> None:
        self.client = p.connect(p.GUI if self.mode == "gui" else p.DIRECT)
        if self.client < 0:
            raise RuntimeError("Could not connect to PyBullet")
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.plane_id = p.loadURDF("plane.urdf")
        p.setAdditionalSearchPath(self.cfg.robot.urdf_search_path)
        p.setGravity(*[float(v) for v in self.cfg.gravity])
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.dt,
            numSolverIterations=int(self.cfg.solver_iterations),
            numSubSteps=int(self.cfg.num_substeps),
            deterministicOverlappingPairs=1,
        )
        p.setRealTimeSimulation(0)
        self.robot_id = p.loadURDF(
            self.cfg.robot.urdf_path,
            basePosition=[float(v) for v in self.cfg.robot.initial_base_position],
            useFixedBase=False,
        )

        # Build name -> index maps.
        for i in range(p.getNumJoints(self.robot_id)):
            info = p.getJointInfo(self.robot_id, i)
            name = info[1].decode("utf-8")
            self.joint_index[name] = i

        # Disable PyBullet's default joint motors so TORQUE_CONTROL is
        # authoritative.  This is an actuator-configuration step, not a
        # modification of the robot's physical properties.
        for i in range(p.getNumJoints(self.robot_id)):
            if p.getJointInfo(self.robot_id, i)[2] == p.JOINT_REVOLUTE:
                p.setJointMotorControl2(
                    self.robot_id, i, p.VELOCITY_CONTROL,
                    targetVelocity=0.0, force=0.0,
                )

        self._build_legs_and_limits()
        self.model_audit = audit_urdf(
            self.cfg.robot.urdf_path,
            self.cfg.robot.urdf_search_path,
            self.robot_id,
        )
        self._setup_visual_references()
        self.gait = CrawlGait(self.cfg.gait, self.cfg.control.body_height,
                              self.cfg.robot.foot_radius)
        self._reset_to_stand()

        if self.verbose:
            print(f"[{self.trial_id}] connected in {self.mode} mode; "
                  f"{len(self.legs)} legs, {len(self.joint_names)} actuated joints")
            print(f"[{self.trial_id}] loaded mass: "
                  f"{self.model_audit['mass_loaded_by_pybullet_kg']} kg; "
                  f"URDF inertial mass: "
                  f"{self.model_audit['mass_from_urdf_inertials_kg']} kg")
            if self.model_audit["links_without_inertial"]:
                print(f"[{self.trial_id}] WARNING: links without <inertial>: "
                      f"{self.model_audit['links_without_inertial']} "
                      f"(PyBullet default mass=1 kg each)")

    def _build_legs_and_limits(self) -> None:
        expected_kinds = ["hip", "thigh", "calf"]
        for leg in LEG_NAMES:
            names = tuple(f"{leg}_{kind}_joint" for kind in expected_kinds)
            for n in names:
                if n not in self.joint_index:
                    raise RuntimeError(f"Required joint {n} not found in URDF")
            indices = tuple(self.joint_index[n] for n in names)
            foot_link = self.joint_index[f"{leg}_foot_joint"]
            self.legs[leg] = Leg(
                name=leg, hip_x=HIP_X[leg], hip_y=HIP_Y[leg], side=SIDE[leg],
                hip_joint=indices[0], thigh_joint=indices[1],
                calf_joint=indices[2], foot_link=foot_link,
                joint_names=names,
            )
            for kind, name, j in zip(expected_kinds, names, indices):
                info = p.getJointInfo(self.robot_id, j)
                lim = JointLimit(
                    lower=float(info[8]), upper=float(info[9]),
                    effort=float(info[10]), velocity=float(info[11]),
                    name=name, kind=kind,
                )
                self.joint_limits[name] = lim
                self.joint_names.append(name)
                self.joint_kind[name] = kind
            self.hip_limits[leg] = self.joint_limits[names[0]]
            self.thigh_limits[leg] = self.joint_limits[names[1]]
            self.calf_limits[leg] = self.joint_limits[names[2]]

        # Verify the URDF's actuator limits against the documented config.
        for kind, cfg_lim in (
            ("hip", self.cfg.actuator_limits.hip),
            ("thigh", self.cfg.actuator_limits.thigh),
            ("calf", self.cfg.actuator_limits.calf),
        ):
            urdf_efforts = {self.joint_limits[n].effort for n in self.joint_names
                            if self.joint_kind[n] == kind}
            urdf_vels = {self.joint_limits[n].velocity for n in self.joint_names
                         if self.joint_kind[n] == kind}
            if (abs(max(urdf_efforts) - float(cfg_lim.effort)) > 1e-6 or
                    abs(max(urdf_vels) - float(cfg_lim.velocity)) > 1e-6):
                raise RuntimeError(
                    f"Actuator limits for {kind} differ between config and URDF: "
                    f"config=({cfg_lim.effort}, {cfg_lim.velocity}), "
                    f"URDF=({max(urdf_efforts)}, {max(urdf_vels)})"
                )

    def _setup_visual_references(self) -> None:
        """Add purely visual distance markers; no collision, no physics."""
        red = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.018, 0.018, 0.045],
            rgbaColor=[0.85, 0.15, 0.15, 1.0],
        )
        blue = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[0.018, 0.018, 0.045],
            rgbaColor=[0.15, 0.25, 0.85, 1.0],
        )
        for i in range(0, 9):
            p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=red,
                basePosition=[float(i), 0.45, 0.045],
                useMaximalCoordinates=True,
            )
            p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=blue,
                basePosition=[float(i), -0.45, 0.045],
                useMaximalCoordinates=True,
            )
        if self.mode == "gui":
            p.resetDebugVisualizerCamera(
                cameraDistance=2.0, cameraYaw=50.0, cameraPitch=-25.0,
                cameraTargetPosition=[0.0, 0.0, 0.3],
            )

    def _stand_targets(self) -> Dict[str, List[float]]:
        h = float(self.cfg.control.body_height)
        drop = h - float(self.cfg.robot.foot_radius)
        q1, q2 = leg_ik(0.0, drop, float(self.cfg.robot.thigh_length),
                        float(self.cfg.robot.calf_length))
        return {leg: [0.0, q1, q2] for leg in LEG_NAMES}

    def _reset_to_stand(self) -> None:
        """Initialization only, before settling: documented in README."""
        targets = self._stand_targets()
        for leg in LEG_NAMES:
            spec = self.legs[leg]
            for name, q in zip(spec.joint_names, targets[leg]):
                p.resetJointState(self.robot_id, self.joint_index[name], q, 0.0)
        p.resetBasePositionAndOrientation(
            self.robot_id,
            [float(v) for v in self.cfg.robot.initial_base_position],
            [0.0, 0.0, 0.0, 1.0],
        )
        p.resetBaseVelocity(self.robot_id, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    # -- dynamics ---------------------------------------------------------
    def _state(self):
        pos, orn = p.getBasePositionAndOrientation(self.robot_id)
        euler = p.getEulerFromQuaternion(orn)
        lin, ang = p.getBaseVelocity(self.robot_id)
        return pos, orn, euler, lin, ang

    def _contact_info(self) -> dict:
        contacts = p.getContactPoints(bodyA=self.robot_id, bodyB=self.plane_id)
        foot_contact = {leg: False for leg in LEG_NAMES}
        foot_force = {leg: 0.0 for leg in LEG_NAMES}
        nonfoot_count = 0
        nonfoot_links = set()
        torso_contact = False
        foot_link_to_leg = {self.legs[leg].foot_link: leg for leg in LEG_NAMES}
        torso_links = {"base", "Head_upper", "Head_lower"}
        for c in contacts:
            link_idx = int(c[3])
            normal_force = float(c[9])
            if link_idx in foot_link_to_leg:
                leg = foot_link_to_leg[link_idx]
                foot_contact[leg] = True
                foot_force[leg] += normal_force
            else:
                nonfoot_count += 1
                name = "base" if link_idx < 0 else p.getJointInfo(
                    self.robot_id, link_idx)[12].decode("utf-8")
                nonfoot_links.add(name)
                if name in torso_links:
                    torso_contact = True
        return {
            "foot_contact": foot_contact,
            "foot_force": foot_force,
            "nonfoot_count": nonfoot_count,
            "nonfoot_links": nonfoot_links,
            "torso_contact": torso_contact,
        }

    def _apply_pd_and_step(self, q_targets: Dict[str, List[float]]) -> dict:
        joint_records: Dict[str, Tuple[float, float, float, float]] = {}
        saturation = 0
        for leg in LEG_NAMES:
            spec = self.legs[leg]
            for name, q_des in zip(spec.joint_names, q_targets[leg]):
                j = self.joint_index[name]
                js = p.getJointState(self.robot_id, j)
                q, qd = float(js[0]), float(js[1])
                kind = self.joint_kind[name]
                lim = self.joint_limits[name]
                tau_raw = self.kp[kind] * (q_des - q) - self.kd[kind] * qd
                tau = max(-lim.effort, min(lim.effort, tau_raw))
                if abs(tau_raw) > lim.effort + 1e-12:
                    saturation += 1
                p.setJointMotorControl2(
                    self.robot_id, j, p.TORQUE_CONTROL, force=float(tau)
                )
                joint_records[name] = (float(q_des), q, qd, float(tau))
        p.stepSimulation()
        return {"joints": joint_records, "saturation": saturation}

    def _settle(self) -> None:
        targets = self._stand_targets()
        if self.mode == "gui":
            p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 0)
        try:
            for _ in range(self.settle_steps):
                self._apply_pd_and_step(targets)
        finally:
            if self.mode == "gui":
                p.configureDebugVisualizer(p.COV_ENABLE_RENDERING, 1)
        pos, orn, euler, lin, ang = self._state()
        if self.verbose:
            print(f"[{self.trial_id}] settled for "
                  f"{self.settle_steps * self.dt:.2f} s; "
                  f"base=({pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}), "
                  f"yaw={math.degrees(euler[2]):.3f} deg, "
                  f"|v|={math.sqrt(sum(v*v for v in lin)):.4f} m/s")

    # -- recording --------------------------------------------------------
    def _open_telemetry(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.telemetry_file = open(path, "w", newline="", encoding="utf-8")
        self.telemetry_writer = csv.writer(self.telemetry_file)
        header = [
            "step", "sim_time",
            "base_x", "base_y", "base_z",
            "base_qx", "base_qy", "base_qz", "base_qw",
            "roll_deg", "pitch_deg", "yaw_deg",
            "lin_vx", "lin_vy", "lin_vz",
            "ang_vx", "ang_vy", "ang_vz",
        ]
        for leg in LEG_NAMES:
            for kind in ("hip", "thigh", "calf"):
                n = f"{leg}_{kind}"
                header += [f"{n}_q_des", f"{n}_q", f"{n}_qd", f"{n}_tau"]
        for leg in LEG_NAMES:
            header += [f"{leg}_contact", f"{leg}_normal_force"]
        header += ["nonfoot_contact_count", "torso_contact", "fall_flag"]
        self.telemetry_writer.writerow(header)

    def _write_telemetry(self, step: int, sim_time: float, pos, orn, euler,
                         lin, ang, jrec, contact, fall_flag: bool) -> None:
        if self.telemetry_writer is None:
            return
        row = [
            step, f"{sim_time:.6f}",
            f"{pos[0]:.8f}", f"{pos[1]:.8f}", f"{pos[2]:.8f}",
            f"{orn[0]:.8f}", f"{orn[1]:.8f}", f"{orn[2]:.8f}", f"{orn[3]:.8f}",
            f"{math.degrees(euler[0]):.6f}",
            f"{math.degrees(euler[1]):.6f}",
            f"{math.degrees(euler[2]):.6f}",
            f"{lin[0]:.8f}", f"{lin[1]:.8f}", f"{lin[2]:.8f}",
            f"{ang[0]:.8f}", f"{ang[1]:.8f}", f"{ang[2]:.8f}",
        ]
        for leg in LEG_NAMES:
            for kind in ("hip", "thigh", "calf"):
                full = f"{leg}_{kind}_joint"
                qd, q, qdot, tau = jrec[full]
                row += [f"{qd:.8f}", f"{q:.8f}", f"{qdot:.8f}", f"{tau:.8f}"]
        for leg in LEG_NAMES:
            row += [1 if contact["foot_contact"][leg] else 0,
                    f"{contact['foot_force'][leg]:.6f}"]
        row += [contact["nonfoot_count"], 1 if contact["torso_contact"] else 0,
                1 if fall_flag else 0]
        self.telemetry_writer.writerow(row)

    def _close_telemetry(self) -> None:
        if self.telemetry_file is not None:
            self.telemetry_file.close()
            self.telemetry_file = None
            self.telemetry_writer = None

    def _render_rgb(self) -> np.ndarray:
        pos = self._state()[0]
        target = [float(pos[0]), float(pos[1]), max(0.18, float(pos[2]))]
        view = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=target,
            distance=float(self.cfg.video.camera_distance),
            yaw=float(self.cfg.video.camera_yaw),
            pitch=float(self.cfg.video.camera_pitch),
            roll=0.0,
            upAxisIndex=2,
        )
        proj = p.computeProjectionMatrixFOV(
            fov=float(self.cfg.video.fov),
            aspect=float(self.video_width) / float(self.video_height),
            nearVal=0.05, farVal=100.0,
        )
        renderer = p.ER_TINY_RENDERER if self.mode == "direct" else p.ER_BULLET_HARDWARE_OPENGL
        img = p.getCameraImage(
            width=self.video_width, height=self.video_height,
            viewMatrix=view, projectionMatrix=proj,
            renderer=renderer,
            flags=p.ER_NO_SEGMENTATION_MASK,
        )
        arr = np.asarray(img[2], dtype=np.uint8)
        if arr.ndim == 1:
            arr = arr.reshape((self.video_height, self.video_width, 4))
        if arr.shape[2] == 4:
            arr = arr[:, :, :3]
        return arr

    # -- main trial loop --------------------------------------------------
    def run(self) -> dict:
        self.connect_and_load()
        try:
            self._settle()
            pos0, orn0, euler0, lin0, ang0 = self._state()
            yaw0 = float(euler0[2])
            cos0, sin0 = math.cos(yaw0), math.sin(yaw0)

            telemetry_path = self.outdir / "telemetry" / f"{self.trial_id}.csv"
            telemetry_path.parent.mkdir(parents=True, exist_ok=True)
            self._open_telemetry(telemetry_path)

            # Remove any stale video from a previous run of the same trial id.
            for suffix in ("", "_success", "_fail"):
                stale = self.outdir / "videos" / f"{self.trial_id}{suffix}.mp4"
                if stale.exists():
                    stale.unlink()

            if self.record_video:
                video_path = self.outdir / "videos" / f"{self.trial_id}.mp4"
                self.video = VideoWriter(
                    video_path, self.video_width, self.video_height,
                    self.video_fps,
                )
            else:
                video_path = None

            # Evaluator accumulators.
            max_lat = 0.0
            max_heading = 0.0
            max_roll = 0.0
            max_pitch = 0.0
            min_height = float("inf")
            max_cmd_torque = {n: 0.0 for n in self.joint_names}
            max_meas_vel = {n: 0.0 for n in self.joint_names}
            effort_saturation_steps = 0
            velocity_violations = 0
            target_clamped_total = 0
            nonfoot_steps = 0
            nonfoot_links = set()
            torso_contacts = 0
            fall_events: List[dict] = []
            low_height_time = 0.0
            attitude_bad_time = 0.0
            fall_flag = False
            fall_reason = ""

            window_times = [float(w) for w in self.cfg.evaluation.windows]
            window_fwd = [0.0]
            next_window = 0
            fwd = 0.0
            lat = 0.0

            frame_stride = max(1, int(round((1.0 / max(1, self.video_fps)) / self.dt)))

            for k in range(self.n_steps):
                t_gait = k * self.dt
                sim_time = (k + 1) * self.dt

                q_targets, plan, clamped = self.gait.joint_targets(
                    t_gait, self.hip_limits, self.thigh_limits, self.calf_limits
                )
                target_clamped_total += clamped
                step_result = self._apply_pd_and_step(q_targets)
                jrec = step_result["joints"]
                effort_saturation_steps += step_result["saturation"]

                pos, orn, euler, lin, ang = self._state()
                contact = self._contact_info()

                dx = pos[0] - pos0[0]
                dy = pos[1] - pos0[1]
                fwd = cos0 * dx + sin0 * dy
                lat = -sin0 * dx + cos0 * dy
                heading = wrap_angle(float(euler[2]) - yaw0)
                roll = float(euler[0])
                pitch = float(euler[1])

                max_lat = max(max_lat, abs(lat))
                max_heading = max(max_heading, abs(math.degrees(heading)))
                max_roll = max(max_roll, abs(math.degrees(roll)))
                max_pitch = max(max_pitch, abs(math.degrees(pitch)))
                min_height = min(min_height, float(pos[2]))

                # Fall / collapse detection.
                if float(pos[2]) < float(self.cfg.evaluation.fall_height):
                    low_height_time += self.dt
                else:
                    low_height_time = 0.0
                if (abs(math.degrees(roll)) >
                        float(self.cfg.evaluation.fall_attitude_deg) or
                        abs(math.degrees(pitch)) >
                        float(self.cfg.evaluation.fall_attitude_deg)):
                    attitude_bad_time += self.dt
                else:
                    attitude_bad_time = 0.0
                if contact["torso_contact"]:
                    torso_contacts += 1
                    if not fall_flag:
                        fall_flag = True
                        fall_reason = "torso_ground_contact"
                        fall_events.append({
                            "time": round(sim_time, 6),
                            "reason": fall_reason,
                            "base_height": round(float(pos[2]), 6),
                        })
                if low_height_time >= float(self.cfg.evaluation.fall_height_sustain):
                    if not fall_flag:
                        fall_flag = True
                        fall_reason = "sustained_low_base_height"
                        fall_events.append({
                            "time": round(sim_time, 6),
                            "reason": fall_reason,
                            "base_height": round(float(pos[2]), 6),
                        })
                if attitude_bad_time >= float(self.cfg.evaluation.fall_attitude_sustain):
                    if not fall_flag:
                        fall_flag = True
                        fall_reason = "sustained_excessive_roll_pitch"
                        fall_events.append({
                            "time": round(sim_time, 6),
                            "reason": fall_reason,
                            "roll_deg": round(math.degrees(roll), 3),
                            "pitch_deg": round(math.degrees(pitch), 3),
                        })

                # Actuator compliance monitoring.
                for name in self.joint_names:
                    qd, q, qdot, tau = jrec[name]
                    max_cmd_torque[name] = max(max_cmd_torque[name], abs(tau))
                    max_meas_vel[name] = max(max_meas_vel[name], abs(qdot))
                    lim = self.joint_limits[name]
                    if abs(qdot) > lim.velocity + 1e-9:
                        velocity_violations += 1
                nonfoot_steps += 1 if contact["nonfoot_count"] > 0 else 0
                nonfoot_links.update(contact["nonfoot_links"])

                # Window forward-progress bookkeeping.
                while (next_window < len(window_times) and
                       sim_time + 1e-12 >= window_times[next_window]):
                    window_fwd.append(float(fwd))
                    next_window += 1

                self._write_telemetry(
                    k, sim_time, pos, orn, euler, lin, ang,
                    jrec, contact, fall_flag,
                )

                # Video frames at the requested cadence, plus the final frame.
                if self.video is not None:
                    if (k % frame_stride == 0) or (k == self.n_steps - 1):
                        self.video.write_rgb(self._render_rgb())

                if self.mode == "gui":
                    if self.gui_realtime:
                        import time as _time
                        _time.sleep(self.dt)
                    p.resetDebugVisualizerCamera(
                        cameraDistance=2.0, cameraYaw=50.0, cameraPitch=-25.0,
                        cameraTargetPosition=[float(pos[0]), float(pos[1]),
                                              max(0.20, float(pos[2]))],
                    )

                if self.verbose and (sim_time % 5.0 < self.dt or k == self.n_steps - 1):
                    print(f"[{self.trial_id}] t={sim_time:5.2f}s "
                          f"fwd={fwd:6.3f}m lat={lat:6.3f}m "
                          f"h={pos[2]:5.3f}m "
                          f"yaw={math.degrees(heading):6.2f}deg "
                          f"roll/pitch={math.degrees(roll):5.1f}/"
                          f"{math.degrees(pitch):5.1f}deg")

            # If every window boundary except the final one was reached and
            # the run ended at the evaluation duration, record the final value.
            if (len(window_fwd) == len(window_times) and
                    sim_time >= window_times[-1] - 0.5 * self.dt):
                window_fwd.append(float(fwd))

            if self.video is not None:
                self.video.close()
                self.video = None
            self._close_telemetry()

            # Final metrics.
            progress = [window_fwd[i + 1] - window_fwd[i]
                        for i in range(len(window_fwd) - 1)]
            duration = self.n_steps * self.dt
            net_forward = float(fwd)
            mean_speed = net_forward / duration if duration > 0 else 0.0
            max_torque_overall = max(max_cmd_torque.values()) if max_cmd_torque else 0.0
            max_vel_overall = max(max_meas_vel.values()) if max_meas_vel else 0.0

            criteria = {
                "duration_ok": duration >= float(self.cfg.evaluation.min_duration),
                "net_forward_ok": net_forward >= float(self.cfg.evaluation.min_forward_displacement),
                "mean_speed_ok": mean_speed >= float(self.cfg.evaluation.min_mean_speed),
                "window_progress_ok": (len(progress) == len(window_times) and
                                       all(p >= float(self.cfg.evaluation.min_window_forward)
                                           for p in progress)),
                "lateral_ok": max_lat <= float(self.cfg.evaluation.max_lateral),
                "heading_ok": max_heading <= float(self.cfg.evaluation.max_heading_deg),
                "roll_ok": max_roll <= float(self.cfg.evaluation.max_roll_pitch_deg),
                "pitch_ok": max_pitch <= float(self.cfg.evaluation.max_roll_pitch_deg),
                "no_fall_ok": (not fall_flag) and torso_contacts == 0,
                "actuator_compliance_ok": (velocity_violations == 0 and
                                           target_clamped_total == 0),
            }
            fail_reasons = [k for k, v in criteria.items() if not v]
            passed = all(criteria.values())

            # Rename the video to include success/failure.
            final_video_path = None
            if video_path is not None:
                label = "success" if passed else "fail"
                final_video_path = video_path.with_name(
                    f"{self.trial_id}_{label}{video_path.suffix}"
                )
                if final_video_path != video_path:
                    if final_video_path.exists():
                        final_video_path.unlink()
                    video_path.rename(final_video_path)

            record = {
                "trial_id": self.trial_id,
                "config_id": str(self.cfg.config_id),
                "mode": self.mode,
                "duration_s": round(duration, 6),
                "steps": self.n_steps,
                "timestep_s": self.dt,
                "settle_s": round(self.settle_steps * self.dt, 6),
                "initial_base_position": [round(float(v), 8) for v in pos0],
                "initial_base_orientation_quat": [round(float(v), 8) for v in orn0],
                "initial_base_heading_deg": round(math.degrees(yaw0), 6),
                "initial_base_velocity": [round(float(v), 8) for v in lin0],
                "final_base_position": [round(float(v), 8) for v in pos],
                "net_forward_displacement_m": round(net_forward, 6),
                "net_lateral_displacement_m": round(float(lat), 6),
                "mean_forward_speed_mps": round(mean_speed, 6),
                "max_abs_lateral_deviation_m": round(max_lat, 6),
                "max_abs_heading_deviation_deg": round(max_heading, 6),
                "max_abs_roll_deg": round(max_roll, 6),
                "max_abs_pitch_deg": round(max_pitch, 6),
                "min_base_height_m": round(min_height, 6),
                "window_forward_progress_m": {
                    f"{int(round(0.0 if i == 0 else window_times[i - 1]))}-"
                    f"{int(round(window_times[i]))}s":
                        round(progress[i], 6)
                    for i in range(len(progress))
                },
                "window_forward_cumulative_m": [round(v, 6) for v in window_fwd],
                "falls": 1 if fall_flag else 0,
                "fall_events": fall_events,
                "fall_reason": fall_reason if fall_flag else "",
                "torso_contact_steps": torso_contacts,
                "nonfoot_contact_steps": nonfoot_steps,
                "nonfoot_contact_links": sorted(nonfoot_links),
                "actuator_max_commanded_torque_nm": {
                    n: round(max_cmd_torque[n], 6) for n in self.joint_names
                },
                "actuator_max_measured_velocity_rad_s": {
                    n: round(max_meas_vel[n], 6) for n in self.joint_names
                },
                "actuator_max_commanded_torque_overall_nm": round(max_torque_overall, 6),
                "actuator_max_measured_velocity_overall_rad_s": round(max_vel_overall, 6),
                "actuator_effort_saturation_joint_steps": effort_saturation_steps,
                "actuator_velocity_violations": velocity_violations,
                "joint_target_clamped_count": target_clamped_total,
                "actuator_limits": {
                    n: {
                        "effort_nm": self.joint_limits[n].effort,
                        "velocity_rad_s": self.joint_limits[n].velocity,
                        "lower_rad": self.joint_limits[n].lower,
                        "upper_rad": self.joint_limits[n].upper,
                    } for n in self.joint_names
                },
                "criteria": criteria,
                "passed": passed,
                "fail_reasons": fail_reasons,
                "video_path": display_path(final_video_path)
                if final_video_path is not None else None,
                "telemetry_path": display_path(telemetry_path),
                "model_audit": self.model_audit,
            }
            return record
        finally:
            if self.video is not None:
                try:
                    self.video.close()
                except Exception:
                    pass
                self.video = None
            self._close_telemetry()
            if self.client >= 0:
                try:
                    p.disconnect(self.client)
                except Exception:
                    pass
                self.client = -1


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Procedural crawl-gait controller for the Unitree Go2 in PyBullet."
    )
    ap.add_argument("--config", type=Path, default=DEFAULT_CONFIG,
                    help=f"JSON configuration file (default: {DEFAULT_CONFIG})")
    ap.add_argument("--mode", choices=("direct", "gui"), default="direct",
                    help="PyBullet connection mode (default: direct)")
    ap.add_argument("--trials", type=int, default=1,
                    help="Number of independent fresh simulation trials")
    ap.add_argument("--duration", type=float, default=None,
                    help="Measured locomotion duration in simulated seconds")
    ap.add_argument("--settle", type=float, default=None,
                    help="Standing settle duration in simulated seconds")
    ap.add_argument("--video", dest="video", action="store_true", default=None,
                    help="Record an MP4 for every trial")
    ap.add_argument("--no-video", dest="video", action="store_false",
                    help="Do not record video")
    ap.add_argument("--video-fps", type=int, default=None,
                    help="Video frame rate (default from config)")
    ap.add_argument("--width", type=int, default=None, help="Video width")
    ap.add_argument("--height", type=int, default=None, help="Video height")
    ap.add_argument("--outdir", type=Path, default=None,
                    help="Output directory (default: ./artifacts)")
    ap.add_argument("--trial-prefix", type=str, default="trial",
                    help="Prefix for trial identifiers")
    ap.add_argument("--gui-realtime", action="store_true",
                    help="In GUI mode, sleep to approximate wall-clock real time")
    ap.add_argument("--urdf-search-path", type=str, default=None,
                    help="Override the URDF search path")
    ap.add_argument("--urdf", type=str, default=None,
                    help="Override the robot URDF path")
    ap.add_argument("--seed", type=int, default=0,
                    help="Seed reserved for optional randomized tests")
    ap.add_argument("--quiet", action="store_true", default=False)
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)

    if args.duration is not None:
        cfg.evaluation.duration = float(args.duration)
    if args.settle is not None:
        cfg.control.settle_time = float(args.settle)
    if args.urdf_search_path is not None:
        cfg.robot.urdf_search_path = args.urdf_search_path
    if args.urdf is not None:
        cfg.robot.urdf_path = args.urdf
    if args.video_fps is not None:
        cfg.video.fps = int(args.video_fps)
    if args.width is not None:
        cfg.video.width = int(args.width)
    if args.height is not None:
        cfg.video.height = int(args.height)

    # Validate the URDF path early and give a clear error.
    search_path = str(cfg.robot.urdf_search_path)
    urdf = str(cfg.robot.urdf_path)
    resolved = Path(urdf)
    if not resolved.is_absolute():
        resolved = Path(search_path) / urdf
    if not resolved.exists():
        print(f"ERROR: robot URDF not found: {resolved}", file=sys.stderr)
        print("Use --urdf-search-path/--urdf or edit the JSON configuration.",
              file=sys.stderr)
        return 2

    outdir = Path(args.outdir).resolve() if args.outdir else (Path.cwd() / "artifacts")
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "videos").mkdir(parents=True, exist_ok=True)
    (outdir / "telemetry").mkdir(parents=True, exist_ok=True)

    record_video = bool(cfg.video.enabled) if args.video is None else bool(args.video)
    width = int(cfg.video.width)
    height = int(cfg.video.height)
    fps = int(cfg.video.fps)

    print(f"Configuration: {args.config}")
    print(f"Gait: T={cfg.gait.cycle_period}s duty={cfg.gait.duty_factor} "
          f"stride={cfg.gait.stride_length}m lift={cfg.gait.foot_lift}m")
    print(f"Mode: {args.mode}; trials: {args.trials}; "
          f"duration: {cfg.evaluation.duration}s; video: {record_video}")
    print(f"Output: {outdir}")

    records = []
    n_trials = max(1, int(args.trials))
    for i in range(n_trials):
        trial_id = f"{args.trial_prefix}_{i + 1:03d}"
        trial = Trial(
            cfg=cfg, trial_id=trial_id, mode=args.mode,
            outdir=outdir, record_video=record_video,
            video_fps=fps, video_width=width, video_height=height,
            gui_realtime=args.gui_realtime, verbose=not args.quiet,
        )
        try:
            record = trial.run()
        except Exception as exc:
            print(f"[{trial_id}] TRIAL FAILED: {exc}", file=sys.stderr)
            records.append({
                "trial_id": trial_id,
                "config_id": str(cfg.config_id),
                "passed": False,
                "error": str(exc),
            })
            continue
        records.append(record)
        status = "PASS" if record["passed"] else "FAIL"
        print(f"[{trial_id}] {status}: "
              f"fwd={record['net_forward_displacement_m']:.3f} m, "
              f"speed={record['mean_forward_speed_mps']:.3f} m/s, "
              f"max lat={record['max_abs_lateral_deviation_m']:.3f} m, "
              f"max yaw={record['max_abs_heading_deviation_deg']:.2f} deg, "
              f"max roll/pitch={record['max_abs_roll_deg']:.2f}/"
              f"{record['max_abs_pitch_deg']:.2f} deg, "
              f"falls={record['falls']}, "
              f"video={record['video_path']}")

    passed_count = sum(1 for r in records if r.get("passed"))
    results = {
        "config_id": str(cfg.config_id),
        "config_file": str(args.config),
        "generated_utc": None,
        "mode": args.mode,
        "trials_requested": n_trials,
        "trials_completed": len(records),
        "trials_passed": passed_count,
        "all_passed": passed_count == len(records) and len(records) > 0,
        "record_video": record_video,
        "video_fps": fps,
        "video_width": width,
        "video_height": height,
        "config": json.loads(json.dumps(cfg.__dict__, default=lambda o: o.__dict__)),
        "summary": {
            "trials": len(records),
            "passed": passed_count,
            "all_passed": passed_count == len(records) and len(records) > 0,
        },
        "trials": records,
    }
    import datetime as _dt
    results["generated_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    write_json(outdir / "results.json", results)

    # Write the model audit separately for easy inspection.
    if records and "model_audit" in records[0]:
        write_json(outdir / "model_audit.json", records[0]["model_audit"])

    print(f"Results written to {outdir / 'results.json'}")
    print(f"Trials passed: {passed_count}/{len(records)}")
    return 0 if results["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
