#!/usr/bin/env python3
"""Fixed-step DIRECT PyBullet plant for the unmodified Unitree H2.

The plant owns the physics client.  Controller code never receives this object;
it only receives the plain observation dictionary built here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pybullet as p
import pybullet_data

from .model import H2Urdf, euler_from_quat, quat_to_matrix


class H2Plant:
    def __init__(
        self,
        protocol: dict,
        urdf_root: Optional[str] = None,
        urdf_rel: Optional[str] = None,
        gui: bool = False,
        with_ground_markers: bool = False,
    ):
        self.protocol = protocol
        self.gui = bool(gui)
        self.dt = float(protocol["simulation"]["timestep_s"])
        self.urdf_root = urdf_root or protocol["model"]["urdf_root"]
        self.urdf_rel = urdf_rel or protocol["model"]["urdf_rel"]
        self.urdf_path = Path(self.urdf_root) / self.urdf_rel
        self.model = H2Urdf(self.urdf_path)

        self.client = p.connect(p.GUI if gui else p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        self.plane_id = p.loadURDF(protocol["simulation"].get("plane_urdf", "plane.urdf"))
        p.setAdditionalSearchPath(self.urdf_root)
        p.setGravity(*[float(v) for v in protocol["simulation"]["gravity"]])
        p.setPhysicsEngineParameter(
            fixedTimeStep=self.dt,
            numSolverIterations=int(protocol["simulation"]["solver_iterations"]),
            enableConeFriction=bool(protocol["simulation"]["cone_friction"]),
            deterministicOverlappingPairs=int(
                protocol["simulation"]["deterministic_overlapping_pairs"]
            ),
        )
        p.setTimeStep(self.dt)
        p.setRealTimeSimulation(0)

        flags = 0
        for flag_name in protocol["simulation"].get("urdf_flags", []):
            flags |= int(getattr(p, flag_name))
        base_xy = protocol["model"].get("initial_base_xy_m", [0.0, 0.0])
        h0 = float(protocol["model"].get("h0_pelvis_m") or 1.0413)
        margin = float(protocol["model"].get("initial_base_height_margin_m", 0.005))
        self.rid = p.loadURDF(
            self.urdf_rel,
            basePosition=[float(base_xy[0]), float(base_xy[1]), h0 + margin],
            flags=flags,
        )

        self.num_joints = p.getNumJoints(self.rid)
        self.movable: List[int] = [
            i for i in range(self.num_joints)
            if p.getJointInfo(self.rid, i)[2] != p.JOINT_FIXED
        ]
        self.mov_name: List[str] = [p.getJointInfo(self.rid, i)[1].decode() for i in self.movable]
        # Position in the compact movable array (used for torque/telemetry arrays).
        self.name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(self.mov_name)}
        # Actual PyBullet joint index (used for getJointInfo/getJointState).
        self.joint_index_by_name: Dict[str, int] = {
            p.getJointInfo(self.rid, i)[1].decode(): i for i in self.movable
        }
        self.urdf_joint_name: Dict[int, str] = {
            i: p.getJointInfo(self.rid, i)[1].decode() for i in range(self.num_joints)
        }
        self.link_name: Dict[int, str] = {
            i: p.getJointInfo(self.rid, i)[12].decode() for i in range(self.num_joints)
        }
        self.link_name_to_idx: Dict[str, int] = {n: i for i, n in self.link_name.items()}
        self.link_name_to_idx["base"] = -1

        self.effort = np.array([p.getJointInfo(self.rid, i)[10] for i in self.movable], dtype=float)
        self.vel_limit = np.array([p.getJointInfo(self.rid, i)[11] for i in self.movable], dtype=float)
        self.lower = np.array([p.getJointInfo(self.rid, i)[8] for i in self.movable], dtype=float)
        self.upper = np.array([p.getJointInfo(self.rid, i)[9] for i in self.movable], dtype=float)

        self.foot_link = {
            side: self.link_name_to_idx[protocol["model"]["foot_links"][side]]
            for side in ("left", "right")
        }
        self.foot_link_set = set(self.foot_link.values())
        self.pelvis_offset = np.array(protocol["model"]["pelvis_inertial_offset_m"], dtype=float)

        self.base_dyn = p.getDynamicsInfo(self.rid, -1)
        self.link_dyn = {i: p.getDynamicsInfo(self.rid, i) for i in range(self.num_joints)}
        self.total_loaded_mass = float(self.base_dyn[0]) + sum(
            float(self.link_dyn[i][0]) for i in range(self.num_joints)
        )

        self.marker_ids: List[int] = []
        if with_ground_markers:
            self._add_ground_markers()

        # Disable PyBullet's default velocity motors.  The runner selects the
        # explicit actuation mode for each control step.
        p.setJointMotorControlArray(
            self.rid, self.movable, p.VELOCITY_CONTROL,
            forces=[0.0] * len(self.movable),
        )
        self._prohibited_api_calls = 0

    # ------------------------------------------------------------------
    def _add_ground_markers(self) -> None:
        """Non-colliding visual-only ground reference for videos."""
        colors = ([0.15, 0.35, 0.55, 1.0], [0.55, 0.35, 0.15, 1.0])
        for k, x in enumerate(np.arange(-2.0, 6.01, 0.5)):
            half = [0.012, 0.55, 0.0015] if k % 2 == 0 else [0.006, 0.55, 0.0015]
            vis = p.createVisualShape(
                p.GEOM_BOX, halfExtents=half,
                rgbaColor=colors[0] if k % 2 == 0 else colors[1],
            )
            mid = p.createMultiBody(
                baseMass=0.0, baseCollisionShapeIndex=-1,
                baseVisualShapeIndex=vis,
                basePosition=[float(x), 0.0, 0.0015],
            )
            self.marker_ids.append(mid)

    # ------------------------------------------------------------------
    def close(self) -> None:
        try:
            p.disconnect(self.client)
        except Exception:
            pass

    def reset(
        self,
        q_by_name: Dict[str, float],
        base_position: Sequence[float],
        base_orientation: Sequence[float],
    ) -> None:
        for pos, joint_idx in enumerate(self.movable):
            name = self.mov_name[pos]
            p.resetJointState(self.rid, joint_idx, float(q_by_name.get(name, 0.0)), 0.0)
        p.resetBasePositionAndOrientation(
            self.rid,
            [float(v) for v in base_position],
            [float(v) for v in base_orientation],
        )
        p.resetBaseVelocity(self.rid, [0.0, 0.0, 0.0], [0.0, 0.0, 0.0])

    def step(self) -> None:
        p.stepSimulation()

    def apply_torque(self, tau: np.ndarray) -> None:
        # Conventional PyBullet torque-control initialisation (Go2-style):
        # targetVelocity 0, force 0.  A VELOCITY_CONTROL call after
        # resetJointState is required for TORQUE_CONTROL to take effect.
        # force=0 means there is no velocity servo, so this introduces no
        # hidden braking, position holding or extra motor effort.
        p.setJointMotorControlArray(
            self.rid, self.movable, p.VELOCITY_CONTROL,
            targetVelocities=[0.0] * len(self.movable),
            forces=[0.0] * len(self.movable),
        )
        p.setJointMotorControlArray(
            self.rid, self.movable, p.TORQUE_CONTROL,
            forces=[float(v) for v in tau],
        )

    def apply_position(self, q_des: np.ndarray, kp: float, kd: float) -> None:
        p.setJointMotorControlArray(
            self.rid, self.movable, p.POSITION_CONTROL,
            targetPositions=[float(v) for v in q_des],
            forces=[float(v) for v in self.effort],
            positionGains=[float(kp)] * len(self.movable),
            velocityGains=[float(kd)] * len(self.movable),
        )

    # ------------------------------------------------------------------
    def joint_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        st = [p.getJointState(self.rid, i) for i in self.movable]
        return (
            np.array([s[0] for s in st], dtype=float),
            np.array([s[1] for s in st], dtype=float),
            np.array([s[3] for s in st], dtype=float),
        )

    def base_state(self) -> dict:
        com, orn = p.getBasePositionAndOrientation(self.rid)
        lin, ang = p.getBaseVelocity(self.rid)
        R = quat_to_matrix(orn)
        pelvis_pos = np.array(com, dtype=float) - R @ self.pelvis_offset
        return {
            "com": np.array(com, dtype=float),
            "orn": np.array(orn, dtype=float),
            "lin_vel": np.array(lin, dtype=float),
            "ang_vel": np.array(ang, dtype=float),
            "R": R,
            "pelvis_pos": pelvis_pos,
        }

    def link_state(self, link_idx: int) -> dict:
        ls = p.getLinkState(
            self.rid, link_idx, computeForwardKinematics=True, computeLinkVelocity=True
        )
        return {
            "com_pos": np.array(ls[0], dtype=float),
            "com_orn": np.array(ls[1], dtype=float),
            "local_inertial_pos": np.array(ls[2], dtype=float),
            "local_inertial_orn": np.array(ls[3], dtype=float),
            "frame_pos": np.array(ls[4], dtype=float),
            "frame_orn": np.array(ls[5], dtype=float),
            "frame_lin_vel": np.array(ls[6], dtype=float),
            "frame_ang_vel": np.array(ls[7], dtype=float),
        }

    def foot_state(self, side: str) -> dict:
        st = self.link_state(self.foot_link[side])
        aabb = p.getAABB(self.rid, self.foot_link[side])
        st["aabb_min"] = np.array(aabb[0], dtype=float)
        st["aabb_max"] = np.array(aabb[1], dtype=float)
        st["aabb_min_z"] = float(aabb[0][2])
        return st

    def contacts(self) -> dict:
        raw = p.getContactPoints(bodyA=self.rid, bodyB=self.plane_id)
        feet = {"left": [], "right": []}
        nonfoot = []
        for c in raw:
            link = int(c[3])
            if link == self.foot_link["left"]:
                feet["left"].append(c)
            elif link == self.foot_link["right"]:
                feet["right"].append(c)
            else:
                nonfoot.append(c)
        try:
            self_contacts = p.getContactPoints(bodyA=self.rid, bodyB=self.rid)
        except Exception:
            self_contacts = []
        return {"raw": raw, "feet": feet, "nonfoot": nonfoot, "self": self_contacts}

    def compute_com(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Mass-weighted world-inertial COM and COM velocity (including defaults)."""
        base = self.base_state()
        total = float(self.base_dyn[0])
        c = float(self.base_dyn[0]) * base["com"]
        v = float(self.base_dyn[0]) * base["lin_vel"]
        for i in range(self.num_joints):
            mass = float(self.link_dyn[i][0])
            if mass <= 0.0:
                continue
            st = self.link_state(i)
            R = quat_to_matrix(st["frame_orn"])
            r_com = R @ st["local_inertial_pos"]
            c = c + mass * (st["frame_pos"] + r_com)
            v = v + mass * (st["frame_lin_vel"] + np.cross(st["frame_ang_vel"], r_com))
            total += mass
        return c / total, v / total, total

    def observation(
        self,
        t_meas: float,
        t_sim: float,
        stage_phase: str,
        protocol: dict,
    ) -> dict:
        q, qd, tau_applied = self.joint_state()
        base = self.base_state()
        foot = {}
        contacts = self.contacts()
        weight = float(protocol["model"]["weight_n"])
        for side in ("left", "right"):
            fs = self.foot_state(side)
            cl = contacts["feet"][side]
            fs["n_contacts"] = len(cl)
            fs["normal_force"] = float(sum(float(c[9]) for c in cl))
            fs["contact_points"] = [np.array(c[5], dtype=float) for c in cl]
            fs["contact_forces"] = [float(c[9]) for c in cl]
            fs["loaded"] = bool(fs["normal_force"] > 0.01 * weight)
            fs["in_contact"] = bool(fs["normal_force"] > 0.001 * weight)
            foot[side] = fs
        nonfoot_links = sorted({self.link_name.get(int(c[3]), str(c[3])) for c in contacts["nonfoot"]})
        com, com_v, total_mass = self.compute_com()
        rpy = euler_from_quat(base["orn"])
        return {
            "t_meas": float(t_meas),
            "t_sim": float(t_sim),
            "stage_phase": stage_phase,
            "q": q,
            "qd": qd,
            "tau_applied": tau_applied,
            "base_com_pos": base["com"],
            "base_orn": base["orn"],
            "base_lin_vel": base["lin_vel"],
            "base_ang_vel": base["ang_vel"],
            "pelvis_pos": base["pelvis_pos"],
            "pelvis_R": base["R"],
            "roll": float(rpy[0]),
            "pitch": float(rpy[1]),
            "yaw": float(rpy[2]),
            "pelvis_rpy": rpy,
            "foot": foot,
            "nonfoot_contacts": len(contacts["nonfoot"]),
            "nonfoot_links": nonfoot_links,
            "self_contacts": len(contacts["self"]),
            "com": com,
            "com_vel": com_v,
            "total_mass": total_mass,
            "weight_n": weight,
        }
