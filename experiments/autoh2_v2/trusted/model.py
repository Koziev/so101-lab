#!/usr/bin/env python3
"""Read-only H2 URDF parsing and analytic leg kinematics.

This module never modifies the robot description and never touches a physics
client.  It is used by the trusted audit/plant code and by controller code for
leg forward/inverse kinematics.  Joint maps, axes, limits and frames are read
from the unmodified official ``H2.urdf``.
"""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

LEG_SUFFIXES: Tuple[str, ...] = (
    "hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_roll", "ankle_pitch",
)
LEG_SIDES: Tuple[str, ...] = ("left", "right")


def rpy_to_matrix(rpy: Sequence[float]) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw -> rotation matrix (Rz * Ry * Rx)."""
    r, p_, y = (float(v) for v in rpy)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p_), math.sin(p_)
    cy, sy = math.cos(y), math.sin(y)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=float,
    )


def axis_angle_matrix(axis: Sequence[float], angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(a))
    if n < 1e-12:
        return np.eye(3)
    x, y, z = a / n
    c, s = math.cos(float(angle)), math.sin(float(angle))
    C = 1.0 - c
    return np.array(
        [
            [x * x * C + c, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, y * y * C + c, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, z * z * C + c],
        ],
        dtype=float,
    )


def quat_to_matrix(quat_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = (float(v) for v in quat_xyzw)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def make_transform(R: np.ndarray, t: Sequence[float]) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = np.asarray(R, dtype=float)
    T[:3, 3] = np.asarray(t, dtype=float)
    return T


def rot_error_vector(R_target: np.ndarray, R_current: np.ndarray) -> np.ndarray:
    """Small-angle axis-angle vector taking current -> target."""
    R = R_target @ R_current.T
    cos_angle = max(-1.0, min(1.0, (float(np.trace(R)) - 1.0) * 0.5))
    angle = math.acos(cos_angle)
    if angle < 1e-9:
        return np.zeros(3)
    if abs(math.pi - angle) < 1e-5:
        B = (R + np.eye(3)) * 0.5
        axis = np.sqrt(np.maximum(np.diag(B), 0.0))
        return axis * angle
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.zeros(3)
    return axis / n * angle


def euler_from_quat(quat_xyzw: Sequence[float]) -> np.ndarray:
    """Roll, pitch, yaw from a PyBullet quaternion (x, y, z, w)."""
    R = quat_to_matrix(quat_xyzw)
    pitch = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(pitch)) > 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        yaw = 0.0
    return np.array([roll, pitch, yaw])


@dataclass
class LinkSpec:
    name: str
    mass: float
    has_inertial: bool
    inertial_origin: Tuple[float, float, float]
    inertial_rpy: Tuple[float, float, float]
    collisions: List[dict] = field(default_factory=list)
    visuals: List[dict] = field(default_factory=list)


@dataclass
class JointSpec:
    name: str
    type: str
    parent: str
    child: str
    xyz: Tuple[float, float, float]
    rpy: Tuple[float, float, float]
    axis: Optional[Tuple[float, float, float]]
    lower: Optional[float]
    upper: Optional[float]
    effort: Optional[float]
    velocity: Optional[float]

    @property
    def origin_matrix(self) -> np.ndarray:
        return make_transform(rpy_to_matrix(self.rpy), self.xyz)


def _vec(text: Optional[str], default=(0.0, 0.0, 0.0)) -> Tuple[float, float, float]:
    if not text:
        return default
    parts = text.split()
    return tuple(float(x) for x in parts[:3])


class H2Urdf:
    """Unmodified URDF description plus leg chain FK/IK."""

    def __init__(self, urdf_path: str | Path):
        self.path = Path(urdf_path).expanduser().resolve()
        self.root = ET.parse(self.path).getroot()
        self.links: Dict[str, LinkSpec] = {}
        self.joints: Dict[str, JointSpec] = {}
        self.joint_order: List[str] = []
        self._parse()
        self.leg_chain: Dict[str, List[JointSpec]] = {}
        self.leg_joint_names: Dict[str, List[str]] = {}
        self._build_leg_chains()
        self.checksum = _sha256(self.path)

    def _parse(self) -> None:
        for link_el in self.root.findall("link"):
            name = link_el.get("name")
            inertial = link_el.find("inertial")
            if inertial is None:
                self.links[name] = LinkSpec(name, 0.0, False, (0, 0, 0), (0, 0, 0))
            else:
                mass_el = inertial.find("mass")
                origin = inertial.find("origin")
                self.links[name] = LinkSpec(
                    name=name,
                    mass=float(mass_el.get("value")),
                    has_inertial=True,
                    inertial_origin=_vec(origin.get("xyz") if origin is not None else None),
                    inertial_rpy=_vec(origin.get("rpy") if origin is not None else None),
                )
            for tag, dest in (("collision", "collisions"), ("visual", "visuals")):
                for el in link_el.findall(tag):
                    geom = el.find("geometry")
                    if geom is None:
                        continue
                    origin = el.find("origin")
                    item = {
                        "tag": tag,
                        "xyz": _vec(origin.get("xyz") if origin is not None else None),
                        "rpy": _vec(origin.get("rpy") if origin is not None else None),
                    }
                    for child in geom:
                        item[child.tag] = dict(child.attrib)
                    getattr(self.links[name], dest).append(item)
        for joint_el in self.root.findall("joint"):
            name = joint_el.get("name")
            origin = joint_el.find("origin")
            axis_el = joint_el.find("axis")
            limit = joint_el.find("limit")
            j = JointSpec(
                name=name,
                type=joint_el.get("type"),
                parent=joint_el.find("parent").get("link"),
                child=joint_el.find("child").get("link"),
                xyz=_vec(origin.get("xyz") if origin is not None else None),
                rpy=_vec(origin.get("rpy") if origin is not None else None),
                axis=_vec(axis_el.get("xyz")) if axis_el is not None else None,
                lower=_limit(limit, "lower"),
                upper=_limit(limit, "upper"),
                effort=_limit(limit, "effort"),
                velocity=_limit(limit, "velocity"),
            )
            self.joints[name] = j
            self.joint_order.append(name)

    def _build_leg_chains(self) -> None:
        for side in LEG_SIDES:
            chain = []
            for suffix in LEG_SUFFIXES:
                jname = f"{side}_{suffix}_joint"
                if jname not in self.joints:
                    raise KeyError(f"missing expected H2 leg joint {jname}")
                chain.append(self.joints[jname])
            self.leg_chain[side] = chain
            self.leg_joint_names[side] = [j.name for j in chain]

    # ------------------------------------------------------------------
    def actuated_joints(self) -> List[JointSpec]:
        return [j for j in self.joints.values() if j.type == "revolute"]

    def urdf_mass(self) -> float:
        return float(sum(l.mass for l in self.links.values()))

    def massless_links(self) -> List[str]:
        return [l.name for l in self.links.values() if not l.has_inertial]

    def missing_mesh_files(self) -> List[dict]:
        out = []
        for link in self.links.values():
            for item in link.collisions + link.visuals:
                mesh = item.get("mesh", {}).get("filename")
                if not mesh:
                    continue
                path = (self.path.parent / mesh).resolve()
                if not path.exists():
                    out.append({"link": link.name, "mesh": mesh, "path": str(path)})
        return out

    def asset_hash_summary(self) -> dict:
        """Hash every referenced mesh, with separate collision/all aggregates.

        The aggregate hashes are deterministic over sorted
        ``(relative_mesh_path, sha256)`` pairs.  They are intended to detect a
        swapped collision mesh or a different asset tree, not to substitute for
        a full asset provenance audit.
        """
        collision = []
        visual = []
        all_entries = []
        missing = []
        for link in self.links.values():
            for item in link.collisions + link.visuals:
                mesh = item.get("mesh", {}).get("filename")
                if not mesh:
                    continue
                path = (self.path.parent / mesh).resolve()
                entry = {
                    "link": link.name,
                    "kind": item.get("tag"),
                    "mesh": mesh,
                    "resolved_path": str(path),
                    "exists": path.exists(),
                    "sha256": _sha256(path) if path.exists() else None,
                    "size_bytes": path.stat().st_size if path.exists() else None,
                }
                if not path.exists():
                    missing.append(entry)
                all_entries.append(entry)
                if item.get("tag") == "collision":
                    collision.append(entry)
                else:
                    visual.append(entry)

        def aggregate(entries):
            pairs = sorted(
                (e["mesh"], e["sha256"]) for e in entries if e.get("sha256")
            )
            payload = "\n".join(f"{mesh}:{digest}" for mesh, digest in pairs)
            return hashlib.sha256(payload.encode("utf-8")).hexdigest(), len(pairs)

        collision_hash, collision_count = aggregate(collision)
        all_hash, all_count = aggregate(all_entries)
        return {
            "collision_meshes": collision,
            "visual_meshes": visual,
            "missing_meshes": missing,
            "collision_mesh_count": collision_count,
            "all_mesh_count": all_count,
            "collision_assets_sha256": collision_hash,
            "all_assets_sha256": all_hash,
        }

    # ------------------------------------------------------------------
    # Leg kinematics.  q is ordered as LEG_SUFFIXES.
    # ------------------------------------------------------------------
    def leg_fk(self, side: str, q: Sequence[float], return_frames: bool = False):
        T = np.eye(4)
        frames = []
        for qi, joint in zip(q, self.leg_chain[side]):
            T = T @ joint.origin_matrix
            frames.append(T.copy())
            T = T @ make_transform(axis_angle_matrix(joint.axis, float(qi)), (0, 0, 0))
        frames.append(T.copy())
        return (T, frames) if return_frames else T

    def leg_ik(
        self,
        side: str,
        T_target: np.ndarray,
        q_seed: Optional[Sequence[float]] = None,
        max_iters: int = 60,
        tol_pos: float = 1e-7,
        tol_rot: float = 1e-7,
        damping: float = 1e-5,
        limit_margin: float = 1e-4,
    ) -> Tuple[np.ndarray, bool, float]:
        """Damped least-squares IK for the six-DOF H2 leg.

        ``T_target`` is the desired ankle_pitch link frame in the pelvis frame.
        Returns ``(q, converged, residual_norm)``.
        """
        joints = self.leg_chain[side]
        lower = np.array([j.lower for j in joints], dtype=float) + limit_margin
        upper = np.array([j.upper for j in joints], dtype=float) - limit_margin
        q = np.clip(
            np.asarray(q_seed if q_seed is not None else np.zeros(6), dtype=float),
            lower,
            upper,
        )
        p_target = T_target[:3, 3]
        R_target = T_target[:3, :3]
        best_norm = float("inf")
        best_q = q.copy()

        for _ in range(max_iters):
            T_cur = self.leg_fk(side, q)
            p_err = p_target - T_cur[:3, 3]
            r_err = rot_error_vector(R_target, T_cur[:3, :3])
            err = np.concatenate([p_err, r_err])
            norm = float(np.linalg.norm(err))
            if norm < best_norm:
                best_norm, best_q = norm, q.copy()
            if float(np.linalg.norm(p_err)) < tol_pos and float(np.linalg.norm(r_err)) < tol_rot:
                return q, True, norm
            J = np.zeros((6, 6))
            delta = 1e-6
            for i in range(6):
                q2 = q.copy()
                q2[i] += delta
                T2 = self.leg_fk(side, q2)
                J[:3, i] = (T2[:3, 3] - T_cur[:3, 3]) / delta
                J[3:, i] = rot_error_vector(T2[:3, :3], T_cur[:3, :3]) / delta
            A = J @ J.T + damping * np.eye(6)
            dq = J.T @ np.linalg.solve(A, err)
            max_step = 0.5
            m = float(np.max(np.abs(dq)))
            if m > max_step:
                dq *= max_step / m
            q = np.clip(q + dq, lower, upper)

        return best_q, False, best_norm

    def leg_ik_world(
        self,
        side: str,
        base_pos: np.ndarray,
        base_R: np.ndarray,
        foot_pos_world: np.ndarray,
        foot_R_world: np.ndarray,
        q_seed: Optional[Sequence[float]] = None,
        **kwargs,
    ) -> Tuple[np.ndarray, bool, float]:
        T_base = make_transform(base_R, base_pos)
        T_target = np.linalg.inv(T_base) @ make_transform(foot_R_world, foot_pos_world)
        return self.leg_ik(side, T_target, q_seed=q_seed, **kwargs)

    # ------------------------------------------------------------------
    def audit_dict(self) -> dict:
        leg_map = {}
        for side in LEG_SIDES:
            leg_map[side] = {}
            for joint in self.leg_chain[side]:
                leg_map[side][joint.name] = {
                    "parent": joint.parent,
                    "child": joint.child,
                    "type": joint.type,
                    "axis_urdf": joint.axis,
                    "origin_xyz": joint.xyz,
                    "origin_rpy": joint.rpy,
                    "lower": joint.lower,
                    "upper": joint.upper,
                    "effort": joint.effort,
                    "velocity": joint.velocity,
                }
        return {
            "urdf_path": str(self.path),
            "sha256": self.checksum,
            "link_count": len(self.links),
            "joint_count": len(self.joints),
            "actuated_joint_count": len(self.actuated_joints()),
            "actuated_joint_names": [j.name for j in self.actuated_joints()],
            "urdf_total_mass_kg": self.urdf_mass(),
            "massless_links": self.massless_links(),
            "missing_mesh_files": self.missing_mesh_files(),
            "leg_joint_map": leg_map,
            "all_joints": [
                {
                    "name": j.name,
                    "type": j.type,
                    "parent": j.parent,
                    "child": j.child,
                    "origin_xyz": j.xyz,
                    "origin_rpy": j.rpy,
                    "axis": j.axis,
                    "lower": j.lower,
                    "upper": j.upper,
                    "effort": j.effort,
                    "velocity": j.velocity,
                }
                for j in self.joints.values()
            ],
            "links": {
                name: {
                    "mass": l.mass,
                    "has_inertial": l.has_inertial,
                    "inertial_origin": l.inertial_origin,
                    "inertial_rpy": l.inertial_rpy,
                    "collisions": l.collisions,
                    "visuals": l.visuals,
                }
                for name, l in self.links.items()
            },
        }


class ModelVerificationError(RuntimeError):
    """Actual loaded model/assets do not match the frozen protocol."""


def verify_model_assets(
    protocol: dict,
    urdf_root: Optional[str | Path] = None,
    urdf_rel: Optional[str] = None,
) -> dict:
    """Verify the actual URDF and referenced mesh hashes before a trial.

    Command-line path overrides are allowed only when the actual file hashes
    match the approved protocol; they cannot be used to substitute a different
    model.  The original URDF is only read, never modified.
    """
    model_cfg = protocol["model"]
    root = Path(urdf_root if urdf_root is not None else model_cfg["urdf_root"])
    rel = urdf_rel if urdf_rel is not None else model_cfg["urdf_rel"]
    actual_path = (root / rel).expanduser().resolve()
    if not actual_path.exists():
        raise ModelVerificationError(f"actual URDF does not exist: {actual_path}")
    actual_urdf_hash = _sha256(actual_path)
    approved_urdf_hash = model_cfg.get("urdf_sha256")
    if actual_urdf_hash != approved_urdf_hash:
        raise ModelVerificationError(
            f"actual URDF hash {actual_urdf_hash} != approved {approved_urdf_hash}"
        )
    actual_model = H2Urdf(actual_path)
    summary = actual_model.asset_hash_summary()
    approved_collision = model_cfg.get("collision_assets_sha256")
    approved_all = model_cfg.get("all_assets_sha256")
    if approved_collision is None or approved_all is None:
        raise ModelVerificationError(
            "protocol does not contain approved collision/all asset hashes"
        )
    if summary["collision_assets_sha256"] != approved_collision:
        raise ModelVerificationError(
            "actual collision asset hash does not match the approved protocol"
        )
    if summary["all_assets_sha256"] != approved_all:
        raise ModelVerificationError(
            "actual mesh asset hash does not match the approved protocol"
        )
    return {
        "actual_urdf_path": str(actual_path),
        "urdf_sha256": actual_urdf_hash,
        "approved_urdf_sha256": approved_urdf_hash,
        "collision_assets_sha256": summary["collision_assets_sha256"],
        "approved_collision_assets_sha256": approved_collision,
        "all_assets_sha256": summary["all_assets_sha256"],
        "approved_all_assets_sha256": approved_all,
        "collision_mesh_count": summary["collision_mesh_count"],
        "all_mesh_count": summary["all_mesh_count"],
        "missing_meshes": summary["missing_meshes"],
        "matches_protocol": True,
        "urdf_root_override_used": urdf_root is not None or urdf_rel is not None,
    }


def _limit(limit_el: Optional[ET.Element], attr: str) -> Optional[float]:
    if limit_el is None:
        return None
    value = limit_el.get(attr)
    return float(value) if value is not None else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
