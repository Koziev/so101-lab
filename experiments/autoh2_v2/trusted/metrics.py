#!/usr/bin/env python3
"""Pure metric definitions shared by the runner, evaluator and tests.

No PyBullet imports here.  All quantities are computed from recorded
per-step arrays so synthetic fixtures can exercise the evaluator.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .model import euler_from_quat


class TelemetryError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Convex hull / support polygon / CoM margin
# ---------------------------------------------------------------------------
def convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Monotonic-chain convex hull, counter-clockwise, no duplicate endpoint."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return np.zeros((0, 2))
    # Unique points, then lexicographic order by x then y as required by the
    # monotonic-chain algorithm.  (The previous implementation preserved the
    # input order here, which can return a non-convex/incorrect polygon.)
    pts = np.unique(np.round(pts, 9), axis=0)
    if pts.shape[0] <= 2:
        return pts
    pts = pts[np.lexsort((pts[:, 1], pts[:, 0]))]

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[np.ndarray] = []
    for pt in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 1e-12:
            lower.pop()
        lower.append(pt)
    upper: List[np.ndarray] = []
    for pt in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 1e-12:
            upper.pop()
        upper.append(pt)
    hull = np.array(lower[:-1] + upper[:-1], dtype=float)
    return hull


def polygon_area(poly: np.ndarray) -> float:
    if len(poly) < 3:
        return 0.0
    x = poly[:, 0]
    y = poly[:, 1]
    return 0.5 * float(abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def point_in_polygon(point: np.ndarray, poly: np.ndarray) -> bool:
    if len(poly) < 3:
        return False
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-300) + x1
            if x < xin:
                inside = not inside
    return inside


def weighted_centroid_xy(points, weights) -> Optional[np.ndarray]:
    """Normal-force-weighted centroid of contact points.

    Returns ``None`` when there is no positive total weight.  This is the
    definition used for both the global CoP and per-foot CoP; a simple mean of
    contact points is not a CoP.
    """
    pts = np.asarray(points, dtype=float)
    w = np.asarray(weights, dtype=float)
    if pts.ndim != 2 or pts.shape[0] != w.shape[0] or len(w) == 0:
        return None
    w = np.maximum(w, 0.0)
    total = float(np.sum(w))
    if total <= 1e-12:
        return None
    return np.sum(pts[:, :2] * w[:, None], axis=0) / total


def signed_com_margin(com_xy: np.ndarray, poly: np.ndarray) -> Optional[float]:
    """Distance from COM projection to polygon boundary; positive inside."""
    if len(poly) < 3 or polygon_area(poly) < 1e-10:
        return None
    inside = point_in_polygon(com_xy, poly)
    best = float("inf")
    n = len(poly)
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        denom = float(np.dot(ab, ab))
        if denom < 1e-18:
            d = float(np.linalg.norm(com_xy - a))
        else:
            u = max(0.0, min(1.0, float(np.dot(com_xy - a, ab)) / denom))
            d = float(np.linalg.norm(com_xy - (a + u * ab)))
        best = min(best, d)
    return best if inside else -best


# ---------------------------------------------------------------------------
# Time-interval helpers
# ---------------------------------------------------------------------------
def mask_intervals(
    mask: np.ndarray,
    t: np.ndarray,
    min_duration: Optional[float] = None,
) -> List[dict]:
    """Contiguous True runs.  Duration uses the actual sampled time span + dt."""
    mask = np.asarray(mask, dtype=bool)
    t = np.asarray(t, dtype=float)
    if len(mask) == 0:
        return []
    dt = float(t[1] - t[0]) if len(t) > 1 else 0.0
    out: List[dict] = []
    start = None
    for i, value in enumerate(mask):
        if value and start is None:
            start = i
        elif not value and start is not None:
            out.append(_interval(t, start, i - 1, dt))
            start = None
    if start is not None:
        out.append(_interval(t, start, len(mask) - 1, dt))
    if min_duration is not None:
        out = [iv for iv in out if iv["duration"] >= float(min_duration) - 1e-9]
    return out


def _interval(t: np.ndarray, start: int, end: int, dt: float) -> dict:
    return {
        "start_idx": int(start),
        "end_idx": int(end),
        "start": float(t[start]),
        "end": float(t[end]),
        "end_plus_dt": float(t[end] + dt),
        "duration": float(t[end] - t[start] + dt),
    }


def first_sustained(mask: np.ndarray, t: np.ndarray, min_duration: float) -> Optional[dict]:
    intervals = mask_intervals(mask, t, min_duration=min_duration)
    return intervals[0] if intervals else None


def find_after(
    intervals: List[dict], t_min: float, used: set, label: str = ""
) -> Optional[Tuple[int, dict]]:
    candidates = [
        (i, iv) for i, iv in enumerate(intervals)
        if (label, i) not in used and iv["start"] >= t_min - 1e-9
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda item: item[1]["start"])


# ---------------------------------------------------------------------------
# Trial data
# ---------------------------------------------------------------------------
REQUIRED_FIELDS = (
    "t", "pelvis_pos", "pelvis_orn", "base_com_pos", "base_lin_vel",
    "base_ang_vel", "com_pos", "com_vel", "q", "qd", "q_des", "tau_cmd",
    "tau_applied", "foot", "nonfoot_contacts",
)


@dataclass
class TrialData:
    trial_id: str
    stage: str
    dt: float
    t: np.ndarray
    pelvis_pos: np.ndarray
    pelvis_orn: np.ndarray
    base_com_pos: np.ndarray
    base_lin_vel: np.ndarray
    base_ang_vel: np.ndarray
    com_pos: np.ndarray
    com_vel: np.ndarray
    q: np.ndarray
    qd: np.ndarray
    q_des: np.ndarray
    tau_cmd: np.ndarray
    tau_applied: np.ndarray
    foot: Dict[str, Dict[str, np.ndarray]]
    nonfoot_contacts: np.ndarray
    nonfoot_links: List[str]
    self_contacts: np.ndarray
    movable_names: List[str]
    lower: np.ndarray
    upper: np.ndarray
    effort: np.ndarray
    vel_limit: np.ndarray
    integrity_flags: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    # Derived arrays filled by finalize().
    roll: np.ndarray = field(init=False)
    pitch: np.ndarray = field(init=False)
    yaw: np.ndarray = field(init=False)

    def __post_init__(self):
        eul = np.array([euler_from_quat(q) for q in self.pelvis_orn], dtype=float)
        self.roll = np.degrees(eul[:, 0])
        self.pitch = np.degrees(eul[:, 1])
        self.yaw = np.degrees(eul[:, 2])
        self.validate()

    @classmethod
    def from_records(
        cls,
        trial_id: str,
        stage: str,
        records: Sequence[dict],
        movable_names: Sequence[str],
        lower: np.ndarray,
        upper: np.ndarray,
        effort: np.ndarray,
        vel_limit: np.ndarray,
        integrity_flags: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> "TrialData":
        if not records:
            raise TelemetryError("no measured samples")
        required = set(REQUIRED_FIELDS)
        required_foot = {
            "frame_pos", "frame_orn", "frame_lin_vel", "aabb_min_z",
            "n_contacts", "normal_force",
        }
        for i, r in enumerate(records):
            missing = required - set(r.keys())
            if missing:
                raise TelemetryError(f"record {i} missing fields: {sorted(missing)}")
            if "foot" not in r or not isinstance(r["foot"], dict):
                raise TelemetryError(f"record {i} missing foot observation")
            for side in ("left", "right"):
                if side not in r["foot"]:
                    raise TelemetryError(f"record {i} missing foot.{side}")
                missing_foot = required_foot - set(r["foot"][side].keys())
                if missing_foot:
                    raise TelemetryError(
                        f"record {i} missing foot.{side} fields: {sorted(missing_foot)}"
                    )
        t = np.array([r["t"] for r in records], dtype=float)
        foot = {}
        for side in ("left", "right"):
            foot[side] = {
                "frame_pos": np.array([r["foot"][side]["frame_pos"] for r in records], dtype=float),
                "frame_orn": np.array([r["foot"][side]["frame_orn"] for r in records], dtype=float),
                "frame_lin_vel": np.array([r["foot"][side]["frame_lin_vel"] for r in records], dtype=float),
                "aabb_min_z": np.array([r["foot"][side]["aabb_min_z"] for r in records], dtype=float),
                "n_contacts": np.array([r["foot"][side]["n_contacts"] for r in records], dtype=float),
                "normal_force": np.array([r["foot"][side]["normal_force"] for r in records], dtype=float),
            }
        return cls(
            trial_id=trial_id,
            stage=stage,
            dt=float(t[1] - t[0]) if len(t) > 1 else 0.0,
            t=t,
            pelvis_pos=np.array([r["pelvis_pos"] for r in records], dtype=float),
            pelvis_orn=np.array([r["pelvis_orn"] for r in records], dtype=float),
            base_com_pos=np.array([r["base_com_pos"] for r in records], dtype=float),
            base_lin_vel=np.array([r["base_lin_vel"] for r in records], dtype=float),
            base_ang_vel=np.array([r["base_ang_vel"] for r in records], dtype=float),
            com_pos=np.array([r["com_pos"] for r in records], dtype=float),
            com_vel=np.array([r["com_vel"] for r in records], dtype=float),
            q=np.array([r["q"] for r in records], dtype=float),
            qd=np.array([r["qd"] for r in records], dtype=float),
            q_des=np.array([r["q_des"] for r in records], dtype=float),
            tau_cmd=np.array([r["tau_cmd"] for r in records], dtype=float),
            tau_applied=np.array([r["tau_applied"] for r in records], dtype=float),
            foot=foot,
            nonfoot_contacts=np.array([r["nonfoot_contacts"] for r in records], dtype=float),
            nonfoot_links=sorted({link for r in records for link in r.get("nonfoot_links", [])}),
            self_contacts=np.array([r.get("self_contacts", 0) for r in records], dtype=float),
            movable_names=list(movable_names),
            lower=np.asarray(lower, dtype=float),
            upper=np.asarray(upper, dtype=float),
            effort=np.asarray(effort, dtype=float),
            vel_limit=np.asarray(vel_limit, dtype=float),
            integrity_flags=integrity_flags or {},
            metadata=metadata or {},
        )

    def validate(self) -> None:
        n = len(self.t)
        if n == 0:
            raise TelemetryError("no measured samples")
        if not np.all(np.isfinite(self.t)):
            raise TelemetryError("non-finite time stamps")
        diffs = np.diff(self.t)
        if np.any(diffs <= 0):
            raise TelemetryError("time stamps are not strictly increasing")
        if self.metadata.get("enforce_telemetry_integrity", False):
            expected_dt = float(self.metadata["expected_dt_s"])
            expected_samples = int(self.metadata["expected_samples"])
            if abs(float(self.dt) - expected_dt) > float(
                self.metadata.get("dt_tolerance_s", 1e-9)
            ):
                raise TelemetryError(
                    f"fixed timestep mismatch: {self.dt} != {expected_dt}"
                )
            if len(self.t) != expected_samples:
                raise TelemetryError(
                    f"sample count mismatch: {len(self.t)} != {expected_samples}"
                )
            if float(np.max(np.abs(diffs - expected_dt))) > float(
                self.metadata.get("timestamp_tolerance_s", 1e-6)
            ):
                raise TelemetryError("irregular timestamp spacing")
        for name in (
            "pelvis_pos", "pelvis_orn", "base_com_pos", "base_lin_vel",
            "base_ang_vel", "com_pos", "com_vel", "q", "qd", "q_des",
            "tau_cmd", "tau_applied", "nonfoot_contacts", "self_contacts",
        ):
            arr = getattr(self, name)
            if arr.shape[0] != n:
                raise TelemetryError(f"{name} length {arr.shape[0]} != {n}")
            if not np.all(np.isfinite(arr)):
                raise TelemetryError(f"{name} contains non-finite values")
        for side in ("left", "right"):
            for key, arr in self.foot[side].items():
                if arr.shape[0] != n:
                    raise TelemetryError(f"foot.{side}.{key} length mismatch")
                if not np.all(np.isfinite(arr)):
                    raise TelemetryError(f"foot.{side}.{key} non-finite")

    def duration(self) -> float:
        return float(self.t[-1] - self.t[0] + self.dt)

    def foot_drift(self, side: str) -> np.ndarray:
        xy = self.foot[side]["frame_pos"][:, :2]
        return np.linalg.norm(xy - xy[0], axis=1)

    def load_fraction(self, side: str) -> np.ndarray:
        total = self.foot["left"]["normal_force"] + self.foot["right"]["normal_force"]
        out = np.full_like(total, np.nan)
        valid = total > 1e-9
        out[valid] = self.foot[side]["normal_force"][valid] / total[valid]
        return out

    def total_normal_force(self) -> np.ndarray:
        return self.foot["left"]["normal_force"] + self.foot["right"]["normal_force"]

    def support_polygon(self, idx: int, loaded_only: bool = True) -> np.ndarray:
        pts = []
        weight = float(self.metadata.get("weight_n", 0.0))
        threshold = 0.01 * weight if loaded_only else 0.0
        # Contact points are not stored per step in the compact arrays; the
        # runner records the hull directly in metadata-free derived fields.
        hull = self.metadata.get("support_polygons")
        if hull is not None and idx < len(hull):
            return np.asarray(hull[idx], dtype=float)
        for side in ("left", "right"):
            if self.foot[side]["normal_force"][idx] > threshold:
                p = self.foot[side]["frame_pos"][idx, :2]
                pts.append(p)
        return convex_hull_2d(np.array(pts)) if pts else np.zeros((0, 2))
