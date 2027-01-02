"""Native CPU MuJoCo session implementing the frozen v17 state/measurement contract.

Physics: one persistent native MuJoCo world, timestep 0.005 s, 4 substeps per
50 Hz control tick, source-equivalent DC motor PD + saturation recomputed at
each substep, source self-collision exclusion (stock v17 V17EnvCfg has
self-collision disabled), contact force reconstruction from mj_contactForce,
no root/velocity injection during an episode.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import mujoco
import torch

from ..paths import add_source_paths
add_source_paths()
from ..constants import (
    CONTROL_DT, DEFAULT_JOINT_POS, FOOT_RADIUS_M, JOINT_EFFORT_LIMITS,
    JOINT_NAMES, JOINT_POS_LIMITS, MAX_EPISODE_TICKS,
)
from afr16.constants import (
    BODY_WEIGHT_N, HARD_JOINT_LIMIT_TOL_RAD, MAX_ROOT_HEIGHT_M,
    MIN_ROOT_HEIGHT_M, OUT_OF_ARENA_RADIUS_M, SEVERE_BODY_CONTACT_N,
    SEVERE_LEG_CONTACT_N, SEVERE_IMPACT_FORCE_N, TORQUE_SATURATION_FRACTION,
    TORQUE_SATURATION_TICK_FRACTION_MAX, TOTAL_MASS_KG,
)
from .actuator import dc_motor_torque_np, EFFORT_LIMITS, VELOCITY_LIMITS

FLAG_NAMES = ["finite", "severe_base_head", "severe_leg", "severe_impact", "joint_limit",
              "out_of_arena_radius", "out_of_arena_low_z", "out_of_arena_high_z", "torque_sat_fraction"]
LO = np.asarray([r[0] for r in JOINT_POS_LIMITS], dtype=np.float64)
HI = np.asarray([r[1] for r in JOINT_POS_LIMITS], dtype=np.float64)
MARGIN = 0.02
DEV = torch.device("cpu")
ASSET_DIR = Path(__file__).resolve().parent / "assets" / "go2_native"
SCENE_PATH = ASSET_DIR / "scene.xml"
BODY_NAMES_EXPECTED = [
    "base", "Head_upper", "Head_lower",
    "FL_hip", "FL_thigh", "FL_calf", "FL_foot",
    "FR_hip", "FR_thigh", "FR_calf", "FR_foot",
    "RL_hip", "RL_thigh", "RL_calf", "RL_foot",
    "RR_hip", "RR_thigh", "RR_calf", "RR_foot",
]


def _t(x, dtype=torch.float32):
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEV)


def _mat_to_quat_xyzw(R):
    m = np.asarray(R, dtype=np.float64)
    tr = float(np.trace(m))
    if tr > 0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float64)
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return q


def _rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64)


def _rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64)


def _quat_xyzw_to_mat(q):
    x, y, z, w = [float(v) for v in q]
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


class NativeSimSession:
    """MuJoCo session exposing the same measured-state contract as v17 SimSession."""

    def __init__(self, scene_path: str | Path = SCENE_PATH, render: bool = False,
                 render_width: int = 1280, render_height: int = 720):
        self.scene_path = Path(scene_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.scene_path))
        self.data = mujoco.MjData(self.model)
        self.render = bool(render)
        self.render_width = int(render_width)
        self.render_height = int(render_height)
        self.renderer = None
        self.device = DEV
        self.joint_names = list(JOINT_NAMES)
        # explicit addresses by name (never assume array order)
        self._jnt_id = {}
        self._qpos_adr = {}
        self._dof_adr = {}
        for n in self.joint_names:
            j = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j < 0:
                raise RuntimeError(f"joint {n} missing in MJCF")
            self._jnt_id[n] = int(j)
            self._qpos_adr[n] = int(self.model.jnt_qposadr[j])
            self._dof_adr[n] = int(self.model.jnt_dofadr[j])
        self._act_id = {}
        for i, n in enumerate(self.joint_names):
            leg, seg = n.replace("_joint", "").split("_")
            aname = f"act_{leg}_{seg}"
            a = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, aname)
            if a < 0:
                raise RuntimeError(f"actuator {aname} missing in MJCF")
            self._act_id[n] = int(a)
        self._base_body = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "base"))
        self._root_joint = int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "root"))
        self._root_qpos = int(self.model.jnt_qposadr[self._root_joint])
        self._root_dof = int(self.model.jnt_dofadr[self._root_joint])
        # body names: robot bodies in MJCF id order excluding world (0)
        self.body_names = [mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, i)
                           for i in range(1, self.model.nbody)]
        if sorted(self.body_names) != sorted(BODY_NAMES_EXPECTED):
            raise RuntimeError(f"body name mismatch: {self.body_names}")
        self._body_id = {n: i for i, n in enumerate(self.body_names)}
        self._mj_body = {n: int(mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, n))
                         for n in self.body_names}
        self.foot_names = ["FL_foot", "FR_foot", "RL_foot", "RR_foot"]
        self._foot_ids = [self._body_id[n] for n in self.foot_names]
        self._not_foot_ids = [i for i, n in enumerate(self.body_names) if n not in self.foot_names]
        self._base_head_ids = [self._body_id[n] for n in ("base", "Head_upper", "Head_lower")
                               if n in self._body_id]
        self._leg_ids = [i for i, n in enumerate(self.body_names)
                         if n.endswith(("_hip", "_thigh", "_calf"))]
        self._back_support_ids = [self._body_id[n] for n in
                                  ("base", "Head_upper", "Head_lower", "radar", "front_camera", "imu")
                                  if n in self._body_id]
        self._head_aux_ids = [self._body_id[n] for n in
                              ("Head_upper", "Head_lower", "radar", "front_camera", "imu")
                              if n in self._body_id]
        # geoms: robot collision vs wall vs floor
        self._robot_geoms = {}
        self._wall_geoms = set()
        self._floor_geoms = set()
        self._all_contact_geoms = []
        for g in range(self.model.ngeom):
            nm = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
            if nm.startswith("wall_"):
                self._wall_geoms.add(g); self._all_contact_geoms.append(g)
            elif nm == "floor":
                self._floor_geoms.add(g); self._all_contact_geoms.append(g)
            elif nm.startswith("col_"):
                self._robot_geoms[g] = True; self._all_contact_geoms.append(g)
        self.lo = _t(LO.reshape(1, 12))
        self.hi = _t(HI.reshape(1, 12))
        self.effort_limits = _t(EFFORT_LIMITS.reshape(1, 12))
        self.default_joint_pos = _t(DEFAULT_JOINT_POS).reshape(1, 12)
        self.origin = _t([0.0, 0.0, 0.0]).reshape(1, 3)
        self.origins = self.origin.repeat(1, 1)
        self.env_origin_z = _t([0.0])
        self.total_mass = float(self.model.body_mass[1:].sum())
        self.weight_n = float(self.total_mass * 9.81)
        self.tick = 0
        self.step_ticks = 0
        self.sat_ticks = 0
        self.admissible_latch = False
        self.start_valid = False
        self.friction_readback = 1.0
        self.last_applied_target = torch.zeros((1, 12), dtype=torch.float32)
        self.motor_torque_last = np.zeros(12, dtype=np.float32)
        self._ctrl_torque = np.zeros(12, dtype=np.float32)
        self.set_friction(1.0)
        self._zero_state()

    # ------------------------------------------------------------------ model/friction
    def _zero_state(self):
        self.data.qpos[:] = self.model.qpos0
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def set_friction(self, mu: float) -> dict:
        mu = float(mu)
        if not math.isfinite(mu) or mu <= 0.0:
            raise ValueError(f"invalid friction {mu}")
        for g in self._all_contact_geoms:
            self.model.geom_friction[g, 0] = mu
            # sliding friction matched to source shape_material_mu; torsional/rolling tiny fixed
            self.model.geom_friction[g, 1] = 0.005
            self.model.geom_friction[g, 2] = 0.0001
            self.model.geom_condim[g] = 3
        actual = np.asarray([self.model.geom_friction[g, 0] for g in self._all_contact_geoms], dtype=np.float64)
        self.friction_readback = float(np.mean(actual))
        return {"requested": mu, "shapes": int(actual.size), "mean": float(actual.mean()),
                "min": float(actual.min()), "max": float(actual.max())}

    # ------------------------------------------------------------------ raw state copy
    def _apply_state(self, root_pos, root_quat_xyzw, lin_vel_w, ang_vel_w, joint_pos, joint_vel):
        q = np.asarray(root_quat_xyzw, dtype=np.float64).reshape(4)
        q = q / max(np.linalg.norm(q), 1e-12)
        self.data.qpos[:] = 0.0
        self.data.qvel[:] = 0.0
        self.data.qpos[self._root_qpos:self._root_qpos + 3] = np.asarray(root_pos, dtype=np.float64).reshape(3)
        # xyzw -> wxyz
        self.data.qpos[self._root_qpos + 3:self._root_qpos + 7] = [q[3], q[0], q[1], q[2]]
        for i, n in enumerate(self.joint_names):
            self.data.qpos[self._qpos_adr[n]] = float(joint_pos[i])
            self.data.qvel[self._dof_adr[n]] = float(joint_vel[i])
        # world-frame free joint linear velocity and angular velocity
        R = _quat_xyzw_to_mat(q)
        self.data.qvel[self._root_dof:self._root_dof + 3] = np.asarray(lin_vel_w, dtype=np.float64).reshape(3)
        # MuJoCo free joint angular velocity is in local body frame; convert world->body
        self.data.qvel[self._root_dof + 3:self._root_dof + 6] = R.T @ np.asarray(ang_vel_w, dtype=np.float64).reshape(3)
        mujoco.mj_forward(self.model, self.data)

    def _joint_pos_np(self):
        return np.asarray([self.data.qpos[self._qpos_adr[n]] for n in self.joint_names], dtype=np.float64)

    def _joint_vel_np(self):
        return np.asarray([self.data.qvel[self._dof_adr[n]] for n in self.joint_names], dtype=np.float64)

    def _reset_controller_target(self, q_target):
        self.last_applied_target = _t(np.asarray(q_target, dtype=np.float32).reshape(1, 12))
        self.motor_torque_last = np.zeros(12, dtype=np.float32)

    # ------------------------------------------------------------------ physics tick
    def _substep(self, target_abs_np):
        q = self._joint_pos_np()
        dq = self._joint_vel_np()
        tau = dc_motor_torque_np(q, dq, target_abs_np).astype(np.float64)
        for i, n in enumerate(self.joint_names):
            self.data.ctrl[self._act_id[n]] = tau[i]
        self.motor_torque_last = tau.astype(np.float32)
        mujoco.mj_step(self.model, self.data)

    def _control_step_physics(self, target_abs_np):
        tgt = np.asarray(target_abs_np, dtype=np.float64).reshape(12)
        for _ in range(4):
            self._substep(tgt)
        # update derived quantities at post-integration state for measurement
        mujoco.mj_forward(self.model, self.data)

    def _joint_xyz_vel_w(self, body_ids):
        """World linear velocity of body frame origins via mj_jac (body origin xpos)."""
        nv = self.model.nv
        out = []
        for bid in body_ids:
            jacp = np.zeros((3, nv), dtype=np.float64)
            jacr = np.zeros((3, nv), dtype=np.float64)
            mujoco.mj_jac(self.model, self.data, jacp, jacr,
                          self.data.xpos[bid].copy(), int(bid))
            out.append(jacp @ self.data.qvel)
        return np.asarray(out, dtype=np.float64)

    # ------------------------------------------------------------------ measurement
    def _contact_body_forces(self):
        """Net world-frame contact force per robot body and max robot-wall force."""
        nb = len(self.body_names)
        bf = np.zeros((nb, 3), dtype=np.float64)
        wall_max = 0.0
        ncon = int(self.data.ncon)
        f6 = np.zeros(6, dtype=np.float64)
        for ci in range(ncon):
            c = self.data.contact[ci]
            g1, g2 = int(c.geom1), int(c.geom2)
            b1 = int(self.model.geom_bodyid[g1])
            b2 = int(self.model.geom_bodyid[g2])
            is_r1 = b1 > 0
            is_r2 = b2 > 0
            if (not is_r1) and (not is_r2):
                continue
            mujoco.mj_contactForce(self.model, self.data, ci, f6)
            frame = np.asarray(c.frame, dtype=np.float64).reshape(3, 3)
            # contactforce returned in contact frame acting on geom2 from geom1
            f_w = frame.T @ f6[:3]
            if is_r2 and b2 - 1 < nb:
                bf[b2 - 1] += f_w
            if is_r1 and b1 - 1 < nb:
                bf[b1 - 1] -= f_w
            # wall contact force: force magnitude on the robot side of a robot-wall contact
            if (g1 in self._wall_geoms and is_r2) or (g2 in self._wall_geoms and is_r1):
                wall_max = max(wall_max, float(np.linalg.norm(f_w)))
        return bf, wall_max

    def measure(self) -> dict:
        m, d = self.model, self.data
        q_np = self._joint_pos_np()
        dq_np = self._joint_vel_np()
        pos = np.asarray(d.qpos[self._root_qpos:self._root_qpos + 3], dtype=np.float64)
        quat_wxyz = np.asarray(d.qpos[self._root_qpos + 3:self._root_qpos + 7], dtype=np.float64)
        quat_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
        R = _quat_xyzw_to_mat(quat_xyzw)
        # root velocities using Jacobian at base frame origin (matches root link velocity)
        nv = m.nv
        jacp = np.zeros((3, nv), dtype=np.float64)
        jacr = np.zeros((3, nv), dtype=np.float64)
        mujoco.mj_jac(m, d, jacp, jacr, d.xpos[self._base_body].copy(), self._base_body)
        lin_w = jacp @ d.qvel
        ang_w = jacr @ d.qvel
        lin_b = R.T @ lin_w
        ang_b = R.T @ ang_w
        pg_b = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        # feet positions / velocities
        foot_mj = [self._mj_body[n] for n in self.foot_names]
        fp = np.stack([d.xpos[b] for b in foot_mj], axis=0)
        fv = self._joint_xyz_vel_w(foot_mj)
        # contact forces
        bf_np, wall_force = self._contact_body_forces()
        bf_norm = np.linalg.norm(bf_np, axis=-1)
        foot_force = bf_np[self._foot_ids]
        foot_contact = np.linalg.norm(foot_force, axis=-1) > 1.0
        clearance = fp[:, 2] - 0.0 - FOOT_RADIUS_M
        # mass-weighted whole-body COM from body inertial COM positions
        masses = np.asarray(m.body_mass[1:], dtype=np.float64)
        com_pos = np.asarray(d.xipos[1:], dtype=np.float64)
        com_w = (com_pos * masses[:, None]).sum(axis=0) / max(masses.sum(), 1e-12)
        com_local = com_w - np.array([0.0, 0.0, 0.0])
        total = np.asarray([self.total_mass], dtype=np.float64)
        tau_last = self.motor_torque_last.astype(np.float64).reshape(1, 12)
        tau_finite = bool(np.isfinite(tau_last).all())
        finite_all = bool(np.isfinite(q_np).all() and np.isfinite(dq_np).all() and
                          np.isfinite(quat_xyzw).all() and np.isfinite(pos).all() and
                          np.isfinite(lin_w).all() and np.isfinite(ang_b).all() and
                          np.isfinite(fp).all() and tau_finite and np.isfinite(bf_np).all())
        state_finite = bool(finite_all and abs(float(np.linalg.norm(quat_xyzw)) - 1.0) < 1e-3)
        nonfoot_force = float(bf_norm[self._not_foot_ids].sum())
        max_nonfoot = float(bf_norm[self._not_foot_ids].max())
        leg_force = float(bf_norm[self._leg_ids].max())
        head_aux = float(bf_norm[self._head_aux_ids].max()) if self._head_aux_ids else 0.0
        back_support = float(bf_norm[self._back_support_ids].sum()) if self._back_support_ids else 0.0
        base_force = float(bf_norm[self._body_id["base"]])
        body_force = float(bf_norm.max())
        st = {
            "root_pos_w": _t(pos).reshape(1, 3),
            "root_quat_w": _t(quat_xyzw).reshape(1, 4),
            "root_lin_vel_w": _t(lin_w).reshape(1, 3),
            "root_lin_vel_b": _t(lin_b).reshape(1, 3),
            "root_ang_vel_b": _t(ang_b).reshape(1, 3),
            "root_ang_vel_w": _t(ang_w).reshape(1, 3),
            "projected_gravity_b": _t(pg_b).reshape(1, 3),
            "joint_pos": _t(q_np).reshape(1, 12),
            "joint_vel": _t(dq_np).reshape(1, 12),
            "foot_pos_w": _t(fp).reshape(1, 4, 3),
            "foot_vel_w": _t(fv).reshape(1, 4, 3),
            "foot_force_w": _t(foot_force).reshape(1, 4, 3),
            "foot_contact": _t(foot_contact, torch.bool).reshape(1, 4),
            "foot_surface_clearance": _t(clearance).reshape(1, 4),
            "body_forces": _t(bf_np).reshape(1, -1, 3),
            "body_force_norm": _t(bf_norm).reshape(1, -1),
            "motor_torque": _t(tau_last).reshape(1, 12),
            "base_contact_force_n": _t([base_force]),
            "wall_contact_force_n": _t([wall_force]),
            "nonfoot_force": _t([nonfoot_force]),
            "max_nonfoot_force_n": _t([max_nonfoot]),
            "back_support_force": _t([back_support]),
            "head_aux_force": _t([head_aux]),
            "leg_force": _t([leg_force]),
            "body_force": _t([body_force]),
            "env_origin": self.origins.clone(),
            "env_origin_z": self.env_origin_z.clone(),
            "local_pos": _t(pos).reshape(1, 3),
            "state_finite": _t([state_finite], torch.bool).reshape(1),
            "quat": _t(quat_xyzw).reshape(1, 4),
            "ang_vel_w": _t(ang_w).reshape(1, 3),
            "lin_vel_w": _t(lin_w).reshape(1, 3),
            "com_xy_local_m": _t(com_local[:2]).reshape(1, 2),
            "body_mass": _t(masses).reshape(1, -1),
            "body_com_pos_w": _t(com_pos).reshape(1, -1, 3),
            "total_mass": _t(total).reshape(1),
            "com_w": _t(com_w).reshape(1, 3),
            "com_local_xyz": _t(com_local).reshape(1, 3),
            "com_xy_local": _t(com_local[:2]).reshape(1, 2),
            "weight_measured_n": _t([self.total_mass * 9.81]),
            "_not_foot_ids": list(self._not_foot_ids),
            "_foot_ids": list(self._foot_ids),
        }
        return st

    # ------------------------------------------------------------------ flags
    def compute_flags(self, st: dict) -> dict:
        q = st["joint_pos"]
        local_pos = st["local_pos"]
        buffer_ticks = max(1, int(self.step_ticks))
        tau_frac = float(self.sat_ticks) / float(buffer_ticks)
        flags = {
            "finite": ~st["state_finite"].bool(),
            "severe_base_head": (st["body_force_norm"][:, self._base_head_ids].amax(dim=-1) > SEVERE_BODY_CONTACT_N)
            if self._base_head_ids else torch.zeros(1, dtype=torch.bool),
            "severe_leg": (st["leg_force"] > SEVERE_LEG_CONTACT_N),
            "severe_impact": (st["body_force"] > SEVERE_IMPACT_FORCE_N),
            "joint_limit": ((q < self.lo.float() - HARD_JOINT_LIMIT_TOL_RAD) |
                            (q > self.hi.float() + HARD_JOINT_LIMIT_TOL_RAD)).any(dim=-1),
            "out_of_arena_radius": torch.linalg.norm(local_pos[:, :2], dim=-1) > OUT_OF_ARENA_RADIUS_M,
            "out_of_arena_low_z": local_pos[:, 2] < MIN_ROOT_HEIGHT_M,
            "out_of_arena_high_z": local_pos[:, 2] > MAX_ROOT_HEIGHT_M,
            "torque_sat_fraction": torch.full((1,), tau_frac > TORQUE_SATURATION_TICK_FRACTION_MAX, dtype=torch.bool),
        }
        anyflag = torch.zeros(1, dtype=torch.bool)
        bits = 0
        for i, fn in enumerate(FLAG_NAMES):
            v = flags[fn].bool()
            anyflag |= v
            if bool(v[0].item()):
                bits |= (1 << i)
        sat_tick = (st["motor_torque"].abs() >= float(TORQUE_SATURATION_FRACTION) * self.effort_limits).any(dim=-1)
        safe = (st["state_finite"].bool() & (~flags["severe_base_head"]) & (~flags["severe_leg"])
                & (~flags["severe_impact"]) & (~flags["joint_limit"])
                & (~flags["out_of_arena_radius"]) & (~flags["out_of_arena_low_z"])
                & (~flags["out_of_arena_high_z"])
                & (tau_frac <= float(TORQUE_SATURATION_TICK_FRACTION_MAX)))
        return {"flags": flags, "any_flag": anyflag, "flag_bits": int(bits),
                "safe": safe.reshape(1), "sat_tick": sat_tick.reshape(1),
                "flag_names": list(FLAG_NAMES)}

    # ------------------------------------------------------------------ start classifier
    def classify_and_validate_start(self, st: dict, safety_now: bool) -> dict:
        q = st["root_quat_w"][0]
        x, y, z, w = [float(v) for v in q.detach().cpu().tolist()]
        up = 1.0 - 2.0 * (x * x + y * y)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, up))))
        side_dot = 2.0 * (y * z + w * x)
        lin = float(torch.linalg.norm(st["root_lin_vel_w"]).item())
        ang = float(torch.linalg.norm(st["root_ang_vel_b"]).item())
        maxjv = float(st["joint_vel"].abs().amax().item())
        nonfoot = float(st["nonfoot_force"][0].item())
        back_support = float(st["back_support_force"][0].item())
        gyro_ok = bool(lin < 0.12 and ang < 0.6 and maxjv < 1.0)
        safe = bool(safety_now and st["state_finite"][0].item())
        cands = []
        if (tilt >= 165.0) and (back_support > 1.0):
            cands.append("back")
        if (75.0 <= tilt <= 105.0) and (side_dot < -0.5) and (nonfoot > 1.0):
            cands.append("side_left")
        if (75.0 <= tilt <= 105.0) and (side_dot > 0.5) and (nonfoot > 1.0):
            cands.append("side_right")
        actual_class = cands[0] if len(cands) == 1 else None
        valid = bool(actual_class is not None and gyro_ok and safe)
        return {
            "actual_class": actual_class, "candidate_classes": cands,
            "valid_start": valid, "gyro_ok": gyro_ok, "safe_now": safe,
            "tilt_deg": tilt, "side_dot": side_dot, "lin_speed": lin, "ang_speed": ang,
            "max_joint_vel": maxjv, "nonfoot_force": nonfoot, "back_support_force": back_support,
        }

    # ------------------------------------------------------------------ resets
    def _reset_safe_now(self, st, f0):
        fl = f0["flags"]
        return bool(st["state_finite"][0].item() and not bool(fl["severe_base_head"][0])
                    and not bool(fl["severe_leg"][0]) and not bool(fl["severe_impact"][0])
                    and not bool(fl["joint_limit"][0]) and not bool(fl["out_of_arena_radius"][0])
                    and not bool(fl["out_of_arena_low_z"][0]) and not bool(fl["out_of_arena_high_z"][0]))

    def reset_fallen_request(self, req: dict) -> dict:
        pose = str(req["pose"])
        roll_deg = float(req["roll_deg"])
        q = np.asarray(req["q_rad"], dtype=np.float64).reshape(12)
        friction = float(req.get("friction", 1.0))
        settle_ticks = int(req.get("settle_ticks", 75))
        R = _rot_x(math.radians(roll_deg))
        quat = _mat_to_quat_xyzw(R)
        z_drop = 0.20 if pose.startswith("side") else 0.12
        self.set_friction(friction)
        self._apply_state([0.0, 0.0, z_drop], quat, [0, 0, 0], [0, 0, 0], q, np.zeros(12))
        q_hold = np.clip(q, LO + MARGIN, HI - MARGIN)
        self._reset_controller_target(q_hold)
        self._apply_state([0.0, 0.0, z_drop], quat, [0, 0, 0], [0, 0, 0], q, np.zeros(12))
        for _ in range(max(1, settle_ticks)):
            self._control_step_physics(q_hold)
        self.step_ticks = 0
        self.sat_ticks = 0
        self.tick = 0
        self._reset_controller_target(q_hold)
        st = self.measure()
        st["applied_target"] = self.last_applied_target.clone()
        f0 = self.compute_flags(st)
        safe_now = self._reset_safe_now(st, f0)
        cls = self.classify_and_validate_start(st, safe_now)
        self.start_valid = bool(cls["valid_start"])
        self.admissible_latch = bool(self.start_valid and safe_now)
        st.update({
            "flags_out": f0, "safe_tick": f0["safe"].bool() & st["state_finite"].bool(),
            "flags_zero": ~f0["any_flag"],
            "admissible_latch": torch.tensor([self.admissible_latch], dtype=torch.bool),
            "step_ticks": self.step_ticks, "sat_ticks": self.sat_ticks,
            "start_classification": cls,
            "requested_pose": req.get("pose"),
            "requested_pose_matches_actual": bool(cls["actual_class"] == req.get("pose")),
            "start_valid": self.start_valid,
            "initial_admissible": self.admissible_latch,
            "friction_requested": friction, "friction_readback": self.friction_readback,
            "friction_setup": {"requested": friction, "shapes": len(self._all_contact_geoms),
                               "mean": self.friction_readback, "min": self.friction_readback,
                               "max": self.friction_readback},
            "settle_ticks": settle_ticks,
            "settle_duration_s": settle_ticks * CONTROL_DT,
        })
        return st

    def reset_standing(self, root_z: float = 0.30, yaw: float = 0.0, settle_ticks: int = 40,
                       friction: float = 1.0) -> dict:
        q = np.asarray(DEFAULT_JOINT_POS, dtype=np.float64)
        R = _rot_z(yaw)
        quat = _mat_to_quat_xyzw(R)
        self.set_friction(friction)
        self._apply_state([0.0, 0.0, float(root_z)], quat, [0, 0, 0], [0, 0, 0], q, np.zeros(12))
        q_hold = np.clip(q, LO + MARGIN, HI - MARGIN)
        self._reset_controller_target(q_hold)
        self._apply_state([0.0, 0.0, float(root_z)], quat, [0, 0, 0], [0, 0, 0], q, np.zeros(12))
        for _ in range(max(0, int(settle_ticks))):
            self._control_step_physics(q_hold)
        self.step_ticks = 0
        self.sat_ticks = 0
        self.tick = 0
        self._reset_controller_target(q_hold)
        st = self.measure()
        st["applied_target"] = self.last_applied_target.clone()
        f0 = self.compute_flags(st)
        fl = f0["flags"]
        safe_now = bool(st["state_finite"][0].item() and not bool(fl["severe_base_head"][0])
                        and not bool(fl["severe_leg"][0]) and not bool(fl["severe_impact"][0])
                        and not bool(fl["joint_limit"][0]) and not bool(fl["out_of_arena_radius"][0]))
        self.start_valid = True
        self.admissible_latch = bool(safe_now)
        st.update({
            "flags_out": f0, "safe_tick": f0["safe"].bool() & st["state_finite"].bool(),
            "flags_zero": ~f0["any_flag"],
            "admissible_latch": torch.tensor([self.admissible_latch], dtype=torch.bool),
            "step_ticks": self.step_ticks, "sat_ticks": self.sat_ticks,
            "start_valid": True, "initial_admissible": self.admissible_latch,
            "friction_requested": friction, "friction_readback": self.friction_readback,
            "diagnostic_reset": "isolated stable flat stand",
        })
        return st

    def reset_snapshot(self, pos_local, quat_xyzw, lin_vel_w, ang_vel_b,
                       joint_pos, joint_vel=None, prev_target=None,
                       friction=1.0, settle_ticks: int = 0) -> dict:
        q = np.asarray(joint_pos, dtype=np.float64).reshape(12)
        dq = np.zeros(12) if joint_vel is None else np.asarray(joint_vel, dtype=np.float64).reshape(12)
        quat = np.asarray(quat_xyzw, dtype=np.float64).reshape(4)
        R = _quat_xyzw_to_mat(quat)
        ang_w = R @ np.asarray(ang_vel_b, dtype=np.float64).reshape(3)
        self.set_friction(friction)
        self._apply_state(np.asarray(pos_local, dtype=np.float64).reshape(3), quat,
                          np.asarray(lin_vel_w, dtype=np.float64).reshape(3), ang_w, q, dq)
        prev = np.asarray(DEFAULT_JOINT_POS if prev_target is None else prev_target, dtype=np.float64).reshape(12)
        self._reset_controller_target(prev)
        for _ in range(max(0, int(settle_ticks))):
            self._control_step_physics(prev)
        self.step_ticks = 0
        self.sat_ticks = 0
        self.tick = 0
        st = self.measure()
        st["applied_target"] = self.last_applied_target.clone()
        f0 = self.compute_flags(st)
        st.update({"flags_out": f0, "safe_tick": f0["safe"].bool() & st["state_finite"].bool(),
                   "flags_zero": ~f0["any_flag"],
                   "admissible_latch": torch.tensor([True], dtype=torch.bool),
                   "step_ticks": self.step_ticks, "sat_ticks": self.sat_ticks,
                   "start_valid": True, "initial_admissible": True,
                   "friction_requested": friction, "friction_readback": self.friction_readback,
                   "diagnostic_reset": "explicit snapshot"})
        self.start_valid = True
        self.admissible_latch = True
        return st

    # ------------------------------------------------------------------ control step
    def step(self, target_abs) -> dict:
        if not torch.is_tensor(target_abs):
            target_abs = torch.as_tensor(target_abs, dtype=torch.float32)
        target_abs = target_abs.detach().to(DEV, torch.float32).reshape(1, 12)
        if not torch.isfinite(target_abs).all():
            raise ValueError("Nonfinite joint target")
        tgt_np = target_abs[0].numpy().astype(np.float64)
        self._control_step_physics(tgt_np)
        self.last_applied_target = target_abs.detach().clone()
        self.tick += 1
        st = self.measure()
        st["applied_target"] = self.last_applied_target.clone()
        st["abi_max_abs_err"] = 0.0
        sat_now = (st["motor_torque"].abs() >= float(TORQUE_SATURATION_FRACTION) * self.effort_limits).any(dim=-1)
        self.step_ticks += 1
        self.sat_ticks += int(bool(sat_now[0].item()))
        f = self.compute_flags(st)
        safe_tick = f["safe"].bool() & st["state_finite"].bool()
        self.admissible_latch = bool(self.admissible_latch and bool(safe_tick[0].item()))
        st["flags_out"] = f
        st["safe_tick"] = safe_tick
        st["flags_zero"] = ~f["any_flag"]
        st["admissible_latch"] = torch.tensor([self.admissible_latch], dtype=torch.bool)
        st["step_ticks"] = self.step_ticks
        st["sat_ticks"] = self.sat_ticks
        return st

    # ------------------------------------------------------------------ rendering helper
    def ensure_renderer(self):
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, self.render_height, self.render_width)
        return self.renderer
