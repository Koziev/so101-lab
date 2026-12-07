#!/usr/bin/env python3
"""Static equilibrium feasibility for lateral load transfer (M2-F).

Auxiliary analysis only: loads the original H2 URDF in a separate PyBullet
DIRECT client.  It never touches the measured simulation.

For a candidate full-body pose the contact forces f_i at the actual sole-hull
points must satisfy

    sum f_i = W e_z
    sum (p_i - com) x f_i = 0
    sum_{target} f_i,z = f_target W

with unilateral contact, a linearised friction cone, and joint torque limits

    tau = tau_gravity - sum J_i^T f_i,   |tau| <= tau_max.

All constraints are linear in f for a fixed pose, so the best torque margin is
a linear program.  A CoP margin is imposed by using a shrunken sole polygon.
The outer search varies pelvis pose, crouch, stance, foot yaw/stagger, waist
and arm posture.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np
import pybullet as p
import pybullet_data
from scipy.optimize import differential_evolution, linprog, minimize
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "config" / "protocol.json"
URDF_ROOT = Path("/home/inkoziev/github/unitree_ros/robots")
URDF_REL = "h2_description/H2.urdf"
URDF_PATH = URDF_ROOT / URDF_REL
LEG_SEED = {
    "left": np.array([-0.30, 0.0, 0.0, 0.50, 0.0, -0.25]),
    "right": np.array([-0.30, 0.0, 0.0, 0.50, 0.0, -0.25]),
}
FOOT_JOINTS = {"left": "left_ankle_pitch_joint", "right": "right_ankle_pitch_joint"}
FOOT_MESHES = {
    "left": URDF_ROOT / "h2_description" / "meshes" / "left_ankle_pitch_link.stl",
    "right": URDF_ROOT / "h2_description" / "meshes" / "right_ankle_pitch_link.stl",
}

# Main pose parameters used by the optimizer.  Signs are for a LEFT target.
PARAM_NAMES = [
    "y", "crouch", "stance", "waist_roll", "roll", "pitch",
    "arm_roll", "elbow", "foot_yaw", "stagger", "waist_pitch", "arm_pitch",
]
PARAM_BOUNDS = [
    (-0.10, 0.14),   # y (pelvis lateral)
    (0.00, 0.14),    # crouch
    (0.055, 0.135),  # stance half-width
    (-0.40, 0.10),   # waist roll
    (-0.10, 0.10),   # base roll
    (-0.10, 0.10),   # base pitch
    (-0.70, 0.70),   # arm roll (both arms, mirrored)
    (0.00, 1.20),    # elbow
    (-0.25, 0.25),   # foot yaw
    (-0.05, 0.05),   # x stagger
    (-0.20, 0.20),   # waist pitch
    (-0.70, 0.70),   # arm pitch
]


def load_protocol() -> dict:
    return json.loads(PROTOCOL.read_text())


def stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    out = []
    off = 84
    for _ in range(n):
        vals = struct.unpack("<12f", data[off:off + 48])
        off += 50
        out.extend((vals[3:6], vals[6:9], vals[9:12]))
    return np.asarray(out, dtype=float)


def hull_2d(points: np.ndarray) -> np.ndarray:
    h = ConvexHull(points)
    return points[h.vertices]


def sole_local_polygon(path: Path, n_dirs: int = 16) -> tuple[np.ndarray, np.ndarray, float]:
    v = stl_vertices(path)
    zmin = float(v[:, 2].min())
    sole = v[v[:, 2] <= zmin + 1e-4][:, :2]
    full = hull_2d(sole)
    centre = full.mean(axis=0)
    ang = np.linspace(0.0, 2.0 * math.pi, n_dirs, endpoint=False)
    picks = []
    for a in ang:
        d = np.array([math.cos(a), math.sin(a)])
        picks.append(int(np.argmax((full - centre) @ d)))
    sample = hull_2d(full[sorted(set(picks))])
    return sample, full, zmin


def point_polygon_distance(pt: np.ndarray, poly: np.ndarray) -> float:
    """Signed-free distance from a point to the polygon boundary (inside>=0)."""
    n = len(poly)
    dmin = 1e9
    for i in range(n):
        a = poly[i]
        b = poly[(i + 1) % n]
        ab = b - a
        t = np.clip(np.dot(pt - a, ab) / max(np.dot(ab, ab), 1e-12), 0.0, 1.0)
        dmin = min(dmin, np.linalg.norm(pt - (a + t * ab)))
    return float(dmin)


def shrink_polygon(poly: np.ndarray, margin: float) -> np.ndarray:
    c = poly.mean(axis=0)
    edge_min = max(point_polygon_distance(c, poly), 1e-6)
    scale = max(0.0, 1.0 - margin / edge_min)
    return c + (poly - c) * scale


class FeasibilityModel:
    def __init__(self, protocol: dict):
        self.protocol = protocol
        self.h0 = float(protocol["model"]["h0_pelvis_m"])
        self.weight = float(protocol["model"]["weight_n"])
        self.pelvis_offset = np.asarray(protocol["model"]["pelvis_inertial_offset_m"], dtype=float)
        self.mu = 0.5  # foot 0.5 * plane 1.0 (conservative)
        self.clearance = 5e-4
        self.cop_margin = 0.005
        self.friction_scale = 1.0

        sys.path.insert(0, str(ROOT))
        from trusted.model import H2Urdf

        self.model = H2Urdf(URDF_PATH)
        self.act_names = [j.name for j in self.model.actuated_joints()]
        self.limits = {
            j.name: (float(j.lower), float(j.upper), float(j.effort))
            for j in self.model.actuated_joints()
        }

        p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setAdditionalSearchPath(str(URDF_ROOT))
        p.setGravity(0.0, 0.0, -9.81)
        self.rid = p.loadURDF(URDF_REL, basePosition=[0.0, 0.0, self.h0],
                              useFixedBase=False, flags=p.URDF_USE_INERTIA_FROM_FILE)
        self.rid_f = p.loadURDF(URDF_REL, basePosition=[0.0, 0.0, self.h0],
                                useFixedBase=True, flags=p.URDF_USE_INERTIA_FROM_FILE)
        self.mov = [i for i in range(p.getNumJoints(self.rid)) if p.getJointInfo(self.rid, i)[2] != p.JOINT_FIXED]
        self.mov_f = [i for i in range(p.getNumJoints(self.rid_f)) if p.getJointInfo(self.rid_f, i)[2] != p.JOINT_FIXED]
        self.name_to_idx = {p.getJointInfo(self.rid, i)[1].decode(): i for i in self.mov}
        self.name_to_idx_f = {p.getJointInfo(self.rid_f, i)[1].decode(): i for i in self.mov_f}
        self.mov_names = [p.getJointInfo(self.rid, i)[1].decode() for i in self.mov]
        self.mov_names_f = [p.getJointInfo(self.rid_f, i)[1].decode() for i in self.mov_f]
        self.perm = [self.mov_names.index(n) for n in self.act_names]
        self.perm_f = [self.mov_names_f.index(n) for n in self.act_names]
        self.foot_idx = {s: self.name_to_idx[FOOT_JOINTS[s]] for s in ("left", "right")}
        self.link_masses = [float(p.getDynamicsInfo(self.rid, i)[0]) for i in range(p.getNumJoints(self.rid))]
        self.base_mass = float(p.getDynamicsInfo(self.rid, -1)[0])
        self.total_mass = self.base_mass + sum(self.link_masses)
        self.sole = {s: sole_local_polygon(FOOT_MESHES[s]) for s in ("left", "right")}
        self.set_cop_margin(self.cop_margin)

    def set_cop_margin(self, margin: float) -> None:
        self.cop_margin = float(margin)
        self.sole_use = {}
        for s in ("left", "right"):
            sample, full, zmin = self.sole[s]
            self.sole_use[s] = (shrink_polygon(sample, margin), full, zmin)

    # ------------------------------------------------------------------
    def pose(self, params: dict) -> dict:
        y = float(params.get("y", 0.0))
        crouch = float(params.get("crouch", 0.03))
        roll = float(params.get("roll", 0.0))
        pitch = float(params.get("pitch", 0.0))
        yaw = float(params.get("yaw", 0.0))
        stance = float(params.get("stance", 0.09))
        foot_x = float(params.get("foot_x", 0.0))
        foot_yaw = float(params.get("foot_yaw", 0.0))
        stagger = float(params.get("stagger", 0.0))
        base_link = np.array([0.0, y, self.h0 - crouch], dtype=float)
        R = Rotation.from_euler("xyz", [roll, pitch, yaw]).as_matrix()
        foot_R = {s: Rotation.from_euler("z", (foot_yaw if s == "left" else -foot_yaw)).as_matrix() for s in ("left", "right")}
        foot = {
            "left": np.array([foot_x + 0.5 * stagger, +stance, -self.sole_use["left"][2] + self.clearance]),
            "right": np.array([foot_x - 0.5 * stagger, -stance, -self.sole_use["right"][2] + self.clearance]),
        }
        q = {name: 0.0 for name in self.act_names}
        q["waist_roll_joint"] = float(params.get("waist_roll", 0.0))
        q["waist_pitch_joint"] = float(params.get("waist_pitch", 0.0))
        q["waist_yaw_joint"] = float(params.get("waist_yaw", 0.0))
        for s, sign in (("left", 1.0), ("right", -1.0)):
            q[f"{s}_shoulder_pitch_joint"] = float(params.get("arm_pitch", 0.0))
            q[f"{s}_shoulder_roll_joint"] = sign * float(params.get("arm_roll", 0.0))
            q[f"{s}_shoulder_yaw_joint"] = sign * float(params.get("arm_yaw", 0.0))
            q[f"{s}_elbow_joint"] = float(params.get("elbow", 0.0))
        for s in ("left", "right"):
            ql, ok, res = self.model.leg_ik_world(
                s, base_link, R, foot[s], foot_R[s],
                q_seed=LEG_SEED[s], max_iters=150,
            )
            if not ok:
                return {"ok": False, "reason": f"IK {s} failed res={res:.4g}"}
            for name, val in zip(self.model.leg_joint_names[s], ql):
                q[name] = float(val)
        for name, val in q.items():
            lo, hi, _ = self.limits[name]
            if val < lo - 1e-6 or val > hi + 1e-6:
                return {"ok": False, "reason": f"joint limit {name}={val:.3f}"}
        return {"ok": True, "q": q, "base_link": base_link, "R": R, "foot": foot, "foot_R": foot_R}

    # ------------------------------------------------------------------
    def kinematics(self, pose: dict) -> dict:
        q = pose["q"]
        R = pose["R"]
        base_com = pose["base_link"] + R @ self.pelvis_offset
        p.resetBasePositionAndOrientation(self.rid, base_com.tolist(), Rotation.from_matrix(R).as_quat().tolist())
        for name, idx in self.name_to_idx.items():
            p.resetJointState(self.rid, idx, float(q[name]), 0.0)
        com = self.base_mass * np.asarray(p.getBasePositionAndOrientation(self.rid)[0])
        for i in range(p.getNumJoints(self.rid)):
            ls = p.getLinkState(self.rid, i, computeForwardKinematics=True)
            com += self.link_masses[i] * np.asarray(ls[0])
        com /= self.total_mass
        feet = {}
        for s in ("left", "right"):
            ls = p.getLinkState(self.rid, self.foot_idx[s], computeForwardKinematics=True)
            frame_pos = np.asarray(ls[4])
            frame_R = Rotation.from_quat(ls[5]).as_matrix()
            pts = self.sole_use[s][0]
            local3 = np.column_stack([pts, np.full(len(pts), self.sole_use[s][2])])
            world = frame_pos[None, :] + (frame_R @ local3.T).T
            feet[s] = {"frame_pos": frame_pos, "frame_R": frame_R, "world": world, "local3": local3}
        return {"com": com, "feet": feet, "base_com": base_com}

    def gravity_torque(self, pose: dict) -> np.ndarray:
        R = pose["R"]
        g_local = R.T @ np.array([0.0, 0.0, -9.81])
        p.setGravity(*g_local.tolist())
        qf = [float(pose["q"][name]) for name in self.mov_names_f]
        for name, idx in self.name_to_idx_f.items():
            p.resetJointState(self.rid_f, idx, float(pose["q"][name]), 0.0)
        tau_f = np.asarray(p.calculateInverseDynamics(self.rid_f, qf, [0.0] * len(qf), [0.0] * len(qf)), dtype=float)
        return tau_f[self.perm_f]

    def contact_jacobians(self, pose: dict, kin: dict) -> dict:
        q = [float(pose["q"][name]) for name in self.mov_names]
        out = {}
        for s in ("left", "right"):
            idx = self.foot_idx[s]
            js = []
            for local in kin["feet"][s]["local3"]:
                lin, ang = p.calculateJacobian(self.rid, idx, [float(v) for v in local], q, [0.0] * len(q), [0.0] * len(q))
                js.append(np.asarray(lin)[:, 6:][:, self.perm])
            out[s] = np.stack(js, axis=0)
        return out

    # ------------------------------------------------------------------
    def solve_force_lp(self, target_side: str, f_target: float, pose: dict, kin: dict, jac: dict) -> dict:
        other = "right" if target_side == "left" else "left"
        n_t = len(kin["feet"][target_side]["world"])
        pts = np.vstack([kin["feet"][target_side]["world"], kin["feet"][other]["world"]])
        N = len(pts)
        J = np.concatenate([jac[target_side], jac[other]], axis=0)
        tau_g = self.gravity_torque(pose)
        n = len(tau_g)
        W = self.weight
        com = kin["com"]
        mu = self.mu * self.friction_scale
        nv = 3 * N + 1
        c = np.zeros(nv); c[-1] = 1.0

        A_eq, b_eq = [], []
        for k in range(3):
            row = np.zeros(nv); row[k::3] = 1.0
            A_eq.append(row)
        b_eq += [0.0, 0.0, W]
        for k in range(3):
            row = np.zeros(nv)
            for i in range(N):
                d = pts[i] - com
                if k == 0:
                    row[3 * i + 1] += -d[2]; row[3 * i + 2] += d[1]
                elif k == 1:
                    row[3 * i + 0] += d[2]; row[3 * i + 2] += -d[0]
                else:
                    row[3 * i + 0] += -d[1]; row[3 * i + 1] += d[0]
            A_eq.append(row)
        b_eq += [0.0, 0.0, 0.0]
        row = np.zeros(nv)
        for i in range(n_t):
            row[3 * i + 2] = 1.0
        A_eq.append(row); b_eq.append(f_target * W)

        A_ub, b_ub = [], []
        # Conservative inscribed regular-polygon friction cone (Nf=8).
        # The polygon lies inside the circular cone sqrt(fx^2+fy^2) <= mu fz.
        nf = 8
        edge = mu * math.cos(math.pi / nf)
        for i in range(N):
            for k in range(nf):
                th = (2.0 * k + 1.0) * math.pi / nf
                row = np.zeros(nv)
                row[3 * i + 0] = math.cos(th)
                row[3 * i + 1] = math.sin(th)
                row[3 * i + 2] = -edge
                A_ub.append(row); b_ub.append(0.0)
        eff = np.array([self.limits[name][2] for name in self.act_names])
        Jt = J.reshape(N * 3, n).T
        for j in range(n):
            row = np.zeros(nv); row[:3 * N] = Jt[j]; row[-1] = -eff[j]
            A_ub.append(row); b_ub.append(tau_g[j])
            row = np.zeros(nv); row[:3 * N] = -Jt[j]; row[-1] = -eff[j]
            A_ub.append(row); b_ub.append(-tau_g[j])
        for i in range(N):
            row = np.zeros(nv); row[3 * i + 2] = -1.0
            A_ub.append(row); b_ub.append(0.0)
        bounds = [(None, None)] * (3 * N) + [(0.0, 5.0)]
        for i in range(N):
            bounds[3 * i + 2] = (0.0, None)
        res = linprog(c, A_ub=np.asarray(A_ub), b_ub=np.asarray(b_ub),
                      A_eq=np.asarray(A_eq), b_eq=np.asarray(b_eq),
                      bounds=bounds, method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9,
                               "ipm_optimality_tolerance": 1e-9})
        if not res.success:
            return {"feasible": False, "status": res.message}
        f = res.x[:3 * N]
        t = float(res.x[-1])
        tau = tau_g - Jt @ f
        normal = f[2::3].reshape(2, -1)
        cops, copm = {}, {}
        for k, s in enumerate((target_side, other)):
            w = normal[k]
            P = pts[k * n_t:(k + 1) * n_t]
            cop = (w @ P[:, :2]) / max(w.sum(), 1e-9)
            cops[s] = cop.tolist()
            full = self.sole[s][1]
            copm[s] = point_polygon_distance(cop, full)
        fr = np.sqrt(f.reshape(N,3)[:,0]**2 + f.reshape(N,3)[:,1]**2) / np.maximum(f.reshape(N,3)[:,2]*self.mu, 1e-9)
        res_force = np.linalg.norm(np.array([f[0::3].sum(), f[1::3].sum(), f[2::3].sum()]) - np.array([0.0, 0.0, W]))
        mom = np.zeros(3)
        for i in range(N):
            mom += np.cross(pts[i] - com, f[3 * i:3 * i + 3])
        return {
            "feasible": True, "t": t,
            "max_torque_util": float(np.max(np.abs(tau) / eff)),
            "tau": tau.tolist(),
            "tau_util": (np.abs(tau) / eff).tolist(),
            "joint_names": self.act_names,
            "normal_share": {"target": float(normal[0].sum() / W), "other": float(normal[1].sum() / W)},
            "cops": cops, "cop_margin_m": copm,
            "min_cop_margin_m": float(min(copm.values())),
            "friction_util": float(np.max(fr)),
            "min_normal_n": float(normal.min()),
            "residual_force_n": float(res_force),
            "residual_moment_nm": float(np.linalg.norm(mom)),
            "status": res.message,
        }

    def evaluate(self, params: dict, target_side: str, f_target: float) -> dict:
        pose = self.pose(params)
        if not pose["ok"]:
            return {"feasible": False, "reason": pose["reason"], "t": 10.0}
        kin = self.kinematics(pose)
        zmin = min(float(kin["feet"][s]["world"][:, 2].min()) for s in ("left", "right"))
        if abs(zmin) > 5e-3:
            return {"feasible": False, "reason": f"sole zmin {zmin:.4f}", "t": 10.0}
        jac = self.contact_jacobians(pose, kin)
        lp = self.solve_force_lp(target_side, f_target, pose, kin, jac)
        lp.update({"pose": {k: float(v) for k, v in params.items()}, "q": pose["q"],
                   "com": kin["com"].tolist(), "zmin": zmin})
        if lp.get("feasible"):
            q = pose["q"]
            jm = []
            for name, val in q.items():
                lo, hi, _ = self.limits[name]
                jm.append(min(val - lo, hi - val))
            lp["min_joint_margin_rad"] = float(min(jm))
        return lp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="test")
    ap.add_argument("--target", type=float, default=0.85)
    ap.add_argument("--side", default="left")
    ap.add_argument("--cop-margin", type=float, default=0.005)
    ap.add_argument("--friction-scale", type=float, default=1.0)
    ap.add_argument("--seed-json", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--de-maxiter", type=int, default=60)
    ap.add_argument("--de-popsize", type=int, default=10)
    ap.add_argument("--symmetric", action="store_true")
    args = ap.parse_args()
    proto = load_protocol()
    fm = FeasibilityModel(proto)
    fm.set_cop_margin(args.cop_margin)
    fm.friction_scale = args.friction_scale
    print(f"total mass {fm.total_mass:.6f} kg (protocol {proto['model']['loaded_mass_kg']:.6f})")
    print(f"cop margin {args.cop_margin*1000:.1f} mm; sole sample points {len(fm.sole_use['left'][0])}")

    if args.mode == "test":
        cases = [
            {"y": 0.0, "crouch": 0.03, "stance": 0.09},
            {"y": 0.03, "crouch": 0.03, "stance": 0.09, "waist_roll": -math.radians(12)},
            {"y": 0.05, "crouch": 0.06, "stance": 0.09, "waist_roll": -math.radians(15)},
        ]
        for params in cases:
            print("\nparams", params)
            for f in (0.5, 0.7, 0.8, 0.85, 0.9, 0.95):
                r = fm.evaluate(params, args.side, f)
                if r.get("feasible"):
                    print(f"  f={f:.2f} feasible t={r['t']:.3f} copmargin={r['min_cop_margin_m']*1000:.1f}mm "
                          f"fric={r['friction_util']:.3f} normal={r['normal_share']} "
                          f"resF={r['residual_force_n']:.2e} resM={r['residual_moment_nm']:.2e} "
                          f"jointmargin={r['min_joint_margin_rad']:.3f}rad")
                else:
                    print(f"  f={f:.2f} infeasible: {r.get('reason', r.get('status'))}")

    elif args.mode == "optimize":
        if args.seed_json:
            seed = {k: v for k, v in json.loads(Path(args.seed_json).read_text()).items() if k in PARAM_NAMES}
        else:
            seed = {"y": 0.05, "crouch": 0.06, "stance": 0.09,
                    "waist_roll": -math.radians(15), "roll": 0.0, "pitch": 0.0,
                    "arm_roll": 0.0, "elbow": 0.0, "foot_yaw": 0.0,
                    "stagger": 0.0, "waist_pitch": 0.0, "arm_pitch": 0.0}

        def cost(x):
            params = dict(zip(PARAM_NAMES, x))
            r = fm.evaluate(params, args.side, args.target)
            if not r.get("feasible"):
                return 10.0
            return r["t"] + 2.0 * max(0.0, 0.006 - r["min_cop_margin_m"]) / 0.006

        x0 = np.array([seed[n] for n in PARAM_NAMES])
        r0 = cost(x0)
        print(f"seed cost {r0:.4f}")
        res = differential_evolution(
            cost, PARAM_BOUNDS, x0=x0, maxiter=args.de_maxiter,
            popsize=args.de_popsize, tol=1e-4, mutation=(0.4, 1.0),
            recombination=0.7, polish=False, seed=7, workers=1, updating="immediate",
        )
        print("DE", res.fun, res.message)
        best = dict(zip(PARAM_NAMES, res.x))
        # local polish with Powell
        pol = minimize(cost, res.x, method="Powell",
                       bounds=PARAM_BOUNDS, options={"maxiter": 400, "xtol": 1e-5, "ftol": 1e-5})
        if pol.fun < res.fun:
            best = dict(zip(PARAM_NAMES, pol.x))
            print("Powell", pol.fun)
        r = fm.evaluate(best, args.side, args.target)
        out = {"target": args.target, "side": args.side, "cop_margin_m": args.cop_margin,
               "best_params": best, "result": r}
        print(json.dumps({k: v for k, v in out.items() if k != "result"}, indent=2))
        if r.get("feasible"):
            print(f"BEST t={r['t']:.4f} maxutil={r['max_torque_util']:.4f} "
                  f"copmargin={r['min_cop_margin_m']*1000:.1f}mm fric={r['friction_util']:.3f} "
                  f"normal={r['normal_share']} jointmargin={r['min_joint_margin_rad']:.3f}")
            top = sorted(zip(r["joint_names"], r["tau_util"]), key=lambda kv: -kv[1])[:6]
            print("top torque util", [(n, round(u, 3)) for n, u in top])
        if args.out:
            Path(args.out).write_text(json.dumps(out, indent=2) + "\n")

    elif args.mode == "sweep":
        targets = [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95]
        results = []
        outdir = ROOT / ("artifacts/m2_feasibility_sym" if args.symmetric else "artifacts/m2_feasibility")
        outdir.mkdir(parents=True, exist_ok=True)
        bounds = list(PARAM_BOUNDS)
        if args.symmetric:
            for k in ("foot_yaw", "stagger", "waist_pitch", "arm_pitch"):
                bounds[PARAM_NAMES.index(k)] = (0.0, 0.0)
        for f in targets:
            if f <= 0.60:
                seed = {"y": 0.0, "crouch": 0.03, "stance": 0.09, "waist_roll": 0.0}
                mi, ps = 25, 6
            elif f <= 0.75:
                seed = {"y": 0.02, "crouch": 0.04, "stance": 0.09, "waist_roll": -math.radians(8)}
                mi, ps = 30, 7
            elif f <= 0.85:
                seed = {"y": 0.05, "crouch": 0.06, "stance": 0.09, "waist_roll": -math.radians(15)}
                mi, ps = 45, 8
            else:
                seed = {"y": 0.08, "crouch": 0.08, "stance": 0.08,
                        "waist_roll": -math.radians(22), "arm_roll": -0.3}
                mi, ps = 60, 9

            def cost(x, side="left", target=f):
                params = dict(zip(PARAM_NAMES, x))
                r = fm.evaluate(params, side, target)
                if not r.get("feasible"):
                    return 10.0
                return r["t"] + 2.0 * max(0.0, 0.006 - r["min_cop_margin_m"]) / 0.006

            x0 = np.array([seed.get(n, 0.0) for n in PARAM_NAMES])
            res = differential_evolution(
                cost, bounds, x0=x0, maxiter=mi, popsize=ps,
                tol=1e-4, mutation=(0.4, 1.0), recombination=0.7,
                polish=False, seed=11 + int(f * 100), workers=1,
                updating="immediate",
            )
            pol = minimize(cost, res.x, method="Powell", bounds=bounds,
                           options={"maxiter": 500, "xtol": 1e-5, "ftol": 1e-5})
            xb = pol.x if pol.fun < res.fun else res.x
            best = dict(zip(PARAM_NAMES, xb))
            rl = fm.evaluate(best, "left", f)
            # mirror to right
            mirror = dict(best)
            for k in ("y", "waist_roll", "arm_roll", "foot_yaw", "stagger", "roll", "waist_yaw", "arm_yaw"):
                if k in mirror:
                    mirror[k] = -mirror[k]
            rr = fm.evaluate(mirror, "right", f)
            row = {"target": f, "left": rl, "left_params": best,
                   "right_mirror": rr, "right_params": mirror,
                   "de_fun": float(res.fun), "pol_fun": float(pol.fun)}
            results.append(row)
            print(f"\n=== target {f:.2f} ===")
            for side, r in (("left", rl), ("right", rr)):
                if r.get("feasible"):
                    top = sorted(zip(r["joint_names"], r["tau_util"]), key=lambda kv: -kv[1])[:4]
                    print(f"  {side}: t={r['t']:.3f} maxutil={r['max_torque_util']:.3f} "
                          f"cop={r['min_cop_margin_m']*1000:.1f}mm fric={r['friction_util']:.2f} "
                          f"joint={r['min_joint_margin_rad']:.2f}rad normal={r['normal_share']} "
                          f"resF={r['residual_force_n']:.2e} top={[(n,round(u,2)) for n,u in top]}")
                else:
                    print(f"  {side}: INFEASIBLE {r.get('reason', r.get('status'))}")
            (outdir / f"target_{int(round(f*100)):03d}.json").write_text(json.dumps(row, indent=2) + "\n")
        (outdir / "sweep.json").write_text(json.dumps(results, indent=2) + "\n")
        print("\nwrote", outdir / "sweep.json")

    elif args.mode == "eval":
        params = json.loads(Path(args.seed_json).read_text())
        r = fm.evaluate(params, args.side, args.target)
        print(json.dumps(r, indent=2)[:4000])


if __name__ == "__main__":
    main()
