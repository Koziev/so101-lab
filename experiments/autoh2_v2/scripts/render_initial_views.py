#!/usr/bin/env python3
"""Render front/side initialization views with diagnostic overlays.

The images are produced from the unmodified H2 URDF and the same nominal
initialization pose used by the controller.  They are visualization only and
do not alter any frozen protocol or trial result.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
import sys

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from controller.hold import HoldPolicy
from trusted.metrics import convex_hull_2d, polygon_area, signed_com_margin
from trusted.plant import H2Plant
from trusted.protocol import load_protocol, model_constants

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def font(size: int, bold: bool = False):
    path = FONT_BOLD if bold and Path(FONT_BOLD).exists() else FONT
    return ImageFont.truetype(path, size)


def project_factory(view, proj, width, height):
    V = np.array(view, dtype=float).reshape(4, 4).T
    P = np.array(proj, dtype=float).reshape(4, 4).T

    def project(pt):
        clip = P @ V @ np.array([float(pt[0]), float(pt[1]), float(pt[2]), 1.0])
        if abs(clip[3]) < 1e-9:
            return None
        ndc = clip[:3] / clip[3]
        return (
            (ndc[0] * 0.5 + 0.5) * width,
            (1.0 - (ndc[1] * 0.5 + 0.5)) * height,
        )

    return project


def foot_quad_from_aabb(aabb_min, aabb_max, z=0.001):
    x0, y0 = float(aabb_min[0]), float(aabb_min[1])
    x1, y1 = float(aabb_max[0]), float(aabb_max[1])
    return np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]])


def support_from_feet(obs, pre_settle: bool):
    if pre_settle:
        pts = []
        for side in ("left", "right"):
            a0 = obs["foot"][side]["aabb_min"]
            a1 = obs["foot"][side]["aabb_max"]
            pts.extend(foot_quad_from_aabb(a0, a1, z=0.001)[:, :2])
        hull = convex_hull_2d(np.array(pts))
        return hull, "predicted from foot AABB soles"
    # Actual loaded contact points.
    pts = []
    for side in ("left", "right"):
        if obs["foot"][side]["normal_force"] > 0.01 * obs["weight_n"]:
            for c in obs["foot"][side].get("contact_points", []):
                pts.append(np.asarray(c, dtype=float)[:2])
    hull = convex_hull_2d(np.array(pts)) if pts else np.zeros((0, 2))
    return hull, "actual loaded contact points"


def cop_from_obs(obs):
    pts = []
    forces = []
    for side in ("left", "right"):
        for c in obs["foot"][side].get("contact_points", []):
            pts.append(np.asarray(c, dtype=float))
            forces.append(1.0)
    # Per-foot force is distributed uniformly over its contact points; use the
    # same convention as the runner's diagnostic CoP.
    pts2 = []
    forces2 = []
    for side in ("left", "right"):
        cps = obs["foot"][side].get("contact_points", [])
        if not cps:
            continue
        per = float(obs["foot"][side]["normal_force"]) / max(len(cps), 1)
        for c in cps:
            pts2.append(np.asarray(c, dtype=float))
            forces2.append(per)
    total = float(sum(forces2))
    if total <= 1e-9:
        return None
    return np.average(np.array(pts2), axis=0, weights=np.array(forces2))


def render_view(plant, obs, view_name: str, pre_settle: bool, outpath: Path, width=1280, height=960):
    target = [0.0, 0.0, 0.86]
    dist = 3.25
    if view_name == "front":
        eye = [dist, 0.0, 1.16]
        cam_label = "front (+x looking toward -x)"
    else:
        eye = [0.0, dist, 1.16]
        cam_label = "right side (+y looking toward -y)"
    up = [0, 0, 1]
    view = p.computeViewMatrix(eye, target, up)
    proj = p.computeProjectionMatrixFOV(48.0, width / height, 0.1, 50.0)
    _, _, rgba, _, _ = p.getCameraImage(
        width, height, viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER, shadow=True,
    )
    rgb = np.reshape(rgba, (height, width, 4))[:, :, :3]
    base = Image.fromarray(rgb.astype(np.uint8)).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    project = project_factory(view, proj, width, height)

    def P(pt):
        return project(pt)

    def line3(a, b, color, width_=2):
        pa, pb = P(a), P(b)
        if pa and pb:
            draw.line([pa, pb], fill=color, width=width_)

    def dot3(pt, color, radius=5, outline=None):
        pp = P(pt)
        if pp:
            x, y = pp
            draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=color, outline=outline, width=2)

    def text3(pt, text, color, dx=6, dy=-6):
        pp = P(pt)
        if pp:
            draw.text((pp[0] + dx, pp[1] + dy), text, font=font(15), fill=color)

    # --- ground scale and forward arrow --------------------------------
    line3([-0.55, 0.32, 0.002], [0.55, 0.32, 0.002], (255, 255, 255, 230), 4)
    line3([-0.55, 0.30, 0.002], [-0.55, 0.34, 0.002], (255, 255, 255, 230), 2)
    line3([0.55, 0.30, 0.002], [0.55, 0.34, 0.002], (255, 255, 255, 230), 2)
    text3([0.0, 0.32, 0.002], "1 m", (255, 255, 255, 240), dx=-18, dy=8)
    line3([0.0, 0.0, 0.003], [0.45, 0.0, 0.003], (255, 220, 40, 240), 5)
    text3([0.45, 0.0, 0.003], "+x forward", (255, 220, 40, 240), dx=6, dy=-8)

    # --- support polygon and footprints --------------------------------
    hull, hull_note = support_from_feet(obs, pre_settle)
    if len(hull) >= 3:
        hull3 = np.column_stack([hull, np.full(len(hull), 0.0015)])
        pts = [P(pt) for pt in hull3]
        pts = [pt for pt in pts if pt]
        if len(pts) >= 3:
            draw.polygon(pts, fill=(255, 220, 40, 55))
            draw.line(pts + [pts[0]], fill=(255, 220, 40, 245), width=3)
    for side in ("left", "right"):
        a0 = obs["foot"][side]["aabb_min"]
        a1 = obs["foot"][side]["aabb_max"]
        quad = foot_quad_from_aabb(a0, a1, z=0.002)
        pp = [P(pt) for pt in quad]
        pp = [pt for pt in pp if pt]
        if len(pp) == 4:
            draw.line(pp + [pp[0]], fill=(255, 150, 40, 230), width=2)
            text3((quad[0] + quad[2]) / 2, f"{side[0].upper()} foot", (255, 180, 80, 240), dx=-20, dy=4)

    # --- contact points and CoP ---------------------------------------
    contact_color = (80, 220, 255, 255)
    for side in ("left", "right"):
        for c in obs["foot"][side].get("contact_points", []):
            pt = np.asarray(c, dtype=float)
            dot3(pt, contact_color, radius=4, outline=(0, 80, 120, 255))
    cop = cop_from_obs(obs)
    if cop is not None:
        cp = P([cop[0], cop[1], 0.003])
        if cp:
            x, y = cp
            draw.line([x - 9, y - 9, x + 9, y + 9], fill=(255, 60, 60, 255), width=4)
            draw.line([x - 9, y + 9, x + 9, y - 9], fill=(255, 60, 60, 255), width=4)
            draw.text((x + 10, y - 18), "CoP", font=font(15, bold=True), fill=(255, 80, 80, 255))

    # --- COM and vertical projection ----------------------------------
    com = obs["com"]
    com_ground = [com[0], com[1], 0.002]
    line3(com, com_ground, (60, 255, 120, 210), 3)
    dot3(com, (60, 255, 120, 255), radius=6, outline=(0, 90, 40, 255))
    dot3(com_ground, (60, 255, 120, 255), radius=7, outline=(0, 90, 40, 255))
    cp = P(com_ground)
    if cp:
        draw.line([cp[0] - 12, cp[1], cp[0] + 12, cp[1]], fill=(60, 255, 120, 220), width=2)
        draw.line([cp[0], cp[1] - 12, cp[0], cp[1] + 12], fill=(60, 255, 120, 220), width=2)
        draw.text((cp[0] + 10, cp[1] - 28), "COM", font=font(15, bold=True), fill=(80, 255, 140, 255))

    # --- pelvis frame axes --------------------------------------------
    pelvis = obs["pelvis_pos"]
    axes = [
        ([0.20, 0, 0], (255, 70, 70, 255), "x"),
        ([0, 0.20, 0], (70, 255, 70, 255), "y"),
        ([0, 0, 0.20], (80, 150, 255, 255), "z"),
    ]
    for vec, color, label in axes:
        end = pelvis + np.array(vec)
        line3(pelvis, end, color, 3)
        text3(end, label, color, dx=4, dy=-8)
    dot3(pelvis, (255, 255, 255, 255), radius=5)

    # --- composite the diagnostic overlay over the render ----------------
    base = Image.alpha_composite(base, overlay)

    # --- side diagnostic panel (does not cover the robot) ----------------
    h0 = float(plant.protocol["model"]["h0_pelvis_m"])
    height_ratio = float(obs["pelvis_pos"][2]) / h0
    roll, pitch, yaw = (float(np.degrees(v)) for v in p.getEulerFromQuaternion(obs["base_orn"]))
    com_margin = signed_com_margin(com[:2], hull) if len(hull) >= 3 else None
    area = polygon_area(hull) if len(hull) >= 3 else 0.0
    lf = obs["foot"]["left"]
    rf = obs["foot"]["right"]
    total_force = lf["normal_force"] + rf["normal_force"]
    weight = float(obs["weight_n"])
    title = "H2 initialization pose (pre-settle)" if pre_settle else "H2 post-settle measured t = 0"
    lines = [
        title,
        "",
        f"H0 = {h0:.5f} m",
        f"pelvis link z = {obs['pelvis_pos'][2]:.5f} m  ({height_ratio:.4f} H0)",
        f"roll / pitch / yaw = {roll:+.3f} / {pitch:+.3f} / {yaw:+.3f} deg",
        f"COM = ({com[0]:+.4f}, {com[1]:+.4f}, {com[2]:.4f}) m",
        f"COM support margin = {'n/a' if com_margin is None else f'{com_margin:+.4f} m'}",
        f"support area = {area:.5f} m^2",
        f"support: {hull_note}",
        f"foot clearance: L {lf['aabb_min_z']*1000:+.2f} mm, R {rf['aabb_min_z']*1000:+.2f} mm",
        f"normal force: L {lf['normal_force']:.1f} N, R {rf['normal_force']:.1f} N",
        f"total: {total_force:.1f} N ({total_force/weight:.3f} W)",
    ]
    if cop is not None:
        lines.append(f"CoP = ({cop[0]:+.4f}, {cop[1]:+.4f}) m")
    else:
        lines.append("CoP: no contact yet (pre-settle)")
    lines.append(f"camera: {cam_label}")

    panel_w = 610
    canvas = Image.new("RGB", (width + panel_w, height), (18, 18, 22))
    canvas.paste(base.convert("RGB"), (0, 0))
    panel = Image.new("RGB", (panel_w, height), (22, 22, 28))
    pd = ImageDraw.Draw(panel)
    pd.line([0, 0, 0, height], fill=(90, 90, 105), width=2)

    y = 26
    f_title = font(22, bold=True)
    f_body = font(15)
    for i, text in enumerate(lines):
        if i == 0:
            pd.text((22, y), text, font=f_title, fill=(255, 245, 200))
            y += 34
            continue
        if not text:
            y += 10
            continue
        # Wrap long metric lines to the panel width.
        words = text.split()
        cur = ""
        for w in words:
            trial = (cur + " " + w).strip()
            if pd.textlength(trial, font=f_body) > panel_w - 44 and cur:
                pd.text((22, y), cur, font=f_body, fill=(235, 235, 235))
                y += 21
                cur = w
            else:
                cur = trial
        if cur:
            pd.text((22, y), cur, font=f_body, fill=(235, 235, 235))
            y += 21

    # Legend at the bottom of the panel.
    ly = max(y + 24, height - 260)
    pd.line([22, ly - 14, panel_w - 22, ly - 14], fill=(90, 90, 105), width=1)
    pd.text((22, ly - 4), "Overlay legend", font=font(16, bold=True), fill=(255, 245, 200))
    ly += 26

    def legend_item(color, kind, label):
        nonlocal ly
        if kind == "line":
            pd.line([26, ly + 9, 58, ly + 9], fill=color, width=4)
        elif kind == "circle":
            pd.ellipse([32, ly + 3, 50, ly + 21], fill=color, outline=(255, 255, 255), width=1)
        elif kind == "x":
            pd.line([30, ly + 4, 52, ly + 22], fill=color, width=4)
            pd.line([30, ly + 22, 52, ly + 4], fill=color, width=4)
        elif kind == "dot":
            pd.ellipse([35, ly + 7, 47, ly + 19], fill=color, outline=(255, 255, 255), width=1)
        pd.text((70, ly), label, font=f_body, fill=(225, 225, 230))
        ly += 24

    legend_item((60, 255, 120, 255), "circle", "COM and vertical projection")
    legend_item((255, 60, 60, 255), "x", "CoP (weighted contact centroid)")
    legend_item((255, 220, 40, 255), "line", "support polygon")
    legend_item((255, 150, 40, 255), "line", "foot AABB footprint")
    legend_item((80, 220, 255, 255), "dot", "actual contact point")
    legend_item((255, 70, 70, 255), "line", "pelvis x axis")
    legend_item((70, 255, 70, 255), "line", "pelvis y axis")
    legend_item((80, 150, 255, 255), "line", "pelvis z axis")

    canvas.paste(panel, (width, 0))
    outpath.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(outpath)

    metrics = {
        "view": view_name,
        "camera": cam_label,
        "pre_settle": bool(pre_settle),
        "h0_m": h0,
        "pelvis_link_z_m": float(obs["pelvis_pos"][2]),
        "height_ratio": height_ratio,
        "roll_deg": roll,
        "pitch_deg": pitch,
        "yaw_deg": yaw,
        "com_xyz_m": [float(v) for v in com],
        "com_margin_m": None if com_margin is None else float(com_margin),
        "support_area_m2": float(area),
        "support_polygon_xy": hull.tolist(),
        "support_note": hull_note,
        "left_foot_clearance_m": float(lf["aabb_min_z"]),
        "right_foot_clearance_m": float(rf["aabb_min_z"]),
        "left_normal_force_n": float(lf["normal_force"]),
        "right_normal_force_n": float(rf["normal_force"]),
        "total_normal_force_n": float(total_force),
        "total_normal_force_fraction_weight": float(total_force / weight),
        "cop_xy_m": None if cop is None else [float(cop[0]), float(cop[1])],
        "image": str(outpath),
    }
    return metrics


def make_sheet(paths, outpath, title):
    imgs = [Image.open(p).convert("RGB") for p in paths]
    w = max(im.width for im in imgs)
    h = sum(im.height for im in imgs) + 44
    sheet = Image.new("RGB", (w, h), (18, 18, 20))
    d = ImageDraw.Draw(sheet)
    d.text((18, 10), title, font=font(22, bold=True), fill=(255, 245, 200))
    y = 44
    for im in imgs:
        sheet.paste(im, ((w - im.width) // 2, y))
        y += im.height
    sheet.save(outpath)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--outdir", type=Path, default=ROOT / "artifacts" / "init_views")
    ap.add_argument("--config", type=Path, default=ROOT / "config" / "controller_smoke.json")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=960)
    args = ap.parse_args(argv)
    args.outdir.mkdir(parents=True, exist_ok=True)

    protocol = load_protocol()
    plant = H2Plant(protocol, with_ground_markers=False)
    try:
        cfg = json.load(open(args.config))
        policy = HoldPolicy(cfg, plant.model, model_constants(protocol))
        init = policy.initial_state()
        q = {n: init["q"][n] for n in plant.mov_name}
        base_link = np.array(init["base_link_position"], dtype=float)
        plant.reset(q, base_link + plant.pelvis_offset, [0, 0, 0, 1])

        # Pre-settle: no gravity for one kinematic update so the exact
        # initialization pose is preserved for the snapshot.
        p.setGravity(0.0, 0.0, 0.0)
        p.stepSimulation()
        pre = plant.observation(0.0, 0.0, "init_pre_settle", protocol)
        metrics = []
        front_pre = args.outdir / "front_initialized.png"
        side_pre = args.outdir / "side_initialized.png"
        metrics.append(render_view(plant, pre, "front", True, front_pre, args.width, args.height))
        metrics.append(render_view(plant, pre, "side", True, side_pre, args.width, args.height))
        make_sheet([front_pre, side_pre], args.outdir / "initialized_diagnostic_sheet.png",
                   "H2 initialization pose: front and right-side diagnostic views")

        # Settled t=0 snapshot: restore gravity, settle 2 s with finite-effort
        # position control, then capture the actual contact state.
        p.setGravity(*[float(v) for v in protocol["simulation"]["gravity"]])
        q_arr = np.array([q[n] for n in plant.mov_name])
        p.setJointMotorControlArray(
            plant.rid, plant.movable, p.POSITION_CONTROL,
            targetPositions=[float(v) for v in q_arr],
            forces=[float(v) for v in plant.effort],
            positionGains=[float(cfg.get("position_gain", 2.0))] * len(plant.movable),
            velocityGains=[float(cfg.get("velocity_gain", 0.5))] * len(plant.movable),
        )
        for _ in range(int(round(2.0 / plant.dt))):
            p.stepSimulation()
        settled = plant.observation(0.0, 2.0, "settled_t0", protocol)
        front_settled = args.outdir / "front_settled_t0.png"
        side_settled = args.outdir / "side_settled_t0.png"
        metrics.append(render_view(plant, settled, "front", False, front_settled, args.width, args.height))
        metrics.append(render_view(plant, settled, "side", False, side_settled, args.width, args.height))
        make_sheet([front_settled, side_settled], args.outdir / "settled_t0_diagnostic_sheet.png",
                   "H2 post-settle measured t = 0: front and right-side diagnostic views")

        out = {
            "generated_utc": __import__("datetime").datetime.now(
                __import__("datetime").timezone.utc
            ).isoformat(),
            "protocol_version": protocol["protocol_version"],
            "controller_config": str(args.config),
            "note": "Visualization only; no trial result or frozen artifact is modified.",
            "views": metrics,
            "files": [str(p) for p in [
                front_pre, side_pre, front_settled, side_settled,
                args.outdir / "initialized_diagnostic_sheet.png",
                args.outdir / "settled_t0_diagnostic_sheet.png",
            ]],
        }
        with open(args.outdir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
        print(json.dumps(out["files"], indent=2))
        return 0
    finally:
        plant.close()


if __name__ == "__main__":
    sys.exit(main())
