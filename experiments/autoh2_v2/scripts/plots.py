#!/usr/bin/env python3
"""Telemetry plots and event-aligned contact sheets for a recorded trial."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load(trial_dir: Path):
    result = json.load(open(trial_dir / "result.json"))
    telemetry = result.get("telemetry", str(trial_dir / "telemetry.csv.gz"))
    df = pd.read_csv(telemetry)
    return result, df


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    import matplotlib.pyplot as plt

    plt.close(fig)


def make_plots(trial_dir: Path, outdir: Path) -> list:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    result, df = _load(trial_dir)
    out = []
    t = df["t_sim"].to_numpy()

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, df["com_x"], label="COM x")
    ax[0].plot(t, df["com_y"], label="COM y")
    ax[0].plot(t, df["cop_x"], label="CoP x", alpha=0.8)
    ax[0].plot(t, df["cop_y"], label="CoP y", alpha=0.8)
    ax[0].set_ylabel("m")
    ax[0].legend(loc="best", ncol=2)
    ax[0].set_title(f"{result['trial_id']} {result['stage']}: COM / CoP")
    ax[1].plot(t, df["com_margin_m"], label="signed COM margin")
    ax[1].axhline(0.0, color="k", lw=0.8)
    ax[1].set_ylabel("m")
    ax[1].legend(loc="best")
    ax[2].plot(t, df["support_area_m2"], label="support area")
    ax[2].set_ylabel("m^2")
    ax[2].set_xlabel("measured time (s)")
    ax[2].legend(loc="best")
    p = outdir / "com_cop_support.png"
    _save(fig, p)
    out.append(str(p))

    fig, ax = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    ax[0].plot(t, df["roll_deg"], label="roll")
    ax[0].plot(t, df["pitch_deg"], label="pitch")
    ax[0].axhline(10, color="gray", ls="--", lw=0.8)
    ax[0].axhline(-10, color="gray", ls="--", lw=0.8)
    ax[0].set_ylabel("deg")
    ax[0].legend(loc="best")
    ax[0].set_title(f"{result['trial_id']} attitude and pelvis height")
    ax[1].plot(t, df["pelvis_z"], label="pelvis link z")
    ax[1].set_ylabel("m")
    ax[1].set_xlabel("measured time (s)")
    ax[1].legend(loc="best")
    p = outdir / "attitude_height.png"
    _save(fig, p)
    out.append(str(p))

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, df["left_normal_force_n"], label="left foot Fn")
    ax[0].plot(t, df["right_normal_force_n"], label="right foot Fn")
    ax[0].set_ylabel("N")
    ax[0].legend(loc="best")
    ax[0].set_title(f"{result['trial_id']} foot loads and clearance")
    ax[1].plot(t, df["left_normal_force_n"] / (df["left_normal_force_n"] + df["right_normal_force_n"] + 1e-9), label="left load frac")
    ax[1].plot(t, df["right_normal_force_n"] / (df["left_normal_force_n"] + df["right_normal_force_n"] + 1e-9), label="right load frac")
    ax[1].set_ylabel("fraction")
    ax[1].legend(loc="best")
    ax[2].plot(t, df["left_clearance_m"], label="left foot AABB min z")
    ax[2].plot(t, df["right_clearance_m"], label="right foot AABB min z")
    ax[2].set_ylabel("m")
    ax[2].set_xlabel("measured time (s)")
    ax[2].legend(loc="best")
    p = outdir / "foot_load_clearance.png"
    _save(fig, p)
    out.append(str(p))

    # Joint tracking and torque saturation for leg joints.
    joints = [c[len("q_"):] for c in df.columns if c.startswith("q_") and "des_" not in c]
    leg = [j for j in joints if "hip" in j or "knee" in j or "ankle" in j]
    fig, ax = plt.subplots(2, 1, figsize=(11, 8), sharex=True)
    for j in leg:
        ax[0].plot(t, np.abs(df["qdes_" + j] - df["q_" + j]), label=j, lw=0.8)
    ax[0].set_ylabel("|q_des - q| rad")
    ax[0].set_title(f"{result['trial_id']} leg tracking and effort saturation")
    ax[0].legend(loc="best", ncol=2, fontsize=6)
    sat = np.zeros(len(df), dtype=float)
    for j in joints:
        sat += (np.abs(df["tau_cmd_" + j]) >= df["lim_effort_" + j] - 1e-6).astype(float)
    ax[1].plot(t, sat, label="saturated joints per step")
    ax[1].set_ylabel("count")
    ax[1].set_xlabel("measured time (s)")
    ax[1].legend(loc="best")
    p = outdir / "joint_tracking_saturation.png"
    _save(fig, p)
    out.append(str(p))

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(t, df["pelvis_drift_m"], label="pelvis drift")
    ax.plot(t, df["left_foot_drift_m"], label="left foot drift")
    ax.plot(t, df["right_foot_drift_m"], label="right foot drift")
    ax.axhline(0.03, color="gray", ls="--", lw=0.8)
    ax.set_ylabel("m")
    ax.set_xlabel("measured time (s)")
    ax.legend(loc="best")
    ax.set_title(f"{result['trial_id']} drift")
    p = outdir / "drift.png"
    _save(fig, p)
    out.append(str(p))
    return out


def _event_times(result: dict, df: pd.DataFrame) -> list:
    duration = float(df["t_sim"].iloc[-1])
    times = [0.0, 0.25 * duration, 0.5 * duration, 0.75 * duration, duration - 0.05]
    # Peak transfer / first strong asymmetry.
    total = df["left_normal_force_n"] + df["right_normal_force_n"] + 1e-9
    frac = df["left_normal_force_n"] / total
    idx = int(np.argmax(np.abs(frac - 0.5)))
    times.append(float(df["t_sim"].iloc[idx]))
    # First attitude or nonfoot event.
    flags = df["fall_flag"].to_numpy()
    if flags.any():
        times.append(float(df["t_sim"].iloc[int(np.flatnonzero(flags)[0])]))
    # First instability: |roll| or |pitch| > 5 deg.
    bad = (df["roll_deg"].abs() > 5) | (df["pitch_deg"].abs() > 5)
    if bad.any():
        times.append(float(df["t_sim"].iloc[int(np.flatnonzero(bad.to_numpy())[0])]))
    # Unique, sorted, bounded.
    out = []
    for x in sorted(times):
        x = max(0.0, min(x, duration - 0.02))
        if not out or abs(x - out[-1]) > 0.08:
            out.append(x)
    return out


def _extract_frame(video: Path, t: float, out: Path) -> bool:
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{t:.3f}",
             "-i", str(video), "-frames:v", "1", str(out)],
            check=True, timeout=120,
        )
        return out.exists()
    except Exception:
        return False


def make_contact_sheet(trial_dir: Path, video: Path, view: str, out: Path) -> str | None:
    from PIL import Image, ImageDraw

    result, df = _load(trial_dir)
    events = _event_times(result, df)
    frames = []
    tmp = trial_dir / "plots" / "_frames" / view
    for k, t in enumerate(events):
        p = tmp / f"{k:02d}_{t:.2f}.png"
        if _extract_frame(video, t, p):
            frames.append((t, p))
    if not frames:
        return None
    imgs = [Image.open(p).convert("RGB") for _, p in frames]
    w, h = imgs[0].size
    cols = min(3, len(imgs))
    rows = int(np.ceil(len(imgs) / cols))
    sheet = Image.new("RGB", (w * cols, h * rows), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, ((t, _), im) in enumerate(zip(frames, imgs)):
        r, c = divmod(i, cols)
        sheet.paste(im, (c * w, r * h))
        draw.rectangle([c * w, r * h, c * w + 150, r * h + 22], fill=(0, 0, 0))
        draw.text((c * w + 5, r * h + 4), f"{view} t={t:.2f}s", fill=(255, 255, 255))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)
    return str(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trial-dir", type=Path, required=True)
    ap.add_argument("--video", type=Path, default=None, help="front view video for a contact sheet")
    ap.add_argument("--side-video", type=Path, default=None)
    args = ap.parse_args(argv)
    plots_dir = args.trial_dir / "plots"
    plots = make_plots(args.trial_dir, plots_dir)
    sheets = []
    if args.video and args.video.exists():
        p = make_contact_sheet(args.trial_dir, args.video, "front", plots_dir / "contact_sheet_front.png")
        if p:
            sheets.append(p)
    if args.side_video and args.side_video.exists():
        p = make_contact_sheet(args.trial_dir, args.side_video, "side", plots_dir / "contact_sheet_side.png")
        if p:
            sheets.append(p)
    print(json.dumps({"plots": plots, "contact_sheets": sheets}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
