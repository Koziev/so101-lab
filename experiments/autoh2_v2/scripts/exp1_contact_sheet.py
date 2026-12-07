#!/usr/bin/env python3
"""Contact sheet and diagnostic plot for the preserved exp1 failure video."""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--exp1-dir", type=Path, default=ROOT.parent / "exp1")
    ap.add_argument("--outdir", type=Path, default=ROOT / "artifacts" / "baseline")
    args = ap.parse_args(argv)

    telemetry = args.exp1_dir / "artifacts" / "telemetry" / "trial_001.csv"
    video = args.exp1_dir / "artifacts" / "videos" / "trial_001_failure.mp4"
    if not telemetry.exists() or not video.exists():
        print(f"missing exp1 telemetry or video: {telemetry} {video}", file=sys.stderr)
        return 1
    rows = list(csv.DictReader(open(telemetry)))
    t = np.array([float(r["t_sim"]) for r in rows])
    pitch = np.array([float(r["pitch_deg"]) for r in rows])
    roll = np.array([float(r["roll_deg"]) for r in rows])
    z = np.array([float(r["base_z"]) for r in rows])
    fl = np.array([float(r["left_normal_force"]) for r in rows])
    fr = np.array([float(r["right_normal_force"]) for r in rows])

    args.outdir.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(11, 8), sharex=True)
    ax[0].plot(t, roll, label="roll")
    ax[0].plot(t, pitch, label="pitch")
    ax[0].axhline(5, color="gray", ls="--", lw=0.8)
    ax[0].axhline(-5, color="gray", ls="--", lw=0.8)
    ax[0].set_ylabel("deg")
    ax[0].legend(loc="best")
    ax[0].set_title("exp1 trial_001: first-instability evidence")
    ax[1].plot(t, z, label="base COM z")
    ax[1].set_ylabel("m")
    ax[1].legend(loc="best")
    ax[2].plot(t, fl, label="left normal force")
    ax[2].plot(t, fr, label="right normal force")
    ax[2].set_ylabel("N")
    ax[2].set_xlabel("measured time (s)")
    ax[2].legend(loc="best")
    fig.tight_layout()
    plot_path = args.outdir / "exp1_first_instability.png"
    fig.savefig(plot_path, dpi=130)
    plt.close(fig)

    events = [0.0, 3.354, 3.946, 4.454, 4.592, 4.808, 5.5, 8.0]
    frames = []
    tmp = args.outdir / "_exp1_frames"
    tmp.mkdir(parents=True, exist_ok=True)
    for k, tt in enumerate(events):
        tt = min(tt, float(t[-1]) - 0.05)
        p = tmp / f"{k:02d}_{tt:.3f}.png"
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{tt:.3f}",
             "-i", str(video), "-frames:v", "1", str(p)],
            check=True, timeout=120,
        )
        frames.append((tt, p))
    from PIL import Image, ImageDraw

    imgs = [Image.open(p).convert("RGB") for _, p in frames]
    w, h = imgs[0].size
    cols = 3
    rows_n = int(np.ceil(len(imgs) / cols))
    sheet = Image.new("RGB", (w * cols, h * rows_n), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, ((tt, _), im) in enumerate(zip(frames, imgs)):
        r, c = divmod(i, cols)
        sheet.paste(im, (c * w, r * h))
        draw.rectangle([c * w, r * h, c * w + 170, r * h + 22], fill=(0, 0, 0))
        draw.text((c * w + 5, r * h + 4), f"exp1 t={tt:.2f}s", fill=(255, 255, 255))
    sheet_path = args.outdir / "exp1_contact_sheet.png"
    sheet.save(sheet_path)
    print(f"wrote {plot_path} and {sheet_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
