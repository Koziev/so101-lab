#!/usr/bin/env python
"""exp15: direction of the approach error in an evaluation's results.json (eval_commands.py with the error
components of approach.error_components).

  python tools/approach_error.py outputs/eval_v15a/results.json [--command approach]

Per split: mean (bias) and its 95 % interval, median of |.|, RMS of each component, and the share of the
across error (sum of squares) on the camera's depth / side axes and on the arm's radial / tangential axes.
Then by shape, start kind, success, and by the object's distance from the camera (quartiles)."""
import argparse
import json
import math

import numpy as np

COMPS = ["along_cm", "depth_cm", "side_cm", "radial_cm", "tangential_cm"]


def table(eps, title):
    eps = [e for e in eps if "depth_cm" in e]
    if not eps:
        print(f"{title}: no episodes with error components (re-run the evaluation with the exp15 code)")
        return
    print(f"\n{title}  (n={len(eps)})")
    print(f"  {'component':14s} {'mean':>7s} {'95% CI':>17s} {'med|.|':>7s} {'RMS':>6s}")
    for k in COMPS:
        v = np.array([e[k] for e in eps if k in e], float)
        if not len(v):
            continue
        m, se = v.mean(), v.std(ddof=1) / math.sqrt(len(v)) if len(v) > 1 else 0.0
        print(f"  {k:14s} {m:+7.2f} [{m - 1.96 * se:+6.2f}, {m + 1.96 * se:+6.2f}] {np.median(np.abs(v)):7.2f}"
              f" {math.sqrt((v ** 2).mean()):6.2f}")
    d2 = sum(e["depth_cm"] ** 2 for e in eps)
    s2 = sum(e["side_cm"] ** 2 for e in eps)
    r2 = sum(e.get("radial_cm", 0) ** 2 for e in eps)
    t2 = sum(e.get("tangential_cm", 0) ** 2 for e in eps)
    print(f"  across error: camera depth {100 * d2 / (d2 + s2):.0f} % / side {100 * s2 / (d2 + s2):.0f} %;"
          f"  arm radial {100 * r2 / (r2 + t2):.0f} % / tangential {100 * t2 / (r2 + t2):.0f} %"
          f"  (median across {np.median([e['across_cm'] for e in eps]):.2f} cm,"
          f" success {sum(e['success'] for e in eps)}/{len(eps)})")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results")
    p.add_argument("--command", default="approach")
    a = p.parse_args()
    eps = [e for e in json.load(open(a.results))["episodes"] if e["command"] == a.command]
    for split in sorted({e["split"] for e in eps}):
        table([e for e in eps if e["split"] == split], f"split {split}")
    table(eps, "all splits")
    for key in ("start",):
        for val in sorted({e[key] for e in eps}):
            table([e for e in eps if e[key] == val], f"{key} = {val}")
    shape = lambda e: e["target"].split(" ", 1)[-1]
    for val in sorted({shape(e) for e in eps}):
        table([e for e in eps if shape(e) == val], f"shape = {val}")
    for ok in (True, False):
        table([e for e in eps if e["success"] == ok], "successes" if ok else "failures")
    ok = [e for e in eps if "depth_cm" in e and "cam_dist_cm" in e]
    if ok:
        q = np.quantile([e["cam_dist_cm"] for e in ok], [0.25, 0.5, 0.75])
        edges = [-1e9, *q, 1e9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            table([e for e in ok if lo <= e["cam_dist_cm"] < hi],
                  f"object {max(lo, 0):.0f}-{hi if hi < 1e8 else 999:.0f} cm from the camera")


if __name__ == "__main__":
    main()
