#!/usr/bin/env python3
"""CLI entry point for a single AutoH2 v2 trial.

Examples
--------
Provisional infrastructure smoke test (allowed before evaluator approval):
    python3 scripts/run_trial.py --stage SMOKE --controller stand_m1 \
        --controller-config config/controller_smoke.json --duration 3 --settle 1 \
        --outdir artifacts/smoke --video --allow-unfrozen

M1 validation trial after approval:
    python3 scripts/run_trial.py --stage M1 --controller stand_m1 \
        --controller-config config/controller_m1.json --duration 30 --settle 2 \
        --outdir artifacts/trials --video
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trusted.protocol import PROTOCOL_PATH, load_protocol
from trusted.runner import run_trial


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=["SMOKE", "M1", "M2", "smoke", "m1", "m2"], required=True)
    ap.add_argument("--controller", default=None)
    ap.add_argument("--controller-config", type=Path, default=None)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--settle", type=float, default=None)
    ap.add_argument("--outdir", type=Path, default=ROOT / "artifacts" / "trials")
    ap.add_argument("--trial-id", default=None)
    ap.add_argument("--video", dest="video", action="store_true", default=True)
    ap.add_argument("--no-video", dest="video", action="store_false")
    ap.add_argument("--video-views", default="front,side")
    ap.add_argument("--gui", action="store_true")
    ap.add_argument("--allow-unfrozen", action="store_true")
    ap.add_argument("--urdf-root", default=None)
    ap.add_argument("--urdf", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--parent-checkpoint", default=None)
    ap.add_argument("--hypothesis", default="")
    ap.add_argument("--notes", default="")
    ap.add_argument("--trial-mode", choices=["smoke", "tuning", "validation"], default=None)
    ap.add_argument("--batch-id", default=None)
    args = ap.parse_args(argv)

    protocol = load_protocol(args.protocol)
    stage = args.stage.upper()
    controller = args.controller or ("stand_m1" if stage in ("M1", "SMOKE") else "transfer_m2")
    if args.controller_config is None:
        args.controller_config = ROOT / "config" / (
            "controller_smoke.json" if stage == "SMOKE" else
            ("controller_m1.json" if stage == "M1" else "controller_m2.json")
        )
    views = [v.strip() for v in args.video_views.split(",") if v.strip()]
    if stage in ("M1", "M2"):
        if args.allow_unfrozen:
            print("M1/M2 cannot use --allow-unfrozen", file=sys.stderr)
            return 2
        if args.protocol.resolve() != PROTOCOL_PATH.resolve():
            print(
                "M1/M2 must use the canonical approved protocol path: "
                f"{PROTOCOL_PATH}",
                file=sys.stderr,
            )
            return 2
    # After freeze, hash enforcement is not user-bypassable.  The flag is only
    # meaningful for provisional infrastructure smoke tests before freeze.
    allow_unfrozen = (not bool(protocol.get("frozen"))) and bool(args.allow_unfrozen)
    if protocol.get("frozen") and args.allow_unfrozen:
        print("protocol is frozen; ignoring --allow-unfrozen and enforcing hashes", file=sys.stderr)
    result = run_trial(
        stage=stage,
        controller_name=controller,
        controller_config_path=args.controller_config,
        protocol=protocol,
        duration=args.duration,
        settle=args.settle,
        outdir=args.outdir,
        trial_id=args.trial_id,
        video=bool(args.video),
        video_views=views,
        gui=bool(args.gui),
        allow_unfrozen=allow_unfrozen,
        urdf_root=args.urdf_root,
        urdf_rel=args.urdf,
        seed=args.seed,
        parent_checkpoint=args.parent_checkpoint,
        hypothesis=args.hypothesis,
        notes=args.notes,
        trial_mode=args.trial_mode,
        batch_id=args.batch_id,
    )
    summary = {
        k: result.get(k)
        for k in ("trial_id", "stage", "controller", "status", "passed",
                  "first_failure", "diagnostics", "trial_dir")
    }
    print(json.dumps(summary, indent=2))
    return 0 if result.get("passed") else 1


if __name__ == "__main__":
    sys.exit(main())
