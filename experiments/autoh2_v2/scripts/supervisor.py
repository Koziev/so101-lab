#!/usr/bin/env python3
"""Restartable, dry-run-by-default supervisor for AutoH2 v2.

No automatic relaunch.  Approval verifies frozen hashes and moves the gate to
M1.  M1/M2 milestones require explicit three-trial validation batches; a single
passing trial never advances a milestone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trusted.hashes import sha256_file, verify_frozen
from trusted.protocol import HASHES_PATH, PROTOCOL_PATH, load_protocol
from scripts.state import (
    STATE_PATH,
    approve_evaluator,
    budget_exhausted,
    init_state,
    ingest_result,
    load_state,
    resume_command_for_gate,
    save_state,
    set_status,
    start_validation_batch,
    validation_trial_command,
)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="create state.json from the current protocol")
    p.add_argument("--force", action="store_true")

    sub.add_parser("status", help="print state and resume information")

    p = sub.add_parser("check", help="verify frozen hashes and approval manifest")
    p.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)

    p = sub.add_parser("ingest", help="ingest one evaluator result.json")
    p.add_argument("result", type=Path)
    p.add_argument("--hypothesis", default="")

    sub.add_parser("approve-evaluator", help="human approval to start M1")

    p = sub.add_parser("start-validation", help="open an explicit M1/M2 validation batch")
    p.add_argument("--stage", choices=["M1", "M2"], required=True)
    p.add_argument("--batch-id", default=None)

    sub.add_parser("dry-run", help="print the next command without launching it")
    sub.add_parser("resume", help="print state and exact resume command")

    p = sub.add_parser("record-iteration", help="record a manual research iteration")
    p.add_argument("--hypothesis", required=True)
    p.add_argument("--decision", default="")
    p.add_argument("--trial-id", default="")

    p = sub.add_parser("set-status", help="manual status transition with reason")
    p.add_argument("status")
    p.add_argument("--reason", default="")

    args = ap.parse_args(argv)
    state = load_state()

    if args.cmd == "init":
        if STATE_PATH.exists() and not args.force:
            print(f"state exists at {STATE_PATH}; use --force to reset", file=sys.stderr)
            return 1
        state = init_state(load_protocol())
        save_state(state)
        _print(state)
        return 0

    if args.cmd == "status":
        _print(state)
        return 0

    if args.cmd == "check":
        protocol = load_protocol(args.protocol)
        if not protocol.get("frozen"):
            print("protocol is not frozen; hash enforcement inactive")
            return 0
        ok, problems = verify_frozen(protocol, HASHES_PATH)
        if ok and state.get("approved_protocol_manifest_sha256"):
            current_manifest = sha256_file(HASHES_PATH)
            if current_manifest != state.get("approved_protocol_manifest_sha256"):
                ok = False
                problems.append("approved protocol manifest hash changed")
        if not ok:
            set_status(state, "BLOCKED", "trusted hash mismatch: " + "; ".join(problems))
            state["last_exit"] = {"kind": "hash_check", "ok": False, "problems": problems}
            save_state(state)
            _print({"ok": False, "problems": problems, "status": "BLOCKED"})
            return 1
        state["protocol_frozen"] = True
        save_state(state)
        _print({"ok": True, "problems": []})
        return 0

    if args.cmd == "ingest":
        if not args.result.exists():
            print(f"missing result {args.result}", file=sys.stderr)
            return 1
        with open(args.result, "r", encoding="utf-8") as f:
            result = json.load(f)
        protocol = load_protocol()
        if protocol.get("frozen"):
            hashes_ok, problems = verify_frozen(protocol, HASHES_PATH)
            if not hashes_ok:
                set_status(state, "BLOCKED", "frozen hash verification failed on ingest")
                save_state(state)
                _print({"ingest": {"accepted": False, "reason": "; ".join(problems)}, "state": state})
                return 1
        outcome = ingest_result(
            state, result, str(args.result), hypothesis=args.hypothesis,
            expected_protocol_version=protocol.get("protocol_version"),
            protocol=protocol,
        )
        save_state(state)
        _print({"ingest": outcome, "state": state})
        return 0 if outcome.get("accepted") else 1

    if args.cmd == "approve-evaluator":
        protocol = load_protocol()
        if not protocol.get("frozen"):
            print("protocol is not frozen; cannot approve", file=sys.stderr)
            return 1
        hashes_ok, problems = verify_frozen(protocol, HASHES_PATH)
        if not hashes_ok:
            set_status(state, "BLOCKED", "frozen hash verification failed: " + "; ".join(problems))
            save_state(state)
            _print({"ok": False, "problems": problems, "status": "BLOCKED"})
            return 1
        manifest_hash = sha256_file(HASHES_PATH)
        ok, reason = approve_evaluator(state, protocol, manifest_hash, True)
        if not ok:
            print(reason, file=sys.stderr)
            return 1
        save_state(state)
        _print(state)
        return 0

    if args.cmd == "start-validation":
        protocol = load_protocol()
        if protocol.get("frozen"):
            hashes_ok, problems = verify_frozen(protocol, HASHES_PATH)
            if not hashes_ok:
                set_status(state, "BLOCKED", "frozen hash verification failed on batch start")
                save_state(state)
                _print({"ok": False, "problems": problems, "status": "BLOCKED"})
                return 1
        batch_id, reason = start_validation_batch(state, args.stage, args.batch_id)
        save_state(state)
        if not batch_id:
            print(reason, file=sys.stderr)
            _print(state)
            return 1
        _print(
            {
                "batch_id": batch_id,
                "stage": args.stage,
                "trial_command": validation_trial_command(args.stage, batch_id),
                "state": state,
            }
        )
        return 0

    if args.cmd in ("dry-run", "resume"):
        status = state.get("status")
        gate = state.get("gate")
        if status == "AWAITING_EVALUATOR_APPROVAL":
            cmd = "python3 scripts/supervisor.py check && python3 scripts/supervisor.py approve-evaluator"
            note = "awaiting human approval; no M1/M2 trial may be launched"
        elif status == "AWAITING_HUMAN_REVIEW":
            cmd = "python3 scripts/supervisor.py status"
            note = "human review required; no further trial is authorized"
        elif gate in ("M1", "M2"):
            active_id = state.get("validation", {}).get("active_batch_id")
            batch = next(
                (b for b in state.get("validation", {}).get("batches", [])
                 if b.get("batch_id") == active_id and b.get("status") == "OPEN"),
                None,
            )
            if batch:
                cmd = validation_trial_command(batch["stage"], batch["batch_id"])
                note = f"open validation batch {batch['batch_id']}; run exactly the required trials"
            else:
                cmd = f"python3 scripts/supervisor.py start-validation --stage {gate}"
                note = "no open validation batch; start one explicitly"
        else:
            cmd = "python3 scripts/supervisor.py status"
            note = "no authorized trial command for this state"
        _print(
            {
                "status": status,
                "gate": gate,
                "budget_exhausted": budget_exhausted(state),
                "resume_command": cmd,
                "state_resume_command": state.get("resume_command"),
                "note": note,
            }
        )
        return 0

    if args.cmd == "record-iteration":
        state["usage"]["manual_iterations"] = int(state["usage"]["manual_iterations"]) + 1
        state["hypothesis_history"].append(
            {
                "time_utc": __import__("datetime").datetime.now(
                    __import__("datetime").timezone.utc
                ).isoformat(),
                "kind": "manual_iteration",
                "hypothesis": args.hypothesis,
                "decision": args.decision,
                "trial_id": args.trial_id,
            }
        )
        if budget_exhausted(state):
            set_status(state, "BUDGET_EXHAUSTED", "budget cap reached")
        save_state(state)
        _print(state)
        return 0

    if args.cmd == "set-status":
        set_status(state, args.status, args.reason or None)
        save_state(state)
        _print(state)
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
