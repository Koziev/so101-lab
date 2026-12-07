#!/usr/bin/env python3
"""Freeze the trusted evaluator/model/config hashes and request human review.

Refuses to freeze if the M0 audit or evaluator self-tests are missing/failing.
After this command the trusted files must not be edited; any change requires a
new protocol version and human review.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from trusted.hashes import compute_hashes, sha256_file, verify_frozen, write_json_atomic
from trusted.protocol import (
    AUDIT_PATH, HASHES_PATH as HASH_PATH, PROTOCOL_PATH,
    load_protocol, save_protocol,
)
from scripts.state import (
    STATE_PATH, init_state, load_state, save_state, set_status,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    ap.add_argument("--audit", type=Path, default=AUDIT_PATH)
    ap.add_argument("--tests", type=Path, default=ROOT / "artifacts" / "tests" / "evaluator_selftest.json")
    ap.add_argument("--supervisor-tests", type=Path, default=ROOT / "artifacts" / "tests" / "supervisor_selftest.json")
    ap.add_argument("--hashes", type=Path, default=HASH_PATH)
    args = ap.parse_args(argv)

    protocol = load_protocol(args.protocol)
    if not args.audit.exists():
        raise SystemExit(f"missing model audit {args.audit}; run scripts/audit_m0.py first")
    with open(args.audit, "r", encoding="utf-8") as f:
        audit = json.load(f)
    if not args.tests.exists():
        raise SystemExit(f"missing evaluator tests {args.tests}; run scripts/evaluator_selftest.py first")
    with open(args.tests, "r", encoding="utf-8") as f:
        tests = json.load(f)
    if not tests.get("all_tests_ok"):
        raise SystemExit("evaluator self-tests are not all passing; cannot freeze")
    if not args.supervisor_tests.exists():
        raise SystemExit(f"missing supervisor tests {args.supervisor_tests}; run scripts/supervisor_selftest.py first")
    with open(args.supervisor_tests, "r", encoding="utf-8") as f:
        supervisor_tests = json.load(f)
    if not supervisor_tests.get("all_tests_ok"):
        raise SystemExit("supervisor self-tests are not all passing; cannot freeze")

    mc = audit.get("model_constants", {})
    required = ("h0_pelvis_m", "foot_sole_offset_m", "loaded_mass_kg", "weight_n")
    for key in required:
        if mc.get(key) is None:
            raise SystemExit(f"audit missing model constant {key}")
        if protocol["model"].get(key) is None:
            raise SystemExit(f"protocol missing model constant {key}")
        if abs(float(protocol["model"][key]) - float(mc[key])) > 1e-6:
            raise SystemExit(f"protocol/audit mismatch for {key}")

    urdf = Path(protocol["model"]["urdf_root"]) / protocol["model"]["urdf_rel"]
    if not urdf.exists():
        raise SystemExit(f"missing URDF {urdf}")
    if sha256_file(urdf) != protocol["model"]["urdf_sha256"]:
        raise SystemExit("URDF hash does not match protocol")
    if audit["urdf"]["file_sha256"] != protocol["model"]["urdf_sha256"]:
        raise SystemExit("audit URDF hash does not match protocol")
    asset_hashes = audit.get("asset_hashes", {})
    for key in ("collision_assets_sha256", "all_assets_sha256"):
        if asset_hashes.get(key) is None:
            raise SystemExit(f"audit missing {key}")
        if protocol["model"].get(key) != asset_hashes[key]:
            raise SystemExit(f"protocol/audit mismatch for {key}")

    protocol["frozen"] = True
    protocol["frozen_utc"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    save_protocol(protocol, args.protocol)

    hashes = compute_hashes(protocol)
    write_json_atomic(args.hashes, hashes)
    ok, problems = verify_frozen(protocol, args.hashes)
    if not ok:
        raise SystemExit("internal freeze verification failed: " + "; ".join(problems))

    manifest = {
        "protocol_version": protocol["protocol_version"],
        "frozen_utc": protocol["frozen_utc"],
        "protocol_sha256": sha256_file(args.protocol),
        "audit_sha256": sha256_file(args.audit),
        "evaluator_tests_sha256": sha256_file(args.tests),
        "supervisor_tests_sha256": sha256_file(args.supervisor_tests),
        "collision_assets_sha256": protocol["model"].get("collision_assets_sha256"),
        "all_assets_sha256": protocol["model"].get("all_assets_sha256"),
        "hashes": hashes,
        "approval_status": "AWAITING_EVALUATOR_APPROVAL",
        "approval_required_from": "human reviewer",
        "approval_scope": [
            "model audit, asset hashes and measured H0/weight/foot geometry",
            "evaluator definitions, validation-batch logic and supervisor tests",
            "trusted file hashes",
        ],
        "resume_command": "python3 scripts/supervisor.py check && python3 scripts/supervisor.py approve-evaluator",
        "post_approval_m1_command": (
            "python3 scripts/run_trial.py --stage M1 --controller stand_m1 "
            "--controller-config config/controller_m1.json --duration 30 --settle 2 "
            "--outdir artifacts/trials --trial-mode tuning --video"
        ),
        "validation_batch_size": 3,
        "note": "Hash equality is not a sandbox. The controller is in-process and not OS-isolated; runtime prohibited-API calls are not independently verified.",
    }
    write_json_atomic(ROOT / "artifacts" / "freeze_manifest.json", manifest)

    # Initialize/refresh the restartable supervisor state and stop for human
    # review of the evaluator/model audit.  No tuning trial is launched.
    state = load_state(STATE_PATH) if STATE_PATH.exists() else init_state(protocol)
    # Preserve usage and all prior validation batches, but this is a new
    # protocol revision: no approval carries over and no batch is active.
    state["protocol_version"] = protocol["protocol_version"]
    state["protocol_frozen"] = True
    state["protocol_hashes_sha256"] = sha256_file(args.hashes)
    state["approved_protocol_manifest_sha256"] = None
    state["evaluator_approval"] = None
    state["gate"] = "M0"
    state["validation"]["active_batch_id"] = None
    state["milestones"] = {
        "M1": {"validation_passed": False, "batch_id": None},
        "M2": {"validation_passed": False, "batch_id": None},
    }
    state["pending_review"] = "evaluator/model audit freeze r3"
    state["resume_command"] = (
        "python3 scripts/supervisor.py check && "
        "python3 scripts/supervisor.py approve-evaluator"
    )
    # Seed the duplicate-trial ledger from the existing experiment log so a
    # previously used trial ID cannot be silently reused.
    log_path = ROOT / "artifacts" / "experiment_log.jsonl"
    if log_path.exists():
        accounted = set(state.get("accounted_trial_ids", []))
        for line in log_path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            tid = rec.get("trial_id")
            if tid:
                accounted.add(tid)
        state["accounted_trial_ids"] = sorted(accounted)
        state["usage"]["trials"] = max(
            int(state["usage"].get("trials", 0)),
            len(state["accounted_trial_ids"]),
        )
    set_status(state, "AWAITING_EVALUATOR_APPROVAL", "evaluator/model audit freeze r3")
    save_state(state, STATE_PATH)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
