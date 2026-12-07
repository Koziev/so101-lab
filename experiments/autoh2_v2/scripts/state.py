#!/usr/bin/env python3
"""Restartable supervisor state, validation batches and authorization.

No automatic relaunch.  A single passing trial never advances a milestone:
M1/M2 milestones require an explicit validation batch of exactly three fresh
trials with identical frozen hashes, all three passing.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
from pathlib import Path
from typing import Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
STATE_PATH = ROOT / "artifacts" / "state.json"

STATUSES = {
    "BOOTSTRAP",
    "AWAITING_EVALUATOR_APPROVAL",
    "RUNNING",
    "MILESTONE_PASSED",
    "AWAITING_HUMAN_REVIEW",
    "BLOCKED",
    "BUDGET_EXHAUSTED",
    "FAILED",
}

DEFAULT_BUDGET = {
    "wall_time_s": 4 * 3600,
    "trials": 200,
    "workers": 4,
    "manual_iterations": 12,
    "sessions": 3,
}

VALIDATION_BATCH_SIZE = 3
VALID_TRIAL_MODES = ("smoke", "tuning", "validation")


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat()


def default_state(protocol: Optional[dict] = None) -> dict:
    return {
        "protocol_version": None if protocol is None else protocol.get("protocol_version"),
        "protocol_frozen": False if protocol is None else bool(protocol.get("frozen")),
        "protocol_hashes_sha256": None,
        "approved_protocol_manifest_sha256": None,
        "gate": "M0",
        "status": "BOOTSTRAP",
        "incumbent_checkpoint": None,
        "incumbent_hash": None,
        "trial_counter": 0,
        "hypothesis_history": [],
        "budget": dict(DEFAULT_BUDGET),
        "usage": {
            "wall_time_s": 0.0,
            "trials": 0,
            "manual_iterations": 0,
            "sessions": 1,
            "tokens": "unknown",
            "cost": "unknown",
        },
        "budget_exhausted": False,
        "accounted_trial_ids": [],
        "ingested_trial_ids": [],
        "validation": {"active_batch_id": None, "batches": []},
        "milestones": {
            "M1": {"validation_passed": False, "batch_id": None},
            "M2": {"validation_passed": False, "batch_id": None},
        },
        "evaluator_approval": None,
        "last_exit": None,
        "pending_review": None,
        "resume_command": "python3 scripts/supervisor.py status  # inspect state",
        "updated_utc": _now(),
    }


def _migrate(state: dict) -> dict:
    state.setdefault("accounted_trial_ids", [])
    state.setdefault("ingested_trial_ids", [])
    state.setdefault("milestones", {
        "M1": {"validation_passed": False, "batch_id": None},
        "M2": {"validation_passed": False, "batch_id": None},
    })
    state.setdefault("evaluator_approval", None)
    state.setdefault("approved_protocol_manifest_sha256", None)
    state.setdefault("budget_exhausted", False)

    validation = state.setdefault("validation", {})
    batches = validation.setdefault("batches", [])
    active_id = validation.get("active_batch_id")
    # Old r3 states stored a duplicated active_batch dictionary.  Convert it
    # to a canonical batch in the batches list plus an active_batch_id.
    legacy = validation.pop("active_batch", None)
    if isinstance(legacy, dict):
        legacy_id = legacy.get("batch_id")
        if legacy_id:
            existing = next((b for b in batches if b.get("batch_id") == legacy_id), None)
            if existing is None:
                batches.append(legacy)
                existing = legacy
            if existing.get("status") == "OPEN":
                active_id = legacy_id
    validation["active_batch_id"] = active_id
    for batch in batches:
        batch.setdefault("launched_trials", [
            {"trial_id": t.get("trial_id"), "sequence": i + 1}
            for i, t in enumerate(batch.get("trials", []))
            if t.get("trial_id")
        ])
        batch.setdefault("required_trials", VALIDATION_BATCH_SIZE)
        batch.setdefault("failure_reason", None)
    return state


def load_state(path: Path = STATE_PATH) -> dict:
    if not path.exists():
        return default_state()
    with open(path, "r", encoding="utf-8") as f:
        return _migrate(json.load(f))


def save_state(state: dict, path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_utc"] = _now()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, sort_keys=True)
        f.write("\n")
    tmp.replace(path)


def init_state(protocol: dict, path: Path = STATE_PATH) -> dict:
    state = default_state(protocol)
    if protocol.get("frozen"):
        state["status"] = "AWAITING_EVALUATOR_APPROVAL"
        state["pending_review"] = "evaluator/model audit freeze"
    save_state(state, path)
    return state


def set_status(state: dict, status: str, pending_review: Optional[str] = None) -> None:
    if status not in STATUSES:
        raise ValueError(f"unknown status {status}")
    state["status"] = status
    state["pending_review"] = pending_review


def budget_exhausted(state: dict) -> bool:
    b = state["budget"]
    u = state["usage"]
    return bool(
        state.get("budget_exhausted", False)
        or float(u["wall_time_s"]) >= float(b["wall_time_s"])
        or int(u["trials"]) >= int(b["trials"])
        or int(u["manual_iterations"]) >= int(b["manual_iterations"])
        or int(u["sessions"]) > int(b["sessions"])
    )


def _mark_budget(state: dict) -> None:
    if budget_exhausted(state):
        state["budget_exhausted"] = True
        if state.get("status") == "RUNNING":
            set_status(state, "BUDGET_EXHAUSTED", "budget cap reached")


def trial_hashes(result: dict) -> dict:
    return {
        "protocol_version": result.get("protocol_version"),
        "controller": result.get("controller"),
        "controller_code_sha256": result.get("controller_code_sha256"),
        "controller_config_sha256": result.get("controller_config_sha256"),
        "urdf_sha256": result.get("urdf_sha256"),
        "collision_assets_sha256": result.get("collision_assets_sha256"),
        "all_assets_sha256": result.get("all_assets_sha256"),
        "simulation_timestep_s": result.get("simulation_timestep_s"),
        "settle_s": result.get("settle_s"),
        "duration_requested_s": result.get("duration_requested_s"),
        "initialization_hash": result.get("initialization_hash"),
    }


def _all_known_trial_ids(state: dict) -> set:
    ids = set(state.get("accounted_trial_ids", []))
    ids.update(state.get("ingested_trial_ids", []))
    for batch in state.get("validation", {}).get("batches", []):
        for t in batch.get("trials", []):
            ids.add(t.get("trial_id"))
        for t in batch.get("launched_trials", []):
            ids.add(t.get("trial_id"))
    return {x for x in ids if x}


def is_ingested_trial_id(state: dict, trial_id: str) -> bool:
    if not trial_id:
        return False
    if trial_id in state.get("ingested_trial_ids", []):
        return True
    for batch in state.get("validation", {}).get("batches", []):
        for t in batch.get("trials", []):
            if t.get("trial_id") == trial_id:
                return True
    return False


def is_duplicate_trial_id(state: dict, trial_id: str) -> bool:
    return bool(trial_id) and trial_id in _all_known_trial_ids(state)


def record_resource_use(
    state: dict,
    result: dict,
    result_path: Optional[str] = None,
) -> bool:
    """Idempotent accounting by trial_id; returns True if newly counted."""
    trial_id = result.get("trial_id")
    if not trial_id:
        return False
    if trial_id in state.get("accounted_trial_ids", []):
        return False
    state.setdefault("accounted_trial_ids", []).append(trial_id)
    state["usage"]["trials"] = int(state["usage"]["trials"]) + 1
    state["trial_counter"] = int(state.get("trial_counter", 0)) + 1
    state["usage"]["wall_time_s"] = float(state["usage"]["wall_time_s"]) + float(
        result.get("wall_time_s", 0.0) or 0.0
    )
    _mark_budget(state)
    state["last_exit"] = {
        "kind": "resource_accounted",
        "trial_id": trial_id,
        "result": result_path,
        "wall_time_s": result.get("wall_time_s"),
    }
    return True


def _active_batch(state: dict) -> Optional[dict]:
    active_id = state.get("validation", {}).get("active_batch_id")
    if not active_id:
        return None
    batch = _find_batch(state, active_id)
    if batch and batch.get("status") == "OPEN":
        return batch
    return None


def _find_batch(state: dict, batch_id: str) -> Optional[dict]:
    for batch in state.get("validation", {}).get("batches", []):
        if batch.get("batch_id") == batch_id:
            return batch
    return None


def _authorize_stage(
    state: dict,
    stage: str,
    protocol: dict,
    for_ingest: bool = False,
) -> Tuple[bool, str]:
    stage = stage.upper()
    if not for_ingest and budget_exhausted(state):
        return False, "resource budget exhausted"
    status = state.get("status")
    if status in ("BLOCKED", "FAILED"):
        return False, f"state status is {status}"
    if status == "BUDGET_EXHAUSTED" and not for_ingest:
        return False, "resource budget exhausted"
    if protocol.get("protocol_version") and state.get("protocol_version") not in (
        None, protocol.get("protocol_version")
    ):
        return False, "protocol version mismatch between state and protocol"
    if stage == "M1":
        if state.get("gate") != "M1":
            return False, "gate is not M1; M1 is not authorized"
        if status not in (("RUNNING", "BUDGET_EXHAUSTED") if for_ingest else ("RUNNING",)):
            return False, "M1 requires status RUNNING after explicit evaluator approval"
        if not state.get("protocol_frozen"):
            return False, "protocol is not frozen"
        return True, ""
    if stage == "M2":
        if state.get("gate") != "M2":
            return False, "gate is not M2; M2 cannot start before M1 passes"
        allowed = ("RUNNING", "MILESTONE_PASSED")
        if for_ingest:
            allowed = allowed + ("BUDGET_EXHAUSTED",)
        if status not in allowed:
            return False, f"M2 requires RUNNING/MILESTONE_PASSED, got {status}"
        if not state.get("milestones", {}).get("M1", {}).get("validation_passed"):
            return False, "M1 validation batch has not passed"
        if not state.get("protocol_frozen"):
            return False, "protocol is not frozen"
        return True, ""
    return False, f"unknown stage {stage}"


def authorize_trial(
    state: dict,
    stage: str,
    trial_mode: str,
    batch_id: Optional[str],
    protocol: dict,
    for_ingest: bool = False,
) -> Tuple[bool, str]:
    stage = stage.upper()
    mode = (trial_mode or "").lower()
    if mode not in VALID_TRIAL_MODES:
        return False, f"invalid trial_mode {trial_mode}"
    if stage == "SMOKE":
        if mode != "smoke":
            return False, "SMOKE requires trial_mode=smoke"
        if not for_ingest and budget_exhausted(state):
            return False, "resource budget exhausted"
        if state.get("status") in ("BLOCKED", "FAILED"):
            return False, f"state status is {state.get('status')}"
        if state.get("status") == "BUDGET_EXHAUSTED" and not for_ingest:
            return False, "resource budget exhausted"
        return True, ""
    if stage not in ("M1", "M2"):
        return False, f"unknown stage {stage}"
    if mode not in ("tuning", "validation"):
        return False, f"{stage} requires trial_mode=tuning or validation"
    ok, reason = _authorize_stage(state, stage, protocol, for_ingest=for_ingest)
    if not ok:
        return False, reason
    if mode == "validation":
        batch = _active_batch(state)
        if not batch:
            return False, f"no open validation batch for {stage}"
        if batch.get("stage") != stage:
            return False, f"open validation batch is for {batch.get('stage')}"
        if not batch_id or batch.get("batch_id") != batch_id:
            return False, "validation_batch_id does not match the open batch"
        launched_ids = [t.get("trial_id") for t in batch.get("launched_trials", [])]
        if for_ingest:
            # The caller must pass a trial that was registered at launch.
            return True, ""
        required = int(batch.get("required_trials", VALIDATION_BATCH_SIZE))
        if len(batch.get("trials", [])) != len(launched_ids):
            return False, "previous validation trial has not been ingested"
        if len(launched_ids) >= required:
            return False, "validation batch launch limit reached"
    return True, ""


def start_validation_batch(
    state: dict,
    stage: str,
    batch_id: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    stage = stage.upper()
    if stage not in ("M1", "M2"):
        return None, f"validation batch stage must be M1 or M2, got {stage}"
    protocol_version = state.get("protocol_version")
    ok, reason = _authorize_stage(
        state, stage, {"protocol_version": protocol_version, "frozen": state.get("protocol_frozen")}
    )
    if not ok:
        return None, reason
    if _active_batch(state):
        return None, "a validation batch is already open"
    batch_id = batch_id or f"{stage.lower()}_validation_{_dt.datetime.now(_dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    if _find_batch(state, batch_id):
        return None, f"validation batch id already exists: {batch_id}"
    batch = {
        "batch_id": batch_id,
        "stage": stage,
        "status": "OPEN",
        "created_utc": _now(),
        "closed_utc": None,
        "protocol_version": state.get("protocol_version"),
        "required_trials": VALIDATION_BATCH_SIZE,
        "expected_hashes": None,
        "trials": [],
        "launched_trials": [],
        "failure_reason": None,
    }
    state.setdefault("validation", {"active_batch_id": None, "batches": []})
    state["validation"]["batches"].append(batch)
    state["validation"]["active_batch_id"] = batch_id
    state["last_exit"] = {"kind": "validation_batch_started", "batch_id": batch_id, "stage": stage}
    return batch_id, ""


def _close_batch(state: dict, batch: dict, status: str, reason: Optional[str] = None) -> None:
    batch["status"] = status
    batch["closed_utc"] = _now()
    if reason:
        batch["failure_reason"] = reason
    if state.get("validation", {}).get("active_batch_id") == batch.get("batch_id"):
        state["validation"]["active_batch_id"] = None


def register_validation_launch(
    state: dict,
    stage: str,
    batch_id: str,
    trial_id: str,
) -> Tuple[bool, str]:
    """Register a validation launch before physics starts.

    The launch list is canonical and persisted.  A launch is allowed only when
    all prior launched validation trials have been ingested.  This enforces
    sequential execution and prevents selecting three successes from a larger
    set of completed attempts.
    """
    stage = stage.upper()
    if budget_exhausted(state):
        return False, "resource budget exhausted"
    batch = _active_batch(state)
    if not batch or batch.get("batch_id") != batch_id:
        return False, "no matching open validation batch"
    if batch.get("stage") != stage:
        return False, "validation batch stage mismatch"
    if is_duplicate_trial_id(state, trial_id):
        return False, f"duplicate trial_id {trial_id}"
    launched = batch.setdefault("launched_trials", [])
    if len(batch.get("trials", [])) != len(launched):
        return False, "previous validation trial has not been ingested"
    required = int(batch.get("required_trials", VALIDATION_BATCH_SIZE))
    if len(launched) >= required:
        return False, "validation batch launch limit reached"
    launched.append(
        {
            "trial_id": trial_id,
            "sequence": len(launched) + 1,
            "registered_utc": _now(),
        }
    )
    state["last_exit"] = {
        "kind": "validation_launch_registered",
        "batch_id": batch_id,
        "trial_id": trial_id,
        "sequence": len(launched),
    }
    return True, ""


def fail_validation_launch(
    state: dict,
    stage: str,
    batch_id: str,
    trial_id: str,
    reason: str,
) -> None:
    batch = _active_batch(state)
    if batch and batch.get("batch_id") == batch_id:
        _close_batch(state, batch, "FAILED", f"launch failed for {trial_id}: {reason}")
        state["status"] = "RUNNING"
        state["last_exit"] = {
            "kind": "validation_launch_failed",
            "batch_id": batch_id,
            "trial_id": trial_id,
            "reason": reason,
        }


def validate_result(result: dict) -> list:
    problems = []
    required = (
        "trial_id", "stage", "trial_mode", "status", "passed", "criteria",
        "protocol_version", "controller", "controller_config_sha256",
        "controller_code_sha256", "urdf_sha256", "collision_assets_sha256",
        "all_assets_sha256", "simulation_timestep_s", "settle_s",
        "duration_requested_s", "initialization_hash",
    )
    for key in required:
        if key not in result:
            problems.append(f"missing {key}")
    if result.get("stage") not in ("M1", "M2", "SMOKE"):
        problems.append("stage must be M1, M2 or SMOKE")
    if result.get("trial_mode") not in VALID_TRIAL_MODES:
        problems.append("invalid trial_mode")
    if result.get("status") not in ("valid", "invalid"):
        problems.append("status must be valid or invalid")
    if not isinstance(result.get("passed"), bool):
        problems.append("passed must be boolean")
    if result.get("trial_mode") == "validation" and not result.get("validation_batch_id"):
        problems.append("validation result missing validation_batch_id")
    return problems


def _hash_mismatch(expected: dict, actual: dict) -> list:
    keys = (
        "protocol_version", "controller", "controller_code_sha256",
        "controller_config_sha256", "urdf_sha256", "collision_assets_sha256",
        "all_assets_sha256", "simulation_timestep_s", "settle_s",
        "duration_requested_s", "initialization_hash",
    )
    return [k for k in keys if expected.get(k) != actual.get(k)]


def ingest_result(
    state: dict,
    result: dict,
    result_path: Optional[str] = None,
    hypothesis: str = "",
    expected_protocol_version: Optional[str] = None,
    protocol: Optional[dict] = None,
) -> dict:
    """Ingest one evaluator result.  Returns ``{accepted, reason, batch_status}``.

    The caller saves the mutated state.  Duplicate trial IDs are rejected
    before any usage or milestone change.
    """
    trial_id = result.get("trial_id")
    if is_ingested_trial_id(state, trial_id):
        state["last_exit"] = {
            "kind": "duplicate_ingest_rejected",
            "trial_id": trial_id,
            "result": result_path,
        }
        return {"accepted": False, "reason": f"duplicate trial_id {trial_id}"}

    problems = validate_result(result)
    if expected_protocol_version and result.get("protocol_version") != expected_protocol_version:
        problems.append("protocol version mismatch")
    if problems:
        state["last_exit"] = {
            "kind": "invalid_result_rejected",
            "problems": problems,
            "result": result_path,
        }
        return {"accepted": False, "reason": "; ".join(problems)}

    stage = result["stage"].upper()
    mode = result["trial_mode"]
    batch_id = result.get("validation_batch_id")
    if protocol is None:
        protocol = {"protocol_version": state.get("protocol_version"), "frozen": state.get("protocol_frozen")}
    ok, reason = authorize_trial(state, stage, mode, batch_id, protocol, for_ingest=True)
    if not ok:
        state["last_exit"] = {
            "kind": "result_rejected_authorization",
            "reason": reason,
            "trial_id": trial_id,
            "result": result_path,
        }
        return {"accepted": False, "reason": reason}

    record_resource_use(state, result, result_path)
    state.setdefault("ingested_trial_ids", []).append(trial_id)
    entry = {
        "time_utc": _now(),
        "trial_id": trial_id,
        "stage": stage,
        "trial_mode": mode,
        "validation_batch_id": batch_id,
        "hypothesis": hypothesis or result.get("hypothesis", ""),
        "passed": bool(result.get("passed")),
        "status": result.get("status"),
        "first_failure": result.get("first_failure"),
        "result": result_path,
    }
    state.setdefault("hypothesis_history", []).append(entry)

    batch_status = None
    if mode == "smoke":
        state["last_exit"] = {"kind": "smoke_ingested", "trial_id": trial_id, "result": result_path}
        _mark_budget(state)
        return {"accepted": True, "reason": "", "batch_status": None}

    if mode == "tuning":
        if stage == "M1":
            state["status"] = "RUNNING"
        elif stage == "M2":
            state["status"] = "RUNNING"
        state["last_exit"] = {"kind": "tuning_ingested", "trial_id": trial_id, "result": result_path}
        _mark_budget(state)
        return {"accepted": True, "reason": "", "batch_status": None}

    # Validation.
    batch = _active_batch(state)
    if not batch:
        state["last_exit"] = {
            "kind": "validation_rejected_no_open_batch",
            "trial_id": trial_id,
            "result": result_path,
        }
        return {"accepted": False, "reason": "no open validation batch"}
    if batch.get("batch_id") != batch_id:
        state["last_exit"] = {
            "kind": "validation_rejected_batch_mismatch",
            "trial_id": trial_id,
            "expected": batch.get("batch_id"),
            "got": batch_id,
        }
        return {"accepted": False, "reason": "validation_batch_id mismatch"}
    if batch.get("stage") != stage:
        return {"accepted": False, "reason": "validation stage mismatch"}
    launched_ids = [t.get("trial_id") for t in batch.get("launched_trials", [])]
    if trial_id not in launched_ids:
        state["last_exit"] = {
            "kind": "validation_rejected_not_launched",
            "trial_id": trial_id,
            "batch_id": batch_id,
        }
        return {
            "accepted": False,
            "reason": "validation trial was not registered at launch",
        }
    if any(t.get("trial_id") == trial_id for t in batch.get("trials", [])):
        return {"accepted": False, "reason": f"duplicate trial_id {trial_id}"}

    hashes = trial_hashes(result)
    if batch.get("expected_hashes") is None:
        batch["expected_hashes"] = hashes
    trial_entry = {
        "trial_id": trial_id,
        "status": result.get("status"),
        "passed": bool(result.get("passed")),
        "result": result_path,
        "hashes": hashes,
        "first_failure": result.get("first_failure"),
    }
    mismatch = _hash_mismatch(batch["expected_hashes"], hashes)
    if mismatch:
        batch["trials"].append(trial_entry)
        _close_batch(state, batch, "FAILED", "mixed hashes: " + ",".join(mismatch))
        state["status"] = "RUNNING"
        state["last_exit"] = {
            "kind": "validation_batch_failed",
            "batch_id": batch_id,
            "reason": "mixed hashes",
            "mismatch": mismatch,
            "trial_id": trial_id,
        }
        _mark_budget(state)
        return {"accepted": True, "reason": "batch failed: mixed hashes", "batch_status": "FAILED"}

    batch["trials"].append(trial_entry)
    batch_status = batch["status"]

    if result.get("status") == "invalid" or not result.get("passed"):
        _close_batch(state, batch, "FAILED", "validation trial failed")
        state["status"] = "RUNNING"
        state["last_exit"] = {
            "kind": "validation_batch_failed",
            "batch_id": batch_id,
            "trial_id": trial_id,
            "first_failure": result.get("first_failure"),
        }
        _mark_budget(state)
        return {"accepted": True, "reason": "batch failed", "batch_status": "FAILED"}

    if len(batch["trials"]) > int(batch.get("required_trials", VALIDATION_BATCH_SIZE)):
        _close_batch(state, batch, "FAILED", "too many trials")
        state["status"] = "RUNNING"
        return {"accepted": True, "reason": "batch failed: too many trials", "batch_status": "FAILED"}

    if len(batch["trials"]) < int(batch.get("required_trials", VALIDATION_BATCH_SIZE)):
        state["last_exit"] = {
            "kind": "validation_trial_ingested",
            "batch_id": batch_id,
            "trial_id": trial_id,
            "batch_status": "OPEN",
            "trials": len(batch["trials"]),
        }
        _mark_budget(state)
        return {"accepted": True, "reason": "", "batch_status": "OPEN"}

    # Exactly three passing, hash-identical trials.
    _close_batch(state, batch, "PASSED")
    state["status"] = "MILESTONE_PASSED" if stage == "M1" else "AWAITING_HUMAN_REVIEW"
    state["incumbent_checkpoint"] = batch_id
    state["incumbent_hash"] = result.get("controller_config_sha256")
    state.setdefault("milestones", {})[stage] = {
        "validation_passed": True,
        "batch_id": batch_id,
        "trials": [t["trial_id"] for t in batch["trials"]],
    }
    if stage == "M1":
        state["gate"] = "M2"
        state["pending_review"] = "M1 validation passed; M2 not started"
        state["resume_command"] = resume_command_for_gate("M2")
    else:
        state["pending_review"] = "M2 validation passed; stop before any later gate"
        state["resume_command"] = "python3 scripts/supervisor.py status  # M2 passed; awaiting human review"
    state["last_exit"] = {
        "kind": "validation_batch_passed",
        "batch_id": batch_id,
        "stage": stage,
        "trials": [t["trial_id"] for t in batch["trials"]],
    }
    _mark_budget(state)
    return {"accepted": True, "reason": "", "batch_status": "PASSED"}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_approved_manifest(
    state: dict,
    manifest_path: Path,
    protocol_path: Path,
) -> Tuple[bool, str]:
    """Verify the current manifest and protocol against the approval record.

    The runner calls this before every M1/M2 trial.  Missing approval or a
    changed manifest/protocol is rejected; this is separate from the general
    hash freeze check.
    """
    approved = state.get("approved_protocol_manifest_sha256")
    if not approved:
        return False, "missing approved_protocol_manifest_sha256"
    try:
        current_manifest = _sha256_file(manifest_path)
    except Exception as exc:
        return False, f"cannot hash approved manifest: {exc}"
    if current_manifest != approved:
        return False, "current manifest hash does not match approved manifest hash"
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        expected_protocol = manifest.get("model", {}).get("config/protocol.json")
        current_protocol = _sha256_file(protocol_path)
    except Exception as exc:
        return False, f"cannot verify approved protocol hash: {exc}"
    if not expected_protocol:
        return False, "approved manifest has no protocol hash"
    if current_protocol != expected_protocol:
        return False, "current protocol hash does not match approved manifest"
    return True, ""


def approve_evaluator(
    state: dict,
    protocol: dict,
    manifest_sha256: str,
    hashes_ok: bool,
) -> Tuple[bool, str]:
    if state.get("status") != "AWAITING_EVALUATOR_APPROVAL":
        return False, f"status is {state.get('status')}, not AWAITING_EVALUATOR_APPROVAL"
    if not protocol.get("frozen"):
        return False, "protocol is not frozen"
    if not hashes_ok:
        return False, "frozen hash verification failed"
    state["evaluator_approval"] = {
        "approved_utc": _now(),
        "approved_by": "human reviewer (recorded by CLI)",
        "protocol_version": protocol.get("protocol_version"),
        "approved_protocol_manifest_sha256": manifest_sha256,
        "scope": "evaluator/model audit freeze",
    }
    state["approved_protocol_manifest_sha256"] = manifest_sha256
    state["protocol_version"] = protocol.get("protocol_version")
    state["protocol_frozen"] = True
    state["gate"] = "M1"
    set_status(state, "RUNNING", None)
    state["resume_command"] = resume_command_for_gate("M1")
    state["last_exit"] = {"kind": "evaluator_approved", "gate": "M1"}
    return True, ""


def resume_command_for_gate(gate: str) -> str:
    if gate == "M0":
        return "python3 scripts/supervisor.py check && python3 scripts/supervisor.py approve-evaluator"
    if gate == "M1":
        return (
            "python3 scripts/run_trial.py --stage M1 --controller stand_m1 "
            "--controller-config config/controller_m1.json --duration 30 --settle 2 "
            "--outdir artifacts/trials --trial-mode tuning --video"
        )
    if gate == "M2":
        return (
            "python3 scripts/run_trial.py --stage M2 --controller transfer_m2 "
            "--controller-config config/controller_m2.json --duration 30 --settle 2 "
            "--outdir artifacts/trials --trial-mode tuning --video"
        )
    return "python3 scripts/supervisor.py status"


def validation_trial_command(stage: str, batch_id: str, trials: int = 3) -> str:
    stage = stage.upper()
    if stage == "M1":
        ctl = "stand_m1"; cfg = "config/controller_m1.json"
    elif stage == "M2":
        ctl = "transfer_m2"; cfg = "config/controller_m2.json"
    else:
        raise ValueError(f"unsupported stage {stage}")
    return (
        f"python3 scripts/run_trial.py --stage {stage} --controller {ctl} "
        f"--controller-config {cfg} --duration 30 --settle 2 "
        f"--outdir artifacts/trials --trial-mode validation --batch-id {batch_id} --video"
    )
