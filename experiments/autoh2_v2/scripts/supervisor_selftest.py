#!/usr/bin/env python3
"""Supervisor/state regression tests for AutoH2 v2.

These tests exercise validation batches, milestone transitions, duplicate
ingestion, authorization, approval, resource caps and model-hash rejection
without running PyBullet or changing the frozen protocol.
"""

from __future__ import annotations

import copy
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.state import (
    approve_evaluator,
    authorize_trial,
    budget_exhausted,
    default_state,
    ingest_result,
    is_duplicate_trial_id,
    load_state,
    record_resource_use,
    register_validation_launch,
    resume_command_for_gate,
    save_state,
    set_status,
    start_validation_batch,
    verify_approved_manifest,
)
from trusted.model import ModelVerificationError, verify_model_assets
from trusted.protocol import load_protocol
from trusted.runner import assert_new_trial_dir, run_trial


PROTO = {"protocol_version": "test-r3", "frozen": True}


def approved_state():
    state = default_state(PROTO)
    state["protocol_version"] = PROTO["protocol_version"]
    state["protocol_frozen"] = True
    set_status(state, "AWAITING_EVALUATOR_APPROVAL", "test")
    ok, reason = approve_evaluator(state, PROTO, "manifest-test", True)
    assert ok, reason
    return state


def result(
    trial_id: str,
    stage: str,
    mode: str,
    passed: bool,
    batch: str | None = None,
    code: str = "codeA",
    config: str = "cfgA",
    urdf: str = "urdfA",
    assets: str = "assetsA",
    status: str = "valid",
    controller: str | None = None,
    timestep: float = 1.0 / 240.0,
    settle: float = 2.0,
    duration: float = 30.0,
    init_hash: str = "initA",
):
    return {
        "trial_id": trial_id,
        "stage": stage,
        "trial_mode": mode,
        "validation_batch_id": batch,
        "status": status,
        "passed": bool(passed),
        "criteria": {},
        "protocol_version": PROTO["protocol_version"],
        "controller": controller or ("stand_m1" if stage == "M1" else "transfer_m2"),
        "controller_code_sha256": code,
        "controller_config_sha256": config,
        "urdf_sha256": urdf,
        "collision_assets_sha256": assets,
        "all_assets_sha256": assets,
        "simulation_timestep_s": timestep,
        "settle_s": settle,
        "duration_requested_s": duration,
        "initialization_hash": init_hash,
        "wall_time_s": 1.0,
        "trial_dir": f"/tmp/{trial_id}",
        "first_failure": None,
    }


def ingest(state, res, launch: bool = True):
    if res.get("trial_mode") == "validation" and launch:
        ok, reason = register_validation_launch(
            state, res["stage"], res["validation_batch_id"], res["trial_id"]
        )
        if not ok:
            return {"accepted": False, "reason": reason}
    return ingest_result(
        state, res, f"/tmp/{res['trial_id']}/result.json",
        hypothesis="test", expected_protocol_version=PROTO["protocol_version"],
        protocol=PROTO,
    )


def main() -> int:
    tests = []

    def add(name, ok, detail=None):
        tests.append({"name": name, "ok": bool(ok), "detail": detail})

    # 1. One/two passing validation trials cannot advance M1.
    s = approved_state()
    bid, reason = start_validation_batch(s, "M1", "b-m1")
    add("m1_batch_starts", bid == "b-m1", reason)
    ingest(s, result("v1", "M1", "validation", True, bid))
    add("one_pass_no_advance", s["gate"] == "M1" and s["status"] == "RUNNING", s["status"])
    ingest(s, result("v2", "M1", "validation", True, bid))
    add("two_passes_no_advance", s["gate"] == "M1" and s["status"] == "RUNNING", s["status"])

    # 2. Three distinct, identical-hash passing trials advance M1.
    ingest(s, result("v3", "M1", "validation", True, bid))
    add(
        "three_passes_advance_m1",
        s["gate"] == "M2"
        and s["status"] == "MILESTONE_PASSED"
        and s["milestones"]["M1"]["validation_passed"],
        {"gate": s["gate"], "status": s["status"]},
    )

    # 3. M2 cannot start before M1 is marked passed.
    s2 = approved_state()
    ok, reason = authorize_trial(s2, "M2", "tuning", None, PROTO)
    add("m2_before_m1_rejected", not ok, reason)

    # 4. One/two M2 passes do not advance; three do.
    bid2, reason2 = start_validation_batch(s, "M2", "b-m2")
    add("m2_batch_starts", bid2 == "b-m2", reason2)
    ingest(s, result("m2v0", "M2", "validation", True, bid2))
    add(
        "m2_one_pass_no_advance",
        s["gate"] == "M2" and s["status"] == "MILESTONE_PASSED"
        and not s["milestones"]["M2"]["validation_passed"],
        {"status": s["status"], "gate": s["gate"]},
    )
    ingest(s, result("m2v1", "M2", "validation", True, bid2))
    add(
        "m2_two_passes_no_advance",
        s["gate"] == "M2" and s["status"] == "MILESTONE_PASSED"
        and not s["milestones"]["M2"]["validation_passed"],
        {"status": s["status"], "gate": s["gate"]},
    )
    ingest(s, result("m2v2", "M2", "validation", True, bid2))
    add(
        "three_passes_advance_m2",
        s["status"] == "AWAITING_HUMAN_REVIEW"
        and s["milestones"]["M2"]["validation_passed"],
        {"status": s["status"], "gate": s["gate"]},
    )

    # 5. A failed M2 validation trial also invalidates its batch.
    sm2f = copy.deepcopy(s)
    sm2f["status"] = "MILESTONE_PASSED"
    sm2f["milestones"]["M2"] = {"validation_passed": False, "batch_id": None}
    sm2f["validation"] = {"active_batch_id": None, "batches": []}
    b2f, _ = start_validation_batch(sm2f, "M2", "b-m2fail")
    ingest(sm2f, result("m2f1", "M2", "validation", True, b2f))
    ingest(sm2f, result("m2f2", "M2", "validation", False, b2f))
    b2f_obj = next(b for b in sm2f["validation"]["batches"] if b["batch_id"] == b2f)
    add(
        "m2_failed_trial_invalidates_batch",
        b2f_obj["status"] == "FAILED" and sm2f["gate"] == "M2"
        and not sm2f["milestones"]["M2"]["validation_passed"],
        {"batch": b2f_obj["status"], "gate": sm2f["gate"]},
    )

    # 5. Failed trial invalidates its batch and preserves it.
    sf = approved_state()
    bf, _ = start_validation_batch(sf, "M1", "b-fail")
    ingest(sf, result("f1", "M1", "validation", True, bf))
    ingest(sf, result("f2", "M1", "validation", False, bf, status="valid"))
    batch = next(b for b in sf["validation"]["batches"] if b["batch_id"] == bf)
    add(
        "failed_trial_invalidates_batch",
        batch["status"] == "FAILED" and sf["gate"] == "M1" and sf["status"] == "RUNNING",
        {"batch": batch["status"], "gate": sf["gate"]},
    )
    third = ingest(sf, result("f3", "M1", "validation", True, bf))
    add("failed_batch_cannot_continue", not third["accepted"], third)

    # 6. A new batch can be started; failed batch remains preserved.
    bf2, _ = start_validation_batch(sf, "M1", "b-next")
    add(
        "failed_batch_preserved",
        bf in [b["batch_id"] for b in sf["validation"]["batches"]]
        and bf2 == "b-next",
        [b["batch_id"] for b in sf["validation"]["batches"]],
    )

    # 7. Duplicate ingestion rejected and usage not double-counted.
    sd = approved_state()
    bd, _ = start_validation_batch(sd, "M1", "b-dup")
    r1 = result("dup1", "M1", "validation", True, bd)
    first = ingest(sd, r1)
    second = ingest(sd, r1)
    add(
        "duplicate_ingestion_rejected",
        first["accepted"] and not second["accepted"]
        and sd["usage"]["trials"] == 1,
        {"first": first, "second": second, "trials": sd["usage"]["trials"]},
    )

    # 8. Mixed controller/config hashes cannot pass a validation batch.
    sm = approved_state()
    bm, _ = start_validation_batch(sm, "M1", "b-mix")
    ingest(sm, result("mix1", "M1", "validation", True, bm, code="codeA", config="cfgA"))
    mixed = ingest(sm, result("mix2", "M1", "validation", True, bm, code="codeB", config="cfgA"))
    batch_m = next(b for b in sm["validation"]["batches"] if b["batch_id"] == bm)
    add(
        "mixed_controller_configs_fail",
        batch_m["status"] == "FAILED" and sm["gate"] == "M1",
        {"batch": batch_m["status"], "ingest": mixed},
    )

    # 9. M1 cannot start before approval.
    s_pre = default_state(PROTO)
    s_pre["status"] = "AWAITING_EVALUATOR_APPROVAL"
    s_pre["protocol_frozen"] = True
    s_pre["protocol_version"] = PROTO["protocol_version"]
    ok, reason = authorize_trial(s_pre, "M1", "tuning", None, PROTO)
    add("m1_before_approval_rejected", not ok, reason)

    # 10. Approval changes gate to M1 and writes M1 resume command.
    s_ap = default_state(PROTO)
    s_ap["status"] = "AWAITING_EVALUATOR_APPROVAL"
    s_ap["protocol_frozen"] = True
    s_ap["protocol_version"] = PROTO["protocol_version"]
    ok, reason = approve_evaluator(s_ap, PROTO, "manifest-hash", True)
    add(
        "approval_changes_gate_to_m1",
        ok and s_ap["gate"] == "M1" and s_ap["status"] == "RUNNING"
        and s_ap["approved_protocol_manifest_sha256"] == "manifest-hash"
        and "--stage M1" in s_ap["resume_command"],
        {"ok": ok, "gate": s_ap["gate"], "resume": s_ap["resume_command"]},
    )

    # 11. Resume commands cannot accidentally rerun M0 bootstrap/freeze.
    m0_cmd = resume_command_for_gate("M0")
    m1_cmd = resume_command_for_gate("M1")
    m2_cmd = resume_command_for_gate("M2")
    add(
        "resume_commands_do_not_reenter_m0",
        ("audit_m0" not in m0_cmd and "freeze_protocol" not in m0_cmd
         and "approve-evaluator" in m0_cmd and "--stage M1" in m1_cmd
         and "--stage M2" in m2_cmd),
        {"m0": m0_cmd, "m1": m1_cmd, "m2": m2_cmd},
    )

    # 12. Approval rejects a bad manifest/hash declaration.
    s_bad = copy.deepcopy(s_ap)
    s_bad["status"] = "AWAITING_EVALUATOR_APPROVAL"
    ok, reason = approve_evaluator(s_bad, PROTO, "other", False)
    add("approval_rejects_bad_hashes", not ok, reason)

    # 12. Validation requires an explicit batch.
    sv = approved_state()
    ok, reason = authorize_trial(sv, "M1", "validation", "missing", PROTO)
    add("validation_batch_required", not ok, reason)
    bv, _ = start_validation_batch(sv, "M1", "b-required")
    ok, reason = authorize_trial(sv, "M1", "validation", bv, PROTO)
    add("validation_after_start_authorized", ok, reason)

    # 13. Budget exhaustion prevents additional trials.
    sb = approved_state()
    sb["usage"]["trials"] = sb["budget"]["trials"]
    ok, reason = authorize_trial(sb, "M1", "tuning", None, PROTO)
    add("budget_exhaustion_rejects_trial", not ok and budget_exhausted(sb), reason)
    record_resource_use(sb, result("over", "M1", "tuning", True))
    add("budget_state_marked", budget_exhausted(sb), sb.get("status"))

    # 14. Duplicate trial ID ledger.
    sl = approved_state()
    record_resource_use(sl, result("ledger", "M1", "tuning", True))
    add("duplicate_trial_id_detected", is_duplicate_trial_id(sl, "ledger"), None)

    # 15. Existing trial artifacts cannot be overwritten.
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp) / "existing"
        tdir.mkdir()
        (tdir / "result.json").write_text("{}", encoding="utf-8")
        try:
            assert_new_trial_dir(tdir)
            overwrite_rejected = False
            detail = "existing trial dir not rejected"
        except FileExistsError as exc:
            overwrite_rejected = True
            detail = str(exc)
    add("existing_trial_artifacts_rejected", overwrite_rejected, detail)

    # 16. Actual loaded-model hash mismatch rejected.
    protocol = load_protocol()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        src = Path(protocol["model"]["urdf_root"]) / protocol["model"]["urdf_rel"]
        dst = tmp / "H2.urdf"
        shutil.copyfile(src, dst)
        with open(dst, "ab") as f:
            f.write(b"\n")
        try:
            verify_model_assets(protocol, urdf_root=tmp, urdf_rel="H2.urdf")
            mismatch_rejected = False
            detail = "mismatch not rejected"
        except ModelVerificationError as exc:
            mismatch_rejected = True
            detail = str(exc)
    add("loaded_model_hash_mismatch_rejected", mismatch_rejected, detail)

    # 17. Persistence tests: save/reload the actual JSON state between every
    # operation.  These catch the active_batch shared-reference bug.
    def persist(state, path):
        save_state(state, path)
        return load_state(path)

    def launch_and_ingest_persisted(state, path, res):
        ok, reason = register_validation_launch(
            state, res["stage"], res["validation_batch_id"], res["trial_id"]
        )
        if not ok:
            return state, {"accepted": False, "reason": reason}
        state = persist(state, path)
        out = ingest_result(
            state, res, f"/tmp/{res['trial_id']}/result.json",
            hypothesis="persist", expected_protocol_version=PROTO["protocol_version"],
            protocol=PROTO,
        )
        return persist(state, path), out

    def make_m1_passed(path):
        state = approved_state()
        state = persist(state, path)
        bid, reason = start_validation_batch(state, "M1", "persist-m1")
        assert bid == "persist-m1", reason
        state = persist(state, path)
        for i in range(3):
            res = result(f"persist-m1-{i}", "M1", "validation", True, bid)
            state, out = launch_and_ingest_persisted(state, path, res)
            assert out["accepted"], out
            if i < 2:
                batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
                assert state["gate"] == "M1" and batch["status"] == "OPEN"
        batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
        assert batch["status"] == "PASSED" and len(batch["trials"]) == 3
        assert state["validation"]["active_batch_id"] is None
        return state

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        state = approved_state()
        state = persist(state, path)
        bid, reason = start_validation_batch(state, "M1", "persist-m1")
        add("persist_m1_batch_start", bid == "persist-m1", reason)
        state = persist(state, path)
        for i in range(2):
            res = result(f"persist-m1-{i}", "M1", "validation", True, bid)
            state, out = launch_and_ingest_persisted(state, path, res)
            batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
            add(
                f"persist_m1_{i+1}_pass_no_advance",
                out["accepted"] and state["gate"] == "M1"
                and batch["status"] == "OPEN" and len(batch["trials"]) == i + 1,
                {"out": out, "batch": batch["status"], "trials": len(batch["trials"])},
            )
        res = result("persist-m1-2", "M1", "validation", True, bid)
        state, out = launch_and_ingest_persisted(state, path, res)
        batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
        add(
            "persist_m1_three_pass_advance",
            out["accepted"] and state["gate"] == "M2"
            and state["status"] == "MILESTONE_PASSED"
            and batch["status"] == "PASSED" and len(batch["trials"]) == 3
            and state["validation"]["active_batch_id"] is None
            and state["incumbent_checkpoint"] == bid,
            {
                "gate": state["gate"], "status": state["status"],
                "batch": batch["status"], "trials": len(batch["trials"]),
                "active": state["validation"]["active_batch_id"],
                "incumbent": state["incumbent_checkpoint"],
            },
        )
        add(
            "persist_m1_batch_history_after_reload",
            len(next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)["trials"]) == 3,
            None,
        )

        # M2 persistence, starting from the reloaded M1-passed state.
        state = persist(state, path)
        m2bid, m2reason = start_validation_batch(state, "M2", "persist-m2")
        add("persist_m2_batch_start", m2bid == "persist-m2", m2reason)
        state = persist(state, path)
        for i in range(3):
            res = result(f"persist-m2-{i}", "M2", "validation", True, m2bid)
            state, out = launch_and_ingest_persisted(state, path, res)
            if i < 2:
                batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == m2bid)
                add(
                    f"persist_m2_{i+1}_pass_no_advance",
                    out["accepted"] and batch["status"] == "OPEN"
                    and not state["milestones"]["M2"]["validation_passed"],
                    {"out": out, "batch": batch["status"]},
                )
        batch2 = next(b for b in state["validation"]["batches"] if b["batch_id"] == m2bid)
        add(
            "persist_m2_three_pass_advance",
            state["status"] == "AWAITING_HUMAN_REVIEW"
            and state["milestones"]["M2"]["validation_passed"]
            and batch2["status"] == "PASSED" and len(batch2["trials"]) == 3
            and state["validation"]["active_batch_id"] is None
            and state["incumbent_checkpoint"] == m2bid,
            {
                "status": state["status"], "batch": batch2["status"],
                "trials": len(batch2["trials"]), "active": state["validation"]["active_batch_id"],
                "incumbent": state["incumbent_checkpoint"],
            },
        )

    # 18. Failed-batch persistence and duplicate ingestion after reload.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        state = persist(approved_state(), path)
        bid, _ = start_validation_batch(state, "M1", "persist-fail")
        state = persist(state, path)
        res = result("persist-f1", "M1", "validation", True, bid)
        state, out1 = launch_and_ingest_persisted(state, path, res)
        res2 = result("persist-f2", "M1", "validation", False, bid)
        state, out2 = launch_and_ingest_persisted(state, path, res2)
        batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
        add(
            "persist_failed_batch_history",
            out1["accepted"] and out2["accepted"] and batch["status"] == "FAILED"
            and len(batch["trials"]) == 2
            and state["validation"]["active_batch_id"] is None,
            {"batch": batch["status"], "trials": len(batch["trials"])},
        )
        # Reload again and verify history survives.
        state = persist(state, path)
        batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
        add(
            "persist_failed_batch_after_reload",
            batch["status"] == "FAILED" and len(batch["trials"]) == 2,
            {"batch": batch["status"], "trials": len(batch["trials"])},
        )
        # Duplicate ingestion after reload: use the already-ingested trial id.
        dup = ingest_result(
            state, res, "/tmp/persist-f1/result.json",
            hypothesis="dup", expected_protocol_version=PROTO["protocol_version"],
            protocol=PROTO,
        )
        add(
            "persist_duplicate_ingestion_rejected",
            not dup["accepted"],
            dup,
        )

        # Sequential launch: a second launch is rejected until the first is ingested.
        seq_state = persist(approved_state(), path)
        sbid, _ = start_validation_batch(seq_state, "M1", "persist-seq")
        seq_state = persist(seq_state, path)
        ok1, r1 = register_validation_launch(seq_state, "M1", sbid, "seq-1")
        seq_state = persist(seq_state, path)
        ok2, r2 = register_validation_launch(seq_state, "M1", sbid, "seq-2")
        add(
            "validation_launch_sequence_enforced",
            ok1 and not ok2,
            {"first": (ok1, r1), "second": (ok2, r2)},
        )
        seq_res = result("seq-1", "M1", "validation", True, sbid)
        seq_out = ingest_result(
            seq_state, seq_res, "/tmp/seq-1/result.json",
            hypothesis="seq", expected_protocol_version=PROTO["protocol_version"],
            protocol=PROTO,
        )
        seq_state = persist(seq_state, path)
        ok3, r3 = register_validation_launch(seq_state, "M1", sbid, "seq-2")
        add(
            "validation_launch_after_ingest",
            seq_out["accepted"] and ok3,
            {"ingest": seq_out, "launch": (ok3, r3)},
        )

    # 19. Budget boundary: the third validation trial consumes the final trial.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        state = approved_state()
        state["budget"]["trials"] = 3
        state = persist(state, path)
        bid, _ = start_validation_batch(state, "M1", "persist-budget")
        state = persist(state, path)
        for i in range(2):
            res = result(f"persist-budget-{i}", "M1", "validation", True, bid)
            state, _ = launch_and_ingest_persisted(state, path, res)
        third = result("persist-budget-2", "M1", "validation", True, bid)
        ok, reason = register_validation_launch(state, "M1", bid, third["trial_id"])
        assert ok, reason
        state = persist(state, path)
        # Simulate the runner accounting the third trial before supervisor ingest.
        record_resource_use(state, third, "/tmp/persist-budget-2/result.json")
        state = persist(state, path)
        budget_before = (state.get("budget_exhausted"), state.get("status"))
        last_out = ingest_result(
            state, third, "/tmp/persist-budget-2/result.json",
            hypothesis="budget", expected_protocol_version=PROTO["protocol_version"],
            protocol=PROTO,
        )
        state = persist(state, path)
        batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
        add(
            "budget_exhausted_before_third_ingest",
            budget_before[0] and budget_before[1] == "BUDGET_EXHAUSTED",
            budget_before,
        )
        add(
            "budget_boundary_third_validation_recorded",
            last_out["accepted"] and state["budget_exhausted"]
            and state["gate"] == "M2" and batch["status"] == "PASSED"
            and len(batch["trials"]) == 3,
            {
                "accepted": last_out, "budget_exhausted": state["budget_exhausted"],
                "gate": state["gate"], "batch": batch["status"],
                "trials": len(batch["trials"]),
            },
        )
        ok, reason = authorize_trial(state, "M1", "tuning", None, PROTO)
        add("budget_boundary_blocks_new_launch", not ok, reason)

    # 20. Consistency of controller/timestep/settle/duration/initialization.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        state = persist(approved_state(), path)
        bid, _ = start_validation_batch(state, "M1", "persist-consistency")
        state = persist(state, path)
        r1 = result("cons-1", "M1", "validation", True, bid)
        state, out1 = launch_and_ingest_persisted(state, path, r1)
        r2 = result(
            "cons-2", "M1", "validation", True, bid,
            controller="other_controller", timestep=1.0 / 200.0,
            settle=2.5, duration=29.9, init_hash="initB",
        )
        state, out2 = launch_and_ingest_persisted(state, path, r2)
        batch = next(b for b in state["validation"]["batches"] if b["batch_id"] == bid)
        reason = batch.get("failure_reason", "")
        consistency_keys = (
            "controller", "simulation_timestep_s", "settle_s",
            "duration_requested_s", "initialization_hash",
        )
        add(
            "mixed_validation_parameters_fail",
            out1["accepted"] and out2["accepted"] and batch["status"] == "FAILED"
            and state["gate"] == "M1",
            {"out2": out2, "batch": batch["status"]},
        )
        add(
            "mixed_validation_consistency_keys_checked",
            all(k in reason for k in consistency_keys),
            reason,
        )

    # 21. Legacy duplicated active_batch object migrates to canonical batch id.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "state.json"
        old = default_state(PROTO)
        legacy_batch = {
            "batch_id": "legacy-batch",
            "stage": "M1",
            "status": "OPEN",
            "created_utc": "old",
            "closed_utc": None,
            "protocol_version": PROTO["protocol_version"],
            "required_trials": 3,
            "expected_hashes": None,
            "trials": [],
            "failure_reason": None,
        }
        old["validation"] = {
            "active_batch": legacy_batch,
            "batches": [copy.deepcopy(legacy_batch)],
        }
        save_state(old, path)
        loaded = load_state(path)
        add(
            "legacy_active_batch_migrated",
            "active_batch" not in loaded["validation"]
            and loaded["validation"]["active_batch_id"] == "legacy-batch"
            and len(loaded["validation"]["batches"]) == 1
            and loaded["validation"]["batches"][0]["batch_id"] == "legacy-batch"
            and "launched_trials" in loaded["validation"]["batches"][0],
            loaded["validation"],
        )

    # 22. Approved manifest integrity, including actual temp JSON files.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        protocol_path = tmp / "protocol.json"
        manifest_path = tmp / "protocol_hashes.json"
        protocol_path.write_text('{"protocol_version": "x"}\n', encoding="utf-8")
        manifest_path.write_text(
            json.dumps({"model": {"config/protocol.json": hashlib.sha256(protocol_path.read_bytes()).hexdigest()}}),
            encoding="utf-8",
        )
        manifest_hash = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
        s = default_state(PROTO)
        s["approved_protocol_manifest_sha256"] = manifest_hash
        ok, reason = verify_approved_manifest(s, manifest_path, protocol_path)
        add("approved_manifest_ok", ok, reason)
        missing = dict(s, approved_protocol_manifest_sha256=None)
        ok, reason = verify_approved_manifest(missing, manifest_path, protocol_path)
        add("approved_manifest_missing_rejected", not ok, reason)
        bad_manifest = dict(s, approved_protocol_manifest_sha256="wrong")
        ok, reason = verify_approved_manifest(bad_manifest, manifest_path, protocol_path)
        add("approved_manifest_mismatch_rejected", not ok, reason)
        other_protocol = tmp / "other_protocol.json"
        other_protocol.write_text('{"protocol_version": "y"}\n', encoding="utf-8")
        ok, reason = verify_approved_manifest(s, manifest_path, other_protocol)
        add("approved_protocol_mismatch_rejected", not ok, reason)

    # 23. Runner-level alternative protocol/allow-unfrozen rejection.
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        try:
            run_trial(
                stage="M1",
                controller_name="stand_m1",
                controller_config_path=ROOT / "config" / "controller_m1.json",
                protocol=PROTO,
                duration=1.0,
                settle=0.5,
                outdir=tmp / "trials",
                trial_id="allow-unfrozen-test",
                video=False,
                allow_unfrozen=True,
                trial_mode="tuning",
            )
            unfrozen_rejected = False
            detail = "allow-unfrozen was not rejected"
        except PermissionError as exc:
            unfrozen_rejected = True
            detail = str(exc)
        add("m1_allow_unfrozen_rejected", unfrozen_rejected, detail)

        other_protocol = tmp / "other_protocol.json"
        other_protocol.write_text("{}\n", encoding="utf-8")
        cmd = [
            sys.executable, str(ROOT / "scripts" / "run_trial.py"),
            "--stage", "M1",
            "--controller", "stand_m1",
            "--controller-config", str(ROOT / "config" / "controller_m1.json"),
            "--protocol", str(other_protocol),
            "--duration", "1", "--settle", "0.5",
            "--outdir", str(tmp / "trials"),
            "--no-video", "--trial-id", "alt-protocol-test",
            "--trial-mode", "tuning",
        ]
        proc = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
        add(
            "alternative_protocol_path_rejected",
            proc.returncode == 2,
            {"returncode": proc.returncode, "stderr": proc.stderr[-400:]},
        )

    all_ok = all(t["ok"] for t in tests)
    out = {
        "generated_utc": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(),
        "all_tests_ok": bool(all_ok),
        "tests": tests,
    }
    outpath = ROOT / "artifacts" / "tests" / "supervisor_selftest.json"
    outpath.parent.mkdir(parents=True, exist_ok=True)
    with open(outpath, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    print(json.dumps(out, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
