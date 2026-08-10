"""One-shot S1/S2 execution wrapper for residual selector v2."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Mapping

from autorole.data.opportunity import load_opportunity_gate_data
from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_information_run import _train_runs
from autorole.train.opportunity_residual_contract import opportunity_residual_plan
from autorole.train.opportunity_residual_gate import run_opportunity_residual_gate


_UNBOUND_KEYS = {"schema", "evidence_scope", "unbound_outcome", "unbound_scope_action"}
_PLAN_KEYS = {
    "schema", "contract", "upstream", "source_snapshot", "numeric_runtime",
    "authorized_subjects", "s3_reused", "s4_opened", "held_out_test_consulted",
    "archive_members_opened", "output", "binding_state", "ready_to_execute",
}


def _atomic_json_no_replace(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            fd = -1
            stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    except FileExistsError as error:
        raise ValueError("residual selector refuses to overwrite evidence") from error
    finally:
        if fd >= 0:
            os.close(fd)
        temporary.unlink(missing_ok=True)


def execute_opportunity_residual_gate(
    contract: Mapping, provenance: Mapping, *, expected_source_snapshot_sha256: str
) -> dict:
    plan = opportunity_residual_plan(contract, provenance)
    if plan.get("ready_to_execute") is not True or plan.get("authorized_subjects") != [1, 2]:
        raise ValueError("residual selector plan is not authorized for S1/S2 execution")
    if plan.get("source_snapshot", {}).get("sha256") != expected_source_snapshot_sha256:
        raise ValueError("residual selector source snapshot differs from approved dry plan")
    repository = Path(__file__).resolve().parents[3]
    result_path = (repository / str(plan["output"])).resolve()
    if os.path.lexists(result_path):
        raise ValueError("residual selector refuses to overwrite its result")
    lease_path = result_path.with_suffix(result_path.suffix + ".lease")
    try:
        lease_fd = os.open(lease_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(lease_fd)
    except FileExistsError as error:
        raise ValueError("residual selector execution lease already exists") from error
    try:
        data = load_opportunity_gate_data(phase="train_design")
        unbound = run_opportunity_residual_gate(_train_runs(data))
        if not isinstance(unbound, Mapping):
            raise ValueError("residual selector core result must be a mapping")
        checks = unbound.get("checks")
        passed = checks.get("all") if isinstance(checks, Mapping) else None
        if type(passed) is not bool:
            raise ValueError("residual selector checks.all must be a strict boolean")
        expected_outcome = "PASS" if passed else "FAIL"
        expected_action = contract.get("on_pass") if passed else contract.get("on_failure")
        flags = unbound.get("scientific_flags")
        if (
            unbound.get("schema") != "autorole.opportunity-residual-selector-result.unbound.v2"
            or unbound.get("evidence_scope") != "in_memory_s1_s2_nested_oof_unbound_v2"
            or unbound.get("unbound_outcome") != expected_outcome
            or unbound.get("unbound_scope_action") != expected_action
            or not isinstance(flags, Mapping)
            or flags.get("s3_or_s4_opened") is not False
            or flags.get("validation_subject_s3_reused") is not False
            or flags.get("held_out_test_consulted") is not False
        ):
            raise ValueError("residual selector core returned inconsistent unbound evidence")
        outcome = {key: value for key, value in unbound.items() if key not in _UNBOUND_KEYS}
        collisions = set(outcome).intersection(_PLAN_KEYS)
        if collisions:
            raise ValueError("residual selector core collided with bound plan evidence")
        if opportunity_residual_plan(contract, provenance) != plan:
            raise ValueError("residual selector contract or source changed during execute")
        result = {
            **plan,
            **outcome,
            "schema": "autorole.opportunity-residual-selector-result.v2",
            "evidence_scope": "contract_upstream_sources_and_s1_s2_nested_oof_bound",
            "execution_binding": {
                "frozen_parent_commit": "8a2f0eef19728914b1174c94b41fad2adf175c63",
                "subjects": [1, 2],
                "run_names": ["ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill"],
                "s3_reused": False,
                "s4_opened": False,
                "held_out_test_consulted": False,
            },
            "decision": expected_action,
        }
        result["result_sha256"] = canonical_sha256(result)
        _atomic_json_no_replace(result_path, result)
        return result
    finally:
        lease_path.unlink(missing_ok=True)


__all__ = ["execute_opportunity_residual_gate"]
