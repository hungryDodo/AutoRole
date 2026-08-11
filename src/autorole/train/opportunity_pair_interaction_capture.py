"""Single-runner, create-once formal capture for OPPORTUNITY v3."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping

from autorole.train.one_shot_attempt import AttemptBindings, AttemptState, inspect_attempt
from autorole.train.opportunity_pair_interaction_authority import FORMAL_RUNNER_ID
from autorole.train.opportunity_pair_interaction_contract import (
    ATTEMPT_PATH,
    AUTHORIZED_CONTRACT,
    ONE_SHOT_POLICY,
    ROOT,
    build_dry_plan,
)
from autorole.train.opportunity_pair_interaction_lifecycle import (
    _execute_gate as execute_gate,
    plan_sha256,
    validate_expected_bindings,
    validate_plan,
)
from autorole.train.opportunity_pair_interaction_publication import (
    AnchoredEvidenceFile,
    canonical_sha256,
    read_json,
)


CAPTURE_INTENT_SCHEMA = "autorole.opportunity-pair-interaction-capture-intent.v1"
CAPTURE_TERMINAL_SCHEMA = "autorole.opportunity-pair-interaction-capture-terminal.v1"
CAPTURE_INTENT_PATH = str(ONE_SHOT_POLICY["capture_intent_path"])
CAPTURE_TERMINAL_PATH = str(ONE_SHOT_POLICY["capture_terminal_path"])
CAPTURE_SCRIPT = str(ONE_SHOT_POLICY["formal_entrypoint"])
TERMINAL_PATH = str(ONE_SHOT_POLICY["terminal_path"])
AUTHORIZED_CONTRACT_RELATIVE = AUTHORIZED_CONTRACT.relative_to(ROOT).as_posix()


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _approval_path(value: str) -> str:
    path = Path(value)
    required = ("runs", "opportunity", "_exploratory", "approvals")
    if (
        path.is_absolute()
        or any(part in {"", ".", ".."} for part in path.parts)
        or tuple(path.parts[: len(required)]) != required
        or len(path.parts) <= len(required)
    ):
        raise ValueError("pair-interaction capture approval path is unsafe")
    return path.as_posix()


def _command(
    *,
    expected_plan_sha256: str,
    expected_source_snapshot_sha256: str,
    approval_path: str,
    expected_approval_sha256: str,
    expected_commit_sha: str,
) -> list[str]:
    return [
        "uv", "run", "--frozen", "python", CAPTURE_SCRIPT,
        "--contract", AUTHORIZED_CONTRACT_RELATIVE,
        "--expected-plan-sha", expected_plan_sha256,
        "--expected-source-snapshot-sha", expected_source_snapshot_sha256,
        "--approval-artifact", approval_path,
        "--expected-approval-sha", expected_approval_sha256,
        "--expected-commit-sha", expected_commit_sha,
        "--execute",
    ]


def _prepare(
    contract: Mapping,
    provenance: Mapping,
    *,
    expected_plan_sha256: str,
    expected_source_snapshot_sha256: str,
    approval_path: str,
    expected_approval_sha256: str,
    expected_commit_sha: str,
) -> tuple[dict, dict[str, object]]:
    approval_path = _approval_path(approval_path)
    plan = build_dry_plan(contract, provenance, FORMAL_RUNNER_ID)
    validate_plan(plan)
    identity = plan["one_shot"]["execution_identity"]
    if (
        plan.get("execute_authorized") is not True
        or plan.get("ready_to_execute") is not True
        or not _sha256(expected_plan_sha256)
        or plan_sha256(plan) != expected_plan_sha256
        or not _sha256(expected_source_snapshot_sha256)
        or plan["source_snapshot"].get("sha256")
        != expected_source_snapshot_sha256
        or not _sha256(expected_approval_sha256)
        or identity.get("commit_sha") != expected_commit_sha
        or identity.get("runner_id") != FORMAL_RUNNER_ID
        or identity.get("working_tree_clean") is not True
    ):
        raise ValueError("pair-interaction formal capture authority changed")
    command = _command(
        expected_plan_sha256=expected_plan_sha256,
        expected_source_snapshot_sha256=expected_source_snapshot_sha256,
        approval_path=approval_path,
        expected_approval_sha256=expected_approval_sha256,
        expected_commit_sha=expected_commit_sha,
    )
    intent = {
        "schema": CAPTURE_INTENT_SCHEMA,
        "runner_id": FORMAL_RUNNER_ID,
        "command": command,
        "command_sha256": canonical_sha256(command),
        "bindings": {
            "plan_sha256": expected_plan_sha256,
            "source_snapshot_sha256": expected_source_snapshot_sha256,
            "approval_path": approval_path,
            "approval_sha256": expected_approval_sha256,
            "commit_sha": expected_commit_sha,
        },
        "paths": {
            "intent": CAPTURE_INTENT_PATH,
            "terminal": CAPTURE_TERMINAL_PATH,
            "attempt": ATTEMPT_PATH,
            "attempt_terminal": TERMINAL_PATH,
            "result": str(plan["output"]),
        },
        "data_accessed": False,
        "write_performed": False,
    }
    return plan, intent


def build_capture_intent(
    contract: Mapping,
    provenance: Mapping,
    **bindings: str,
) -> dict[str, object]:
    """Construct a data-free intent. It does not read approval or experiment data."""

    _, intent = _prepare(contract, provenance, **bindings)
    return intent


def _stream(payload: bytes) -> dict[str, object]:
    return {"size_bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest()}


def _is_absent(path: str) -> bool:
    with AnchoredEvidenceFile(ROOT, path) as evidence:
        try:
            evidence.require_absent()
        except ValueError:
            return False
    return True


def _evidence_or_none(path: str) -> dict[str, object] | None:
    try:
        _, evidence = read_json(ROOT, path)
        return evidence
    except ValueError:
        if _is_absent(path):
            return None
        raise


def _result_artifact_or_none(
    path: str,
) -> tuple[dict | None, dict[str, object] | None]:
    try:
        document, evidence = read_json(ROOT, path)
    except ValueError:
        if _is_absent(path):
            return None, None
        raise
    claimed = document.get("result_sha256")
    body = dict(document)
    body.pop("result_sha256", None)
    if not _sha256(claimed) or canonical_sha256(body) != claimed:
        raise ValueError("pair-interaction captured result hash is invalid")
    return document, {**evidence, "canonical_result_sha256": claimed}


def _require_success_evidence(
    *,
    returned_result: object,
    output_path: str,
    attempt: AttemptState | None,
    attempt_evidence: Mapping[str, object] | None,
    terminal_evidence: Mapping[str, object] | None,
    result_document: Mapping | None,
    result_evidence: Mapping[str, object] | None,
) -> None:
    if (
        attempt is None
        or attempt.status != "terminal_success"
        or attempt.result is None
        or attempt.terminal_sha256 is None
        or attempt_evidence is None
        or terminal_evidence is None
        or result_document is None
        or result_evidence is None
    ):
        raise ValueError("pair-interaction successful capture evidence is incomplete")
    binding = attempt.result
    if (
        attempt_evidence.get("sha256") != attempt.receipt_sha256
        or terminal_evidence.get("sha256") != attempt.terminal_sha256
        or binding.path != output_path
        or binding.file_sha256 != result_evidence.get("sha256")
        or binding.canonical_result_sha256
        != result_evidence.get("canonical_result_sha256")
        or returned_result != result_document
    ):
        raise ValueError("pair-interaction successful capture evidence changed")


def execute_formal_capture(
    contract: Mapping,
    provenance: Mapping,
    *,
    expected_plan_sha256: str,
    expected_source_snapshot_sha256: str,
    approval_path: str,
    expected_approval_sha256: str,
    expected_commit_sha: str,
) -> tuple[int, bytes, bytes, dict[str, object]]:
    """Consume the one-shot runner and publish intent/terminal capture evidence."""

    plan, intent = _prepare(
        contract,
        provenance,
        expected_plan_sha256=expected_plan_sha256,
        expected_source_snapshot_sha256=expected_source_snapshot_sha256,
        approval_path=approval_path,
        expected_approval_sha256=expected_approval_sha256,
        expected_commit_sha=expected_commit_sha,
    )
    validate_expected_bindings(
        plan,
        expected_plan_sha256=expected_plan_sha256,
        expected_source_snapshot_sha256=expected_source_snapshot_sha256,
        approval_path=approval_path,
        expected_approval_sha256=expected_approval_sha256,
        expected_commit_sha=expected_commit_sha,
        runner_id=FORMAL_RUNNER_ID,
    )
    with AnchoredEvidenceFile(ROOT, CAPTURE_TERMINAL_PATH) as terminal:
        terminal.require_absent()
    written_intent = {**intent, "write_performed": True}
    with AnchoredEvidenceFile(ROOT, CAPTURE_INTENT_PATH) as target:
        target.publish_json(written_intent)
    reopened_intent, intent_evidence = read_json(ROOT, CAPTURE_INTENT_PATH)
    if reopened_intent != written_intent:
        raise ValueError("pair-interaction capture intent changed on reopen")

    return_code = 0
    stdout = b""
    stderr = b""
    result: dict | None = None
    try:
        result = execute_gate(
            contract,
            provenance,
            expected_plan_sha256=expected_plan_sha256,
            expected_source_snapshot_sha256=expected_source_snapshot_sha256,
            approval_path=approval_path,
            expected_approval_sha256=expected_approval_sha256,
            expected_commit_sha=expected_commit_sha,
            runner_id=FORMAL_RUNNER_ID,
        )
        stdout = (
            json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode("utf-8")
    except BaseException as error:
        return_code = 2
        stderr = f"error: {type(error).__name__}\n".encode("ascii")

    bindings = AttemptBindings(
        plan_sha256=expected_plan_sha256,
        source_snapshot_sha256=expected_source_snapshot_sha256,
        approval_sha256=expected_approval_sha256,
        commit_sha=expected_commit_sha,
        runner_id=FORMAL_RUNNER_ID,
    )
    try:
        attempt = inspect_attempt(ROOT, ATTEMPT_PATH, expected_bindings=bindings)
    except ValueError:
        if not _is_absent(ATTEMPT_PATH):
            raise
        attempt = None
    result_document, result_evidence = _result_artifact_or_none(str(plan["output"]))
    attempt_evidence = _evidence_or_none(ATTEMPT_PATH)
    terminal_evidence = _evidence_or_none(TERMINAL_PATH)
    if return_code == 0:
        try:
            _require_success_evidence(
                returned_result=result,
                output_path=str(plan["output"]),
                attempt=attempt,
                attempt_evidence=attempt_evidence,
                terminal_evidence=terminal_evidence,
                result_document=result_document,
                result_evidence=result_evidence,
            )
        except ValueError as error:
            return_code = 2
            stderr = f"error: {type(error).__name__}\n".encode("ascii")
    capture = {
        "schema": CAPTURE_TERMINAL_SCHEMA,
        "status": "completed" if return_code == 0 else "failed",
        "runner_id": FORMAL_RUNNER_ID,
        "intent": intent_evidence,
        "command_sha256": intent["command_sha256"],
        "bindings": intent["bindings"],
        "return_code": return_code,
        "stdout": _stream(stdout),
        "stderr": _stream(stderr),
        "result": result_evidence,
        "attempt": None if attempt is None else {
            **(attempt_evidence or {}),
            "status": attempt.status,
            "receipt_sha256": attempt.receipt_sha256,
        },
        "attempt_terminal": None if attempt is None else {
            **(terminal_evidence or {}),
            "status": attempt.status,
            "terminal_sha256": attempt.terminal_sha256,
        },
    }
    with AnchoredEvidenceFile(ROOT, CAPTURE_TERMINAL_PATH) as target:
        target.publish_json(capture)
    reopened_capture, capture_evidence = read_json(ROOT, CAPTURE_TERMINAL_PATH)
    if reopened_capture != capture:
        raise ValueError("pair-interaction capture terminal changed on reopen")
    return return_code, stdout, stderr, {**capture, "evidence": capture_evidence}


__all__ = [
    "CAPTURE_INTENT_PATH",
    "CAPTURE_INTENT_SCHEMA",
    "CAPTURE_TERMINAL_PATH",
    "CAPTURE_TERMINAL_SCHEMA",
    "build_capture_intent",
    "execute_formal_capture",
]
