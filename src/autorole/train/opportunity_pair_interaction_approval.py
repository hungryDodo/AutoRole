"""Mechanical approval candidate builder for the authorized v3 plan."""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

from autorole.train.opportunity_pair_interaction_approval_contract import (
    approval_document,
    read_approval,
    validate_approval_document,
)
from autorole.train.opportunity_pair_interaction_authority import FORMAL_RUNNER_ID
from autorole.train.opportunity_pair_interaction_contract import (
    REQUIRED_APPROVAL,
    ROOT,
    build_dry_plan,
)
from autorole.train.opportunity_pair_interaction_lifecycle import (
    plan_sha256,
    validate_plan,
)
from autorole.train.opportunity_pair_interaction_publication import (
    AnchoredEvidenceFile,
)


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _serialized_sha256(document: Mapping) -> str:
    raw = (
        json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_approval_candidate(
    contract: Mapping,
    provenance: Mapping,
    *,
    reviewer: str,
    expected_plan_sha256: str,
    expected_source_snapshot_sha256: str,
    expected_commit_sha: str,
    expected_runner_id: str,
) -> dict[str, object]:
    """Build, but never publish, an approval for one exact clean plan."""

    if expected_runner_id != FORMAL_RUNNER_ID:
        raise ValueError("pair-interaction approval requires the formal runner")
    plan = build_dry_plan(contract, provenance, expected_runner_id)
    validate_plan(plan)
    if plan.get("execute_authorized") is not True or plan.get(
        "ready_to_execute"
    ) is not True:
        raise ValueError("pair-interaction authorized plan is not ready")
    identity = plan["one_shot"]["execution_identity"]
    if (
        not _sha256(expected_plan_sha256)
        or plan_sha256(plan) != expected_plan_sha256
        or not _sha256(expected_source_snapshot_sha256)
        or plan["source_snapshot"].get("sha256")
        != expected_source_snapshot_sha256
        or identity.get("commit_sha") != expected_commit_sha
        or identity.get("runner_id") != expected_runner_id
        or identity.get("working_tree_clean") is not True
    ):
        raise ValueError("pair-interaction approval authority binding changed")
    document = approval_document(plan, reviewer)
    return {
        "schema": "autorole.opportunity-pair-interaction-approval-candidate.v1",
        "write_performed": False,
        "plan_sha256": expected_plan_sha256,
        "source_snapshot_sha256": expected_source_snapshot_sha256,
        "commit_sha": expected_commit_sha,
        "runner_id": expected_runner_id,
        "approval_sha256": _serialized_sha256(document),
        "document": document,
    }


def write_approval_create_once(relative: str, document: Mapping) -> None:
    approved = document.get("approved_plan")
    if not isinstance(approved, Mapping):
        raise ValueError("pair-interaction approval content is invalid")
    plan = {**approved, "execution_approval": REQUIRED_APPROVAL}
    validate_plan(plan)
    validate_approval_document(document, plan)
    with AnchoredEvidenceFile(ROOT, relative) as target:
        target.publish_json(document)


def check_approval(
    relative: str, *, plan: Mapping, expected_sha256: str
) -> dict[str, object]:
    return read_approval(ROOT, relative, plan=plan, expected_sha256=expected_sha256)


__all__ = [
    "build_approval_candidate",
    "check_approval",
    "write_approval_create_once",
]
