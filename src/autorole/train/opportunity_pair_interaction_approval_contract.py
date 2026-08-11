"""Strict, create-once approval document contract for OPPORTUNITY v3."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from autorole.train.opportunity_pair_interaction_publication import read_json


APPROVAL_SCHEMA = "autorole.opportunity-pair-interaction-approved-dry-plan.v1"
PLAN_KEYS = frozenset(
    {
        "schema", "contract", "declared_inputs", "source_snapshot",
        "dependency_lock", "numeric_runtime", "access_policy", "output",
        "binding_state", "execution_approval", "execute_authorized",
        "ready_to_execute", "publication", "one_shot",
    }
)


def _sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def approval_payload(plan: Mapping) -> dict[str, object]:
    """Remove the approval pointer to avoid a self-referential artifact hash."""

    if set(plan) != PLAN_KEYS:
        raise ValueError("pair-interaction approval plan keys changed")
    return {
        key: plan[key]
        for key in sorted(PLAN_KEYS - {"execution_approval"})
    }


def approval_document(plan: Mapping, reviewer: str) -> dict[str, object]:
    if (
        not isinstance(reviewer, str)
        or not reviewer.strip()
        or reviewer != reviewer.strip()
        or len(reviewer) > 256
        or not all(character.isprintable() for character in reviewer)
    ):
        raise ValueError("pair-interaction independent reviewer is invalid")
    return {
        "schema": APPROVAL_SCHEMA,
        "approval_kind": "independent_review",
        "reviewer": reviewer,
        "approved_plan": approval_payload(plan),
    }


def validate_approval_document(document: Mapping, plan: Mapping) -> None:
    if (
        set(document) != {"schema", "approval_kind", "reviewer", "approved_plan"}
        or document.get("schema") != APPROVAL_SCHEMA
        or document.get("approval_kind") != "independent_review"
        or approval_document(plan, str(document.get("reviewer", ""))) != document
    ):
        raise ValueError("pair-interaction approval content is invalid")


def read_approval(
    root: Path, path: str, *, plan: Mapping, expected_sha256: str
) -> dict[str, object]:
    if not _sha256(expected_sha256):
        raise ValueError("pair-interaction approval SHA is invalid")
    document, evidence = read_json(root, path)
    if evidence["sha256"] != expected_sha256:
        raise ValueError("pair-interaction approval artifact changed")
    validate_approval_document(document, plan)
    return evidence


__all__ = [
    "APPROVAL_SCHEMA",
    "PLAN_KEYS",
    "approval_document",
    "approval_payload",
    "read_approval",
    "validate_approval_document",
]
