"""Frozen authorization boundary for the OPPORTUNITY v3 successor."""

from __future__ import annotations

from collections.abc import Mapping


FORMAL_RUNNER_ID = "opportunity_pair_interaction_v3_formal_capture_v1"

AUTHORIZED_CONTRACT_DIFF_PATHS = (
    ("purpose",),
    ("claim_scope",),
    ("training", "state"),
    ("binding", "state"),
    ("binding", "execute_authorized"),
)

AUTHORIZED_FIELD_VALUES = {
    ("purpose",): "s1_s2_nested_oof_pair_interaction_one_shot_falsifier",
    ("claim_scope",): (
        "authorized_s1_s2_nested_oof_allowed_local_mechanism_feasibility_only"
    ),
    ("training", "state"): (
        "deterministic_fit_protocol_frozen_one_shot_s1_s2_authorized"
    ),
    ("binding", "state"): "frozen",
    ("binding", "execute_authorized"): True,
}


def contract_leaf_differences(
    left: object, right: object, prefix: tuple[str, ...] = ()
) -> set[tuple[str, ...]]:
    """Return exact differing leaf paths, including missing mapping fields."""

    if isinstance(left, Mapping) and isinstance(right, Mapping):
        differences: set[tuple[str, ...]] = set()
        keys = set(left) | set(right)
        for key in keys:
            path = (*prefix, str(key))
            if key not in left or key not in right:
                differences.add(path)
            else:
                differences |= contract_leaf_differences(left[key], right[key], path)
        return differences
    return set() if left == right else {prefix}


def _path_value(document: Mapping, path: tuple[str, ...]) -> object:
    value: object = document
    for part in path:
        if not isinstance(value, Mapping) or part not in value:
            raise ValueError("authorized successor allowlisted field is missing")
        value = value[part]
    return value


def validate_authorized_successor(design: Mapping, authorized: Mapping) -> None:
    """Reject any successor difference outside the pre-approved lifecycle fields."""

    differences = contract_leaf_differences(design, authorized)
    if differences != set(AUTHORIZED_CONTRACT_DIFF_PATHS):
        raise ValueError("pair-interaction authorized successor structural diff changed")
    for path, expected in AUTHORIZED_FIELD_VALUES.items():
        if _path_value(authorized, path) != expected:
            raise ValueError("pair-interaction authorized successor field changed")


__all__ = [
    "AUTHORIZED_CONTRACT_DIFF_PATHS",
    "AUTHORIZED_FIELD_VALUES",
    "FORMAL_RUNNER_ID",
    "contract_leaf_differences",
    "validate_authorized_successor",
]
