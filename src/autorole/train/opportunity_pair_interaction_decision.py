"""Authoritative G2 decision rule for the OPPORTUNITY v3 selector."""

from __future__ import annotations

import math
from typing import Mapping

from autorole.train.opportunity_information_prepare import RUN_NAMES


REFERENCE_ARM = "train_static"
PASS_SCOPE = "freeze_v3_candidate_for_constrained_marl_phase2"
FAILURE_SCOPE = (
    "close_frozen_v3_family_and_opportunity_original_selector_route"
)

PRIMARY_THRESHOLDS = {
    "learned_relative_gain": (0.03, "minimum"),
    "oracle_headroom_recovery_fraction": (0.20, "minimum"),
    "schedule_shift_retained_positive_gain": (0.30, "maximum"),
}
PRIMARY_COUNT_THRESHOLDS = {
    "fold_wins": 5,
    "run_wins": 9,
}
NON_GATING_DIAGNOSTICS = (
    "adjacent_pair_change_fraction",
    "gain_over_identity_only",
    "gain_over_clock_only",
    "cell_wins",
    "gain_over_schedule_shift_p95",
)
SHIFT_CELL_ORDER = tuple(
    (f"S{subject}-{fold}", fold, target)
    for fold in RUN_NAMES
    for subject in (1, 2)
    for target in range(5)
)


def shift_cell_order_records() -> list[dict[str, object]]:
    """Return the canonical fold/subject/target order for shift evidence."""

    return [
        {"group": group, "fold": fold, "target": target}
        for group, fold, target in SHIFT_CELL_ORDER
    ]


def evaluate_gate_checks(
    metrics: Mapping[str, float], counts: Mapping[str, int]
) -> dict[str, bool]:
    """Evaluate only the predeclared G2 primary conjunction.

    Identity, clock, adjacent-change, cell-win and shift-p95 values remain in
    the result as diagnostics.  They cannot change the primary decision.
    """

    checks: dict[str, bool] = {}
    for key, (limit, direction) in PRIMARY_THRESHOLDS.items():
        value = metrics.get(key)
        finite = type(value) is float and math.isfinite(value)
        checks[key] = bool(
            finite
            and (value >= limit if direction == "minimum" else value <= limit)
        )
    for key, minimum in PRIMARY_COUNT_THRESHOLDS.items():
        value = counts.get(key)
        checks[key] = bool(type(value) is int and value >= minimum)
    checks["all"] = all(checks.values())
    return checks


__all__ = [
    "FAILURE_SCOPE",
    "NON_GATING_DIAGNOSTICS",
    "PASS_SCOPE",
    "PRIMARY_COUNT_THRESHOLDS",
    "PRIMARY_THRESHOLDS",
    "REFERENCE_ARM",
    "SHIFT_CELL_ORDER",
    "evaluate_gate_checks",
    "shift_cell_order_records",
]
