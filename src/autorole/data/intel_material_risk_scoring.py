"""Whole-arm selection for the Intel targeted material-risk safety matrix."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from autorole.data.intel_freshness_health_scoring import RAW_VIEW, compare_arms
from autorole.data.intel_material_error_age_development import PRIMARY_WORK_AXES
from autorole.data.intel_material_risk_safety_config import (
    CANDIDATES,
    CONTROLS,
    MECHANISMS,
    PERIODIC,
)


def _rows_by_key(
    rows: Sequence[Mapping[str, object]], seeds: Sequence[int]
) -> dict[tuple[int, str], Mapping[str, object]]:
    keyed = {(int(row["transport_seed"]), str(row["mechanism"])): row for row in rows}
    expected = {(int(seed), name) for seed in seeds for name in MECHANISMS}
    if len(keyed) != len(rows) or set(keyed) != expected:
        raise ValueError("Intel material-risk matrix roster is incomplete or duplicated")
    return keyed


def _arm_summary(
    keyed: Mapping[tuple[int, str], Mapping[str, object]],
    mechanism: str,
    seeds: Sequence[int],
    primary_id: str,
) -> dict[str, object]:
    chosen = [keyed[(int(seed), mechanism)] for seed in seeds]
    material = [
        row["target_views"][RAW_VIEW]["material"]["thresholds"][primary_id]
        for row in chosen
    ]
    tasks = [row["target_views"][RAW_VIEW]["task"] for row in chosen]
    material_n = sum(int(row["observed_cells"]) for row in material)
    task_n = sum(int(row["denominator"]) for row in tasks)
    if material_n <= 0 or task_n <= 0:
        raise ValueError("Intel material-risk summary denominator is empty")
    return {
        "mechanism": mechanism,
        "primary_material_cost": sum(
            float(row["mean_age_weighted_excess_c_steps"])
            * int(row["observed_cells"])
            for row in material
        ) / material_n,
        "mean_material_age": sum(
            float(row["mean_material_age_all_observed_steps"])
            * int(row["observed_cells"])
            for row in material
        ) / material_n,
        "full_mse": sum(
            float(row["normalized_sse"]) for row in tasks
        ) / task_n,
        "work": {
            axis: float(np.mean([
                row["task_network"]["network"][axis] for row in chosen
            ]))
            for axis in PRIMARY_WORK_AXES
        },
        "deadline_failures": float(np.mean([
            row["task_network"]["network"]["deadline_failures"] for row in chosen
        ])),
        "p95_censored_latency_us": float(np.mean([
            row["task_network"]["network"]["p95_censored_latency_us"]
            for row in chosen
        ])),
    }


def _vector(row: Mapping[str, object]) -> tuple[float, ...]:
    return (
        float(row["primary_material_cost"]), float(row["full_mse"]),
        *(float(row["work"][axis]) for axis in PRIMARY_WORK_AXES),
        float(row["deadline_failures"]), float(row["p95_censored_latency_us"]),
    )


def _nondominated(summaries: Mapping[str, Mapping[str, object]]) -> list[str]:
    output = []
    for name, row in summaries.items():
        target = _vector(row)
        dominated = any(
            other != name
            and all(left <= right for left, right in zip(_vector(candidate), target))
            and any(left < right for left, right in zip(_vector(candidate), target))
            for other, candidate in summaries.items()
        )
        if not dominated:
            output.append(name)
    return sorted(output)


def qualify_candidate(
    comparison: Mapping[str, object], *, nondominated: bool,
    config: Mapping[str, object],
) -> dict[str, bool]:
    rule = config["selection"]["candidate_qualification"]
    primary = comparison["primary"]
    checks = {
        "primary_weighted_gain": float(primary["relative_age_weighted_excess_gain"])
        >= float(rule["minimum_primary_weighted_gain_vs_periodic"]),
        "primary_mean_age_gain": float(primary["relative_mean_material_age_gain"])
        >= float(rule["minimum_primary_mean_age_gain_vs_periodic"]),
        "full_mse_gain": float(comparison["relative_full_mse_gain"])
        >= float(rule["minimum_full_mse_gain_vs_periodic"]),
        "work_nonincrease": bool(comparison["all_mean_work_axes_nonincrease"]),
        "deadline_failures_nonincrease": bool(
            comparison["mean_deadline_failures"]["nonincrease"]
        ),
        "p95_latency_nonincrease": bool(
            comparison["mean_p95_censored_latency_us"]["nonincrease"]
        ),
        "same_sensing_and_denominator": bool(
            comparison["same_sensing_and_full_denominator"]
        ),
        "nondominated": bool(nondominated),
        "positive_seed_count": int(primary["positive_seed_gains"])
        >= int(rule["minimum_positive_primary_seeds_of_8"]),
        "positive_bootstrap_lower": (
            float(comparison["primary_bootstrap_95"][0]) > 0.0
            if rule["require_positive_primary_bootstrap_lower_95"] else True
        ),
    }
    return {**checks, "passes": all(checks.values())}


def evaluate_risk_phase(
    rows: Sequence[Mapping[str, object]],
    seeds: Sequence[int],
    primary_id: str,
    config: Mapping[str, object],
    *,
    frozen_candidate: str | None = None,
) -> dict[str, object]:
    """Evaluate one phase; an audit candidate can only come from design."""

    keyed = _rows_by_key(rows, seeds)
    summaries = {
        name: _arm_summary(keyed, name, seeds, primary_id) for name in MECHANISMS
    }
    frontier = _nondominated(summaries)
    versus_periodic = {
        name: compare_arms(rows, name, PERIODIC, seeds, RAW_VIEW, primary_id, config)
        for name in MECHANISMS if name != PERIODIC
    }
    qualifications = {
        name: qualify_candidate(
            versus_periodic[name], nondominated=name in frontier, config=config
        )
        for name in CANDIDATES
    }
    qualifying = [name for name in CANDIDATES if qualifications[name]["passes"]]
    would_select = min(
        qualifying,
        key=lambda name: (
            summaries[name]["work"]["requested_network_reports"],
            summaries[name]["work"]["tx_bytes"],
            summaries[name]["work"]["rx_bytes"],
            summaries[name]["primary_material_cost"], name,
        ),
        default=None,
    )
    if frozen_candidate is not None and frozen_candidate not in CANDIDATES:
        raise ValueError("Intel material-risk frozen candidate is invalid")
    selected = would_select if frozen_candidate is None else frozen_candidate
    versus_controls = {
        name: {
            control: compare_arms(
                rows, name, control, seeds, RAW_VIEW, primary_id, config
            )
            for control in CONTROLS if control != PERIODIC
        }
        for name in CANDIDATES
    }
    return {
        "arm_summaries": summaries,
        "nondominated_arms": frontier,
        "comparisons_vs_periodic": versus_periodic,
        "candidate_qualifications": qualifications,
        "candidate_comparisons_vs_controls": versus_controls,
        "would_select_from_this_phase": would_select,
        "frozen_selected_candidate": selected,
        "frozen_candidate_passes_this_phase": bool(
            selected is not None and qualifications[selected]["passes"]
        ),
        "selection_source": (
            "this_mechanism_select_phase"
            if frozen_candidate is None else "frozen_mechanism_select_result"
        ),
    }


__all__ = ["evaluate_risk_phase", "qualify_candidate"]
