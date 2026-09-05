"""Target-view scoring and whole-arm selection for Intel freshness experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from autorole.data.intel_event_attribution import DecodedTrace
from autorole.data.intel_freshness_health_config import (
    MECHANISMS,
    PATH_PRICE_CANDIDATES,
    PERIODIC,
    UNIFORM_CANDIDATES,
)
from autorole.data.intel_material_error_age_development import (
    PRIMARY_WORK_AXES,
    _aggregate as material_aggregate,
)


RAW_VIEW = "all_observed_temperature"
HEALTHY_VIEW = "common_voltage_at_least_2_4V"


def build_target_masks(
    temperature_observed: np.ndarray,
    voltage_values: np.ndarray,
    voltage_observed: np.ndarray,
    *,
    minimum_voltage: float,
) -> dict[str, np.ndarray]:
    """Build common evaluator masks; no policy or decoder accepts these masks."""

    temperature = np.asarray(temperature_observed, dtype=bool)
    voltage = np.asarray(voltage_values, dtype=np.float64)
    voltage_mask = np.asarray(voltage_observed, dtype=bool)
    if (
        temperature.ndim != 2
        or voltage.shape != temperature.shape
        or voltage_mask.shape != temperature.shape
        or not np.isfinite(minimum_voltage)
        or minimum_voltage <= 0.0
        or np.any(~np.isfinite(voltage[voltage_mask]))
    ):
        raise ValueError("Intel freshness-health target-mask input is invalid")
    healthy = temperature & voltage_mask & (voltage >= minimum_voltage)
    return {RAW_VIEW: temperature.copy(), HEALTHY_VIEW: healthy}


def score_target_view(
    decoded: DecodedTrace,
    raw_values: np.ndarray,
    temperature_observed: np.ndarray,
    target_mask: np.ndarray,
    model,
    *,
    block_steps: int,
) -> dict[str, object]:
    """Score one already-frozen prediction trace on a common target subset."""

    raw = np.asarray(raw_values, dtype=np.float64)
    observed = np.asarray(temperature_observed, dtype=bool)
    view = np.asarray(target_mask, dtype=bool)
    targets = np.asarray(decoded.target_steps, dtype=np.int64)
    if (
        not isinstance(decoded, DecodedTrace)
        or raw.ndim != 2
        or observed.shape != raw.shape
        or view.shape != raw.shape
        or np.any(view & ~observed)
        or decoded.predictions.shape != (len(targets), raw.shape[1])
        or len(targets) < 2
        or np.any(targets[1:] != targets[:-1] + 1)
        or block_steps <= 0
    ):
        raise ValueError("Intel freshness-health target score input is invalid")
    mask = view[targets]
    denominator = int(mask.sum())
    if denominator <= 0:
        raise ValueError("Intel freshness-health target denominator is empty")
    normalized = model.normalize(raw, observed)[targets]
    native_prediction = model.native(decoded.predictions)
    normalized_error = (decoded.predictions - normalized) ** 2
    native_error = (native_prediction - raw[targets]) ** 2
    if np.any(~np.isfinite(normalized_error[mask])) or np.any(~np.isfinite(native_error[mask])):
        raise ValueError("Intel freshness-health target errors are non-finite")
    blocks = []
    for start in range(0, len(targets), block_steps):
        stop = min(start + block_steps, len(targets))
        subset = mask[start:stop]
        count = int(subset.sum())
        if count:
            blocks.append({
                "start_offset": start,
                "stop_offset": stop,
                "n": count,
                "normalized_sse": float(normalized_error[start:stop][subset].sum()),
                "native_sse_c2": float(native_error[start:stop][subset].sum()),
            })
    per_node = []
    for node in range(raw.shape[1]):
        subset = mask[:, node]
        count = int(subset.sum())
        if count:
            per_node.append({
                "node": node,
                "n": count,
                "normalized_mse": float(normalized_error[:, node][subset].mean()),
                "native_rmse_c": float(np.sqrt(native_error[:, node][subset].mean())),
            })
    return {
        "target_steps": len(targets),
        "target_start": int(targets[0]),
        "target_stop_exclusive": int(targets[-1] + 1),
        "denominator": denominator,
        "normalized_sse": float(normalized_error[mask].sum()),
        "normalized_mse": float(normalized_error[mask].mean()),
        "native_sse_c2": float(native_error[mask].sum()),
        "native_rmse_c": float(np.sqrt(native_error[mask].mean())),
        "blocks": blocks,
        "per_node": per_node,
    }


def _view_rows(
    rows: Sequence[Mapping[str, object]], view: str
) -> list[dict[str, object]]:
    output = []
    for row in rows:
        task = row["target_views"][view]["task"]
        raw_work = row["task_network"]
        output.append({
            "transport_seed": row["transport_seed"],
            "mechanism": row["mechanism"],
            "task_network": {
                **raw_work,
                "full_mse": task["normalized_mse"],
                "native_rmse": task["native_rmse_c"],
                "full_denominator": task["denominator"],
            },
            "material": row["target_views"][view]["material"],
        })
    return output


def compare_arms(
    rows: Sequence[Mapping[str, object]], candidate: str, reference: str,
    seeds: Sequence[int], view: str, primary_id: str, config: Mapping[str, object],
) -> dict[str, object]:
    result = material_aggregate(
        _view_rows(rows, view), candidate, reference, seeds, primary_id, config
    )
    by_key = {(int(row["transport_seed"]), row["mechanism"]): row for row in rows}
    pairs = [(by_key[(int(seed), candidate)], by_key[(int(seed), reference)]) for seed in seeds]
    failure_left = float(np.mean([
        left["task_network"]["network"]["deadline_failures"] for left, _ in pairs
    ]))
    failure_right = float(np.mean([
        right["task_network"]["network"]["deadline_failures"] for _, right in pairs
    ]))
    latency_left = float(np.mean([
        left["task_network"]["network"]["p95_censored_latency_us"] for left, _ in pairs
    ]))
    latency_right = float(np.mean([
        right["task_network"]["network"]["p95_censored_latency_us"] for _, right in pairs
    ]))
    result.update({
        "target_view": view,
        "relative_full_mse_gain": 1.0 - (
            result["candidate_mean_full_mse"] / result["reference_mean_full_mse"]
        ),
        "mean_deadline_failures": {
            "candidate": failure_left, "reference": failure_right,
            "nonincrease": failure_left <= failure_right,
        },
        "mean_p95_censored_latency_us": {
            "candidate": latency_left, "reference": latency_right,
            "nonincrease": latency_left <= latency_right,
        },
    })
    return result


def _arm_summary(
    rows: Sequence[Mapping[str, object]], mechanism: str, seeds: Sequence[int],
    view: str, primary_id: str,
) -> dict[str, object]:
    by_key = {(int(row["transport_seed"]), row["mechanism"]): row for row in rows}
    chosen = [by_key[(int(seed), mechanism)] for seed in seeds]
    materials = [row["target_views"][view]["material"]["thresholds"][primary_id] for row in chosen]
    tasks = [row["target_views"][view]["task"] for row in chosen]
    total_n = sum(int(row["observed_cells"]) for row in materials)
    task_n = sum(int(row["denominator"]) for row in tasks)
    if len(chosen) != len(seeds) or total_n <= 0 or task_n <= 0:
        raise ValueError("Intel freshness-health arm roster or denominator is invalid")
    work = {
        axis: float(np.mean([
            row["task_network"]["network"][axis] for row in chosen
        ]))
        for axis in PRIMARY_WORK_AXES
    }
    return {
        "mechanism": mechanism,
        "primary_material_cost": sum(
            float(row["mean_age_weighted_excess_c_steps"]) * int(row["observed_cells"])
            for row in materials
        ) / total_n,
        "full_mse": sum(float(row["normalized_sse"]) for row in tasks) / task_n,
        "work": work,
        "deadline_failures": float(np.mean([
            row["task_network"]["network"]["deadline_failures"] for row in chosen
        ])),
        "p95_censored_latency_us": float(np.mean([
            row["task_network"]["network"]["p95_censored_latency_us"] for row in chosen
        ])),
    }


def _nondominated(summaries: Mapping[str, Mapping[str, object]]) -> list[str]:
    def vector(row: Mapping[str, object]) -> tuple[float, ...]:
        return (
            float(row["primary_material_cost"]), float(row["full_mse"]),
            *(float(row["work"][axis]) for axis in PRIMARY_WORK_AXES),
            float(row["deadline_failures"]), float(row["p95_censored_latency_us"]),
        )

    output = []
    for name, row in summaries.items():
        target = vector(row)
        dominated = any(
            other != name
            and all(left <= right for left, right in zip(vector(candidate), target))
            and any(left < right for left, right in zip(vector(candidate), target))
            for other, candidate in summaries.items()
        )
        if not dominated:
            output.append(name)
    return sorted(output)


def qualify_path_price(
    comparison: Mapping[str, object], *, nondominated: bool,
    config: Mapping[str, object],
) -> dict[str, bool]:
    rule = config["selection"]["path_price_qualification"]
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
        "nondominated": nondominated,
        "positive_seed_count": int(primary["positive_seed_gains"])
        >= int(config["decision"]["minimum_positive_primary_seeds_of_8"]),
        "positive_bootstrap_lower": float(comparison["primary_bootstrap_95"][0]) > 0.0,
    }
    return {**checks, "passes": all(checks.values())}


def evaluate_phase(
    rows: Sequence[Mapping[str, object]], seeds: Sequence[int], primary_id: str,
    config: Mapping[str, object], *, selected_uniform: str | None = None,
) -> dict[str, object]:
    summaries = {
        name: _arm_summary(rows, name, seeds, RAW_VIEW, primary_id)
        for name in MECHANISMS
    }
    frontier = _nondominated(summaries)
    uniform = selected_uniform or min(
        UNIFORM_CANDIDATES,
        key=lambda name: (summaries[name]["primary_material_cost"], name),
    )
    comparisons = {
        name: compare_arms(rows, name, PERIODIC, seeds, RAW_VIEW, primary_id, config)
        for name in MECHANISMS if name != PERIODIC
    }
    versus_uniform = {
        name: compare_arms(rows, name, uniform, seeds, RAW_VIEW, primary_id, config)
        for name in PATH_PRICE_CANDIDATES if name != uniform
    }
    qualifications = {
        name: qualify_path_price(
            comparisons[name], nondominated=name in frontier, config=config
        )
        for name in PATH_PRICE_CANDIDATES
    }
    qualifying = [name for name in PATH_PRICE_CANDIDATES if qualifications[name]["passes"]]
    chosen = min(
        qualifying,
        key=lambda name: (
            summaries[name]["work"]["requested_network_reports"],
            summaries[name]["work"]["tx_bytes"],
            summaries[name]["work"]["rx_bytes"],
            summaries[name]["primary_material_cost"],
            name,
        ),
        default=None,
    )
    return {
        "arm_summaries": summaries,
        "nondominated_arms": frontier,
        "selected_uniform_reference": uniform,
        "comparisons_vs_periodic": comparisons,
        "comparisons_vs_selected_uniform": versus_uniform,
        "path_price_qualifications": qualifications,
        "selected_path_price_candidate": chosen,
    }


__all__ = [
    "HEALTHY_VIEW", "RAW_VIEW", "build_target_masks", "compare_arms",
    "evaluate_phase", "qualify_path_price", "score_target_view",
]
