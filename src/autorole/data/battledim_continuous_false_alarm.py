"""Root-cause diagnostics for BattLeDIM continuous-alarm nuisance failures."""

from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

from autorole.data.battledim import BattLeDIMData, LeakEvent
from autorole.data.battledim_continuous_evaluation import (
    emit_hysteretic_alarms,
    evaluate_incremental_alarm_stream,
    incremental_leak_windows,
)
from autorole.data.battledim_continuous_matrix import _events
from autorole.data.battledim_continuous_models import (
    fit_continuous_feature_models,
    score_correlated_hotelling,
    selector_indices,
)
from autorole.data.battledim_reporting_opportunity import _leak_hops, _network_distances


SCHEMA = "autorole.battledim-continuous-false-alarm-root-cause.v1"
STATIC = "fit_detection_static_k4"
DYNAMIC = "causal_current_local_tail_top4"


def load_false_alarm_config_text(text: str) -> dict[str, Any]:
    value = yaml.safe_load(text)
    if not isinstance(value, dict) or value.get("schema") != SCHEMA:
        raise ValueError("BattLeDIM false-alarm diagnostic schema is unsupported")
    parent = value.get("parent")
    if not isinstance(parent, dict) or parent != {
        "config": "configs/tasks/battledim_continuous_mechanism_matrix.yaml",
        "config_sha256": "36a8bc54b69a40fb00b2092827c26dccc144e0d37fcd5d03838f20a48a0f30d8",
        "result": "outputs/p1r_battledim/battledim_continuous_mechanism_matrix_v1.json",
        "result_sha256": "701e9ea5d4f16b11c4326b5b3e290e94a5e663507840ebe1b71429bbda8ad48b",
        "evidence_id": "autorole-p1r-battledim-continuous-mechanism-matrix-v1-20260903",
        "required_decision": "NO_BOUNDED_PRESSURE_ONLY_SIGNAL_PIVOT_TO_FAULT_TASK",
    }:
        raise ValueError("BattLeDIM false-alarm diagnostic parent changed")
    if value.get("focus") != {
        "statistic": "selected_correlated_hotelling",
        "fit_nuisance_budget_per_event": 2,
        "selectors": [STATIC, DYNAMIC],
        "expected_grid_indices": {STATIC: 13, DYNAMIC: 1},
    }:
        raise ValueError("BattLeDIM false-alarm diagnostic focus changed")
    diagnostic = value.get("diagnostics")
    if not isinstance(diagnostic, dict) or diagnostic != {
        "score_quantiles": [0.5, 0.9, 0.99, 0.995, 0.999],
        "chronological_validation_bins": 4,
        "lagged_selection_steps": 1,
        "transition_lookback_steps": [0, 1, 6, 12],
        "selection_reuse_ratio_of_interest": 1.5,
        "validation_drift_ratio_of_interest": 2.0,
        "transition_association_ratio_of_interest": 1.5,
        "alarm_sensor_concentration_of_interest": 0.5,
    }:
        raise ValueError("BattLeDIM false-alarm diagnostic settings changed")
    decision = value.get("decision")
    if decision != {
        "if_reuse_and_drift": "TEST_PERSISTENT_SELECTOR_X_CAUSAL_ADAPTIVE_DETECTOR",
        "if_reuse_or_transition": "TEST_PERSISTENT_SELECTOR_WITH_FIXED_DETECTOR_CONTROL",
        "if_drift_only": "TEST_CAUSAL_ADAPTIVE_DETECTOR_WITH_STATIC_AND_DYNAMIC_CONTROLS",
        "otherwise": "QUANTIFY_NATIVE_FAULT_RECOVERY_OPPORTUNITY_BEFORE_TASK_PIVOT",
        "promotion_allowed": False,
    }:
        raise ValueError("BattLeDIM false-alarm diagnostic decision changed")
    boundaries = value.get("boundaries")
    if not isinstance(boundaries, dict) or boundaries != {
        "development_2018_only": True,
        "consumed_validation_only": True,
        "evaluation_2019_opened": False,
        "thresholds_and_parent_operating_points_unchanged": True,
        "lagged_selection_is_diagnostic_not_a_promoted_arm": True,
        "no_learner_simulator_firmware_radio_energy_or_hardware": True,
    }:
        raise ValueError("BattLeDIM false-alarm diagnostic boundary changed")
    if value.get("output_json") != (
        "outputs/p1r_battledim/battledim_continuous_false_alarm_root_cause_v1.json"
    ):
        raise ValueError("BattLeDIM false-alarm diagnostic output changed")
    return value


def lag_selection(selected: np.ndarray, lag_steps: int) -> np.ndarray:
    chosen = np.asarray(selected, dtype=np.int16)
    if chosen.ndim != 2 or len(chosen) < 2 or not 0 < lag_steps < len(chosen):
        raise ValueError("BattLeDIM lagged selection is invalid")
    result = np.empty_like(chosen)
    result[:lag_steps] = chosen[0]
    result[lag_steps:] = chosen[:-lag_steps]
    return result


def selection_transition_features(selected: np.ndarray) -> dict[str, np.ndarray]:
    chosen = np.sort(np.asarray(selected, dtype=np.int16), axis=1)
    if chosen.ndim != 2 or len(chosen) < 2 or chosen.shape[1] < 1:
        raise ValueError("BattLeDIM transition input is invalid")
    changed = np.zeros(len(chosen), dtype=bool)
    replacements = np.zeros(len(chosen), dtype=np.int16)
    since = np.zeros(len(chosen), dtype=np.int32)
    for step in range(1, len(chosen)):
        overlap = len(np.intersect1d(chosen[step - 1], chosen[step], assume_unique=True))
        replacements[step] = chosen.shape[1] - overlap
        changed[step] = replacements[step] > 0
        since[step] = 0 if changed[step] else since[step - 1] + 1
    return {"changed": changed, "replacements": replacements, "steps_since_change": since}


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return (
        float(numerator / denominator)
        if numerator is not None and denominator is not None and denominator > 0.0
        else None
    )


def summarize_scores(
    scores: np.ndarray,
    mask: np.ndarray,
    *,
    threshold: float,
    quantiles: Sequence[float],
) -> dict[str, Any]:
    values = np.asarray(scores, dtype=np.float64)
    selected = np.asarray(mask, dtype=bool)
    if values.ndim != 1 or selected.shape != values.shape:
        raise ValueError("BattLeDIM score-summary inputs are invalid")
    subset = values[selected]
    if subset.size == 0:
        return {
            "steps": 0,
            "mean": None,
            "standard_deviation": None,
            "quantiles": {str(q): None for q in quantiles},
            "threshold": float(threshold),
            "threshold_exceedance_steps": 0,
            "threshold_exceedance_rate": None,
        }
    if not np.all(np.isfinite(subset)) or not np.isfinite(threshold):
        raise ValueError("BattLeDIM score-summary values are nonfinite")
    above = subset >= threshold
    return {
        "steps": int(len(subset)),
        "mean": float(np.mean(subset)),
        "standard_deviation": float(np.std(subset)),
        "quantiles": {str(q): float(np.quantile(subset, q)) for q in quantiles},
        "threshold": float(threshold),
        "threshold_exceedance_steps": int(np.sum(above)),
        "threshold_exceedance_rate": float(np.mean(above)),
    }


def _window_mask(
    events: Iterable[LeakEvent], *, start: int, stop: int, horizon: int
) -> np.ndarray:
    mask = np.zeros(stop - start, dtype=bool)
    for window in incremental_leak_windows(
        events,
        evaluation_start_step=start,
        evaluation_stop_step=stop,
        response_horizon_steps=horizon,
    ):
        mask[window.start_step - start : window.stop_step_exclusive - start] = True
    return mask


def _active_leak_count(events: Iterable[LeakEvent], length: int) -> np.ndarray:
    delta = np.zeros(length + 1, dtype=np.int16)
    for event in events:
        delta[event.start_step] += 1
        delta[event.end_step_exclusive] -= 1
    return np.cumsum(delta[:-1])


def _operating_point(
    parent: Mapping[str, Any], selector: str, budget: int
) -> Mapping[str, Any]:
    matches = [
        row
        for row in parent["fit_selected_operating_points"]
        if row["selector"] == selector
        and row["statistic"] == "selected_correlated_hotelling"
        and row["fit_nuisance_budget_per_event"] == budget
    ]
    if len(matches) != 1:
        raise ValueError("BattLeDIM parent operating point is missing or duplicated")
    return matches[0]


def _alarm_diagnostics(
    scores: np.ndarray,
    locations: np.ndarray,
    selected: np.ndarray,
    transition: Mapping[str, np.ndarray],
    active_count: np.ndarray,
    events: Sequence[LeakEvent],
    hops: np.ndarray,
    point: Mapping[str, Any],
    *,
    start: int,
    stop: int,
    horizon: int,
) -> dict[str, Any]:
    alarms = emit_hysteretic_alarms(
        scores,
        locations,
        start_step=start,
        stop_step=stop,
        threshold=float(point["threshold"]),
        persistence_steps=int(point["persistence_steps"]),
        rearm_below_steps=int(point["rearm_below_steps"]),
    )
    scored = evaluate_incremental_alarm_stream(
        alarms,
        events,
        hops,
        evaluation_start_step=start,
        evaluation_stop_step=stop,
        response_horizon_steps=horizon,
    )
    rows = []
    sensor_outcomes: Counter[tuple[str, int]] = Counter()
    for row in scored["alarm_rows"]:
        step = int(row["step"])
        outcome = str(row["outcome"])
        sensor = int(row["sensor_index"])
        sensor_outcomes[(outcome, sensor)] += 1
        rows.append(
            {
                **row,
                "active_leak_count": int(active_count[step]),
                "selector_changed": bool(transition["changed"][step]),
                "selector_replacements": int(transition["replacements"][step]),
                "steps_since_selector_change": int(transition["steps_since_change"][step]),
                "selected_sensor_indices": [int(value) for value in selected[step]],
            }
        )
    false_rows = [row for row in rows if row["outcome"].startswith("false_positive")]
    false_histogram = Counter(row["sensor_index"] for row in false_rows)
    return {
        "summary": {key: value for key, value in scored.items() if key != "alarm_rows"},
        "alarm_rows": rows,
        "false_alarm_sensor_histogram": {
            str(key): value for key, value in sorted(false_histogram.items())
        },
        "largest_false_alarm_sensor_share": (
            float(max(false_histogram.values()) / len(false_rows)) if false_rows else 0.0
        ),
        "sensor_outcome_counts": [
            {"outcome": outcome, "sensor_index": sensor, "count": count}
            for (outcome, sensor), count in sorted(sensor_outcomes.items())
        ],
    }


def _transition_exposure(
    scores: np.ndarray,
    background: np.ndarray,
    transition: Mapping[str, np.ndarray],
    *,
    start: int,
    stop: int,
    threshold: float,
    quantiles: Sequence[float],
) -> dict[str, Any]:
    partition = np.zeros(len(scores), dtype=bool)
    partition[start:stop] = background
    changed = partition & transition["changed"]
    unchanged = partition & ~transition["changed"]
    changed_summary = summarize_scores(
        scores, changed, threshold=threshold, quantiles=quantiles
    )
    unchanged_summary = summarize_scores(
        scores, unchanged, threshold=threshold, quantiles=quantiles
    )
    return {
        "changed": changed_summary,
        "unchanged": unchanged_summary,
        "threshold_exceedance_rate_ratio_changed_over_unchanged": _ratio(
            changed_summary["threshold_exceedance_rate"],
            unchanged_summary["threshold_exceedance_rate"],
        ),
    }


def _chronological_bins(
    scores: np.ndarray,
    background: np.ndarray,
    alarm_rows: Sequence[Mapping[str, Any]],
    *,
    start: int,
    stop: int,
    bins: int,
    threshold: float,
    quantiles: Sequence[float],
) -> list[dict[str, Any]]:
    edges = np.linspace(start, stop, bins + 1, dtype=np.int64)
    result = []
    for index, (left, right) in enumerate(zip(edges, edges[1:])):
        mask = np.zeros(len(scores), dtype=bool)
        mask[left:right] = background[left - start : right - start]
        summary = summarize_scores(scores, mask, threshold=threshold, quantiles=quantiles)
        counts = Counter(
            str(row["outcome"]) for row in alarm_rows if left <= int(row["step"]) < right
        )
        result.append(
            {
                "bin": index,
                "start_step": int(left),
                "stop_step": int(right),
                "background_score": summary,
                "alarm_outcomes": dict(sorted(counts.items())),
            }
        )
    return result


def run_false_alarm_root_cause(
    data: BattLeDIMData,
    matrix_config: Mapping[str, Any],
    parent: Mapping[str, Any],
    config: Mapping[str, Any],
) -> dict[str, Any]:
    if parent.get("decision") != config["parent"]["required_decision"]:
        raise ValueError("BattLeDIM false-alarm parent decision changed")
    split = matrix_config["split"]
    features = matrix_config["features"]
    fit_events = _events(data, split["fit_event_ids"])
    validation_events = _events(data, split["validation_event_ids"])
    pressure = np.asarray(data.sensors.x[:, :, 0], dtype=np.float64)
    models = fit_continuous_feature_models(
        pressure,
        season_steps=int(features["season_steps"]),
        clean_stop_step=int(split["clean_model_fit_stop_step"]),
        fit_stop_step=int(split["fit_evaluation_stop_step"]),
        local_tail_history_steps=int(features["local_tail_history_steps"]),
        alpha=float(features["local_innovation_alpha"]),
        minimum_scale=float(features["minimum_scale_m"]),
        covariance_shrinkage=float(features["covariance_shrinkage"]),
    )
    k = int(matrix_config["selectors"]["reports_per_step"])
    selections = {
        selector: selector_indices(
            models.local_tail_scores,
            kind=selector,
            reports_per_step=k,
            static_subset=matrix_config["selectors"]["fit_detection_static_subset"],
        )
        for selector in (STATIC, DYNAMIC)
    }
    lagged = lag_selection(selections[DYNAMIC], int(config["diagnostics"]["lagged_selection_steps"]))
    selections["causal_one_step_lagged_dynamic_k4_diagnostic"] = lagged
    score_rows = {
        name: score_correlated_hotelling(models, selected)
        for name, selected in selections.items()
    }
    transition = {
        name: selection_transition_features(selected) for name, selected in selections.items()
    }
    network_distances, node_lookup = _network_distances(data)
    fit_hops = _leak_hops(data, fit_events, network_distances, node_lookup)
    validation_hops = _leak_hops(data, validation_events, network_distances, node_lookup)
    active_count = _active_leak_count(data.leak_events, len(pressure))
    horizon = int(split["response_horizon_steps"])
    fit_start, fit_stop = int(split["fit_evaluation_start_step"]), int(split["fit_evaluation_stop_step"])
    val_start, val_stop = int(split["validation_evaluation_start_step"]), int(split["validation_evaluation_stop_step"])
    fit_background = ~_window_mask(fit_events, start=fit_start, stop=fit_stop, horizon=horizon)
    val_background = ~_window_mask(validation_events, start=val_start, stop=val_stop, horizon=horizon)
    quantiles = tuple(float(value) for value in config["diagnostics"]["score_quantiles"])
    budget = int(config["focus"]["fit_nuisance_budget_per_event"])
    points = {name: _operating_point(parent, name, budget) for name in (STATIC, DYNAMIC)}
    if any(
        int(points[name]["grid_index"]) != int(config["focus"]["expected_grid_indices"][name])
        for name in points
    ):
        raise ValueError("BattLeDIM parent grid identity changed")

    partition_scores: dict[str, Any] = {}
    alarm_diagnostics: dict[str, Any] = {}
    for name in (STATIC, DYNAMIC):
        scores, locations = score_rows[name]
        point = points[name]
        fit_mask = np.zeros(len(scores), dtype=bool)
        fit_mask[fit_start:fit_stop] = fit_background
        val_mask = np.zeros(len(scores), dtype=bool)
        val_mask[val_start:val_stop] = val_background
        fit_summary = summarize_scores(
            scores, fit_mask, threshold=float(point["threshold"]), quantiles=quantiles
        )
        val_summary = summarize_scores(
            scores, val_mask, threshold=float(point["threshold"]), quantiles=quantiles
        )
        alarms = _alarm_diagnostics(
            scores,
            locations,
            selections[name],
            transition[name],
            active_count,
            validation_events,
            validation_hops,
            point,
            start=val_start,
            stop=val_stop,
            horizon=horizon,
        )
        expected = point["validation"]
        actual = alarms["summary"]
        for field in ("true_positives", "false_positives", "redundant_alarms", "false_negatives"):
            if actual[field] != expected[field]:
                raise ValueError(f"BattLeDIM parent replay changed: {name}:{field}")
        partition_scores[name] = {
            "fit_background": fit_summary,
            "validation_background": val_summary,
            "validation_over_fit_exceedance_rate_ratio": _ratio(
                val_summary["threshold_exceedance_rate"],
                fit_summary["threshold_exceedance_rate"],
            ),
            "validation_transition_exposure": _transition_exposure(
                scores,
                val_background,
                transition[name],
                start=val_start,
                stop=val_stop,
                threshold=float(point["threshold"]),
                quantiles=quantiles,
            ),
        }
        alarm_diagnostics[name] = alarms
        partition_scores[name]["validation_chronological_bins"] = _chronological_bins(
            scores,
            val_background,
            alarms["alarm_rows"],
            start=val_start,
            stop=val_stop,
            bins=int(config["diagnostics"]["chronological_validation_bins"]),
            threshold=float(point["threshold"]),
            quantiles=quantiles,
        )

    dynamic_threshold = float(points[DYNAMIC]["threshold"])
    lag_scores = score_rows["causal_one_step_lagged_dynamic_k4_diagnostic"][0]
    lag_val_mask = np.zeros(len(lag_scores), dtype=bool)
    lag_val_mask[val_start:val_stop] = val_background
    lag_summary = summarize_scores(
        lag_scores, lag_val_mask, threshold=dynamic_threshold, quantiles=quantiles
    )
    current_summary = partition_scores[DYNAMIC]["validation_background"]
    signed_z = np.abs(models.signed_seasonal_drop_z)
    top_z = np.argpartition(signed_z, -k, axis=1)[:, -k:]
    overlap = np.asarray(
        [len(np.intersect1d(a, b)) for a, b in zip(selections[DYNAMIC], top_z)],
        dtype=np.float64,
    )
    reuse = {
        "current_dynamic": current_summary,
        "one_step_lagged_selection_at_same_parent_threshold": lag_summary,
        "current_over_lagged_exceedance_rate_ratio": _ratio(
            current_summary["threshold_exceedance_rate"],
            lag_summary["threshold_exceedance_rate"],
        ),
        "mean_overlap_with_current_top_abs_signed_z_fraction_validation": float(
            np.mean(overlap[val_start:val_stop]) / k
        ),
        "note": "lagged selection is a post-result diagnostic and cannot be promoted from this run",
    }
    diagnostic = config["diagnostics"]
    reuse_ratio = reuse["current_over_lagged_exceedance_rate_ratio"] or 0.0
    drift_ratio = partition_scores[DYNAMIC]["validation_over_fit_exceedance_rate_ratio"] or 0.0
    transition_ratio = partition_scores[DYNAMIC]["validation_transition_exposure"][
        "threshold_exceedance_rate_ratio_changed_over_unchanged"
    ] or 0.0
    reuse_flag = reuse_ratio >= float(diagnostic["selection_reuse_ratio_of_interest"])
    drift_flag = drift_ratio >= float(diagnostic["validation_drift_ratio_of_interest"])
    transition_flag = transition_ratio >= float(
        diagnostic["transition_association_ratio_of_interest"]
    )
    concentration_flag = alarm_diagnostics[DYNAMIC]["largest_false_alarm_sensor_share"] >= float(
        diagnostic["alarm_sensor_concentration_of_interest"]
    )
    decision = config["decision"]
    if reuse_flag and drift_flag:
        outcome = decision["if_reuse_and_drift"]
    elif reuse_flag or transition_flag:
        outcome = decision["if_reuse_or_transition"]
    elif drift_flag:
        outcome = decision["if_drift_only"]
    else:
        outcome = decision["otherwise"]
    return {
        "schema": "autorole.battledim-continuous-false-alarm-root-cause-result.v1",
        "decision": outcome,
        "root_cause_indicators": {
            "current_selection_reuse_inflation": reuse_flag,
            "validation_score_drift": drift_flag,
            "selector_transition_association": transition_flag,
            "false_alarm_sensor_concentration": concentration_flag,
            "ratios": {
                "current_over_lagged_exceedance": reuse_ratio,
                "validation_over_fit_exceedance": drift_ratio,
                "changed_over_unchanged_exceedance": transition_ratio,
            },
        },
        "parent_operating_points": points,
        "partition_score_diagnostics": partition_scores,
        "selection_reuse_diagnostic": reuse,
        "selection_transition_diagnostics": {
            name: {
                "validation_change_steps": int(np.sum(features_["changed"][val_start:val_stop])),
                "validation_mean_replacements": float(
                    np.mean(features_["replacements"][val_start:val_stop])
                ),
            }
            for name, features_ in transition.items()
        },
        "alarm_diagnostics": alarm_diagnostics,
        "active_leak_count_validation": {
            str(value): int(np.sum(active_count[val_start:val_stop] == value))
            for value in np.unique(active_count[val_start:val_stop])
        },
        "boundaries": config["boundaries"],
    }


__all__ = [
    "lag_selection",
    "load_false_alarm_config_text",
    "run_false_alarm_root_cause",
    "selection_transition_features",
    "summarize_scores",
]
