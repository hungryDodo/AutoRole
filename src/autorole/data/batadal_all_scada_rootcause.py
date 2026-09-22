"""Frozen all-SCADA BATADAL modality/capacity diagnostic (NumPy only).

This module intentionally contains no data loading or configuration parsing.  It
accepts the hash-bound adapter's arrays, fits on Dataset03 only, and leaves the
legacy pressure/Cauchy artifact untouched while replaying its small alarm path.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.batadal import BatadalData
from autorole.data.batadal_pressure_metrics import detection_metrics
from autorole.data.batadal_pressure_suitability import (
    fit_hourly_robust_detector,
    hourly_local_scores,
    persisted_alarm_trace,
)
from autorole.data.batadal_tail_calibrated_fusion import (
    add_one_upper_tail_pvalues,
    fusion_statistic,
)


RESULT_SCHEMA = "autorole.batadal-all-scada-rootcause-result.v1"
_WARMUP = 24


def _hours(timestamps: np.ndarray) -> np.ndarray:
    value = np.asarray(timestamps)
    if value.ndim != 1 or not len(value):
        raise ValueError("BATADAL all-SCADA timestamps are invalid")
    if np.issubdtype(value.dtype, np.datetime64):
        integer = value.astype("datetime64[h]").astype(np.int64)
    elif np.issubdtype(value.dtype, np.number) and np.all(np.isfinite(value)):
        integer = value.astype(np.int64).astype("datetime64[s]").astype("datetime64[h]").astype(np.int64)
    else:
        raise ValueError("BATADAL all-SCADA timestamps are invalid")
    return np.mod(integer, 24).astype(np.int8)


def _chronology(timestamps: np.ndarray) -> None:
    value = np.asarray(timestamps)
    if value.ndim != 1 or len(value) < 2:
        raise ValueError("BATADAL all-SCADA chronology is invalid")
    if np.issubdtype(value.dtype, np.datetime64):
        hour = value.astype("datetime64[h]")
    elif np.issubdtype(value.dtype, np.number) and np.all(np.isfinite(value)):
        hour = value.astype(np.int64).astype("datetime64[s]").astype("datetime64[h]")
    else:
        raise ValueError("BATADAL all-SCADA chronology is invalid")
    if not np.all(np.diff(hour.astype(np.int64)) == 1):
        raise ValueError("BATADAL all-SCADA samples must be chronological hourly rows")


def validate_continuous_status_inputs(
    continuous: np.ndarray, status: np.ndarray, timestamps: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return validated two-dimensional continuous and binary-status arrays."""

    cont = np.asarray(continuous, dtype=np.float64)
    state = np.asarray(status)
    if (
        cont.ndim != 2
        or state.ndim != 2
        or cont.shape[0] != state.shape[0]
        or cont.shape[0] != len(timestamps)
        or cont.shape[1] < 1
        or not np.all(np.isfinite(cont))
        or not np.issubdtype(state.dtype, np.number)
        or not np.all(np.isfinite(state))
        or not np.all((state == 0) | (state == 1))
    ):
        raise ValueError("BATADAL all-SCADA continuous/status inputs are invalid")
    _chronology(timestamps)
    return cont, state.astype(np.int8, copy=False)


def _target_rows(rows: slice, length: int) -> np.ndarray:
    start = 0 if rows.start is None else int(rows.start)
    stop = length if rows.stop is None else int(rows.stop)
    if start < _WARMUP or stop <= start or stop > length:
        raise ValueError("BATADAL all-SCADA target-row split is invalid")
    return np.arange(start, stop, dtype=np.int64)


def fit_seasonal_marginal(
    continuous: np.ndarray, status: np.ndarray, timestamps: np.ndarray, rows: slice
) -> dict[str, np.ndarray]:
    """Fit D0 hour-conditioned continuous medians and binary Laplace tables."""

    cont, state = validate_continuous_status_inputs(continuous, status, timestamps)
    target = _target_rows(rows, len(cont))
    hour = _hours(timestamps)
    medians = np.empty((24, cont.shape[1]), dtype=np.float64)
    status_counts = np.empty((24, state.shape[1], 2), dtype=np.int64)
    for value in range(24):
        picked = target[hour[target] == value]
        if not len(picked):
            raise ValueError("BATADAL D0 fit lacks an hour stratum")
        medians[value] = np.median(cont[picked], axis=0)
        status_counts[value, :, 0] = np.sum(state[picked] == 0, axis=0)
        status_counts[value, :, 1] = np.sum(state[picked] == 1, axis=0)
    return {"medians": medians, "status_counts": status_counts}


def seasonal_marginal_scores(
    continuous: np.ndarray, status: np.ndarray, timestamps: np.ndarray, model: Mapping[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    cont, state = validate_continuous_status_inputs(continuous, status, timestamps)
    medians = np.asarray(model.get("medians"), dtype=np.float64)
    counts = np.asarray(model.get("status_counts"), dtype=np.int64)
    if medians.shape != (24, cont.shape[1]) or counts.shape != (24, state.shape[1], 2) or np.any(counts < 0):
        raise ValueError("BATADAL D0 model is invalid")
    hour = _hours(timestamps)
    d0_cont = np.abs(cont - medians[hour])
    numerator = np.take_along_axis(counts[hour], state[:, :, None], axis=2)[:, :, 0] + 1
    d0_status = -np.log(numerator / (np.sum(counts[hour], axis=2) + 2))
    if not np.all(np.isfinite(d0_cont)) or not np.all(np.isfinite(d0_status)):
        raise ValueError("BATADAL D0 scores are nonfinite")
    return d0_cont, d0_status


def _ridge_design(
    continuous: np.ndarray, status: np.ndarray, timestamps: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    hour = _hours(timestamps)[target]
    raw_cont = np.concatenate((continuous[target - 1], continuous[target - 24]), axis=1)
    raw_status = np.concatenate((status[target - 1], status[target - 24]), axis=1).astype(np.float64)
    indicators = np.eye(24, dtype=np.float64)[hour]
    return np.concatenate((raw_cont, raw_status, indicators), axis=1), hour


def fit_causal_ridge_predictive(
    continuous: np.ndarray,
    status: np.ndarray,
    timestamps: np.ndarray,
    rows: slice,
    *,
    alpha: float = 0.01,
) -> dict[str, np.ndarray | float | int]:
    """Fit D1 multi-output ridge on only lag-1/lag-24 and hour features."""

    cont, state = validate_continuous_status_inputs(continuous, status, timestamps)
    target = _target_rows(rows, len(cont))
    if not np.isfinite(alpha) or float(alpha) != 0.01:
        raise ValueError("BATADAL D1 ridge alpha must remain 0.01")
    raw, _ = _ridge_design(cont, state, timestamps, target)
    continuous_columns = 2 * cont.shape[1]
    x_mean = np.mean(raw[:, :continuous_columns], axis=0)
    x_std = np.std(raw[:, :continuous_columns], axis=0, ddof=0)
    x_zero = x_std == 0.0
    x_std[x_zero] = 1.0
    design = raw.copy()
    design[:, :continuous_columns] = (design[:, :continuous_columns] - x_mean) / x_std
    y_mean = np.mean(cont[target], axis=0)
    y_std = np.std(cont[target], axis=0, ddof=0)
    y_zero = y_std == 0.0
    y_std[y_zero] = 1.0
    target_y = (cont[target] - y_mean) / y_std
    design = np.concatenate((np.ones((len(target), 1), dtype=np.float64), design), axis=1)
    penalty = np.eye(design.shape[1], dtype=np.float64) * float(alpha)
    penalty[0, 0] = 0.0
    gram = design.T @ design / len(design) + penalty
    rhs = design.T @ target_y / len(design)
    try:
        coefficients = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError as exc:
        raise ValueError("BATADAL D1 ridge fit is singular") from exc
    if not np.all(np.isfinite(coefficients)):
        raise ValueError("BATADAL D1 ridge coefficients are nonfinite")
    return {
        "coefficients": coefficients, "continuous_mean": x_mean, "continuous_std": x_std,
        "target_mean": y_mean, "target_std": y_std, "target_std_zero_replaced": y_zero,
        "predictor_std_zero_replaced": x_zero, "input_count": int(design.shape[1] - 1),
        "coefficient_count": int(coefficients.size), "alpha": float(alpha),
        "objective": "||Y-XB||_F^2/n + 0.01||B_nonintercept||_F^2",
        "predictors": "continuous_lag1_lag24_fit_standardized;binary_lag1_lag24_raw;hour_indicators_raw",
        "targets": "continuous_fit_standardized",
    }


def causal_ridge_predictive_scores(
    continuous: np.ndarray, status: np.ndarray, timestamps: np.ndarray, model: Mapping[str, Any]
) -> np.ndarray:
    cont, state = validate_continuous_status_inputs(continuous, status, timestamps)
    if len(cont) <= _WARMUP:
        raise ValueError("BATADAL D1 score inputs lack warmup")
    target = np.arange(_WARMUP, len(cont), dtype=np.int64)
    raw, _ = _ridge_design(cont, state, timestamps, target)
    width = 2 * cont.shape[1]
    x_mean, x_std = np.asarray(model.get("continuous_mean")), np.asarray(model.get("continuous_std"))
    y_mean, y_std = np.asarray(model.get("target_mean")), np.asarray(model.get("target_std"))
    coefficients = np.asarray(model.get("coefficients"), dtype=np.float64)
    if x_mean.shape != (width,) or x_std.shape != (width,) or y_mean.shape != (cont.shape[1],) or y_std.shape != y_mean.shape or coefficients.shape != (raw.shape[1] + 1, cont.shape[1]) or np.any(x_std <= 0) or np.any(y_std <= 0):
        raise ValueError("BATADAL D1 model is invalid")
    raw[:, :width] = (raw[:, :width] - x_mean) / x_std
    prediction = np.concatenate((np.ones((len(raw), 1)), raw), axis=1) @ coefficients
    score = np.zeros_like(cont, dtype=np.float64)
    score[_WARMUP:] = np.abs((cont[target] - y_mean) / y_std - prediction)
    if not np.all(np.isfinite(score)):
        raise ValueError("BATADAL D1 scores are nonfinite")
    return score


def causal_status_scores(
    status: np.ndarray, timestamps: np.ndarray, fit_rows: slice) -> np.ndarray:
    """D1 binary-state Laplace surprisal conditional on hour and prior state."""

    state = np.asarray(status)
    dummy = np.zeros((len(state), 1), dtype=np.float64)
    _, state = validate_continuous_status_inputs(dummy, state, timestamps)
    target = _target_rows(fit_rows, len(state))
    hour = _hours(timestamps)
    counts = np.zeros((24, 2, state.shape[1], 2), dtype=np.int64)
    for h in range(24):
        picked = target[hour[target] == h]
        for previous in range(2):
            for channel in range(state.shape[1]):
                rows = picked[state[picked - 1, channel] == previous]
                if len(rows):
                    counts[h, previous, channel, 0] = int(np.sum(state[rows, channel] == 0))
                    counts[h, previous, channel, 1] = int(np.sum(state[rows, channel] == 1))
    return counts


def score_causal_status(status: np.ndarray, timestamps: np.ndarray, counts: np.ndarray) -> np.ndarray:
    state = np.asarray(status)
    dummy = np.zeros((len(state), 1), dtype=np.float64)
    _, state = validate_continuous_status_inputs(dummy, state, timestamps)
    table = np.asarray(counts, dtype=np.int64)
    if table.shape != (24, 2, state.shape[1], 2) or np.any(table < 0):
        raise ValueError("BATADAL D1 status model is invalid")
    result = np.zeros(state.shape, dtype=np.float64)
    target = np.arange(_WARMUP, len(state), dtype=np.int64)
    hour = _hours(timestamps)[target, None]
    previous = state[target - 1]
    channel = np.arange(state.shape[1], dtype=np.int64)[None, :]
    selected = table[hour, previous, channel]
    num = np.take_along_axis(selected, state[target, :, None], axis=2)[:, :, 0] + 1
    result[target] = -np.log(num / (np.sum(selected, axis=2) + 2))
    return result


def strict_persisted_alarm_trace(
    statistic: np.ndarray, threshold: float, *, persistence: int = 2, refractory: int = 24
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frozen new-rule alarm: q99 uses strict exceedance, unlike the legacy arm."""

    value = np.asarray(statistic, dtype=np.float64)
    if value.ndim != 1 or not np.all(np.isfinite(value)) or not np.isfinite(threshold) or persistence != 2 or refractory != 24:
        raise ValueError("BATADAL new alarm rule is invalid")
    exceeded, active, emitted = value > threshold, np.zeros(value.shape, bool), np.zeros(value.shape, bool)
    run, last = 0, -refractory - 1
    for index, hit in enumerate(exceeded):
        run = run + 1 if hit else 0
        active[index] = run >= persistence
        if active[index] and index - last > refractory:
            emitted[index], last = True, index
    return exceeded, active, emitted


def _select_modality(data: BatadalData, config: Mapping[str, Any], mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, list[str]]]:
    try:
        group_names = config["modalities"][f"{mode}_groups"]
        groups = config["modalities"]["groups"]
        source = {
            "levels": (data.train_level_m, data.development_level_m, data.level_columns, "continuous"),
            "flows": (data.train_flow_lps, data.development_flow_lps, data.flow_columns, "continuous"),
            "statuses": (data.train_status, data.development_status, data.status_columns, "binary"),
            "pressures": (data.train_pressure_m, data.development_pressure_m, data.pressure_columns, "continuous"),
        }
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("BATADAL all-SCADA adapter/config interface is incomplete") from exc
    continuous_parts: list[np.ndarray] = []
    status_parts: list[np.ndarray] = []
    development_continuous: list[np.ndarray] = []
    development_status: list[np.ndarray] = []
    diagnostic: dict[str, list[str]] = {}
    for group_name in group_names:
        name = str(group_name)
        if name not in source or name not in groups or not isinstance(groups[name], Mapping):
            raise ValueError("BATADAL all-SCADA modality group changed")
        train, development, columns, kind = source[name]
        if int(groups[name].get("count", -1)) != len(columns) or str(groups[name].get("kind")) != kind:
            raise ValueError("BATADAL all-SCADA modality group roster changed")
        diagnostic[name] = [str(value) for value in columns]
        if kind == "continuous":
            continuous_parts.append(np.asarray(train, dtype=np.float64))
            development_continuous.append(np.asarray(development, dtype=np.float64))
        else:
            status_parts.append(np.asarray(train))
            development_status.append(np.asarray(development))
    if not continuous_parts:
        raise ValueError("BATADAL modality must retain continuous channels")
    return (
        np.concatenate(continuous_parts, axis=1),
        np.concatenate(status_parts, axis=1) if status_parts else np.empty((len(continuous_parts[0]), 0), dtype=np.int8),
        np.concatenate(development_continuous, axis=1),
        np.concatenate(development_status, axis=1) if development_status else np.empty((len(development_continuous[0]), 0), dtype=np.int8), diagnostic,
    )


def _validate_frozen_boundary(data: BatadalData, config: Mapping[str, Any]) -> None:
    """Reject roster/config drift before any fitted statistic is produced."""

    try:
        split, detector, tail, aggregation, alarm = (config[key] for key in ("split", "detectors", "tail_mapping", "aggregation", "alarm"))
        groups = config["modalities"]["groups"]
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL all-SCADA frozen config is incomplete") from exc
    fixed_split = {
        "normal_fit_rows": [0, 7008], "model_target_start": 24, "d0_fit_rows": [24, 7008],
        "tail_reference_rows": [7008, 7884], "tail_reference_count": 876,
        "aggregate_threshold_rows": [7884, 8761], "aggregate_threshold_count": 877,
        "development_rows": 4177, "development_warmup_rows": 24,
    }
    if config.get("schema") != "autorole.batadal-all-scada-modality-capacity-rootcause.v1" or config.get("id") != "batadal_all_scada_modality_capacity_rootcause_v1" or any(split.get(key) != value for key, value in fixed_split.items()):
        raise ValueError("BATADAL all-SCADA frozen identity or split changed")
    ridge_rule = detector.get("causal_ridge_predictive", {})
    if ridge_rule.get("lags") != [1, 24] or ridge_rule.get("hour_indicators") != 24 or float(ridge_rule.get("alpha", np.nan)) != .01 or ridge_rule.get("objective") != "frobenius_squared_error_over_n_plus_alpha_times_squared_nonintercept_frobenius_norm" or ridge_rule.get("continuous_lag_predictors") != "fit_only_population_standardized" or ridge_rule.get("binary_lag_and_hour_indicators") != "raw" or detector.get("seasonal_marginal", {}).get("status_formula") != "negative_log_count_plus_1_over_total_plus_2" or ridge_rule.get("status_formula") != "negative_log_count_plus_1_over_total_plus_2" or tail.get("reference_count") != 876 or tail.get("denominator") != 877 or aggregation.get("statistic") != "mean_negative_natural_log_p" or alarm.get("comparison") != "strict_greater_than" or alarm.get("quantile_method") != "higher" or float(alarm.get("calibration_quantile", np.nan)) != .99 or alarm.get("first_24_hours") != "forced_safe_for_full_official_metrics":
        raise ValueError("BATADAL all-SCADA detector/calibration rule changed")
    expected_groups = {"levels": (7, "continuous"), "flows": (12, "continuous"), "statuses": (12, "binary"), "pressures": (12, "continuous")}
    if set(groups) != set(expected_groups) or any((int(groups[key].get("count", -1)), groups[key].get("kind")) != value for key, value in expected_groups.items()):
        raise ValueError("BATADAL all-SCADA group roster changed")
    if np.asarray(data.train_all_scada).shape != (8761, 43) or np.asarray(data.development_all_scada).shape != (4177, 43) or len(data.all_scada_columns) != 43 or not np.all(np.isfinite(data.train_all_scada)) or not np.all(np.isfinite(data.development_all_scada)):
        raise ValueError("BATADAL all-SCADA raw roster shape changed")
    gate = config.get("gate", {})
    if tuple(config.get("cells", ())) != ("pressure_seasonal", "all_scada_seasonal", "pressure_predictive", "all_scada_predictive") or gate.get("eligible_all_scada_cells") != ["all_scada_seasonal", "all_scada_predictive"] or int(gate.get("required_episode_hits", -1)) != 7 or float(gate.get("maximum_evaluable_false_alarms_per_1000_safe_hours", np.nan)) != 10.0 or gate.get("attribution") != "paired_within_detector_conditional_not_group_causal" or gate.get("excludes_first_24_hours_from_safe_hour_denominator") is not True:
        raise ValueError("BATADAL all-SCADA cell roster or gate changed")


def _score_cell(data: BatadalData, config: Mapping[str, Any], mode: str, stage: str) -> dict[str, Any]:
    split, alarm = config["split"], config["alarm"]
    fit = slice(*split["normal_fit_rows"])
    target_start = int(split["model_target_start"])
    if fit != slice(0, 7008) or target_start != _WARMUP or int(alarm["persistence_hours"]) != 2 or int(alarm["refractory_hours"]) != 24:
        raise ValueError("BATADAL all-SCADA frozen split/alarm changed")
    modality_key = "pressure_only" if mode == "pressure" else mode
    cont, status, dev_cont, dev_status, groups = _select_modality(data, config, modality_key)
    target_fit = slice(target_start, fit.stop)
    if stage == "seasonal":
        d0 = fit_seasonal_marginal(cont, status, data.normal.timestamps, target_fit)
        normal_stage = seasonal_marginal_scores(cont, status, data.normal.timestamps, d0)
        development_stage = seasonal_marginal_scores(dev_cont, dev_status, data.development_timestamps, d0)
        normal_score, development_score = np.concatenate(normal_stage, axis=1), np.concatenate(development_stage, axis=1)
        coefficient_diagnostics: dict[str, Any] = {"d0_input_count": int(cont.shape[1] + status.shape[1])}
        model_parameters = {
            "seasonal": {
                "medians": d0["medians"].tolist(),
                "status_counts": d0["status_counts"].tolist(),
            }
        }
        stage_score_shapes = {"normal_d0_continuous": list(normal_stage[0].shape), "normal_d0_status": list(normal_stage[1].shape), "development_d0_continuous": list(development_stage[0].shape), "development_d0_status": list(development_stage[1].shape)}
    elif stage == "predictive":
        ridge = fit_causal_ridge_predictive(cont, status, data.normal.timestamps, target_fit, alpha=float(config["detectors"]["causal_ridge_predictive"]["alpha"]))
        normal_continuous = causal_ridge_predictive_scores(cont, status, data.normal.timestamps, ridge)
        development_continuous = causal_ridge_predictive_scores(dev_cont, dev_status, data.development_timestamps, ridge)
        if status.shape[1]:
            status_counts = causal_status_scores(status, data.normal.timestamps, target_fit)
            normal_status = score_causal_status(status, data.normal.timestamps, status_counts)
            development_status = score_causal_status(dev_status, data.development_timestamps, status_counts)
        else:
            normal_status = np.empty((len(cont), 0), dtype=np.float64)
            development_status = np.empty((len(dev_cont), 0), dtype=np.float64)
            status_counts = np.empty((24, 2, 0, 2), dtype=np.int64)
        normal_score, development_score = np.concatenate((normal_continuous, normal_status), axis=1), np.concatenate((development_continuous, development_status), axis=1)
        coefficient_diagnostics = {key: (value.tolist() if isinstance(value, np.ndarray) else value) for key, value in ridge.items() if key in {"input_count", "coefficient_count", "alpha", "objective", "predictors", "targets", "target_std_zero_replaced", "predictor_std_zero_replaced"}}
        model_parameters = {
            "ridge": {
                key: (value.tolist() if isinstance(value, np.ndarray) else value)
                for key, value in ridge.items()
                if key in {"coefficients", "continuous_mean", "continuous_std", "target_mean", "target_std", "target_std_zero_replaced", "predictor_std_zero_replaced", "alpha", "objective", "predictors", "targets"}
            },
            "status_counts": status_counts.tolist(),
        }
        stage_score_shapes = {"normal_d1_continuous": list(normal_continuous.shape), "normal_d1_status": list(normal_status.shape), "development_d1_continuous": list(development_continuous.shape), "development_d1_status": list(development_status.shape)}
    else:
        raise ValueError("BATADAL detector stage is invalid")
    reference, calibration = slice(*split["tail_reference_rows"]), slice(*split["aggregate_threshold_rows"])
    if reference != slice(7008, 7884) or calibration != slice(7884, 8761):
        raise ValueError("BATADAL all-SCADA calibration split changed")
    p_cal = add_one_upper_tail_pvalues(normal_score[reference], normal_score[calibration])
    p_dev = add_one_upper_tail_pvalues(normal_score[reference], development_score)
    cal_stat = np.mean(-np.log(p_cal), axis=1)
    threshold = float(np.quantile(cal_stat, 0.99, method="higher"))
    statistic = np.mean(-np.log(p_dev), axis=1)
    statistic[:_WARMUP] = 0.0
    exceeded, active, emitted = strict_persisted_alarm_trace(statistic, threshold)
    cal_exceeded, cal_active, cal_emitted = strict_persisted_alarm_trace(cal_stat, threshold)
    if np.any(data.official_attack_mask[:_WARMUP]):
        raise ValueError("BATADAL development warmup overlaps official attack truth")
    evaluable = np.arange(len(active)) >= _WARMUP
    truth = np.asarray(data.official_attack_mask, dtype=bool)
    tp, fp = int(np.sum(active & truth & evaluable)), int(np.sum(active & ~truth & evaluable))
    tn, fn = int(np.sum(~active & ~truth & evaluable)), int(np.sum(~active & truth & evaluable))
    evaluable_safe = int(np.sum(~truth & evaluable))
    evaluable_false = int(np.sum(emitted & ~truth & evaluable))
    selected_groups = config["modalities"][f"{modality_key}_groups"]
    cont_labels = [channel for group in selected_groups if config["modalities"]["groups"][group]["kind"] == "continuous" for channel in groups[group]]
    status_labels = [channel for group in selected_groups if config["modalities"]["groups"][group]["kind"] == "binary" for channel in groups[group]]
    labels = [f"continuous:{name}" for name in cont_labels] + [f"status:{name}" for name in status_labels]
    group_diagnostics = {}
    continuous_cursor, status_cursor = 0, 0
    for group in selected_groups:
        width = len(groups[group])
        if config["modalities"]["groups"][group]["kind"] == "continuous":
            indices = slice(continuous_cursor, continuous_cursor + width)
            continuous_cursor += width
        else:
            indices = slice(cont.shape[1] + status_cursor, cont.shape[1] + status_cursor + width)
            status_cursor += width
        values = -np.log(p_dev[:, indices])
        group_diagnostics[group] = {"explanatory_contribution_only": True, "channel_count": width, "calibration_mean_contribution": float(np.mean(-np.log(p_cal[:, indices]))), "development_max_mean_contribution": float(np.max(np.mean(values, axis=1)))}
    return {
        "cell": f"{mode}_{stage}", "modality": mode, "stage": stage, "groups": groups,
        "channel_counts": {"continuous": int(cont.shape[1]), "status": int(status.shape[1]), "total": int(normal_score.shape[1])},
        "group_diagnostics": group_diagnostics,
        "tail_mapping": {"reference_count": 876, "denominator": 877},
        "threshold": threshold, "calibration_threshold_tie_count": int(np.sum(cal_stat == threshold)), "calibration_exceedances_strict": int(np.sum(cal_exceeded)),
        "calibration_active_count": int(np.sum(cal_active)), "calibration_active_per_1000_hours": float(1000.0 * np.sum(cal_active) / len(cal_active)), "calibration_emitted_count": int(np.sum(cal_emitted)), "calibration_emitted_per_1000_hours": float(1000.0 * np.sum(cal_emitted) / len(cal_emitted)),
        "calibration_hours": int(len(cal_stat)), "metrics": detection_metrics(active, emitted, data.official_attack_mask, data.attack_intervals),
        "evaluable_metrics": {"warmup_rows_forced_safe": _WARMUP, "official_safe_hours": int(np.sum(~truth)), "evaluable_safe_hours": evaluable_safe, "emitted_false_alarms": evaluable_false, "emitted_false_alarms_per_1000_evaluable_safe_hours": float(1000.0 * evaluable_false / evaluable_safe), "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn}},
        "coefficient_input_diagnostics": coefficient_diagnostics,
        "model_parameters": model_parameters,
        "per_channel": {label: {"reference_raw_q99": float(np.quantile(normal_score[reference, index], .99, method="higher")), "later_calibration_raw_q99": float(np.quantile(normal_score[calibration, index], .99, method="higher")), "calibration_p_min": float(np.min(p_cal[:, index])), "calibration_p_median": float(np.median(p_cal[:, index])), "calibration_p_equal_one_fraction": float(np.mean(p_cal[:, index] == 1.0)), "development_max": float(np.max(development_score[:, index]))} for index, label in enumerate(labels)},
        "audit": {"statistic": statistic.tolist(), "raw_exceedance": exceeded.tolist(), "active": active.tolist(), "emitted": emitted.tolist(), "development_warmup_suppressed": _WARMUP},
        "stage_score_shapes": stage_score_shapes,
    }


def recompute_old_all12_cauchy_arm(
    data: BatadalData,
    old_config: Mapping[str, Any],
    retained_old: Mapping[str, Any],
    *,
    expected_all12: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Replay exactly the frozen legacy all-12 Cauchy arm, without K4/null work."""

    try:
        split, old_alarm, fusions = old_config["split"], old_config["alarm"], old_config["fusions"]
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL old Cauchy config is incomplete") from exc
    if old_config.get("schema") != "autorole.batadal-tail-calibrated-fusion-rootcause.v1" or split.get("normal_fit_rows") != [0, 7008] or split.get("tail_reference_rows") != [7008, 7884] or split.get("aggregate_threshold_rows") != [7884, 8761] or fusions.get("primary") != "equal_weight_cauchy" or tuple(old_alarm.get(key) for key in ("calibration_quantile", "quantile_method", "persistence_hours", "refractory_hours")) != (.99, "higher", 2, 24):
        raise ValueError("BATADAL old Cauchy frozen boundaries changed")
    pressure = np.asarray(data.normal.x, dtype=np.float64)
    if pressure.shape != (8761, 12, 1) or len(data.development_pressure_m) != 4177:
        raise ValueError("BATADAL old-arm source shape changed")
    centers, scales = fit_hourly_robust_detector(pressure[:7008, :, 0], data.normal.timestamps[:7008])
    normal = hourly_local_scores(pressure[:, :, 0], data.normal.timestamps, centers, scales)
    development = hourly_local_scores(data.development_pressure_m, data.development_timestamps, centers, scales)
    ref, cal = slice(*split["tail_reference_rows"]), slice(*split["aggregate_threshold_rows"])
    p_cal = add_one_upper_tail_pvalues(normal[ref], normal[cal])
    p_dev = add_one_upper_tail_pvalues(normal[ref], development)
    clip = tuple(float(value) for value in old_config["fusions"]["equal_weight_cauchy"]["p_clip"])
    cal_stat = fusion_statistic(p_cal, np.ones_like(p_cal, bool), "equal_weight_cauchy", cauchy_clip=clip)
    threshold = float(np.quantile(cal_stat, float(old_alarm["calibration_quantile"]), method=str(old_alarm["quantile_method"])))
    statistic = fusion_statistic(p_dev, np.ones_like(p_dev, bool), "equal_weight_cauchy", cauchy_clip=clip)
    active, emitted = persisted_alarm_trace(statistic, threshold, persistence=int(old_alarm["persistence_hours"]), refractory=int(old_alarm["refractory_hours"]))
    try:
        retained_arm = retained_old["fusions"]["equal_weight_cauchy"]["arms"]["all12_calibrated_fusion_ceiling"]
        expected = expected_all12 if expected_all12 is not None else retained_arm
        expected_threshold = expected["threshold"]
        expected_hits = expected["episode_hits"] if expected_all12 is not None else expected["metrics"]["operational_episode_hits"]
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL retained old Cauchy arm is malformed") from exc
    metrics = detection_metrics(active, emitted, data.official_attack_mask, data.attack_intervals)
    emitted_timestamps = [
        str(np.datetime_as_string(data.development_timestamps[index], unit="h"))
        for index in np.flatnonzero(emitted)
    ]
    events = {}
    for event in data.attack_intervals:
        section = slice(event.start_step, event.end_step_exclusive)
        events[event.attack_id] = {"max_ratio": float(np.max(statistic[section]) / threshold), "raw_exceedance_hours": int(np.sum(statistic[section] >= threshold)), "active_qualification_hours": int(np.sum(active[section])), "emitted_hours": int(np.sum(emitted[section]))}
    checks = {
        "threshold_exact": bool(threshold == float(expected_threshold)),
        "hits_exact": metrics["operational_episode_hits"] == list(expected_hits),
        "retained_threshold_exact": bool(float(retained_arm["threshold"]) == float(expected_threshold)),
        "retained_hits_exact": retained_arm["metrics"]["operational_episode_hits"] == list(expected_hits),
        "retained_metrics_exact": metrics == retained_arm["metrics"],
        "retained_emitted_timestamps_exact": emitted_timestamps
        == retained_arm["emitted_alarm_timestamps"],
    }
    if not all(checks.values()):
        raise ValueError(f"BATADAL old Cauchy replay failed: {checks}")
    return {"threshold": threshold, "metrics": metrics, "emitted_alarm_timestamps": emitted_timestamps, "per_event": events, "audit": {"statistic": statistic.tolist(), "raw_exceedance": (statistic >= threshold).tolist(), "active": active.tolist(), "emitted": emitted.tolist()}, "expected_reproduction": checks, "retained_artifact_mutated": False}


def _paired_delay_contrast(
    left: Mapping[str, Any], right: Mapping[str, Any], durations: np.ndarray
) -> dict[str, Any]:
    """Descriptive left-versus-right episode contrast; positive improvement favors left."""

    left_hits = np.asarray(left["operational_episode_hits"], dtype=bool)
    right_hits = np.asarray(right["operational_episode_hits"], dtype=bool)
    left_delay = np.asarray(left["operational_censored_delay_hours"], dtype=np.float64)
    right_delay = np.asarray(right["operational_censored_delay_hours"], dtype=np.float64)
    if left_hits.shape != (7,) or right_hits.shape != (7,) or left_delay.shape != (7,) or right_delay.shape != (7,) or durations.shape != (7,) or np.any(durations <= 0) or not np.all(np.isfinite(left_delay)) or not np.all(np.isfinite(right_delay)):
        raise ValueError("BATADAL paired episode contrast inputs are invalid")
    improvement = right_delay - left_delay
    normalized = improvement / durations
    return {
        "left_minus_right_episode_hit_count": int(np.sum(left_hits) - np.sum(right_hits)),
        "per_event_censored_delay_improvement_right_minus_left_hours": improvement.tolist(),
        "mean_censored_delay_improvement_right_minus_left_hours": float(np.mean(improvement)),
        "mean_duration_normalized_delay_improvement_right_minus_left": float(np.mean(normalized)),
    }


def gate_pattern_attribution(
    cells: Mapping[str, Mapping[str, Any]], config: Mapping[str, Any], *, durations: Sequence[int]
) -> dict[str, Any]:
    gate = config["gate"]
    required = int(gate["required_episode_hits"])
    maximum = float(gate["maximum_evaluable_false_alarms_per_1000_safe_hours"])
    event_durations = np.asarray(durations, dtype=np.float64)
    if event_durations.shape != (7,) or not np.all(np.isfinite(event_durations)) or np.any(event_durations <= 0):
        raise ValueError("BATADAL frozen event durations are invalid")
    passed = {}
    for name, cell in cells.items():
        official, evaluable = cell["metrics"], cell["evaluable_metrics"]
        passed[name] = int(sum(official["operational_episode_hits"])) >= required and evaluable["emitted_false_alarms_per_1000_evaluable_safe_hours"] <= maximum
    all_scada_pass = passed["all_scada_seasonal"] or passed["all_scada_predictive"]
    if not all_scada_pass:
        decision = "REJECT_ALL_SCADA_TASK_SIGNAL"
    elif passed["all_scada_predictive"] and not passed["all_scada_seasonal"]:
        decision = "ADVANCE_ALL_SCADA_PREDICTIVE_CAPACITY_SIGNAL"
    elif passed["all_scada_seasonal"] and not passed["all_scada_predictive"]:
        decision = "ADVANCE_ALL_SCADA_SEASONAL_SIGNAL"
    else:
        decision = "ADVANCE_ALL_SCADA_DUAL_STAGE_SIGNAL"
    seasonal_modality = _paired_delay_contrast(cells["all_scada_seasonal"]["metrics"], cells["pressure_seasonal"]["metrics"], event_durations)
    predictive_modality = _paired_delay_contrast(cells["all_scada_predictive"]["metrics"], cells["pressure_predictive"]["metrics"], event_durations)
    pressure_stage = _paired_delay_contrast(cells["pressure_predictive"]["metrics"], cells["pressure_seasonal"]["metrics"], event_durations)
    all_scada_stage = _paired_delay_contrast(cells["all_scada_predictive"]["metrics"], cells["all_scada_seasonal"]["metrics"], event_durations)
    difference_in_differences = float(
        all_scada_stage["mean_duration_normalized_delay_improvement_right_minus_left"]
        - pressure_stage["mean_duration_normalized_delay_improvement_right_minus_left"]
    )
    return {
        "cell_task_pass": passed, "all_scada_task_pass": all_scada_pass,
        "seasonal_all_scada_vs_pressure": bool(passed["all_scada_seasonal"] and not passed["pressure_seasonal"]),
        "predictive_all_scada_vs_pressure": bool(passed["all_scada_predictive"] and not passed["pressure_predictive"]),
        "pressure_predictive_vs_seasonal": {"predictive_only": bool(passed["pressure_predictive"] and not passed["pressure_seasonal"]), "seasonal_only": bool(passed["pressure_seasonal"] and not passed["pressure_predictive"]), "both": bool(passed["pressure_predictive"] and passed["pressure_seasonal"])},
        "all_scada_predictive_vs_seasonal": {"predictive_only": bool(passed["all_scada_predictive"] and not passed["all_scada_seasonal"]), "seasonal_only": bool(passed["all_scada_seasonal"] and not passed["all_scada_predictive"]), "both": bool(passed["all_scada_predictive"] and passed["all_scada_seasonal"])},
        "paired_descriptive_contrasts": {"descriptive_only_no_independent_episode_or_significance_claim": True, "all_scada_vs_pressure": {"seasonal": seasonal_modality, "predictive": predictive_modality}, "predictive_vs_seasonal": {"pressure": pressure_stage, "all_scada": all_scada_stage}, "difference_in_differences_mean_duration_normalized_delay": difference_in_differences},
        "decision": decision,
    }


def run_batadal_all_scada_rootcause(
    data: BatadalData, config: Mapping[str, Any], old_fusion_config: Mapping[str, Any], retained_old_result: Mapping[str, Any]
) -> dict[str, Any]:
    """Run the four frozen 2x2 cells and the independent legacy alarm-stage replay."""

    _validate_frozen_boundary(data, config)
    split = config.get("split", {})
    if int(split.get("development_rows", -1)) != 4177 or int(split.get("development_warmup_rows", -1)) != _WARMUP or len(data.official_attack_mask) != 4177:
        raise ValueError("BATADAL all-SCADA development boundary changed")
    expected_cells = ("pressure_seasonal", "all_scada_seasonal", "pressure_predictive", "all_scada_predictive")
    if tuple(config.get("cells", ())) != expected_cells:
        raise ValueError("BATADAL all-SCADA 2x2 cell roster changed")
    cells = {}
    for name in expected_cells:
        mode, stage = name.rsplit("_", 1)
        cells[name] = _score_cell(data, config, mode, stage)
    try:
        expected_old = config["parents"]["calibrated_fusion"]["expected_all12"]
    except (KeyError, TypeError) as exc:
        raise ValueError("BATADAL old Cauchy expected reproduction is missing") from exc
    return {"schema": RESULT_SCHEMA, "source_scope": "dataset03_fit_tail_reference_aggregate_calibration_and_consumed_dataset04_only", "cells": cells, "gate": gate_pattern_attribution(cells, config, durations=[event.duration_hours for event in data.attack_intervals]), "old_cauchy_alarm_stage": recompute_old_all12_cauchy_arm(data, old_fusion_config, retained_old_result, expected_all12=expected_old), "boundaries": dict(config["boundaries"])}


run_batadal_all_scada_modality_capacity_rootcause = run_batadal_all_scada_rootcause


__all__ = ["RESULT_SCHEMA", "causal_ridge_predictive_scores", "causal_status_scores", "fit_causal_ridge_predictive", "fit_seasonal_marginal", "gate_pattern_attribution", "recompute_old_all12_cauchy_arm", "run_batadal_all_scada_modality_capacity_rootcause", "run_batadal_all_scada_rootcause", "score_causal_status", "seasonal_marginal_scores", "strict_persisted_alarm_trace", "validate_continuous_status_inputs"]
