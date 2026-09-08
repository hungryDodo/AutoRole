"""Causal, train-only increment autoregression pilot for indoor spatial nodes.

The pilot deliberately keeps the forecasting surface small: forecasts receive only
the three values available at an origin, and multi-step forecasts recurse on their
own predicted increments.  It is an exploratory diagnostic, not a significance
test or a deployment model.
"""

from __future__ import annotations

import json

import numpy as np


_MAX_RETAINED_ERROR_BYTES = 64 * 1024 * 1024


def _finite_matrix(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 12 or array.shape[1] < 1 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be a finite [time, node] array with at least 12 rows")
    return array


def _roots(coefficients: np.ndarray) -> dict:
    """Return companion-root diagnostics without altering fitted coefficients."""
    coefficients = np.asarray(coefficients, dtype=np.float64)
    if coefficients.shape != (2,) or not np.isfinite(coefficients).all():
        raise ValueError("AR2 coefficients must be two finite values")
    roots = np.linalg.eigvals(np.array([[coefficients[0], coefficients[1]], [1.0, 0.0]]))
    radii = np.abs(roots)
    return {"real": roots.real.tolist(), "imag": roots.imag.tolist(), "radius": radii.tolist(),
            "spectral_radius": float(radii.max()), "stable": bool(np.all(radii < 1.0))}


def _fit_zero_intercept(target: np.ndarray, features: np.ndarray) -> tuple[np.ndarray, int]:
    try:
        coefficients, _, rank, _ = np.linalg.lstsq(features, target, rcond=None)
    except np.linalg.LinAlgError as exc:
        raise ValueError("increment least-squares fit failed") from exc
    if not np.isfinite(coefficients).all():
        raise ValueError("increment least-squares fit was non-finite")
    return np.asarray(coefficients, dtype=np.float64), int(rank)


def fit_increment_ar_models(train: np.ndarray) -> dict:
    """Fit pooled AR1/AR2 and node-wise AR2 on the identical ``d[2:]`` support.

    The returned coefficients are raw increment-unit coefficients; no normalizing,
    regularizing, or stability clipping is performed.
    """
    values = _finite_matrix(train, "train")
    increments = np.diff(values, axis=0)
    target = increments[2:]
    lag1, lag2 = increments[1:-1], increments[:-2]
    # Flattening time/node pairs pools one scalar coefficient pair across nodes.
    pooled_target = target.reshape(-1)
    ar1, ar1_rank = _fit_zero_intercept(pooled_target, lag1.reshape(-1, 1))
    ar2, ar2_rank = _fit_zero_intercept(pooled_target, np.column_stack((lag1.reshape(-1), lag2.reshape(-1))))
    node_coefficients = np.empty((values.shape[1], 2), dtype=np.float64)
    node_ranks = []
    for node in range(values.shape[1]):
        node_coefficients[node], rank = _fit_zero_intercept(target[:, node], np.column_stack((lag1[:, node], lag2[:, node])))
        node_ranks.append(rank)
    shared_ar1 = np.array([ar1[0], 0.0])
    return {
        "support": {"increment_target": "d[2:]", "features": ["d[1:-1]", "d[:-2]"],
                    "rows_per_node": int(len(target),), "pooled_rows": int(target.size)},
        "rw": {"coefficients": [0.0, 0.0], "rank": 0, "fitted": False,
               "root_diagnostics": _roots(np.zeros(2))},
        "shared_ar1": {"coefficients": shared_ar1.tolist(), "rank": ar1_rank, "fitted": True,
                       "root_diagnostics": _roots(shared_ar1)},
        "shared_ar2": {"coefficients": ar2.tolist(), "rank": ar2_rank, "fitted": True,
                       "root_diagnostics": _roots(ar2)},
        "node_ar2": {"coefficients": node_coefficients.tolist(), "rank": node_ranks, "fitted": True,
                     "root_diagnostics": [_roots(row) for row in node_coefficients]},
    }


def forecast_from_last3(last3_values: np.ndarray, coefficients: np.ndarray, horizon: int) -> np.ndarray:
    """Forecast values using only origin-local ``[x[t-2], x[t-1], x[t]]`` history.

    ``coefficients`` may be one shared AR2 pair or one pair per node.  Future
    observations are intentionally not accepted by this API.
    """
    history = np.asarray(last3_values, dtype=np.float64)
    if history.ndim != 2 or history.shape[0] != 3 or history.shape[1] < 1 or not np.isfinite(history).all():
        raise ValueError("last3_values must be a finite [3, node] array")
    if isinstance(horizon, (bool, np.bool_)) or not isinstance(horizon, (int, np.integer)) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    coeff = np.asarray(coefficients, dtype=np.float64)
    if coeff.shape == (2,):
        coeff = np.broadcast_to(coeff, (history.shape[1], 2))
    if coeff.shape != (history.shape[1], 2) or not np.isfinite(coeff).all():
        raise ValueError("coefficients must be one finite pair or one pair per node")
    previous_increment = history[2] - history[1]
    older_increment = history[1] - history[0]
    predicted_value = history[2].copy()
    output = np.empty((horizon, history.shape[1]), dtype=np.float64)
    with np.errstate(over="raise", invalid="raise"):
        try:
            for step in range(horizon):
                next_increment = coeff[:, 0] * previous_increment + coeff[:, 1] * older_increment
                predicted_value = predicted_value + next_increment
                output[step] = predicted_value
                older_increment, previous_increment = previous_increment, next_increment
        except FloatingPointError as exc:
            raise ValueError("recursive forecast overflowed") from exc
    if not np.isfinite(output).all():
        raise ValueError("recursive forecast was non-finite")
    return output


def _per_day(errors: np.ndarray, origins: np.ndarray, horizons: tuple[int, ...], day_steps: int) -> dict:
    """Sum all scored targets by their target day, retaining a partial tail day."""
    target_days = np.asarray([[int(origin + horizon) // day_steps for horizon in horizons] for origin in origins])
    day_count = int(target_days.max()) + 1
    sums = np.zeros((day_count, len(horizons), errors.shape[1]), dtype=np.float64)
    counts = np.zeros((day_count, len(horizons)), dtype=np.int64)
    for origin_index in range(len(origins)):
        for horizon_index, day in enumerate(target_days[origin_index]):
            sums[day, horizon_index] += errors[origin_index, :, horizon_index]
            counts[day, horizon_index] += 1
    return {"target_day_indices": list(range(day_count)), "squared_error_sums": sums.tolist(),
            "origin_counts": counts.tolist(), "includes_terminal_tail": True}


def _model_coefficients(fits: dict) -> dict[str, np.ndarray]:
    return {"rw": np.asarray(fits["rw"]["coefficients"], dtype=np.float64),
            "shared_ar1": np.asarray(fits["shared_ar1"]["coefficients"], dtype=np.float64),
            "shared_ar2": np.asarray(fits["shared_ar2"]["coefficients"], dtype=np.float64),
            "node_ar2": np.asarray(fits["node_ar2"]["coefficients"], dtype=np.float64)}


def run_shared_temporal_pilot(
    train: np.ndarray,
    evaluation: np.ndarray,
    horizons: tuple[int, ...] = (1, 2, 3, 4, 6, 8),
    primary_horizons: tuple[int, ...] = (2, 3, 4, 6),
    day_steps: int = 288,
) -> dict:
    """Evaluate causal recursive increment forecasts on an untouched evaluation view."""
    train_values = _finite_matrix(train, "train")
    evaluation_values = _finite_matrix(evaluation, "evaluation")
    if train_values.shape[1] != evaluation_values.shape[1]:
        raise ValueError("train and evaluation must have the same node count")
    if isinstance(day_steps, (bool, np.bool_)) or not isinstance(day_steps, (int, np.integer)) or day_steps < 1:
        raise ValueError("day_steps must be a positive integer")
    if (not isinstance(horizons, (tuple, list)) or not horizons
            or any(isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or h < 1 for h in horizons)
            or len(set(horizons)) != len(horizons)):
        raise ValueError("horizons must be unique positive integers")
    horizons = tuple(int(h) for h in horizons)
    if (not isinstance(primary_horizons, (tuple, list)) or not primary_horizons
            or any(isinstance(h, (bool, np.bool_)) or not isinstance(h, (int, np.integer)) or h not in horizons
                   for h in primary_horizons)
            or len(set(primary_horizons)) != len(primary_horizons)):
        raise ValueError("primary_horizons must be a nonempty subset of horizons")
    primary_horizons = tuple(int(h) for h in primary_horizons)
    maximum_horizon = max(horizons)
    origins = np.arange(2, len(evaluation_values) - maximum_horizon, dtype=np.int64)
    if not len(origins):
        raise ValueError("evaluation has no legal common forecast origins")
    retained_error_bytes = len(origins) * train_values.shape[1] * len(horizons) * 4 * np.dtype(np.float64).itemsize
    if retained_error_bytes > _MAX_RETAINED_ERROR_BYTES:
        raise ValueError("retained raw squared errors exceed the pilot memory limit")
    scale = float(np.std(train_values))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("train scalar scale must be finite and nonzero")
    fits = fit_increment_ar_models(train_values)
    all_errors: dict[str, np.ndarray] = {}
    for name, coefficients in _model_coefficients(fits).items():
        errors = np.empty((len(origins), train_values.shape[1], len(horizons)), dtype=np.float64)
        for position, origin in enumerate(origins):
            forecast = forecast_from_last3(evaluation_values[origin - 2:origin + 1], coefficients, maximum_horizon)
            for horizon_index, horizon in enumerate(horizons):
                errors[position, :, horizon_index] = np.square(forecast[horizon - 1] - evaluation_values[origin + horizon])
        if not np.isfinite(errors).all():
            raise ValueError("squared forecast errors were non-finite")
        all_errors[name] = errors
    primary_indices = np.asarray([horizons.index(h) for h in primary_horizons], dtype=int)
    models = {}
    for name, errors in all_errors.items():
        physical_node_horizon = errors.mean(axis=0)
        normalized_node_horizon = physical_node_horizon / (scale * scale)
        models[name] = {
            "squared_errors": errors.tolist(),
            "physical_per_node_horizon_mean_mse": physical_node_horizon.tolist(),
            "normalized_per_node_horizon_mean_mse": normalized_node_horizon.tolist(),
            "physical_primary_average_horizons_mse": float(physical_node_horizon[:, primary_indices].mean()),
            "normalized_primary_average_horizons_mse": float(normalized_node_horizon[:, primary_indices].mean()),
            "per_day": _per_day(errors, origins, horizons, int(day_steps)),
        }
    comparisons = {}
    candidate = models["shared_ar2"]
    for baseline in ("rw", "shared_ar1", "node_ar2"):
        comparisons[f"shared_ar2_vs_{baseline}"] = {
            "physical_primary_mse_difference_candidate_minus_baseline": (
                candidate["physical_primary_average_horizons_mse"] - models[baseline]["physical_primary_average_horizons_mse"]),
            "normalized_primary_mse_difference_candidate_minus_baseline": (
                candidate["normalized_primary_average_horizons_mse"] - models[baseline]["normalized_primary_average_horizons_mse"]),
            "candidate_below_baseline": bool(candidate["physical_primary_average_horizons_mse"] < models[baseline]["physical_primary_average_horizons_mse"]),
        }
    candidate_stable = bool(fits["shared_ar2"]["root_diagnostics"]["stable"])
    result = {
        "origin_indices": origins.tolist(), "horizons": list(horizons),
        "primary_horizons": list(primary_horizons), "day_steps": int(day_steps),
        "scalar_train_standard_deviation": scale, "normalization": "physical_squared_error / train_scalar_std_squared",
        "fits": fits, "models": models, "comparisons": comparisons,
        "decision_candidate": bool(candidate_stable and comparisons["shared_ar2_vs_rw"]["candidate_below_baseline"]
                                   and comparisons["shared_ar2_vs_shared_ar1"]["candidate_below_baseline"]),
        "decision_rule": "shared_ar2_stable_and_primary_physical_mse_below_rw_and_shared_ar1",
        "claims": {"exploratory_already_opened_training": True, "p_values_computed": False,
                   "test_claim": False, "evaluation_used_for_fitting": False, "recursive_forecasts": True},
    }
    # Catch accidental NaN serialization at the evidence boundary.
    json.dumps(result, allow_nan=False)
    return result


__all__ = ("fit_increment_ar_models", "forecast_from_last3", "run_shared_temporal_pilot")
