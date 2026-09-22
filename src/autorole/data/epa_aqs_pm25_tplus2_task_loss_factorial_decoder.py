"""Bounded-memory masked decoder for the EPA task-loss factorial."""

from __future__ import annotations

from itertools import combinations
from math import comb
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_event_profile import LabelData
from autorole.data.epa_aqs_pm25_task_loss_ridge import (
    RidgeStats, _empty_stats, _update_stats, _combine_stats, _fit_stats,
    weighted_ridge, predict, model_fingerprint,
)

ALPHAS = (0.1, 1.0, 10.0, 100.0, 1000.0)
BLOCK_HOURS = 48


def lease_templates(
    nodes: int,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
) -> dict[str, np.ndarray]:
    """Collapse uniform previous/current pairs into exact overlap multiplicities."""
    sentinels = tuple(int(value) for value in sentinels)
    pairs = tuple(tuple(int(node) for node in pair) for pair in pairs)
    responders = nodes - len(sentinels)
    expected = set(combinations((node for node in range(nodes) if node not in sentinels), 2))
    if (
        len(sentinels) != 2 or len(set(sentinels)) != 2
        or any(node < 0 or node >= nodes for node in sentinels)
        or responders < 2 or len(pairs) != comb(responders, 2)
        or set(pairs) != expected
    ):
        raise ValueError("decoder pair roster is incomplete")
    attempts: list[np.ndarray] = []
    legal: list[np.ndarray] = []
    weights: list[float] = []
    positions: list[int] = []
    pair_indices: list[int] = []
    pair_count = len(pairs)
    for pair_index, pair in enumerate(pairs):
        attempted = np.zeros(nodes, dtype=np.bool_)
        attempted[list(sentinels + pair)] = True
        attempts.append(attempted)
        legal.append(attempted.copy())
        weights.append(0.5 / pair_count)
        positions.append(2)
        pair_indices.append(pair_index)
        cases = (
            ((), comb(max(responders - 2, 0), 2)),
            ((pair[0],), max(responders - 2, 0)),
            ((pair[1],), max(responders - 2, 0)),
            (pair, 1),
        )
        for overlap, multiplicity in cases:
            if multiplicity == 0:
                continue
            available = np.zeros(nodes, dtype=np.bool_)
            available[list(sentinels + tuple(overlap))] = True
            attempts.append(attempted.copy())
            legal.append(available)
            weights.append(0.5 * multiplicity / (pair_count * pair_count))
            positions.append(1)
            pair_indices.append(pair_index)
    result = {
        "attempt": np.asarray(attempts, dtype=np.bool_),
        "legal": np.asarray(legal, dtype=np.bool_),
        "weight": np.asarray(weights, dtype=np.float64),
        "position": np.asarray(positions, dtype=np.int8),
        "pair_index": np.asarray(pair_indices, dtype=np.int16),
    }
    if not np.isclose(float(result["weight"].sum()), 1.0):
        raise RuntimeError("lease template weights do not sum to one per hour")
    return result


def _calendar_features(
    months: np.ndarray, weekdays: np.ndarray, hours: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        (
            np.eye(12, dtype=np.float64)[months - 1],
            np.eye(7, dtype=np.float64)[weekdays],
            np.eye(24, dtype=np.float64)[hours],
        )
    )


def _template_block(
    label: LabelData,
    scored_hours: np.ndarray,
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
    templates: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    attempted = np.asarray(templates["attempt"], dtype=np.bool_)
    legal_template = np.asarray(templates["legal"], dtype=np.bool_)
    valid = (
        np.asarray(label.node_valid)[scored_hours, None, :]
        & legal_template[None, :, :]
    )
    values = np.where(
        valid,
        np.asarray(label.severity)[scored_hours, None, :],
        0.0,
    )
    repeats = attempted.shape[0]
    calendar = np.repeat(
        _calendar_features(
            months[scored_hours], weekdays[scored_hours], clock_hours[scored_hours]
        ),
        repeats,
        axis=0,
    )
    x = np.column_stack(
        (
            values.reshape(-1, values.shape[-1]),
            valid.reshape(-1, valid.shape[-1]).astype(np.float64),
            np.broadcast_to(attempted, (len(scored_hours), *attempted.shape)).reshape(
                -1, attempted.shape[-1]
            ).astype(np.float64),
            calendar,
        )
    )
    y = np.repeat(
        np.asarray(label.field_event, dtype=np.float64)[scored_hours], repeats
    )
    weights = np.tile(np.asarray(templates["weight"]), len(scored_hours))
    row_months = np.repeat(months[scored_hours], repeats)
    return x, y, weights, row_months


def _iter_blocks(
    label: LabelData,
    scored_hours: np.ndarray,
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
    templates: Mapping[str, np.ndarray],
    block_hours: int = BLOCK_HOURS,
):
    for start in range(0, len(scored_hours), block_hours):
        block = scored_hours[start : start + block_hours]
        yield _template_block(
            label, block, months, weekdays, clock_hours, templates
        )


def _fold_stats(
    label: LabelData,
    scored_hours: np.ndarray,
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
    templates: Mapping[str, np.ndarray],
    folds: Sequence[Sequence[int]],
) -> tuple[RidgeStats, ...]:
    features = 3 * label.severity.shape[1] + 43
    result = tuple(_empty_stats(features) for _ in folds)
    flat_months = [int(month) for fold in folds for month in fold]
    if len(flat_months) != len(set(flat_months)) or not np.isin(months[scored_hours], flat_months).all():
        raise ValueError("decoder month folds overlap or leave rows uncovered")
    for x, y, weights, row_months in _iter_blocks(
        label, scored_hours, months, weekdays, clock_hours, templates
    ):
        for fold_index in range(len(folds)):
            take = np.isin(row_months, folds[fold_index])
            if take.any():
                _update_stats(result[fold_index], x[take], y[take], weights[take])
    if any(row.weight <= 0 for row in result):
        raise ValueError("one or more decoder folds have no weighted rows")
    return result


def _hours_for_folds(
    scored_hours: np.ndarray,
    months: np.ndarray,
    folds: Sequence[Sequence[int]],
    selected: Sequence[int],
) -> np.ndarray:
    accepted = {month for index in selected for month in folds[index]}
    return scored_hours[np.isin(months[scored_hours], tuple(sorted(accepted)))]


def _loss_for_models(
    models: Sequence[Mapping[str, np.ndarray]],
    label: LabelData,
    scored_hours: np.ndarray,
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
    templates: Mapping[str, np.ndarray],
) -> tuple[np.ndarray, float]:
    numerators = np.zeros(len(models), dtype=np.float64)
    denominator = 0.0
    coefficients = np.column_stack([model["weights"] / model["scale"] for model in models])
    intercepts = np.asarray([
        model["intercept"] - model["mean"] @ (model["weights"] / model["scale"])
        for model in models
    ])
    for x, y, weights, _ in _iter_blocks(
        label, scored_hours, months, weekdays, clock_hours, templates
    ):
        denominator += float(weights.sum())
        prediction = np.clip(x @ coefficients + intercepts, 0.0, 1.0)
        if not np.isfinite(prediction).all():
            raise ValueError("nonfinite decoder validation predictions")
        numerators += weights @ ((prediction - y[:, None]) ** 2)
    if denominator <= 0:
        raise ValueError("decoder validation fold has no rows")
    return numerators, denominator


def select_event_threshold(
    predictions: np.ndarray, truth: np.ndarray, weights: np.ndarray,
) -> dict[str, object]:
    """Select the maximum weighted-F1 threshold with a higher-threshold tie break."""
    predictions = np.asarray(predictions, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.bool_)
    weights = np.asarray(weights, dtype=np.float64)
    if (
        predictions.ndim != 1 or not len(predictions)
        or predictions.shape != truth.shape
        or truth.shape != weights.shape
        or not np.all(np.isfinite(predictions))
        or not np.all(np.isfinite(weights))
        or np.any(weights < 0)
        or weights.sum() <= 0
        or np.any((predictions < 0) | (predictions > 1))
    ):
        raise ValueError("invalid threshold-selection rows")
    order = np.argsort(-predictions, kind="stable")
    p = predictions[order]
    y = truth[order]
    w = weights[order]
    true_weight = np.cumsum(w * y)
    false_weight = np.cumsum(w * ~y)
    total_true = float(true_weight[-1]) if len(true_weight) else 0.0
    boundaries = np.flatnonzero(np.r_[p[1:] != p[:-1], True])
    tp = true_weight[boundaries]
    fp = false_weight[boundaries]
    scores = 2 * tp / np.maximum(tp + fp + total_true, np.finfo(float).tiny)
    thresholds = p[boundaries]
    for threshold in (0.0, 1.0):
        emitted = predictions >= threshold
        tp = float(weights[emitted & truth].sum())
        fp = float(weights[emitted & ~truth].sum())
        fn = float(weights[~emitted & truth].sum())
        scores = np.r_[scores, 2 * tp / max(2 * tp + fp + fn, np.finfo(float).tiny)]
        thresholds = np.r_[thresholds, threshold]
    best_f1 = float(scores.max())
    tied = np.unique(thresholds[scores == best_f1]).tolist()
    return {
        "threshold": float(tied[-1]),
        "weighted_event_F1": float(best_f1),
        "max_f1_thresholds": tied,
    }


def fit_nested_decoder(
    label: LabelData,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
    scored_hours: np.ndarray,
    folds: Sequence[Sequence[int]],
) -> dict[str, object]:
    """Fit nested month-fold models without retaining the hour×pair design."""
    scored_hours = np.asarray(scored_hours, dtype=np.int64)
    if len(folds) < 3 or not len(scored_hours):
        raise ValueError("nested decoder needs at least three nonempty folds")
    templates = lease_templates(label.severity.shape[1], sentinels, pairs)
    statistics = _fold_stats(
        label, scored_hours, months, weekdays, clock_hours, templates, folds
    )
    all_folds = tuple(range(len(folds)))
    cache: dict[tuple[tuple[int, ...], float], dict[str, np.ndarray]] = {}

    def fitted(selected: Sequence[int], alpha: float) -> dict[str, np.ndarray]:
        key = (tuple(sorted(selected)), float(alpha))
        if key not in cache:
            cache[key] = _fit_stats(
                _combine_stats(statistics[index] for index in key[0]), alpha
            )
        return cache[key]

    # Stream each held fold once for all alphas and outer complements. This
    # avoids reconstructing the same rows for every nested tuning candidate.
    loss_cache = {}
    universes = (all_folds,) + tuple(
        tuple(index for index in all_folds if index != held) for held in all_folds
    )
    for held in all_folds:
        training_sets = sorted({
            tuple(index for index in universe if index != held)
            for universe in universes if held in universe
        })
        keys = [(training, alpha) for training in training_sets for alpha in ALPHAS]
        values, mass = _loss_for_models(
            [fitted(training, alpha) for training, alpha in keys], label,
            _hours_for_folds(scored_hours, months, folds, (held,)),
            months, weekdays, clock_hours, templates,
        )
        for key, value in zip(keys, values):
            loss_cache[(held, *key)] = (float(value), mass)

    def cross_validated_loss(universe: Sequence[int], alpha: float) -> float:
        numerator = 0.0
        denominator = 0.0
        for held in universe:
            training = tuple(index for index in universe if index != held)
            value, mass = loss_cache[(held, training, alpha)]
            numerator += value
            denominator += mass
        return numerator / denominator

    global_losses = {
        alpha: cross_validated_loss(all_folds, alpha) for alpha in ALPHAS
    }
    selected_alpha = min(ALPHAS, key=lambda value: (global_losses[value], value))
    outer_models: list[dict[str, object]] = []
    for held in all_folds:
        universe = tuple(index for index in all_folds if index != held)
        losses = {
            alpha: cross_validated_loss(universe, alpha) for alpha in ALPHAS
        }
        alpha = min(ALPHAS, key=lambda value: (losses[value], value))
        model = fitted(universe, alpha)
        outer_models.append(
            {
                "held_months": tuple(int(value) for value in folds[held]),
                "training_months": tuple(
                    int(value) for index in universe for value in folds[index]
                ),
                "alpha": float(alpha),
                "alpha_validation_brier": {
                    str(key): float(value) for key, value in losses.items()
                },
                "model": model,
                "fingerprint": model_fingerprint(model, alpha),
            }
        )
    oof_predictions: list[np.ndarray] = []
    oof_truth: list[np.ndarray] = []
    oof_weights: list[np.ndarray] = []
    for held in all_folds:
        training = tuple(index for index in all_folds if index != held)
        model = fitted(training, selected_alpha)
        held_hours = _hours_for_folds(scored_hours, months, folds, (held,))
        for x, y, weights, _ in _iter_blocks(
            label, held_hours, months, weekdays, clock_hours, templates
        ):
            oof_predictions.append(predict(model, x))
            oof_truth.append(y)
            oof_weights.append(weights)
    threshold = select_event_threshold(
        np.concatenate(oof_predictions),
        np.concatenate(oof_truth).astype(np.bool_),
        np.concatenate(oof_weights),
    )
    final_model = fitted(all_folds, selected_alpha)
    return {
        "model": final_model,
        "alpha": float(selected_alpha),
        "threshold": float(threshold["threshold"]),
        "threshold_report": threshold,
        "alpha_validation_brier": {
            str(key): float(value) for key, value in global_losses.items()
        },
        "outer_models": outer_models,
        "folds": [list(map(int, fold)) for fold in folds],
        "scored_hours": int(len(scored_hours)),
        "weighted_rows": float(len(scored_hours)),
        "fingerprint": model_fingerprint(
            final_model, selected_alpha, threshold["threshold"]
        ),
    }


def _pair_second_block(
    label: LabelData,
    scored_hours: np.ndarray,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
) -> np.ndarray:
    nodes = label.severity.shape[1]
    attempts = np.zeros((len(pairs), nodes), dtype=np.bool_)
    for index, pair in enumerate(pairs):
        attempts[index, list(tuple(sentinels) + tuple(pair))] = True
    templates = {
        "attempt": attempts,
        "legal": attempts,
        "weight": np.full(len(pairs), 1.0 / len(pairs)),
    }
    return _template_block(
        label, scored_hours, months, weekdays, clock_hours, templates
    )[0]


def pair_probabilities(
    model: Mapping[str, np.ndarray],
    label: LabelData,
    decision_hours: np.ndarray,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
) -> np.ndarray:
    decision_hours = np.asarray(decision_hours, dtype=np.int64)
    result = np.empty((len(decision_hours), len(pairs)), dtype=np.float64)
    for start in range(0, len(decision_hours), BLOCK_HOURS):
        decisions = decision_hours[start : start + BLOCK_HOURS]
        x = _pair_second_block(
            label, decisions + 2, sentinels, pairs, months, weekdays, clock_hours
        )
        result[start : start + len(decisions)] = predict(model, x).reshape(
            len(decisions), len(pairs)
        )
    return result


def nested_loss_targets(
    decoder: Mapping[str, object],
    label: LabelData,
    decision_hours: np.ndarray,
    sentinels: Sequence[int],
    pairs: Sequence[tuple[int, int]],
    static_pair: tuple[int, int],
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
) -> np.ndarray:
    """Return OOF static-loss minus pair-loss targets for declared decisions."""
    decision_hours = np.asarray(decision_hours, dtype=np.int64)
    result = np.full((len(decision_hours), len(pairs)), np.nan, dtype=np.float64)
    target_months = months[decision_hours + 2]
    static_index = tuple(pairs).index(tuple(static_pair))
    truth = np.asarray(label.field_event, dtype=np.float64)[decision_hours + 2]
    for outer in decoder["outer_models"]:
        take = np.isin(target_months, outer["held_months"])
        if not take.any():
            continue
        probabilities = pair_probabilities(
            outer["model"], label, decision_hours[take], sentinels, pairs,
            months, weekdays, clock_hours,
        )
        base = (probabilities[:, static_index] - truth[take]) ** 2
        result[take] = base[:, None] - (probabilities - truth[take, None]) ** 2
    if not np.all(np.isfinite(result)):
        raise ValueError("nested decoder left task-loss targets incomplete")
    return result


def attempted_features(
    label: LabelData,
    attempted: np.ndarray,
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
) -> np.ndarray:
    """Build runtime decoder rows from exact consecutive-attempt legality."""
    attempted = np.asarray(attempted, dtype=np.bool_)
    if attempted.shape != label.node_valid.shape:
        raise ValueError("attempt mask shape differs from label")
    consecutive = np.zeros_like(attempted)
    consecutive[1:] = attempted[1:] & attempted[:-1]
    valid = consecutive & np.asarray(label.node_valid, dtype=np.bool_)
    values = np.where(valid, np.asarray(label.severity), 0.0)
    return np.column_stack(
        (
            values,
            valid.astype(np.float64),
            attempted.astype(np.float64),
            _calendar_features(months, weekdays, clock_hours),
        )
    )


def decode_attempted(
    decoder: Mapping[str, object],
    label: LabelData,
    attempted: np.ndarray,
    months: np.ndarray,
    weekdays: np.ndarray,
    clock_hours: np.ndarray,
) -> np.ndarray:
    return predict(
        decoder["model"],
        attempted_features(label, attempted, months, weekdays, clock_hours),
    )


__all__ = [
    "ALPHAS",
    "BLOCK_HOURS",
    "attempted_features",
    "decode_attempted",
    "fit_nested_decoder",
    "lease_templates",
    "model_fingerprint",
    "nested_loss_targets",
    "pair_probabilities",
    "predict",
    "select_event_threshold",
    "weighted_ridge",
]
