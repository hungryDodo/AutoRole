"""Pure window features and linear helpers for the OPPORTUNITY information gate.

This module deliberately owns no dataset or split I/O.  Callers must supply one
run at a time, already transformed with train-only normalization statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Hashable, Iterable, Mapping, Sequence

import numpy as np


NODE_COUNT = 5
CHANNEL_COUNT = 13
HISTORY_STEPS = 32
DROPOUT_STEPS = 64
SUMMARY_STAT_COUNT = 4
NODE_SUMMARY_DIM = CHANNEL_COUNT * SUMMARY_STAT_COUNT
FEATURE_DIM = NODE_SUMMARY_DIM + NODE_COUNT * NODE_SUMMARY_DIM + 2 * NODE_COUNT

TARGET_SUMMARY_SLICE = slice(0, NODE_SUMMARY_DIM)
REPORTER_SUMMARIES_SLICE = slice(
    TARGET_SUMMARY_SLICE.stop,
    TARGET_SUMMARY_SLICE.stop + NODE_COUNT * NODE_SUMMARY_DIM,
)
SELECTED_MASK_SLICE = slice(
    REPORTER_SUMMARIES_SLICE.stop,
    REPORTER_SUMMARIES_SLICE.stop + NODE_COUNT,
)
TARGET_ONE_HOT_SLICE = slice(SELECTED_MASK_SLICE.stop, FEATURE_DIM)

ML_BOTH_ARMS_CLASS_CODES = (
    0,
    404_505,
    404_508,
    404_511,
    404_516,
    404_517,
    404_519,
    404_520,
    405_506,
    406_505,
    406_508,
    406_511,
    406_516,
    406_517,
    406_519,
    406_520,
    407_521,
    408_512,
)


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def window_starts_for_run(step_count: int) -> tuple[int, ...]:
    """Return fixed non-overlapping 32-history + 64-dropout starts for one run."""

    steps = _integer(step_count, "step_count")
    if steps < 0:
        raise ValueError("step_count must be non-negative")
    return tuple(range(HISTORY_STEPS, steps - DROPOUT_STEPS + 1, DROPOUT_STEPS))


def _labels(values: np.ndarray | Sequence[int]) -> np.ndarray:
    labels = np.asarray(values)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be a one-dimensional integer array")
    return labels.astype(np.int64, copy=False)


def majority_window_labels(
    labels: np.ndarray | Sequence[int], starts: Iterable[int]
) -> np.ndarray:
    """Return the majority label in every contract window; lower code breaks ties."""

    values = _labels(labels)
    canonical = window_starts_for_run(len(values))
    requested = tuple(_integer(start, "window start") for start in starts)
    if requested != canonical:
        raise ValueError("window starts must be the complete run-safe contract schedule")
    result = []
    for start in canonical:
        unique, counts = np.unique(values[start : start + DROPOUT_STEPS], return_counts=True)
        maximum = int(counts.max())
        result.append(int(unique[counts == maximum].min()))
    return np.asarray(result, dtype=np.int64)


def _segment_arrays(values: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(values, dtype=np.float64)
    observed = np.asarray(mask)
    if x.ndim != 2 or x.shape[1] != CHANNEL_COUNT or observed.shape != x.shape or not len(x):
        raise ValueError("segment values and mask must have shape [steps, 13]")
    if not np.all(np.isfinite(observed)) or np.any((observed != 0) & (observed != 1)):
        raise ValueError("segment mask must contain finite binary values")
    available = observed.astype(bool)
    if not np.all(np.isfinite(x[available])):
        raise ValueError("observed segment values must be finite")
    return x, available


def summarize_segment(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Summarize each channel as mean/std/last-observed/observed-fraction."""

    x, available = _segment_arrays(values, mask)
    summary = np.zeros((CHANNEL_COUNT, SUMMARY_STAT_COUNT), dtype=np.float64)
    for channel in range(CHANNEL_COUNT):
        indices = np.flatnonzero(available[:, channel])
        summary[channel, 3] = len(indices) / len(x)
        if len(indices):
            observed = x[indices, channel]
            summary[channel, 0] = float(observed.mean())
            summary[channel, 1] = float(observed.std(ddof=0))
            summary[channel, 2] = float(observed[-1])
    return summary.reshape(-1)


def reporter_pairs(target: int) -> tuple[tuple[int, int], ...]:
    node = _integer(target, "target")
    if not 0 <= node < NODE_COUNT:
        raise ValueError("target is outside the five-node contract")
    return tuple(combinations((value for value in range(NODE_COUNT) if value != node), 2))


def _trace_arrays(
    values: np.ndarray, mask: np.ndarray, start: int
) -> tuple[np.ndarray, np.ndarray, int]:
    x = np.asarray(values, dtype=np.float64)
    observed = np.asarray(mask)
    point = _integer(start, "start")
    if (
        x.ndim != 3
        or x.shape[1:] != (NODE_COUNT, CHANNEL_COUNT)
        or observed.shape != x.shape
        or point < HISTORY_STEPS
        or point + DROPOUT_STEPS > len(x)
    ):
        raise ValueError("run trace or 32+64 window bounds are invalid")
    if not np.all(np.isfinite(observed)) or np.any((observed != 0) & (observed != 1)):
        raise ValueError("run mask must contain finite binary values")
    available = observed.astype(bool)
    if not np.all(np.isfinite(x[available])):
        raise ValueError("observed run values must be finite")
    return x, available, point


def build_window_feature(
    values: np.ndarray,
    mask: np.ndarray,
    *,
    start: int,
    target: int,
    pair: tuple[int, ...] = (),
) -> np.ndarray:
    """Build one local or exact-K2 feature without reading target-current data."""

    x, available, point = _trace_arrays(values, mask, start)
    target_node = _integer(target, "target")
    allowed_pairs = reporter_pairs(target_node)
    selected_pair = tuple(_integer(node, "reporter") for node in pair)
    if selected_pair and selected_pair not in allowed_pairs:
        raise ValueError("routed arm must be a sorted exact-K2 non-target pair")

    target_summary = summarize_segment(
        x[point - HISTORY_STEPS : point, target_node],
        available[point - HISTORY_STEPS : point, target_node],
    )
    reporters = np.zeros((NODE_COUNT, NODE_SUMMARY_DIM), dtype=np.float64)
    selected = np.zeros(NODE_COUNT, dtype=np.float64)
    for node in selected_pair:
        reporters[node] = summarize_segment(
            x[point : point + DROPOUT_STEPS, node],
            available[point : point + DROPOUT_STEPS, node],
        )
        selected[node] = 1.0
    target_one_hot = np.zeros(NODE_COUNT, dtype=np.float64)
    target_one_hot[target_node] = 1.0
    feature = np.concatenate(
        (target_summary, reporters.reshape(-1), selected, target_one_hot)
    )
    if feature.shape != (FEATURE_DIM,):
        raise AssertionError("OPPORTUNITY window feature dimension drifted")
    return feature


def build_window_arm_features(
    values: np.ndarray, mask: np.ndarray, *, start: int, target: int
) -> tuple[tuple[tuple[int, ...], np.ndarray], ...]:
    """Return local plus all six exact-K2 arms in deterministic order."""

    arms = ((), *reporter_pairs(target))
    return tuple(
        (pair, build_window_feature(values, mask, start=start, target=target, pair=pair))
        for pair in arms
    )


def build_all_target_window_arm_features(
    values: np.ndarray, mask: np.ndarray, *, start: int
) -> tuple[tuple[int, tuple[tuple[tuple[int, ...], np.ndarray], ...]], ...]:
    """Return the same local-plus-six family for each of the five targets."""

    return tuple(
        (
            target,
            build_window_arm_features(values, mask, start=start, target=target),
        )
        for target in range(NODE_COUNT)
    )


def _class_codes(values: Sequence[int]) -> tuple[int, ...]:
    codes = tuple(_integer(value, "class code") for value in values)
    if not codes or len(set(codes)) != len(codes):
        raise ValueError("class codes must be non-empty and unique")
    return codes


def _class_indices(labels: np.ndarray, classes: tuple[int, ...]) -> np.ndarray:
    lookup = {label: index for index, label in enumerate(classes)}
    try:
        return np.asarray([lookup[int(label)] for label in labels], dtype=np.int64)
    except KeyError as error:
        raise ValueError(f"label {error.args[0]} is outside the frozen class support") from error


def class_weights_from_labels(
    labels: np.ndarray | Sequence[int], class_codes: Sequence[int]
) -> dict[int, float]:
    """Return train-only inverse-frequency weights with equal total class mass."""

    values = _labels(labels)
    classes = _class_codes(class_codes)
    indices = _class_indices(values, classes)
    counts = np.bincount(indices, minlength=len(classes))
    if np.any(counts == 0):
        raise ValueError("every frozen class must occur in the training labels")
    return {
        code: float(len(values) / (len(classes) * counts[index]))
        for index, code in enumerate(classes)
    }


@dataclass(frozen=True)
class RidgeSufficientStatistics:
    gram: np.ndarray
    cross: np.ndarray
    row_count: int
    weight_sum: float
    feature_dim: int
    class_codes: tuple[int, ...]

    @classmethod
    def merge(cls, *parts: "RidgeSufficientStatistics") -> "RidgeSufficientStatistics":
        if not parts:
            raise ValueError("at least one sufficient-statistics part is required")
        first = parts[0]
        if any(
            part.feature_dim != first.feature_dim
            or part.class_codes != first.class_codes
            or part.gram.shape != first.gram.shape
            or part.cross.shape != first.cross.shape
            for part in parts[1:]
        ):
            raise ValueError("ridge sufficient-statistics parts are incompatible")
        return cls(
            gram=np.sum([part.gram for part in parts], axis=0),
            cross=np.sum([part.cross for part in parts], axis=0),
            row_count=sum(part.row_count for part in parts),
            weight_sum=sum(part.weight_sum for part in parts),
            feature_dim=first.feature_dim,
            class_codes=first.class_codes,
        )


def weighted_ridge_sufficient_statistics(
    design: np.ndarray,
    labels: np.ndarray | Sequence[int],
    class_codes: Sequence[int],
    sample_weights: np.ndarray | Sequence[float],
) -> RidgeSufficientStatistics:
    """Accumulate deterministic weighted normal-equation statistics."""

    x = np.asarray(design, dtype=np.float64)
    y = _labels(labels)
    classes = _class_codes(class_codes)
    weights = np.asarray(sample_weights, dtype=np.float64)
    if (
        x.ndim != 2
        or not len(x)
        or len(x) != len(y)
        or weights.shape != (len(x),)
        or not np.all(np.isfinite(x))
        or not np.all(np.isfinite(weights))
        or np.any(weights <= 0)
    ):
        raise ValueError("weighted ridge rows or weights are invalid")
    indices = _class_indices(y, classes)
    targets = np.eye(len(classes), dtype=np.float64)[indices]
    augmented = np.concatenate((np.ones((len(x), 1)), x), axis=1)
    weighted = weights[:, None] * augmented
    return RidgeSufficientStatistics(
        gram=augmented.T @ weighted,
        cross=augmented.T @ (weights[:, None] * targets),
        row_count=len(x),
        weight_sum=float(weights.sum()),
        feature_dim=x.shape[1],
        class_codes=classes,
    )


@dataclass(frozen=True)
class WeightedRidgeModel:
    weights: np.ndarray
    feature_dim: int
    class_codes: tuple[int, ...]

    def predict(self, design: np.ndarray) -> np.ndarray:
        x = np.asarray(design, dtype=np.float64)
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.feature_dim or not np.all(np.isfinite(x)):
            raise ValueError("ridge prediction design is invalid")
        augmented = np.concatenate((np.ones((len(x), 1)), x), axis=1)
        return augmented @ self.weights


def fit_weighted_ridge_from_sufficient(
    statistics: RidgeSufficientStatistics, ridge: float = 1e-3
) -> WeightedRidgeModel:
    penalty_value = float(ridge)
    if not np.isfinite(penalty_value) or penalty_value < 0:
        raise ValueError("ridge penalty must be finite and non-negative")
    penalty = np.eye(statistics.feature_dim + 1, dtype=np.float64) * penalty_value
    penalty[0, 0] = 0.0
    weights = np.linalg.solve(statistics.gram + penalty, statistics.cross)
    return WeightedRidgeModel(weights, statistics.feature_dim, statistics.class_codes)


def fit_weighted_ridge(
    design: np.ndarray,
    labels: np.ndarray | Sequence[int],
    class_codes: Sequence[int],
    ridge: float = 1e-3,
) -> WeightedRidgeModel:
    values = _labels(labels)
    classes = _class_codes(class_codes)
    class_weights = class_weights_from_labels(values, classes)
    sample_weights = np.asarray([class_weights[int(value)] for value in values])
    statistics = weighted_ridge_sufficient_statistics(
        design, values, classes, sample_weights
    )
    return fit_weighted_ridge_from_sufficient(statistics, ridge)


def _validated_class_weights(
    class_codes: tuple[int, ...], class_weights: Mapping[int, float]
) -> dict[int, float]:
    if set(class_weights) != set(class_codes):
        raise ValueError("class weights must exactly cover frozen class codes")
    result = {int(code): float(class_weights[code]) for code in class_codes}
    if any(not np.isfinite(value) or value <= 0 for value in result.values()):
        raise ValueError("class weights must be finite and positive")
    return result


def weighted_one_hot_mse(
    prediction: np.ndarray,
    labels: np.ndarray | Sequence[int],
    class_codes: Sequence[int],
    class_weights: Mapping[int, float],
) -> float:
    scores = np.asarray(prediction, dtype=np.float64)
    values = _labels(labels)
    classes = _class_codes(class_codes)
    weights_by_class = _validated_class_weights(classes, class_weights)
    if scores.shape != (len(values), len(classes)) or not len(values) or not np.all(
        np.isfinite(scores)
    ):
        raise ValueError("classification predictions are invalid")
    indices = _class_indices(values, classes)
    targets = np.eye(len(classes), dtype=np.float64)[indices]
    sample_weights = np.asarray([weights_by_class[int(value)] for value in values])
    row_loss = np.square(scores - targets).sum(axis=1) / len(classes)
    return float(np.sum(sample_weights * row_loss) / np.sum(sample_weights))


def group_macro_weighted_one_hot_mse(
    prediction: np.ndarray,
    labels: np.ndarray | Sequence[int],
    group_ids: Sequence[Hashable],
    class_codes: Sequence[int],
    class_weights: Mapping[int, float],
) -> tuple[float, dict[Hashable, float]]:
    values = _labels(labels)
    groups = list(group_ids)
    if len(groups) != len(values) or not groups:
        raise ValueError("group IDs must align with non-empty labels")
    positions: dict[Hashable, list[int]] = {}
    for index, raw_group in enumerate(groups):
        group = raw_group.item() if isinstance(raw_group, np.generic) else raw_group
        try:
            positions.setdefault(group, []).append(index)
        except TypeError as error:
            raise ValueError("group IDs must be hashable") from error
    scores = np.asarray(prediction, dtype=np.float64)
    losses = {
        group: weighted_one_hot_mse(
            scores[indices], values[indices], class_codes, class_weights
        )
        for group, indices in positions.items()
    }
    return float(np.mean(list(losses.values()))), losses


__all__ = [
    "CHANNEL_COUNT",
    "DROPOUT_STEPS",
    "FEATURE_DIM",
    "HISTORY_STEPS",
    "ML_BOTH_ARMS_CLASS_CODES",
    "NODE_COUNT",
    "NODE_SUMMARY_DIM",
    "REPORTER_SUMMARIES_SLICE",
    "RidgeSufficientStatistics",
    "SELECTED_MASK_SLICE",
    "TARGET_ONE_HOT_SLICE",
    "TARGET_SUMMARY_SLICE",
    "WeightedRidgeModel",
    "build_all_target_window_arm_features",
    "build_window_arm_features",
    "build_window_feature",
    "class_weights_from_labels",
    "fit_weighted_ridge",
    "fit_weighted_ridge_from_sufficient",
    "group_macro_weighted_one_hot_mse",
    "majority_window_labels",
    "reporter_pairs",
    "summarize_segment",
    "weighted_one_hot_mse",
    "weighted_ridge_sufficient_statistics",
    "window_starts_for_run",
]
