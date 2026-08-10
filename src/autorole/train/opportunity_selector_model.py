"""Pure local-observation bidder mathematics for OPPORTUNITY.

Actor helpers accept only one reporter's local current window plus public node
identities.  Label-aware and counterfactual helpers are explicitly teacher-only.
This module owns no dataset, split, validation, test, artifact, or file I/O.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Mapping, Sequence

import numpy as np

from autorole.train.opportunity_information_model import (
    CHANNEL_COUNT,
    DROPOUT_STEPS,
    NODE_COUNT,
    NODE_SUMMARY_DIM,
    reporter_pairs,
    summarize_segment,
)


BID_FEATURE_DIM = NODE_SUMMARY_DIM + 2 * NODE_COUNT
SUMMARY_SLICE = slice(0, NODE_SUMMARY_DIM)
TARGET_ID_SLICE = slice(SUMMARY_SLICE.stop, SUMMARY_SLICE.stop + NODE_COUNT)
REPORTER_ID_SLICE = slice(TARGET_ID_SLICE.stop, BID_FEATURE_DIM)


def _integer(value: object, name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    return int(value)


def _node(value: object, name: str) -> int:
    node = _integer(value, name)
    if not 0 <= node < NODE_COUNT:
        raise ValueError(f"{name} is outside the five-node contract")
    return node


def _identity_feature(target: object, reporter: object) -> tuple[np.ndarray, int, int]:
    target_node = _node(target, "target")
    reporter_node = _node(reporter, "reporter")
    if reporter_node == target_node:
        raise ValueError("target and reporter must be different nodes")
    feature = np.zeros(BID_FEATURE_DIM, dtype=np.float64)
    feature[TARGET_ID_SLICE.start + target_node] = 1.0
    feature[REPORTER_ID_SLICE.start + reporter_node] = 1.0
    return feature, target_node, reporter_node


def build_local_bid_feature(
    current_values: np.ndarray,
    current_mask: np.ndarray,
    *,
    target: int,
    reporter: int,
) -> np.ndarray:
    """Build one actor feature from a reporter's own complete current window."""

    values = np.asarray(current_values)
    mask = np.asarray(current_mask)
    if values.shape != (DROPOUT_STEPS, CHANNEL_COUNT) or mask.shape != values.shape:
        raise ValueError("local reporter values/mask must have shape [64, 13]")
    feature, _, _ = _identity_feature(target, reporter)
    feature[SUMMARY_SLICE] = summarize_segment(values, mask)
    return feature


def build_identity_only_bid_feature(*, target: int, reporter: int) -> np.ndarray:
    """Return the static identity control with every state coordinate zeroed."""

    feature, _, _ = _identity_feature(target, reporter)
    return feature


def build_clock_only_bid_feature(
    *, target: int, reporter: int, window_index: int
) -> np.ndarray:
    """Return a causal-clock control that needs no final run length or sensor state."""

    index = _integer(window_index, "window_index")
    if index < 0:
        raise ValueError("window_index must be non-negative")
    feature, _, _ = _identity_feature(target, reporter)
    phase = index / (index + 1.0)
    feature[SUMMARY_SLICE.start] = phase
    feature[SUMMARY_SLICE.start + 1] = phase * phase
    return feature


def _validated_features(
    features_by_reporter: Mapping[int, np.ndarray], target: int
) -> tuple[dict[int, np.ndarray], int]:
    target_node = _node(target, "target")
    if not isinstance(features_by_reporter, Mapping):
        raise ValueError("reporter features must be a mapping")
    expected = set(range(NODE_COUNT)) - {target_node}
    rows: dict[int, np.ndarray] = {}
    for raw_reporter, raw_feature in features_by_reporter.items():
        reporter = _node(raw_reporter, "reporter")
        if reporter in rows:
            raise ValueError("reporter feature identities must be unique")
        feature = np.asarray(raw_feature, dtype=np.float64)
        if feature.shape != (BID_FEATURE_DIM,) or not np.all(np.isfinite(feature)):
            raise ValueError("each reporter feature must be one finite bidder row")
        rows[reporter] = feature
    if set(rows) != expected:
        raise ValueError("reporter features must contain exactly four non-target nodes")
    return rows, target_node


@dataclass(frozen=True)
class PairTrainingDesign:
    pairs: tuple[tuple[int, int], ...]
    design: np.ndarray


def build_pair_training_design(
    features_by_reporter: Mapping[int, np.ndarray], *, target: int
) -> PairTrainingDesign:
    """Build six pair rows; every row is exactly two individual features summed."""

    features, target_node = _validated_features(features_by_reporter, target)
    pairs = reporter_pairs(target_node)
    design = np.stack([features[left] + features[right] for left, right in pairs])
    return PairTrainingDesign(pairs=pairs, design=design)


@dataclass(frozen=True)
class ScalarBidderModel:
    weights: np.ndarray

    def __post_init__(self) -> None:
        values = np.asarray(self.weights, dtype=np.float64)
        if values.shape != (BID_FEATURE_DIM,) or not np.all(np.isfinite(values)):
            raise ValueError("scalar bidder weights must be one finite feature vector")
        object.__setattr__(self, "weights", values.copy())

    def predict(self, design: np.ndarray) -> np.ndarray:
        rows = np.asarray(design, dtype=np.float64)
        single = rows.ndim == 1
        if single:
            rows = rows[None, :]
        if (
            rows.ndim != 2
            or rows.shape[1] != BID_FEATURE_DIM
            or not np.all(np.isfinite(rows))
        ):
            raise ValueError("bidder prediction design is invalid")
        result = rows @ self.weights
        return result[0] if single else result

    def select(
        self, features_by_reporter: Mapping[int, np.ndarray], *, target: int
    ) -> tuple[int, int]:
        bids = predict_individual_bids(self, features_by_reporter, target=target)
        return select_exact_k2(bids, target=target)


def fit_scalar_bidder(
    pair_design: np.ndarray,
    utility_targets: np.ndarray | Sequence[float],
    ridge: float = 1e-3,
    *,
    sample_weights: np.ndarray | Sequence[float] | None = None,
) -> ScalarBidderModel:
    """Fit a no-intercept ridge so pair prediction remains exactly additive."""

    design = np.asarray(pair_design, dtype=np.float64)
    targets = np.asarray(utility_targets, dtype=np.float64)
    penalty = float(ridge)
    if (
        design.ndim != 2
        or design.shape[1] != BID_FEATURE_DIM
        or not len(design)
        or targets.shape != (len(design),)
        or not np.all(np.isfinite(design))
        or not np.all(np.isfinite(targets))
        or not np.isfinite(penalty)
        or penalty <= 0
    ):
        raise ValueError("scalar bidder ridge inputs are invalid")
    if sample_weights is None:
        weights = np.ones(len(design), dtype=np.float64)
    else:
        weights = np.asarray(sample_weights, dtype=np.float64)
        if (
            weights.shape != (len(design),)
            or not np.all(np.isfinite(weights))
            or np.any(weights <= 0)
        ):
            raise ValueError("scalar bidder sample weights must be finite and positive")
    gram = design.T @ (weights[:, None] * design)
    cross = design.T @ (weights * targets)
    solution = np.linalg.solve(gram + penalty * np.eye(BID_FEATURE_DIM), cross)
    return ScalarBidderModel(solution)


def predict_individual_bids(
    model: ScalarBidderModel,
    features_by_reporter: Mapping[int, np.ndarray],
    *,
    target: int,
) -> dict[int, float]:
    """Predict four reporter-local bids in canonical node order."""

    if not isinstance(model, ScalarBidderModel):
        raise ValueError("model must be a ScalarBidderModel")
    features, _ = _validated_features(features_by_reporter, target)
    return {
        reporter: float(model.predict(features[reporter]))
        for reporter in sorted(features)
    }


def select_exact_k2(
    bids_by_reporter: Mapping[int, float], *, target: int
) -> tuple[int, int]:
    """Select the two greatest finite bids; lower node IDs break exact ties."""

    target_node = _node(target, "target")
    expected = set(range(NODE_COUNT)) - {target_node}
    if not isinstance(bids_by_reporter, Mapping):
        raise ValueError("reporter bids must be a mapping")
    bids: dict[int, float] = {}
    for raw_reporter, raw_bid in bids_by_reporter.items():
        reporter = _node(raw_reporter, "reporter")
        if reporter in bids:
            raise ValueError("reporter bid identities must be unique")
        bid = float(raw_bid)
        if not np.isfinite(bid):
            raise ValueError("reporter bids must be finite")
        bids[reporter] = bid
    if set(bids) != expected:
        raise ValueError("reporter bids must contain exactly four non-target nodes")
    selected = sorted(bids, key=lambda reporter: (-bids[reporter], reporter))[:2]
    return tuple(sorted(selected))


def _teacher_rows(
    pair_predictions: np.ndarray,
    labels: np.ndarray | Sequence[int],
    class_codes: Sequence[int],
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], np.ndarray]:
    predictions = np.asarray(pair_predictions, dtype=np.float64)
    values = np.asarray(labels)
    classes = tuple(_integer(code, "class code") for code in class_codes)
    if not classes or len(set(classes)) != len(classes):
        raise ValueError("teacher class codes must be non-empty and unique")
    if (
        predictions.ndim != 3
        or predictions.shape[1:] != (6, len(classes))
        or values.shape != (len(predictions),)
        or not np.issubdtype(values.dtype, np.integer)
        or not np.all(np.isfinite(predictions))
    ):
        raise ValueError("teacher pair predictions or labels are invalid")
    lookup = {code: index for index, code in enumerate(classes)}
    try:
        indices = np.asarray([lookup[int(value)] for value in values], dtype=np.int64)
    except KeyError as error:
        raise ValueError("teacher label is outside frozen class support") from error
    targets = np.eye(len(classes), dtype=np.float64)[indices]
    return predictions, values.astype(np.int64, copy=False), classes, targets


def teacher_six_pair_row_losses(
    pair_predictions: np.ndarray,
    labels: np.ndarray | Sequence[int],
    class_codes: Sequence[int],
) -> np.ndarray:
    """Return privileged per-window loss for all six counterfactual pairs."""

    predictions, _, _, targets = _teacher_rows(
        pair_predictions, labels, class_codes
    )
    return np.square(predictions - targets[:, None, :]).mean(axis=2)


def teacher_local_minus_pair_utilities(
    local_predictions: np.ndarray,
    pair_predictions: np.ndarray,
    labels: np.ndarray | Sequence[int],
    class_codes: Sequence[int],
) -> np.ndarray:
    """Return privileged local-loss minus each pair-loss training target."""

    pairs, _, classes, targets = _teacher_rows(pair_predictions, labels, class_codes)
    local = np.asarray(local_predictions, dtype=np.float64)
    if local.shape != (len(pairs), len(classes)) or not np.all(np.isfinite(local)):
        raise ValueError("teacher local predictions are invalid")
    local_loss = np.square(local - targets).mean(axis=1)
    pair_loss = np.square(pairs - targets[:, None, :]).mean(axis=2)
    return local_loss[:, None] - pair_loss


def _schedule_arrays(schedules_by_run: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not isinstance(schedules_by_run, Mapping) or not schedules_by_run:
        raise ValueError("run schedules must be a non-empty mapping")
    result = {}
    for raw_name, raw_values in schedules_by_run.items():
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError("run schedule names must be non-empty strings")
        values = np.asarray(raw_values)
        if (
            values.ndim < 1
            or not len(values)
            or not (
                np.issubdtype(values.dtype, np.number)
                or np.issubdtype(values.dtype, np.bool_)
            )
            or not np.all(np.isfinite(values))
        ):
            raise ValueError("each run schedule must be a non-empty finite numeric array")
        result[raw_name] = values
    return result


def nonzero_run_shifts(
    schedules_by_run: Mapping[str, np.ndarray], *, seed: int
) -> dict[str, int]:
    """Draw deterministic nonzero offsets independently inside each run."""

    schedules = _schedule_arrays(schedules_by_run)
    random_seed = _integer(seed, "seed")
    if random_seed < 0:
        raise ValueError("seed must be non-negative")
    if any(len(values) < 2 for values in schedules.values()):
        raise ValueError("nonzero shifts require at least two rows per run")
    rng = np.random.default_rng(random_seed)
    return {
        name: int(rng.integers(1, len(schedules[name])))
        for name in sorted(schedules)
    }


def circular_shift_by_run(
    schedules_by_run: Mapping[str, np.ndarray], shifts_by_run: Mapping[str, int]
) -> dict[str, np.ndarray]:
    """Apply nonzero circular shifts without ever crossing a run boundary."""

    schedules = _schedule_arrays(schedules_by_run)
    if not isinstance(shifts_by_run, Mapping) or set(shifts_by_run) != set(schedules):
        raise ValueError("run shifts must exactly cover the schedule runs")
    result = {}
    for name in sorted(schedules):
        shift = _integer(shifts_by_run[name], "run shift")
        if shift % len(schedules[name]) == 0:
            raise ValueError("every run shift must be nonzero modulo its run length")
        result[name] = np.roll(schedules[name], shift, axis=0)
    return result


def schedule_sha256(schedules_by_run: Mapping[str, np.ndarray]) -> str:
    """Hash numeric schedules canonically, independent of mapping insertion order."""

    schedules = _schedule_arrays(schedules_by_run)
    digest = hashlib.sha256()
    for name in sorted(schedules):
        values = schedules[name]
        if np.issubdtype(values.dtype, np.floating):
            canonical = np.ascontiguousarray(values, dtype="<f8")
            kind = b"float64"
        else:
            canonical = np.ascontiguousarray(values, dtype="<i8")
            kind = b"int64"
        encoded_name = name.encode("utf-8")
        digest.update(len(encoded_name).to_bytes(4, "little"))
        digest.update(encoded_name)
        digest.update(kind)
        digest.update(str(canonical.shape).encode("ascii"))
        digest.update(canonical.tobytes())
    return digest.hexdigest()


__all__ = [
    "BID_FEATURE_DIM",
    "REPORTER_ID_SLICE",
    "SUMMARY_SLICE",
    "TARGET_ID_SLICE",
    "PairTrainingDesign",
    "ScalarBidderModel",
    "build_clock_only_bid_feature",
    "build_identity_only_bid_feature",
    "build_local_bid_feature",
    "build_pair_training_design",
    "circular_shift_by_run",
    "fit_scalar_bidder",
    "nonzero_run_shifts",
    "predict_individual_bids",
    "schedule_sha256",
    "select_exact_k2",
    "teacher_local_minus_pair_utilities",
    "teacher_six_pair_row_losses",
]
