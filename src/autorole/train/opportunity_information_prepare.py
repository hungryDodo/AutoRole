"""Train-only preparation for the OPPORTUNITY task-information gate.

The module accepts an already verified S1/S2 run matrix and performs no file,
archive, split, validation, or test I/O.  It materializes at most one run's
322-dimensional rows at a time and retains only sufficient statistics.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Mapping, Sequence

import numpy as np

from autorole.train.opportunity_information_model import (
    FEATURE_DIM,
    DROPOUT_STEPS,
    HISTORY_STEPS,
    ML_BOTH_ARMS_CLASS_CODES,
    NODE_SUMMARY_DIM,
    REPORTER_SUMMARIES_SLICE,
    RidgeSufficientStatistics,
    SELECTED_MASK_SLICE,
    TARGET_ONE_HOT_SLICE,
    TARGET_SUMMARY_SLICE,
    WeightedRidgeModel,
    class_weights_from_labels,
    fit_weighted_ridge_from_sufficient,
    majority_window_labels,
    reporter_pairs,
    summarize_segment,
    weighted_one_hot_mse,
    weighted_ridge_sufficient_statistics,
    window_starts_for_run,
)


RUN_NAMES = ("ADL1", "ADL2", "ADL3", "ADL4", "ADL5", "Drill")
CLASS_WEIGHT_SCOPE = "all_s1_s2_final_model_and_oof_scoring"
OOF_CLASS_WEIGHT_SCOPE = "fold_fit_groups_only_no_held_labels"


@dataclass(frozen=True)
class OpportunityTrainRun:
    subject: int
    run_name: str
    values: np.ndarray
    mask: np.ndarray
    labels: np.ndarray
    source_sha256: str

    @property
    def group_id(self) -> str:
        return f"S{self.subject}-{self.run_name}"

    def validate(self) -> None:
        if isinstance(self.subject, (bool, np.bool_)) or self.subject not in (1, 2):
            raise ValueError("train subject must be S1 or S2")
        if self.run_name not in RUN_NAMES:
            raise ValueError("train run name is outside the six-run contract")
        if (
            not isinstance(self.source_sha256, str)
            or len(self.source_sha256) != 64
            or any(character not in "0123456789abcdef" for character in self.source_sha256)
        ):
            raise ValueError("train source SHA-256 must be lowercase hexadecimal")
        values = np.asarray(self.values)
        mask = np.asarray(self.mask)
        labels = np.asarray(self.labels)
        if (
            values.ndim != 3
            or values.shape[1:] != (5, 13)
            or mask.shape != values.shape
            or labels.shape != (len(values),)
            or not np.issubdtype(labels.dtype, np.integer)
        ):
            raise ValueError("train run arrays have an invalid five-node schema")
        if not window_starts_for_run(len(values)):
            raise ValueError("train run has no complete 32+64 window")


@dataclass(frozen=True)
class OpportunityRunRows:
    group_id: str
    window_starts: tuple[int, ...]
    window_labels: np.ndarray
    design: np.ndarray
    labels: np.ndarray
    targets: np.ndarray
    arm_indices: np.ndarray


@dataclass(frozen=True)
class OpportunityOOFFold:
    run_name: str
    held_groups: tuple[str, str]
    fit_groups: tuple[str, ...]
    fit_model: WeightedRidgeModel
    fit_model_sha256: str
    fit_row_count: int
    fit_class_weights: dict[int, float]
    class_weight_scope: str = OOF_CLASS_WEIGHT_SCOPE


PairGroupLosses = dict[int, dict[tuple[int, int], dict[str, float]]]


@dataclass(frozen=True)
class OpportunityPreparedModel:
    final_model: WeightedRidgeModel
    class_codes: tuple[int, ...]
    class_weights: dict[int, float]
    class_weight_scope: str
    static_pairs_by_target: dict[int, tuple[int, int]]
    oof_pair_group_losses: PairGroupLosses
    oof_folds: tuple[OpportunityOOFFold, ...]
    train_summary: dict[str, object]

    @property
    def model_weights(self) -> np.ndarray:
        return self.final_model.weights


def _class_codes(values: Sequence[int]) -> tuple[int, ...]:
    codes = tuple(int(value) for value in values)
    if not codes or len(set(codes)) != len(codes):
        raise ValueError("class codes must be non-empty and unique")
    return codes


def _canonical_records(data: Sequence[OpportunityTrainRun]) -> tuple[OpportunityTrainRun, ...]:
    records = tuple(data)
    for record in records:
        if not isinstance(record, OpportunityTrainRun):
            raise ValueError("train data must contain OpportunityTrainRun records")
        record.validate()
    expected = {(subject, run_name) for subject in (1, 2) for run_name in RUN_NAMES}
    actual = [(record.subject, record.run_name) for record in records]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError("train data must contain exactly S1/S2 x six run names")
    order = {run_name: index for index, run_name in enumerate(RUN_NAMES)}
    return tuple(sorted(records, key=lambda row: (row.subject, order[row.run_name])))


def materialize_run_rows(record: OpportunityTrainRun) -> OpportunityRunRows:
    """Materialize bounded rows for one run; never joins adjacent runs."""

    record.validate()
    starts = window_starts_for_run(len(record.values))
    window_labels = majority_window_labels(record.labels, starts)
    design: list[np.ndarray] = []
    expanded_labels: list[int] = []
    targets: list[int] = []
    arm_indices: list[int] = []
    for start, label in zip(starts, window_labels, strict=True):
        history = [
            summarize_segment(
                record.values[start - HISTORY_STEPS : start, node],
                record.mask[start - HISTORY_STEPS : start, node],
            )
            for node in range(5)
        ]
        current = [
            summarize_segment(
                record.values[start : start + DROPOUT_STEPS, node],
                record.mask[start : start + DROPOUT_STEPS, node],
            )
            for node in range(5)
        ]
        for target in range(5):
            for arm_index, pair in enumerate(((), *reporter_pairs(target))):
                feature = np.zeros(FEATURE_DIM, dtype=np.float64)
                feature[TARGET_SUMMARY_SLICE] = history[target]
                for reporter in pair:
                    offset = REPORTER_SUMMARIES_SLICE.start + reporter * NODE_SUMMARY_DIM
                    feature[offset : offset + NODE_SUMMARY_DIM] = current[reporter]
                    feature[SELECTED_MASK_SLICE.start + reporter] = 1.0
                feature[TARGET_ONE_HOT_SLICE.start + target] = 1.0
                design.append(feature)
                expanded_labels.append(int(label))
                targets.append(target)
                arm_indices.append(arm_index)
    return OpportunityRunRows(
        group_id=record.group_id,
        window_starts=starts,
        window_labels=window_labels,
        design=np.stack(design),
        labels=np.asarray(expanded_labels, dtype=np.int64),
        targets=np.asarray(targets, dtype=np.int8),
        arm_indices=np.asarray(arm_indices, dtype=np.int8),
    )


def _sample_weights(labels: np.ndarray, class_weights: Mapping[int, float]) -> np.ndarray:
    try:
        weights = np.asarray([class_weights[int(label)] for label in labels], dtype=np.float64)
    except KeyError as error:
        raise ValueError(f"label {error.args[0]} is outside frozen train support") from error
    return weights


def _model_sha256(model: WeightedRidgeModel) -> str:
    digest = hashlib.sha256()
    digest.update(str(model.feature_dim).encode("ascii"))
    digest.update(json.dumps(model.class_codes, separators=(",", ":")).encode())
    weights = np.ascontiguousarray(model.weights, dtype="<f8")
    digest.update(str(weights.shape).encode("ascii"))
    digest.update(weights.tobytes())
    return digest.hexdigest()


def _run_trace_sha256(record: OpportunityTrainRun) -> str:
    digest = hashlib.sha256()
    digest.update(f"{record.group_id}:{record.source_sha256}".encode())
    for array in (record.values, record.mask, record.labels):
        values = np.ascontiguousarray(array)
        digest.update(str(values.shape).encode("ascii"))
        digest.update(values.dtype.str.encode("ascii"))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _fit_fold(
    run_name: str,
    records: tuple[OpportunityTrainRun, ...],
    class_statistics: Mapping[str, Mapping[int, RidgeSufficientStatistics]],
    labels_by_group: Mapping[str, np.ndarray],
    class_codes: tuple[int, ...],
    ridge: float,
) -> OpportunityOOFFold:
    held = tuple(record for record in records if record.run_name == run_name)
    fit = tuple(record for record in records if record.run_name != run_name)
    fit_labels = np.concatenate([labels_by_group[record.group_id] for record in fit])
    if set(fit_labels.tolist()) != set(class_codes):
        raise ValueError(f"OOF fold {run_name} does not retain every frozen class")
    fold_weights = class_weights_from_labels(fit_labels, class_codes)
    weighted_parts = []
    for record in fit:
        for code, part in class_statistics[record.group_id].items():
            weight = fold_weights[code]
            weighted_parts.append(
                RidgeSufficientStatistics(
                    gram=part.gram * weight,
                    cross=part.cross * weight,
                    row_count=part.row_count,
                    weight_sum=part.weight_sum * weight,
                    feature_dim=part.feature_dim,
                    class_codes=part.class_codes,
                )
            )
    merged = RidgeSufficientStatistics.merge(*weighted_parts)
    model = fit_weighted_ridge_from_sufficient(merged, ridge)
    return OpportunityOOFFold(
        run_name=run_name,
        held_groups=tuple(record.group_id for record in held),
        fit_groups=tuple(record.group_id for record in fit),
        fit_model=model,
        fit_model_sha256=_model_sha256(model),
        fit_row_count=merged.row_count,
        fit_class_weights=fold_weights,
    )


def _empty_pair_losses() -> PairGroupLosses:
    return {
        target: {pair: {} for pair in reporter_pairs(target)}
        for target in range(5)
    }


def _score_held_groups(
    folds: tuple[OpportunityOOFFold, ...],
    records: tuple[OpportunityTrainRun, ...],
    class_codes: tuple[int, ...],
    class_weights: Mapping[int, float],
) -> PairGroupLosses:
    losses = _empty_pair_losses()
    records_by_group = {record.group_id: record for record in records}
    for fold in folds:
        for group_id in fold.held_groups:
            rows = materialize_run_rows(records_by_group[group_id])
            prediction = fold.fit_model.predict(rows.design)
            for target in range(5):
                for pair_index, pair in enumerate(reporter_pairs(target), start=1):
                    selected = (rows.targets == target) & (rows.arm_indices == pair_index)
                    losses[target][pair][group_id] = weighted_one_hot_mse(
                        prediction[selected],
                        rows.labels[selected],
                        class_codes,
                        class_weights,
                    )
    return losses


def _static_pairs(losses: PairGroupLosses) -> dict[int, tuple[int, int]]:
    result = {}
    for target, pair_rows in losses.items():
        result[target] = min(
            pair_rows,
            key=lambda pair: (float(np.mean(list(pair_rows[pair].values()))), pair),
        )
    return result


def _summary(
    records: tuple[OpportunityTrainRun, ...],
    labels_by_group: Mapping[str, np.ndarray],
    class_codes: tuple[int, ...],
    expanded_rows: int,
) -> dict[str, object]:
    all_labels = np.concatenate(list(labels_by_group.values()))
    class_counts = {
        str(code): int(np.count_nonzero(all_labels == code)) for code in class_codes
    }
    windows = {group: int(len(labels)) for group, labels in labels_by_group.items()}
    sources = {record.group_id: record.source_sha256 for record in records}
    traces = {record.group_id: _run_trace_sha256(record) for record in records}
    trace_payload = json.dumps(traces, sort_keys=True, separators=(",", ":")).encode()
    return {
        "schema": "autorole.opportunity-information-train-summary.v1",
        "run_order": [record.group_id for record in records],
        "run_count": len(records),
        "window_count": int(sum(windows.values())),
        "windows_by_group": windows,
        "expanded_training_rows": int(expanded_rows),
        "oof_group_count": len(records) * 5,
        "class_counts": class_counts,
        "class_weight_scope": CLASS_WEIGHT_SCOPE,
        "arm_count_per_target": 7,
        "routed_pair_count_per_target": 6,
        "source_sha256_by_group": sources,
        "run_trace_sha256_by_group": traces,
        "trace_sha256": hashlib.sha256(trace_payload).hexdigest(),
        "validation_or_test_opened": False,
    }


def prepare_opportunity_information(
    data: Sequence[OpportunityTrainRun],
    ridge: float = 1e-3,
    *,
    class_codes: Sequence[int] = ML_BOTH_ARMS_CLASS_CODES,
) -> OpportunityPreparedModel:
    """Prepare train-only class weights, OOF static pairs, and final ridge."""

    records = _canonical_records(data)
    classes = _class_codes(class_codes)
    labels_by_group = {
        record.group_id: majority_window_labels(
            record.labels, window_starts_for_run(len(record.labels))
        )
        for record in records
    }
    all_window_labels = np.concatenate(list(labels_by_group.values()))
    class_weights = class_weights_from_labels(all_window_labels, classes)

    statistics = {}
    class_statistics = {}
    expanded_rows = 0
    for record in records:
        rows = materialize_run_rows(record)
        statistics[record.group_id] = weighted_ridge_sufficient_statistics(
            rows.design,
            rows.labels,
            classes,
            _sample_weights(rows.labels, class_weights),
        )
        class_statistics[record.group_id] = {
            int(code): weighted_ridge_sufficient_statistics(
                rows.design[rows.labels == code],
                rows.labels[rows.labels == code],
                classes,
                np.ones(np.count_nonzero(rows.labels == code), dtype=np.float64),
            )
            for code in np.unique(rows.labels)
        }
        expanded_rows += len(rows.labels)

    folds = tuple(
        _fit_fold(
            run_name,
            records,
            class_statistics,
            labels_by_group,
            classes,
            ridge,
        )
        for run_name in RUN_NAMES
    )
    pair_losses = _score_held_groups(folds, records, classes, class_weights)
    merged = RidgeSufficientStatistics.merge(
        *(statistics[record.group_id] for record in records)
    )
    final_model = fit_weighted_ridge_from_sufficient(merged, ridge)
    return OpportunityPreparedModel(
        final_model=final_model,
        class_codes=classes,
        class_weights=class_weights,
        class_weight_scope=CLASS_WEIGHT_SCOPE,
        static_pairs_by_target=_static_pairs(pair_losses),
        oof_pair_group_losses=pair_losses,
        oof_folds=folds,
        train_summary=_summary(
            records, labels_by_group, classes, expanded_rows
        ),
    )


__all__ = [
    "CLASS_WEIGHT_SCOPE",
    "OOF_CLASS_WEIGHT_SCOPE",
    "RUN_NAMES",
    "OpportunityOOFFold",
    "OpportunityPreparedModel",
    "OpportunityRunRows",
    "OpportunityTrainRun",
    "materialize_run_rows",
    "prepare_opportunity_information",
]
