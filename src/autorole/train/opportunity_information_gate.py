"""Validation-only OPPORTUNITY task-information upper-bound gate."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping, Sequence

import numpy as np

from autorole.hardware.capacity_estimates import canonical_sha256
from autorole.train.opportunity_information_model import (
    DROPOUT_STEPS,
    HISTORY_STEPS,
    ML_BOTH_ARMS_CLASS_CODES,
    WeightedRidgeModel,
    build_window_arm_features,
    reporter_pairs,
    weighted_one_hot_mse,
    window_starts_for_run,
    majority_window_labels,
)


PASS_ACTION = "allow_one_local_observation_selector_feasibility_gate"
FAIL_ACTION = "stop_opportunity_task_information_route"
ARM_NAMES = ("local", "train_static", "round_robin", "target_aware_oracle")


@dataclass(frozen=True)
class OpportunityInformationConfig:
    history_steps: int = 32
    dropout_steps: int = 64
    stride_steps: int = 64
    reporter_count: int = 2
    ridge: float = 0.001
    null_seed: int = 71
    null_replicates: int = 256
    min_oracle_relative_gain: float = 0.10
    min_strict_group_wins: int = 24
    expected_groups: int = 30
    min_pair_change_fraction: float = 0.20
    min_gain_above_null_p95: float = 0.05

    def validate(self) -> None:
        if self != type(self)():
            raise ValueError("OPPORTUNITY information config must match frozen v1")
        if (
            self.history_steps != HISTORY_STEPS
            or self.dropout_steps != DROPOUT_STEPS
            or self.stride_steps != DROPOUT_STEPS
            or self.reporter_count != 2
            or self.expected_groups != 30
        ):
            raise ValueError("OPPORTUNITY information task geometry drifted")


@dataclass(frozen=True)
class OpportunityValidationRun:
    file_name: str
    values: np.ndarray
    mask: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class _GroupRows:
    group_id: str
    file_name: str
    target: int
    labels: np.ndarray
    predictions: Mapping[str, np.ndarray]
    pair_predictions: np.ndarray
    oracle_indices: np.ndarray


def _validate_runs(
    runs: Sequence[OpportunityValidationRun], classes: tuple[int, ...]
) -> None:
    names: set[str] = set()
    support = set(classes)
    if len(runs) != 6:
        raise ValueError("OPPORTUNITY validation requires six complete S3 runs")
    for run in runs:
        x = np.asarray(run.values)
        mask = np.asarray(run.mask)
        labels = np.asarray(run.labels)
        if not run.file_name.startswith("S3-") or run.file_name in names:
            raise ValueError("OPPORTUNITY validation run identity is invalid")
        names.add(run.file_name)
        if (
            x.ndim != 3
            or x.shape[1:] != (5, 13)
            or mask.shape != x.shape
            or labels.shape != (len(x),)
            or not np.issubdtype(labels.dtype, np.integer)
        ):
            raise ValueError("OPPORTUNITY validation run arrays are invalid")
        if not np.all(np.isfinite(mask)) or np.any((mask != 0) & (mask != 1)):
            raise ValueError("OPPORTUNITY validation mask must be finite binary")
        if not np.all(np.isfinite(x[mask.astype(bool)])):
            raise ValueError("OPPORTUNITY observed validation values must be finite")
        if not set(int(value) for value in np.unique(labels)).issubset(support):
            raise ValueError("OPPORTUNITY validation labels exceed train support")
        if len(window_starts_for_run(len(x))) < 2:
            raise ValueError("OPPORTUNITY validation run has too few contract windows")


def _row_loss(prediction: np.ndarray, labels: np.ndarray, classes: tuple[int, ...]) -> np.ndarray:
    lookup = {code: index for index, code in enumerate(classes)}
    try:
        indices = np.asarray([lookup[int(value)] for value in labels], dtype=np.int64)
    except KeyError as error:
        raise ValueError("OPPORTUNITY label is outside frozen support") from error
    target = np.eye(len(classes), dtype=np.float64)[indices]
    return np.square(prediction - target[:, None, :]).mean(axis=2)


def _group_loss(
    rows: Sequence[_GroupRows],
    arm: str,
    classes: tuple[int, ...],
    class_weights: Mapping[int, float],
    labels_override: Mapping[str, np.ndarray] | None = None,
) -> tuple[float, dict[str, float]]:
    losses: dict[str, float] = {}
    for row in rows:
        labels = row.labels if labels_override is None else labels_override[row.file_name]
        if arm == "target_aware_oracle":
            choice = np.argmin(_row_loss(row.pair_predictions, labels, classes), axis=1)
            prediction = row.pair_predictions[np.arange(len(labels)), choice]
        else:
            prediction = row.predictions[arm]
        losses[row.group_id] = weighted_one_hot_mse(
            prediction, labels, classes, class_weights
        )
    return float(np.mean(list(losses.values()))), losses


def _build_rows(
    runs: Sequence[OpportunityValidationRun],
    model: WeightedRidgeModel,
    static_pairs: Mapping[int, tuple[int, int]],
    classes: tuple[int, ...],
) -> list[_GroupRows]:
    rows: list[_GroupRows] = []
    for run in runs:
        starts = window_starts_for_run(len(run.values))
        labels = majority_window_labels(run.labels, starts)
        for target in range(5):
            pairs = reporter_pairs(target)
            local, routed = [], []
            for start in starts:
                arm_features = build_window_arm_features(
                    run.values, run.mask, start=start, target=target
                )
                local.append(model.predict(arm_features[0][1])[0])
                routed.append(
                    np.stack([model.predict(feature)[0] for _, feature in arm_features[1:]])
                )
            pair_prediction = np.stack(routed)
            local_prediction = np.stack(local)
            static_pair = tuple(static_pairs[target])
            if static_pair not in pairs:
                raise ValueError("OPPORTUNITY prepared static pair is invalid")
            static_index = pairs.index(static_pair)
            rr_index = np.arange(len(starts), dtype=np.int64) % len(pairs)
            oracle_index = np.argmin(
                _row_loss(pair_prediction, labels, classes), axis=1
            )
            rows.append(
                _GroupRows(
                    group_id=f"{run.file_name}:target{target}",
                    file_name=run.file_name,
                    target=target,
                    labels=labels,
                    predictions={
                        "local": local_prediction,
                        "train_static": pair_prediction[:, static_index],
                        "round_robin": pair_prediction[np.arange(len(starts)), rr_index],
                    },
                    pair_predictions=pair_prediction,
                    oracle_indices=oracle_index,
                )
            )
    return rows


def _null_gains(
    rows: Sequence[_GroupRows],
    classes: tuple[int, ...],
    class_weights: Mapping[int, float],
    config: OpportunityInformationConfig,
) -> list[float]:
    by_file = {row.file_name: row.labels for row in rows}
    rng = np.random.default_rng(config.null_seed)
    gains = []
    for _ in range(config.null_replicates):
        shifted = {
            name: np.roll(labels, int(rng.integers(1, len(labels))))
            for name, labels in sorted(by_file.items())
        }
        values = {
            arm: _group_loss(rows, arm, classes, class_weights, shifted)[0]
            for arm in ARM_NAMES
        }
        reference = min(values[arm] for arm in ("local", "train_static", "round_robin"))
        if not np.isfinite(reference) or reference <= 0:
            raise ValueError("OPPORTUNITY null reference metric must be finite and positive")
        gains.append((reference - values["target_aware_oracle"]) / reference)
    return gains


def run_opportunity_information_gate(
    runs: Sequence[OpportunityValidationRun],
    model: WeightedRidgeModel,
    static_pairs_by_target: Mapping[int, tuple[int, int]],
    class_weights: Mapping[int, float],
    config: OpportunityInformationConfig = OpportunityInformationConfig(),
) -> dict[str, object]:
    """Run the mathematical core and return explicitly unbound evidence."""

    config.validate()
    classes = tuple(int(value) for value in model.class_codes)
    if classes != ML_BOTH_ARMS_CLASS_CODES or model.feature_dim != 322:
        raise ValueError("OPPORTUNITY prepared model contract drifted")
    _validate_runs(runs, classes)
    if set(static_pairs_by_target) != set(range(5)):
        raise ValueError("OPPORTUNITY static pairs must cover five targets")
    rows = _build_rows(runs, model, static_pairs_by_target, classes)
    if len(rows) != config.expected_groups:
        raise ValueError("OPPORTUNITY validation group count drifted")
    metrics, group_metrics = {}, {}
    for arm in ARM_NAMES:
        metrics[arm], group_metrics[arm] = _group_loss(
            rows, arm, classes, class_weights
        )
    reference_arm = min(
        ("local", "train_static", "round_robin"), key=lambda arm: (metrics[arm], arm)
    )
    reference = metrics[reference_arm]
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("OPPORTUNITY reference metric must be finite and positive")
    gain = (reference - metrics["target_aware_oracle"]) / reference
    wins = sum(
        group_metrics["target_aware_oracle"][group]
        < group_metrics[reference_arm][group]
        for group in group_metrics[reference_arm]
    )
    changes = sum(
        int(left != right)
        for row in rows
        for left, right in zip(row.oracle_indices[:-1], row.oracle_indices[1:], strict=True)
    )
    comparisons = sum(len(row.oracle_indices) - 1 for row in rows)
    change_fraction = changes / comparisons
    null_gains = _null_gains(rows, classes, class_weights, config)
    null_p95 = float(np.percentile(null_gains, 95.0))
    gain_above_null = gain - null_p95
    checks = {
        "oracle_relative_gain": gain >= config.min_oracle_relative_gain,
        "strict_group_wins": wins >= config.min_strict_group_wins,
        "adjacent_pair_change": change_fraction >= config.min_pair_change_fraction,
        "gain_above_shift_null": gain_above_null >= config.min_gain_above_null_p95,
    }
    schedules = {
        row.group_id: [list(reporter_pairs(row.target)[index]) for index in row.oracle_indices]
        for row in rows
    }
    return {
        "schema": "autorole.opportunity-information-result.unbound.v1",
        "evidence_scope": "in_memory_unbound",
        "config": asdict(config),
        "metrics": metrics,
        "group_metrics": group_metrics,
        "reference_arm": reference_arm,
        "relative_gains": {
            "oracle_over_best_reference": float(gain),
            "null_p95": null_p95,
            "true_gain_minus_null_p95": float(gain_above_null),
        },
        "selection": {
            "oracle_group_wins": int(wins),
            "expected_groups": len(rows),
            "adjacent_pair_changes": int(changes),
            "adjacent_pair_comparisons": int(comparisons),
            "adjacent_pair_change_fraction": float(change_fraction),
            "oracle_schedule_sha256": canonical_sha256(schedules),
        },
        "null_control": {
            "seed": config.null_seed,
            "replicates": len(null_gains),
            "gain_sha256": canonical_sha256(null_gains),
            "gains": [float(value) for value in null_gains],
        },
        "budget": {
            "routed_reporters_k": 2,
            "reporter_payload_scalars_per_window": 1664,
            "reporter_mask_bits_per_window": 1664,
            "retry_or_fallback": False,
            "decoder_forwards_per_selected_arm": 1,
            "selection_compute_equal": False,
            "local_is_lower_communication_reference": True,
        },
        "scientific_flags": {
            "uses_validation_target": True,
            "deployable": False,
            "local_realizability": False,
            "ctde_or_role_learning": False,
            "physical_radio_topology": False,
            "compute_airtime_or_energy_equality": False,
            "held_out_test_consulted": False,
        },
        "gate_checks": checks,
        "passed": all(checks.values()),
        "unbound_outcome": "pass" if all(checks.values()) else "fail",
    }


__all__ = [
    "FAIL_ACTION",
    "OpportunityInformationConfig",
    "OpportunityValidationRun",
    "PASS_ACTION",
    "run_opportunity_information_gate",
]
