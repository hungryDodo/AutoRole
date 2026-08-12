"""Recompute and strictly validate nested OPPORTUNITY v3 core evidence."""

from __future__ import annotations

import hashlib
import math
from typing import Mapping

import numpy as np

import autorole.train.opportunity_selector_gate as base
from autorole.train.opportunity_information_model import (
    ML_BOTH_ARMS_CLASS_CODES,
    reporter_pairs,
)
from autorole.train.opportunity_information_prepare import RUN_NAMES
from autorole.train.opportunity_pair_interaction_fit import (
    FROZEN_BILINEAR_FIT_PROTOCOL,
    fit_protocol_sha256,
)
from autorole.train.opportunity_pair_interaction_decision import (
    REFERENCE_ARM,
    SHIFT_CELL_ORDER,
    shift_cell_order_records,
)
from autorole.train.opportunity_selector_model import schedule_sha256


ARMS = tuple(base.ARMS)
SCHEDULE_ARMS = tuple(arm for arm in ARMS if arm != "local")
KINDS = ("local", "identity", "clock")
GROUPS = tuple(f"S{subject}-{name}" for subject in (1, 2) for name in RUN_NAMES)


def _sha(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _float(value: object, *, nonnegative: bool = False) -> bool:
    return (
        type(value) is float
        and math.isfinite(value)
        and (not nonnegative or value >= 0.0)
    )


def _exact_float_mapping(actual: object, expected: Mapping[str, float]) -> bool:
    return (
        isinstance(actual, Mapping)
        and set(actual) == set(expected)
        and all(_float(actual[key]) and actual[key] == value for key, value in expected.items())
    )


def _expected_membership() -> dict[str, dict[str, object]]:
    return {
        held: {
            "held_groups": [group for group in GROUPS if group.endswith(f"-{held}")],
            "outer_fit_groups": [
                group for group in GROUPS if not group.endswith(f"-{held}")
            ],
            "inner_fit_groups": {
                teacher: [
                    group
                    for group in GROUPS
                    if not group.endswith(f"-{held}")
                    and not group.endswith(f"-{teacher}")
                ]
                for teacher in RUN_NAMES
                if teacher != held
            },
        }
        for held in RUN_NAMES
    }


def _validate_cells(value: object) -> list[Mapping]:
    if not isinstance(value, list) or len(value) != 60:
        raise ValueError("pair-interaction cell metrics must contain 60 rows")
    expected = [
        (f"S{subject}-{fold}", fold, target)
        for fold in RUN_NAMES
        for subject in (1, 2)
        for target in range(5)
    ]
    for row, identity in zip(value, expected, strict=True):
        if (
            not isinstance(row, Mapping)
            or set(row) != {"group", "fold", "target", "losses"}
            or (row["group"], row["fold"], row["target"]) != identity
            or not isinstance(row["losses"], Mapping)
            or set(row["losses"]) != set(ARMS)
            or any(not _float(loss, nonnegative=True) for loss in row["losses"].values())
        ):
            raise ValueError("pair-interaction cell metrics schema changed")
    return value


def _validate_schedules(
    unbound: Mapping,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int], int, int]:
    raw = unbound["schedule_pair_indices_by_arm"]
    if not isinstance(raw, Mapping) or set(raw) != set(SCHEDULE_ARMS):
        raise ValueError("pair-interaction schedule arms changed")
    schedules: dict[str, dict[str, np.ndarray]] = {}
    window_counts: dict[str, int] = {}
    for arm in SCHEDULE_ARMS:
        by_group = raw[arm]
        if not isinstance(by_group, Mapping) or set(by_group) != set(GROUPS):
            raise ValueError("pair-interaction schedule groups changed")
        schedules[arm] = {}
        for group in GROUPS:
            rows = by_group[group]
            if (
                not isinstance(rows, list)
                or len(rows) < 2
                or any(
                    not isinstance(row, list)
                    or len(row) != 5
                    or any(type(index) is not int or not 0 <= index < 6 for index in row)
                    for row in rows
                )
            ):
                raise ValueError("pair-interaction schedule values changed")
            values = np.asarray(rows, dtype=np.int64)
            if group in window_counts and window_counts[group] != len(values):
                raise ValueError("pair-interaction schedule window counts disagree")
            window_counts[group] = len(values)
            schedules[arm][group] = values
    for group, count in window_counts.items():
        expected_round_robin = np.repeat((np.arange(count) % 6)[:, None], 5, axis=1)
        if not np.array_equal(schedules["round_robin"][group], expected_round_robin):
            raise ValueError("pair-interaction round-robin schedule changed")
        static = schedules["train_static"][group]
        if not np.array_equal(static, np.broadcast_to(static[0], static.shape)):
            raise ValueError("pair-interaction train-static schedule changed")
    hashes = unbound["schedule_sha256_by_arm"]
    if (
        not isinstance(hashes, Mapping)
        or set(hashes) != set(SCHEDULE_ARMS)
        or any(
            not _sha(hashes[arm]) or hashes[arm] != schedule_sha256(schedules[arm])
            for arm in SCHEDULE_ARMS
        )
    ):
        raise ValueError("pair-interaction schedule hash changed")
    learned = schedules["learned"]
    if unbound["learned_pair_occupancy_by_target"] != base._occupancy(learned):
        raise ValueError("pair-interaction learned occupancy changed")
    changes = sum(
        int(np.count_nonzero(values[1:] != values[:-1])) for values in learned.values()
    )
    opportunities = sum((len(values) - 1) * 5 for values in learned.values())
    return schedules, window_counts, changes, opportunities


def _validate_shift(
    value: object, learned: Mapping[str, np.ndarray], reference_loss: float
) -> float:
    keys = {
        "seed", "cell_order", "per_cell_losses", "gains", "run_shifts",
        "schedule_sha256", "input_state_was_shifted",
    }
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError("pair-interaction temporal-shift schema changed")
    gains = value["gains"]
    losses = value["per_cell_losses"]
    shifts = value["run_shifts"]
    hashes = value["schedule_sha256"]
    if (
        value["seed"] != 73
        or value["cell_order"] != shift_cell_order_records()
        or value["input_state_was_shifted"] is not False
        or not isinstance(gains, list)
        or len(gains) != 256
        or any(not _float(gain) for gain in gains)
        or not isinstance(losses, list)
        or len(losses) != 256
        or any(
            not isinstance(row, list)
            or len(row) != len(SHIFT_CELL_ORDER)
            or any(not _float(loss, nonnegative=True) for loss in row)
            for row in losses
        )
        or not isinstance(shifts, list)
        or len(shifts) != 256
        or not isinstance(hashes, list)
        or len(hashes) != 256
    ):
        raise ValueError("pair-interaction temporal-shift values changed")
    recomputed_gains = []
    for replicate, (row, reported_gain, offsets, digest) in enumerate(zip(
        losses, gains, shifts, hashes, strict=True
    )):
        if (
            not isinstance(offsets, Mapping)
            or set(offsets) != set(GROUPS)
            or not _sha(digest)
        ):
            raise ValueError("pair-interaction temporal-shift membership changed")
        shifted, expected_offsets = base.run_local_schedule_shift(
            learned, seed=73 + replicate
        )
        if dict(offsets) != expected_offsets:
            raise ValueError("pair-interaction temporal-shift seeded offsets changed")
        if schedule_sha256(shifted) != digest:
            raise ValueError("pair-interaction temporal-shift hash changed")
        recomputed = base._relative_gain(reference_loss, float(np.mean(row)))
        if reported_gain != recomputed:
            raise ValueError("pair-interaction temporal-shift nested losses disagree")
        recomputed_gains.append(recomputed)
    return float(np.percentile(recomputed_gains, 95, method="linear"))


def _validate_pair_contract(value: object) -> None:
    expected = {
        str(target): [list(pair) for pair in reporter_pairs(target)]
        for target in range(5)
    }
    if value != expected:
        raise ValueError("pair-interaction canonical pair contract changed")


def _validate_diagnostics(value: object, expected_row_count: int) -> None:
    keys = {
        "protocol_sha256", "row_count", "zero_weighted_mse",
        "spectral_weighted_mse", "final_weighted_mse", "best_weighted_mse",
        "selected_stage", "optimizer_updates", "weighted_mse_by_stage",
        "feature_rms_sha256",
    }
    if not isinstance(value, Mapping) or set(value) != keys:
        raise ValueError("pair-interaction fit diagnostics schema changed")
    protocol = FROZEN_BILINEAR_FIT_PROTOCOL
    expected_updates = protocol.epochs * math.ceil(
        expected_row_count / protocol.batch_size
    )
    if (
        type(value["row_count"]) is not int
        or value["row_count"] != expected_row_count
    ):
        raise ValueError("pair-interaction fit row count disagrees with schedules")
    trace = value["weighted_mse_by_stage"]
    stages = ["spectral_initialization"] + [f"adam_epoch_{epoch}" for epoch in range(1, 9)]
    if (
        value["protocol_sha256"] != fit_protocol_sha256(protocol)
        or value["optimizer_updates"] != expected_updates
        or not _sha(value["feature_rms_sha256"])
        or not isinstance(trace, (list, tuple))
        or len(trace) != len(stages)
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != 2
            or row[0] != stage
            or not _float(row[1], nonnegative=True)
            for row, stage in zip(trace, stages, strict=True)
        )
    ):
        raise ValueError("pair-interaction fit diagnostics values changed")
    losses = [value["zero_weighted_mse"]] + [row[1] for row in trace]
    if any(not _float(loss, nonnegative=True) for loss in losses):
        raise ValueError("pair-interaction fit diagnostics losses changed")
    best_index = min(range(len(losses)), key=lambda index: (losses[index], index))
    selected = "zero_interaction" if best_index == 0 else trace[best_index - 1][0]
    if (
        value["spectral_weighted_mse"] != trace[0][1]
        or value["final_weighted_mse"] != trace[-1][1]
        or value["best_weighted_mse"] != losses[best_index]
        or value["selected_stage"] != selected
    ):
        raise ValueError("pair-interaction fit diagnostics are inconsistent")


def _validate_provenance(
    value: object, membership: Mapping, window_counts: Mapping[str, int]
) -> None:
    keys = {
        "pair_bias_formula", "outer_fit_groups", "inner_fit_groups",
        "bidder_class_weights_by_teacher", "row_order", "fit_diagnostics_by_kind",
    }
    class_keys = {str(code) for code in ML_BOTH_ARMS_CLASS_CODES}
    if not isinstance(value, Mapping) or set(value) != set(RUN_NAMES):
        raise ValueError("pair-interaction training provenance folds changed")
    for held in RUN_NAMES:
        row = value[held]
        teachers = {name for name in RUN_NAMES if name != held}
        expected_row_count = (
            sum(window_counts[group] for group in membership[held]["outer_fit_groups"])
            * 5
            * 6
        )
        if (
            not isinstance(row, Mapping)
            or set(row) != keys
            or row["pair_bias_formula"] != "negative_outer_fit_nested_oof_group_macro_pair_loss"
            or row["outer_fit_groups"] != membership[held]["outer_fit_groups"]
            or row["inner_fit_groups"] != membership[held]["inner_fit_groups"]
            or row["row_order"] != "run_name_then_subject_then_window_then_target_then_canonical_pair"
        ):
            raise ValueError("pair-interaction training provenance changed")
        weights = row["bidder_class_weights_by_teacher"]
        if not isinstance(weights, Mapping) or set(weights) != teachers:
            raise ValueError("pair-interaction class-weight teachers changed")
        for by_class in weights.values():
            if (
                not isinstance(by_class, Mapping)
                or set(by_class) != class_keys
                or any(not _float(weight) or weight <= 0.0 for weight in by_class.values())
            ):
                raise ValueError("pair-interaction class weights changed")
        diagnostics = row["fit_diagnostics_by_kind"]
        if not isinstance(diagnostics, Mapping) or set(diagnostics) != set(KINDS):
            raise ValueError("pair-interaction fit kinds changed")
        for result in diagnostics.values():
            _validate_diagnostics(result, expected_row_count)


def _validate_hashes(value: object, pair_bias: Mapping[str, np.ndarray]) -> None:
    if not isinstance(value, Mapping) or set(value) != {"input_trace_sha256", "models"}:
        raise ValueError("pair-interaction hash schema changed")
    models = value["models"]
    if not _sha(value["input_trace_sha256"]) or not isinstance(models, Mapping) or set(models) != {"outer", "inner", "bilinear", "pair_bias"}:
        raise ValueError("pair-interaction model hash schema changed")
    if any(
        not isinstance(models[name], Mapping)
        or set(models[name]) != set(RUN_NAMES)
        for name in ("outer", "inner", "bilinear", "pair_bias")
    ):
        raise ValueError("pair-interaction outer model hashes changed")
    if any(not _sha(digest) for digest in models["outer"].values()):
        raise ValueError("pair-interaction outer model hash is invalid")
    for held in RUN_NAMES:
        teachers = {name for name in RUN_NAMES if name != held}
        inner, bilinear = models["inner"].get(held), models["bilinear"].get(held)
        if (
            not isinstance(inner, Mapping)
            or set(inner) != teachers
            or any(not _sha(digest) for digest in inner.values())
            or not isinstance(bilinear, Mapping)
            or set(bilinear) != set(KINDS)
            or any(not _sha(digest) for digest in bilinear.values())
        ):
            raise ValueError("pair-interaction nested model hashes changed")
    expected_bias = {
        held: hashlib.sha256(
            np.ascontiguousarray(pair_bias[held], dtype="<f8").tobytes()
        ).hexdigest()
        for held in RUN_NAMES
    }
    if models["pair_bias"] != expected_bias:
        raise ValueError("pair-interaction pair-bias hash changed")


def validate_nested(unbound: Mapping) -> tuple[dict[str, float], dict[str, int]]:
    """Return recomputed metrics/counts after validating every nested field."""

    cells = _validate_cells(unbound["cell_metrics"])
    membership = _expected_membership()
    if unbound["nested_membership"] != membership:
        raise ValueError("pair-interaction nested membership changed")
    _validate_pair_contract(unbound["pair_index_contract_by_target"])
    schedules, window_counts, changes, opportunities = _validate_schedules(unbound)
    _validate_provenance(
        unbound["training_provenance_by_fold"], membership, window_counts
    )
    pair_bias_raw = unbound["pair_bias_by_fold"]
    if not isinstance(pair_bias_raw, Mapping) or set(pair_bias_raw) != set(RUN_NAMES):
        raise ValueError("pair-interaction pair-bias folds changed")
    pair_bias = {}
    for held, raw in pair_bias_raw.items():
        if (
            not isinstance(raw, list)
            or len(raw) != 5
            or any(not isinstance(row, list) or len(row) != 6 for row in raw)
            or any(not _float(value) for row in raw for value in row)
        ):
            raise ValueError("pair-interaction pair-bias values changed")
        pair_bias[held] = np.asarray(raw, dtype=np.float64)
    _validate_hashes(unbound["hashes"], pair_bias)

    arm_metrics = {
        arm: float(np.mean([cell["losses"][arm] for cell in cells])) for arm in ARMS
    }
    if not _exact_float_mapping(unbound["metrics_by_arm"], arm_metrics):
        raise ValueError("pair-interaction arm metrics disagree with cells")
    reference_arm = REFERENCE_ARM
    if unbound["reference_arm"] != reference_arm:
        raise ValueError("pair-interaction reference arm changed")
    shift_p95 = _validate_shift(
        unbound["schedule_temporal_shift"],
        schedules["learned"],
        arm_metrics[reference_arm],
    )
    run_metrics = {
        group: {
            arm: float(np.mean([cell["losses"][arm] for cell in cells if cell["group"] == group]))
            for arm in ARMS
        }
        for group in GROUPS
    }
    fold_metrics = {
        fold: {
            arm: float(np.mean([cell["losses"][arm] for cell in cells if cell["fold"] == fold]))
            for arm in ARMS
        }
        for fold in RUN_NAMES
    }
    for actual, expected, label in (
        (unbound["run_metrics"], run_metrics, "run"),
        (unbound["fold_metrics"], fold_metrics, "fold"),
    ):
        if (
            not isinstance(actual, Mapping)
            or set(actual) != set(expected)
            or any(not _exact_float_mapping(actual[key], value) for key, value in expected.items())
        ):
            raise ValueError(f"pair-interaction {label} metrics disagree with cells")
    reference = arm_metrics[reference_arm]
    gain = lambda arm: base._relative_gain(reference, arm_metrics[arm])
    learned_gain, oracle_gain = gain("learned"), gain("target_aware_oracle")
    metrics = {
        "learned_relative_gain": learned_gain,
        "oracle_relative_gain": oracle_gain,
        "identity_only_relative_gain": gain("identity_only"),
        "clock_only_relative_gain": gain("clock_only"),
        "oracle_headroom_recovery_fraction": learned_gain / oracle_gain if oracle_gain > 0 else 0.0,
        "adjacent_pair_change_fraction": changes / opportunities,
        "gain_over_identity_only": learned_gain - gain("identity_only"),
        "gain_over_clock_only": learned_gain - gain("clock_only"),
        "schedule_shift_gain_p95": shift_p95,
        "gain_over_schedule_shift_p95": learned_gain - shift_p95,
        "schedule_shift_retained_positive_gain": float(max(0.0, shift_p95) / max(abs(learned_gain), np.finfo(float).eps)),
    }
    counts = {
        "fold_wins": sum(fold_metrics[fold]["learned"] < fold_metrics[fold][reference_arm] for fold in RUN_NAMES),
        "run_wins": sum(row["learned"] < row[reference_arm] for row in run_metrics.values()),
        "cell_wins": sum(cell["losses"]["learned"] < cell["losses"][reference_arm] for cell in cells),
        "adjacent_changes": changes,
        "adjacent_change_opportunities": opportunities,
    }
    return metrics, counts


__all__ = ["validate_nested"]
