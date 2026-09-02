from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
import statistics
from typing import Any


MATERIAL_REDUCTION_FRACTION = 0.02
MAX_VALIDATION_MAE_PERCENTAGE_POINTS = 0.75
MAX_LEAVE_SHAPE_OUT_ERROR_CYCLES = 64.0


@dataclass(frozen=True)
class DenseLayerSpec:
    input_dim: int
    output_dim: int

    def __post_init__(self) -> None:
        if self.input_dim <= 0 or self.output_dim <= 0:
            raise ValueError("dense layer dimensions must be positive")

    @property
    def weight_elements(self) -> int:
        return self.input_dim * self.output_dim


@dataclass(frozen=True)
class OperatorSpec:
    label: str
    layers: tuple[DenseLayerSpec, ...]

    def __post_init__(self) -> None:
        if not self.label or not self.label.replace("_", "").isalnum():
            raise ValueError("operator label must be alphanumeric/underscore")
        if not self.layers:
            raise ValueError("operator must contain at least one dense layer")


@dataclass(frozen=True)
class ScheduleObservation:
    operator_label: str
    occupancy: int
    reference_batch: int
    target_batch: int
    reference_median_cycles: float
    target_median_cycles: float
    reference_p95_cycles: float
    target_p95_cycles: float

    def __post_init__(self) -> None:
        if not self.operator_label:
            raise ValueError("observation requires an operator label")
        if self.occupancy <= 0:
            raise ValueError("observation occupancy must be positive")
        if not (0 < self.reference_batch < self.target_batch):
            raise ValueError("observation requires increasing positive batch sizes")
        values = (
            self.reference_median_cycles,
            self.target_median_cycles,
            self.reference_p95_cycles,
            self.target_p95_cycles,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("cycle observations must be finite and positive")

    @property
    def median_saved_cycles(self) -> float:
        return self.reference_median_cycles - self.target_median_cycles


@dataclass(frozen=True)
class OperatorCallCostModel:
    fixed_cycles_per_eliminated_call: float
    log_weight_span_cycles: float

    def __post_init__(self) -> None:
        values = (
            self.fixed_cycles_per_eliminated_call,
            self.log_weight_span_cycles,
        )
        if any(not math.isfinite(value) or value <= 0 for value in values):
            raise ValueError("cost-model coefficients must be finite and positive")


def schedule_features(
    operator: OperatorSpec,
    *,
    occupancy: int,
    reference_batch: int,
    target_batch: int,
) -> tuple[float, float]:
    if occupancy <= 0 or not (0 < reference_batch < target_batch):
        raise ValueError("invalid schedule feature request")
    reference_calls = math.ceil(occupancy / reference_batch)
    target_calls = math.ceil(occupancy / target_batch)
    eliminated_per_layer = reference_calls - target_calls
    if eliminated_per_layer < 0:
        raise ValueError("target schedule cannot increase the call count")
    eliminated_calls = float(eliminated_per_layer * len(operator.layers))
    log_weight_span = float(
        eliminated_per_layer
        * sum(math.log2(layer.weight_elements) for layer in operator.layers)
    )
    return eliminated_calls, log_weight_span


def _solve_two_parameter_least_squares(
    rows: Sequence[tuple[float, float, float]],
) -> OperatorCallCostModel:
    if len(rows) < 2:
        raise ValueError("at least two calibration rows are required")
    xx = xy = yy = xz = yz = 0.0
    for feature_x, feature_y, target in rows:
        if not all(math.isfinite(value) for value in (feature_x, feature_y, target)):
            raise ValueError("calibration rows must be finite")
        xx += feature_x * feature_x
        xy += feature_x * feature_y
        yy += feature_y * feature_y
        xz += feature_x * target
        yz += feature_y * target
    determinant = xx * yy - xy * xy
    if determinant <= 0:
        raise ValueError("calibration design is rank deficient")
    fixed = (xz * yy - yz * xy) / determinant
    span = (yz * xx - xz * xy) / determinant
    return OperatorCallCostModel(fixed, span)


def fit_operator_call_cost_model(
    operators: Mapping[str, OperatorSpec],
    observations: Sequence[ScheduleObservation],
) -> OperatorCallCostModel:
    if not observations:
        raise ValueError("cost-model calibration cannot be empty")
    rows: list[tuple[float, float, float]] = []
    seen: set[tuple[str, int]] = set()
    for observation in observations:
        key = (observation.operator_label, observation.occupancy)
        if key in seen:
            raise ValueError("duplicate calibration observation")
        seen.add(key)
        try:
            operator = operators[observation.operator_label]
        except KeyError as error:
            raise ValueError("calibration observation has no operator spec") from error
        features = schedule_features(
            operator,
            occupancy=observation.occupancy,
            reference_batch=observation.reference_batch,
            target_batch=observation.target_batch,
        )
        if features[0] <= 0:
            raise ValueError("calibration must eliminate at least one kernel call")
        rows.append((*features, observation.median_saved_cycles))
    return _solve_two_parameter_least_squares(rows)


def predicted_saved_cycles(
    model: OperatorCallCostModel,
    operator: OperatorSpec,
    observation: ScheduleObservation,
) -> float:
    fixed_calls, log_span = schedule_features(
        operator,
        occupancy=observation.occupancy,
        reference_batch=observation.reference_batch,
        target_batch=observation.target_batch,
    )
    return (
        model.fixed_cycles_per_eliminated_call * fixed_calls
        + model.log_weight_span_cycles * log_span
    )


def _reduction(saved_cycles: float, reference_cycles: float) -> float:
    return saved_cycles / reference_cycles


def _leave_shape_out_errors(
    operators: Mapping[str, OperatorSpec],
    observations: Sequence[ScheduleObservation],
) -> dict[str, float]:
    labels = tuple(sorted(operators))
    if len(labels) < 3:
        raise ValueError("leave-shape-out diagnostic requires at least three operators")
    errors: dict[str, float] = {}
    for label in labels:
        training = tuple(row for row in observations if row.operator_label != label)
        held_out = tuple(row for row in observations if row.operator_label == label)
        if not held_out:
            raise ValueError("each calibration operator requires observations")
        model = fit_operator_call_cost_model(operators, training)
        errors[label] = max(
            abs(
                predicted_saved_cycles(model, operators[label], row)
                - row.median_saved_cycles
            )
            for row in held_out
        )
    return errors


def summarize_operator_cost_model_diagnostic(
    calibration_operators: Mapping[str, OperatorSpec],
    calibration_observations: Sequence[ScheduleObservation],
    validation_operators: Mapping[str, OperatorSpec],
    validation_observations: Sequence[ScheduleObservation],
    coarse_selected_batches: Mapping[tuple[str, int], int],
) -> dict[str, Any]:
    calibration_rows = tuple(calibration_observations)
    validation_rows = tuple(validation_observations)
    if len(calibration_operators) != 3 or len(calibration_rows) != 6:
        raise ValueError("diagnostic requires three operators and six calibration rows")
    if len(validation_operators) != 5 or len(validation_rows) != 10:
        raise ValueError("diagnostic requires five operators and ten validation rows")
    expected_keys = {
        (row.operator_label, row.occupancy) for row in validation_rows
    }
    if len(expected_keys) != len(validation_rows):
        raise ValueError("validation rows must have unique operator/occupancy keys")
    if set(coarse_selected_batches) != expected_keys:
        raise ValueError("coarse decisions do not match validation rows")

    model = fit_operator_call_cost_model(calibration_operators, calibration_rows)
    leave_out = _leave_shape_out_errors(calibration_operators, calibration_rows)
    validation: list[dict[str, Any]] = []
    reduction_errors_pp: list[float] = []
    analytic_correct: list[bool] = []
    coarse_correct: list[bool] = []
    always_batch2_correct: list[bool] = []
    for row in sorted(
        validation_rows, key=lambda item: (item.operator_label, item.occupancy)
    ):
        operator = validation_operators[row.operator_label]
        saved = predicted_saved_cycles(model, operator, row)
        predicted_median = _reduction(saved, row.reference_median_cycles)
        predicted_p95 = _reduction(saved, row.reference_p95_cycles)
        actual_median = _reduction(
            row.reference_median_cycles - row.target_median_cycles,
            row.reference_median_cycles,
        )
        actual_p95 = _reduction(
            row.reference_p95_cycles - row.target_p95_cycles,
            row.reference_p95_cycles,
        )
        predicted_material = (
            predicted_median >= MATERIAL_REDUCTION_FRACTION
            and predicted_p95 >= MATERIAL_REDUCTION_FRACTION
        )
        actual_material = (
            actual_median >= MATERIAL_REDUCTION_FRACTION
            and actual_p95 >= MATERIAL_REDUCTION_FRACTION
        )
        analytic_correct.append(predicted_material == actual_material)
        coarse_material = coarse_selected_batches[(row.operator_label, row.occupancy)] == 4
        coarse_correct.append(coarse_material == actual_material)
        always_batch2_correct.append(not actual_material)
        reduction_errors_pp.extend(
            (
                abs(predicted_median - actual_median) * 100.0,
                abs(predicted_p95 - actual_p95) * 100.0,
            )
        )
        validation.append(
            {
                "operator_label": row.operator_label,
                "occupancy": row.occupancy,
                "layer_count": len(operator.layers),
                "predicted_saved_cycles": saved,
                "predicted_median_reduction_fraction": predicted_median,
                "actual_median_reduction_fraction": actual_median,
                "predicted_p95_reduction_fraction": predicted_p95,
                "actual_p95_reduction_fraction": actual_p95,
                "predicted_material": predicted_material,
                "actual_material": actual_material,
                "analytic_decision_correct": predicted_material == actual_material,
                "coarse_selected_batch": coarse_selected_batches[
                    (row.operator_label, row.occupancy)
                ],
                "coarse_decision_correct": coarse_material == actual_material,
            }
        )

    mae_pp = statistics.fmean(reduction_errors_pp)
    gates = {
        "positive_two_parameter_coefficients": True,
        "leave_shape_out_max_absolute_error_at_most_64_cycles": (
            max(leave_out.values()) <= MAX_LEAVE_SHAPE_OUT_ERROR_CYCLES
        ),
        "all_ten_validation_decisions_correct": all(analytic_correct),
        "validation_reduction_mae_at_most_0_75_percentage_points": (
            mae_pp <= MAX_VALIDATION_MAE_PERCENTAGE_POINTS
        ),
    }
    passed = all(gates.values())
    return {
        "model": {
            "formula": (
                "saved_cycles = fixed_cycles_per_eliminated_call * eliminated_calls "
                "+ log_weight_span_cycles * sum_eliminated_log2(weight_elements)"
            ),
            "fixed_cycles_per_eliminated_call": (
                model.fixed_cycles_per_eliminated_call
            ),
            "log_weight_span_cycles": model.log_weight_span_cycles,
            "fit_source": "pre_rule_two_layer_batch4_frontier_only",
            "held_out_refit": False,
        },
        "calibration": {
            "operator_count": len(calibration_operators),
            "observation_count": len(calibration_rows),
            "leave_shape_out_max_absolute_error_cycles": max(leave_out.values()),
            "leave_shape_out_errors_cycles": leave_out,
        },
        "validation": {
            "operator_count": len(validation_operators),
            "observation_count": len(validation_rows),
            "analytic_correct_cells": sum(analytic_correct),
            "coarse_correct_cells": sum(coarse_correct),
            "always_batch2_correct_cells": sum(always_batch2_correct),
            "reduction_mae_percentage_points": mae_pp,
            "rows": validation,
        },
        "gates": gates,
        "primary_gate_passed": passed,
        "decision": (
            "GO_FREEZE_PROSPECTIVE_OPERATOR_COST_MODEL"
            if passed
            else "REJECT_OPERATOR_COST_MODEL"
        ),
        "interpretation_boundary": (
            "Retrospective mechanism diagnostic on already-inspected held-out cells; "
            "not prospective schedule evidence or a compiler/runtime performance claim."
        ),
    }


__all__ = [
    "DenseLayerSpec",
    "MATERIAL_REDUCTION_FRACTION",
    "MAX_LEAVE_SHAPE_OUT_ERROR_CYCLES",
    "MAX_VALIDATION_MAE_PERCENTAGE_POINTS",
    "OperatorCallCostModel",
    "OperatorSpec",
    "ScheduleObservation",
    "fit_operator_call_cost_model",
    "predicted_saved_cycles",
    "schedule_features",
    "summarize_operator_cost_model_diagnostic",
]
