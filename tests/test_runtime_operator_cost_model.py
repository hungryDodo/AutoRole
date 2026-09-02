from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

from autorole.hardware.runtime_operator_cost_model import (
    DenseLayerSpec,
    OperatorSpec,
    ScheduleObservation,
    fit_operator_call_cost_model,
    predicted_saved_cycles,
    schedule_features,
    summarize_operator_cost_model_diagnostic,
)


ROOT = Path(__file__).resolve().parents[1]
RUNNER_SPEC = importlib.util.spec_from_file_location(
    "analyze_message_aware_operator_cost_model",
    ROOT / "scripts/hardware/analyze_message_aware_operator_cost_model.py",
)
assert RUNNER_SPEC is not None and RUNNER_SPEC.loader is not None
RUNNER = importlib.util.module_from_spec(RUNNER_SPEC)
RUNNER_SPEC.loader.exec_module(RUNNER)


def _observation(
    label: str,
    occupancy: int,
    saved_cycles: float,
    *,
    reference_cycles: float = 20_000.0,
) -> ScheduleObservation:
    return ScheduleObservation(
        operator_label=label,
        occupancy=occupancy,
        reference_batch=2,
        target_batch=4,
        reference_median_cycles=reference_cycles,
        target_median_cycles=reference_cycles - saved_cycles,
        reference_p95_cycles=reference_cycles + 100.0,
        target_p95_cycles=reference_cycles + 100.0 - saved_cycles,
    )


def test_operator_features_count_eliminated_dense_calls_and_weight_span() -> None:
    one_layer = OperatorSpec("one", (DenseLayerSpec(12, 16),))
    two_layer = OperatorSpec(
        "two", (DenseLayerSpec(12, 16), DenseLayerSpec(16, 16))
    )
    one = schedule_features(
        one_layer, occupancy=6, reference_batch=2, target_batch=4
    )
    two = schedule_features(
        two_layer, occupancy=6, reference_batch=2, target_batch=4
    )
    assert one == (1.0, math.log2(12 * 16))
    assert two == (2.0, math.log2(12 * 16) + math.log2(16 * 16))


def test_two_parameter_fit_recovers_a_known_positive_model() -> None:
    operators = {
        "small": OperatorSpec("small", (DenseLayerSpec(8, 8),)),
        "current": OperatorSpec("current", (DenseLayerSpec(12, 16),)),
        "wide": OperatorSpec("wide", (DenseLayerSpec(20, 32),)),
    }
    observations = []
    for label, operator in operators.items():
        features = schedule_features(
            operator, occupancy=4, reference_batch=2, target_batch=4
        )
        saved = 80.0 * features[0] + 40.0 * features[1]
        observations.append(_observation(label, 4, saved))
    model = fit_operator_call_cost_model(operators, observations)
    assert model.fixed_cycles_per_eliminated_call == pytest.approx(80.0)
    assert model.log_weight_span_cycles == pytest.approx(40.0)
    assert predicted_saved_cycles(
        model, operators["wide"], observations[2]
    ) == pytest.approx(observations[2].median_saved_cycles)


def test_retained_diagnostic_uses_only_pre_rule_fit_and_scores_all_ten_cells() -> None:
    frontier, _ = RUNNER._load_exact(RUNNER.FRONTIER_PATH, RUNNER.FRONTIER_SHA256)
    validation, _ = RUNNER._load_exact(
        RUNNER.VALIDATION_PATH, RUNNER.VALIDATION_SHA256
    )
    calibration_operators, calibration_rows = RUNNER._calibration_rows(frontier)
    validation_operators, validation_rows, coarse = RUNNER._validation_rows(validation)
    result = summarize_operator_cost_model_diagnostic(
        calibration_operators,
        calibration_rows,
        validation_operators,
        validation_rows,
        coarse,
    )
    assert result["decision"] == "GO_FREEZE_PROSPECTIVE_OPERATOR_COST_MODEL"
    assert result["primary_gate_passed"] is True
    assert result["model"]["held_out_refit"] is False
    assert result["model"]["fixed_cycles_per_eliminated_call"] == pytest.approx(
        83.7384645601744
    )
    assert result["model"]["log_weight_span_cycles"] == pytest.approx(
        43.82232943898046
    )
    assert result["calibration"][
        "leave_shape_out_max_absolute_error_cycles"
    ] == pytest.approx(21.080831835821527)
    assert result["validation"]["analytic_correct_cells"] == 10
    assert result["validation"]["coarse_correct_cells"] == 8
    assert result["validation"]["always_batch2_correct_cells"] == 4
    assert result["validation"][
        "reduction_mae_percentage_points"
    ] == pytest.approx(0.08993097316097867)


def test_validation_targets_cannot_change_fitted_coefficients() -> None:
    frontier, _ = RUNNER._load_exact(RUNNER.FRONTIER_PATH, RUNNER.FRONTIER_SHA256)
    validation, _ = RUNNER._load_exact(
        RUNNER.VALIDATION_PATH, RUNNER.VALIDATION_SHA256
    )
    calibration_operators, calibration_rows = RUNNER._calibration_rows(frontier)
    validation_operators, validation_rows, coarse = RUNNER._validation_rows(validation)
    baseline = summarize_operator_cost_model_diagnostic(
        calibration_operators,
        calibration_rows,
        validation_operators,
        validation_rows,
        coarse,
    )["model"]
    poisoned = tuple(
        ScheduleObservation(
            operator_label=row.operator_label,
            occupancy=row.occupancy,
            reference_batch=row.reference_batch,
            target_batch=row.target_batch,
            reference_median_cycles=row.reference_median_cycles,
            target_median_cycles=row.reference_median_cycles - 1.0,
            reference_p95_cycles=row.reference_p95_cycles,
            target_p95_cycles=row.reference_p95_cycles - 1.0,
        )
        for row in validation_rows
    )
    changed = summarize_operator_cost_model_diagnostic(
        calibration_operators,
        calibration_rows,
        validation_operators,
        poisoned,
        coarse,
    )["model"]
    assert changed == baseline


def test_runner_dry_run_is_read_only_and_marks_retrospective(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert RUNNER.main([]) == 0
    output = capsys.readouterr().out
    assert '"scientific_run": false' in output
    assert '"writes_output": false' in output
    assert '"retrospective": true' in output

