from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.orebro_3dsen import OrebroExperiment, OrebroExperimentCondition
from autorole.data.orebro_event_features import OrebroSignalBlock
from autorole.data.orebro_event_pilot import GRID_COORDINATES
from autorole.data.orebro_spatial_calibration import (
    apply_orebro_feature_calibration,
    fit_orebro_feature_calibration,
)
from autorole.data.orebro_spatial_likelihood_config import (
    load_orebro_spatial_likelihood_config,
    load_orebro_spatial_likelihood_config_text,
)
from autorole.data.orebro_spatial_likelihood_evaluation import (
    evaluate_orebro_spatial_likelihood,
)
from autorole.data.orebro_spatial_likelihood_models import (
    CandidateSpec,
    candidate_predictions,
    candidate_specs,
    control_specs,
    control_predictions,
    exact_source_balanced_static_subset,
    source_cell_balanced_error,
)
from autorole.data.spatial_rank_likelihood import RankLikelihoodSpec, fit_rank_likelihood


CONFIG = "configs/tasks/orebro_spatial_likelihood_root_cause.yaml"
RUNNER = Path("scripts/data/run_orebro_spatial_likelihood_root_cause.py")


def _experiment(
    identifier: int,
    source_cell: tuple[int, int, int],
    *,
    partition: str = "train",
) -> OrebroExperiment:
    condition = OrebroExperimentCondition(
        identifier, (0.0, 0.0, 0.0), source_cell,
        "small", "off", "closed", partition,
    )
    return OrebroExperiment(
        condition=condition,
        timestamps_s=np.asarray([0.0]),
        concentration_ppm=np.zeros((1, 27), dtype=np.float32),
        temperature_deg_c=np.zeros((1, 4), dtype=np.float32),
        humidity_percent=np.zeros((1, 4), dtype=np.float32),
        wind_direction_deg=np.zeros(1, dtype=np.float32),
        wind_speed_m_s=np.zeros(1, dtype=np.float32),
        protocol_phase=np.zeros(1, dtype=np.int8),
    )


def _blocks(identifier: int) -> tuple[OrebroSignalBlock, ...]:
    return tuple(
        OrebroSignalBlock(
            experiment_id=identifier,
            block_index=index,
            start_s=start,
            end_s=start + 300.0,
            sample_count=600,
            mean_concentration=np.zeros(27),
            population_variance=np.zeros(27),
            bout_amplitudes=tuple(np.empty(0) for _ in range(27)),
        )
        for index, start in enumerate((0.0, 300.0, 600.0, 900.0))
    )


def test_config_locks_parallel_mechanisms_split_and_information_cut() -> None:
    config = load_orebro_spatial_likelihood_config(CONFIG)
    assert config["matrix"]["expected_candidate_specs"] == 216
    assert config["split"]["unopened_test_experiments"] == [4, 10]
    assert config["information_cut"]["forbidden"][0] == "current_unreported_values"
    changed = deepcopy(config)
    changed["selection"]["per_case_hindsight_envelope_is_diagnostic_only"] = False
    with pytest.raises(ValueError, match="selection changed"):
        load_orebro_spatial_likelihood_config_text(yaml.safe_dump(changed))


def test_parallel_rosters_are_complete_unique_and_deterministic() -> None:
    candidates = candidate_specs()
    controls = control_specs()
    assert len(candidates) == len({row.identity for row in candidates}) == 216
    assert len(controls) == len({row.identity for row in controls}) == 48
    assert candidates[0].identity.startswith("mean_concentration:w30:k4:raw")


def test_calibration_uses_only_named_training_baseline_rows() -> None:
    train = _experiment(1, (0, 0, 0))
    held = _experiment(2, (2, 2, 2))
    blocks = {1: _blocks(1), 2: _blocks(2)}
    base = np.tile(np.arange(27, dtype=np.float64), (4, 1))
    values = {1: base.copy(), 2: np.full((4, 27), 10.0)}
    first = fit_orebro_feature_calibration(
        (train,), blocks, values, kind="baseline_tail",
        baseline_end_s=600.0, minimum_scale=1.0e-9, robust_z_clip=20.0,
    )
    poisoned = {**values, 2: np.full((4, 27), 1.0e12)}
    second = fit_orebro_feature_calibration(
        (train,), blocks, poisoned, kind="baseline_tail",
        baseline_end_s=600.0, minimum_scale=1.0e-9, robust_z_clip=20.0,
    )
    assert first.model_sha256 == second.model_sha256
    transformed = apply_orebro_feature_calibration(values[2], first)
    assert transformed.shape == (4, 27)
    assert np.all(np.isfinite(transformed))
    assert held.condition.experiment_id not in (train.condition.experiment_id,)


def test_current_candidate_cannot_read_an_unreported_current_node() -> None:
    targets = np.asarray([0, 2, 6, 8, 18, 20, 24, 26])
    rows = np.asarray([
        4.0 - np.linalg.norm(GRID_COORDINATES - GRID_COORDINATES[target], axis=1)
        for target in targets
    ])
    model = fit_rank_likelihood(
        rows, targets, GRID_COORDINATES, RankLikelihoodSpec(polynomial_degree=2)
    )
    spec = CandidateSpec(
        "mean_concentration", 300, 4, "raw", "rank_distance_d2", "current"
    )
    observed = np.tile(np.arange(27, dtype=np.float64), (8, 1))
    baseline = candidate_predictions(observed, spec, model)
    poisoned = observed.copy()
    poisoned[0, 26] = 1.0e12  # step zero reports only nodes 0..3
    replay = candidate_predictions(poisoned, spec, model)
    assert np.array_equal(baseline, replay)


def test_source_cell_balancing_does_not_count_repeated_location_as_new_coverage() -> None:
    experiments = (
        _experiment(1, (1, 0, 1)),
        _experiment(2, (1, 0, 1)),
        _experiment(3, (2, 1, 0)),
    )
    error = source_cell_balanced_error(experiments, {1: 0.0, 2: 2.0, 3: 3.0})
    assert error == pytest.approx(2.0)


def test_exact_static_subset_is_fit_without_held_labels() -> None:
    left = _experiment(1, (0, 0, 0))
    right = _experiment(2, (2, 2, 2))
    blocks = {1: _blocks(1), 2: _blocks(2)}
    values = {1: np.zeros((4, 27)), 2: np.zeros((4, 27))}
    values[1][2:, 0] = 10.0
    values[2][2:, 26] = 10.0
    subset = exact_source_balanced_static_subset(
        (left, right), blocks, values, k=4, batch_size=128
    )
    assert 0 in subset and 26 in subset


def test_weighted_grid_control_returns_a_global_reporter_node() -> None:
    spec = next(
        row for row in control_specs()
        if row.arm == "round_robin_current_weighted_grid"
        and row.window_seconds == 300 and row.reporter_budget == 4
    )
    values = np.zeros((2, 27), dtype=np.float64)
    # Step one reports global nodes 4..7.  The weighted-grid helper returns a
    # local offset, which must be mapped back into that reporter roster.
    values[1, 7] = 100.0
    predictions = control_predictions(values, spec, static_subset=None)
    assert predictions[1] in (4, 5, 6, 7)
    assert predictions[1] == 7


def _case(identifier: int, loss: float, compute: int) -> dict[str, object]:
    return {
        "experiment_id": identifier,
        "mean_grid_error": loss,
        "exact_cell_accuracy": 0.0,
        "early_release_mean_grid_error": loss,
        "late_release_mean_grid_error": loss,
        "modal_prediction_cell": [0, 0, 0],
        "target_cell": [1, 1, 1],
        "source_strength": "small",
        "artificial_airflow": "off",
        "work": {
            "sensing_samples": 1000,
            "report_payload_bytes": 100,
            "compute_proxy_ops": compute,
        },
    }


def _matrix_row(spec: object, loss: float, compute: int) -> dict[str, object]:
    cases = [_case(5, loss, compute // 2), _case(7, loss, compute // 2)]
    return {
        "identity": spec.identity,
        "spec": asdict(spec),
        "source_cell_balanced_mean_grid_error": loss,
        "equal_experiment_mean_grid_error": loss,
        "mean_exact_cell_accuracy": 0.0,
        "mean_early_release_grid_error": loss,
        "mean_late_release_grid_error": loss,
        "experiments": cases,
        "work": {
            "sensing_samples": 2000,
            "report_payload_bytes": 200,
            "compute_proxy_ops": compute,
        },
    }


def test_gate_selects_once_on_cross_fit_and_uses_one_whole_validation_reference() -> None:
    candidates = candidate_specs()
    controls = control_specs()
    cross_candidates = [
        _matrix_row(spec, 0.5 if index == 0 else 0.8, 100)
        for index, spec in enumerate(candidates)
    ]
    cross_controls = [_matrix_row(spec, 1.0, 100) for spec in controls]
    validation_candidates = [
        _matrix_row(spec, 0.4 if index == 0 else 0.9, 100)
        for index, spec in enumerate(candidates)
    ]
    validation_controls = [_matrix_row(spec, 1.0, 100) for spec in controls]
    result = evaluate_orebro_spatial_likelihood(
        cross_candidates,
        cross_controls,
        validation_candidates,
        validation_controls,
        load_orebro_spatial_likelihood_config(CONFIG)["gate"],
    )
    assert result["gate"]["decision"] == "PASS"
    assert result["selected_candidate_identity"] == candidates[0].identity
    assert result["gate"]["cross_fit_gain"] == pytest.approx(0.5)
    assert result["gate"]["consumed_validation_mean_gain"] == pytest.approx(0.6)
    references = {result["selected_reference_identity"]}
    references.update({result["selected_reference_validation"]["identity"]})
    assert len(references) == 1
    assert result["root_cause"]["casewise_hindsight_envelope"]["diagnostic_only"]


def test_evaluation_rejects_missing_parallel_mechanism() -> None:
    candidates = candidate_specs()
    controls = control_specs()
    with pytest.raises(ValueError, match="incomplete"):
        evaluate_orebro_spatial_likelihood(
            [_matrix_row(spec, 0.5, 100) for spec in candidates[:-1]],
            [_matrix_row(spec, 1.0, 100) for spec in controls],
            [_matrix_row(spec, 0.5, 100) for spec in candidates],
            [_matrix_row(spec, 1.0, 100) for spec in controls],
            load_orebro_spatial_likelihood_config(CONFIG)["gate"],
        )


def test_runner_dry_run_exposes_parallel_root_cause_axes_without_data() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--config", CONFIG],
        check=True,
        text=True,
        capture_output=True,
    )
    result = json.loads(completed.stdout)
    assert result["ready"] is True
    assert result["scientific_run"] is False
    assert result["writes_output"] is False
    assert result["candidate_specs"] == 216
    assert len(result["parallel_root_cause_axes"]) == 6
    assert result["test_experiments_opened"] is False
