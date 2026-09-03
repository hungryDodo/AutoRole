from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.orebro_3dsen import OrebroExperiment, OrebroExperimentCondition
from autorole.data.orebro_event_features import OrebroSignalBlock
from autorole.data.orebro_event_pilot import (
    FeatureRecipe,
    exact_train_static_subset,
    simulate_acquisition_arm,
)
from autorole.data.orebro_event_pilot_config import (
    load_orebro_event_pilot_config,
    load_orebro_event_pilot_config_text,
)
from autorole.data.orebro_event_pilot_evaluation import evaluate_orebro_validation


CONFIG = "configs/tasks/orebro_native_event_feature_pilot.yaml"
RUNNER = Path("scripts/data/run_orebro_native_event_feature_pilot.py")


def _experiment(identifier: int = 1, source_cell: tuple[int, int, int] = (0, 0, 0)) -> OrebroExperiment:
    condition = OrebroExperimentCondition(
        identifier, (0.0, 0.0, 0.0), source_cell, "small", "off", "closed", "train"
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


def _blocks(identifier: int = 1) -> tuple[OrebroSignalBlock, ...]:
    rows = []
    for index, start in enumerate((0.0, 300.0, 600.0, 900.0)):
        rows.append(OrebroSignalBlock(
            experiment_id=identifier,
            block_index=index,
            start_s=start,
            end_s=start + 300.0,
            sample_count=600,
            mean_concentration=np.zeros(27),
            population_variance=np.zeros(27),
            bout_amplitudes=tuple(np.empty(0) for _ in range(27)),
        ))
    return tuple(rows)


def test_config_locks_source_split_causal_cut_and_gate() -> None:
    config = load_orebro_event_pilot_config(CONFIG)
    assert config["split"]["unopened_test_experiments"] == [4, 10]
    assert config["budgeted_control"]["action_cut"].startswith("select_nodes_before")
    changed = deepcopy(config)
    changed["gate"]["minimum_mean_gain"] = 0.0
    with pytest.raises(ValueError, match="gate changed"):
        load_orebro_event_pilot_config_text(yaml.safe_dump(changed))


def test_static_arm_never_observes_unselected_current_values() -> None:
    blocks = _blocks()
    values = np.zeros((4, 27), dtype=np.float64)
    values[:, 0] = 3.0
    baseline = simulate_acquisition_arm(
        _experiment(), blocks, values,
        arm="exact_train_static", k=4, static_subset=(0, 1, 2, 3),
        mechanism="mean_concentration",
    )
    poisoned = values.copy()
    poisoned[:, 26] = 1e9
    replay = simulate_acquisition_arm(
        _experiment(), blocks, poisoned,
        arm="exact_train_static", k=4, static_subset=(0, 1, 2, 3),
        mechanism="mean_concentration",
    )
    assert baseline["release_predicted_nodes"] == replay["release_predicted_nodes"] == [0, 0]
    assert baseline["action_sha256"] == replay["action_sha256"]
    assert baseline["work"] == replay["work"]
    assert baseline["work"]["sensing_samples"] == 4 * 600 * 27
    assert baseline["work"]["report_payload_bytes"] == 4 * 4 * 4


def test_persistent_action_uses_current_value_only_on_the_next_cut() -> None:
    blocks = _blocks()
    values = np.zeros((4, 27), dtype=np.float64)
    values[:, 0] = 1.0
    common = dict(
        arm="persistent_score_probe", k=4, static_subset=(0, 1, 2, 3),
        cache_decay=1.0, probe_count=1, mechanism="mean_concentration",
    )
    baseline = simulate_acquisition_arm(_experiment(), blocks, values, **common)
    poisoned = values.copy()
    # Node 4 is first probed at block 1. Its current value cannot alter block-1 action,
    # but may alter the exploitation choice at block 2.
    poisoned[1, 4] = 100.0
    replay = simulate_acquisition_arm(_experiment(), blocks, poisoned, **common)
    assert baseline["release_selected_nodes"][0] != replay["release_selected_nodes"][0]
    # Release starts at block 2; the difference is therefore exactly next-cut, not same-cut.
    assert baseline["release_selected_nodes"][0] == [0, 1, 2, 5]
    assert 4 in replay["release_selected_nodes"][0]


def test_exact_static_search_contains_the_unique_training_target() -> None:
    experiment = _experiment()
    blocks = _blocks()
    values = np.zeros((4, 27), dtype=np.float64)
    values[2:, 0] = 10.0
    subset = exact_train_static_subset(
        (experiment,), {1: blocks}, {1: values}, k=4, batch_size=128
    )
    assert 0 in subset


def test_feature_recipe_identity_is_deterministic() -> None:
    recipe = FeatureRecipe("bout_frequency", 300, 0.1, 0.5)
    assert recipe.identity == "bout_frequency:w300:b0.1:v0.5"


def _case(identifier: int, loss: float, *, compute: int = 100) -> dict:
    return {
        "experiment_id": identifier,
        "mean_grid_error": loss,
        "work": {
            "sensing_samples": 1000,
            "report_payload_bytes": 100,
            "compute_proxy_ops": compute,
        },
    }


def _arm(arm: str, recipe: str, losses: tuple[float, float]) -> dict:
    cases = [_case(5, losses[0]), _case(7, losses[1])]
    return {
        "arm": arm,
        "partition": "validation",
        "recipe_id": recipe,
        "recipe": {"window_seconds": 300},
        "reporter_budget": 4,
        "mean_grid_error": float(np.mean(losses)),
        "experiments": cases,
    }


def test_gate_uses_casewise_whole_controls_and_finite_zero_reference() -> None:
    candidate = _arm("persistent_score_probe", "candidate", (0.5, 0.1))
    candidate_train = {**candidate, "mean_grid_error": 0.25}
    controls = [
        _arm("exact_train_static", "a", (1.0, 0.0)),
        _arm("round_robin_cache", "a", (0.8, 1.0)),
        _arm("exact_train_static", "candidate", (0.9, 0.9)),
        _arm("round_robin_cache", "candidate", (0.8, 0.8)),
    ]
    full = [{
        "partition": "validation",
        "recipe_id": "all-current",
        "mean_grid_error": 0.2,
    }]
    gate = load_orebro_event_pilot_config(CONFIG)["gate"]
    result = evaluate_orebro_validation(
        candidate_train, candidate, [*controls, candidate], full, gate
    )
    assert [row["reference_arm"] for row in result["validation_reference_comparisons"]] == [
        "round_robin_cache", "exact_train_static"
    ]
    assert result["validation_reference_comparisons"][1]["gain"] == -1.0
    assert np.all(np.isfinite(result["gate"]["per_experiment_gains"]))
    assert result["gate"]["decision"] == "STOP_OR_REWORK"


def test_runner_dry_run_exposes_parallel_matrix_without_opening_data() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER), "--config", CONFIG, "--dry-run"],
        check=True,
        text=True,
        capture_output=True,
    )
    result = json.loads(completed.stdout)
    assert result["ready"] is True
    assert result["scientific_run"] is False
    assert result["writes_output"] is False
    assert len(result["parallel_feature_mechanisms"]) == 4
    assert result["test_experiments_opened"] is False
