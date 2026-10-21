from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import yaml

from autorole.data.spatial_event_task import PreparedSpatialSource
from autorole.data.spatial_event_temporal_root_cause_config import (
    ARMS,
    validate_temporal_root_cause_config,
)
from autorole.data.spatial_event_temporal_root_cause_train import (
    run_temporal_root_cause_train,
)


def test_shared_effective_cells_malformed_behavior():
    from autorole.data import (
        spatial_event_predictive_config as predictive,
        spatial_event_temporal_root_cause_config as root,
        spatial_event_temporal_summary_validation_config as summary,
    )

    assert root._cells is summary._cells is predictive._cells
    row = {'density': 4, 'budget_id': 'b', 'expected_k': '2'}
    assert predictive._cells([row]) == (('4', 'b', 2),)
    malformed = [{'density': 'a', 'budget_id': 'b', 'expected_k': 'bad'}]
    for value in (None, {}, [None], [{}], malformed):
        assert predictive._cells(value) == ()


ROOT = Path(__file__).resolve().parents[1]
CONFIG = yaml.safe_load((
    ROOT / "configs/tasks/spatial_event_temporal_root_cause_train.yaml"
).read_text())
BASE = yaml.safe_load((
    ROOT / "configs/tasks/spatial_event_finite_hop_pilot.yaml"
).read_text())
TASK = yaml.safe_load((
    ROOT / "configs/tasks/spatial_event_opportunity_pilot.yaml"
).read_text())


def _source() -> PreparedSpatialSource:
    nodes, train_steps, tune_placeholder = 41, 400, 80
    rng = np.random.default_rng(10)
    coords = rng.normal(size=(nodes, 2)) * 20.0
    raw = np.zeros((train_steps, nodes), dtype=np.float64)
    noise = rng.normal(scale=0.6, size=raw.shape)
    for step in range(1, train_steps):
        raw[step] = 0.62 * raw[step - 1] + noise[step]
    available = np.ones_like(raw, dtype=bool)
    available[::37, ::9] = False
    raw[~available] = 0.0
    return PreparedSpatialSource(
        source_id="freiburg_weather", channel="Ta_deg_C",
        node_ids=tuple(f"node-{node}" for node in range(nodes)),
        source_node_indices=tuple(range(nodes)), coords_xy=coords,
        native_background=np.zeros((tune_placeholder, nodes)),
        resampled_background=np.zeros((tune_placeholder, nodes)),
        availability=np.ones((tune_placeholder, nodes), dtype=bool),
        train_pair_availability_rate=np.mean(available, axis=0),
        train_innovation_pools=tuple(raw[:, node] for node in range(nodes)),
        validation_steps=np.arange(tune_placeholder), sigma_m=12.0,
        calibration={"fixture": True}, native_change={"admission_eligible": False},
        train_raw_innovations=raw, train_pair_available=available,
        train_innovation_steps=np.arange(train_steps),
    )


def test_config_freezes_parallel_mechanisms_decoders_and_train_only_boundary() -> None:
    value = validate_temporal_root_cause_config(CONFIG)
    assert value["paired_matrix"]["expected_arm_rows"] == 1680
    assert len(ARMS) == 14
    assert value["data_semantics"]["outer_split"] == "train_only"
    assert value["data_semantics"]["calibration_fraction"] == {
        "numerator": 4, "denominator": 5,
    }
    assert value["boundaries"]["validation_or_test_used"] is False

    changed = copy.deepcopy(value)
    changed["mechanisms"]["roster"] = changed["mechanisms"]["roster"][:-1]
    with pytest.raises(ValueError, match="mechanism roster"):
        validate_temporal_root_cause_config(changed)
    changed = copy.deepcopy(value)
    changed["gate"]["minimum_mean_task_gain"] = 0.0
    with pytest.raises(ValueError, match="decision gate"):
        validate_temporal_root_cause_config(changed)


@pytest.fixture(scope="module")
def result() -> dict:
    return run_temporal_root_cause_train(_source(), CONFIG, BASE, TASK)


def test_matrix_runs_every_mechanism_and_decoder_on_identical_cases(result: dict) -> None:
    assert result["case_group_count"] == 120
    assert result["arm_row_count"] == 1680
    assert result["native_train_values_used"] is True
    assert result["native_validation_values_used"] is False
    assert result["test_partition_used"] is False
    grouped = {}
    for row in result["arm_rows"]:
        key = (row["density"], row["budget_id"], row["phase_offset"], row["event_seed"])
        grouped.setdefault(key, set()).add(row["arm"])
    assert len(grouped) == 120
    assert all(arms == set(ARMS) for arms in grouped.values())
    denominators = {}
    for row in result["arm_rows"]:
        key = (row["density"], row["budget_id"], row["phase_offset"], row["event_seed"])
        denominators.setdefault(key, set()).add(row["active_target_steps"])
    assert all(len(values) == 1 for values in denominators.values())
    assert all(next(iter(values)) > 0 for values in denominators.values())


def test_result_reports_data_mechanism_decoder_and_work_root_causes(result: dict) -> None:
    assert len(result["mechanism_summaries"]) == 5
    assert set(result["root_cause"]) == {
        "contiguous_minus_iid_ewma_mean_gain_points",
        "contiguous_minus_iid_false_activation_rate",
        "combined_minus_ewma_mean_gain_points",
        "combined_minus_ewma_phase_zero_gain_points",
        "fir_minus_ewma_mean_gain_points",
        "ar1_cusum_minus_ewma_mean_gain_points",
        "raw_moment_minus_best_static_round_mean_gain",
        "best_contiguous_minus_best_static_round",
    }
    for summary in result["mechanism_summaries"]:
        assert len(summary["phase_rows"]) == 8
        assert len(summary["seed_rows"]) == 5
        assert len(summary["cell_rows"]) == 3
        assert summary["frame_nonincrease_case_count"] <= 120
        assert summary["listen_nonincrease_case_count"] <= 120
        assert np.isfinite(summary["mean_task_gain_vs_static_or_round"])
    assert result["decision"] in {
        "SELECT_CONTIGUOUS_MECHANISM_FOR_CONSUMED_VALIDATION_REPLAY",
        "CONTIGUOUS_SEMANTICS_IMPROVED_MECHANISM_BUT_GATE_FAILED",
        "TEMPORAL_MECHANISMS_FAIL_PIVOT_NATIVE_OREBRO_EVENT_TASK",
    }


def test_cli_is_nonwriting_without_actual() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_spatial_event_temporal_root_cause_train.py"],
        cwd=ROOT, check=True, text=True, capture_output=True,
    )
    row = json.loads(completed.stdout)
    assert row["ready"] is True
    assert row["scientific_run"] is False
    assert row["writes_output"] is False
    assert row["validation_or_test_used"] is False
