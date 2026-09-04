from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_joint_fault_config import (
    CAUSAL_DIAGNOSTICS,
    MECHANISMS,
    PRIVILEGED_DIAGNOSTICS,
    REPORT_LIMITED,
    load_joint_fault_config,
    load_joint_fault_config_text,
)
from autorole.data.battledim_joint_fault_metrics import (
    FaultCase,
    FaultInterval,
    SignalTrace,
    evaluate_trace,
)
from autorole.data.battledim_joint_fault_signal import (
    FaultModels,
    build_fault_case,
    mechanism_trace,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_joint_fault_signal_matrix.yaml"


def _models(nodes: int, *, season: int = 4) -> FaultModels:
    matrix = np.ones((nodes, nodes), dtype=np.float64)
    np.fill_diagonal(matrix, np.inf)
    peers = np.asarray(
        [[(node + offset) % nodes for offset in range(1, 4)] for node in range(nodes)],
        dtype=np.int16,
    )
    return FaultModels(
        season_steps=season,
        local_center=np.zeros(nodes),
        local_scale=np.ones(nodes),
        pairwise_center=np.zeros((nodes, nodes)),
        pairwise_scale=matrix,
        pairwise_intercept=np.zeros((nodes, nodes)),
        pairwise_slope=np.ones((nodes, nodes)),
        hydraulic_peers=peers,
        predictive_peers=peers[:, ::-1],
    )


def _case(values: np.ndarray, labels: np.ndarray, intervals: tuple[FaultInterval, ...]) -> FaultCase:
    values = np.asarray(values, dtype=np.float64)
    labels = np.asarray(labels, dtype=bool)
    return FaultCase(
        case_id="case",
        seed=7,
        severity_train_scale=1.0,
        partition_start=4,
        partition_stop=len(values),
        corrupt_pressure=values,
        labels=labels,
        intervals=intervals,
        tape_sha256="0" * 64,
    )


def test_config_freezes_parallel_mechanisms_and_consumed_boundary() -> None:
    config = load_joint_fault_config(CONFIG)

    assert tuple(config["mechanisms"]["roster"]) == MECHANISMS
    assert tuple(config["mechanisms"]["report_limited"]) == REPORT_LIMITED
    assert tuple(config["mechanisms"]["causal_diagnostics"]) == CAUSAL_DIAGNOSTICS
    assert tuple(config["mechanisms"]["privileged_diagnostics"]) == PRIVILEGED_DIAGNOSTICS
    assert len(config["fault_tapes"]["fit_cases"]) == 2
    assert len(config["fault_tapes"]["validation_cases"]) == 6
    assert config["boundaries"]["validation_already_consumed"]
    assert not config["boundaries"]["evaluation_2019_opened"]


def test_config_rejects_fault_seed_information_cut_or_2019_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="case value changed"):
        load_joint_fault_config_text(text.replace("seed: 74101", "seed: false"))
    with pytest.raises(ValueError, match="mechanisms changed"):
        load_joint_fault_config_text(
            text.replace("own_current_value_plus_neighbor_values_through_previous_step", "current")
        )
    with pytest.raises(ValueError, match="split changed"):
        load_joint_fault_config_text(
            text.replace("evaluation_2019_opened: false", "evaluation_2019_opened: true", 1)
        )


def test_fault_tape_is_deterministic_nonoverlapping_and_changes_only_labeled_cells() -> None:
    nodes, steps = 6, 180
    time = np.arange(steps, dtype=np.float64)
    pressure = np.stack([time * 0.01 + node for node in range(nodes)], axis=1)
    models = _models(nodes)
    kwargs = dict(
        partition_start=20,
        partition_stop=170,
        duration_steps=8,
        recovery_steps=4,
        prefix_steps=5,
        suffix_steps=5,
    )
    spec = {"case_id": "x", "seed": 19, "severity_train_scale": 1.0}

    first = build_fault_case(pressure, models, spec, **kwargs)
    second = build_fault_case(pressure, models, spec, **kwargs)

    assert first.tape_sha256 == second.tape_sha256
    np.testing.assert_array_equal(first.corrupt_pressure, second.corrupt_pressure)
    assert {row.family for row in first.intervals} == {"bias", "drift", "stuck"}
    assert len({row.node for row in first.intervals}) == nodes
    assert all(
        left.recovery_stop_step_exclusive <= right.start_step
        for left, right in zip(first.intervals, first.intervals[1:])
    )
    changed = first.corrupt_pressure != pressure
    for step, node in zip(*np.where(changed)):
        assert first.labels[step - first.partition_start, node]


def test_lagged_spatial_score_cannot_read_a_current_peer_value() -> None:
    nodes, steps = 5, 12
    values = np.tile(np.arange(steps, dtype=np.float64)[:, None], (1, nodes))
    labels = np.zeros((steps - 4, nodes), dtype=bool)
    case = _case(values, labels, ())
    poisoned = values.copy()
    poisoned[7, 1:3] += 1000.0
    changed = _case(poisoned, labels, ())
    models = _models(nodes)

    lagged = mechanism_trace(case, models, "all_node_lag1_hydraulic", (0, 1, 2, 3))
    lagged_changed = mechanism_trace(
        changed, models, "all_node_lag1_hydraulic", (0, 1, 2, 3)
    )
    current = mechanism_trace(case, models, "all_node_current_hydraulic", (0, 1, 2, 3))
    current_changed = mechanism_trace(
        changed, models, "all_node_current_hydraulic", (0, 1, 2, 3)
    )

    # Absolute step 7 is local row 3. Node 0 uses nodes 1 and 2 as peers.
    assert lagged.scores[3, 0] == lagged_changed.scores[3, 0]
    assert current.scores[3, 0] != current_changed.scores[3, 0]
    assert lagged.scores[4, 0] != lagged_changed.scores[4, 0]


def test_probe_cycle_is_precurrent_exact_k_and_covers_every_target() -> None:
    nodes, steps = 5, 19
    values = np.tile(np.arange(steps, dtype=np.float64)[:, None], (1, nodes))
    case = _case(values, np.zeros((steps - 4, nodes), dtype=bool), ())
    trace = mechanism_trace(
        case, _models(nodes), "hydraulic_probe_cycle_k4", (0, 1, 2, 3)
    )

    assert trace.sample_reports == (steps - 4) * 4
    assert trace.peer_values_consumed == (steps - 4) * 3
    assert np.all(np.sum(trace.observed, axis=1) == 1)
    assert set(np.flatnonzero(np.any(trace.observed, axis=0))) == set(range(nodes))


def test_full_denominator_metric_keeps_missed_intervals_and_recovery_tail() -> None:
    steps, nodes = 12, 4
    labels = np.zeros((steps, nodes), dtype=bool)
    labels[2:5, 1] = True
    labels[7:10, 2] = True
    intervals = (
        FaultInterval(1, "bias", 2, 5, 7, 1.0),
        FaultInterval(2, "drift", 7, 10, 12, 1.0),
    )
    case = FaultCase("case", 3, 1.0, 0, steps, np.zeros((steps, nodes)), labels, intervals, "0" * 64)
    scores = np.zeros((steps, nodes), dtype=np.float64)
    scores[3:6, 1] = 2.0
    trace = SignalTrace(scores, np.ones_like(labels), steps * nodes, 0)

    row = evaluate_trace(
        case,
        trace,
        threshold=1.0,
        persistence=1,
        leak_onset_mask=np.zeros(steps, dtype=bool),
    )

    assert row["interval_count"] == 2
    assert row["detected_intervals"] == 1
    assert row["interval_recall"] == 0.5
    assert row["interval_rows"][1]["detection_censored"]
    assert row["interval_rows"][1]["recovery_censored"]
    assert row["interval_rows"][0]["recovery_delay_steps"] == 1


def test_fault_labels_change_validation_metrics_but_not_fit_configuration() -> None:
    config = load_joint_fault_config(CONFIG)
    poisoned = deepcopy(config)
    poisoned["fault_tapes"]["validation_cases"][0]["severity_train_scale"] = 1.25

    assert config["fault_tapes"]["fit_cases"] == poisoned["fault_tapes"]["fit_cases"]
    assert config["fit_grid"] == poisoned["fit_grid"]


def test_cli_dry_run_declares_parallel_matrix_without_opening_data() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_joint_fault_signal.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)

    assert payload == {
        "evaluation_2019_opened": False,
        "fit_cases": 2,
        "hardware": False,
        "learner": False,
        "mechanisms": 7,
        "opens_source_data": False,
        "ready": True,
        "scientific_run": False,
        "validation_cases": 6,
        "writes_output": False,
    }
