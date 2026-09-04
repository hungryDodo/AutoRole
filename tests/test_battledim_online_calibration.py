from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_common_mode_signal import CommonModeModels
from autorole.data.battledim_joint_fault_signal import FaultModels
from autorole.data.battledim_online_calibration import (
    _base_scores,
    causal_calibrated_trace,
    fixed_probe_trace,
)
from autorole.data.battledim_online_calibration_config import (
    MECHANISM_IDS,
    PRIVILEGED,
    REPORT_LIMITED,
    load_online_calibration_config,
    load_online_calibration_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_online_calibration_diagnostic.yaml"


def _spatial(nodes: int) -> FaultModels:
    scales = np.ones((nodes, nodes), dtype=np.float64)
    np.fill_diagonal(scales, np.inf)
    peers = np.asarray(
        [[(node + offset) % nodes for offset in range(1, 4)] for node in range(nodes)],
        dtype=np.int16,
    )
    return FaultModels(
        season_steps=2,
        local_center=np.zeros(nodes),
        local_scale=np.ones(nodes),
        pairwise_center=np.zeros((nodes, nodes)),
        pairwise_scale=scales,
        pairwise_intercept=np.zeros((nodes, nodes)),
        pairwise_slope=np.ones((nodes, nodes)),
        hydraulic_peers=peers,
        predictive_peers=peers[:, ::-1],
    )


def _models(nodes: int) -> CommonModeModels:
    return CommonModeModels(
        _spatial(nodes),
        np.zeros(nodes),
        np.ones(nodes),
        1.0,
        "0" * 64,
    )


def _spec(mechanism: str) -> dict[str, object]:
    config = load_online_calibration_config(CONFIG)
    return next(row for row in config["mechanisms"] if row["id"] == mechanism)


def test_config_freezes_parallel_matrix_and_consumed_data_boundary() -> None:
    config = load_online_calibration_config(CONFIG)

    assert tuple(row["id"] for row in config["mechanisms"]) == MECHANISM_IDS
    assert len(REPORT_LIMITED) == 9
    assert len(PRIVILEGED) == 2
    assert config["data_semantics"]["diagnostic_year_was_already_opened"]
    assert config["data_semantics"]["all_results_are_exploratory"]
    assert not config["data_semantics"]["labels_used_by_calibrators"]


def test_config_rejects_parent_cut_and_calibrator_mutations() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        load_online_calibration_config_text(
            text.replace("development_year: 2018", "development_year: 2017")
        )
    with pytest.raises(ValueError, match="data_semantics changed"):
        load_online_calibration_config_text(
            text.replace(
                "threshold_from_strictly_prior_paid_scores_before_current_score",
                "threshold_after_current_score",
            )
        )
    with pytest.raises(ValueError, match="mechanism values changed"):
        load_online_calibration_config_text(
            text.replace("window_observations: 512", "window_observations: 256", 1)
        )


def test_fixed_probe_preserves_exact_k4_and_privileged_work_boundaries() -> None:
    values = np.arange(48, dtype=np.float64).reshape(12, 4)

    paid = fixed_probe_trace(values)
    privileged = fixed_probe_trace(values, all_nodes=True)

    np.testing.assert_array_equal(np.argmax(paid.observed, axis=1), np.arange(12) % 4)
    assert np.all(np.sum(paid.observed, axis=1) == 1)
    assert paid.sample_reports == 48 and paid.peer_values_consumed == 36
    assert np.all(privileged.observed)
    assert privileged.sample_reports == 48 and privileged.peer_values_consumed == 144


def test_ratio_control_and_common_score_are_distinct_but_paid_only() -> None:
    target = np.asarray([[6.0, 4.0, 2.0, 1.0]])
    common = np.asarray([[2.0, 1.0, 3.0, 0.0]])

    adjusted = _base_scores(target, common, _models(4), "common_ols")
    ratio = _base_scores(target, common, _models(4), "ratio_one_plus")

    np.testing.assert_array_equal(adjusted, [[4.0, 3.0, 0.0, 1.0]])
    np.testing.assert_allclose(ratio, [[2.0, 2.0, 0.5, 1.0]])


def test_causal_threshold_excludes_current_and_future_scores() -> None:
    values = np.full((720, 4), 2.0, dtype=np.float64)
    current_poison = values.copy()
    current_poison[500, 0] = 1000.0
    future_poison = values.copy()
    future_poison[620:] = 1000.0
    spec = _spec("causal_rolling_node_512_q99")

    base = causal_calibrated_trace(values, spec, commissioning_steps=500)
    current = causal_calibrated_trace(current_poison, spec, commissioning_steps=500)
    future = causal_calibrated_trace(future_poison, spec, commissioning_steps=500)

    assert base.decision_thresholds[500] == current.decision_thresholds[500]
    assert current.trace.scores[500, 0] > base.trace.scores[500, 0]
    np.testing.assert_array_equal(base.trace.scores[:620], future.trace.scores[:620])
    np.testing.assert_array_equal(
        base.decision_thresholds[:620], future.decision_thresholds[:620]
    )


def test_calibration_is_one_paid_target_per_step_and_commissioning_is_silent() -> None:
    values = np.arange(2800, dtype=np.float64).reshape(700, 4) + 1.0
    calibrated = causal_calibrated_trace(
        values,
        _spec("causal_rolling_global_2048_q99"),
        commissioning_steps=500,
    )

    assert calibrated.trace.sample_reports == 2800
    assert calibrated.trace.peer_values_consumed == 2100
    assert np.all(np.sum(calibrated.trace.observed, axis=1) == 1)
    assert np.all(calibrated.trace.scores[:500] == 0.0)
    assert np.all(np.isnan(calibrated.decision_thresholds[:500]))
    assert np.all(np.isfinite(calibrated.decision_thresholds[500:]))


def test_per_node_calibration_is_invariant_to_an_unrelated_node_history() -> None:
    values = np.full((720, 4), 2.0, dtype=np.float64)
    poisoned = values.copy()
    poisoned[:620, 3] = 1000.0
    spec = _spec("causal_rolling_node_512_q99")

    base = causal_calibrated_trace(values, spec, commissioning_steps=500)
    changed = causal_calibrated_trace(poisoned, spec, commissioning_steps=500)

    node_zero_steps = np.arange(500, 620, 4)
    np.testing.assert_array_equal(
        base.decision_thresholds[node_zero_steps],
        changed.decision_thresholds[node_zero_steps],
    )
    np.testing.assert_array_equal(
        base.trace.scores[:620, 0], changed.trace.scores[:620, 0]
    )


def test_cli_dry_run_is_non_writing_and_does_not_claim_fresh_evaluation() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_online_calibration.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "development_cases": 8,
        "diagnostic_cases": 6,
        "fresh_evaluation": False,
        "hardware": False,
        "learner": False,
        "mechanisms": 11,
        "ready": True,
        "scientific_run": False,
        "writes_output": False,
    }
