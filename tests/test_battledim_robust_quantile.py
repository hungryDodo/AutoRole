from __future__ import annotations

import inspect
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_robust_quantile import (
    _gate,
    _select,
    privileged_clean_twin_trace,
    privileged_fault_excluded_trace,
    rolling_guard_trace,
    stochastic_quantile_trace,
)
from autorole.data.battledim_robust_quantile_config import (
    ETA_GRID,
    LEGAL_FAMILIES,
    PERSISTENCE_GRID,
    PRIVILEGED_FAMILIES,
    load_robust_quantile_config,
    load_robust_quantile_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_robust_quantile_diagnostic.yaml"


def _stochastic(values: np.ndarray, *, eta: float = 0.1, scope: str = "per_node"):
    return stochastic_quantile_trace(
        values,
        commissioning_steps=500,
        quantile=0.99,
        eta=eta,
        scope=scope,
    )


def test_config_freezes_parallel_mechanisms_and_consumed_boundary() -> None:
    config = load_robust_quantile_config(CONFIG)

    assert tuple(config["families"]["legal"]) == LEGAL_FAMILIES
    assert tuple(config["families"]["privileged"]) == PRIVILEGED_FAMILIES
    assert tuple(config["calibration"]["stochastic_eta_grid"]) == ETA_GRID
    assert tuple(config["calibration"]["persistence_grid"]) == PERSISTENCE_GRID
    assert config["data_semantics"]["diagnostic_year_was_already_opened"]
    assert config["data_semantics"]["family_selection_partition"] == "development_2018_only"
    assert config["boundaries"]["legal_functions_accept_no_fault_labels_or_clean_counterfactuals"]


def test_config_rejects_parent_cut_grid_and_privilege_mutations() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="source changed"):
        load_robust_quantile_config_text(
            text.replace("diagnostic_year: 2019", "diagnostic_year: 2020")
        )
    with pytest.raises(ValueError, match="data_semantics changed"):
        load_robust_quantile_config_text(
            text.replace("strictly_prior_paid_scores_only", "after_current_score")
        )
    with pytest.raises(ValueError, match="calibration changed"):
        load_robust_quantile_config_text(text.replace("0.20]", "0.30]"))
    with pytest.raises(ValueError, match="families changed"):
        load_robust_quantile_config_text(
            text.replace("privileged_clean_twin_node_512_q99", "legal_clean_twin")
        )


def test_stochastic_threshold_uses_only_prior_paid_scores() -> None:
    values = np.full((720, 4), 2.0, dtype=np.float64)
    current_poison = values.copy()
    current_poison[500, 0] = 1000.0
    future_poison = values.copy()
    future_poison[620:] = 1000.0

    base = _stochastic(values)
    current = _stochastic(current_poison)
    future = _stochastic(future_poison)

    assert base.decision_thresholds[500] == current.decision_thresholds[500]
    assert current.trace.scores[500, 0] > base.trace.scores[500, 0]
    np.testing.assert_array_equal(base.trace.scores[:620], future.trace.scores[:620])
    np.testing.assert_array_equal(
        base.decision_thresholds[:620], future.decision_thresholds[:620]
    )


def test_per_node_stochastic_update_is_magnitude_independent_after_comparison() -> None:
    low = np.full((520, 4), 2.0, dtype=np.float64)
    high = low.copy()
    low[500, 0] = 100.0
    high[500, 0] = 1000.0

    low_trace = _stochastic(low)
    high_trace = _stochastic(high)

    assert low_trace.trace.scores[500, 0] != high_trace.trace.scores[500, 0]
    assert low_trace.decision_thresholds[504] == high_trace.decision_thresholds[504]


def test_pooled_commissioning_initializes_every_node_identically() -> None:
    values = np.arange(2080, dtype=np.float64).reshape(520, 4) + 1.0
    calibrated = _stochastic(values)

    np.testing.assert_array_equal(
        calibrated.decision_thresholds[500:504],
        np.repeat(calibrated.decision_thresholds[500], 4),
    )
    assert np.all(calibrated.trace.scores[:500] == 0.0)
    assert np.all(np.isnan(calibrated.decision_thresholds[:500]))


def test_per_node_updates_do_not_share_post_commissioning_history() -> None:
    values = np.full((720, 4), 2.0, dtype=np.float64)
    poisoned = values.copy()
    poisoned[503:620:4, 3] = 1000.0

    base = _stochastic(values)
    changed = _stochastic(poisoned)
    node_zero_steps = np.arange(500, 620, 4)

    np.testing.assert_array_equal(
        base.decision_thresholds[node_zero_steps],
        changed.decision_thresholds[node_zero_steps],
    )
    np.testing.assert_array_equal(
        base.trace.scores[:620, 0], changed.trace.scores[:620, 0]
    )


def test_guard_controls_retain_rejection_and_bounded_influence() -> None:
    values = np.full((520, 4), 2.0, dtype=np.float64)
    values[500, 0] = 1000.0
    hard = rolling_guard_trace(
        values,
        commissioning_steps=500,
        quantile=0.99,
        window_observations=512,
        update_rule="hard_reject",
    )
    winsor = rolling_guard_trace(
        values,
        commissioning_steps=500,
        quantile=0.99,
        window_observations=512,
        update_rule="winsor",
        cap_multiplier=2.0,
    )

    assert hard.rejected_updates >= 1
    assert hard.calibration_updates + hard.rejected_updates == 20
    assert winsor.rejected_updates == 0 and winsor.calibration_updates == 20
    assert winsor.decision_thresholds[504] <= hard.decision_thresholds[504] * 2.0


def test_legal_calibrators_cannot_receive_labels_or_clean_truth() -> None:
    stochastic_parameters = inspect.signature(stochastic_quantile_trace).parameters
    guard_parameters = inspect.signature(rolling_guard_trace).parameters

    assert "labels" not in stochastic_parameters and "clean_values" not in stochastic_parameters
    assert "labels" not in guard_parameters and "clean_values" not in guard_parameters
    assert "labels" in inspect.signature(privileged_fault_excluded_trace).parameters
    assert "clean_values" in inspect.signature(privileged_clean_twin_trace).parameters


def test_privileged_clean_and_label_histories_are_explicit_and_distinct() -> None:
    values = np.full((520, 4), 2.0, dtype=np.float64)
    values[500, 0] = 1000.0
    labels = np.zeros_like(values, dtype=bool)
    labels[500, 0] = True
    clean = np.full_like(values, 2.0)

    excluded = privileged_fault_excluded_trace(
        values,
        labels,
        commissioning_steps=500,
        quantile=0.99,
        window_observations=512,
    )
    twin = privileged_clean_twin_trace(
        values,
        clean,
        commissioning_steps=500,
        quantile=0.99,
        window_observations=512,
    )

    assert excluded.rejected_updates == 1
    assert twin.rejected_updates == 0
    assert excluded.trace.scores[500, 0] == twin.trace.scores[500, 0]


def _grid_row(index: int, *, ap: float, recall: float, delay: float, fpr: float):
    return {
        "grid_index": index,
        "mean_full_node_step_score_auprc": ap,
        "mean_interval_recall": recall,
        "mean_censored_detection_delay_steps": delay,
        "pooled_false_positive_observation_rate": fpr,
    }


def test_development_selector_applies_constraints_before_declared_order() -> None:
    config = load_robust_quantile_config(CONFIG)
    selected = _select(
        [
            _grid_row(0, ap=0.90, recall=0.89, delay=1.0, fpr=0.001),
            _grid_row(1, ap=0.80, recall=0.91, delay=2.0, fpr=0.009),
            _grid_row(2, ap=0.80, recall=0.92, delay=3.0, fpr=0.009),
        ],
        config,
    )

    assert selected["grid_index"] == 2
    assert selected["development_constraints_met"]


def _case_row(mechanism: str, case_id: str, *, ap: float, fpr: float = 0.005):
    return {
        "mechanism": mechanism,
        "case_id": case_id,
        "full_node_step_score_auprc": ap,
        "observed_sample_auprc": ap,
        "interval_recall": 0.95,
        "mean_censored_detection_delay_steps": 50.0,
        "mean_censored_recovery_delay_steps": 10.0,
        "healthy_observations": 100,
        "false_positive_observations": int(fpr * 100),
        "false_positive_observation_rate": fpr,
        "sample_reports": 400,
        "peer_values_consumed": 300,
        "positive_observations_required": 1,
    }


def test_gate_is_casewise_and_does_not_accept_an_aggregate_only_rescue() -> None:
    config = load_robust_quantile_config(CONFIG)
    rows = []
    for index in range(6):
        rows.append(_case_row("frozen_common_ols_ewma", f"evaluation_{index}", ap=0.50))
        rows.append(
            _case_row(
                "stochastic_per_node_q99",
                f"evaluation_{index}",
                ap=0.80 if index == 0 else 0.54,
            )
        )

    gate = _gate(rows, config)

    assert gate["aggregate_relative_auprc_gain"] > 0.10
    assert gate["cases_passing"] == 1
    assert not gate["passed"]


def test_cli_dry_run_is_non_writing_and_reports_parallel_grid() -> None:
    output = ROOT / "outputs/p1r_battledim/battledim_robust_quantile_diagnostic_v1.json"
    before = output.read_bytes() if output.exists() else None
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_robust_quantile.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "development_cases": 8,
        "development_grid_points": 34,
        "diagnostic_cases": 6,
        "fresh_evaluation": False,
        "hardware": False,
        "learner": False,
        "legal_families": 6,
        "privileged_families": 2,
        "ready": True,
        "scientific_run": False,
        "writes_output": False,
    }
    after = output.read_bytes() if output.exists() else None
    assert after == before
