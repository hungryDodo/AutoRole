from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_common_mode_config import (
    MECHANISMS,
    PRIVILEGED,
    REPORT_LIMITED,
    load_common_mode_config,
    load_common_mode_config_text,
)
from autorole.data.battledim_common_mode_experiment import _paired_gate
from autorole.data.battledim_common_mode_signal import (
    CommonModeModels,
    adjusted_scores,
    mechanism_trace,
    score_matrices,
)
from autorole.data.battledim_joint_fault_metrics import FaultCase
from autorole.data.battledim_joint_fault_signal import FaultModels


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_common_mode_fault_monitoring.yaml"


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


def _models(nodes: int, *, trigger: float = 1.0) -> CommonModeModels:
    return CommonModeModels(
        _spatial(nodes),
        np.zeros(nodes),
        np.ones(nodes),
        trigger,
        "0" * 64,
    )


def _case(steps: int, nodes: int) -> FaultCase:
    return FaultCase(
        "case",
        1,
        1.0,
        0,
        steps,
        np.zeros((steps, nodes), dtype=np.float64),
        np.zeros((steps, nodes), dtype=bool),
        (),
        "1" * 64,
    )


def test_config_freezes_held_year_parallel_roster_and_decision() -> None:
    config = load_common_mode_config(CONFIG)

    assert tuple(config["mechanisms"]["roster"]) == MECHANISMS
    assert tuple(config["mechanisms"]["report_limited"]) == REPORT_LIMITED
    assert tuple(config["mechanisms"]["privileged_diagnostics"]) == PRIVILEGED
    assert len(config["development"]["controlled_tapes"]) == 8
    assert len(config["evaluation"]["controlled_tapes"]) == 6
    assert config["evaluation"]["year"] == 2019
    assert config["decision"]["primary_reference"] == "raw_fixed_probe"


def test_config_rejects_held_seed_information_cut_or_primary_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="case value changed"):
        load_common_mode_config_text(text.replace("seed: 85101", "seed: 85102"))
    with pytest.raises(ValueError, match="mechanisms changed"):
        load_common_mode_config_text(
            text.replace(
                "median_peer_residual_using_only_the_other_two_paid_peers",
                "all_nodes",
            )
        )
    with pytest.raises(ValueError, match="decision changed"):
        load_common_mode_config_text(
            text.replace("minimum_case_relative_auprc_gain: 0.10", "minimum_case_relative_auprc_gain: 0.01")
        )


def test_paid_peer_common_score_cannot_read_an_unreported_node() -> None:
    steps, nodes = 8, 6
    values = np.tile(np.arange(steps, dtype=np.float64)[:, None], (1, nodes))
    poisoned = values.copy()
    poisoned[:, 5] += 1000.0

    target, common = score_matrices(values, _spatial(nodes), start=0, stop=steps)
    changed_target, changed_common = score_matrices(
        poisoned, _spatial(nodes), start=0, stop=steps
    )

    # Target 0 reports only {0,1,2,3}; node 5 is neither target nor paid peer.
    np.testing.assert_array_equal(target[:, 0], changed_target[:, 0])
    np.testing.assert_array_equal(common[:, 0], changed_common[:, 0])


def test_common_adjustment_removes_only_the_fitted_common_component() -> None:
    models = _models(4)
    target = np.asarray([[7.0, 2.0, 1.0, 0.0]])
    common = np.asarray([[3.0, 3.0, 3.0, 3.0]])

    score = adjusted_scores(target, common, models)

    np.testing.assert_array_equal(score, [[4.0, 0.0, 0.0, 0.0]])


def test_fixed_probe_is_exact_k4_and_precurrent_target_order() -> None:
    config = load_common_mode_config(CONFIG)
    steps, nodes = 12, 5
    target = np.arange(steps * nodes, dtype=np.float64).reshape(steps, nodes)
    common = np.zeros_like(target)

    scheduled = mechanism_trace(
        _case(steps, nodes),
        _models(nodes),
        "common_ols_ewma_fixed_probe",
        target,
        common,
        config,
    )

    np.testing.assert_array_equal(np.argmax(scheduled.trace.observed, axis=1), np.arange(steps) % nodes)
    assert np.all(np.sum(scheduled.trace.observed, axis=1) == 1)
    assert scheduled.trace.sample_reports == steps * 4
    assert scheduled.trace.peer_values_consumed == steps * 3


def test_sparse_confirmation_uses_only_prior_observation_and_keeps_budget() -> None:
    config = load_common_mode_config(CONFIG)
    steps, nodes = 12, 5
    target = np.zeros((steps, nodes), dtype=np.float64)
    target[0, 0] = 2.0
    common = np.zeros_like(target)

    scheduled = mechanism_trace(
        _case(steps, nodes),
        _models(nodes),
        "common_ols_ewma_sparse_confirm",
        target,
        common,
        config,
    )
    selected = np.argmax(scheduled.trace.observed, axis=1)

    assert selected[0] == 0
    assert selected[1] == 1
    assert selected[7] == 0
    assert scheduled.trace.sample_reports == steps * 4
    assert scheduled.trace.peer_values_consumed == steps * 3


def test_age_belief_cannot_react_to_an_unselected_current_score() -> None:
    config = load_common_mode_config(CONFIG)
    steps, nodes = 10, 5
    target = np.zeros((steps, nodes), dtype=np.float64)
    poisoned = target.copy()
    poisoned[0, 4] = 1000.0
    common = np.zeros_like(target)
    case = _case(steps, nodes)

    first = mechanism_trace(
        case, _models(nodes), "common_ols_ewma_age_belief", target, common, config
    )
    second = mechanism_trace(
        case, _models(nodes), "common_ols_ewma_age_belief", poisoned, common, config
    )

    assert np.argmax(first.trace.observed[0]) == 0
    np.testing.assert_array_equal(first.trace.observed[:4], second.trace.observed[:4])


def _gate_rows(candidate_delay: float = 8.0) -> list[dict[str, object]]:
    rows = []
    for case in range(6):
        base = {
            "case_id": f"evaluation_{case}",
            "observed_sample_auprc": 0.6,
            "mean_censored_recovery_delay_steps": 3.0,
            "healthy_alarm_node_step_rate": 0.001,
            "target_switches": 100,
            "mean_target_dwell_steps": 1.0,
            "maximum_target_age_steps": 40,
            "sample_reports": 400,
            "peer_values_consumed": 300,
            "maximum_target_dwell_steps": 1,
            "minimum_target_samples": 10,
            "maximum_target_samples": 10,
        }
        rows.append(
            {
                **base,
                "mechanism": "raw_fixed_probe",
                "full_node_step_score_auprc": 0.5,
                "interval_recall": 0.8,
                "mean_censored_detection_delay_steps": 10.0,
                "false_positive_observation_rate": 0.005,
            }
        )
        rows.append(
            {
                **base,
                "mechanism": "common_ols_ewma_fixed_probe",
                "full_node_step_score_auprc": 0.6,
                "interval_recall": 0.85,
                "mean_censored_detection_delay_steps": candidate_delay,
                "false_positive_observation_rate": 0.004,
            }
        )
    return rows


def test_primary_gate_is_paired_and_rejects_task_metric_regression() -> None:
    config = load_common_mode_config(CONFIG)
    good = _paired_gate(
        _gate_rows(),
        "common_ols_ewma_fixed_probe",
        "raw_fixed_probe",
        config,
        dynamic=False,
    )
    bad = _paired_gate(
        _gate_rows(candidate_delay=12.0),
        "common_ols_ewma_fixed_probe",
        "raw_fixed_probe",
        config,
        dynamic=False,
    )

    assert good["passed"] and good["cases_passing"] == 6
    assert not bad["passed"] and bad["cases_passing"] == 0


def test_cli_dry_run_does_not_open_held_year() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_common_mode_fault.py"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert json.loads(completed.stdout) == {
        "development_cases": 8,
        "evaluation_cases": 6,
        "hardware": False,
        "learner": False,
        "mechanisms": 8,
        "opens_2019": False,
        "ready": True,
        "scientific_run": False,
        "writes_output": False,
    }
