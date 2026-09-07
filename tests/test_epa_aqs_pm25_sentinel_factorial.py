from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_event_profile import (
    change_label,
    fit_change_calibration,
    load_event_profile_config,
)
from autorole.data.epa_aqs_pm25_sentinel_factorial import (
    evaluate_sentinel_factorial,
    load_sentinel_factorial_config,
)
from autorole.data.epa_aqs_pm25_sentinel_model import (
    CONTROLS,
    DETECTORS,
    FAST_COORDINATION_CEILING,
    SELECTORS,
    SLOW_ROLE_CANDIDATES,
    build_sentinel_action,
    detect_sentinel_events,
    fit_detector_calibration,
)


def _trace(deployment: str, year: int, *, seed: int) -> EPAAQSFieldTrace:
    hours, nodes = 8760, 4
    rng = np.random.default_rng(seed)
    time = np.arange(hours)
    common = 1.1 * np.sin(2 * np.pi * time / 24) + 0.6 * np.sin(2 * np.pi * time / 168)
    values = np.column_stack([
        8.0 + common * (1 + 0.08 * node) + rng.normal(0, 0.25, hours)
        for node in range(nodes)
    ])
    for ordinal, start in enumerate(range(36, hours - 2, 91)):
        nodes_changed = (ordinal % nodes, (ordinal + 1) % nodes, (ordinal + 2) % nodes)
        values[start, list(nodes_changed)] += np.asarray([4.0, 6.0, 8.0])
    observed = np.ones((hours, nodes), dtype=np.bool_)
    qualifiers = np.full((hours, nodes), "", dtype="<U8")
    coordinates = np.column_stack((
        np.linspace(39.0, 39.3, nodes), np.linspace(-75.3, -75.0, nodes)
    ))
    for array in (values, observed, qualifiers, coordinates):
        array.setflags(write=False)
    timestamps = tuple(
        datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(hours=index)
        for index in range(hours)
    )
    return EPAAQSFieldTrace(
        deployment, year, timestamps,
        tuple(f"{deployment}-{index}" for index in range(nodes)), coordinates,
        values, observed, qualifiers, {"held_values_opened": False},
    )


def _traces() -> dict[tuple[str, int], EPAAQSFieldTrace]:
    return {
        ("philadelphia", 2021): _trace("philadelphia", 2021, seed=1),
        ("philadelphia", 2022): _trace("philadelphia", 2022, seed=2),
        ("philadelphia", 2023): _trace("philadelphia", 2023, seed=3),
        ("chicago", 2022): _trace("chicago", 2022, seed=4),
        ("chicago", 2023): _trace("chicago", 2023, seed=5),
        ("minneapolis", 2022): _trace("minneapolis", 2022, seed=6),
        ("minneapolis", 2023): _trace("minneapolis", 2023, seed=7),
    }


def _fit(trace: EPAAQSFieldTrace):
    label_config = load_event_profile_config()["labels"]["fit_ar95_spatial_change"]
    calibration = fit_change_calibration(
        trace, ridge=label_config["ridge"],
        quantile=label_config["absolute_residual_fit_quantile"],
    )
    return calibration, change_label(
        trace, calibration, minimum_nodes=label_config["minimum_changing_nodes"]
    )


def _parent(traces: dict[tuple[str, int], EPAAQSFieldTrace]) -> dict[str, object]:
    config = load_sentinel_factorial_config()
    calibrations = {}
    for row in config["source"]["fields"]:
        fit = traces[(row["fit_deployment"], row["fit_year"])]
        calibration, _ = _fit(fit)
        calibrations[row["id"]] = {
            "change_calibration_sha256": calibration.sha256,
        }
    return {
        "selected_task_label": "fit_ar95_spatial_change",
        "checks": {"held_2024_values_opened": False},
        "calibrations": calibrations,
    }


def _fixture():
    fit = _trace("chicago", 2022, seed=21)
    evaluation = _trace("chicago", 2023, seed=22)
    calibration, fit_label = _fit(fit)
    label = change_label(evaluation, calibration, minimum_nodes=2)
    detector_config = load_sentinel_factorial_config()["detector"]
    detector = fit_detector_calibration(
        fit, fit_label, calibration,
        severity_clip=detector_config["severity_clip"],
        logistic_ridge=detector_config["logistic_ridge"],
        logistic_iterations=detector_config["logistic_newton_iterations"],
        extent_ridge=detector_config["extent_ridge"],
        negative_quantile=detector_config["negative_score_quantile_for_alert"],
    )
    return fit, fit_label, evaluation, label, calibration, detector


def test_config_freezes_parallel_matrix_and_compute_boundary(tmp_path: Path) -> None:
    config = load_sentinel_factorial_config()
    assert tuple(config["matrix"]["selectors"]) == SELECTORS
    assert tuple(config["matrix"]["controls"]) == CONTROLS
    assert tuple(config["matrix"]["slow_role_candidates"]) == SLOW_ROLE_CANDIDATES
    assert tuple(config["matrix"]["detectors"]) == DETECTORS
    assert config["task"]["pre_current_roles_score_only_the_two_selected_reporters"] is True
    assert config["task"]["current_top2_scores_all_nodes_and_accounts_for_that_compute"] is True
    assert config["source"]["held_values_opened"] is False
    source = Path("configs/tasks/epa_aqs_pm25_sentinel_role_factorial.yaml").read_text()
    poison = tmp_path / "poison.yaml"
    poison.write_text(source.replace("exactly_two_current_score_value_reports: true",
                                     "exactly_two_current_score_value_reports: false"))
    with pytest.raises(ValueError, match="differs from canonical"):
        load_sentinel_factorial_config(poison)


@pytest.mark.parametrize("selector", SELECTORS)
def test_every_selector_has_exact_k2_and_declared_information_cut(selector: str) -> None:
    fit, fit_label, evaluation, label, calibration, _ = _fixture()
    action = build_sentinel_action(
        fit, fit_label, evaluation, label, calibration, selector
    )
    steps, nodes = len(action.decision_indices), len(evaluation.node_ids)
    assert action.reports == 2 * steps
    assert action.all_node_sensing_ops == nodes * steps
    expected_compute = nodes * steps if selector == FAST_COORDINATION_CEILING else 2 * steps
    assert action.local_score_compute_ops == expected_compute
    assert action.uses_current_scores_for_selection == (selector == FAST_COORDINATION_CEILING)
    assert action.ideal_unpaid_arbitration == (selector == FAST_COORDINATION_CEILING)
    assert action.admission_eligible is False


def test_precurrent_roles_ignore_evaluation_values_but_fast_top2_responds() -> None:
    fit, fit_label, evaluation, label, calibration, _ = _fixture()
    baseline = {
        selector: build_sentinel_action(
            fit, fit_label, evaluation, label, calibration, selector
        )
        for selector in SELECTORS
    }
    severity = label.severity.copy()
    severity[:, 3] += 1000.0
    severity.setflags(write=False)
    changed = replace(label, severity=severity)
    replayed = {
        selector: build_sentinel_action(
            fit, fit_label, evaluation, changed, calibration, selector
        )
        for selector in SELECTORS
    }
    for selector in SELECTORS[:-1]:
        assert replayed[selector].selected == baseline[selector].selected
    assert replayed[FAST_COORDINATION_CEILING].selected != baseline[
        FAST_COORDINATION_CEILING
    ].selected


def test_detectors_replay_one_action_and_never_change_work() -> None:
    fit, fit_label, evaluation, label, calibration, detector = _fixture()
    action = build_sentinel_action(
        fit, fit_label, evaluation, label, calibration, FAST_COORDINATION_CEILING
    )
    detections = [detect_sentinel_events(label, action, detector, name) for name in DETECTORS]
    assert {row.action.action_sha256 for row in detections} == {action.action_sha256}
    assert {row.action.reports for row in detections} == {action.reports}
    assert all(row.scores.shape == (len(action.decision_indices),) for row in detections)
    assert all(np.isfinite(row.extent_predictions).all() for row in detections)


def test_full_factorial_pairs_72_rows_and_keeps_held_closed() -> None:
    traces = _traces()
    result = evaluate_sentinel_factorial(
        traces, load_sentinel_factorial_config(), _parent(traces)
    )
    json.dumps(result, allow_nan=False)
    assert result["checks"]["rows"] == 72
    assert result["checks"]["expected_rows"] == 72
    assert result["checks"]["actions_built_once_and_replayed_across_detectors"] is True
    assert result["checks"]["same_all_node_sensing_and_exact_k2_reports"] is True
    assert result["checks"]["all_arms_task_admission_ineligible"] is True
    assert result["checks"]["held_2024_values_opened"] is False
    assert len(result["calibrations"]) == 3
    assert len(result["rows"]) == 72
    for name in ("slow_role", "fast_coordination"):
        assert len(result["comparisons_to_strongest_control"][name]) == 4


def test_parent_calibration_poison_is_rejected() -> None:
    traces = _traces()
    parent = deepcopy(_parent(traces))
    parent["calibrations"]["philadelphia_selection_2022"][
        "change_calibration_sha256"
    ] = "0" * 64
    with pytest.raises(ValueError, match="no longer reproduces"):
        evaluate_sentinel_factorial(traces, load_sentinel_factorial_config(), parent)


def test_runner_dry_run_is_source_parent_and_write_free(tmp_path: Path) -> None:
    absent = tmp_path / "absent"
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_epa_aqs_pm25_sentinel_factorial.py",
         "--data-root", str(absent)],
        check=True, capture_output=True, text=True,
    )
    assert json.loads(completed.stdout) == {
        "actual": False, "detectors": 3, "expected_rows": 72,
        "opens_held_2024": False, "opens_parent_profile": False,
        "opens_source": False, "ready": True, "selectors": 6,
        "writes_output": False,
    }
    assert not absent.exists()
