from __future__ import annotations

from pathlib import Path
import json
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim import LeakEvent
from autorole.data.battledim_continuous_matrix import (
    compare_operating_points,
    evaluate_alarm_grid,
    select_fit_operating_points,
)
from autorole.data.battledim_continuous_matrix_config import (
    LEGAL_STATISTICS,
    PRIVILEGED_STATISTICS,
    SELECTORS,
    load_continuous_matrix_config,
    load_continuous_matrix_config_text,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_continuous_mechanism_matrix.yaml"


def _event(pipe: str, start: int) -> LeakEvent:
    return LeakEvent(pipe, start, start + 2, start + 4, start + 20, 1.0, "incipient")


def _split() -> dict[str, int]:
    return {
        "fit_evaluation_start_step": 0,
        "fit_evaluation_stop_step": 50,
        "validation_evaluation_start_step": 50,
        "validation_evaluation_stop_step": 100,
        "response_horizon_steps": 10,
    }


def _grid() -> dict[str, object]:
    return {
        "threshold_background_quantiles": [0.9, 0.99],
        "persistence_steps": [1],
        "rearm_below_steps": [2],
    }


def test_config_freezes_parallel_roster_split_and_nonpromotion_boundary() -> None:
    config = load_continuous_matrix_config(CONFIG)

    assert tuple(config["selectors"]["roster"]) == SELECTORS
    assert tuple(config["statistics"]["legal_roster"]) == LEGAL_STATISTICS
    assert tuple(config["statistics"]["privileged_roster"]) == PRIVILEGED_STATISTICS
    assert config["split"]["fit_evaluation_stop_step"] == 51571
    assert config["split"]["validation_evaluation_start_step"] == 51571
    assert not config["split"]["evaluation_2019_opened"]
    assert not config["decision"]["deployment_promotion_allowed"]


def test_config_rejects_grid_or_2019_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="alarm grid changed"):
        load_continuous_matrix_config_text(
            text.replace("[0.99, 0.995, 0.9975, 0.999]", "[0.90]")
        )
    with pytest.raises(ValueError, match="split changed"):
        load_continuous_matrix_config_text(
            text.replace("evaluation_2019_opened: false", "evaluation_2019_opened: true")
        )


def test_grid_uses_fit_background_and_retains_every_row() -> None:
    statistic = np.random.default_rng(4).normal(0.0, 0.05, 100)
    statistic[[10, 30, 60, 80]] = 5.0
    location = np.zeros(100, dtype=np.int16)
    fit_events = (_event("a", 10), _event("b", 30))
    validation_events = (_event("c", 60), _event("d", 80))
    hops = np.zeros((2, 1), dtype=np.int16)

    rows = evaluate_alarm_grid(
        statistic,
        location,
        fit_events,
        validation_events,
        hops,
        hops,
        split=_split(),
        alarm_grid=_grid(),
    )

    assert len(rows) == 2
    assert [row["grid_index"] for row in rows] == [0, 1]
    assert all(row["fit"]["true_positives"] == 2 for row in rows)
    assert all(row["validation"]["true_positives"] == 2 for row in rows)


def test_validation_poison_cannot_change_fit_selected_operating_point() -> None:
    statistic = np.random.default_rng(4).normal(0.0, 0.05, 100)
    statistic[[10, 30, 60, 80]] = 5.0
    location = np.zeros(100, dtype=np.int16)
    fit_events = (_event("a", 10), _event("b", 30))
    validation_events = (_event("c", 60), _event("d", 80))
    hops = np.zeros((2, 1), dtype=np.int16)

    baseline = evaluate_alarm_grid(
        statistic,
        location,
        fit_events,
        validation_events,
        hops,
        hops,
        split=_split(),
        alarm_grid=_grid(),
    )
    poisoned = statistic.copy()
    poisoned[50:] = -1000.0
    changed = evaluate_alarm_grid(
        poisoned,
        location,
        fit_events,
        validation_events,
        hops,
        hops,
        split=_split(),
        alarm_grid=_grid(),
    )
    selected_a = select_fit_operating_points(
        baseline, budgets_per_event=[1], fit_event_count=2
    )
    selected_b = select_fit_operating_points(
        changed, budgets_per_event=[1], fit_event_count=2
    )

    assert selected_a[0]["grid_index"] == selected_b[0]["grid_index"]
    assert selected_a[0]["threshold"] == selected_b[0]["threshold"]
    assert selected_a[0]["fit"] == selected_b[0]["fit"]
    assert selected_a[0]["validation"] != selected_b[0]["validation"]


def _operating(delays: list[int], *, fp: int = 0, redundant: int = 0, fn: int = 0):
    return {
        "grid_index": 3,
        "validation": {
            "mean_censored_detection_delay_steps": float(np.mean(delays)),
            "false_positives": fp,
            "redundant_alarms": redundant,
            "false_negatives": fn,
            "mean_censored_localization_hops": 2.0,
            "event_rows": [{"detection_delay_steps": value} for value in delays],
        },
    }


def test_comparison_is_casewise_and_keeps_alarm_failure_axes_separate() -> None:
    candidate = _operating([1, 1, 1, 1, 1, 4], fp=2, redundant=1)
    reference = _operating([4, 4, 4, 4, 4, 4], fp=2, redundant=2)

    comparison = compare_operating_points(candidate, reference)

    assert comparison["events_at_or_above_15_percent_gain"] == 5
    assert comparison["mean_censored_delay_gain"] > 0.15
    assert comparison["no_more_false_alarms"]
    assert comparison["no_more_redundant_alarms"]
    assert comparison["no_more_false_negatives"]
    assert comparison["no_worse_censored_localization"]


def test_cli_dry_run_declares_parallel_nonwriting_boundary() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_continuous_mechanism_matrix.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["ready"] is True
    assert payload["legal_selector_statistic_cells"] == 9
    assert payload["privileged_diagnostic_cells"] == 2
    assert payload["retained_grid_rows"] == 264
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["evaluation_2019_opened"] is False
