from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim_continuous_false_alarm import (
    lag_selection,
    load_false_alarm_config_text,
    selection_transition_features,
    summarize_scores,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_continuous_false_alarm_root_cause.yaml"


def test_config_freezes_parent_focus_and_nonpromotion_boundary() -> None:
    config = load_false_alarm_config_text(CONFIG.read_text(encoding="utf-8"))

    assert config["focus"]["selectors"] == [
        "fit_detection_static_k4",
        "causal_current_local_tail_top4",
    ]
    assert config["focus"]["expected_grid_indices"] == {
        "fit_detection_static_k4": 13,
        "causal_current_local_tail_top4": 1,
    }
    assert config["diagnostics"]["lagged_selection_steps"] == 1
    assert config["boundaries"]["evaluation_2019_opened"] is False
    assert config["decision"]["promotion_allowed"] is False


def test_config_rejects_parent_or_2019_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="parent changed"):
        load_false_alarm_config_text(text.replace("required_decision: NO_", "required_decision: X_"))
    with pytest.raises(ValueError, match="boundary changed"):
        load_false_alarm_config_text(
            text.replace("evaluation_2019_opened: false", "evaluation_2019_opened: true")
        )


def test_lagged_selection_uses_only_prior_rows() -> None:
    selected = np.asarray([[0, 1], [1, 2], [2, 3], [3, 4]], dtype=np.int16)
    lagged = lag_selection(selected, 1)

    np.testing.assert_array_equal(lagged, [[0, 1], [0, 1], [1, 2], [2, 3]])
    poisoned = selected.copy()
    poisoned[3] = [7, 8]
    np.testing.assert_array_equal(lag_selection(poisoned, 1)[:4], lagged)


def test_transition_features_count_replacements_and_dwell() -> None:
    selected = np.asarray(
        [[0, 1, 2], [0, 1, 2], [0, 2, 3], [3, 4, 5], [3, 4, 5]],
        dtype=np.int16,
    )
    features = selection_transition_features(selected)

    np.testing.assert_array_equal(features["changed"], [False, False, True, True, False])
    np.testing.assert_array_equal(features["replacements"], [0, 0, 1, 2, 0])
    np.testing.assert_array_equal(features["steps_since_change"], [0, 1, 0, 0, 1])


def test_score_summary_keeps_exposure_denominator_and_quantiles() -> None:
    scores = np.asarray([0.0, 1.0, 2.0, 3.0, 100.0])
    mask = np.asarray([True, False, True, True, False])
    summary = summarize_scores(scores, mask, threshold=2.0, quantiles=(0.5, 0.9))

    assert summary["steps"] == 3
    assert summary["threshold_exceedance_steps"] == 2
    assert summary["threshold_exceedance_rate"] == pytest.approx(2 / 3)
    assert summary["quantiles"]["0.5"] == 2.0
    assert summary["quantiles"]["0.9"] == pytest.approx(2.8)


def test_score_summary_keeps_zero_transition_exposure_explicit() -> None:
    summary = summarize_scores(
        np.asarray([1.0, 2.0]),
        np.asarray([False, False]),
        threshold=1.5,
        quantiles=(0.5,),
    )

    assert summary == {
        "steps": 0,
        "mean": None,
        "standard_deviation": None,
        "quantiles": {"0.5": None},
        "threshold": 1.5,
        "threshold_exceedance_steps": 0,
        "threshold_exceedance_rate": None,
    }


def test_cli_dry_run_declares_root_cause_axes_without_source_or_output() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_continuous_false_alarm_root_cause.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["ready"] is True
    assert payload["diagnostic_axes"] == [
        "selection_reuse",
        "selector_transition",
        "fit_validation_score_drift",
        "persistent_leak_overlap",
        "alarm_sensor_concentration",
    ]
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["opens_source_data"] is False
    assert payload["evaluation_2019_opened"] is False
