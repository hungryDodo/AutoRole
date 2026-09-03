from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim import BattLeDIMAuxiliaryData
from autorole.data.battledim_multimodal_config import (
    CHANGE_LAGS,
    VIEW_ROSTER,
    load_multimodal_config,
    load_multimodal_config_text,
)
from autorole.data.battledim_multimodal_matrix import select_tune_cell
from autorole.data.battledim_multimodal_models import (
    build_whitened_feature_trace,
    causal_lag_change,
)
from autorole.data.battledim_persistent_selector_detector_models import DETECTOR_ROSTER


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_multimodal_data_sufficiency_matrix.yaml"


def _auxiliary(length: int) -> BattLeDIMAuxiliaryData:
    step = np.arange(length, dtype=np.float64)
    return BattLeDIMAuxiliaryData(
        timestamps=np.arange(length).astype("datetime64[s]"),
        demand_ids=("d0", "d1"),
        demands_lph=np.column_stack((np.sin(step / 7.0), np.cos(step / 11.0))),
        flow_ids=("f0",),
        flows_m3h=np.sin(step / 5.0)[:, None],
        level_ids=("l0",),
        levels_m=np.cos(step / 9.0)[:, None],
    )


def _pressure(length: int) -> np.ndarray:
    step = np.arange(length, dtype=np.float64)
    return np.column_stack(
        (
            np.sin(step / 3.0) + step / 100.0,
            np.cos(step / 4.0) - step / 200.0,
            np.sin(step / 5.0) + np.cos(step / 13.0),
        )
    )


def _summary(delay: float, *, false_positives: int = 1) -> dict[str, object]:
    return {
        "mean_censored_detection_delay_steps": delay,
        "mean_censored_localization_hops": 2.0,
        "false_negatives": 0,
        "false_positives": false_positives,
        "redundant_alarms": 0,
    }


def _cell(view: str, lag: int, detector: str, tune_delay: float) -> dict[str, object]:
    return {
        "view": view,
        "lag_steps": lag,
        "detector": detector,
        "grid_index": 0,
        "detector_fit_budget_met": True,
        "tune": _summary(tune_delay),
        "validation": _summary(1.0 if tune_delay > 10.0 else 10_000.0),
    }


def test_config_freezes_parallel_factor_matrix_and_validation_boundary() -> None:
    config = load_multimodal_config(CONFIG)

    assert tuple(config["features"]["modality_views"]) == VIEW_ROSTER
    assert tuple(config["features"]["causal_change_lags_steps"]) == CHANGE_LAGS
    assert tuple(config["detectors"]["roster"]) == DETECTOR_ROSTER
    assert len(VIEW_ROSTER) * len(CHANGE_LAGS) * len(DETECTOR_ROSTER) == 90
    assert config["selection"]["whole_cell_selection"] == "tune_only"
    assert config["boundaries"]["evaluation_2019_opened"] is False
    assert config["boundaries"]["auxiliary_telemetry_is_centralized_diagnostic_and_unaccounted"]


def test_config_rejects_data_view_or_validation_promotion_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="features changed"):
        load_multimodal_config_text(text.replace("pressure_flow\n", "pressure_flow_bad\n", 1))
    with pytest.raises(ValueError, match="boundaries changed"):
        load_multimodal_config_text(
            text.replace("no_post_validation_selection: true", "no_post_validation_selection: false")
        )


def test_causal_lag_change_has_no_future_backfill() -> None:
    values = np.asarray([[0.0], [1.0], [3.0], [6.0]])
    assert causal_lag_change(values, 1, past_minus_current=True).ravel().tolist() == [
        0.0,
        -1.0,
        -2.0,
        -3.0,
    ]
    assert causal_lag_change(values, 1, past_minus_current=False).ravel().tolist() == [
        0.0,
        1.0,
        2.0,
        3.0,
    ]


def test_parallel_views_have_exact_features_and_ignore_future_auxiliary() -> None:
    length = 72
    pressure = _pressure(length)
    auxiliary = _auxiliary(length)
    expected = {
        "pressure_only": 3,
        "pressure_flow": 4,
        "pressure_level": 4,
        "pressure_flow_level": 5,
        "pressure_demand": 5,
        "pressure_demand_flow_level": 7,
    }
    traces = {
        view: build_whitened_feature_trace(
            pressure,
            auxiliary,
            view=view,
            lag_steps=12,
            clean_fit_stop=36,
            minimum_scale=1.0e-6,
            covariance_shrinkage=0.2,
        )
        for view in VIEW_ROSTER
    }
    assert {view: trace.feature_count for view, trace in traces.items()} == expected

    poisoned_flow = auxiliary.flows_m3h.copy()
    poisoned_flow[48:] += 1_000_000.0
    poisoned = replace(auxiliary, flows_m3h=poisoned_flow)
    changed = build_whitened_feature_trace(
        pressure,
        poisoned,
        view="pressure_flow",
        lag_steps=12,
        clean_fit_stop=36,
        minimum_scale=1.0e-6,
        covariance_shrinkage=0.2,
    )
    assert np.array_equal(changed.score[:48], traces["pressure_flow"].score[:48])
    pressure_only = build_whitened_feature_trace(
        pressure,
        poisoned,
        view="pressure_only",
        lag_steps=12,
        clean_fit_stop=36,
        minimum_scale=1.0e-6,
        covariance_shrinkage=0.2,
    )
    assert np.array_equal(pressure_only.score, traces["pressure_only"].score)


def test_tune_selection_cannot_read_consumed_validation() -> None:
    rows = [
        _cell("pressure_flow", 1, DETECTOR_ROSTER[0], 5.0),
        _cell("pressure_level", 12, DETECTOR_ROSTER[1], 10.0),
    ]
    selected = select_tune_cell(
        rows,
        view_order=VIEW_ROSTER[1:],
        lag_order=CHANGE_LAGS,
        detector_order=DETECTOR_ROSTER,
        nuisance_budget_total=8,
    )
    poisoned = [
        {**row, "validation": _summary(-99_999.0 if index else 99_999.0)}
        for index, row in enumerate(rows)
    ]
    repeated = select_tune_cell(
        poisoned,
        view_order=VIEW_ROSTER[1:],
        lag_order=CHANGE_LAGS,
        detector_order=DETECTOR_ROSTER,
        nuisance_budget_total=8,
    )

    assert (selected["view"], selected["lag_steps"], selected["detector"]) == (
        "pressure_flow",
        1,
        DETECTOR_ROSTER[0],
    )
    assert (repeated["view"], repeated["lag_steps"], repeated["detector"]) == (
        selected["view"],
        selected["lag_steps"],
        selected["detector"],
    )


def test_cli_dry_run_declares_full_parallel_denominator_without_data() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_multimodal_data_sufficiency.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["ready"] is True
    assert payload["factor_cells"] == 90
    assert payload["retained_grid_rows"] == 2160
    assert payload["selected_operating_points"] == 360
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["opens_source_data"] is False
    assert payload["evaluation_2019_opened"] is False
