from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from autorole.data.battledim_persistent_selector_detector_config import (
    load_persistent_matrix_config,
    load_persistent_matrix_config_text,
)
from autorole.data.battledim_persistent_selector_detector_matrix import select_fit_cell
from autorole.data.battledim_persistent_selector_detector_models import DETECTOR_ROSTER, PERSISTENT


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_persistent_selector_detector_matrix.yaml"


def _row(selector: str, detector: str, delay: float, validation_delay: float) -> dict:
    return {
        "selector": selector,
        "detector": detector,
        "grid_index": 0,
        "fit_budget_met": True,
        "fit": {
            "mean_censored_detection_delay_steps": delay,
            "false_negatives": 0,
            "false_positives": 1,
            "redundant_alarms": 0,
        },
        "validation": {"mean_censored_detection_delay_steps": validation_delay},
    }


def test_config_freezes_parallel_matrix_and_nonpromotion_boundary() -> None:
    config = load_persistent_matrix_config(CONFIG)

    assert len(config["selectors"]["controls"]) == 2
    assert len(config["selectors"]["diagnostic"]) == 2
    assert tuple(config["selectors"]["causal_candidates"]) == PERSISTENT
    assert tuple(config["detectors"]["roster"]) == DETECTOR_ROSTER
    assert config["selection"]["primary_fit_nuisance_budget_per_event"] == 2
    assert config["boundaries"]["evaluation_2019_opened"] is False
    assert config["decision"]["task_signal_does_not_establish_deployment_or_role"]


def test_config_rejects_selector_or_2019_mutation() -> None:
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="selectors changed"):
        load_persistent_matrix_config_text(text.replace("minimum_dwell_12", "minimum_dwell_13"))
    with pytest.raises(ValueError, match="boundary changed"):
        load_persistent_matrix_config_text(
            text.replace("evaluation_2019_opened: false", "evaluation_2019_opened: true")
        )


def test_fit_cell_selection_cannot_read_validation() -> None:
    rows = [
        _row(PERSISTENT[0], DETECTOR_ROSTER[0], 10.0, 1000.0),
        _row(PERSISTENT[1], DETECTOR_ROSTER[1], 20.0, 1.0),
    ]
    work = {
        PERSISTENT[0]: {"replaced_reporters": 20},
        PERSISTENT[1]: {"replaced_reporters": 1},
    }
    selected = select_fit_cell(
        rows,
        selector_order=PERSISTENT,
        detector_order=DETECTOR_ROSTER,
        switch_work=work,
    )
    poisoned = [{**row, "validation": {"mean_censored_detection_delay_steps": -9999.0}} for row in rows]
    changed = select_fit_cell(
        poisoned,
        selector_order=PERSISTENT,
        detector_order=DETECTOR_ROSTER,
        switch_work=work,
    )

    assert selected["selector"] == PERSISTENT[0]
    assert changed["selector"] == selected["selector"]
    assert changed["detector"] == selected["detector"]


def test_fit_cell_tie_breaks_on_switches_then_declared_order() -> None:
    rows = [
        _row(PERSISTENT[0], DETECTOR_ROSTER[1], 10.0, 0.0),
        _row(PERSISTENT[1], DETECTOR_ROSTER[0], 10.0, 0.0),
    ]
    work = {
        PERSISTENT[0]: {"replaced_reporters": 20},
        PERSISTENT[1]: {"replaced_reporters": 5},
    }

    selected = select_fit_cell(
        rows,
        selector_order=PERSISTENT,
        detector_order=DETECTOR_ROSTER,
        switch_work=work,
    )

    assert selected["selector"] == PERSISTENT[1]
    assert selected["detector"] == DETECTOR_ROSTER[0]


def test_cli_dry_run_declares_full_parallel_denominator_without_source() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_persistent_selector_detector_matrix.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)

    assert payload["ready"] is True
    assert payload["selector_detector_cells"] == 21
    assert payload["retained_grid_rows"] == 504
    assert payload["scientific_run"] is False
    assert payload["writes_output"] is False
    assert payload["opens_source_data"] is False
    assert payload["evaluation_2019_opened"] is False
