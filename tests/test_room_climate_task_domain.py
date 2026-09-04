from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.room_climate_reporting_models import RidgeLogistic
from autorole.data.room_climate_task_domain import (
    MECHANISMS,
    WINDOWS,
    _fit_protocol,
    _score,
    load_task_domain_config,
    stable_trailing_mask,
)
from autorole.data.room_climate_timing_content import EventFeatureTrace


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_task_domain_audit.yaml"
RUNNER = ROOT / "scripts/data/run_room_climate_task_domain_audit.py"


def _trace(
    case_id: str = "A_01",
    *,
    labels: np.ndarray | None = None,
    seconds: np.ndarray | None = None,
) -> EventFeatureTrace:
    if labels is None:
        labels = np.asarray([0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0], dtype=np.int8)
    if seconds is None:
        seconds = np.asarray([0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300])
    labels = np.asarray(labels, dtype=np.int8)
    seconds = np.asarray(seconds, dtype=np.int64)
    features = np.column_stack(
        (
            np.linspace(-1.0, 1.0, len(labels)),
            labels.astype(np.float64) * 0.8 - 0.4,
            np.sin(np.arange(len(labels), dtype=np.float64)),
        )
    )
    reports = np.arange(len(labels)) % 3 == 0
    return EventFeatureTrace(
        case_id,
        case_id[0],
        int(case_id.split("_")[1]),
        features,
        labels,
        np.resize(np.arange(1, 5, dtype=np.int64), len(labels)),
        seconds * 1000,
        reports,
        int(np.count_nonzero(reports)),
        int(np.count_nonzero(reports)),
        2,
    )


def test_config_freezes_parallel_matrix_and_held_boundary(tmp_path: Path) -> None:
    config = load_task_domain_config(CONFIG)
    assert tuple(config["task_boundary"]["stable_trailing_window_seconds"]) == WINDOWS
    assert tuple(
        (row["representation"], row["schedule"])
        for row in config["fixed_trace"]["mechanisms"]
    ) == MECHANISMS
    assert config["limits"]["maximum_decoder_fits"] == 30
    assert config["source"]["held_location_C_opened"] is False
    changed = tmp_path / "changed.yaml"
    changed.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "stable_trailing_window_seconds: [0, 60, 180]",
            "stable_trailing_window_seconds: [0, 90, 180]",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="window roster"):
        load_task_domain_config(changed)


def test_stable_trailing_mask_requires_complete_class_pure_history() -> None:
    trace = _trace()
    assert stable_trailing_mask(trace, 0).tolist() == [True] * 11
    assert stable_trailing_mask(trace, 60).tolist() == [
        False,
        False,
        True,
        False,
        False,
        True,
        True,
        False,
        False,
        True,
        True,
    ]
    assert stable_trailing_mask(trace, 180).tolist() == [False] * 11
    with pytest.raises(ValueError, match="not frozen"):
        stable_trailing_mask(trace, 90)


def test_stable_mask_prefix_cannot_change_from_future_labels() -> None:
    trace = _trace()
    original = stable_trailing_mask(trace, 60)
    changed_labels = np.array(trace.labels, copy=True)
    changed_labels[8:] = 1 - changed_labels[8:]
    altered = stable_trailing_mask(replace(trace, labels=changed_labels), 60)
    np.testing.assert_array_equal(original[:8], altered[:8])


def test_masked_fit_and_score_keep_full_trace_work() -> None:
    labels = np.asarray([0] * 8 + [1] * 8 + [0] * 8, dtype=np.int8)
    seconds = np.arange(len(labels), dtype=np.int64) * 30
    traces = tuple(
        _trace(f"A_{index:02d}", labels=labels, seconds=seconds)
        for index in range(1, 4)
    )
    config = load_task_domain_config(CONFIG)
    fitted = _fit_protocol(traces[:2], traces[2:], 60, config)
    result_zero = _score(fitted.decoder, fitted.threshold, traces, 0, config)
    result_stable = _score(fitted.decoder, fitted.threshold, traces, 60, config)
    assert result_zero["source_rows"] == result_stable["source_rows"] == 72
    assert result_zero["full_trace_work"] == result_stable["full_trace_work"]
    assert result_stable["eligible_rows"] < result_zero["eligible_rows"]
    assert result_stable["excluded_rows"] > 0


def test_score_rejects_mask_that_loses_a_class() -> None:
    trace = _trace(
        labels=np.asarray([0] * 7 + [1] * 4, dtype=np.int8),
        seconds=np.arange(11, dtype=np.int64) * 30,
    )
    mean = np.zeros(3, dtype=np.float64)
    scale = np.ones(3, dtype=np.float64)
    coefficients = np.zeros(4, dtype=np.float64)
    model = RidgeLogistic(mean, scale, coefficients, 1, True)
    with pytest.raises(ValueError, match="lost a class"):
        _score(model, 0.5, (trace,), 180, load_task_domain_config(CONFIG))


def test_runner_dry_run_is_nonwriting_and_bounded() -> None:
    completed = subprocess.run(
        [sys.executable, str(RUNNER)],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    result = json.loads(completed.stdout)
    assert result == {
        "decoder_fits": 30,
        "hardware": False,
        "held_location_C_opened": False,
        "mechanisms": 5,
        "ready": True,
        "scientific_run": False,
        "windows_seconds": [0, 60, 180],
        "writes_output": False,
    }


def test_handwritten_files_remain_below_review_limit() -> None:
    paths = (
        CONFIG,
        ROOT / "src/autorole/data/room_climate_task_domain.py",
        RUNNER,
        Path(__file__),
    )
    assert {path.name: len(path.read_text(encoding="utf-8").splitlines()) for path in paths} == {
        "room_climate_task_domain_audit.yaml": 115,
        "room_climate_task_domain.py": 496,
        "run_room_climate_task_domain_audit.py": 231,
        "test_room_climate_task_domain.py": 178,
    }
