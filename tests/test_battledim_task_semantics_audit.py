from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.battledim import LeakEvent
from autorole.data.battledim_task_semantics_audit import (
    ARMS,
    diagnostic_start_window,
    exhaustive_eventwise_k4_ceiling,
    load_task_semantics_config,
    summarize_leak_structure,
    summarize_residual_structure,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_task_semantics_root_cause.yaml"
RUNNER = ROOT / "scripts/data/run_battledim_task_semantics_audit.py"


def _event(pipe_id: str, start: int, ten: int, end: int) -> LeakEvent:
    return LeakEvent(pipe_id, start, ten, ten, end, 1.0, "abrupt" if start == ten else "incipient")


def test_config_freezes_parent_task_and_diagnostic_boundaries() -> None:
    config = load_task_semantics_config(CONFIG)

    assert config["source"]["parent_result_sha256"] == (
        "140977437a867a2d5d9e95143018a408b822b4258b59c909e345f467c70adc00"
    )
    assert tuple(config["frozen_recomputation"]["arm_roster"]) == ARMS
    assert config["metric_audit"]["official_delay_reference"] == "leak_start_time"
    assert config["metric_audit"]["diagnostic_start_window_is_not_a_corrected_online_evaluator"]
    assert config["action_space_ceiling"]["legal_or_deployable"] is False
    assert config["decision"]["result"] == (
        "REWORK_CONTINUOUS_MULTI_EVENT_TASK_BEFORE_MODEL_SELECTION"
    )
    assert config["split"]["evaluation_2019_opened"] is False


def test_config_rejects_metric_reinterpretation(tmp_path: Path) -> None:
    path = tmp_path / "mutated.yaml"
    path.write_text(
        CONFIG.read_text(encoding="utf-8").replace(
            "official_delay_reference: leak_start_time",
            "official_delay_reference: ten_percent_onset",
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="metric audit changed"):
        load_task_semantics_config(path)


def test_leak_structure_counts_overlap_and_clean_partitions() -> None:
    # Use the frozen IDs so this exercises the roster guard without source files.
    ids = ("p257", "p232", "p461", "p673", "p427", "p628", "p538", "p866", "p31", "p654", "p183", "p810", "p158", "p369")
    events = tuple(_event(pipe, index + 2, index + 2, index + 8) for index, pipe in enumerate(ids))
    rates = np.zeros((24, len(events)), dtype=np.float64)
    for index, event in enumerate(events):
        rates[event.start_step : event.end_step_exclusive, index] = 1.0
    data = SimpleNamespace(
        leak_events=events,
        leak_rates=rates,
        sensors=SimpleNamespace(
            x=np.zeros((24, 3, 1)),
            split=SimpleNamespace(train=np.arange(12), val=np.arange(12, 24)),
        ),
    )

    result = summarize_leak_structure(data)

    assert result["steps"] == 24
    assert sum(result["active_leak_count_histogram"].values()) == 24
    assert result["minimum_overlapping_other_events"] >= 5
    assert result["all_events_overlap_at_least_two_others"]
    assert result["events"][0]["pipe_id"] == "p257"


def test_residual_structure_exposes_common_mode_and_clean_denominator() -> None:
    time = np.arange(12, dtype=np.float64)
    signal = time**2
    pressure = np.stack((signal, 2.0 * signal + 3.0, 0.5 * signal - 4.0), axis=1)
    rates = np.zeros((12, 1), dtype=np.float64)
    rates[8:, 0] = 1.0

    result = summarize_residual_structure(pressure, rates, lag_steps=2)

    assert result["residual_rows"] == 10
    assert result["clean_residual_rows"] == 6
    assert result["pairwise_correlation_p90"] == pytest.approx(1.0)
    assert result["pairwise_correlation_median"] == pytest.approx(1.0)
    assert result["clean_pca_explained_variance"]["pc1"] == pytest.approx(1.0)


def test_start_window_counts_early_hits_without_calling_it_online_corrected() -> None:
    scores = np.zeros((30, 3), dtype=np.float64)
    mask = np.ones_like(scores, dtype=bool)
    event = _event("p31", 10, 16, 25)
    scores[12, 1] = 2.0
    scores[18, 2] = 2.0

    result = diagnostic_start_window(
        scores, mask, (event,), threshold=1.0, post_ten_percent_steps=4
    )

    row = result["event_rows"][0]
    assert row["first_alarm_delay_from_start_steps"] == 2
    assert row["first_alarm_offset_from_ten_percent_steps"] == -4
    assert row["alarm_steps_before_ten_percent"] == 1
    assert result["total_alarm_steps_before_ten_percent"] == 1


def test_exhaustive_ceiling_is_eventwise_and_explicitly_illegal() -> None:
    scores = np.zeros((80, 5), dtype=np.float64)
    fit = (_event("f0", 10, 12, 20), _event("f1", 30, 32, 40))
    validation = (_event("v0", 50, 52, 60), _event("v1", 65, 67, 75))
    scores[8:10] = 0.1
    scores[28:30] = 0.1
    scores[52, 0] = 2.0
    scores[67, 4] = 2.0

    result = exhaustive_eventwise_k4_ceiling(
        scores,
        fit,
        validation,
        pre_steps=2,
        post_steps=4,
        target_false_alarm_rate=0.05,
        batch_size=2,
    )

    assert result["combinations"] == 5
    assert result["best_detection_delay_steps"] == [0, 0]
    assert result["best_post_outcome_subsets"][0] is not None
    assert result["legal_or_deployable"] is False


def test_runner_default_is_nonwriting_and_does_not_open_source(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    spec = importlib.util.spec_from_file_location("battledim_task_semantics_runner", RUNNER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(
        module,
        "load_battledim_dataset",
        lambda *_args, **_kwargs: pytest.fail("dry run opened BattLeDIM source data"),
    )
    monkeypatch.setattr(
        module,
        "_exclusive_json",
        lambda *_args, **_kwargs: pytest.fail("dry run attempted publication"),
    )

    assert module.main([]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["scientific_run"] is False
    assert payload["opens_source_data"] is False
    assert payload["writes_output"] is False
    assert payload["parallel_frozen_arms"] == 5
    assert payload["evaluation_2019_opened"] is False


def test_runner_captures_repository_state_before_project_imports() -> None:
    source = RUNNER.read_text(encoding="utf-8")
    assert source.index("LAUNCH_STATE = _repository_state()") < source.index(
        "from autorole.data.battledim import"
    )
