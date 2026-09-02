from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from autorole.data.battledim import LeakEvent
from autorole.data.battledim_matched_detection import (
    LEGAL_CONTROLS,
    causal_rolling_tail_scores,
    evaluate_matched_detection_gate,
    exact_detection_static_subset,
    load_matched_detection_config,
    round_robin_mask,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/battledim_matched_detection_pilot.yaml"


def test_config_freezes_false_alarm_budget_and_optimistic_protocol_boundary() -> None:
    config = load_matched_detection_config(CONFIG)

    assert config["local_score"]["history_grid_steps"] == [288, 2016, 8064]
    assert config["source"]["network_sha256"] == (
        "a7551b86745f4cc3433c78e60023077fa1386947d4d35372ffd3a0405622b436"
    )
    assert config["detection"]["target_fit_false_alarm_rate"] == 0.05
    assert config["reporting"]["reports_per_step"] == 4
    assert tuple(config["controls"]) == LEGAL_CONTROLS
    assert config["boundaries"]["ideal_continuous_timers_have_no_collision_or_latency_measurement"]
    assert not config["split"]["evaluation_2019_opened"]


def test_rolling_tail_score_is_local_causal_and_excludes_current() -> None:
    values = np.arange(24, dtype=np.float64).reshape(12, 2)
    steps = np.asarray([6, 7, 8])
    baseline = causal_rolling_tail_scores(
        values, steps=steps, history_steps=4, earliest_history_step=1
    )
    poisoned = values.copy()
    poisoned[9:] = -1e9
    poisoned[2:6, 1] = 1e9
    changed = causal_rolling_tail_scores(
        poisoned, steps=steps, history_steps=4, earliest_history_step=1
    )

    assert np.array_equal(baseline[steps, 0], changed[steps, 0])
    assert baseline[6, 0] == pytest.approx(-np.log10(1.0 / 5.0))
    assert baseline[6, 1] != changed[6, 1]


def _event(pipe: str, start: int, ten: int) -> LeakEvent:
    return LeakEvent(pipe, start, ten, ten, ten + 10, 1.0, "abrupt")


def test_exact_detection_static_subset_matches_known_optimum() -> None:
    scores = np.zeros((50, 5), dtype=np.float64)
    events = (_event("a", 10, 12), _event("b", 30, 32))
    for event in events:
        scores[event.start_step - 2 : event.start_step] = 1.0
    scores[12, 0] = 2.0
    scores[32, 4] = 2.0

    subset = exact_detection_static_subset(
        scores,
        events,
        k=2,
        pre_steps=2,
        post_steps=3,
        target_false_alarm_rate=0.05,
        batch_size=2,
    )

    assert subset == (0, 4)


def test_round_robin_is_outcome_independent_and_exactly_bounded() -> None:
    mask = round_robin_mask((20, 7), 3)

    assert np.array_equal(np.sum(mask, axis=1), np.full(20, 3))
    assert np.all(np.sum(mask, axis=0) >= 8)


def _arm(
    delays: list[int],
    *,
    false_alarm_rate: float = 0.04,
    failures: int = 0,
) -> dict[str, object]:
    return {
        "validation_detection_delay_steps": delays,
        "validation_mean_censored_detection_delay_steps": float(np.mean(delays)),
        "validation_detection_failures": failures,
        "validation_false_alarm_rate": false_alarm_rate,
        "validation_false_alarm_denominator": 432,
        "fit_false_alarm_rate": 0.052,
    }


def test_gate_promotes_only_matched_false_alarm_casewise_gain() -> None:
    config = load_matched_detection_config(CONFIG)
    candidate = _arm([1] * 6)
    controls = {name: _arm([4] * 6) for name in LEGAL_CONTROLS}

    result = evaluate_matched_detection_gate(
        candidate,
        controls,
        report_counts=np.full(100, 4),
        gate=config["gate"],
    )

    assert result["decision"] == "PROMOTE_EXPLICIT_COLLISION_AND_SEQUENTIAL_DETECTION_SUCCESSOR"
    assert result["event_wins"] == 6
    assert all(result["checks"].values())


def test_gate_closes_optimistic_local_score_when_static_is_stronger() -> None:
    config = load_matched_detection_config(CONFIG)
    candidate = _arm([28, 73, 51, 73, 0, 73], false_alarm_rate=0.007, failures=3)
    controls = {
        name: _arm([40, 73, 49, 56, 0, 0], false_alarm_rate=0.012, failures=1)
        for name in LEGAL_CONTROLS
    }

    result = evaluate_matched_detection_gate(
        candidate,
        controls,
        report_counts=np.full(100, 4),
        gate=config["gate"],
    )

    assert result["decision"] == "CLOSE_BATTLEDIM_CURRENT_LOCAL_SCORE_REPORTING_FAMILY"
    assert result["positive_delay_events"] == 1
    assert not result["checks"]["detection_failures"]


def test_equal_zero_delay_does_not_count_as_a_case_win() -> None:
    config = load_matched_detection_config(CONFIG)
    candidate = _arm([0, 1, 1, 1, 1, 1])
    controls = {name: _arm([0, 4, 4, 4, 4, 4]) for name in LEGAL_CONTROLS}

    result = evaluate_matched_detection_gate(
        candidate,
        controls,
        report_counts=np.full(10, 4),
        gate=config["gate"],
    )

    assert result["event_delay_gains"][0] == 0.0
    assert result["event_wins"] == 5


def test_cli_dry_run_is_nonwriting_and_keeps_2019_closed() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/data/run_battledim_matched_detection.py", "--dry-run"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(result.stdout)

    assert payload["ready"] is True
    assert payload["evaluation_2019_opened"] is False
    assert payload["writes_output"] is False
    assert payload["training"] is False
    assert payload["hardware"] is False


def test_config_rejects_false_alarm_mutation(tmp_path: Path) -> None:
    text = CONFIG.read_text(encoding="utf-8").replace(
        "target_fit_false_alarm_rate: 0.05", "target_fit_false_alarm_rate: 0.10"
    )
    path = tmp_path / "mutated.yaml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="metric changed"):
        load_matched_detection_config(path)
