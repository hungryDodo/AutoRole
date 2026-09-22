"""Source-free contract checks for the BATADAL temporal accumulation audit."""

import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from autorole.data.batadal import BatadalAttackInterval
from autorole.data.batadal_all_scada_temporal import (
    causal_ewma_positive_excess,
    causal_two_of_w,
    higher_quantile,
    reconstruct_all_scada_predictive_statistic,
    refractory_emissions,
    select_largest_count_window,
    temporal_gate,
)
from autorole.data.batadal_pressure_metrics import detection_metrics
from autorole.data.batadal_all_scada_temporal_config import load, load_text


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/batadal_all_scada_temporal_accumulation_rootcause_v1.yaml"


def test_config_is_exact_and_rejects_window_source_or_gate_mutation() -> None:
    config = load(CONFIG)
    assert config["arms"]["ewma_normalized_excess"]["window_source"] == "count_2ofW"
    text = CONFIG.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="config changed"):
        load_text(text.replace("window_source: count_2ofW", "window_source: independent_grid"))
    with pytest.raises(ValueError, match="config changed"):
        load_text(text.replace("development_required_episode_hits: 7", "development_required_episode_hits: 6"))


def test_runner_dry_run_opens_nothing_and_writes_nothing() -> None:
    completed = subprocess.run(
        [sys.executable, "scripts/data/run_batadal_all_scada_temporal_accumulation_rootcause.py"],
        cwd=ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    payload = json.loads(completed.stdout)
    assert payload["ready"] is True
    assert payload["opens_source"] is False
    assert payload["opens_parent_config"] is False
    assert payload["opens_parent_result"] is False
    assert payload["opens_sealed_test"] is False
    assert payload["writes_output"] is False


def test_count_is_inclusive_truncated_causal_and_strict_at_ties() -> None:
    raw = np.asarray([False, True, True, False, False, False], dtype=bool)
    assert causal_two_of_w(raw, 3).tolist() == [False, False, True, True, False, False]
    assert causal_two_of_w(np.asarray([True, True], dtype=bool), 3).tolist() == [False, True]
    baseline = causal_two_of_w(raw, 3)
    future = raw.copy(); future[5] = True
    assert causal_two_of_w(future, 3)[:5].tolist() == baseline[:5].tolist()


def test_refractory_is_direct_strictly_more_than_24_and_suppresses_output_only() -> None:
    active = np.zeros(29, dtype=bool); active[[0, 24, 25, 28]] = True
    assert np.flatnonzero(refractory_emissions(active)).tolist() == [0, 25]
    suppressed = refractory_emissions(active, suppress_first=24)
    assert np.flatnonzero(suppressed).tolist() == [24]


def test_deterministic_largest_window_and_none() -> None:
    selected, candidates = select_largest_count_window(np.zeros(12), 0.0)
    assert selected == 24
    assert set(candidates) == {"3", "4", "6", "8", "12", "24"}
    selected, _ = select_largest_count_window(np.ones(3), 0.0)
    assert selected is None


def test_ewma_recurrence_reset_update_order_and_tie() -> None:
    state = causal_ewma_positive_excess(np.asarray([2.0, 2.0, 1.0]), 1.0, 3)
    np.testing.assert_allclose(state, [0.5, 0.75, 0.375])
    # The first update is tested immediately, and equality is not an alarm.
    assert state[0] == pytest.approx(0.5)
    # A selector h equal to this state would not activate under strict comparison.
    assert not (state[0] > 0.5)


def test_warmup_suppression_keeps_causal_window_state() -> None:
    raw = np.zeros(26, dtype=bool); raw[[22, 23]] = True
    trace = causal_two_of_w(raw, 3, suppress_first=24)
    # Pre-warmup hits are suppressed as outputs but still enter the t=24 window.
    assert not trace[23]
    assert trace[24]


def test_invalid_and_nonfinite_inputs_fail_closed() -> None:
    with pytest.raises(ValueError):
        higher_quantile(np.asarray([np.nan]))
    with pytest.raises(ValueError):
        causal_ewma_positive_excess(np.asarray([1.0]), 0.0, 3)
    with pytest.raises(ValueError):
        causal_two_of_w(np.asarray([0, 1]), 3)
    with pytest.raises(ValueError):
        refractory_emissions(np.asarray([1, 0], dtype=np.int8))


def test_gate_rejects_monitor_failure() -> None:
    prospective = {"metrics": {"operational_episode_hits": [True] * 7}, "evaluable_metrics": {"emitted_false_alarms_per_1000_evaluable_safe_hours": 0.0}}
    count = {"selected_window": 24, "selector_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0}, "monitor_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 10.1}, "prospective": prospective}
    ewma = {"selected_window": None, "prospective": None}
    gate = temporal_gate(count, ewma)
    assert not gate["count_eligible_successor"]
    assert gate["decision"] == "REJECT_TEMPORAL_ACCUMULATION"


def test_gate_attributes_a_split_calibration_pass_before_temporal_necessity() -> None:
    prospective = {"metrics": {"operational_episode_hits": [True] * 7}, "evaluable_metrics": {"emitted_false_alarms_per_1000_evaluable_safe_hours": 0.0}}
    split = {"selector_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0}, "monitor_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0}, "prospective": prospective}
    none = {"selected_window": None, "prospective": None}
    gate = temporal_gate(none, none, split)
    assert gate["split_consecutive2_control_gate_pass"]
    assert gate["decision"] == "ADVANCE_SPLIT_CALIBRATION_SIGNAL_TEMPORAL_NOT_NECESSARY"


def test_gate_attributes_temporal_signal_only_when_split_control_fails() -> None:
    passing = {"selected_window": 24,
        "selector_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0},
        "monitor_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0},
        "prospective": {"metrics": {"operational_episode_hits": [True] * 7},
                        "evaluable_metrics": {"emitted_false_alarms_per_1000_evaluable_safe_hours": 0.0}}}
    failing_split = {**passing, "selected_window": None,
        "prospective": {"metrics": {"operational_episode_hits": [True] * 6 + [False]},
                        "evaluable_metrics": {"emitted_false_alarms_per_1000_evaluable_safe_hours": 0.0}}}
    absent = {"selected_window": None, "prospective": None}
    gate = temporal_gate(passing, absent, failing_split)
    assert gate["count_eligible_successor"]
    assert not gate["split_consecutive2_control_gate_pass"]
    assert gate["decision"] == "ADVANCE_TEMPORAL_COUNT"


def test_split_control_pass_blocks_temporal_specific_eligibility_flags() -> None:
    passing = {"selected_window": 24,
        "selector_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0},
        "monitor_false_alarm_rate": {"emitted_false_alarms_per_1000_safe_hours": 0.0},
        "prospective": {"metrics": {"operational_episode_hits": [True] * 7},
                        "evaluable_metrics": {"emitted_false_alarms_per_1000_evaluable_safe_hours": 0.0}}}
    gate = temporal_gate(passing, passing, passing)
    assert gate["count_arm_gate_pass"] and gate["ewma_arm_gate_pass"]
    assert gate["split_consecutive2_control_gate_pass"]
    assert not gate["count_eligible_successor"]
    assert not gate["ewma_eligible_successor"]
    assert gate["decision"] == "ADVANCE_SPLIT_CALIBRATION_SIGNAL_TEMPORAL_NOT_NECESSARY"


def _intervals() -> tuple[BatadalAttackInterval, ...]:
    base = np.datetime64("2020-01-01T00", "h")
    return tuple(BatadalAttackInterval(f"a{n}", base, base, 100 + n, 101 + n) for n in range(7))


def test_monkeypatched_parent_predictive_replay_is_exact(monkeypatch: pytest.MonkeyPatch) -> None:
    import autorole.data.batadal_all_scada_rootcause as rootcause

    normal = np.zeros((8761, 1)); development = np.zeros((4177, 1))
    empty_normal = np.empty((8761, 0), dtype=np.int8); empty_dev = np.empty((4177, 0), dtype=np.int8)
    timestamps = np.datetime64("2020-01-01T00", "h") + np.arange(8761)
    dev_timestamps = np.datetime64("2021-01-01T00", "h") + np.arange(4177)
    monkeypatch.setattr(rootcause, "_validate_frozen_boundary", lambda *_args: None)
    monkeypatch.setattr(rootcause, "_select_modality", lambda *_args: (normal, empty_normal, development, empty_dev, {}))
    monkeypatch.setattr(rootcause, "causal_ridge_predictive_scores", lambda continuous, *_args: continuous)
    monkeypatch.setattr(rootcause, "score_causal_status", lambda status, *_args: status.astype(float))
    calibration_p, development_p = np.exp(-2.0), np.exp(-3.0)
    monkeypatch.setattr(rootcause, "add_one_upper_tail_pvalues", lambda _reference, values: np.full((len(values), 1), calibration_p if len(values) == 877 else development_p))
    intervals = _intervals(); truth = np.zeros(4177, dtype=bool)
    for event in intervals: truth[event.start_step] = True
    statistic = np.full(4177, 3.0); statistic[:24] = 0.0
    raw, active, emitted = rootcause.strict_persisted_alarm_trace(statistic, 2.0)
    metrics = detection_metrics(active, emitted, truth, intervals)
    retained = {"cells": {"all_scada_predictive": {"threshold": 2.0, "metrics": metrics,
        "audit": {"statistic": statistic.tolist(), "raw_exceedance": raw.tolist(), "active": active.tolist(), "emitted": emitted.tolist()},
        "model_parameters": {"ridge": {}, "status_counts": []}}}}
    data = SimpleNamespace(normal=SimpleNamespace(timestamps=timestamps), development_timestamps=dev_timestamps, official_attack_mask=truth, attack_intervals=intervals)
    replay = reconstruct_all_scada_predictive_statistic(data, {}, retained)
    assert all(replay["parent_replay"].values())
    assert replay["statistic"] == statistic.tolist()
