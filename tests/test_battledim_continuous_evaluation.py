from __future__ import annotations

import numpy as np
import pytest

from autorole.data.battledim import LeakEvent
from autorole.data.battledim_continuous_evaluation import (
    LeakAlarm,
    emit_hysteretic_alarms,
    evaluate_incremental_alarm_stream,
    incremental_leak_windows,
)


def _event(pipe: str, start: int, end: int = 100) -> LeakEvent:
    return LeakEvent(pipe, start, start + 2, start + 4, end, 1.0, "incipient")


def test_incremental_windows_are_true_start_anchored_and_disjoint() -> None:
    events = (_event("p1", 10), _event("p2", 30))

    windows = incremental_leak_windows(
        events,
        evaluation_start_step=5,
        evaluation_stop_step=60,
        response_horizon_steps=10,
    )

    assert [(row.pipe_id, row.start_step, row.stop_step_exclusive) for row in windows] == [
        ("p1", 10, 20),
        ("p2", 30, 40),
    ]


def test_overlapping_response_windows_fail_closed() -> None:
    with pytest.raises(ValueError, match="response windows overlap"):
        incremental_leak_windows(
            (_event("p1", 10), _event("p2", 15)),
            evaluation_start_step=0,
            evaluation_stop_step=40,
            response_horizon_steps=10,
        )


def test_truncated_or_post_leak_response_window_fails_closed() -> None:
    with pytest.raises(ValueError, match="full active response window"):
        incremental_leak_windows(
            (_event("p1", 10, end=16),),
            evaluation_start_step=0,
            evaluation_stop_step=40,
            response_horizon_steps=10,
        )


def test_hysteretic_alarm_requires_persistence_and_rearm() -> None:
    statistic = np.asarray([0, 2, 2, 2, 0, 0, 2, 2, 0], dtype=np.float64)
    sensors = np.asarray([0, 1, 2, 1, 0, 0, 2, 1, 0], dtype=np.int64)

    alarms = emit_hysteretic_alarms(
        statistic,
        sensors,
        start_step=0,
        stop_step=9,
        threshold=1.0,
        persistence_steps=2,
        rearm_below_steps=2,
    )

    assert alarms == (LeakAlarm(2, 2, 2.0), LeakAlarm(7, 1, 2.0))


def test_alarm_emission_is_prefix_causal() -> None:
    statistic = np.asarray([0, 2, 2, 0, 0, 2, 2, 0], dtype=np.float64)
    sensors = np.arange(8, dtype=np.int64)
    before = emit_hysteretic_alarms(
        statistic,
        sensors,
        start_step=0,
        stop_step=5,
        threshold=1.0,
        persistence_steps=2,
        rearm_below_steps=2,
    )
    poisoned = statistic.copy()
    poisoned[5:] = 1e9
    after = emit_hysteretic_alarms(
        poisoned,
        sensors,
        start_step=0,
        stop_step=5,
        threshold=1.0,
        persistence_steps=2,
        rearm_below_steps=2,
    )

    assert before == after == (LeakAlarm(2, 2, 2.0),)


def test_full_stream_counts_true_false_redundant_and_missing_alarms() -> None:
    events = (_event("p1", 10), _event("p2", 30))
    distances = np.asarray([[0, 2, 4], [3, 1, 0]], dtype=np.int16)
    alarms = (
        LeakAlarm(6, 0, 2.0),
        LeakAlarm(12, 1, 3.0),
        LeakAlarm(14, 2, 2.5),
        LeakAlarm(25, 0, 4.0),
    )

    result = evaluate_incremental_alarm_stream(
        alarms,
        events,
        distances,
        evaluation_start_step=5,
        evaluation_stop_step=50,
        response_horizon_steps=10,
        year_steps=100,
    )

    assert result["true_positives"] == 1
    assert result["false_positives"] == 2
    assert result["redundant_alarms"] == 1
    assert result["false_negatives"] == 1
    assert result["mean_censored_detection_delay_steps"] == 6.5
    assert result["mean_detected_localization_hops"] == 2.0
    assert result["mean_censored_localization_hops"] == 3.5
    assert result["background_steps"] == 25
    assert result["false_alarms_per_year"] == 8.0
    assert [row["detection_delay_steps"] for row in result["event_rows"]] == [2, 11]


def test_duplicate_or_out_of_order_alarm_steps_are_rejected() -> None:
    kwargs = dict(
        events=(_event("p1", 10),),
        sensor_to_leak_hops=np.asarray([[0, 1]], dtype=np.int16),
        evaluation_start_step=5,
        evaluation_stop_step=30,
        response_horizon_steps=10,
    )
    with pytest.raises(ValueError, match="strictly chronological"):
        evaluate_incremental_alarm_stream(
            (LeakAlarm(12, 0, 1.0), LeakAlarm(12, 1, 2.0)), **kwargs
        )


def test_failure_censor_is_horizon_plus_one() -> None:
    result = evaluate_incremental_alarm_stream(
        (),
        (_event("p1", 10),),
        np.asarray([[0, 1]], dtype=np.int16),
        evaluation_start_step=5,
        evaluation_stop_step=30,
        response_horizon_steps=10,
    )

    assert result["event_rows"][0]["detection_delay_steps"] == 11
    assert result["mean_censored_detection_delay_steps"] == 11.0
    assert result["mean_censored_localization_hops"] == 2.0
    assert result["actionable_precision"] == 0.0
