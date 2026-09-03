"""Chronological incremental-leak alarm semantics for BattLeDIM development data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from autorole.data.battledim import LeakEvent


@dataclass(frozen=True)
class LeakAlarm:
    """One causal alarm emitted by a whole arm at a concrete decision step."""

    step: int
    sensor_index: int
    score: float

    def __post_init__(self) -> None:
        if self.step < 0 or self.sensor_index < 0 or not np.isfinite(self.score):
            raise ValueError("BattLeDIM alarm fields are invalid")


@dataclass(frozen=True)
class IncrementalLeakWindow:
    event_index: int
    pipe_id: str
    start_step: int
    stop_step_exclusive: int

    def __post_init__(self) -> None:
        if (
            self.event_index < 0
            or not self.pipe_id
            or self.start_step < 0
            or self.stop_step_exclusive <= self.start_step
        ):
            raise ValueError("BattLeDIM incremental event window is invalid")


def incremental_leak_windows(
    events: Iterable[LeakEvent],
    *,
    evaluation_start_step: int,
    evaluation_stop_step: int,
    response_horizon_steps: int,
) -> tuple[IncrementalLeakWindow, ...]:
    """Build disjoint true-start response windows for incremental new-leak detection."""

    ordered = tuple(sorted(events, key=lambda event: (event.start_step, event.pipe_id)))
    if (
        not ordered
        or evaluation_start_step < 0
        or evaluation_stop_step <= evaluation_start_step
        or response_horizon_steps < 1
        or len({event.pipe_id for event in ordered}) != len(ordered)
    ):
        raise ValueError("BattLeDIM incremental window inputs are invalid")
    windows = tuple(
        IncrementalLeakWindow(
            event_index=index,
            pipe_id=event.pipe_id,
            start_step=event.start_step,
            stop_step_exclusive=event.start_step + response_horizon_steps,
        )
        for index, event in enumerate(ordered)
    )
    if any(
        window.start_step < evaluation_start_step
        or window.stop_step_exclusive > evaluation_stop_step
        or window.stop_step_exclusive > event.end_step_exclusive
        for window, event in zip(windows, ordered)
    ):
        raise ValueError("BattLeDIM event lacks one full active response window")
    if any(
        current.stop_step_exclusive > following.start_step
        for current, following in zip(windows, windows[1:])
    ):
        raise ValueError("BattLeDIM incremental event response windows overlap")
    return windows


def emit_hysteretic_alarms(
    statistic: np.ndarray,
    sensor_index: np.ndarray,
    *,
    start_step: int,
    stop_step: int,
    threshold: float,
    persistence_steps: int,
    rearm_below_steps: int,
) -> tuple[LeakAlarm, ...]:
    """Emit rising alarms causally; sustained excursions require a below-threshold rearm."""

    values = np.asarray(statistic, dtype=np.float64)
    locations = np.asarray(sensor_index, dtype=np.int64)
    if (
        values.ndim != 1
        or locations.shape != values.shape
        or not np.all(np.isfinite(values))
        or np.any(locations < 0)
        or not 0 <= start_step < stop_step <= len(values)
        or not np.isfinite(threshold)
        or persistence_steps < 1
        or rearm_below_steps < 1
    ):
        raise ValueError("BattLeDIM alarm-emission inputs are invalid")
    alarms: list[LeakAlarm] = []
    armed = True
    above = 0
    below = 0
    for step in range(start_step, stop_step):
        if values[step] >= threshold:
            above += 1
            below = 0
        else:
            above = 0
            below += 1
        if armed and above >= persistence_steps:
            alarms.append(LeakAlarm(step, int(locations[step]), float(values[step])))
            armed = False
            above = 0
        elif not armed and below >= rearm_below_steps:
            armed = True
            below = 0
    return tuple(alarms)


def evaluate_incremental_alarm_stream(
    alarms: Sequence[LeakAlarm],
    events: Iterable[LeakEvent],
    sensor_to_leak_hops: np.ndarray,
    *,
    evaluation_start_step: int,
    evaluation_stop_step: int,
    response_horizon_steps: int,
    year_steps: int = 105_120,
) -> dict[str, object]:
    """Score a full chronological alarm stream without isolated truth-centered windows."""

    ordered_events = tuple(sorted(events, key=lambda event: (event.start_step, event.pipe_id)))
    windows = incremental_leak_windows(
        ordered_events,
        evaluation_start_step=evaluation_start_step,
        evaluation_stop_step=evaluation_stop_step,
        response_horizon_steps=response_horizon_steps,
    )
    distances = np.asarray(sensor_to_leak_hops)
    if (
        distances.ndim != 2
        or distances.shape[0] != len(ordered_events)
        or distances.shape[1] < 1
        or np.any(distances < 0)
        or year_steps < 1
    ):
        raise ValueError("BattLeDIM alarm localization distances are invalid")
    if any(
        alarm.step < evaluation_start_step
        or alarm.step >= evaluation_stop_step
        or alarm.sensor_index >= distances.shape[1]
        for alarm in alarms
    ):
        raise ValueError("BattLeDIM alarm leaves the evaluation partition or sensor roster")
    if any(current.step >= following.step for current, following in zip(alarms, alarms[1:])):
        raise ValueError("BattLeDIM alarms must be strictly chronological")

    window_by_step = np.full(evaluation_stop_step - evaluation_start_step, -1, dtype=np.int16)
    for window in windows:
        left = window.start_step - evaluation_start_step
        right = window.stop_step_exclusive - evaluation_start_step
        window_by_step[left:right] = window.event_index
    matched: dict[int, LeakAlarm] = {}
    false_alarms = 0
    redundant_alarms = 0
    alarm_rows = []
    for alarm in alarms:
        event_index = int(window_by_step[alarm.step - evaluation_start_step])
        if event_index < 0:
            outcome = "false_positive_outside_new_leak_window"
            false_alarms += 1
        elif event_index in matched:
            outcome = "redundant_alarm_after_event_detection"
            redundant_alarms += 1
        else:
            outcome = "true_incremental_detection"
            matched[event_index] = alarm
        alarm_rows.append(
            {
                "step": alarm.step,
                "sensor_index": alarm.sensor_index,
                "score": alarm.score,
                "outcome": outcome,
                "event_pipe_id": ordered_events[event_index].pipe_id if event_index >= 0 else None,
            }
        )

    event_rows = []
    delay_values = []
    localization_values = []
    censored_localization_values = []
    failure_localization_hops = int(np.max(distances)) + 1
    for index, (event, window) in enumerate(zip(ordered_events, windows)):
        alarm = matched.get(index)
        detected = alarm is not None
        delay = alarm.step - event.start_step if detected else response_horizon_steps + 1
        localization = int(distances[index, alarm.sensor_index]) if detected else None
        delay_values.append(delay)
        if localization is not None:
            localization_values.append(localization)
        censored_localization = localization if localization is not None else failure_localization_hops
        censored_localization_values.append(censored_localization)
        event_rows.append(
            {
                "pipe_id": event.pipe_id,
                "start_step": event.start_step,
                "window_stop_step_exclusive": window.stop_step_exclusive,
                "detected": detected,
                "detection_step": alarm.step if alarm else None,
                "detection_delay_steps": delay,
                "reporting_sensor_index": alarm.sensor_index if alarm else None,
                "localization_hops": localization,
                "censored_localization_hops": censored_localization,
            }
        )
    true_positives = len(matched)
    false_negatives = len(ordered_events) - true_positives
    background_steps = len(window_by_step) - sum(
        window.stop_step_exclusive - window.start_step for window in windows
    )
    if background_steps <= 0:
        raise ValueError("BattLeDIM evaluation lacks non-onset background steps")
    actionable = true_positives + false_alarms + redundant_alarms
    return {
        "evaluation_start_step": evaluation_start_step,
        "evaluation_stop_step": evaluation_stop_step,
        "response_horizon_steps": response_horizon_steps,
        "event_count": len(ordered_events),
        "background_steps": background_steps,
        "alarm_count": len(alarms),
        "true_positives": true_positives,
        "false_positives": false_alarms,
        "redundant_alarms": redundant_alarms,
        "false_negatives": false_negatives,
        "recall": float(true_positives / len(ordered_events)),
        "actionable_precision": float(true_positives / actionable) if actionable else 0.0,
        "false_alarms_per_year": float(false_alarms * year_steps / background_steps),
        "redundant_alarms_per_year": float(redundant_alarms * year_steps / background_steps),
        "mean_censored_detection_delay_steps": float(np.mean(delay_values)),
        "maximum_censored_detection_delay_steps": int(max(delay_values)),
        "mean_detected_localization_hops": (
            float(np.mean(localization_values)) if localization_values else None
        ),
        "failure_localization_hops": failure_localization_hops,
        "mean_censored_localization_hops": float(np.mean(censored_localization_values)),
        "event_rows": event_rows,
        "alarm_rows": alarm_rows,
    }


__all__ = [
    "IncrementalLeakWindow",
    "LeakAlarm",
    "emit_hysteretic_alarms",
    "evaluate_incremental_alarm_stream",
    "incremental_leak_windows",
]
