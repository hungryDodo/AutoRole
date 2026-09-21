"""Event and pointwise metrics for the frozen BATADAL pressure screen."""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from autorole.data.batadal import BatadalAttackInterval


def episode_delays(
    alarm: np.ndarray, intervals: Iterable[BatadalAttackInterval]
) -> tuple[list[int], list[bool], list[int]]:
    delays, hits, active_hours = [], [], []
    for event in intervals:
        window = np.asarray(alarm[event.start_step : event.end_step_exclusive], dtype=bool)
        observed = np.flatnonzero(window)
        hits.append(bool(observed.size))
        delays.append(int(observed[0]) if observed.size else event.duration_hours)
        active_hours.append(int(np.sum(window)))
    return delays, hits, active_hours


def detection_metrics(
    active: np.ndarray,
    emitted: np.ndarray,
    truth: np.ndarray,
    intervals: Iterable[BatadalAttackInterval],
) -> dict[str, Any]:
    """Score classifications and operational alarm emissions without conflating them."""

    alarm = np.asarray(active, dtype=bool)
    events = np.asarray(emitted, dtype=bool)
    target = np.asarray(truth, dtype=bool)
    roster = tuple(intervals)
    if alarm.shape != target.shape or events.shape != target.shape or len(roster) != 7:
        raise ValueError("BATADAL metric inputs are invalid")
    operational_delays, operational_hits, _ = episode_delays(events, roster)
    classification_delays, classification_hits, active_hours = episode_delays(
        alarm, roster
    )
    durations = np.asarray([event.duration_hours for event in roster], dtype=np.float64)
    tp = int(np.sum(alarm & target))
    fp = int(np.sum(alarm & ~target))
    tn = int(np.sum(~alarm & ~target))
    fn = int(np.sum(~alarm & target))
    tpr = tp / (tp + fn) if tp + fn else 0.0
    tnr = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2.0 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    classification_s_ttd = 1.0 - float(
        np.mean(np.asarray(classification_delays, dtype=np.float64) / durations)
    )
    operational_s_ttd = 1.0 - float(
        np.mean(np.asarray(operational_delays, dtype=np.float64) / durations)
    )
    s_cm = 0.5 * (tpr + tnr)
    false_events = int(np.sum(events & ~target))
    safe_hours = int(np.sum(~target))
    redundant = sum(
        max(0, int(np.sum(events[event.start_step : event.end_step_exclusive])) - 1)
        for event in roster
    )
    return {
        "classification_episode_hits": [bool(value) for value in classification_hits],
        "classification_censored_delay_hours": classification_delays,
        "operational_episode_hits": [bool(value) for value in operational_hits],
        "operational_episode_recall": float(np.mean(operational_hits)),
        "operational_censored_delay_hours": operational_delays,
        "operational_mean_censored_delay_hours": float(np.mean(operational_delays)),
        "active_hours_within_interval": active_hours,
        "classification_S_TTD": classification_s_ttd,
        "operational_S_TTD": operational_s_ttd,
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "TPR": tpr,
        "TNR": tnr,
        "S_CM": s_cm,
        "classification_combined_S": 0.5 * (classification_s_ttd + s_cm),
        "operational_adapted_combined_S": 0.5 * (operational_s_ttd + s_cm),
        "F1": f1,
        "emitted_false_alarms": false_events,
        "official_nonattack_hours": safe_hours,
        "emitted_false_alarms_per_1000_nonattack_hours": (
            1000.0 * false_events / safe_hours
        ),
        "redundant_emitted_alarms": int(redundant),
    }


__all__ = ["detection_metrics", "episode_delays"]
