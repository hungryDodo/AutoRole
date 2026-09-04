"""Full-denominator metrics for the BattLeDIM joint fault-signal matrix."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from autorole.data.battledim import BattLeDIMData
from autorole.data.battledim_joint_fault_config import FAULT_FAMILIES


@dataclass(frozen=True)
class FaultInterval:
    node: int
    family: str
    start_step: int
    stop_step_exclusive: int
    recovery_stop_step_exclusive: int
    signed_magnitude_m: float


@dataclass(frozen=True)
class FaultCase:
    case_id: str
    seed: int
    severity_train_scale: float
    partition_start: int
    partition_stop: int
    corrupt_pressure: np.ndarray
    labels: np.ndarray
    intervals: tuple[FaultInterval, ...]
    tape_sha256: str


@dataclass(frozen=True)
class SignalTrace:
    scores: np.ndarray
    observed: np.ndarray
    sample_reports: int
    peer_values_consumed: int


def _average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    truth = np.asarray(labels, dtype=bool).ravel()
    values = np.asarray(scores, dtype=np.float64).ravel()
    positives = int(np.sum(truth))
    if positives < 1 or truth.shape != values.shape or not np.all(np.isfinite(values)):
        raise ValueError("BattLeDIM joint-fault AP inputs are invalid")
    order = np.argsort(-values, kind="stable")
    ranked = truth[order]
    precision = np.cumsum(ranked) / np.arange(1, len(ranked) + 1)
    return float(np.sum(precision[ranked]) / positives)


def _alarm_state(trace: SignalTrace, threshold: float, persistence: int) -> np.ndarray:
    steps, nodes = trace.scores.shape
    output = np.zeros((steps, nodes), dtype=bool)
    full_steps = np.arange(steps, dtype=np.int64)
    for node in range(nodes):
        observed_steps = np.flatnonzero(trace.observed[:, node])
        if not len(observed_steps):
            continue
        positive = trace.scores[observed_steps, node] >= threshold
        observation_rows = np.arange(len(observed_steps), dtype=np.int64)
        last_negative = np.maximum.accumulate(
            np.where(positive, -1, observation_rows)
        )
        active_at_observation = (observation_rows - last_negative) >= persistence
        held_index = np.searchsorted(observed_steps, full_steps, side="right") - 1
        available = held_index >= 0
        output[available, node] = active_at_observation[held_index[available]]
    return output


def evaluate_trace(
    case: FaultCase,
    trace: SignalTrace,
    *,
    threshold: float,
    persistence: int,
    leak_onset_mask: np.ndarray,
    include_rank_metrics: bool = True,
) -> dict[str, Any]:
    alarms = _alarm_state(trace, threshold, persistence)
    labels, observed = case.labels, trace.observed
    observed_labels = labels[observed]
    observed_scores = trace.scores[observed]
    interval_rows = []
    for row in case.intervals:
        left = row.start_step - case.partition_start
        right = row.stop_step_exclusive - case.partition_start
        recovery_right = row.recovery_stop_step_exclusive - case.partition_start
        detected = np.flatnonzero(alarms[left:right, row.node])
        recovered = (
            np.flatnonzero(~alarms[right:recovery_right, row.node])
            if len(detected)
            else np.asarray([], dtype=np.int64)
        )
        interval_rows.append(
            {
                **row.__dict__,
                "detection_delay_steps": int(detected[0]) if len(detected) else right - left + 1,
                "detection_censored": not bool(len(detected)),
                "recovery_delay_steps": int(recovered[0]) if len(recovered) else recovery_right - right + 1,
                "recovery_censored": not bool(len(recovered)),
            }
        )
    healthy_observations = observed & ~labels
    false_observations = alarms & healthy_observations
    healthy_state = ~labels
    onset = np.asarray(leak_onset_mask, dtype=bool)
    if onset.shape != (len(labels),):
        raise ValueError("BattLeDIM process-onset mask is misaligned")
    family = {}
    for name in FAULT_FAMILIES:
        rows = [row for row in interval_rows if row["family"] == name]
        family[name] = {
            "intervals": len(rows),
            "detected": sum(not row["detection_censored"] for row in rows),
            "mean_censored_detection_delay_steps": (
                float(np.mean([row["detection_delay_steps"] for row in rows]))
                if rows
                else None
            ),
        }
    rank_metrics = (
        {
            "full_node_step_score_auprc": _average_precision(labels, trace.scores),
            "observed_sample_auprc": _average_precision(observed_labels, observed_scores),
        }
        if include_rank_metrics
        else {}
    )
    return {
        "case_id": case.case_id,
        "severity_train_scale": case.severity_train_scale,
        "tape_sha256": case.tape_sha256,
        "threshold": float(threshold),
        "positive_observations_required": int(persistence),
        **rank_metrics,
        "interval_count": len(interval_rows),
        "detected_intervals": sum(not row["detection_censored"] for row in interval_rows),
        "interval_recall": float(
            np.mean([not row["detection_censored"] for row in interval_rows])
        ),
        "mean_censored_detection_delay_steps": float(
            np.mean([row["detection_delay_steps"] for row in interval_rows])
        ),
        "censored_recovery_intervals": sum(row["recovery_censored"] for row in interval_rows),
        "mean_censored_recovery_delay_steps": float(
            np.mean([row["recovery_delay_steps"] for row in interval_rows])
        ),
        "healthy_observations": int(np.sum(healthy_observations)),
        "false_positive_observations": int(np.sum(false_observations)),
        "false_positive_observation_rate": float(
            np.sum(false_observations) / np.sum(healthy_observations)
        ),
        "healthy_alarm_node_step_rate": float(
            np.sum(alarms & healthy_state) / np.sum(healthy_state)
        ),
        "healthy_alarm_node_steps_during_leak_onsets": int(
            np.sum(alarms[onset] & healthy_state[onset])
        ),
        "healthy_node_steps_during_leak_onsets": int(np.sum(healthy_state[onset])),
        "family": family,
        "sample_reports": trace.sample_reports,
        "peer_values_consumed": trace.peer_values_consumed,
        "interval_rows": interval_rows,
    }


def leak_onset_mask(
    data: BattLeDIMData, start: int, stop: int, window_steps: int
) -> np.ndarray:
    mask = np.zeros(stop - start, dtype=bool)
    for event in data.leak_events:
        left = max(start, event.start_step)
        right = min(stop, event.start_step + window_steps)
        if left < right:
            mask[left - start : right - start] = True
    return mask


def select_operating_point(
    cases: Sequence[FaultCase],
    traces: Sequence[SignalTrace],
    data: BattLeDIMData,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    grid = config["fit_grid"]
    healthy = np.concatenate(
        [
            trace.scores[trace.observed & ~case.labels]
            for case, trace in zip(cases, traces, strict=True)
        ]
    )
    rows = []
    index = 0
    for quantile in grid["healthy_observation_quantiles"]:
        threshold = float(np.quantile(healthy, float(quantile), method="higher"))
        for persistence in grid["positive_observations_required"]:
            summaries = [
                evaluate_trace(
                    case,
                    trace,
                    threshold=threshold,
                    persistence=int(persistence),
                    leak_onset_mask=leak_onset_mask(
                        data,
                        case.partition_start,
                        case.partition_stop,
                        int(config["metrics"]["process_onset_window_steps"]),
                    ),
                    include_rank_metrics=False,
                )
                for case, trace in zip(cases, traces, strict=True)
            ]
            intervals = sum(row["interval_count"] for row in summaries)
            detected = sum(row["detected_intervals"] for row in summaries)
            healthy_count = sum(row["healthy_observations"] for row in summaries)
            false_count = sum(row["false_positive_observations"] for row in summaries)
            rows.append(
                {
                    "grid_index": index,
                    "threshold_quantile": float(quantile),
                    "threshold": threshold,
                    "positive_observations_required": int(persistence),
                    "interval_recall": detected / intervals,
                    "mean_censored_detection_delay_steps": float(
                        np.mean(
                            [
                                item["detection_delay_steps"]
                                for row in summaries
                                for item in row["interval_rows"]
                            ]
                        )
                    ),
                    "false_positive_observation_rate": false_count / healthy_count,
                }
            )
            index += 1
    cap = float(grid["maximum_false_positive_observation_rate"])
    feasible = [row for row in rows if row["false_positive_observation_rate"] <= cap]
    selected = min(
        feasible or rows,
        key=lambda row: (
            -row["interval_recall"],
            row["mean_censored_detection_delay_steps"],
            row["false_positive_observation_rate"],
            row["grid_index"],
        ),
    )
    return {**selected, "fit_false_positive_cap_met": bool(feasible)}, rows


__all__ = [
    "FaultCase",
    "FaultInterval",
    "SignalTrace",
    "evaluate_trace",
    "leak_onset_mask",
    "select_operating_point",
]
