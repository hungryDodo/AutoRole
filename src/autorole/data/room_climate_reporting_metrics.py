"""Full-denominator metrics for Room Climate adaptive reporting."""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from autorole.data.room_climate_reporting import ReportingTrace
from autorole.data.room_climate_reporting_models import RidgeLogistic


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = np.asarray(labels, dtype=bool)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(np.count_nonzero(labels))
    if labels.shape != scores.shape or not positives or positives == len(labels):
        raise ValueError("Room Climate average precision requires two classes")
    order = np.argsort(-scores, kind="mergesort")
    ordered_scores = scores[order]
    ordered_labels = labels[order]
    cumulative = np.cumsum(ordered_labels)
    group_ends = np.flatnonzero(np.r_[ordered_scores[1:] != ordered_scores[:-1], True])
    prior_recall = 0.0
    result = 0.0
    for end in group_ends:
        recall = float(cumulative[end] / positives)
        precision = float(cumulative[end] / (end + 1))
        result += (recall - prior_recall) * precision
        prior_recall = recall
    return result


def balanced_accuracy(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float
) -> float:
    decisions = probabilities >= threshold
    return float(
        np.mean(
            [
                np.mean(decisions[labels == target] == bool(target))
                for target in (0, 1)
            ]
        )
    )


def select_decision_threshold(
    decoder: RidgeLogistic,
    traces: Sequence[ReportingTrace],
    config: Mapping[str, object],
) -> tuple[float, float]:
    labels = [trace.labels for trace in traces]
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    probabilities = [decoder.predict(trace.sink_features, clip) for trace in traces]
    low, high, step = (float(value) for value in config["model"]["threshold_grid"])
    rows = []
    for threshold in np.arange(low, high + step / 2.0, step):
        macro = float(
            np.mean(
                [
                    balanced_accuracy(target, prediction, float(threshold))
                    for target, prediction in zip(labels, probabilities, strict=True)
                ]
            )
        )
        rows.append((macro, float(threshold)))
    macro, selected = max(
        rows, key=lambda row: (row[0], -abs(row[1] - 0.5), -row[1])
    )
    return selected, macro


def _transition_metrics(
    trace: ReportingTrace, probabilities: np.ndarray, threshold: float, horizon_s: float
) -> dict[str, object]:
    decisions = probabilities >= threshold
    labels = trace.labels.astype(bool)
    transitions = np.flatnonzero(labels[1:] != labels[:-1]) + 1
    delays = []
    recovered = 0
    indices = np.arange(len(labels))
    for start in transitions:
        target = labels[start]
        deadline = int(trace.absolute_time_ms[start] + horizon_s * 1000.0)
        eligible = np.flatnonzero((indices >= start) & (trace.absolute_time_ms <= deadline))
        matching = eligible[decisions[eligible] == target]
        if len(matching):
            recovered += 1
            delays.append(
                float(
                    (trace.absolute_time_ms[matching[0]] - trace.absolute_time_ms[start])
                    / 1000.0
                )
            )
        else:
            delays.append(horizon_s + 1.0)
    next_time = np.r_[trace.absolute_time_ms[1:], trace.absolute_time_ms[-1] + 1000]
    negative_seconds = float(
        np.sum((next_time - trace.absolute_time_ms)[~labels]) / 1000.0
    )
    false_positives = int(np.count_nonzero(decisions & ~labels))
    return {
        "transitions": int(len(transitions)),
        "recovered_within_horizon": recovered,
        "transition_recall": recovered / max(len(transitions), 1),
        "mean_censored_delay_seconds": float(np.mean(delays)) if delays else 0.0,
        "false_positive_rows": false_positives,
        "false_positives_per_negative_minute": false_positives
        / max(negative_seconds / 60.0, 1.0e-12),
    }


def score_arm(
    name: str,
    traces: Sequence[ReportingTrace],
    decoder: RidgeLogistic,
    decision_threshold: float,
    config: Mapping[str, object],
) -> dict:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    horizon = float(config["evaluation"]["transition_horizon_seconds"])
    per_measurement = []
    pooled_labels = []
    pooled_probabilities = []
    probability_rows = []
    for trace in traces:
        probabilities = decoder.predict(trace.sink_features, clip)
        probability_rows.append(probabilities)
        transition = _transition_metrics(trace, probabilities, decision_threshold, horizon)
        stable = np.ones(len(trace.labels), dtype=bool)
        transition_rows = np.flatnonzero(trace.labels[1:] != trace.labels[:-1]) + 1
        for start in transition_rows:
            cutoff = np.searchsorted(
                trace.absolute_time_ms,
                trace.absolute_time_ms[start] + int(horizon * 1000),
            )
            stable[start:cutoff] = False
        per_measurement.append(
            {
                "case_id": trace.case_id,
                "rows": len(trace.labels),
                "positive_rows": int(np.count_nonzero(trace.labels)),
                "average_precision": average_precision(trace.labels, probabilities),
                "brier": float(np.mean(np.square(probabilities - trace.labels))),
                "balanced_accuracy": balanced_accuracy(
                    trace.labels, probabilities, decision_threshold
                ),
                "transition_region_brier": float(
                    np.mean(np.square(probabilities[~stable] - trace.labels[~stable]))
                )
                if np.any(~stable)
                else 0.0,
                "stable_region_brier": float(
                    np.mean(np.square(probabilities[stable] - trace.labels[stable]))
                ),
                "source_sensor_reads": len(trace.labels),
                "reports": trace.report_count,
                "report_fraction": trace.report_count / len(trace.labels),
                "payload_bytes": trace.payload_bytes,
                "reporter_switches": trace.reporter_switches,
                **transition,
            }
        )
        pooled_labels.append(trace.labels)
        pooled_probabilities.append(probabilities)
    labels = np.concatenate(pooled_labels)
    probabilities = np.concatenate(pooled_probabilities)
    by_node = {}
    node_roster = sorted(set(np.concatenate([trace.native_node_id for trace in traces]).tolist()))
    for node in node_roster:
        node_labels = np.concatenate(
            [trace.labels[trace.native_node_id == node] for trace in traces]
        )
        node_probabilities = np.concatenate(
            [
                probability[trace.native_node_id == node]
                for trace, probability in zip(traces, probability_rows, strict=True)
            ]
        )
        by_node[str(node)] = {
            "rows": len(node_labels),
            "average_precision": average_precision(node_labels, node_probabilities),
            "brier": float(np.mean(np.square(node_probabilities - node_labels))),
        }
    report_mask = np.concatenate([trace.reports for trace in traces])
    total_rows = int(sum(row["rows"] for row in per_measurement))
    total_reports = int(sum(row["reports"] for row in per_measurement))
    return {
        "arm": name,
        "measurements": len(per_measurement),
        "rows": total_rows,
        "positive_rows": int(np.count_nonzero(labels)),
        "measurement_macro_average_precision": float(
            np.mean([row["average_precision"] for row in per_measurement])
        ),
        "pooled_average_precision": average_precision(labels, probabilities),
        "macro_brier": float(np.mean([row["brier"] for row in per_measurement])),
        "macro_balanced_accuracy": float(
            np.mean([row["balanced_accuracy"] for row in per_measurement])
        ),
        "macro_transition_region_brier": float(
            np.mean([row["transition_region_brier"] for row in per_measurement])
        ),
        "macro_stable_region_brier": float(
            np.mean([row["stable_region_brier"] for row in per_measurement])
        ),
        "transition_recall": float(
            sum(row["recovered_within_horizon"] for row in per_measurement)
            / max(sum(row["transitions"] for row in per_measurement), 1)
        ),
        "mean_censored_transition_delay_seconds": float(
            np.average(
                [row["mean_censored_delay_seconds"] for row in per_measurement],
                weights=[max(row["transitions"], 1) for row in per_measurement],
            )
        ),
        "requested_work": {
            "source_sensor_reads": total_rows,
            "reports": total_reports,
            "payload_bytes": int(sum(row["payload_bytes"] for row in per_measurement)),
            "reporter_switches": int(
                sum(row["reporter_switches"] for row in per_measurement)
            ),
            "report_fraction": total_reports / total_rows,
        },
        "reported_row_brier": float(
            np.mean(np.square(probabilities[report_mask] - labels[report_mask]))
        )
        if np.any(report_mask)
        else None,
        "suppressed_row_brier": float(
            np.mean(np.square(probabilities[~report_mask] - labels[~report_mask]))
        )
        if np.any(~report_mask)
        else None,
        "by_native_node": by_node,
        "per_measurement": per_measurement,
    }


def paired_bootstrap_gain(reference: dict, candidate: dict, seed: int) -> dict:
    ref_rows = reference["per_measurement"]
    cand_rows = candidate["per_measurement"]
    if [row["case_id"] for row in ref_rows] != [row["case_id"] for row in cand_rows]:
        raise ValueError("Room Climate paired measurement roster changed")
    ref = np.asarray([row["average_precision"] for row in ref_rows])
    cand = np.asarray([row["average_precision"] for row in cand_rows])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(ref), size=(5000, len(ref)))
    ref_mean = ref[indices].mean(axis=1)
    gains = (cand[indices].mean(axis=1) - ref_mean) / np.maximum(ref_mean, 1.0e-12)
    return {
        "method": "deterministic_measurement_bootstrap",
        "seed": seed,
        "resamples": 5000,
        "relative_macro_ap_gain": (float(np.mean(cand)) - float(np.mean(ref)))
        / max(float(np.mean(ref)), 1.0e-12),
        "relative_gain_interval_95": [
            float(np.quantile(gains, 0.025)),
            float(np.quantile(gains, 0.975)),
        ],
        "measurement_wins": int(np.count_nonzero(cand > ref)),
        "measurements": len(ref),
    }


__all__ = [
    "average_precision",
    "balanced_accuracy",
    "paired_bootstrap_gain",
    "score_arm",
    "select_decision_threshold",
]
