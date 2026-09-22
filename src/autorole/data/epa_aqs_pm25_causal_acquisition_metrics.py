"""Metrics and fail-closed admission for EPA causal acquisition."""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision


def fixed_masks(label: LabelData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return arm-independent event-valid, onset-risk and onset-truth masks."""
    event_valid = np.asarray(label.field_valid, dtype=np.bool_).copy()
    onset_risk = np.zeros(event_valid.shape, dtype=np.bool_)
    onset_risk[1:] = (
        event_valid[1:]
        & event_valid[:-1]
        & ~np.asarray(label.field_event[:-1], dtype=np.bool_)
    )
    onset_truth = onset_risk & np.asarray(label.field_event, dtype=np.bool_)
    return event_valid, onset_risk, onset_truth


def _ap(truth: np.ndarray, score: np.ndarray, valid: np.ndarray) -> float:
    if not np.all(np.isfinite(score[valid])):
        raise ValueError("EPA acquisition score is non-finite on the fixed denominator")
    return average_precision(truth, score, valid)


def _threshold_metrics(
    truth: np.ndarray, score: np.ndarray, valid: np.ndarray,
) -> dict[str, object]:
    emitted = valid & (score >= 1.0)
    positive = valid & truth
    negative = valid & ~truth
    true_positive = int(np.sum(emitted & truth))
    return {
        "average_precision": _ap(truth, score, valid),
        "threshold": 1.0,
        "threshold_comparison": "greater_than_or_equal",
        "emissions": int(emitted.sum()),
        "true_positives": true_positive,
        "positives": int(positive.sum()),
        "negatives": int(negative.sum()),
        "false_alarm_denominator": int(negative.sum()),
        "precision": true_positive / max(int(emitted.sum()), 1),
        "recall": true_positive / max(int(positive.sum()), 1),
        "false_alarms": int(np.sum(emitted & negative)),
        "false_alarm_rate": float(np.sum(emitted & negative) / max(int(negative.sum()), 1)),
    }


def _episode_runs(event: np.ndarray, valid: np.ndarray) -> tuple[tuple[int, int], ...]:
    runs: list[tuple[int, int]] = []
    start: int | None = None
    for index, (active, usable) in enumerate(zip(event, valid)):
        if usable and active and start is None:
            start = index
        if start is not None and (not usable or not active or index == len(event) - 1):
            stop = index if not usable or not active else index + 1
            runs.append((start, stop))
            start = None
    return tuple(runs)


def episode_metrics(
    label: LabelData, score: np.ndarray, horizons: Sequence[int],
) -> dict[str, object]:
    valid = np.asarray(label.field_valid, dtype=np.bool_)
    event = np.asarray(label.field_event, dtype=np.bool_)
    emitted = score >= 1.0
    runs = _episode_runs(event, valid)
    delays: list[int | None] = []
    durations: list[int] = []
    for start, stop in runs:
        seen = np.flatnonzero(emitted[start:stop])
        delays.append(None if not len(seen) else int(seen[0]))
        durations.append(stop - start)
    detected = [row for row in delays if row is not None]
    with_never = [
        duration if delay is None else delay
        for delay, duration in zip(delays, durations)
    ]
    return {
        "episodes": len(runs),
        "durations_hours": durations,
        "first_detection_delays_hours": delays,
        "detected_ever": len(detected),
        "never_detected": len(runs) - len(detected),
        "coverage_at_hours": {
            str(hour): sum(delay is not None and delay <= hour for delay in delays)
            for hour in horizons
        },
        "mean_delay_detected_hours": None if not detected else float(np.mean(detected)),
        "mean_delay_with_never_as_episode_length_hours": (
            None if not with_never else float(np.mean(with_never))
        ),
    }


def metric_row(
    label: LabelData,
    score: np.ndarray,
    work: Mapping[str, object],
    horizons: Sequence[int],
) -> dict[str, object]:
    event_valid, onset_risk, onset_truth = fixed_masks(label)
    event_truth = np.asarray(label.field_event, dtype=np.bool_)
    return {
        "event_state": _threshold_metrics(event_truth, score, event_valid),
        "onset": _threshold_metrics(onset_truth, score, onset_risk),
        "episodes": episode_metrics(label, score, horizons),
        "denominators": {
            "event_state_hours": int(event_valid.sum()),
            "event_positive_hours": int(np.sum(event_valid & event_truth)),
            "onset_risk_hours": int(onset_risk.sum()),
            "onsets": int(onset_truth.sum()),
        },
        "work": dict(work),
    }


def comparison_seed(base: int, field: str, candidate: str, control: str) -> int:
    digest = hashlib.sha256(f"{base}/{field}/{candidate}/{control}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def paired_month_comparison(
    *,
    field: str,
    label: LabelData,
    candidate: Mapping[str, object],
    control: Mapping[str, object],
    samples: int,
    base_seed: int,
    minimum_onsets: int,
    minimum_months: int,
) -> dict[str, object]:
    candidate_months = tuple(str(row) for row in candidate["months"])
    control_months = tuple(str(row) for row in control["months"])
    if candidate_months != control_months:
        raise ValueError("EPA acquisition comparison does not share local month keys")
    candidate_score = np.asarray(candidate["score"], dtype=np.float64)
    control_score = np.asarray(control["score"], dtype=np.float64)
    _, onset_risk, onset_truth = fixed_masks(label)
    rows: dict[str, dict[str, float]] = {}
    for key in sorted(set(candidate_months)):
        month = np.asarray([row == key for row in candidate_months], dtype=np.bool_)
        valid = onset_risk & month
        positives = int(np.sum(onset_truth & month))
        negatives = int(np.sum(valid & ~onset_truth))
        if positives < minimum_onsets or negatives < 1:
            continue
        left = _ap(onset_truth, candidate_score, valid)
        right = _ap(onset_truth, control_score, valid)
        rows[key] = {"candidate": left, "control": right, "difference": left - right}
    if len(rows) < minimum_months:
        raise ValueError("EPA acquisition comparison has too few comparable local months")
    differences = np.asarray([rows[key]["difference"] for key in rows], dtype=np.float64)
    seed = comparison_seed(
        base_seed, field, str(candidate["policy"]), str(control["policy"])
    )
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrap = differences[picks].mean(axis=1)
    return {
        "field": field,
        "candidate": candidate["policy"],
        "control": control["policy"],
        "seed": seed,
        "paired_months": rows,
        "months": len(rows),
        "mean_onset_ap_difference": float(differences.mean()),
        "positive_months": int(np.sum(differences > 0)),
        "positive_month_fraction": float(np.mean(differences > 0)),
        "paired_month_mean_ap_difference_bootstrap_95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
    }


def select_candidate(
    candidates: Sequence[str],
    rows: Mapping[tuple[str, str], Mapping[str, object]],
    fields: Sequence[str],
    controls: Sequence[str],
) -> tuple[str, dict[str, object]]:
    rankings: dict[str, dict[str, object]] = {}
    for candidate in candidates:
        gains = [
            float(rows[(field, candidate)]["onset"]["average_precision"])
            - float(rows[(field, control)]["onset"]["average_precision"])
            for field in fields for control in controls
        ]
        rankings[candidate] = {
            "minimum_full_onset_ap_gain": min(gains),
            "mean_full_onset_ap_gain": float(np.mean(gains)),
        }
    selected = min(candidates, key=lambda name: (
        -float(rankings[name]["minimum_full_onset_ap_gain"]),
        -float(rankings[name]["mean_full_onset_ap_gain"]),
        name,
    ))
    return selected, rankings


def candidate_gate(
    *,
    candidate: str,
    fields: Sequence[str],
    controls: Sequence[str],
    rows: Mapping[tuple[str, str], Mapping[str, object]],
    comparisons: Mapping[tuple[str, str, str], Mapping[str, object]],
    mechanism_checks: Mapping[tuple[str, str], Mapping[str, object]],
    horizons: Sequence[int],
) -> dict[str, object]:
    failures: list[str] = []
    for field in fields:
        candidate_row = rows[(field, candidate)]
        work = candidate_row["work"]
        if int(work["attempted_senses"]) != 35_040:
            failures.append(f"{field}:attempt_budget")
        if int(work["attempted_senses"]) >= int(
            rows[(field, "all_node_sensing_ceiling")]["work"]["attempted_senses"]
        ):
            failures.append(f"{field}:not_below_all_node")
        if mechanism_checks[(field, candidate)].get("pass") is not True:
            failures.append(f"{field}:mechanism_check")
        for control in controls:
            reference = rows[(field, control)]
            comparison = comparisons[(field, candidate, control)]
            if float(candidate_row["onset"]["average_precision"]) <= float(
                reference["onset"]["average_precision"]
            ):
                failures.append(f"{field}:{control}:full_onset_ap")
            if float(comparison["paired_month_mean_ap_difference_bootstrap_95"][0]) <= 0:
                failures.append(f"{field}:{control}:paired_month_interval")
            for metric in ("event_state", "onset"):
                if float(candidate_row[metric]["false_alarm_rate"]) > float(
                    reference[metric]["false_alarm_rate"]
                ):
                    failures.append(f"{field}:{control}:{metric}_false_alarm")
            for horizon in horizons:
                key = str(horizon)
                if int(candidate_row["episodes"]["coverage_at_hours"][key]) < int(
                    reference["episodes"]["coverage_at_hours"][key]
                ):
                    failures.append(f"{field}:{control}:coverage_{key}h")
    return {"pass": not failures, "failures": failures}
