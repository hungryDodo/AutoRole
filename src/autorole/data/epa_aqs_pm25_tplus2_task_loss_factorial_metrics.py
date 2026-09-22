"""Metrics and fail-closed decisions for the EPA task-loss factorial."""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import fixed_masks
from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision


def _threshold_metrics(
    truth: np.ndarray,
    score: np.ndarray,
    valid: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    if (
        score.shape != truth.shape
        or valid.shape != truth.shape
        or not np.isfinite(threshold)
        or not np.all(np.isfinite(score[valid]))
    ):
        raise ValueError("invalid task-loss metric inputs")
    emitted = valid & (score >= threshold)
    positive = valid & truth
    negative = valid & ~truth
    true_positive = int(np.sum(emitted & truth))
    return {
        "average_precision": float(average_precision(truth, score, valid)),
        "threshold": float(threshold),
        "threshold_comparison": "greater_than_or_equal",
        "emissions": int(emitted.sum()),
        "true_positives": true_positive,
        "positives": int(positive.sum()),
        "negatives": int(negative.sum()),
        "false_alarm_denominator": int(negative.sum()),
        "precision": true_positive / max(int(emitted.sum()), 1),
        "recall": true_positive / max(int(positive.sum()), 1),
        "false_alarms": int(np.sum(emitted & negative)),
        "false_alarm_rate": float(
            np.sum(emitted & negative) / max(int(negative.sum()), 1)
        ),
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


def _episode_metrics(
    label: LabelData,
    score: np.ndarray,
    threshold: float,
    horizons: Sequence[int],
) -> dict[str, object]:
    valid = np.asarray(label.field_valid, dtype=np.bool_)
    event = np.asarray(label.field_event, dtype=np.bool_)
    emitted = score >= threshold
    runs = _episode_runs(event, valid)
    delays: list[int | None] = []
    durations: list[int] = []
    for start, stop in runs:
        seen = np.flatnonzero(emitted[start:stop])
        delays.append(None if not len(seen) else int(seen[0]))
        durations.append(stop - start)
    detected = [value for value in delays if value is not None]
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
            str(hour): sum(value is not None and value <= hour for value in delays)
            for hour in horizons
        },
        "mean_delay_detected_hours": (
            None if not detected else float(np.mean(detected))
        ),
        "mean_delay_with_never_as_episode_length_hours": (
            None if not with_never else float(np.mean(with_never))
        ),
    }


def metric_row(
    label: LabelData,
    score: np.ndarray,
    work: Mapping[str, object],
    threshold: float,
    horizons: Sequence[int] = (0, 2, 3, 6),
    *,
    probability_score: bool = False,
) -> dict[str, object]:
    """Evaluate one decoder row on fixed arm-independent denominators."""
    score = np.asarray(score, dtype=np.float64)
    event_valid, onset_risk, onset_truth = fixed_masks(label)
    event_truth = np.asarray(label.field_event, dtype=np.bool_)
    if score.shape != event_truth.shape or not np.all(np.isfinite(score)):
        raise ValueError("nonfinite or misaligned task-loss score")
    result: dict[str, object] = {
        "event_state": _threshold_metrics(
            event_truth, score, event_valid, threshold
        ),
        "onset": _threshold_metrics(onset_truth, score, onset_risk, threshold),
        "episodes": _episode_metrics(label, score, threshold, horizons),
        "denominators": {
            "event_state_hours": int(event_valid.sum()),
            "event_positive_hours": int(np.sum(event_valid & event_truth)),
            "onset_risk_hours": int(onset_risk.sum()),
            "onsets": int(onset_truth.sum()),
        },
        "work": dict(work),
    }
    result["event_brier_loss"] = (
        float(np.mean((score[event_valid] - event_truth[event_valid]) ** 2))
        if probability_score
        else None
    )
    return result


def comparison_seed(
    base: int, field: str, phase: int, left: str, right: str,
) -> int:
    material = f"{base}/{field}/{phase}/{left}/{right}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def paired_month(
    *,
    field: str,
    phase: int,
    left: Mapping[str, object],
    right: Mapping[str, object],
    label: LabelData,
    base_seed: int,
    samples: int = 4000,
    minimum_onsets: int = 2,
    minimum_months: int = 3,
) -> dict[str, object]:
    """Bootstrap a paired local-month onset-AP difference, left minus right."""
    if phase not in (0, 1) or samples < 1 or minimum_months < 1:
        raise ValueError("invalid factorial comparison settings")
    left_months = tuple(str(value) for value in left["months"])
    right_months = tuple(str(value) for value in right["months"])
    if left_months != right_months:
        raise ValueError("factorial comparison month keys differ")
    left_score = np.asarray(left["score"], dtype=np.float64)
    right_score = np.asarray(right["score"], dtype=np.float64)
    if (
        left_score.shape != label.field_valid.shape
        or right_score.shape != label.field_valid.shape
        or not np.all(np.isfinite(left_score))
        or not np.all(np.isfinite(right_score))
    ):
        raise ValueError("factorial comparison score is invalid")
    _, onset_risk, onset_truth = fixed_masks(label)
    monthly: dict[str, dict[str, float]] = {}
    for key in sorted(set(left_months)):
        month = np.asarray([value == key for value in left_months], dtype=np.bool_)
        mask = onset_risk & month
        positives = int(np.sum(onset_truth & month))
        negatives = int(np.sum(mask & ~onset_truth))
        if positives < minimum_onsets or negatives < 1:
            continue
        lvalue = float(average_precision(onset_truth, left_score, mask))
        rvalue = float(average_precision(onset_truth, right_score, mask))
        monthly[key] = {
            "left": lvalue,
            "right": rvalue,
            "difference": lvalue - rvalue,
        }
    if len(monthly) < minimum_months:
        raise ValueError("too few comparable factorial months")
    differences = np.asarray(
        [monthly[key]["difference"] for key in monthly], dtype=np.float64
    )
    left_name, right_name = str(left["policy"]), str(right["policy"])
    seed = comparison_seed(base_seed, field, phase, left_name, right_name)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrap = differences[picks].mean(axis=1)
    interval = np.quantile(bootstrap, (0.025, 0.975))
    if not np.all(np.isfinite(interval)):
        raise ValueError("nonfinite factorial interval")
    return {
        "field": field,
        "phase": phase,
        "left": left_name,
        "right": right_name,
        "seed": seed,
        "paired_months": monthly,
        "paired_month_keys": list(monthly),
        "months": len(monthly),
        "mean_onset_ap_difference": float(differences.mean()),
        "positive_months": int(np.sum(differences > 0)),
        "positive_month_fraction": float(np.mean(differences > 0)),
        "paired_month_mean_ap_difference_bootstrap_95": [
            float(interval[0]), float(interval[1])
        ],
    }


def _comparison_pass(comparison: Mapping[str, object]) -> bool:
    interval = comparison.get("paired_month_mean_ap_difference_bootstrap_95")
    return bool(
        isinstance(interval, (list, tuple))
        and len(interval) == 2
        and np.all(np.isfinite(interval))
        and float(interval[0]) > 0
        and float(interval[0]) <= float(interval[1])
    )


def _validate_gate_rows(fields, names, rows):
    if not fields or not names or len(set(fields)) != len(fields):
        raise ValueError("empty or duplicate gate scope")
    for field in fields:
        for phase in (0, 1):
            for name in names:
                row = rows[(field, phase, name)]
                ap = float(row["onset"]["average_precision"])
                if not np.isfinite(ap) or not 0 <= ap <= 1:
                    raise ValueError("invalid gate average precision")
                for metric in ("onset", "event_state"):
                    if "false_alarm_rate" in row.get(metric, {}):
                        rate = float(row[metric]["false_alarm_rate"])
                        if not np.isfinite(rate) or not 0 <= rate <= 1:
                            raise ValueError("invalid gate false alarm rate")


def candidate_gate(
    *,
    candidate: str,
    fields: Sequence[str],
    controls: Sequence[str],
    reference: str,
    rows: Mapping[tuple[str, int, str], Mapping[str, object]],
    comparisons: Mapping[tuple[str, int, str, str], Mapping[str, object]],
    mechanisms: Mapping[tuple[str, int, str], Mapping[str, object]],
    selector: str,
    expected_attempts: int = 35_040,
    horizons: Sequence[int] = (0, 2, 3, 6),
) -> dict[str, object]:
    """Apply the full matched-decoder gate to one legal factorial cell."""
    if not controls:
        raise ValueError("candidate gate requires matched controls")
    _validate_gate_rows(fields, (candidate, reference, *controls), rows)
    failures: list[str] = []
    recoveries: dict[str, float | None] = {}
    for field in fields:
        for phase in (0, 1):
            prefix = f"{field}/{phase}"
            row = rows[(field, phase, candidate)]
            candidate_ap = float(row["onset"]["average_precision"])
            control_aps = [
                float(rows[(field, phase, control)]["onset"]["average_precision"])
                for control in controls
            ]
            reference_ap = float(
                rows[(field, phase, reference)]["onset"]["average_precision"]
            )
            denominator = reference_ap - max(control_aps)
            recovery = (
                (candidate_ap - max(control_aps)) / denominator
                if denominator > 0
                else None
            )
            recoveries[prefix] = recovery
            if recovery is None or not np.isfinite(recovery) or recovery <= 0:
                failures.append(f"{prefix}:future_reference_gap")
            if int(row["work"]["attempted_senses"]) != expected_attempts:
                failures.append(f"{prefix}:attempt_budget")
            if mechanisms[(field, phase, selector)].get("pass") is not True:
                failures.append(f"{prefix}:mechanism_check")
            for control in controls:
                control_row = rows[(field, phase, control)]
                key = (field, phase, candidate, control)
                cp = f"{prefix}/{control}"
                if candidate_ap <= float(control_row["onset"]["average_precision"]):
                    failures.append(f"{cp}:full_onset_AP")
                if not _comparison_pass(comparisons[key]):
                    failures.append(f"{cp}:paired_month_interval")
                for metric in ("onset", "event_state"):
                    if float(row[metric]["false_alarm_rate"]) > float(
                        control_row[metric]["false_alarm_rate"]
                    ):
                        failures.append(f"{cp}:{metric}_false_alarm")
                for horizon in horizons:
                    hkey = str(horizon)
                    if int(row["episodes"]["coverage_at_hours"][hkey]) < int(
                        control_row["episodes"]["coverage_at_hours"][hkey]
                    ):
                        failures.append(f"{cp}:coverage_{hkey}h")
    return {
        "pass": not failures,
        "failures": failures,
        "future_reference_gap_recovery": recoveries,
    }


def diagnostic_gate(
    *,
    diagnostic: str,
    fields: Sequence[str],
    comparators: Sequence[str],
    reference: str,
    rows: Mapping[tuple[str, int, str], Mapping[str, object]],
    comparisons: Mapping[tuple[str, int, str, str], Mapping[str, object]],
    mechanisms: Mapping[tuple[str, int, str], Mapping[str, object]],
    selector: str,
    expected_attempts: int = 35_040,
) -> dict[str, object]:
    """Gate the admission-ineligible all-node-past information diagnostic."""
    if not comparators:
        raise ValueError("diagnostic gate requires comparators")
    _validate_gate_rows(fields, (diagnostic, reference, *comparators), rows)
    failures: list[str] = []
    for field in fields:
        for phase in (0, 1):
            prefix = f"{field}/{phase}"
            row = rows[(field, phase, diagnostic)]
            candidate_ap = float(row["onset"]["average_precision"])
            best = max(
                float(rows[(field, phase, name)]["onset"]["average_precision"])
                for name in comparators
            )
            future = float(
                rows[(field, phase, reference)]["onset"]["average_precision"]
            )
            if future <= best or candidate_ap <= best:
                failures.append(f"{prefix}:full_or_future_gap")
            if int(row["work"]["attempted_senses"]) != expected_attempts:
                failures.append(f"{prefix}:attempt_budget")
            if mechanisms[(field, phase, selector)].get("pass") is not True:
                failures.append(f"{prefix}:mechanism_check")
            for name in comparators:
                if not _comparison_pass(
                    comparisons[(field, phase, diagnostic, name)]
                ):
                    failures.append(f"{prefix}/{name}:paired_month_interval")
    return {"pass": not failures, "failures": failures,
            "admission_eligible": False}


def decoder_only_gate(
    *,
    fields: Sequence[str],
    masked_static: str,
    inherited_static: str,
    rows: Mapping[tuple[str, int, str], Mapping[str, object]],
    comparisons: Mapping[tuple[str, int, str, str], Mapping[str, object]],
) -> dict[str, object]:
    """Require a paired all-field/phase lift for an identical static schedule."""
    _validate_gate_rows(fields, (masked_static, inherited_static), rows)
    failures: list[str] = []
    for field in fields:
        for phase in (0, 1):
            left = rows[(field, phase, masked_static)]
            right = rows[(field, phase, inherited_static)]
            prefix = f"{field}/{phase}"
            if (not isinstance(left.get("action_sha256"), str)
                    or not left["action_sha256"]
                    or left["action_sha256"] != right.get("action_sha256")):
                failures.append(f"{prefix}:action_fingerprint")
            if float(left["onset"]["average_precision"]) <= float(
                right["onset"]["average_precision"]
            ):
                failures.append(f"{prefix}:full_onset_AP")
            if not _comparison_pass(
                comparisons[(field, phase, masked_static, inherited_static)]
            ):
                failures.append(f"{prefix}:paired_month_interval")
    return {"pass": not failures, "failures": failures}


def select_candidate(
    *,
    candidates: Sequence[str],
    controls_by_candidate: Mapping[str, Sequence[str]],
    fields: Sequence[str],
    rows: Mapping[tuple[str, int, str], Mapping[str, object]],
) -> tuple[str, dict[str, object]]:
    rankings: dict[str, dict[str, object]] = {}
    for candidate in candidates:
        gains = [
            float(rows[(field, phase, candidate)]["onset"]["average_precision"])
            - float(rows[(field, phase, control)]["onset"]["average_precision"])
            for field in fields
            for phase in (0, 1)
            for control in controls_by_candidate[candidate]
        ]
        if not gains or not np.all(np.isfinite(gains)):
            raise ValueError("invalid task-loss candidate ranking")
        rankings[candidate] = {
            "minimum_full_onset_ap_gain": min(gains),
            "mean_full_onset_ap_gain": float(np.mean(gains)),
        }
    selected = min(
        candidates,
        key=lambda name: (
            -float(rankings[name]["minimum_full_onset_ap_gain"]),
            -float(rankings[name]["mean_full_onset_ap_gain"]),
            name,
        ),
    )
    return selected, rankings


__all__ = [
    "candidate_gate",
    "comparison_seed",
    "decoder_only_gate",
    "diagnostic_gate",
    "metric_row",
    "paired_month",
    "select_candidate",
]
