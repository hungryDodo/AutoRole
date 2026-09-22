"""Fixed-mask statistics and fail-closed gates for the EPA t+2 preflight."""

from __future__ import annotations

import hashlib
from typing import Mapping, Sequence

import numpy as np

from autorole.data.epa_aqs_pm25_causal_acquisition_metrics import (
    fixed_masks,
    metric_row as _causal_metric_row,
)
from autorole.data.epa_aqs_pm25_event_profile import LabelData, average_precision


def metric_row(
    label: LabelData,
    score: np.ndarray,
    work: Mapping[str, object],
    horizons: Sequence[int],
) -> dict[str, object]:
    """Reuse the established forward episode and fixed-denominator evaluator."""
    score = np.asarray(score, dtype=np.float64)
    if score.shape != label.field_valid.shape or not np.all(np.isfinite(score)):
        raise ValueError("invalid or nonfinite predictive score")
    return _causal_metric_row(label, score, work, horizons)


def comparison_seed(
    base: int, field: str, phase: int, candidate: str, control: str,
) -> int:
    material = f"{base}/{field}/{phase}/{candidate}/{control}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def paired_month(
    field: str,
    phase: int,
    candidate: Mapping[str, object],
    control: Mapping[str, object],
    label: LabelData,
    base_seed: int,
    samples: int,
    minimum_onsets: int,
    minimum_months: int = 3,
) -> dict[str, object]:
    """Return a deterministic paired local-month onset-AP comparison."""
    if phase not in (0, 1) or samples < 1 or minimum_months < 1:
        raise ValueError("invalid predictive comparison settings")
    candidate_months = tuple(str(value) for value in candidate["months"])
    control_months = tuple(str(value) for value in control["months"])
    if candidate_months != control_months:
        raise ValueError("predictive comparison does not share local month keys")
    candidate_score = np.asarray(candidate["score"], dtype=np.float64)
    control_score = np.asarray(control["score"], dtype=np.float64)
    if (
        candidate_score.shape != label.field_valid.shape
        or control_score.shape != label.field_valid.shape
        or not np.all(np.isfinite(candidate_score))
        or not np.all(np.isfinite(control_score))
    ):
        raise ValueError("predictive comparison contains nonfinite or misaligned scores")

    _, onset_risk, onset_truth = fixed_masks(label)
    monthly: dict[str, dict[str, float]] = {}
    for key in sorted(set(candidate_months)):
        month = np.asarray([value == key for value in candidate_months], dtype=np.bool_)
        mask = onset_risk & month
        positives = int(np.sum(onset_truth & month))
        negatives = int(np.sum(mask & ~onset_truth))
        if positives < minimum_onsets or negatives < 1:
            continue
        left = average_precision(onset_truth, candidate_score, mask)
        right = average_precision(onset_truth, control_score, mask)
        if not np.isfinite(left) or not np.isfinite(right):
            raise ValueError("predictive comparison produced nonfinite monthly AP")
        monthly[key] = {
            "candidate": float(left),
            "control": float(right),
            "difference": float(left - right),
        }
    if len(monthly) < minimum_months:
        raise ValueError("predictive comparison has too few comparable local months")

    differences = np.asarray(
        [monthly[key]["difference"] for key in monthly], dtype=np.float64
    )
    seed = comparison_seed(
        base_seed,
        field,
        phase,
        str(candidate["policy"]),
        str(control["policy"]),
    )
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(differences), size=(samples, len(differences)))
    bootstrap = differences[picks].mean(axis=1)
    interval = np.quantile(bootstrap, (0.025, 0.975))
    if not np.all(np.isfinite(interval)):
        raise ValueError("predictive comparison produced nonfinite interval")
    return {
        "field": field,
        "phase": phase,
        "candidate": candidate["policy"],
        "control": control["policy"],
        "seed": seed,
        "paired_months": monthly,
        "paired_month_keys": list(monthly),
        "months": len(monthly),
        "mean_onset_ap_difference": float(differences.mean()),
        "positive_months": int(np.sum(differences > 0)),
        "positive_month_fraction": float(np.mean(differences > 0)),
        "paired_month_mean_ap_difference_bootstrap_95": [
            float(interval[0]),
            float(interval[1]),
        ],
    }


def select_candidate(
    candidates: Sequence[str],
    rows: Mapping[tuple[str, int, str], Mapping[str, object]],
    fields: Sequence[str],
    controls: Sequence[str],
) -> tuple[str, dict[str, object]]:
    rankings: dict[str, dict[str, object]] = {}
    for candidate in candidates:
        gains = [
            float(rows[(field, phase, candidate)]["onset"]["average_precision"])
            - float(rows[(field, phase, control)]["onset"]["average_precision"])
            for field in fields
            for phase in (0, 1)
            for control in controls
        ]
        if not gains or not np.all(np.isfinite(gains)):
            raise ValueError("invalid predictive candidate ranking")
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


def candidate_gate(
    candidate: str,
    fields: Sequence[str],
    rows: Mapping[tuple[str, int, str], Mapping[str, object]],
    comparisons: Mapping[tuple[str, int, str], Mapping[str, object]],
    mechanisms: Mapping[tuple[str, int, str], Mapping[str, object]],
    controls: Sequence[str],
    horizons: Sequence[int] = (0, 2, 3, 6),
    expected_attempts: int = 35_040,
) -> dict[str, object]:
    """Apply every frozen gate independently for every field and phase."""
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
            future_ap = float(
                rows[(field, phase, "tplus2_future_utility_pair_reference")][
                    "onset"
                ]["average_precision"]
            )
            if not np.all(np.isfinite([candidate_ap, future_ap, *control_aps])):
                failures.append(f"{prefix}:nonfinite_AP")
                recovery = None
            else:
                best_control = max(control_aps)
                denominator = future_ap - best_control
                recovery = (
                    (candidate_ap - best_control) / denominator
                    if denominator > 0
                    else None
                )
                if recovery is None or not np.isfinite(recovery) or recovery <= 0:
                    failures.append(f"{prefix}:future_reference_gap")
            recoveries[f"{field}__phase{phase}"] = (
                None if recovery is None else float(recovery)
            )

            if int(row["work"]["attempted_senses"]) != expected_attempts:
                failures.append(f"{prefix}:attempt_budget")
            if mechanisms[(field, phase, candidate)].get("pass") is not True:
                failures.append(f"{prefix}:mechanism_check")

            for control in controls:
                reference = rows[(field, phase, control)]
                comparison = comparisons[(field, phase, control)]
                control_prefix = f"{prefix}/{control}"
                if candidate_ap <= float(reference["onset"]["average_precision"]):
                    failures.append(f"{control_prefix}:full_onset_AP")
                interval = comparison.get(
                    "paired_month_mean_ap_difference_bootstrap_95"
                )
                if (
                    comparison.get("valid", True) is not True
                    or not isinstance(interval, (list, tuple))
                    or len(interval) != 2
                    or not np.all(np.isfinite(interval))
                    or float(interval[0]) <= 0
                ):
                    failures.append(f"{control_prefix}:paired_month_interval")
                for metric in ("onset", "event_state"):
                    false_key = (
                        "false_alarms"
                        if "false_alarms" in row[metric]
                        else "false_alarm_rate"
                    )
                    candidate_false = float(row[metric][false_key])
                    control_false = float(reference[metric][false_key])
                    if candidate_false > control_false:
                        failures.append(f"{control_prefix}:{metric}_false_alarms")
                for horizon in horizons:
                    key = str(horizon)
                    if int(row["episodes"]["coverage_at_hours"][key]) < int(
                        reference["episodes"]["coverage_at_hours"][key]
                    ):
                        failures.append(f"{control_prefix}:coverage_{key}h")
    return {
        "pass": not failures,
        "failures": failures,
        "future_reference_gap_recovery": recoveries,
    }


__all__ = [
    "candidate_gate",
    "comparison_seed",
    "fixed_masks",
    "metric_row",
    "paired_month",
    "select_candidate",
]
