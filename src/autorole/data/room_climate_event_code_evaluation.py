"""Parallel matched-rate evaluation for Room Climate one-byte event codes."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Mapping, Sequence

import numpy as np

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_event_code import (
    EventCodeBasis,
    EventCodePolicy,
    build_event_code_basis,
    fit_transition_hazard,
    hybrid_scales,
    policy_scores,
    rollout_event_code_policy,
    transition_recovery_target,
)
from autorole.data.room_climate_matched_logit_evaluation import SPLITS
from autorole.data.room_climate_reporting import fit_reporting_dynamics
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_reporting_metrics import (
    paired_bootstrap_gain,
    score_arm,
    select_decision_threshold,
)
from autorole.data.room_climate_reporting_models import RidgeLogistic
from autorole.data.room_climate_timing_content import (
    EventFeatureTrace,
    SparseReportTrace,
    build_event_feature_set,
)
from autorole.data.room_climate_timing_content_evaluation import (
    _fit_decoder,
    _fit_local_evidence,
)


SCORED_SPLITS = ("mechanism_select", "validation", "development_transfer")
ADAPTIVE_FAMILIES = (
    "page_event_code",
    "innovation_event_code",
    "page_or_innovation_event_code",
    "state_change_age_event_code",
    "transition_hazard_event_code",
)
STATIC_FAMILIES = ("periodic_event_code", "fit_priority_event_code")


@dataclass(frozen=True)
class FittedEventCodeArm:
    name: str
    policy: EventCodePolicy
    decoder: RidgeLogistic
    decision_threshold: float
    traces: Mapping[str, tuple[EventFeatureTrace, ...]]
    selection_score: Mapping[str, object]
    selection_rows: tuple[dict, ...]


def _sparse_set(
    bases: Sequence[EventCodeBasis],
    policy: EventCodePolicy,
    config: Mapping[str, object],
    scales: tuple[float, float],
) -> tuple[SparseReportTrace, ...]:
    return tuple(rollout_event_code_policy(row, policy, config, scales) for row in bases)


def _preliminary_score(
    policy: EventCodePolicy,
    bases: Mapping[str, tuple[EventCodeBasis, ...]],
    config: Mapping[str, object],
    scales: tuple[float, float],
) -> tuple[dict, float]:
    sparse_fit = _sparse_set(bases["model_fit"], policy, config, scales)
    sparse_select = _sparse_set(bases["mechanism_select"], policy, config, scales)
    fit = build_event_feature_set(sparse_fit, "timing_and_content")
    select = build_event_feature_set(sparse_select, "timing_and_content")
    decoder = _fit_decoder(fit, config)
    threshold, _ = select_decision_threshold(decoder, select, config)
    score = _score_with_incorrect_age(policy.name, select, decoder, threshold, config)
    return score, threshold


def _selection_key(row: tuple[EventCodePolicy, dict, float], best_ap: float) -> tuple:
    policy, score, _ = row
    ap = float(score["measurement_macro_average_precision"])
    eligible = ap >= best_ap * 0.98
    return (
        eligible,
        float(score["transition_recall"]) if eligible else ap,
        -float(score["macro_transition_region_brier"]) if eligible else 0.0,
        -float(score["mean_incorrect_age_seconds"]) if eligible else 0.0,
        -int(score["requested_work"]["reports"]) if eligible else 0,
        json.dumps(policy.manifest(), sort_keys=True),
    )


def _select_and_fit_arm(
    family: str,
    rate: float,
    candidates: Sequence[EventCodePolicy],
    bases: Mapping[str, tuple[EventCodeBasis, ...]],
    config: Mapping[str, object],
    scales: tuple[float, float],
) -> FittedEventCodeArm:
    rows = []
    candidates_with_scores = []
    for policy in candidates:
        score, threshold = _preliminary_score(policy, bases, config, scales)
        row = {
            "policy": policy.manifest(),
            "decision_threshold": threshold,
            "measurement_macro_average_precision": score[
                "measurement_macro_average_precision"
            ],
            "transition_recall": score["transition_recall"],
            "macro_transition_region_brier": score["macro_transition_region_brier"],
            "mean_incorrect_age_seconds": score["mean_incorrect_age_seconds"],
            "report_fraction": score["requested_work"]["report_fraction"],
            "reports": score["requested_work"]["reports"],
        }
        rows.append(row)
        candidates_with_scores.append((policy, score, threshold))
    best_ap = max(float(row[1]["measurement_macro_average_precision"]) for row in candidates_with_scores)
    selected_policy, selected_score, selected_threshold = max(
        candidates_with_scores, key=lambda row: _selection_key(row, best_ap)
    )
    sparse = {
        split: _sparse_set(bases[split], selected_policy, config, scales)
        for split in SPLITS
    }
    traces = {
        split: build_event_feature_set(sparse[split], "timing_and_content")
        for split in SPLITS
    }
    decoder = _fit_decoder(traces["model_fit"] + traces["mechanism_select"], config)
    name = f"{family}__rate_{rate:.2f}"
    return FittedEventCodeArm(
        name,
        selected_policy,
        decoder,
        selected_threshold,
        traces,
        selected_score,
        tuple(rows),
    )


def _incorrect_ages(
    trace: EventFeatureTrace, probabilities: np.ndarray, threshold: float
) -> np.ndarray:
    decisions = probabilities >= threshold
    labels = trace.labels.astype(bool)
    result = np.zeros(len(labels), dtype=np.float64)
    start: int | None = None
    for row, wrong in enumerate(decisions != labels):
        if wrong:
            if start is None:
                start = int(trace.absolute_time_ms[row])
            result[row] = max(0.0, (int(trace.absolute_time_ms[row]) - start) / 1000.0)
        else:
            start = None
    return result


def _score_with_incorrect_age(
    name: str,
    traces: Sequence[EventFeatureTrace],
    decoder: RidgeLogistic,
    threshold: float,
    config: Mapping[str, object],
) -> dict:
    result = score_arm(name, traces, decoder, threshold, config)
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    per_measurement = []
    all_ages = []
    for base, trace in zip(result["per_measurement"], traces, strict=True):
        ages = _incorrect_ages(trace, decoder.predict(trace.sink_features, clip), threshold)
        all_ages.append(ages)
        per_measurement.append(
            {
                **base,
                "mean_incorrect_age_seconds": float(np.mean(ages)),
                "p95_incorrect_age_seconds": float(np.quantile(ages, 0.95)),
                "maximum_incorrect_age_seconds": float(np.max(ages)),
            }
        )
    pooled = np.concatenate(all_ages)
    return {
        **result,
        "per_measurement": per_measurement,
        "mean_incorrect_age_seconds": float(
            np.mean([row["mean_incorrect_age_seconds"] for row in per_measurement])
        ),
        "p95_incorrect_age_seconds": float(np.quantile(pooled, 0.95)),
        "maximum_incorrect_age_seconds": float(np.max(pooled)),
    }


def _threshold_candidates(
    family: str,
    rate: float,
    bases: Sequence[EventCodeBasis],
    config: Mapping[str, object],
    scales: tuple[float, float],
) -> tuple[EventCodePolicy, ...]:
    scores = np.concatenate([policy_scores(row, family, scales) for row in bases])
    quantiles = config["mechanisms"]["score_threshold_quantiles"]
    thresholds = sorted(set(float(np.quantile(scores, float(value))) for value in quantiles))
    return tuple(EventCodePolicy(family, rate, threshold=value) for value in thresholds)


def _family_candidates(
    family: str,
    rate: float,
    bases: Sequence[EventCodeBasis],
    config: Mapping[str, object],
    scales: tuple[float, float],
) -> tuple[EventCodePolicy, ...]:
    if family == "periodic_event_code":
        return tuple(
            EventCodePolicy(family, rate, phase=phase)
            for phase in range(max(1, int(round(1.0 / rate))))
        )
    if family == "fit_priority_event_code":
        return tuple(EventCodePolicy(family, rate, priority_node=node) for node in range(1, 5))
    if family == "state_change_age_event_code":
        return tuple(
            EventCodePolicy(family, rate, refresh_opportunities=int(value))
            for value in config["mechanisms"]["state_refresh_opportunities"]
        )
    return _threshold_candidates(family, rate, bases, config, scales)


def _paired_checks(candidate: dict, reference: dict, config: Mapping[str, object], seed: int) -> dict:
    paired = paired_bootstrap_gain(reference, candidate, seed)
    candidate_work = candidate["requested_work"]
    reference_work = reference["requested_work"]
    checks = {
        "ap_gain_at_least_two_percent": paired["relative_macro_ap_gain"]
        >= float(config["decision"]["strong_signal_minimum_relative_macro_ap_gain"]),
        "paired_interval_lower_above_zero": paired["relative_gain_interval_95"][0] > 0.0,
        "transition_recall_noninferior": candidate["transition_recall"]
        >= reference["transition_recall"],
        "transition_brier_nonincrease": candidate["macro_transition_region_brier"]
        <= reference["macro_transition_region_brier"],
        "incorrect_age_nonincrease": candidate["mean_incorrect_age_seconds"]
        <= reference["mean_incorrect_age_seconds"],
        "reports_nonincrease": candidate_work["reports"] <= reference_work["reports"],
        "payload_bytes_nonincrease": candidate_work["payload_bytes"]
        <= reference_work["payload_bytes"],
    }
    report_reduction = 1.0 - candidate_work["reports"] / max(reference_work["reports"], 1)
    pareto_checks = {
        "ap_noninferior": paired["relative_macro_ap_gain"]
        >= float(config["decision"]["pareto_ap_noninferiority_margin"]),
        "transition_recall_noninferior": checks["transition_recall_noninferior"],
        "transition_brier_nonincrease": checks["transition_brier_nonincrease"],
        "incorrect_age_nonincrease": checks["incorrect_age_nonincrease"],
        "report_reduction_at_least_twenty_percent": report_reduction
        >= float(config["decision"]["pareto_minimum_report_reduction"]),
    }
    return {
        **paired,
        "checks": checks,
        "strong_signal": all(checks.values()),
        "pareto_checks": pareto_checks,
        "pareto_signal": all(pareto_checks.values()),
        "report_reduction": report_reduction,
    }


def _arm_summary(arm: FittedEventCodeArm) -> dict:
    return {
        "name": arm.name,
        "policy": arm.policy.manifest(),
        "decoder": arm.decoder.manifest(),
        "decision_threshold": arm.decision_threshold,
        "selection_score": dict(arm.selection_score),
        "selection_rows": list(arm.selection_rows),
    }


def run_event_code_matrix(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> dict:
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(
        parts["model_fit"],
        minimum_variance=float(reporting_config["mechanisms"]["state_space"]["minimum_variance"]),
    )
    local_model = _fit_local_evidence(parts["model_fit"], dynamics, config)
    if local_model.manifest() != parent["local_evidence_model"]:
        raise RuntimeError("Room Climate event-code local model did not reproduce its parent")
    hazard_model = fit_transition_hazard(parts["model_fit"], dynamics, config)
    hazard_targets = tuple(
        transition_recovery_target(
            item, float(config["evaluation"]["transition_horizon_seconds"])
        )
        for item in parts["model_fit"]
    )
    bases = {
        split: tuple(
            build_event_code_basis(item, dynamics, config, local_model, hazard_model)
            for item in parts[split]
        )
        for split in SPLITS
    }
    scales = hybrid_scales(
        bases["model_fit"], float(config["mechanisms"]["hybrid_scale_quantile"])
    )
    arms: dict[str, FittedEventCodeArm] = {}
    rates = tuple(float(value) for value in config["budget"]["report_rate_ceilings"])
    for rate in rates:
        for family in STATIC_FAMILIES + ADAPTIVE_FAMILIES:
            arm = _select_and_fit_arm(
                family,
                rate,
                _family_candidates(family, rate, bases["model_fit"], config, scales),
                bases,
                config,
                scales,
            )
            arms[arm.name] = arm
    all_policy = EventCodePolicy("all_report_event_code", 1.0)
    all_sparse = {
        split: _sparse_set(bases[split], all_policy, config, scales) for split in SPLITS
    }
    all_traces = {
        split: build_event_feature_set(all_sparse[split], "timing_and_content")
        for split in SPLITS
    }
    all_preliminary = _fit_decoder(all_traces["model_fit"], config)
    all_threshold, _ = select_decision_threshold(
        all_preliminary, all_traces["mechanism_select"], config
    )
    arms["all_report_event_code"] = FittedEventCodeArm(
        "all_report_event_code",
        all_policy,
        _fit_decoder(all_traces["model_fit"] + all_traces["mechanism_select"], config),
        all_threshold,
        all_traces,
        {},
        (),
    )
    results = {
        split: {
            name: _score_with_incorrect_age(
                name, arm.traces[split], arm.decoder, arm.decision_threshold, config
            )
            for name, arm in arms.items()
        }
        for split in SCORED_SPLITS
    }
    gates = {}
    selected = {}
    for rate_index, rate in enumerate(rates):
        suffix = f"__rate_{rate:.2f}"
        candidate_names = [f"{family}{suffix}" for family in ADAPTIVE_FAMILIES]
        selected_name = max(
            candidate_names,
            key=lambda name: _selection_key(
                (arms[name].policy, dict(arms[name].selection_score), arms[name].decision_threshold),
                max(
                    float(arms[value].selection_score["measurement_macro_average_precision"])
                    for value in candidate_names
                ),
            ),
        )
        selected[f"{rate:.2f}"] = selected_name
        gates[f"{rate:.2f}"] = {}
        for split_index, split in enumerate(("validation", "development_transfer")):
            controls = [f"{family}{suffix}" for family in STATIC_FAMILIES]
            reference = max(
                controls,
                key=lambda name: (
                    results[split][name]["measurement_macro_average_precision"],
                    -results[split][name]["requested_work"]["reports"],
                    name,
                ),
            )
            gates[f"{rate:.2f}"][split] = {
                "candidate": selected_name,
                "conservative_whole_static_reference": reference,
                **_paired_checks(
                    results[split][selected_name],
                    results[split][reference],
                    config,
                    9042070 + rate_index * 2 + split_index,
                ),
            }
    strong_rates = [
        rate
        for rate, rows in gates.items()
        if all(row["strong_signal"] for row in rows.values())
    ]
    pareto_rates = [
        rate
        for rate, rows in gates.items()
        if all(row["pareto_signal"] for row in rows.values())
    ]
    if strong_rates:
        decision = "EVENT_CODE_STRONG_SIGNAL_ON_CONSUMED_AB__FREEZE_ONE_FRESH_C_BOUNDARY"
    elif pareto_rates:
        decision = "EVENT_CODE_PARETO_SIGNAL_ON_CONSUMED_AB__DIAGNOSE_AND_FREEZE_ONE_RATE"
    else:
        decision = "EVENT_CODE_MECHANISM_FAILS_TRANSFER_GATE__AUDIT_OPPORTUNITY_OR_PIVOT"
    return {
        "schema": "autorole.room_climate_event_code_selector_factorial_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "case_counts": {split: len(parts[split]) for split in SPLITS},
        "payload_code": {
            "bytes_per_report": 1,
            "fields": ["local_state_sign", "local_logit_change_sign"],
            "magnitude_transmitted": False,
        },
        "local_evidence_model": local_model.manifest(),
        "transition_hazard_model": hazard_model.manifest(),
        "transition_hazard_fit_denominator": {
            "measurements": len(hazard_targets),
            "rows": int(sum(len(value) for value in hazard_targets)),
            "positive_rows": int(sum(np.count_nonzero(value) for value in hazard_targets)),
            "target_is_fit_only": True,
        },
        "hybrid_scales": {"page": scales[0], "innovation": scales[1]},
        "selected_adaptive_on_A31_40": selected,
        "arms": {name: _arm_summary(arm) for name, arm in arms.items()},
        "results": results,
        "consumed_AB_gates": gates,
        "strong_signal_rates": strong_rates,
        "pareto_signal_rates": pareto_rates,
        "boundaries": {
            "locations_A_B_consumed_development_data": True,
            "location_C_values_labels_floorplan_opened": False,
            "all_selectable_arms_share_identical_one_byte_event_code": True,
            "all_native_rows_scored": True,
            "incorrect_age_is_evaluation_only_and_not_actor_visible": True,
            "logical_bytes_are_not_radio_energy_or_hardware_evidence": True,
            "development_root_cause_result_not_confirmatory": True,
        },
    }


__all__ = ["FittedEventCodeArm", "run_event_code_matrix"]
