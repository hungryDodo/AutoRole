"""Paired timing/content root-cause matrix for Room Climate reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting import (
    ReportingDynamics,
    ReportingPolicy,
    fit_reporting_dynamics,
    rollout_policy_set,
)
from autorole.data.room_climate_reporting_evaluation import split_measurements
from autorole.data.room_climate_reporting_metrics import (
    average_precision,
    paired_bootstrap_gain,
    score_arm,
    select_decision_threshold,
)
from autorole.data.room_climate_reporting_models import (
    RidgeLogistic,
    evenly_spaced_indices,
    fit_grouped_ridge_logistic,
)
from autorole.data.room_climate_timing_content import (
    EventFeatureTrace,
    SparseReportTrace,
    build_event_feature_set,
    policy_independent_local_features,
    rollout_local_evidence_policy,
    sparse_trace_from_reports,
)


SPLITS = ("model_fit", "mechanism_select", "validation", "development_transfer")
SCORED_SPLITS = ("mechanism_select", "validation", "development_transfer")


@dataclass(frozen=True)
class FittedEventArm:
    name: str
    decoder: RidgeLogistic
    decision_threshold: float
    traces: Mapping[str, tuple[EventFeatureTrace, ...]]
    selection_rows: tuple[dict, ...] = ()


def _fit_decoder(
    traces: Sequence[EventFeatureTrace], config: Mapping[str, object]
) -> RidgeLogistic:
    maximum = int(config["model"]["maximum_fit_rows_per_measurement"])
    features = []
    labels = []
    groups = []
    for group, trace in enumerate(traces):
        chosen = evenly_spaced_indices(len(trace.labels), maximum)
        features.append(trace.sink_features[chosen])
        labels.append(trace.labels[chosen])
        groups.append(np.full(len(chosen), group, dtype=np.int64))
    model = config["model"]
    return fit_grouped_ridge_logistic(
        np.concatenate(features),
        np.concatenate(labels),
        np.concatenate(groups),
        ridge=float(model["ridge"]),
        maximum_iterations=int(model["maximum_iterations"]),
        tolerance=float(model["convergence_tolerance"]),
    )


def _fit_local_evidence(
    measurements: Sequence[RoomClimateMeasurement],
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
) -> RidgeLogistic:
    maximum = int(config["model"]["maximum_fit_rows_per_measurement"])
    features = []
    labels = []
    groups = []
    for group, item in enumerate(measurements):
        values = policy_independent_local_features(item, dynamics, config)
        chosen = evenly_spaced_indices(len(values), maximum)
        features.append(values[chosen])
        labels.append(item.occupancy.astype(np.int8)[chosen])
        groups.append(np.full(len(chosen), group, dtype=np.int64))
    model = config["model"]
    return fit_grouped_ridge_logistic(
        np.concatenate(features),
        np.concatenate(labels),
        np.concatenate(groups),
        ridge=float(model["local_evidence_ridge"]),
        maximum_iterations=int(model["maximum_iterations"]),
        tolerance=float(model["convergence_tolerance"]),
    )


def _parent_sparse_set(
    measurements: Sequence[RoomClimateMeasurement],
    policy: ReportingPolicy,
    dynamics: ReportingDynamics,
    parent_config: Mapping[str, object],
    payload_bytes: int,
) -> tuple[SparseReportTrace, ...]:
    traces = rollout_policy_set(measurements, policy, dynamics, parent_config)
    result = []
    for item, trace in zip(measurements, traces, strict=True):
        standardized = dynamics.normalizer.transform(item.climate)
        result.append(
            sparse_trace_from_reports(
                item,
                reports=trace.reports,
                selector_scores=trace.selector_scores,
                payload_values=standardized,
                payload_bytes_per_report=payload_bytes,
            )
        )
    return tuple(result)


def _fit_fixed_trace_arm(
    name: str,
    sparse: Mapping[str, tuple[SparseReportTrace, ...]],
    config: Mapping[str, object],
    *,
    view: str,
    reverse_payload: bool = False,
) -> FittedEventArm:
    transformed = {
        split: build_event_feature_set(
            sparse[split], view, reverse_payload_within_node=reverse_payload
        )
        for split in SPLITS
    }
    preliminary = _fit_decoder(transformed["model_fit"], config)
    threshold, _ = select_decision_threshold(
        preliminary, transformed["mechanism_select"], config
    )
    final = _fit_decoder(
        transformed["model_fit"] + transformed["mechanism_select"], config
    )
    return FittedEventArm(name, final, threshold, transformed)


def _selection_ap(
    traces: Sequence[EventFeatureTrace], decoder: RidgeLogistic, config: Mapping[str, object]
) -> float:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    return float(
        np.mean(
            [
                average_precision(trace.labels, decoder.predict(trace.sink_features, clip))
                for trace in traces
            ]
        )
    )


def _fit_local_family(
    family: str,
    parts: Mapping[str, tuple[RoomClimateMeasurement, ...]],
    dynamics: ReportingDynamics,
    local_model: RidgeLogistic,
    config: Mapping[str, object],
) -> FittedEventArm:
    basis = tuple(
        rollout_local_evidence_policy(
            item,
            dynamics,
            config,
            local_model,
            family=family,
            threshold=-1.0,
        )
        for item in parts["model_fit"]
    )
    scores = np.concatenate([trace.selector_scores for trace in basis])
    quantiles = tuple(float(value) for value in config["mechanisms"]["threshold_quantiles"])
    thresholds = sorted(set(float(np.quantile(scores, value)) for value in quantiles))
    candidates = []
    selection_rows = []
    for threshold in thresholds:
        sparse_fit = tuple(
            rollout_local_evidence_policy(
                item,
                dynamics,
                config,
                local_model,
                family=family,
                threshold=threshold,
            )
            for item in parts["model_fit"]
        )
        sparse_select = tuple(
            rollout_local_evidence_policy(
                item,
                dynamics,
                config,
                local_model,
                family=family,
                threshold=threshold,
            )
            for item in parts["mechanism_select"]
        )
        fit = build_event_feature_set(sparse_fit, "timing_and_content")
        select = build_event_feature_set(sparse_select, "timing_and_content")
        decoder = _fit_decoder(fit, config)
        decision_threshold, balanced = select_decision_threshold(decoder, select, config)
        ap = _selection_ap(select, decoder, config)
        reports = sum(trace.report_count for trace in select)
        rows = sum(len(trace.labels) for trace in select)
        selection_rows.append(
            {
                "threshold": threshold,
                "selection_macro_average_precision": ap,
                "selection_macro_balanced_accuracy": balanced,
                "selection_report_fraction": reports / rows,
                "decision_threshold": decision_threshold,
            }
        )
        candidates.append((ap, -reports, -threshold, threshold, decision_threshold))
    _, _, _, selected, decision_threshold = max(candidates)
    sparse = {
        split: tuple(
            rollout_local_evidence_policy(
                item,
                dynamics,
                config,
                local_model,
                family=family,
                threshold=selected,
            )
            for item in parts[split]
        )
        for split in SPLITS
    }
    transformed = {
        split: build_event_feature_set(sparse[split], "timing_and_content")
        for split in SPLITS
    }
    final = _fit_decoder(
        transformed["model_fit"] + transformed["mechanism_select"], config
    )
    return FittedEventArm(
        family,
        final,
        decision_threshold,
        transformed,
        tuple(selection_rows),
    )


def _timing_diagnostics(traces: Sequence[SparseReportTrace]) -> dict:
    labels = np.concatenate([trace.labels for trace in traces]).astype(bool)
    reports = np.concatenate([trace.reports for trace in traces])
    scores = np.concatenate([trace.selector_scores for trace in traces])
    intervals = []
    for trace in traces:
        for node in sorted(map(int, np.unique(trace.native_node_id))):
            timestamps = trace.absolute_time_ms[trace.native_node_id == node]
            intervals.extend((np.diff(timestamps) / 1000.0).tolist())
    interval = np.asarray(intervals)
    return {
        "rows": len(labels),
        "occupancy_prevalence": float(np.mean(labels)),
        "report_fraction": float(np.mean(reports)),
        "report_fraction_when_occupied": float(np.mean(reports[labels])),
        "report_fraction_when_empty": float(np.mean(reports[~labels])),
        "report_indicator_average_precision": average_precision(
            labels, reports.astype(np.float64)
        ),
        "selector_score_average_precision": average_precision(labels, scores),
        "native_per_node_interval_seconds": {
            "p05": float(np.quantile(interval, 0.05)),
            "median": float(np.median(interval)),
            "p95": float(np.quantile(interval, 0.95)),
            "outside_paper_nominal_3_to_5_fraction": float(
                np.mean((interval < 3.0) | (interval > 5.0))
            ),
        },
    }


def _score_arm(arm: FittedEventArm, split: str, config: Mapping[str, object]) -> dict:
    return score_arm(
        arm.name,
        arm.traces[split],
        arm.decoder,
        arm.decision_threshold,
        config,
    )


def _effect(candidate: dict, reference: dict) -> dict:
    candidate_ap = float(candidate["measurement_macro_average_precision"])
    reference_ap = float(reference["measurement_macro_average_precision"])
    return {
        "absolute_macro_ap_difference": candidate_ap - reference_ap,
        "relative_macro_ap_difference": (candidate_ap - reference_ap)
        / max(reference_ap, 1.0e-12),
        "report_difference": int(candidate["requested_work"]["reports"])
        - int(reference["requested_work"]["reports"]),
        "payload_byte_difference": int(candidate["requested_work"]["payload_bytes"])
        - int(reference["requested_work"]["payload_bytes"]),
    }


def run_timing_content_matrix(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    parent: Mapping[str, object],
) -> dict:
    parts = split_measurements(measurements)
    parent_config = parent["config"]
    dynamics = fit_reporting_dynamics(
        parts["model_fit"],
        minimum_variance=float(parent_config["mechanisms"]["state_space"]["minimum_variance"]),
    )
    page_row = parent["fit_and_selection"]["reset_fast_page_innovation"]["policy"]
    periodic_row = parent["fit_and_selection"]["periodic_per_node"]["policy"]
    page_policy = ReportingPolicy(
        "reset_fast_page_innovation", threshold=float(page_row["threshold"])
    )
    periodic_policy = ReportingPolicy("periodic_per_node", phase=int(periodic_row["phase"]))
    payload_bytes = int(config["budget"]["comparison_payload_bytes"])
    page_sparse = {
        split: _parent_sparse_set(
            parts[split], page_policy, dynamics, parent_config, payload_bytes
        )
        for split in SPLITS
    }
    periodic_sparse = {
        split: _parent_sparse_set(
            parts[split], periodic_policy, dynamics, parent_config, payload_bytes
        )
        for split in SPLITS
    }

    arms = {
        "page_timing_only": _fit_fixed_trace_arm(
            "page_timing_only", page_sparse, config, view="timing_only"
        ),
        "page_content_state_only": _fit_fixed_trace_arm(
            "page_content_state_only", page_sparse, config, view="content_state_only"
        ),
        "page_timing_and_content": _fit_fixed_trace_arm(
            "page_timing_and_content", page_sparse, config, view="timing_and_content"
        ),
        "page_payload_reverse": _fit_fixed_trace_arm(
            "page_payload_reverse",
            page_sparse,
            config,
            view="timing_and_content",
            reverse_payload=True,
        ),
        "periodic_timing_only": _fit_fixed_trace_arm(
            "periodic_timing_only", periodic_sparse, config, view="timing_only"
        ),
        "periodic_timing_and_content": _fit_fixed_trace_arm(
            "periodic_timing_and_content",
            periodic_sparse,
            config,
            view="timing_and_content",
        ),
    }
    local_model = _fit_local_evidence(parts["model_fit"], dynamics, config)
    for family in ("local_logit_innovation", "local_logit_confidence"):
        arms[family] = _fit_local_family(
            family, parts, dynamics, local_model, config
        )

    results = {
        split: {name: _score_arm(arm, split, config) for name, arm in arms.items()}
        for split in SCORED_SPLITS
    }
    comparisons = {}
    for split_index, split in enumerate(("validation", "development_transfer")):
        current = results[split]
        full_increment = _effect(
            current["page_timing_and_content"], current["page_timing_only"]
        )
        page_timing_gain = paired_bootstrap_gain(
            current["periodic_timing_only"],
            current["page_timing_only"],
            int(config["evaluation"]["bootstrap_seed"]) + split_index,
        )
        page_full_gain = paired_bootstrap_gain(
            current["periodic_timing_and_content"],
            current["page_timing_and_content"],
            int(config["evaluation"]["bootstrap_seed"]) + 10 + split_index,
        )
        denominator = (
            float(current["page_timing_and_content"]["measurement_macro_average_precision"])
            - float(current["periodic_timing_and_content"]["measurement_macro_average_precision"])
        )
        numerator = (
            float(current["page_timing_only"]["measurement_macro_average_precision"])
            - float(current["periodic_timing_only"]["measurement_macro_average_precision"])
        )
        comparisons[split] = {
            "page_timing_vs_periodic_timing": page_timing_gain,
            "page_full_vs_periodic_full": page_full_gain,
            "payload_increment_over_page_timing": full_increment,
            "aligned_payload_vs_within_node_reverse": _effect(
                current["page_timing_and_content"], current["page_payload_reverse"]
            ),
            "timing_share_of_full_page_minus_periodic_gap": numerator / denominator
            if abs(denominator) > 1.0e-12
            else None,
        }

    selected_new = max(
        ("local_logit_innovation", "local_logit_confidence"),
        key=lambda name: (
            results["mechanism_select"][name]["measurement_macro_average_precision"],
            -results["mechanism_select"][name]["requested_work"]["reports"],
            name,
        ),
    )
    new_mechanism = {
        split: {
            "selected_on_A31_40": selected_new,
            "versus_page_timing": _effect(
                results[split][selected_new], results[split]["page_timing_only"]
            ),
            "versus_periodic_full": _effect(
                results[split][selected_new], results[split]["periodic_timing_and_content"]
            ),
        }
        for split in ("validation", "development_transfer")
    }
    timing_positive = all(
        comparisons[split]["page_timing_vs_periodic_timing"]["relative_macro_ap_gain"] > 0.0
        for split in ("validation", "development_transfer")
    )
    if timing_positive:
        decision = "TIMING_SIGNAL_PRESENT__CO_DESIGN_EVENT_GATE_AND_DECODER"
    else:
        decision = "TIMING_SIGNAL_NOT_STABLE__REASSESS_TASK_AND_SOURCE"
    return {
        "schema": "autorole.room_climate_reporting_timing_content_factorial_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "case_counts": {key: len(value) for key, value in parts.items()},
        "parent_result": {
            "path": config["parent"]["result"],
            "sha256": config["parent"]["sha256"],
            "page_policy": page_policy.manifest(),
            "periodic_policy": periodic_policy.manifest(),
        },
        "source_protocol_audit": {
            "paper_report_interval_seconds": "4 +/- 1",
            "paper_reason_for_variance": "reduce_over_the_air_packet_collisions",
            "sink_observes_only_received_packet_sender_and_time": True,
            "suppressed_native_opportunity_is_not_exposed_to_sink": True,
            "evaluator_queries_held_prediction_at_every_native_timestamp": True,
        },
        "timing_diagnostics": {
            split: _timing_diagnostics(page_sparse[split]) for split in SCORED_SPLITS
        },
        "local_evidence_model": local_model.manifest(),
        "fit_and_selection": {
            name: {
                "decision_threshold": arm.decision_threshold,
                "decoder": arm.decoder.manifest(),
                "selection_rows": list(arm.selection_rows),
            }
            for name, arm in arms.items()
        },
        "results": results,
        "root_cause_comparisons": comparisons,
        "new_mechanism_comparisons": new_mechanism,
        "selected_new_mechanism_on_A31_40": selected_new,
        "boundaries": {
            "locations_A_B_are_consumed_development_data": True,
            "location_C_values_labels_and_floorplan_opened": False,
            "masked_payload_keeps_four_bytes_for_exact_trace_comparison": True,
            "one_byte_pulse_is_only_an_unmeasured_logical_projection": True,
            "payload_reverse_is_offline_diagnostic_not_a_legal_policy": True,
            "no_radio_frame_airtime_energy_or_hardware_claim": True,
            "no_suppressed_source_identity_or_payload_feature": True,
            "development_root_cause_result_not_confirmatory_evidence": True,
        },
    }


__all__ = ["FittedEventArm", "run_timing_content_matrix"]
