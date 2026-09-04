"""Matched-payload selector evaluation for Room Climate local logits."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_matched_logit import (
    selected_parent_threshold,
    sparse_logit_from_local_policy,
    sparse_logit_from_reporting_policy,
)
from autorole.data.room_climate_reporting import (
    ReportingPolicy,
    fit_reporting_dynamics,
)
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
    _selection_ap,
)


SPLITS = ("model_fit", "mechanism_select", "validation", "development_transfer")
SCORED_SPLITS = ("mechanism_select", "validation", "development_transfer")


@dataclass(frozen=True)
class MatchedLogitArm:
    name: str
    decoder: RidgeLogistic
    decision_threshold: float
    selection_macro_ap: float
    selection_report_fraction: float
    traces: Mapping[str, tuple[EventFeatureTrace, ...]]
    policy: Mapping[str, object]
    selection_rows: tuple[dict, ...] = ()


def _fit_sparse_arm(
    name: str,
    sparse: Mapping[str, tuple[SparseReportTrace, ...]],
    config: Mapping[str, object],
    *,
    view: str = "timing_and_content",
    reverse_payload: bool = False,
    policy: Mapping[str, object],
    selection_rows: tuple[dict, ...] = (),
) -> MatchedLogitArm:
    traces = {
        split: build_event_feature_set(
            sparse[split], view, reverse_payload_within_node=reverse_payload
        )
        for split in SPLITS
    }
    preliminary = _fit_decoder(traces["model_fit"], config)
    threshold, _ = select_decision_threshold(
        preliminary, traces["mechanism_select"], config
    )
    selection_ap = _selection_ap(traces["mechanism_select"], preliminary, config)
    selection_reports = sum(trace.report_count for trace in traces["mechanism_select"])
    selection_total = sum(len(trace.labels) for trace in traces["mechanism_select"])
    decoder = _fit_decoder(
        traces["model_fit"] + traces["mechanism_select"], config
    )
    return MatchedLogitArm(
        name,
        decoder,
        threshold,
        selection_ap,
        selection_reports / selection_total,
        traces,
        policy,
        selection_rows,
    )


def _reporting_sparse(
    parts: Mapping[str, tuple[RoomClimateMeasurement, ...]],
    policy: ReportingPolicy,
    dynamics,
    config: Mapping[str, object],
    reporting_config: Mapping[str, object],
    local_model: RidgeLogistic,
) -> dict[str, tuple[SparseReportTrace, ...]]:
    return {
        split: sparse_logit_from_reporting_policy(
            parts[split],
            policy,
            dynamics,
            config,
            reporting_config,
            local_model,
        )
        for split in SPLITS
    }


def _local_sparse(
    parts: Mapping[str, tuple[RoomClimateMeasurement, ...]],
    family: str,
    threshold: float,
    dynamics,
    config: Mapping[str, object],
    local_model: RidgeLogistic,
) -> dict[str, tuple[SparseReportTrace, ...]]:
    return {
        split: sparse_logit_from_local_policy(
            parts[split],
            dynamics,
            config,
            local_model,
            family=family,
            threshold=threshold,
        )
        for split in SPLITS
    }


def _select_reporting_schedule(
    name: str,
    policies: Sequence[ReportingPolicy],
    parts: Mapping[str, tuple[RoomClimateMeasurement, ...]],
    dynamics,
    config: Mapping[str, object],
    reporting_config: Mapping[str, object],
    local_model: RidgeLogistic,
) -> MatchedLogitArm:
    rows = []
    candidates = []
    for policy in policies:
        sparse = {
            split: sparse_logit_from_reporting_policy(
                parts[split],
                policy,
                dynamics,
                config,
                reporting_config,
                local_model,
            )
            for split in ("model_fit", "mechanism_select")
        }
        traces = {
            split: build_event_feature_set(sparse[split], "timing_and_content")
            for split in sparse
        }
        decoder = _fit_decoder(traces["model_fit"], config)
        decision_threshold, balanced = select_decision_threshold(
            decoder, traces["mechanism_select"], config
        )
        ap = _selection_ap(traces["mechanism_select"], decoder, config)
        reports = sum(trace.report_count for trace in traces["mechanism_select"])
        total = sum(len(trace.labels) for trace in traces["mechanism_select"])
        row = {
            "policy": policy.manifest(),
            "selection_macro_average_precision": ap,
            "selection_macro_balanced_accuracy": balanced,
            "selection_report_fraction": reports / total,
            "decision_threshold": decision_threshold,
        }
        rows.append(row)
        candidates.append((ap, -reports, policy.name, policy))
    _, _, _, selected = max(candidates, key=lambda row: row[:3])
    sparse = _reporting_sparse(
        parts, selected, dynamics, config, reporting_config, local_model
    )
    return _fit_sparse_arm(
        name,
        sparse,
        config,
        policy=selected.manifest(),
        selection_rows=tuple(rows),
    )


def _score(arm: MatchedLogitArm, split: str, config: Mapping[str, object]) -> dict:
    return score_arm(
        arm.name,
        arm.traces[split],
        arm.decoder,
        arm.decision_threshold,
        config,
    )


def _paired_gate(
    candidate: dict,
    reference: dict,
    config: Mapping[str, object],
    seed: int,
) -> dict:
    paired = paired_bootstrap_gain(reference, candidate, seed)
    candidate_work = candidate["requested_work"]
    reference_work = reference["requested_work"]
    checks = {
        "relative_macro_ap_gain_at_least_five_percent": paired["relative_macro_ap_gain"]
        >= float(config["decision"]["minimum_relative_macro_ap_gain"]),
        "paired_interval_lower_above_zero": paired["relative_gain_interval_95"][0] > 0.0,
        "reports_nonincrease": candidate_work["reports"] <= reference_work["reports"],
        "payload_bytes_nonincrease": candidate_work["payload_bytes"]
        <= reference_work["payload_bytes"],
        "transition_recall_noninferior": candidate["transition_recall"]
        >= reference["transition_recall"],
        "transition_region_brier_nonincrease": candidate["macro_transition_region_brier"]
        <= reference["macro_transition_region_brier"],
    }
    return {
        **paired,
        "checks": checks,
        "passed": all(checks.values()),
        "reporter_switch_difference_diagnostic_only": candidate_work["reporter_switches"]
        - reference_work["reporter_switches"],
    }


def _effect(candidate: dict, reference: dict) -> dict:
    candidate_ap = float(candidate["measurement_macro_average_precision"])
    reference_ap = float(reference["measurement_macro_average_precision"])
    return {
        "absolute_macro_ap_difference": candidate_ap - reference_ap,
        "relative_macro_ap_difference": (candidate_ap - reference_ap)
        / max(reference_ap, 1.0e-12),
        "reports": int(candidate["requested_work"]["reports"])
        - int(reference["requested_work"]["reports"]),
        "payload_bytes": int(candidate["requested_work"]["payload_bytes"])
        - int(reference["requested_work"]["payload_bytes"]),
        "reporter_switches_diagnostic": int(candidate["requested_work"]["reporter_switches"])
        - int(reference["requested_work"]["reporter_switches"]),
    }


def run_matched_logit_matrix(
    measurements: Sequence[RoomClimateMeasurement],
    config: Mapping[str, object],
    timing_parent: Mapping[str, object],
    reporting_config: Mapping[str, object],
) -> dict:
    parts = split_measurements(measurements)
    dynamics = fit_reporting_dynamics(
        parts["model_fit"],
        minimum_variance=float(reporting_config["mechanisms"]["state_space"]["minimum_variance"]),
    )
    local_model = _fit_local_evidence(parts["model_fit"], dynamics, config)
    parent_model = timing_parent["local_evidence_model"]
    reproduced_parent = local_model.manifest() == parent_model
    if not reproduced_parent:
        raise RuntimeError("Room Climate local evidence model did not reproduce its parent")
    innovation_threshold = selected_parent_threshold(
        timing_parent, "local_logit_innovation"
    )
    confidence_threshold = selected_parent_threshold(
        timing_parent, "local_logit_confidence"
    )
    page_row = timing_parent["parent_result"]["page_policy"]
    page_policy = ReportingPolicy(
        "reset_fast_page_innovation", threshold=float(page_row["threshold"])
    )

    periodic = _select_reporting_schedule(
        "periodic_logit",
        tuple(ReportingPolicy("periodic_per_node", phase=value) for value in range(4)),
        parts,
        dynamics,
        config,
        reporting_config,
        local_model,
    )
    priority = _select_reporting_schedule(
        "fit_priority_logit",
        tuple(
            ReportingPolicy(
                "fit_best_priority_node",
                priority_order=(node,)
                + tuple(value for value in range(1, 5) if value != node),
            )
            for node in range(1, 5)
        ),
        parts,
        dynamics,
        config,
        reporting_config,
        local_model,
    )
    all_sparse = _reporting_sparse(
        parts,
        ReportingPolicy("all_report"),
        dynamics,
        config,
        reporting_config,
        local_model,
    )
    page_sparse = _reporting_sparse(
        parts, page_policy, dynamics, config, reporting_config, local_model
    )
    innovation_sparse = _local_sparse(
        parts,
        "local_logit_innovation",
        innovation_threshold,
        dynamics,
        config,
        local_model,
    )
    confidence_sparse = _local_sparse(
        parts,
        "local_logit_confidence",
        confidence_threshold,
        dynamics,
        config,
        local_model,
    )
    arms = {
        "all_report_logit": _fit_sparse_arm(
            "all_report_logit",
            all_sparse,
            config,
            policy=ReportingPolicy("all_report").manifest(),
        ),
        "fit_priority_logit": priority,
        "periodic_logit": periodic,
        "page_logit": _fit_sparse_arm(
            "page_logit", page_sparse, config, policy=page_policy.manifest()
        ),
        "local_logit_confidence": _fit_sparse_arm(
            "local_logit_confidence",
            confidence_sparse,
            config,
            policy={"family": "local_logit_confidence", "threshold": confidence_threshold},
        ),
        "local_logit_innovation": _fit_sparse_arm(
            "local_logit_innovation",
            innovation_sparse,
            config,
            policy={"family": "local_logit_innovation", "threshold": innovation_threshold},
        ),
        "innovation_timing_only": _fit_sparse_arm(
            "innovation_timing_only",
            innovation_sparse,
            config,
            view="timing_only",
            policy={"ablation_of": "local_logit_innovation", "payload_masked": True},
        ),
        "innovation_payload_reverse": _fit_sparse_arm(
            "innovation_payload_reverse",
            innovation_sparse,
            config,
            reverse_payload=True,
            policy={"ablation_of": "local_logit_innovation", "offline_payload_reverse": True},
        ),
    }
    results = {
        split: {name: _score(arm, split, config) for name, arm in arms.items()}
        for split in SCORED_SPLITS
    }
    controls = (
        "fit_priority_logit",
        "periodic_logit",
        "page_logit",
        "local_logit_confidence",
    )
    reference = max(
        controls,
        key=lambda name: (
            arms[name].selection_macro_ap,
            -arms[name].selection_report_fraction,
            name,
        ),
    )
    gates = {
        split: _paired_gate(
            results[split]["local_logit_innovation"],
            results[split][reference],
            config,
            int(config["evaluation"]["bootstrap_seed"]) + index,
        )
        for index, split in enumerate(("validation", "development_transfer"))
    }
    gate_passed = all(row["passed"] for row in gates.values())
    if gate_passed:
        decision = "MATCHED_LOGIT_ADAPTIVE_GATE_PASSES_CONSUMED_AB__FREEZE_FRESH_BOUNDARY"
    else:
        decision = "MATCHED_LOGIT_ADAPTIVE_GATE_FAILS__DIAGNOSE_SELECTOR_OR_TRANSITION"
    factorial = {
        split: {
            "candidate_vs_timing_only": _effect(
                results[split]["local_logit_innovation"],
                results[split]["innovation_timing_only"],
            ),
            "candidate_vs_reversed_payload": _effect(
                results[split]["local_logit_innovation"],
                results[split]["innovation_payload_reverse"],
            ),
            "candidate_vs_all_report_logit": _effect(
                results[split]["local_logit_innovation"],
                results[split]["all_report_logit"],
            ),
        }
        for split in ("validation", "development_transfer")
    }
    return {
        "schema": "autorole.room_climate_matched_logit_selector_matrix_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "case_counts": {key: len(value) for key, value in parts.items()},
        "parent_result": {
            "path": config["parent"]["result"],
            "sha256": config["parent"]["sha256"],
        },
        "local_evidence_model": local_model.manifest(),
        "local_evidence_model_exactly_reproduced_parent": reproduced_parent,
        "fixed_parent_thresholds": {
            "local_logit_innovation": innovation_threshold,
            "local_logit_confidence": confidence_threshold,
            "page": float(page_row["threshold"]),
        },
        "fit_and_selection": {
            name: {
                "policy": dict(arm.policy),
                "selection_macro_average_precision": arm.selection_macro_ap,
                "selection_report_fraction": arm.selection_report_fraction,
                "decision_threshold": arm.decision_threshold,
                "decoder": arm.decoder.manifest(),
                "selection_rows": list(arm.selection_rows),
            }
            for name, arm in arms.items()
        },
        "results": results,
        "strongest_matched_control_selected_on_A31_40": reference,
        "candidate": "local_logit_innovation",
        "consumed_AB_gate": {"passed": gate_passed, "splits": gates},
        "candidate_factorial": factorial,
        "boundaries": {
            "all_selectable_arms_use_identical_local_logit_payload_representation": True,
            "all_report_logit_is_unbudgeted_diagnostic_only": True,
            "reporter_switches_are_reported_but_not_a_resource_gate": True,
            "reason_switches_are_not_work": "independent single-hop reports do not reassign slots or roles",
            "locations_A_B_are_consumed_development_data": True,
            "location_C_values_labels_and_floorplan_opened": False,
            "logical_payload_bytes_are_not_radio_frame_energy_or_hardware_evidence": True,
            "development_result_not_confirmatory": True,
        },
    }


__all__ = ["MatchedLogitArm", "run_matched_logit_matrix"]
