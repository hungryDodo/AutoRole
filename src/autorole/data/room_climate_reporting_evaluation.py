"""Fit-only selection and full-denominator evaluation for Room Climate reporting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting import (
    ReportingDynamics,
    ReportingPolicy,
    ReportingTrace,
    fit_reporting_dynamics,
    rollout_policy_set,
    rollout_reporting_policy,
)
from autorole.data.room_climate_reporting_models import (
    RidgeLogistic,
    RidgeValueModel,
    evenly_spaced_indices,
    fit_grouped_ridge_logistic,
    fit_grouped_ridge_value,
)
from autorole.data.room_climate_reporting_metrics import (
    average_precision,
    paired_bootstrap_gain,
    score_arm,
    select_decision_threshold,
)


@dataclass(frozen=True)
class FittedArm:
    policy: ReportingPolicy
    decoder: RidgeLogistic
    decision_threshold: float
    selection_macro_ap: float
    tuning_rows: tuple[dict, ...]


def split_measurements(
    measurements: Sequence[RoomClimateMeasurement],
) -> dict[str, tuple[RoomClimateMeasurement, ...]]:
    by_identity = {(item.location, item.measurement_id): item for item in measurements}
    expected = {("A", value) for value in range(1, 61)} | {
        ("B", value) for value in range(1, 45)
    }
    if set(by_identity) != expected:
        raise ValueError("Room Climate reporting case roster changed")
    return {
        "model_fit": tuple(by_identity[("A", value)] for value in range(1, 31)),
        "mechanism_select": tuple(by_identity[("A", value)] for value in range(31, 41)),
        "validation": tuple(by_identity[("A", value)] for value in range(41, 61)),
        "development_transfer": tuple(by_identity[("B", value)] for value in range(1, 45)),
    }


def _fit_decoder(
    traces: Sequence[ReportingTrace], config: Mapping[str, object]
) -> RidgeLogistic:
    maximum = int(config["split"]["maximum_decoder_fit_rows_per_measurement"])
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


def _selection_ap(
    traces: Sequence[ReportingTrace], decoder: RidgeLogistic, config: Mapping[str, object]
) -> float:
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    return float(
        np.mean(
            [
                average_precision(
                    trace.labels, decoder.predict(trace.sink_features, clip)
                )
                for trace in traces
            ]
        )
    )


def _tune_family(
    policies: Sequence[ReportingPolicy],
    model_fit: Sequence[RoomClimateMeasurement],
    select: Sequence[RoomClimateMeasurement],
    all_fit: Sequence[RoomClimateMeasurement],
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    *,
    direct_model: RidgeValueModel | None = None,
) -> FittedArm:
    rows = []
    candidates = []
    for policy in policies:
        fit_traces = rollout_policy_set(
            model_fit, policy, dynamics, config, direct_model=direct_model
        )
        decoder = _fit_decoder(fit_traces, config)
        select_traces = rollout_policy_set(
            select, policy, dynamics, config, direct_model=direct_model
        )
        decision_threshold, balanced = select_decision_threshold(
            decoder, select_traces, config
        )
        ap = _selection_ap(select_traces, decoder, config)
        report_fraction = sum(trace.report_count for trace in select_traces) / sum(
            len(trace.labels) for trace in select_traces
        )
        row = {
            **policy.manifest(),
            "selection_macro_average_precision": ap,
            "selection_macro_balanced_accuracy": balanced,
            "selection_report_fraction": report_fraction,
            "decision_threshold": decision_threshold,
            "fit_decoder_converged": decoder.converged,
            "fit_decoder_iterations": decoder.iterations,
        }
        rows.append(row)
        candidates.append((ap, -report_fraction, policy.name, policy, decision_threshold))
    _, _, _, selected, threshold = max(candidates, key=lambda value: value[:3])
    final_traces = rollout_policy_set(
        all_fit, selected, dynamics, config, direct_model=direct_model
    )
    final_decoder = _fit_decoder(final_traces, config)
    return FittedArm(selected, final_decoder, threshold, max(value[0] for value in candidates), tuple(rows))


def _fit_direct_value(
    traces: Sequence[ReportingTrace],
    decoder: RidgeLogistic,
    config: Mapping[str, object],
) -> RidgeValueModel:
    maximum = int(config["split"]["maximum_decoder_fit_rows_per_measurement"])
    clip = tuple(float(value) for value in config["model"]["probability_clip"])
    features = []
    targets = []
    groups = []
    for group, trace in enumerate(traces):
        if trace.counterfactual_before is None or trace.counterfactual_after is None:
            raise ValueError("Room Climate direct fit lacks counterfactual features")
        before = decoder.predict(trace.counterfactual_before, clip)
        after = decoder.predict(trace.counterfactual_after, clip)
        labels = trace.labels.astype(np.float64)
        benefit = np.square(before - labels) - np.square(after - labels)
        chosen = evenly_spaced_indices(len(labels), maximum)
        features.append(trace.local_features[chosen])
        targets.append(benefit[chosen])
        groups.append(np.full(len(chosen), group, dtype=np.int64))
    return fit_grouped_ridge_value(
        np.concatenate(features),
        np.concatenate(targets),
        np.concatenate(groups),
        ridge=float(config["mechanisms"]["direct_value"]["ridge"]),
    )


def _threshold_policies(
    name: str,
    fit: Sequence[RoomClimateMeasurement],
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    *,
    direct_model: RidgeValueModel | None = None,
) -> tuple[ReportingPolicy, ...]:
    basis = rollout_policy_set(
        fit,
        ReportingPolicy(name, threshold=-1.0e12),
        dynamics,
        config,
        direct_model=direct_model,
    )
    scores = np.concatenate([trace.selector_scores for trace in basis])
    quantiles = tuple(float(value) for value in config["mechanisms"]["selector_quantile_grid"])
    thresholds = sorted(set(float(np.quantile(scores, value)) for value in quantiles))
    return tuple(ReportingPolicy(name, threshold=value) for value in thresholds)


def _control_values(item: RoomClimateMeasurement, mode: str) -> np.ndarray:
    result = np.array(item.climate, copy=True)
    nodes = tuple(sorted(map(int, np.unique(item.node_id))))
    if mode == "wrong_node_remap":
        original = np.array(result, copy=True)
        for index, node in enumerate(nodes):
            chosen = np.flatnonzero(item.node_id == node)
            donor = original[item.node_id == nodes[(index + 1) % len(nodes)]]
            mapping = np.rint(np.linspace(0, len(donor) - 1, len(chosen))).astype(int)
            result[chosen] = donor[mapping]
    elif mode == "within_measurement_value_permutation":
        for node in nodes:
            chosen = np.flatnonzero(item.node_id == node)
            result[chosen] = result[chosen[::-1]]
    elif mode == "one_node_time_shift":
        chosen = np.flatnonzero(item.node_id == nodes[0])
        result[chosen] = np.roll(result[chosen], 32, axis=0)
    else:
        raise ValueError("unknown Room Climate negative control")
    return result


def _roll_control(
    measurements: Sequence[RoomClimateMeasurement],
    policy: ReportingPolicy,
    dynamics: ReportingDynamics,
    config: Mapping[str, object],
    mode: str,
    direct_model: RidgeValueModel | None,
) -> tuple[ReportingTrace, ...]:
    return tuple(
        rollout_reporting_policy(
            item,
            policy,
            dynamics,
            config,
            direct_model=direct_model,
            climate_override=_control_values(item, mode),
        )[0]
        for item in measurements
    )


def run_reporting_matrix(
    measurements: Sequence[RoomClimateMeasurement], config: Mapping[str, object]
) -> dict:
    parts = split_measurements(measurements)
    all_fit = parts["model_fit"] + parts["mechanism_select"]
    dynamics = fit_reporting_dynamics(
        parts["model_fit"],
        minimum_variance=float(config["mechanisms"]["state_space"]["minimum_variance"]),
    )

    all_fit_model = rollout_policy_set(
        parts["model_fit"], ReportingPolicy("all_report"), dynamics, config
    )
    preliminary_shared = _fit_decoder(all_fit_model, config)
    all_select = rollout_policy_set(
        parts["mechanism_select"], ReportingPolicy("all_report"), dynamics, config
    )
    shared_threshold, _ = select_decision_threshold(
        preliminary_shared, all_select, config
    )
    shared_decoder = _fit_decoder(
        rollout_policy_set(all_fit, ReportingPolicy("all_report"), dynamics, config), config
    )

    periodic = _tune_family(
        tuple(ReportingPolicy("periodic_per_node", phase=value) for value in range(4)),
        parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
    )
    priority_candidates = tuple(
        ReportingPolicy(
            "fit_best_priority_node",
            priority_order=(node,) + tuple(value for value in range(1, 5) if value != node),
        )
        for node in range(1, 5)
    )
    priority_initial = _tune_family(
        priority_candidates,
        parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
    )
    priority_ranking = tuple(
        int(row["priority_order"][0])
        for row in sorted(
            priority_initial.tuning_rows,
            key=lambda row: (-row["selection_macro_average_precision"], row["priority_order"][0]),
        )
    )
    priority = _tune_family(
        (ReportingPolicy("fit_best_priority_node", priority_order=priority_ranking),),
        parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
    )

    periodic_counterfactual = tuple(
        rollout_reporting_policy(
            item,
            periodic.policy,
            dynamics,
            config,
            capture_counterfactual=True,
        )[0]
        for item in parts["model_fit"]
    )
    direct_model = _fit_direct_value(periodic_counterfactual, preliminary_shared, config)
    page = _tune_family(
        _threshold_policies(
            "reset_fast_page_innovation", parts["model_fit"], dynamics, config
        ),
        parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
    )
    state_space = _tune_family(
        _threshold_policies(
            "state_space_information_gain", parts["model_fit"], dynamics, config
        ),
        parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
    )
    direct = _tune_family(
        _threshold_policies(
            "direct_fit_value_reporter",
            parts["model_fit"], dynamics, config, direct_model=direct_model,
        ),
        parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
        direct_model=direct_model,
    )
    fitted = {
        "fit_best_priority_node": priority,
        "periodic_per_node": periodic,
        "reset_fast_page_innovation": page,
        "state_space_information_gain": state_space,
        "direct_fit_value_reporter": direct,
    }

    page_unreset_policy = ReportingPolicy(
        "unreset_page_state_ablation", threshold=page.policy.threshold
    )
    unreset_fit = rollout_policy_set(all_fit, page_unreset_policy, dynamics, config)
    unreset = FittedArm(
        page_unreset_policy,
        _fit_decoder(unreset_fit, config),
        page.decision_threshold,
        0.0,
        (),
    )
    oracle_policy = ReportingPolicy("outcome_aware_myopic_oracle")
    oracle_model_fit = rollout_policy_set(
        parts["model_fit"], oracle_policy, dynamics, config, oracle_decoder=shared_decoder
    )
    oracle_decoder = _fit_decoder(oracle_model_fit, config)
    oracle_select = rollout_policy_set(
        parts["mechanism_select"], oracle_policy, dynamics, config, oracle_decoder=shared_decoder
    )
    oracle_threshold, _ = select_decision_threshold(oracle_decoder, oracle_select, config)
    oracle = FittedArm(
        oracle_policy,
        _fit_decoder(
            rollout_policy_set(
                all_fit, oracle_policy, dynamics, config, oracle_decoder=shared_decoder
            ),
            config,
        ),
        oracle_threshold,
        _selection_ap(oracle_select, oracle_decoder, config),
        (),
    )
    diagnostics = {
        "all_report_task_signal": FittedArm(
            ReportingPolicy("all_report"), shared_decoder, shared_threshold, 0.0, ()
        ),
        "no_report_prevalence": _tune_family(
            (ReportingPolicy("no_report"),),
            parts["model_fit"], parts["mechanism_select"], all_fit, dynamics, config,
        ),
        "unreset_page_state_ablation": unreset,
        "outcome_aware_myopic_oracle": oracle,
    }

    results = {}
    shared_results = {}
    for split_name in ("mechanism_select", "validation", "development_transfer"):
        split_results = {}
        split_shared = {}
        for name, arm in {**fitted, **diagnostics}.items():
            kwargs = {}
            if name == "direct_fit_value_reporter":
                kwargs["direct_model"] = direct_model
            if name == "outcome_aware_myopic_oracle":
                kwargs["oracle_decoder"] = shared_decoder
            traces = rollout_policy_set(
                parts[split_name], arm.policy, dynamics, config, **kwargs
            )
            split_results[name] = score_arm(
                name, traces, arm.decoder, arm.decision_threshold, config
            )
            split_shared[name] = score_arm(
                name, traces, shared_decoder, shared_threshold, config
            )
        results[split_name] = split_results
        shared_results[split_name] = split_shared

    static_reference = max(
        ("fit_best_priority_node", "periodic_per_node"),
        key=lambda name: (
            results["mechanism_select"][name]["measurement_macro_average_precision"],
            -results["mechanism_select"][name]["requested_work"]["reports"],
            name,
        ),
    )
    selected_legal = max(
        (
            "reset_fast_page_innovation",
            "state_space_information_gain",
            "direct_fit_value_reporter",
        ),
        key=lambda name: (
            results["validation"][name]["measurement_macro_average_precision"],
            -results["validation"][name]["requested_work"]["reports"],
            name,
        ),
    )
    gates = {}
    for split_index, split_name in enumerate(("validation", "development_transfer")):
        reference_candidates = [static_reference]
        if selected_legal != "direct_fit_value_reporter":
            reference_candidates.append("direct_fit_value_reporter")
        reference = max(
            reference_candidates,
            key=lambda name: results[split_name][name]["measurement_macro_average_precision"],
        )
        ref = results[split_name][reference]
        candidate = results[split_name][selected_legal]
        paired = paired_bootstrap_gain(ref, candidate, 9042026 + split_index)
        work_nonincrease = all(
            candidate["requested_work"][axis] <= ref["requested_work"][axis]
            for axis in ("source_sensor_reads", "reports", "payload_bytes", "reporter_switches")
        )
        checks = {
            "relative_macro_ap_gain_at_least_five_percent": paired["relative_macro_ap_gain"] >= 0.05,
            "paired_interval_lower_above_zero": paired["relative_gain_interval_95"][0] > 0.0,
            "transition_recall_noninferior": candidate["transition_recall"] >= ref["transition_recall"],
            "requested_work_nonincrease": work_nonincrease,
        }
        gates[split_name] = {
            "selected_legal_arm": selected_legal,
            "whole_reference_arm": reference,
            **paired,
            "checks": checks,
            "passed": all(checks.values()),
        }

    oracle_opportunity = {}
    for split_index, split_name in enumerate(("validation", "development_transfer")):
        oracle_opportunity[split_name] = paired_bootstrap_gain(
            results[split_name][static_reference],
            results[split_name]["outcome_aware_myopic_oracle"],
            9042036 + split_index,
        )
    gate_passed = all(row["passed"] for row in gates.values())
    oracle_below = all(
        row["relative_macro_ap_gain"] < 0.05 for row in oracle_opportunity.values()
    )
    if gate_passed:
        decision = "OPEN_HELD_LOCATION_C_ONCE_WITHOUT_RETUNING"
    elif oracle_below:
        decision = "CLOSE_NATIVE_REPORTING_TASK_STATIC_SATURATED"
    elif gates["validation"]["relative_macro_ap_gain"] > 0.0 and gates[
        "development_transfer"
    ]["relative_macro_ap_gain"] <= 0.0:
        decision = "REWORK_CROSS_LOCATION_SHIFT"
    else:
        decision = "REWORK_CAUSAL_INFORMATION_OR_SELECTOR_GAP"

    controls = {}
    selected_arm = fitted[selected_legal]
    for split_name in ("validation", "development_transfer"):
        controls[split_name] = {}
        for mode in config["evaluation"]["controls"]:
            traces = _roll_control(
                parts[split_name],
                selected_arm.policy,
                dynamics,
                config,
                str(mode),
                direct_model if selected_legal == "direct_fit_value_reporter" else None,
            )
            controls[split_name][str(mode)] = score_arm(
                f"{selected_legal}__{mode}",
                traces,
                selected_arm.decoder,
                selected_arm.decision_threshold,
                config,
            )

    return {
        "schema": "autorole.room_climate_native_reporting_matrix_result.v1",
        "decision": decision,
        "held_location_C_opened": False,
        "case_counts": {key: len(value) for key, value in parts.items()},
        "dynamics_fit": dynamics.manifest(),
        "direct_value_model": direct_model.manifest(),
        "static_reference_selected_on_A31_40": static_reference,
        "legal_mechanism_selected_on_A41_60": selected_legal,
        "fit_and_selection": {
            name: {
                "policy": arm.policy.manifest(),
                "selection_macro_average_precision": arm.selection_macro_ap,
                "decision_threshold": arm.decision_threshold,
                "decoder": arm.decoder.manifest(),
                "tuning_rows": list(arm.tuning_rows),
            }
            for name, arm in fitted.items()
        },
        "matched_decoder_results": results,
        "shared_all_report_decoder_results": shared_results,
        "selector_decoder_factorial": {
            split_name: {
                name: results[split_name][name]["measurement_macro_average_precision"]
                - shared_results[split_name][name]["measurement_macro_average_precision"]
                for name in results[split_name]
            }
            for split_name in results
        },
        "pilot_gate": {"passed": gate_passed, "splits": gates},
        "illegal_myopic_oracle_opportunity": oracle_opportunity,
        "negative_controls": controls,
        "boundaries": {
            "locations_A_B_consumed": True,
            "location_C_values_labels_floorplan_opened": False,
            "oracle_uses_current_label_and_is_not_admission_eligible": True,
            "source_schedule_is_fixed_and_all_native_rows_are_scored": True,
            "report_work_is_a_logical_proxy_not_measured_radio_or_energy": True,
            "development_pilot_not_confirmatory_evidence": True,
        },
    }


__all__ = [
    "FittedArm",
    "run_reporting_matrix",
    "score_arm",
    "split_measurements",
]
