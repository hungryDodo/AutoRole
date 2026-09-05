"""Formal five-minute Intel paid application-receipt factorial."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from autorole.data.intel_delivery_receipt_belief import PaidReceiptTransport
from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_dynamic_receiver_teacher_experiment import (
    CONTROL_IDS,
    CONTROL_SOURCE_IDS,
    _arm,
    _comparison,
    _control_run,
    _control_traces,
    _row,
    _transport as _teacher_transport,
)
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_material_error_age import fit_material_tolerances
from autorole.data.intel_paid_delivery_receipt import (
    PAID_RECEIPT_MODES,
    RECEIPT_SCORE_OBJECTIVES,
    run_paid_receipt_global_score,
)
from autorole.data.intel_receiver_belief import expected_transport_work_weights
from autorole.data.intel_selector_decoder_attribution import (
    FOUR_HOUR_BLOCK_STEPS,
    validate_transport_seeds,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_paid_delivery_receipt_v1.yaml")
EXPECTED_CONFIG_SHA256 = "5e495bf8fa1bac8e63bc202305e29be1108162dfe5cae87e53a0f8a68bc3d94f"


def receipt_arm_id(score_objective: str, mode: str) -> str:
    if (score_objective not in RECEIPT_SCORE_OBJECTIVES
            or mode not in PAID_RECEIPT_MODES):
        raise ValueError("Intel paid-receipt arm identity is invalid")
    return f"global_{score_objective}_{mode}__full"


RECEIPT_ARM_IDS = tuple(
    receipt_arm_id(objective, mode)
    for objective in RECEIPT_SCORE_OBJECTIVES for mode in PAID_RECEIPT_MODES
)
ARM_IDS = CONTROL_IDS + RECEIPT_ARM_IDS


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonical paid-receipt value: {type(value).__name__}")


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_paid_delivery_receipt",
        value.get("schema_version") != 1,
        value.get("id") != "intel_paid_delivery_receipt_v1",
        value.get("output_json")
        != "outputs/p1r_intel/intel_paid_delivery_receipt_v1.json",
    )):
        raise ValueError("Intel paid-receipt identity changed")
    inputs = value.get("inputs")
    matrix = value.get("matrix")
    protocol = value.get("protocol")
    metric = value.get("metric")
    decision = value.get("decision")
    boundaries = value.get("boundaries")
    if not all(isinstance(row, dict) for row in (
        inputs, matrix, protocol, metric, decision, boundaries,
    )):
        raise ValueError("Intel paid-receipt sections changed")
    seeds = validate_transport_seeds(tuple(matrix.get("transport_seeds", ())))
    hashes = inputs.get("expected_control_action_sha256")
    if not isinstance(hashes, dict) or any((
        inputs.get("source_config")
        != "configs/tasks/intel_event_load_feedback_frontier.yaml",
        inputs.get("trace_recipe_config")
        != "configs/tasks/intel_event_expected_value_frontier.yaml",
        inputs.get("parent_evidence_id")
        != "autorole-p1r-intel-dynamic-receiver-delay-v1-20260905",
        inputs.get("exact_teacher_evidence_id")
        != "autorole-p1r-intel-dynamic-receiver-teacher-v1-20260905",
        int(inputs.get("horizon_minutes", -1)) != 5,
        tuple(inputs.get("fit_intervals", ())) != ("model_fit", "trigger_fit"),
        inputs.get("scored_interval") != "mechanism_select",
        tuple(inputs.get("forbidden_intervals", ())) != ("consumed_audit",),
        set(hashes) != set(CONTROL_SOURCE_IDS.values()),
        any(not isinstance(digest, str) or len(digest) != 64
            for digest in hashes.values()),
        tuple(matrix.get("controls", ())) != CONTROL_IDS,
        tuple(matrix.get("receipt_modes", ())) != PAID_RECEIPT_MODES,
        tuple(matrix.get("score_objectives", ())) != RECEIPT_SCORE_OBJECTIVES,
        int(matrix.get("aggregate_iid_rows", -1)) != len(seeds) * len(ARM_IDS),
        matrix.get("decoder") != "full_received",
        protocol.get("forward_report_budget")
        != "exact_h12_nonroot_count_each_step",
        protocol.get("forward_expected_work_budget")
        != "h12_same_step_scalar_expected_combined_tx_rx_bytes",
        int(protocol.get("bounded_receiver_hypotheses", -1)) != 4,
        int(protocol.get("receipt_payload_bytes", -1)) != 4,
        protocol.get("receipt_semantics")
        != "sink_application_acceptance_generation_step_not_hop_ack",
        protocol.get("receipt_path")
        != "exact_reverse_preinstalled_collection_tree",
        protocol.get("receipt_generation")
        != "every_on_time_sink_accepted_measurement",
        protocol.get("receipt_visibility") != "next_ordinal_only",
        protocol.get("receipt_absence_update")
        != "exact_bayes_sink_acceptance_given_no_receipt",
        protocol.get("global_admission_visibility")
        != "local_scores_and_current_availability_only",
        protocol.get("no_stop_and_wait") is not True,
        metric.get("primary")
        != "fit_q90_mean_age_weighted_excess_c_steps",
        float(metric.get("fit_tolerance_quantile", -1)) != 0.90,
        int(metric.get("paired_block_hours", -1)) != 4,
        int(metric.get("bootstrap_replicates", -1)) != 4000,
        decision.get("reference") != CONTROL_IDS[1],
        decision.get("receipt_information_reference_suffix")
        != "paid_receipt_ignored",
        decision.get("receipt_information_candidate_suffix")
        != "paid_receipt_visible",
        not math.isclose(
            float(decision.get("exact_teacher_q90_gap", -1)),
            1.4966307834301077, abs_tol=1e-15,
        ),
        float(decision.get("minimum_primary_gain", -1)) != 0.15,
        int(decision.get("minimum_positive_seeds_of_8", -1)) != 6,
        int(decision.get("minimum_positive_blocks_of_21", -1)) != 14,
        float(decision.get("minimum_exact_gap_recovery_fraction", -1)) != 0.50,
        decision.get("require_mean_age_nonincrease") is not True,
        decision.get("require_full_mse_nonincrease") is not True,
        decision.get("require_positive_seed_bootstrap_lower_95") is not True,
        decision.get("require_combined_work_nonincrease_for_system_candidate")
        is not True,
        boundaries.get("mechanism_select_is_already_consumed_design_data") is not True,
        boundaries.get("all_receipt_arms_are_privileged_and_admission_ineligible")
        is not True,
        boundaries.get("both_information_arms_pay_the_same_dense_receipt_protocol")
        is not True,
        boundaries.get("same_step_feedback_cannot_change_current_action") is not True,
        boundaries.get("per_hop_ack_never_updates_application_receiver_state")
        is not True,
        boundaries.get("full_decoder_uses_only_actual_on_time_sink_measurements")
        is not True,
        boundaries.get("stepwise_forward_transport_must_match_batch_replay")
        is not True,
        boundaries.get("aggregate_iid_connectivity_is_not_native_packet_or_contention_trace")
        is not True,
        boundaries.get("no_consumed_audit_unopened_deployment_learner_hardware_or_ui")
        is not True,
        int(boundaries.get("numerical_threads", -1)) != 1,
        canonical_config_sha256(value) != EXPECTED_CONFIG_SHA256,
    )):
        raise ValueError("Intel paid-receipt boundary changed")
    return value


def load_paid_receipt_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel paid-receipt config must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel paid-receipt config must be UTF-8") from exc
    return _validate_config(value)


def load_paid_receipt_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_paid_receipt_config_bytes(Path(path).read_bytes())


def _transport(source: Mapping[str, object]) -> PaidReceiptTransport:
    return PaidReceiptTransport(
        measurement_payload_bytes=int(source["measurement_payload_bytes"]),
        receipt_payload_bytes=int(source["receipt_payload_bytes"]),
        frame_overhead_bytes=int(source["frame_overhead_bytes"]),
        ack_bytes=int(source["ack_frame_bytes"]),
        bitrate_bps=int(source["bitrate_bps"]),
        propagation_delay_us=int(source["propagation_delay_us"]),
        ack_turnaround_us=int(source["ack_turnaround_us"]),
        retry_backoff_us=int(source["retry_backoff_us"]),
        deadline_us=int(source["deadline_us"]),
        max_retries=int(source["max_retries"]),
    )


def _receipt_budget(result) -> dict[str, object]:
    network = result.network
    return {
        "mode": result.mode,
        "score_objective": result.score_objective,
        "expected_path_work": result.expected_path_work,
        "envelope_expected_path_work": result.envelope_expected_path_work,
        "measurement_requested_network_reports":
            network["measurement_requested_network_reports"],
        "generated_receipts": network["feedback"]["generated_receipts"],
        "source_visible_receipts": network["feedback"]["source_visible_receipts"],
        "belief_state_sha256": result.belief_state_sha256,
        "stepwise_transport_sha256": result.stepwise_transport_sha256,
        "every_step_count_and_work_within_envelope": all(
            len(row.selected_nonroot) == len(row.envelope_nodes)
            and row.selected_expected_work <= row.expected_work_allowance + 1e-7
            for row in result.step_rows
        ),
        "exact_forward_replay_verified": result.exact_forward_replay_verified,
    }


def _validate_rows(
    rows: Sequence[Mapping[str, object]], config: Mapping[str, object],
) -> None:
    seeds = set(validate_transport_seeds(config["matrix"]["transport_seeds"]))
    expected = {(arm, seed) for arm in ARM_IDS for seed in seeds}
    keys = [(row.get("arm_id"), row.get("transport_seed")) for row in rows]
    if len(keys) != len(expected) or len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Intel paid-receipt row roster is invalid")
    for row in rows:
        receipt = row["arm_id"] in RECEIPT_ARM_IDS
        budget = row.get("expected_budget")
        if row.get("privileged") is not receipt or row.get("admission_eligible") is receipt:
            raise ValueError("Intel paid-receipt row eligibility is invalid")
        if not receipt:
            if budget is not None:
                raise ValueError("Intel paid-receipt control has a budget claim")
            continue
        if not isinstance(budget, Mapping) or any((
            budget.get("mode") not in PAID_RECEIPT_MODES,
            budget.get("score_objective") not in RECEIPT_SCORE_OBJECTIVES,
            type(budget.get("measurement_requested_network_reports")) is not int,
            type(budget.get("generated_receipts")) is not int,
            type(budget.get("source_visible_receipts")) is not int,
            budget.get("source_visible_receipts") > budget.get("generated_receipts"),
            budget.get("every_step_count_and_work_within_envelope") is not True,
            budget.get("exact_forward_replay_verified") is not True,
            any(not isinstance(budget.get(key), str) or len(budget[key]) != 64
                for key in ("belief_state_sha256", "stepwise_transport_sha256")),
            not isinstance(budget.get("expected_path_work"), (int, float)),
            not isinstance(budget.get("envelope_expected_path_work"), (int, float)),
            budget.get("expected_path_work")
            > budget.get("envelope_expected_path_work") + 1e-7,
        )):
            raise ValueError("Intel paid-receipt budget evidence is invalid")


def _qualify_information(
    comparison: Mapping[str, object], config: Mapping[str, object],
) -> dict[str, object]:
    rule = config["decision"]
    metrics = comparison["metrics"]
    recovered = (
        metrics["q90_weighted"]["reference_mean"]
        - metrics["q90_weighted"]["candidate_mean"]
    ) / float(rule["exact_teacher_q90_gap"])
    checks = {
        "primary_gain": metrics["q90_weighted"]["relative_gain"]
        >= float(rule["minimum_primary_gain"]),
        "mean_age_nonincrease": metrics["mean_age"]["relative_gain"] >= 0.0,
        "full_mse_nonincrease": metrics["full_mse"]["relative_gain"] >= 0.0,
        "positive_seeds": metrics["q90_weighted"]["positive_seeds"]
        >= int(rule["minimum_positive_seeds_of_8"]),
        "positive_bootstrap_lower":
            metrics["q90_weighted"]["seed_bootstrap_95"][0] > 0.0,
        "positive_time_blocks": metrics["q90_weighted"]["positive_time_blocks"]
        >= int(rule["minimum_positive_blocks_of_21"]),
        "exact_gap_recovery": recovered
        >= float(rule["minimum_exact_gap_recovery_fraction"]),
    }
    return {
        **checks,
        "exact_q90_gap_recovery_fraction": float(recovered),
        "core_information_signal": all(
            value for key, value in checks.items() if key != "exact_gap_recovery"
        ),
        "passes": all(checks.values()),
    }


def _evaluate(
    rows: Sequence[Mapping[str, object]], config: Mapping[str, object],
) -> dict[str, object]:
    _validate_rows(rows, config)
    summaries = [_arm(rows, arm) for arm in ARM_IDS]
    reference = str(config["decision"]["reference"])
    receipt_information = {}
    visible_vs_reference = {}
    qualifications = {}
    for objective in RECEIPT_SCORE_OBJECTIVES:
        ignored = receipt_arm_id(objective, "paid_receipt_ignored")
        visible = receipt_arm_id(objective, "paid_receipt_visible")
        comparison = _comparison(rows, visible, ignored, config)
        receipt_information[objective] = comparison
        visible_vs_reference[objective] = _comparison(rows, visible, reference, config)
        qualifications[objective] = _qualify_information(comparison, config)
    core_signal = any(row["core_information_signal"] for row in qualifications.values())
    recovered = any(row["passes"] for row in qualifications.values())
    system_candidate = any(
        qualifications[objective]["passes"]
        and visible_vs_reference[objective]["all_realized_work_nonincrease"]
        for objective in RECEIPT_SCORE_OBJECTIVES
    )
    if system_candidate:
        decision = "PAID_RECEIPT_SCALAR_ROUTE_SUPPORTS_DISTRIBUTED_SUCCESSOR"
    elif core_signal:
        decision = "RECEIPT_INFORMATION_SIGNAL_BUT_DENSE_SCALAR_ROUTE_REJECTED"
    else:
        decision = "PAID_RECEIPT_SCALAR_INFORMATION_ROUTE_NOT_SUPPORTED"
    return {
        "decision": decision,
        "arm_summaries": summaries,
        "receipt_information_by_objective": receipt_information,
        "visible_receipt_vs_h12_full": visible_vs_reference,
        "information_qualifications": qualifications,
        "core_receipt_information_signal": core_signal,
        "minimum_exact_gap_recovery_met": recovered,
        "whole_system_candidate_supported": system_candidate,
    }


def run_paid_receipt_experiment(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> dict[str, object]:
    """Run the frozen consumed-design paid receipt factorial."""

    config = _validate_config(dict(experiment_config))
    source = base_config["source"]
    expected = tuple(base_config["task"]["expected_node_roster"])
    tensor = build_wall_clock_node_tensor(
        readings, channels=(base_config["task"]["channel"],), bin_minutes=5,
        plausibility_bounds={base_config["task"]["channel"]:
                             tuple(base_config["task"]["plausible_range"])},
        node_ids=tuple(map(int, expected)), start=source["model_fit"][0],
        end=source["mechanism_select"][1],
    )
    values3, mask3, timestamps, names, channels, clock = tensor
    if set(names) != set(expected) or tuple(channels) != (base_config["task"]["channel"],):
        raise ValueError("Intel paid-receipt tensor identity changed")
    order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
    values, observed = values3[:, order, 0], mask3[:, order, 0].astype(bool)
    ranges = {key: _indices(timestamps, source[key])
              for key in ("model_fit", "trigger_fit", "mechanism_select")}
    if timestamps[ranges["mechanism_select"][-1]] >= pd.Timestamp(source["consumed_audit"][0]):
        raise AssertionError("Intel paid-receipt experiment crossed consumed audit")
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config,
    )
    tolerance = fit_material_tolerances(
        values, observed, ranges["model_fit"],
        (float(config["metric"]["fit_tolerance_quantile"]),),
    )[0]
    tree = choose_etx_tree(
        parse_selected_prr_matrix(connectivity, expected),
        min_prr=float(base_config["routing"]["minimum_directed_prr"]),
        max_hops=4,
    )
    controls = _control_traces(
        normalized, observed, ranges, model, calibration, static,
        diagonal_static, tree, recipe_config,
    )
    for logical_id, trace in controls.items():
        source_id = CONTROL_SOURCE_IDS[logical_id]
        if trace.action_sha256 != config["inputs"]["expected_control_action_sha256"][source_id]:
            raise AssertionError(f"retained Intel control changed: {source_id}")
    transport = _transport(base_config["transport"])
    if transport.receipt_payload_bytes != int(config["protocol"]["receipt_payload_bytes"]):
        raise AssertionError("Intel paid-receipt payload identity changed")
    weights = expected_transport_work_weights(
        tree, expected, max_retries=transport.max_retries,
        data_frame_bytes=(transport.measurement_payload_bytes
                          + transport.frame_overhead_bytes),
        ack_bytes=transport.ack_bytes,
    )
    h12 = controls[CONTROL_IDS[1]]
    namespace = "intel_event_load_feedback_v1__5min"
    control_transport = _teacher_transport(base_config["transport"])
    rows = []
    design = []
    for seed in validate_transport_seeds(config["matrix"]["transport_seeds"]):
        for logical_id, trace in controls.items():
            linked = _control_run(
                trace=trace, logical_id=logical_id, values=values,
                observed=observed, model=model, calibration=calibration,
                tree=tree, availability=availability,
                transport=control_transport,
                seed=seed, namespace=namespace,
                block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            rows.append(_row(
                arm_id=logical_id, seed=seed, trace=trace, linked=linked,
                values=values, observed=observed, model=model,
                tolerance=tolerance, privileged=False, expected_budget=None,
            ))
        for objective in RECEIPT_SCORE_OBJECTIVES:
            for mode in PAID_RECEIPT_MODES:
                result = run_paid_receipt_global_score(
                    raw_values=values, observed=observed,
                    indices=ranges["mechanism_select"], model=model,
                    calibration=calibration, h12_trace=h12, tree=tree,
                    node_ids=expected, fit_availability=availability,
                    expected_work_weights=weights, tolerance_c=tolerance.value_c,
                    mode=mode, score_objective=objective,
                    transport_seed=seed, outcome_namespace=namespace,
                    transport=transport, block_steps=FOUR_HOUR_BLOCK_STEPS,
                )
                budget = _receipt_budget(result)
                arm = receipt_arm_id(objective, mode)
                design.append({"arm_id": arm, "transport_seed": seed, **budget})
                rows.append(_row(
                    arm_id=arm, seed=seed, trace=result.source_trace,
                    linked=result.linked, values=values, observed=observed,
                    model=model, tolerance=tolerance, privileged=True,
                    expected_budget=budget,
                ))
    if len(rows) != int(config["matrix"]["aggregate_iid_rows"]):
        raise AssertionError("Intel paid-receipt row count changed")
    evaluation = _evaluate(rows, config)
    return {
        "schema": "autorole.intel_paid_delivery_receipt_result.v1",
        "decision": evaluation["decision"],
        "clock_metadata": clock,
        "boundaries": dict(config["boundaries"]),
        "model": {
            "alpha": model.alpha, "bias": model.bias,
            "fit_pairs": model.fit_pairs,
        },
        "tolerance": asdict(tolerance),
        "tree": {
            "root": tree.root,
            "parent_edges": [list(row) for row in tree.parent_edges],
        },
        "transport": asdict(transport),
        "control_action_sha256": {
            logical_id: trace.action_sha256 for logical_id, trace in controls.items()
        },
        "receipt_design": design,
        "rows": rows,
        "evaluation": evaluation,
    }


__all__ = [
    "ARM_IDS",
    "DEFAULT_CONFIG",
    "RECEIPT_ARM_IDS",
    "canonical_config_sha256",
    "load_paid_receipt_config",
    "load_paid_receipt_config_bytes",
    "receipt_arm_id",
    "run_paid_receipt_experiment",
]
