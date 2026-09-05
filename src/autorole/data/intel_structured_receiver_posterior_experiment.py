"""Formal consumed-design Intel structured receiver-posterior diagnostic."""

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

from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_dynamic_receiver_teacher import (
    DynamicTeacherTransport,
    run_dynamic_receiver_teacher,
)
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
from autorole.data.intel_paid_delivery_receipt_experiment import _transport as _paid_transport
from autorole.data.intel_receiver_belief import (
    expected_delivery_probabilities,
    expected_transport_work_weights,
)
from autorole.data.intel_selector_decoder_attribution import (
    FOUR_HOUR_BLOCK_STEPS,
    validate_transport_seeds,
)
from autorole.data.intel_structured_paid_receipt import (
    STRUCTURED_COMPONENT_COUNTS,
    run_structured_paid_receipt,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_structured_receiver_posterior_v1.yaml")
EXPECTED_CONFIG_SHA256 = "e41db7899b77dffd2aaa98f3f86dbde0f1dd606d861438d763cd48810f4f46ba"
CONTROL_ID = CONTROL_IDS[1]
TEACHER_MODES = ("modeled_no_feedback_dynamic", "exact_receipt_dynamic")
RECEIPT_MODES = ("paid_receipt_ignored", "paid_receipt_visible")


def structured_arm_id(components: int, mode: str) -> str:
    if components not in STRUCTURED_COMPONENT_COUNTS or mode not in RECEIPT_MODES:
        raise ValueError("Intel structured posterior arm identity is invalid")
    return f"joint_posterior_m{components}_{mode}__full"


STRUCTURED_ARM_IDS = tuple(
    structured_arm_id(components, mode)
    for components in STRUCTURED_COMPONENT_COUNTS for mode in RECEIPT_MODES
)
ARM_IDS = (CONTROL_ID,) + TEACHER_MODES + STRUCTURED_ARM_IDS


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonical structured-posterior value: {type(value).__name__}")


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_structured_receiver_posterior",
        value.get("schema_version") != 1,
        value.get("id") != "intel_structured_receiver_posterior_v1",
        value.get("output_json")
        != "outputs/p1r_intel/intel_structured_receiver_posterior_v1.json",
    )):
        raise ValueError("Intel structured-posterior identity changed")
    inputs = value.get("inputs")
    matrix = value.get("matrix")
    posterior = value.get("posterior")
    metric = value.get("metric")
    decision = value.get("decision")
    boundaries = value.get("boundaries")
    if not all(isinstance(row, dict) for row in (
        inputs, matrix, posterior, metric, decision, boundaries,
    )):
        raise ValueError("Intel structured-posterior sections changed")
    seeds = validate_transport_seeds(tuple(matrix.get("transport_seeds", ())))
    if any((
        inputs.get("source_config")
        != "configs/tasks/intel_event_load_feedback_frontier.yaml",
        inputs.get("trace_recipe_config")
        != "configs/tasks/intel_event_expected_value_frontier.yaml",
        inputs.get("paid_receipt_parent_evidence_id")
        != "autorole-p1r-intel-paid-delivery-receipt-v1-20260905",
        inputs.get("exact_teacher_parent_evidence_id")
        != "autorole-p1r-intel-dynamic-receiver-teacher-v1-20260905",
        int(inputs.get("horizon_minutes", -1)) != 5,
        tuple(inputs.get("fit_intervals", ())) != ("model_fit", "trigger_fit"),
        inputs.get("scored_interval") != "mechanism_select",
        tuple(inputs.get("forbidden_intervals", ())) != ("consumed_audit",),
        inputs.get("expected_h12_action_sha256")
        != "152930983198df5668b29981b122f1a0313acbda775c85915c348384e8b1602c",
        matrix.get("control") != CONTROL_ID,
        tuple(matrix.get("teacher_modes", ())) != TEACHER_MODES,
        tuple(matrix.get("posterior_component_counts", ()))
        != STRUCTURED_COMPONENT_COUNTS,
        tuple(matrix.get("receipt_modes", ())) != RECEIPT_MODES,
        int(matrix.get("aggregate_iid_rows", -1)) != len(seeds) * len(ARM_IDS),
        posterior.get("family") != "full_kalman_gaussian_mixture",
        posterior.get("reduction")
        != "deterministic_top_mass_plus_moment_matched_tail",
        posterior.get("score") != "expected_full_covariance_dynamic_marginal",
        posterior.get("component_counts_are_predeclared_not_swept") is not True,
        metric.get("primary") != "fit_q90_mean_age_weighted_excess_c_steps",
        tuple(metric.get("guards", ()))
        != ("mean_material_age_all_observed_steps", "full_field_mse"),
        float(metric.get("fit_tolerance_quantile", -1)) != 0.90,
        int(metric.get("paired_block_hours", -1)) != 4,
        int(metric.get("bootstrap_replicates", -1)) != 4000,
        decision.get("h12_reference") != CONTROL_ID,
        decision.get("modeled_teacher") != TEACHER_MODES[0],
        decision.get("exact_teacher") != TEACHER_MODES[1],
        float(decision.get("minimum_primary_gain", -1)) != 0.15,
        int(decision.get("minimum_positive_seeds_of_8", -1)) != 6,
        int(decision.get("minimum_positive_blocks_of_21", -1)) != 14,
        decision.get("require_positive_seed_bootstrap_lower_95") is not True,
        decision.get("require_full_mse_nonincrease") is not True,
        decision.get("require_mean_age_nonincrease") is not True,
        not math.isclose(
            float(decision.get("exact_teacher_q90_gap", -1)),
            1.4966307834301077, abs_tol=1e-15,
        ),
        float(decision.get("minimum_exact_gap_recovery_fraction", -1)) != 0.50,
        decision.get("require_combined_work_nonincrease_for_system_candidate") is not True,
        boundaries.get("mechanism_select_is_already_consumed_design_data") is not True,
        boundaries.get("all_structured_and_teacher_arms_are_privileged_and_admission_ineligible") is not True,
        boundaries.get("same_step_transport_outcomes_never_change_current_actions") is not True,
        boundaries.get("structured_receipt_pairs_pay_the_same_dense_reverse_protocol") is not True,
        boundaries.get("joint_posterior_is_bounded_approximation_not_exact_filter") is not True,
        boundaries.get("aggregate_iid_connectivity_is_not_native_packet_or_contention_trace") is not True,
        boundaries.get("full_decoder_compute_is_not_profiled") is not True,
        boundaries.get("no_consumed_audit_unopened_deployment_learner_hardware_or_ui") is not True,
        int(boundaries.get("numerical_threads", -1)) != 1,
        canonical_config_sha256(value) != EXPECTED_CONFIG_SHA256,
    )):
        raise ValueError("Intel structured-posterior boundary changed")
    return value


def load_structured_posterior_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel structured-posterior config must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel structured-posterior config must be UTF-8") from exc
    return _validate_config(value)


def load_structured_posterior_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_structured_posterior_config_bytes(Path(path).read_bytes())


def _teacher_budget(result) -> dict[str, object]:
    return {
        "kind": "privileged_teacher",
        "expected_path_work": result.expected_path_work,
        "envelope_expected_path_work": result.envelope_expected_path_work,
        "requested_network_reports": result.requested_network_reports,
        "envelope_network_reports": result.envelope_network_reports,
        "every_step_count_and_work_within_envelope": all(
            row.envelope_nonroot == len(row.selected_nonroot)
            and row.selected_expected_work <= row.expected_work_allowance + 1e-7
            for row in result.step_rows
        ),
        "exact_batch_replay_verified": result.exact_batch_replay_verified,
        "stepwise_delivery_sha256": result.stepwise_delivery_sha256,
        "stepwise_transport_sha256": result.stepwise_transport_sha256,
        "prediction_replay_max_abs_error": result.prediction_replay_max_abs_error,
    }


def _structured_budget(result) -> dict[str, object]:
    return {
        "kind": "structured_paid_receipt",
        "receipt_mode": result.mode,
        "maximum_components": result.maximum_components,
        "maximum_components_observed": result.maximum_components_observed,
        "expected_path_work": result.expected_path_work,
        "envelope_expected_path_work": result.envelope_expected_path_work,
        "measurement_requested_network_reports":
            result.network["measurement_requested_network_reports"],
        "generated_receipts": result.network["feedback"]["generated_receipts"],
        "source_visible_receipts":
            result.network["feedback"]["source_visible_receipts"],
        "posterior_state_sha256": result.posterior_state_sha256,
        "stepwise_transport_sha256": result.stepwise_transport_sha256,
        "every_step_count_and_work_within_envelope": all(
            len(row.envelope_nodes) == len(row.selected_nonroot)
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
        raise ValueError("Intel structured-posterior row roster is invalid")
    for row in rows:
        arm = str(row["arm_id"])
        privileged = arm != CONTROL_ID
        budget = row.get("expected_budget")
        if row.get("privileged") is not privileged or row.get("admission_eligible") is privileged:
            raise ValueError("Intel structured-posterior eligibility is invalid")
        if not privileged:
            if budget is not None:
                raise ValueError("structured-posterior control has budget evidence")
            continue
        if not isinstance(budget, Mapping) or budget.get(
            "every_step_count_and_work_within_envelope"
        ) is not True:
            raise ValueError("structured-posterior budget evidence is invalid")
        if arm in TEACHER_MODES:
            prediction = budget.get("prediction_replay_max_abs_error")
            prediction_ok = prediction is None if arm == TEACHER_MODES[0] else (
                type(prediction) in (int, float) and math.isfinite(prediction)
                and 0.0 <= prediction <= 1.0e-9
            )
            if any((
                budget.get("kind") != "privileged_teacher",
                budget.get("exact_batch_replay_verified") is not True,
                not prediction_ok,
            )):
                raise ValueError("structured-posterior teacher evidence is invalid")
        else:
            components = next(
                value for value in STRUCTURED_COMPONENT_COUNTS
                if arm.startswith(f"joint_posterior_m{value}_")
            )
            mode = next(value for value in RECEIPT_MODES if value in arm)
            if any((
                budget.get("kind") != "structured_paid_receipt",
                budget.get("receipt_mode") != mode,
                budget.get("maximum_components") != components,
                type(budget.get("maximum_components_observed")) is not int,
                budget.get("maximum_components_observed", components + 1) > components,
                budget.get("exact_forward_replay_verified") is not True,
            )):
                raise ValueError("structured-posterior receipt evidence is invalid")
        if any(
            not isinstance(budget.get(key), str) or len(budget[key]) != 64
            for key in ("stepwise_transport_sha256",)
        ):
            raise ValueError("structured-posterior transport evidence is invalid")


def _qualify(
    comparison: Mapping[str, object], visible_mean: float,
    config: Mapping[str, object],
) -> dict[str, object]:
    rule = config["decision"]
    metrics = comparison["metrics"]
    recovery = (
        float(metrics["q90_weighted"]["reference_mean"]) - visible_mean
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
        "exact_gap_recovery": recovery
        >= float(rule["minimum_exact_gap_recovery_fraction"]),
    }
    return {
        **checks,
        "exact_q90_gap_recovery_fraction": float(recovery),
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
    means = {row["arm_id"]: row for row in summaries}
    information = {}
    vs_h12 = {}
    qualifications = {}
    for components in STRUCTURED_COMPONENT_COUNTS:
        ignored = structured_arm_id(components, RECEIPT_MODES[0])
        visible = structured_arm_id(components, RECEIPT_MODES[1])
        information[str(components)] = _comparison(rows, visible, ignored, config)
        vs_h12[str(components)] = _comparison(rows, visible, CONTROL_ID, config)
        qualifications[str(components)] = _qualify(
            information[str(components)],
            float(means[visible]["mean_q90_age_weighted_excess_c_steps"]), config,
        )
    multimodal = _comparison(
        rows, structured_arm_id(8, RECEIPT_MODES[1]),
        structured_arm_id(1, RECEIPT_MODES[1]), config,
    )
    eight = qualifications["8"]
    system = eight["passes"] and vs_h12["8"]["all_realized_work_nonincrease"]
    if system:
        decision = "STRUCTURED_JOINT_POSTERIOR_SYSTEM_CANDIDATE_SUPPORTED"
    elif eight["passes"]:
        decision = "STRUCTURED_JOINT_POSTERIOR_SUPPORTS_DISTILLATION_NOT_SYSTEM"
    elif eight["core_information_signal"]:
        decision = "JOINT_MULTIMODAL_SIGNAL_BUT_POSTERIOR_SURROGATE_INSUFFICIENT"
    else:
        decision = "STRUCTURED_RECEIVER_POSTERIOR_NOT_SUPPORTED"
    return {
        "decision": decision,
        "arm_summaries": summaries,
        "receipt_information_by_component_count": information,
        "visible_structured_vs_h12_full": vs_h12,
        "eight_vs_one_visible_representation": multimodal,
        "qualifications": qualifications,
        "whole_system_candidate_supported": system,
    }


def run_structured_posterior_experiment(
    readings: pd.DataFrame, connectivity: pd.DataFrame,
    base_config: Mapping[str, object], recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> dict[str, object]:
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
        raise ValueError("Intel structured-posterior tensor identity changed")
    order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
    values, observed = values3[:, order, 0], mask3[:, order, 0].astype(bool)
    ranges = {key: _indices(timestamps, source[key])
              for key in ("model_fit", "trigger_fit", "mechanism_select")}
    if timestamps[ranges["mechanism_select"][-1]] >= pd.Timestamp(source["consumed_audit"][0]):
        raise AssertionError("Intel structured-posterior experiment crossed consumed audit")
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config,
    )
    tolerance = fit_material_tolerances(
        values, observed, ranges["model_fit"],
        (float(config["metric"]["fit_tolerance_quantile"]),),
    )[0]
    tree = choose_etx_tree(
        parse_selected_prr_matrix(connectivity, expected),
        min_prr=float(base_config["routing"]["minimum_directed_prr"]), max_hops=4,
    )
    controls = _control_traces(
        normalized, observed, ranges, model, calibration, static,
        diagonal_static, tree, recipe_config,
    )
    h12 = controls[CONTROL_ID]
    if h12.action_sha256 != config["inputs"]["expected_h12_action_sha256"]:
        raise AssertionError("retained Intel H12 control changed")
    teacher_transport: DynamicTeacherTransport = _teacher_transport(base_config["transport"])
    paid_transport = _paid_transport(base_config["transport"])
    probabilities = expected_delivery_probabilities(
        tree, expected, max_retries=teacher_transport.max_retries,
    )
    weights = expected_transport_work_weights(
        tree, expected, max_retries=teacher_transport.max_retries,
        data_frame_bytes=teacher_transport.payload_bytes
        + teacher_transport.frame_overhead_bytes,
        ack_bytes=teacher_transport.ack_bytes,
    )
    namespace = "intel_event_load_feedback_v1__5min"
    rows = []
    design = []
    for seed in validate_transport_seeds(config["matrix"]["transport_seeds"]):
        linked = _control_run(
            trace=h12, logical_id=CONTROL_ID, values=values, observed=observed,
            model=model, calibration=calibration, tree=tree,
            availability=availability, transport=teacher_transport, seed=seed,
            namespace=namespace, block_steps=FOUR_HOUR_BLOCK_STEPS,
        )
        rows.append(_row(
            arm_id=CONTROL_ID, seed=seed, trace=h12, linked=linked,
            values=values, observed=observed, model=model, tolerance=tolerance,
            privileged=False, expected_budget=None,
        ))
        for mode in TEACHER_MODES:
            result = run_dynamic_receiver_teacher(
                raw_values=values, observed=observed,
                indices=ranges["mechanism_select"], model=model,
                calibration=calibration, h12_trace=h12, tree=tree,
                node_ids=expected, fit_availability=availability,
                delivery_probabilities=probabilities, expected_work_weights=weights,
                mode=mode, transport_seed=seed, outcome_namespace=namespace,
                transport=teacher_transport, block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            budget = _teacher_budget(result)
            design.append({"arm_id": mode, "transport_seed": seed, **budget})
            rows.append(_row(
                arm_id=mode, seed=seed, trace=result.source_trace,
                linked=result.linked, values=values, observed=observed,
                model=model, tolerance=tolerance, privileged=True,
                expected_budget=budget,
            ))
        for components in STRUCTURED_COMPONENT_COUNTS:
            for mode in RECEIPT_MODES:
                result = run_structured_paid_receipt(
                    raw_values=values, observed=observed,
                    indices=ranges["mechanism_select"], model=model,
                    calibration=calibration, h12_trace=h12, tree=tree,
                    node_ids=expected, fit_availability=availability,
                    expected_work_weights=weights, tolerance_c=tolerance.value_c,
                    mode=mode, maximum_components=components,
                    transport_seed=seed, outcome_namespace=namespace,
                    transport=paid_transport, block_steps=FOUR_HOUR_BLOCK_STEPS,
                )
                budget = _structured_budget(result)
                arm = structured_arm_id(components, mode)
                design.append({"arm_id": arm, "transport_seed": seed, **budget})
                rows.append(_row(
                    arm_id=arm, seed=seed, trace=result.source_trace,
                    linked=result.linked, values=values, observed=observed,
                    model=model, tolerance=tolerance, privileged=True,
                    expected_budget=budget,
                ))
    if len(rows) != int(config["matrix"]["aggregate_iid_rows"]):
        raise AssertionError("Intel structured-posterior row count changed")
    evaluation = _evaluate(rows, config)
    return {
        "schema": "autorole.intel_structured_receiver_posterior_result.v1",
        "decision": evaluation["decision"],
        "clock_metadata": clock,
        "boundaries": dict(config["boundaries"]),
        "model": {"alpha": model.alpha, "bias": model.bias, "fit_pairs": model.fit_pairs},
        "tolerance": asdict(tolerance),
        "tree": {"root": tree.root, "parent_edges": [list(row) for row in tree.parent_edges]},
        "transport": {"teacher": asdict(teacher_transport), "paid": asdict(paid_transport)},
        "h12_action_sha256": h12.action_sha256,
        "posterior_design": design,
        "rows": rows,
        "evaluation": evaluation,
    }


__all__ = [
    "ARM_IDS", "DEFAULT_CONFIG", "EXPECTED_CONFIG_SHA256", "STRUCTURED_ARM_IDS",
    "canonical_config_sha256", "load_structured_posterior_config",
    "load_structured_posterior_config_bytes", "run_structured_posterior_experiment",
    "structured_arm_id",
]
