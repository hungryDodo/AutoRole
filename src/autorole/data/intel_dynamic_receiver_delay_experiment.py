"""Five-minute Intel exact-receiver information-delay experiment."""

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
from autorole.data.intel_dynamic_receiver_delay import RECEIPT_DELAY_STEPS, run_delayed_receiver_teacher
from autorole.data.intel_dynamic_receiver_teacher import run_dynamic_receiver_teacher
from autorole.data.intel_dynamic_receiver_teacher_experiment import (
    CONTROL_IDS,
    CONTROL_SOURCE_IDS,
    PRIMARY_WORK_AXES,
    _arm,
    _comparison,
    _control_run,
    _control_traces,
    _row,
    _transport,
)
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_material_error_age import fit_material_tolerances
from autorole.data.intel_receiver_belief import (
    expected_delivery_probabilities,
    expected_transport_work_weights,
)
from autorole.data.intel_selector_decoder_attribution import FOUR_HOUR_BLOCK_STEPS, validate_transport_seeds
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_dynamic_receiver_delay_v1.yaml")
EXPECTED_CONFIG_SHA256 = "a84c4941beabb3ec101a14ccf8273078aea483d8658d47d21651cdd1d3819e60"
MODELED_CONTROL = "modeled_no_feedback_dynamic"
DELAY_ARM_IDS = {delay: f"exact_receipt_delay_d{delay}" for delay in RECEIPT_DELAY_STEPS}
ARM_IDS = CONTROL_IDS + (MODELED_CONTROL,) + tuple(DELAY_ARM_IDS.values())


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonical receiver-delay value: {type(value).__name__}")


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_dynamic_receiver_delay",
        value.get("schema_version") != 1,
        value.get("id") != "intel_dynamic_receiver_delay_v1",
        value.get("output_json") != "outputs/p1r_intel/intel_dynamic_receiver_delay_v1.json",
    )):
        raise ValueError("Intel receiver-delay identity changed")
    inputs = value.get("inputs")
    matrix = value.get("matrix")
    teacher = value.get("delay_teacher")
    metric = value.get("metric")
    decision = value.get("decision")
    boundaries = value.get("boundaries")
    if not all(isinstance(row, dict) for row in (inputs, matrix, teacher, metric, decision, boundaries)):
        raise ValueError("Intel receiver-delay sections changed")
    seeds = validate_transport_seeds(tuple(matrix.get("transport_seeds", ())))
    hashes = inputs.get("expected_control_action_sha256")
    delay_one = inputs.get("expected_delay_one_action_sha256")
    if not isinstance(hashes, dict) or not isinstance(delay_one, dict) or any((
        inputs.get("source_config") != "configs/tasks/intel_event_load_feedback_frontier.yaml",
        inputs.get("trace_recipe_config") != "configs/tasks/intel_event_expected_value_frontier.yaml",
        inputs.get("parent_evidence_id") != "autorole-p1r-intel-dynamic-receiver-teacher-v1-20260905",
        int(inputs.get("horizon_minutes", -1)) != 5,
        tuple(inputs.get("fit_intervals", ())) != ("model_fit", "trigger_fit"),
        inputs.get("scored_interval") != "mechanism_select",
        tuple(inputs.get("forbidden_intervals", ())) != ("consumed_audit",),
        set(hashes) != set(CONTROL_SOURCE_IDS.values()),
        any(not isinstance(digest, str) or len(digest) != 64 for digest in hashes.values()),
        set(delay_one) != set(map(str, seeds)),
        any(not isinstance(digest, str) or len(digest) != 64 for digest in delay_one.values()),
        tuple(matrix.get("controls", ())) != CONTROL_IDS,
        matrix.get("modeled_control") != MODELED_CONTROL,
        tuple(matrix.get("receipt_delay_steps", ())) != RECEIPT_DELAY_STEPS,
        int(matrix.get("aggregate_iid_rows", -1)) != len(seeds) * len(ARM_IDS),
        matrix.get("decoder") != "full_received",
        teacher.get("admission_eligible") is not False,
        teacher.get("report_budget") != "exact_h12_nonroot_count_each_step",
        teacher.get("expected_work_budget") != "h12_same_step_scalar_expected_combined_tx_rx_bytes",
        teacher.get("action_freezes_before_same_ordinal_transport") is not True,
        teacher.get("actual_sink_decoder_always_uses_true_on_time_deliveries") is not True,
        teacher.get("same_cut_global_current_values_visible") is not True,
        teacher.get("physical_feedback_modeled_or_charged") is not False,
        metric.get("primary") != "fit_q90_mean_age_weighted_excess_c_steps",
        float(metric.get("fit_tolerance_quantile", -1)) != 0.90,
        int(metric.get("paired_block_hours", -1)) != 4,
        int(metric.get("bootstrap_replicates", -1)) != 4000,
        decision.get("reference") != MODELED_CONTROL,
        decision.get("exact_anchor") != DELAY_ARM_IDS[1],
        float(decision.get("minimum_primary_gain", -1)) != 0.15,
        int(decision.get("minimum_positive_seeds_of_8", -1)) != 6,
        int(decision.get("minimum_positive_blocks_of_21", -1)) != 14,
        float(decision.get("minimum_exact_gap_recovery_fraction", -1)) != 0.50,
        tuple(decision.get("batched_feedback_candidate_delays", ())) != (4, 8),
        boundaries.get("every_delay_is_a_separate_closed_loop_action_and_transport_arm") is not True,
        boundaries.get("delay_one_must_match_parent_exact_teacher_action_hashes") is not True,
        boundaries.get("physical_feedback_cost_is_not_modeled_and_no_system_admission_follows") is not True,
        boundaries.get("all_delay_arms_are_privileged_and_admission_ineligible") is not True,
        boundaries.get("stepwise_and_batch_edge_v2_transport_and_prediction_must_match") is not True,
        boundaries.get("state_does_not_read_consumed_audit_or_unopened_deployment") is not True,
        int(boundaries.get("numerical_threads", -1)) != 1,
        canonical_config_sha256(value) != EXPECTED_CONFIG_SHA256,
    )):
        raise ValueError("Intel receiver-delay boundary changed")
    return value


def load_receiver_delay_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel receiver-delay config must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel receiver-delay config must be UTF-8") from exc
    return _validate_config(value)


def load_receiver_delay_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    return load_receiver_delay_config_bytes(Path(path).read_bytes())


def _budget(result, delay: int | None) -> dict[str, object]:
    return {
        "receipt_delay_steps": delay,
        "physical_feedback_charged": False,
        "expected_path_work": result.expected_path_work,
        "envelope_expected_path_work": result.envelope_expected_path_work,
        "requested_network_reports": result.requested_network_reports,
        "envelope_network_reports": result.envelope_network_reports,
        "every_step_count_and_work_within_envelope": all(
            step.envelope_nonroot == len(step.selected_nonroot)
            and step.selected_expected_work <= step.expected_work_allowance + 1e-7
            for step in result.step_rows
        ),
        "stepwise_delivery_sha256": result.stepwise_delivery_sha256,
        "stepwise_transport_sha256": result.stepwise_transport_sha256,
        "prediction_replay_max_abs_error": result.prediction_replay_max_abs_error,
        "exact_batch_replay_verified": result.exact_batch_replay_verified,
    }


def _validate_rows(rows: Sequence[Mapping[str, object]], config: Mapping[str, object]) -> None:
    seeds = set(validate_transport_seeds(config["matrix"]["transport_seeds"]))
    expected = {(arm, seed) for arm in ARM_IDS for seed in seeds}
    keys = [(row.get("arm_id"), row.get("transport_seed")) for row in rows]
    if len(keys) != len(expected) or len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Intel receiver-delay row roster is invalid")
    for row in rows:
        arm = str(row["arm_id"])
        teacher = arm not in CONTROL_IDS
        budget = row.get("expected_budget")
        if row.get("privileged") is not teacher or row.get("admission_eligible") is not (not teacher):
            raise ValueError("Intel receiver-delay row eligibility is invalid")
        if not teacher:
            if budget is not None:
                raise ValueError("Intel receiver-delay control has a budget claim")
            continue
        if not isinstance(budget, Mapping):
            raise ValueError("Intel receiver-delay budget evidence is missing")
        delay = budget.get("receipt_delay_steps")
        expected_delay = None if arm == MODELED_CONTROL else next(
            value for value, name in DELAY_ARM_IDS.items() if name == arm
        )
        numbers = (budget.get("expected_path_work"), budget.get("envelope_expected_path_work"))
        reports = (budget.get("requested_network_reports"), budget.get("envelope_network_reports"))
        prediction = budget.get("prediction_replay_max_abs_error")
        prediction_ok = prediction is None if arm == MODELED_CONTROL else (
            type(prediction) in (int, float) and math.isfinite(prediction)
            and 0.0 <= prediction <= 1.0e-9
        )
        if any((
            delay != expected_delay,
            budget.get("physical_feedback_charged") is not False,
            any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in numbers),
            numbers[0] > numbers[1] + 1e-7,
            any(type(value) is not int or value < 0 for value in reports),
            reports[0] != reports[1],
            budget.get("every_step_count_and_work_within_envelope") is not True,
            budget.get("exact_batch_replay_verified") is not True,
            any(not isinstance(budget.get(key), str) or len(budget[key]) != 64 for key in
                ("stepwise_delivery_sha256", "stepwise_transport_sha256")),
            not prediction_ok,
        )):
            raise ValueError("Intel receiver-delay budget or replay evidence is invalid")


def _qualifies(comparison: Mapping[str, object], config: Mapping[str, object]) -> dict[str, bool]:
    rule = config["decision"]
    metrics = comparison["metrics"]
    checks = {
        "primary_gain": metrics["q90_weighted"]["relative_gain"] >= float(rule["minimum_primary_gain"]),
        "mean_age_nonincrease": metrics["mean_age"]["relative_gain"] >= 0.0,
        "full_mse_nonincrease": metrics["full_mse"]["relative_gain"] >= 0.0,
        "positive_seeds": metrics["q90_weighted"]["positive_seeds"] >= int(rule["minimum_positive_seeds_of_8"]),
        "positive_bootstrap_lower": metrics["q90_weighted"]["seed_bootstrap_95"][0] > 0.0,
        "positive_time_blocks": metrics["q90_weighted"]["positive_time_blocks"] >= int(rule["minimum_positive_blocks_of_21"]),
    }
    return {**checks, "passes": all(checks.values())}


def _evaluate(rows: Sequence[Mapping[str, object]], config: Mapping[str, object]) -> dict[str, object]:
    _validate_rows(rows, config)
    reference = str(config["decision"]["reference"])
    comparisons = {
        str(delay): _comparison(rows, arm, reference, config)
        for delay, arm in DELAY_ARM_IDS.items()
    }
    qualifications = {delay: _qualifies(comparisons[delay], config) for delay in comparisons}
    reference_mean = comparisons["1"]["metrics"]["q90_weighted"]["reference_mean"]
    anchor_mean = comparisons["1"]["metrics"]["q90_weighted"]["candidate_mean"]
    anchor_gap = reference_mean - anchor_mean
    recovery = {}
    for delay, comparison in comparisons.items():
        candidate_mean = comparison["metrics"]["q90_weighted"]["candidate_mean"]
        fraction = (reference_mean - candidate_mean) / anchor_gap if anchor_gap > 0 else -math.inf
        recovery[delay] = {
            "q90_absolute_improvement": reference_mean - candidate_mean,
            "exact_gap_recovery_fraction": fraction,
            "meets_minimum_recovery": fraction >= float(
                config["decision"]["minimum_exact_gap_recovery_fraction"]
            ),
        }
    supported = [
        delay for delay in (4, 8)
        if qualifications[str(delay)]["passes"] and recovery[str(delay)]["meets_minimum_recovery"]
    ]
    if supported:
        decision = "INTEL_RECEIVER_STATE_VALUE_SURVIVES_MULTI_STEP_DELAY"
    elif qualifications["1"]["passes"]:
        decision = "INTEL_RECEIVER_STATE_VALUE_REQUIRES_LOW_DELAY_FEEDBACK"
    else:
        decision = "INTEL_DELAYED_RECEIVER_STATE_VALUE_NOT_SUPPORTED"
    return {
        "decision": decision,
        "arm_summaries": [_arm(rows, arm) for arm in ARM_IDS],
        "delay_vs_modeled_no_feedback": comparisons,
        "delay_qualifications": qualifications,
        "q90_exact_gap_recovery": recovery,
        "highest_supported_batched_delay_steps": max(supported, default=None),
        "paid_feedback_timing_pilot_supported": decision != "INTEL_DELAYED_RECEIVER_STATE_VALUE_NOT_SUPPORTED",
    }


def run_receiver_delay_experiment(
    readings: pd.DataFrame, connectivity: pd.DataFrame,
    base_config: Mapping[str, object], recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> dict[str, object]:
    """Run the frozen five-minute d=1/4/8 receiver-state delay curve."""

    config = _validate_config(dict(experiment_config))
    source = base_config["source"]
    minutes = int(config["inputs"]["horizon_minutes"])
    expected = tuple(base_config["task"]["expected_node_roster"])
    tensor = build_wall_clock_node_tensor(
        readings, channels=(base_config["task"]["channel"],), bin_minutes=minutes,
        plausibility_bounds={base_config["task"]["channel"]: tuple(base_config["task"]["plausible_range"])},
        node_ids=tuple(map(int, expected)), start=source["model_fit"][0],
        end=source["mechanism_select"][1],
    )
    values3, mask3, timestamps, names, channels, clock = tensor
    if set(names) != set(expected) or tuple(channels) != (base_config["task"]["channel"],):
        raise ValueError("Intel receiver-delay tensor identity changed")
    order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
    values, observed = values3[:, order, 0], mask3[:, order, 0].astype(bool)
    ranges = {key: _indices(timestamps, source[key]) for key in ("model_fit", "trigger_fit", "mechanism_select")}
    if timestamps[ranges["mechanism_select"][-1]] >= pd.Timestamp(source["consumed_audit"][0]):
        raise AssertionError("Intel receiver-delay experiment crossed consumed audit")
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config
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
    for logical_id, trace in controls.items():
        source_id = CONTROL_SOURCE_IDS[logical_id]
        if trace.action_sha256 != config["inputs"]["expected_control_action_sha256"][source_id]:
            raise AssertionError(f"retained Intel control changed: {source_id}")
    transport = _transport(base_config["transport"])
    probabilities = expected_delivery_probabilities(tree, expected, max_retries=transport.max_retries)
    weights = expected_transport_work_weights(
        tree, expected, max_retries=transport.max_retries,
        data_frame_bytes=transport.payload_bytes + transport.frame_overhead_bytes,
        ack_bytes=transport.ack_bytes,
    )
    h12 = controls[CONTROL_IDS[1]]
    namespace = f"intel_event_load_feedback_v1__{minutes}min"
    rows: list[dict[str, object]] = []
    design: list[dict[str, object]] = []
    for seed in validate_transport_seeds(config["matrix"]["transport_seeds"]):
        for logical_id, trace in controls.items():
            linked = _control_run(
                trace=trace, logical_id=logical_id, values=values, observed=observed,
                model=model, calibration=calibration, tree=tree, availability=availability,
                transport=transport, seed=seed, namespace=namespace,
                block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            rows.append(_row(
                arm_id=logical_id, seed=seed, trace=trace, linked=linked,
                values=values, observed=observed, model=model, tolerance=tolerance,
                privileged=False, expected_budget=None,
            ))
        modeled = run_dynamic_receiver_teacher(
            raw_values=values, observed=observed, model=model, calibration=calibration,
            h12_trace=h12, indices=ranges["mechanism_select"], tree=tree,
            node_ids=expected, fit_availability=availability,
            delivery_probabilities=probabilities, expected_work_weights=weights,
            mode=MODELED_CONTROL, transport_seed=seed, outcome_namespace=namespace,
            transport=transport, block_steps=FOUR_HOUR_BLOCK_STEPS,
        )
        modeled_budget = _budget(modeled, None)
        design.append({"arm_id": MODELED_CONTROL, "transport_seed": seed, **modeled_budget})
        rows.append(_row(
            arm_id=MODELED_CONTROL, seed=seed, trace=modeled.source_trace,
            linked=modeled.linked, values=values, observed=observed, model=model,
            tolerance=tolerance, privileged=True, expected_budget=modeled_budget,
        ))
        for delay in RECEIPT_DELAY_STEPS:
            result = run_delayed_receiver_teacher(
                raw_values=values, observed=observed, model=model, calibration=calibration,
                h12_trace=h12, indices=ranges["mechanism_select"], tree=tree,
                node_ids=expected, fit_availability=availability,
                delivery_probabilities=probabilities, expected_work_weights=weights,
                receipt_delay_steps=delay, transport_seed=seed,
                outcome_namespace=namespace, transport=transport,
                block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            if delay == 1 and result.source_trace.action_sha256 != config["inputs"]["expected_delay_one_action_sha256"][str(seed)]:
                raise AssertionError("delay-one action no longer matches exact parent teacher")
            budget = _budget(result, delay)
            arm_id = DELAY_ARM_IDS[delay]
            design.append({"arm_id": arm_id, "transport_seed": seed, **budget})
            rows.append(_row(
                arm_id=arm_id, seed=seed, trace=result.source_trace,
                linked=result.linked, values=values, observed=observed, model=model,
                tolerance=tolerance, privileged=True, expected_budget=budget,
            ))
    if len(rows) != int(config["matrix"]["aggregate_iid_rows"]):
        raise AssertionError("Intel receiver-delay row count changed")
    evaluation = _evaluate(rows, config)
    return {
        "schema": "autorole.intel_dynamic_receiver_delay_result.v1",
        "decision": evaluation["decision"],
        "clock_metadata": clock,
        "boundaries": dict(config["boundaries"]),
        "model": {
            "alpha": model.alpha, "bias": model.bias, "fit_pairs": model.fit_pairs,
            "process_variance_by_node": list(map(float, np.diag(model.process_covariance))),
            "measurement_variance_by_node": list(map(float, model.measurement_variance)),
        },
        "tolerance": asdict(tolerance),
        "tree": {"root": tree.root, "parent_edges": [list(row) for row in tree.parent_edges]},
        "transport": asdict(transport),
        "control_action_sha256": {logical_id: trace.action_sha256 for logical_id, trace in controls.items()},
        "delay_design": design,
        "rows": rows,
        "evaluation": evaluation,
    }


__all__ = ["ARM_IDS", "DEFAULT_CONFIG", "DELAY_ARM_IDS", "MODELED_CONTROL",
           "canonical_config_sha256", "load_receiver_delay_config",
           "load_receiver_delay_config_bytes", "run_receiver_delay_experiment"]
