"""Bounded Intel dynamic receiver-state teacher experiment.

The privileged diagnostic only decides whether paid delayed feedback is worth a pilot.
"""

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
    TEACHER_MODES,
    DynamicTeacherTransport,
    run_dynamic_receiver_teacher,
)
from autorole.data.intel_event_attribution import ActionTrace, build_action_trace
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    choose_etx_tree,
    run_link_mechanism,
)
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_event_rate_control import validation_logical_transmit_hotspot
from autorole.data.intel_freshness_health_factorial import _build_traces as freshness_traces
from autorole.data.intel_material_error_age import (
    fit_material_tolerances,
    material_error_age_metrics,
    metric_row,
)
from autorole.data.intel_receiver_belief import (
    expected_delivery_probabilities,
    expected_transport_work_weights,
)
from autorole.data.intel_receiver_belief_factorial import _ensure_sink_local_trace
from autorole.data.intel_selector_decoder_attribution import (
    FOUR_HOUR_BLOCK_STEPS,
    WORK_AXES,
    action_trace_sha256,
    validate_transport_seeds,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_dynamic_receiver_teacher_v1.yaml")
EXPECTED_CONFIG_SHA256 = "d6289073821a36945a45ad0e5d82e8bf79886820c7d0584b744565c6a12c47af"
CONTROL_IDS = ("periodic_k4__full", "event_r20_joint_expected_value_h12__full")
CONTROL_SOURCE_IDS = {CONTROL_IDS[0]: "periodic_k4",
                      CONTROL_IDS[1]: "event_r20_joint_expected_value_h12"}
PRIMARY_WORK_AXES = tuple(axis for axis in WORK_AXES if axis != "delivered_packets")


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonical dynamic-teacher value: {type(value).__name__}")


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_dynamic_receiver_teacher",
        value.get("schema_version") != 1,
        value.get("id") != "intel_dynamic_receiver_teacher_v1",
        value.get("output_json")
        != "outputs/p1r_intel/intel_dynamic_receiver_teacher_v1.json",
    )):
        raise ValueError("Intel dynamic-teacher identity changed")
    inputs = value.get("inputs")
    matrix = value.get("matrix")
    teacher = value.get("teacher")
    metric = value.get("metric")
    decision = value.get("decision")
    boundaries = value.get("boundaries")
    if not all(isinstance(row, dict) for row in (
        inputs, matrix, teacher, metric, decision, boundaries,
    )):
        raise ValueError("Intel dynamic-teacher sections changed")
    seeds = validate_transport_seeds(tuple(matrix.get("transport_seeds", ())))
    expected_hashes = inputs.get("expected_control_action_sha256")
    receipt = decision.get("receipt_information_comparison")
    if not isinstance(expected_hashes, dict) or not isinstance(receipt, dict) or any((
        inputs.get("source_config")
        != "configs/tasks/intel_event_load_feedback_frontier.yaml",
        inputs.get("trace_recipe_config")
        != "configs/tasks/intel_event_expected_value_frontier.yaml",
        inputs.get("context_evidence_id")
        != "autorole-p1r-intel-selector-decoder-attribution-v2-20260905",
        int(inputs.get("horizon_minutes", -1)) != 5,
        tuple(inputs.get("fit_intervals", ())) != ("model_fit", "trigger_fit"),
        inputs.get("scored_interval") != "mechanism_select",
        tuple(inputs.get("forbidden_intervals", ())) != ("consumed_audit",),
        set(expected_hashes) != set(CONTROL_SOURCE_IDS.values()),
        any(not isinstance(digest, str) or len(digest) != 64
            for digest in expected_hashes.values()),
        tuple(matrix.get("controls", ())) != CONTROL_IDS,
        tuple(matrix.get("teacher_modes", ())) != TEACHER_MODES,
        int(matrix.get("aggregate_iid_rows", -1))
        != len(seeds) * (len(CONTROL_IDS) + len(TEACHER_MODES)),
        matrix.get("decoder") != "full_received",
        teacher.get("admission_eligible") is not False,
        teacher.get("report_budget") != "exact_h12_nonroot_count_each_step",
        teacher.get("expected_work_budget")
        != "h12_same_step_scalar_expected_combined_tx_rx_bytes",
        teacher.get("same_ordinal_transport_outcome_visible_to_action") is not False,
        teacher.get("same_cut_global_current_values_visible") is not True,
        teacher.get("next_bin_or_future_values_visible") is not False,
        int(teacher.get("heartbeat_age_steps", -1)) != 12,
        metric.get("primary") != "fit_q90_mean_age_weighted_excess_c_steps",
        float(metric.get("fit_tolerance_quantile", -1)) != 0.90,
        int(metric.get("paired_block_hours", -1)) != 4,
        int(metric.get("bootstrap_replicates", -1)) != 4000,
        receipt != {"candidate": "exact_receipt_dynamic",
                    "reference": "modeled_no_feedback_dynamic"},
        decision.get("teacher_reference") != CONTROL_IDS[1],
        decision.get("age_safety_reference") != CONTROL_IDS[0],
        float(decision.get("minimum_primary_gain", -1)) != 0.15,
        int(decision.get("minimum_positive_seeds_of_8", -1)) != 6,
        int(decision.get("minimum_positive_blocks_of_21", -1)) != 14,
        boundaries.get("teacher_is_privileged_and_never_admission_eligible") is not True,
        boundaries.get("stepwise_and_batch_edge_v2_full_outcomes_and_accounting_must_match") is not True,
        boundaries.get("exact_receiver_online_prediction_and_batch_full_decoder_must_match") is not True,
        boundaries.get("design_diagnostic_does_not_open_or_select_on_consumed_audit") is not True,
        int(boundaries.get("numerical_threads", -1)) != 1,
        canonical_config_sha256(value) != EXPECTED_CONFIG_SHA256,
    )):
        raise ValueError("Intel dynamic-teacher boundary changed")
    return value


def load_dynamic_teacher_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel dynamic-teacher config must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel dynamic-teacher config must be UTF-8") from exc
    return _validate_config(value)


def load_dynamic_teacher_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    return load_dynamic_teacher_config_bytes(Path(path).read_bytes())


def _transport(source: Mapping[str, object]) -> DynamicTeacherTransport:
    return DynamicTeacherTransport(
        payload_bytes=int(source["measurement_payload_bytes"]),
        frame_overhead_bytes=int(source["frame_overhead_bytes"]),
        ack_bytes=int(source["ack_frame_bytes"]),
        bitrate_bps=int(source["bitrate_bps"]),
        propagation_delay_us=int(source["propagation_delay_us"]),
        ack_turnaround_us=int(source["ack_turnaround_us"]),
        retry_backoff_us=int(source["retry_backoff_us"]),
        deadline_us=int(source["deadline_us"]),
        max_retries=int(source["max_retries"]),
    )


def _control_traces(normalized, observed, ranges, model, calibration, static,
                    diagonal_static, tree, recipe_config) -> dict[str, ActionTrace]:
    validation = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, "event_r20", budget_count=4,
    )
    hotspot = validation_logical_transmit_hotspot(
        validation, tree, EXPECTED_NODE_ROSTER,
    )
    controls, _ = freshness_traces(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, diagonal_static, tree, hotspot, recipe_config,
    )
    root = EXPECTED_NODE_ROSTER.index(tree.root)
    return {
        CONTROL_IDS[0]: _ensure_sink_local_trace(
            controls["periodic_k4__diagonal"], observed, root,
        ),
        CONTROL_IDS[1]: _ensure_sink_local_trace(
            controls["event_r20_joint_expected_value_h12__diagonal"], observed, root,
        ),
    }


def _control_run(*, trace: ActionTrace, logical_id: str, values, observed, model,
                 calibration, tree, availability, transport, seed, namespace,
                 block_steps) -> LinkMechanismRun:
    source_id = CONTROL_SOURCE_IDS[logical_id]
    mechanism = LinkMechanism(
        f"{source_id}__dynamic_teacher_control_full", source_id, "full", "received",
        transport.max_retries, False, False, True, "deployable_sensitivity",
    )
    return run_link_mechanism(
        raw_values=values, observed=observed, model=model, calibration=calibration,
        source_trace=trace, source_trace_id=source_id, tree=tree,
        node_ids=EXPECTED_NODE_ROSTER, fit_availability=availability,
        mechanism=mechanism, transport_seed=seed, outcome_namespace=namespace,
        payload_bytes=transport.payload_bytes,
        frame_overhead_bytes=transport.frame_overhead_bytes,
        ack_bytes=transport.ack_bytes, bitrate_bps=transport.bitrate_bps,
        propagation_delay_us=transport.propagation_delay_us,
        ack_turnaround_us=transport.ack_turnaround_us,
        retry_backoff_us=transport.retry_backoff_us,
        deadline_us=transport.deadline_us, block_steps=block_steps,
        transport_key_schema="edge_v2",
    )


def _sha(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def _work(network: Mapping[str, object]) -> dict[str, int | float]:
    maximum = network["maximum_per_node"]
    output = {}
    for axis in WORK_AXES:
        if axis == "maximum_node_tx_bytes":
            value = maximum["tx_bytes"]
        elif axis == "maximum_node_rx_bytes":
            value = maximum["rx_bytes"]
        else:
            value = network[axis]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            raise ValueError(f"Intel teacher work axis is invalid: {axis}")
        output[axis] = value
    return output


def _row(*, arm_id: str, seed: int, trace: ActionTrace, linked: LinkMechanismRun,
         values, observed, model, tolerance, privileged: bool,
         expected_budget: Mapping[str, object] | None) -> dict[str, object]:
    metric = metric_row(material_error_age_metrics(
        linked.decoded, values, observed, model, (tolerance,),
        block_steps=FOUR_HOUR_BLOCK_STEPS,
    ), "fit_q90")
    network = linked.summary["network"]
    return {
        "arm_id": arm_id,
        "transport_seed": seed,
        "decoder": "full",
        "privileged": privileged,
        "admission_eligible": not privileged,
        "source_action_sha256": trace.action_sha256,
        "source_trace_sha256": action_trace_sha256(trace),
        "transport_action_sha256": network["transport_action_sha256"],
        "transport_network_sha256": _sha(network),
        "full_mse": float(linked.decoded.summary["full_mse"]),
        "full_denominator": int(linked.decoded.summary["denominators"]["full"]),
        "q90_age_weighted_excess_c_steps": float(
            metric["mean_age_weighted_excess_c_steps"]
        ),
        "q90_mean_material_age_all_observed_steps": float(
            metric["mean_material_age_all_observed_steps"]
        ),
        "q90_observed_cells": int(metric["observed_cells"]),
        "mse_blocks": linked.decoded.summary["blocks"],
        "q90_blocks": metric["blocks"],
        "mse_per_node": linked.decoded.summary["per_node"],
        "q90_per_node": metric["per_node"],
        "work": _work(network),
        "expected_budget": None if expected_budget is None else dict(expected_budget),
    }


def _arm(rows: Sequence[Mapping[str, object]], arm_id: str) -> dict[str, object]:
    selected = [row for row in rows if row["arm_id"] == arm_id]
    if len(selected) != 8:
        raise ValueError("Intel dynamic-teacher arm is incomplete")
    return {
        "arm_id": arm_id,
        "privileged": bool(selected[0]["privileged"]),
        "mean_full_mse": float(np.mean([row["full_mse"] for row in selected])),
        "mean_q90_age_weighted_excess_c_steps": float(np.mean([
            row["q90_age_weighted_excess_c_steps"] for row in selected
        ])),
        "mean_material_age_all_observed_steps": float(np.mean([
            row["q90_mean_material_age_all_observed_steps"] for row in selected
        ])),
        "mean_work": {
            axis: float(np.mean([row["work"][axis] for row in selected]))
            for axis in selected[0]["work"]
        },
    }


def _bootstrap(left: np.ndarray, right: np.ndarray, repeats: int,
               seed: int) -> list[float]:
    generator = np.random.default_rng(seed)
    choices = generator.integers(0, len(left), size=(repeats, len(left)))
    gains = 1.0 - np.mean(left[choices], axis=1) / np.mean(right[choices], axis=1)
    return list(map(float, np.quantile(gains, (0.025, 0.975))))


def _comparison(rows: Sequence[Mapping[str, object]], candidate: str,
                reference: str, config: Mapping[str, object]) -> dict[str, object]:
    seeds = validate_transport_seeds(config["matrix"]["transport_seeds"])
    keyed = {(row["arm_id"], int(row["transport_seed"])): row for row in rows}
    pairs = [(keyed[(candidate, seed)], keyed[(reference, seed)]) for seed in seeds]
    fields = {
        "full_mse": ("full_mse", "mse_blocks", "sse"),
        "q90_weighted": (
            "q90_age_weighted_excess_c_steps", "q90_blocks",
            "weighted_excess_sum_c_steps",
        ),
        "mean_age": (
            "q90_mean_material_age_all_observed_steps", "q90_blocks", "age_sum",
        ),
    }
    metrics = {}
    for offset, (name, (field, blocks, numerator)) in enumerate(fields.items()):
        left = np.asarray([pair[0][field] for pair in pairs], dtype=np.float64)
        right = np.asarray([pair[1][field] for pair in pairs], dtype=np.float64)
        block_gains = []
        for block in range(len(pairs[0][0][blocks])):
            left_sum = sum(float(row[blocks][block][numerator]) for row, _ in pairs)
            right_sum = sum(float(row[blocks][block][numerator]) for _, row in pairs)
            block_gains.append(1.0 - left_sum / right_sum if right_sum else 0.0)
        metrics[name] = {
            "candidate_mean": float(left.mean()),
            "reference_mean": float(right.mean()),
            "relative_gain": float(1.0 - left.mean() / right.mean()),
            "seed_relative_gains": list(map(float, 1.0 - left / right)),
            "positive_seeds": int(np.sum(left < right)),
            "seed_bootstrap_95": _bootstrap(
                left, right, int(config["metric"]["bootstrap_replicates"]),
                int(config["metric"]["bootstrap_seed"]) + offset,
            ),
            "positive_time_blocks": int(np.sum(np.asarray(block_gains) > 0.0)),
            "time_blocks": len(block_gains),
            "time_block_relative_gains": block_gains,
        }
    work = {}
    for axis in PRIMARY_WORK_AXES:
        left = float(np.mean([row["work"][axis] for row, _ in pairs]))
        right = float(np.mean([row["work"][axis] for _, row in pairs]))
        work[axis] = {
            "candidate_mean": left, "reference_mean": right,
            "ratio": left / right if right else (1.0 if left == 0 else math.inf),
            "nonincrease": left <= right,
        }
    return {
        "candidate": candidate, "reference": reference, "metrics": metrics,
        "work": work,
        "all_realized_work_nonincrease": all(row["nonincrease"] for row in work.values()),
    }


def _qualifies(comparison: Mapping[str, object], config: Mapping[str, object]) -> dict[str, bool]:
    rule = config["decision"]
    metrics = comparison["metrics"]
    checks = {
        "primary_gain": metrics["q90_weighted"]["relative_gain"]
        >= float(rule["minimum_primary_gain"]),
        "mean_age_nonincrease": metrics["mean_age"]["relative_gain"] >= 0.0,
        "full_mse_nonincrease": metrics["full_mse"]["relative_gain"] >= 0.0,
        "positive_seeds": metrics["q90_weighted"]["positive_seeds"]
        >= int(rule["minimum_positive_seeds_of_8"]),
        "positive_bootstrap_lower": metrics["q90_weighted"]["seed_bootstrap_95"][0] > 0.0,
        "positive_time_blocks": metrics["q90_weighted"]["positive_time_blocks"]
        >= int(rule["minimum_positive_blocks_of_21"]),
    }
    return {**checks, "passes": all(checks.values())}


def _validate_rows(rows: Sequence[Mapping[str, object]],
                   config: Mapping[str, object]) -> None:
    seeds = set(validate_transport_seeds(config["matrix"]["transport_seeds"]))
    arms = set(CONTROL_IDS + TEACHER_MODES)
    keys = [(row.get("arm_id"), row.get("transport_seed")) for row in rows]
    expected = {(arm, seed) for arm in arms for seed in seeds}
    if len(keys) != len(expected) or len(set(keys)) != len(keys) or set(keys) != expected:
        raise ValueError("Intel dynamic-teacher row roster is invalid")
    for row in rows:
        mode = str(row["arm_id"])
        teacher = mode in TEACHER_MODES
        budget = row.get("expected_budget")
        if (row.get("privileged") is not teacher
                or row.get("admission_eligible") is not (not teacher)):
            raise ValueError("Intel dynamic-teacher row eligibility is invalid")
        if not teacher:
            if budget is not None:
                raise ValueError("Intel dynamic-teacher control has a budget claim")
            continue
        if not isinstance(budget, Mapping):
            raise ValueError("Intel dynamic-teacher budget evidence is missing")
        work = budget.get("expected_path_work")
        envelope = budget.get("envelope_expected_path_work")
        reports = (budget.get("requested_network_reports"), budget.get("envelope_network_reports"))
        prediction = budget.get("prediction_replay_max_abs_error")
        prediction_ok = prediction is None if mode == TEACHER_MODES[0] else (
            type(prediction) in (int, float) and math.isfinite(prediction)
            and 0.0 <= prediction <= 1.0e-9)
        if any((
            any(type(value) is not int or value < 0 for value in reports),
            reports[0] != reports[1],
            any(type(value) not in (int, float) or not math.isfinite(value) or value < 0.0
                for value in (work, envelope)),
            type(work) in (int, float) and type(envelope) in (int, float)
            and work > envelope + 1.0e-7,
            budget.get("every_step_count_and_work_within_envelope") is not True,
            budget.get("exact_batch_replay_verified") is not True,
            any(not isinstance(budget.get(key), str) or len(budget[key]) != 64 for key in
                ("stepwise_delivery_sha256", "stepwise_transport_sha256")),
            not prediction_ok,
        )):
            raise ValueError("Intel dynamic-teacher budget or replay evidence is invalid")


def _evaluate(rows: Sequence[Mapping[str, object]], config: Mapping[str, object]) -> dict[str, object]:
    _validate_rows(rows, config)
    arms = CONTROL_IDS + TEACHER_MODES
    summaries = [_arm(rows, arm) for arm in arms]
    reference = str(config["decision"]["teacher_reference"])
    periodic = str(config["decision"]["age_safety_reference"])
    vs_h12 = {mode: _comparison(rows, mode, reference, config) for mode in TEACHER_MODES}
    vs_periodic = {mode: _comparison(rows, mode, periodic, config) for mode in TEACHER_MODES}
    receipt = _comparison(
        rows, str(config["decision"]["receipt_information_comparison"]["candidate"]),
        str(config["decision"]["receipt_information_comparison"]["reference"]), config,
    )
    qualifications = {mode: _qualifies(vs_h12[mode], config) for mode in TEACHER_MODES}
    receipt_qualification = _qualifies(receipt, config)
    exact_opportunity = any(
        qualifications[mode]["passes"] for mode in TEACHER_MODES
        if mode.startswith("exact_receipt")
    )
    if exact_opportunity and receipt_qualification["passes"]:
        decision = "INTEL_EXACT_RECEIVER_STATE_CEILING_SUPPORTS_PAID_FEEDBACK_PILOT"
    elif exact_opportunity:
        decision = "INTEL_GLOBAL_TEACHER_OPPORTUNITY_WITHOUT_ISOLATED_RECEIPT_VALUE"
    else:
        decision = "INTEL_DYNAMIC_RECEIVER_STATE_TEACHER_NOT_SUPPORTED"
    return {
        "decision": decision,
        "arm_summaries": summaries,
        "teacher_vs_h12_full": vs_h12,
        "teacher_vs_periodic_full": vs_periodic,
        "receipt_information_comparison": receipt,
        "teacher_qualifications": qualifications,
        "receipt_information_qualification": receipt_qualification,
        "exact_receiver_state_opportunity_supported": exact_opportunity,
        "paid_feedback_pilot_supported": decision.endswith("SUPPORTS_PAID_FEEDBACK_PILOT"),
    }


def run_dynamic_receiver_teacher_experiment(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> dict[str, object]:
    """Run the frozen five-minute privileged receiver-state diagnostic."""

    config = _validate_config(dict(experiment_config))
    source = base_config["source"]
    minutes = int(config["inputs"]["horizon_minutes"])
    expected = tuple(base_config["task"]["expected_node_roster"])
    tensor = build_wall_clock_node_tensor(
        readings, channels=(base_config["task"]["channel"],), bin_minutes=minutes,
        plausibility_bounds={base_config["task"]["channel"]:
                             tuple(base_config["task"]["plausible_range"])},
        node_ids=tuple(map(int, expected)), start=source["model_fit"][0],
        end=source["mechanism_select"][1],
    )
    values3, mask3, timestamps, names, channels, clock = tensor
    if set(names) != set(expected) or tuple(channels) != (base_config["task"]["channel"],):
        raise ValueError("Intel dynamic-teacher tensor identity changed")
    order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
    values, observed = values3[:, order, 0], mask3[:, order, 0].astype(bool)
    ranges = {key: _indices(timestamps, source[key])
              for key in ("model_fit", "trigger_fit", "mechanism_select")}
    if timestamps[ranges["mechanism_select"][-1]] >= pd.Timestamp(source["consumed_audit"][0]):
        raise AssertionError("Intel dynamic-teacher experiment crossed consumed audit")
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
    expected_hashes = config["inputs"]["expected_control_action_sha256"]
    for logical_id, trace in controls.items():
        source_id = CONTROL_SOURCE_IDS[logical_id]
        if trace.action_sha256 != expected_hashes[source_id]:
            raise AssertionError(f"retained Intel control changed: {source_id}")
    transport = _transport(base_config["transport"])
    probabilities = expected_delivery_probabilities(
        tree, expected, max_retries=transport.max_retries,
    )
    weights = expected_transport_work_weights(
        tree, expected, max_retries=transport.max_retries,
        data_frame_bytes=transport.payload_bytes + transport.frame_overhead_bytes,
        ack_bytes=transport.ack_bytes,
    )
    h12 = controls[CONTROL_IDS[1]]
    namespace = f"intel_event_load_feedback_v1__{minutes}min"
    rows = []
    teacher_design = []
    for seed in validate_transport_seeds(config["matrix"]["transport_seeds"]):
        for logical_id, trace in controls.items():
            linked = _control_run(
                trace=trace, logical_id=logical_id, values=values, observed=observed,
                model=model, calibration=calibration, tree=tree,
                availability=availability, transport=transport, seed=seed,
                namespace=namespace, block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            rows.append(_row(
                arm_id=logical_id, seed=seed, trace=trace, linked=linked,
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
                transport=transport, block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            budget = {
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
            teacher_design.append({"mode": mode, "transport_seed": seed, **budget})
            rows.append(_row(
                arm_id=mode, seed=seed, trace=result.source_trace,
                linked=result.linked, values=values, observed=observed, model=model,
                tolerance=tolerance, privileged=True, expected_budget=budget,
            ))
    if len(rows) != int(config["matrix"]["aggregate_iid_rows"]):
        raise AssertionError("Intel dynamic-teacher row count changed")
    evaluation = _evaluate(rows, config)
    return {
        "schema": "autorole.intel_dynamic_receiver_teacher_result.v1",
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
        "control_action_sha256": {
            logical_id: trace.action_sha256 for logical_id, trace in controls.items()
        },
        "teacher_design": teacher_design,
        "rows": rows,
        "evaluation": evaluation,
    }


__all__ = ["DEFAULT_CONFIG", "canonical_config_sha256",
           "load_dynamic_teacher_config", "load_dynamic_teacher_config_bytes",
           "run_dynamic_receiver_teacher_experiment"]
