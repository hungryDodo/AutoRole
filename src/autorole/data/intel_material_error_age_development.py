"""Consumed Intel material-error-age diagnostic on frozen action traces."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from autorole.data.intel_directed_link import parse_selected_prr_matrix
from autorole.data.intel_event_attribution import build_action_trace
from autorole.data.intel_event_expected_value_frontier import (
    _action_traces,
    _mechanism as parent_mechanism,
    _run_one,
)
from autorole.data.intel_event_link_config import EXPECTED_NODE_ROSTER, RANGE_KEYS
from autorole.data.intel_event_link_frontier import _indices
from autorole.data.intel_event_link_mechanisms import LinkMechanism, choose_etx_tree
from autorole.data.intel_event_load_feedback_frontier import _fit
from autorole.data.intel_event_rate_control import validation_logical_transmit_hotspot
from autorole.data.intel_material_error_age import (
    fit_material_tolerances,
    material_error_age_metrics,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_material_error_age_diagnostic.yaml")
MECHANISMS = (
    "periodic_k4__diagonal",
    "age_available_k4__diagonal",
    "event_r20_base__diagonal",
    "event_r20_attempt_h4_work_negative__diagonal",
    "event_r20_joint_expected_value__diagonal",
)
MATCHED_REFERENCES = (
    "periodic_k4__diagonal",
    "event_r20_attempt_h4_work_negative__diagonal",
)
CANDIDATE = "event_r20_joint_expected_value__diagonal"
PRIMARY_WORK_AXES = (
    "requested_network_reports", "logical_payload_bytes", "data_frame_bytes",
    "ack_frame_bytes", "tx_bytes", "rx_bytes", "hop_attempts", "retries",
    "listener_opportunity_units", "maximum_node_tx_bytes", "maximum_node_rx_bytes",
)


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_material_error_age_diagnostic",
        value.get("schema_version") != 1,
        value.get("id") != "intel_material_error_age_diagnostic_v1",
        value.get("output_json")
        != "outputs/p1r_intel/intel_material_error_age_diagnostic_v1.json",
    )):
        raise ValueError("Intel material-error-age identity changed")
    parent = value.get("parent", {})
    metric = value.get("metric", {})
    matrix = value.get("matrix", {})
    decision = value.get("decision", {})
    limits = value.get("limits", {})
    if not all(isinstance(row, dict) for row in (parent, metric, matrix, decision, limits)):
        raise ValueError("Intel material-error-age sections changed")
    expected_parent = {
        "evidence_id": "autorole-p1r-intel-event-expected-value-frontier-v1-20260904",
        "config": "configs/tasks/intel_event_expected_value_frontier.yaml",
        "config_file_sha256": "bd898cfa9db94ac7bff219a7e67b017bb66d7e9d1e26fdaecc3af84e108da381",
        "config_canonical_sha256": "e7a193cda41a9c47108ce08b736bd5a313cc20d76815511a0f628a9339b1d624",
        "raw_result": "outputs/p1r_intel/intel_event_expected_value_frontier_v1.json",
        "raw_sha256": "fd7b2aa2c2d68bde1dbd3c5bc287e34894ccbe4ea1273e845c04f6513bc37d6d",
    }
    if parent != expected_parent:
        raise ValueError("Intel material-error-age parent changed")
    if (
        metric.get("fit_statistic") != "absolute_native_one_step_change"
        or metric.get("fit_interval") != "parent_model_fit_only"
        or tuple(map(float, metric.get("tolerance_quantiles", ()))) != (0.75, 0.9, 0.95)
        or float(metric.get("primary_tolerance_quantile", -1)) != 0.9
        or metric.get("gap_rule")
        != "missing_target_resets_consecutive_material_error_age"
        or metric.get("primary_cost") != "mean_age_weighted_excess_c_steps"
        or int(metric.get("paired_block_hours", -1)) != 4
        or int(metric.get("bootstrap_replicates", -1)) != 4000
        or tuple(matrix.get("mechanisms", ())) != MECHANISMS
        or tuple(matrix.get("matched_reference_candidates", ())) != MATCHED_REFERENCES
        or matrix.get("candidate") != CANDIDATE
        or matrix.get("unpriced_global_age_diagnostic") != "age_available_k4__diagonal"
        or tuple(map(int, matrix.get("horizons_minutes", ()))) != (5, 15)
        or int(matrix.get("expected_rows", -1)) != 160
        or float(decision.get("minimum_primary_relative_gain", -1)) != 0.15
        or int(decision.get("minimum_positive_primary_seeds_of_8", -1)) != 6
        or decision.get("system_work_is_reported_not_an_admission_gate") is not True
        or limits.get("consumed_intel_task_and_transport_outcomes_only") is not True
        or limits.get("no_new_policy_fit_action_reselection_or_outcome_seed") is not True
        or int(limits.get("numerical_threads", -1)) != 1
    ):
        raise ValueError("Intel material-error-age metric or matrix changed")
    return value


def load_intel_material_error_age_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel material-error-age config bytes must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel material-error-age config must be UTF-8") from exc
    return _validate_config(value)


def load_intel_material_error_age_config(
    path: str | Path = DEFAULT_CONFIG,
) -> dict[str, object]:
    return load_intel_material_error_age_config_bytes(Path(path).read_bytes())


def _diagnostic_mechanism(name: str) -> LinkMechanism:
    if name != "age_available_k4__diagonal":
        return parent_mechanism(name)
    return LinkMechanism(
        name, "age_available_k4", "diagonal", "received", 1,
        False, False, False, "privileged_current_availability_reference",
    )


def _network_axis(summary: Mapping[str, object], name: str) -> float:
    network = summary["network"]
    if name == "maximum_node_tx_bytes":
        return float(network["maximum_per_node"]["tx_bytes"])
    if name == "maximum_node_rx_bytes":
        return float(network["maximum_per_node"]["rx_bytes"])
    return float(network[name])


def _compact_material(metrics: Mapping[str, object], primary_id: str) -> dict[str, object]:
    output = {}
    for tolerance_id, raw in metrics["thresholds"].items():
        row = dict(raw)
        if tolerance_id != primary_id:
            row.pop("blocks")
            row.pop("per_node")
        output[str(tolerance_id)] = row
    return {
        "target_steps": metrics["target_steps"],
        "target_start": metrics["target_start"],
        "target_stop_exclusive": metrics["target_stop_exclusive"],
        "gap_rule": metrics["gap_rule"],
        "thresholds": output,
    }


def _compact_summary(summary: Mapping[str, object]) -> dict[str, object]:
    network = summary["network"]
    return {
        "full_mse": summary["full_mse"],
        "native_rmse": summary["native_rmse"],
        "full_denominator": summary["denominators"]["full"],
        "reports": summary["reports"],
        "sensing_ops": summary["sensing_ops"],
        "network": {
            **{name: _network_axis(summary, name) for name in PRIMARY_WORK_AXES},
            "deadline_failures": network["deadline_failures"],
            "deadline_failure_rate": network["deadline_failure_rate"],
            "maximum_source_deadline_failure_rate": network[
                "maximum_source_deadline_failure_rate"
            ],
            "p95_censored_latency_us": network["p95_censored_latency_us"],
            "transport_action_sha256": network["transport_action_sha256"],
        },
    }


def _mean_cost(
    rows: Sequence[Mapping[str, object]], mechanism: str, seeds: Sequence[int], threshold: str,
) -> float:
    by_key = {(int(row["transport_seed"]), row["mechanism"]): row for row in rows}
    selected = [by_key[(int(seed), mechanism)]["material"]["thresholds"][threshold] for seed in seeds]
    total = sum(float(row["mean_age_weighted_excess_c_steps"]) * int(row["observed_cells"]) for row in selected)
    count = sum(int(row["observed_cells"]) for row in selected)
    if count <= 0:
        raise ValueError("Intel material-error aggregate denominator is empty")
    return total / count


def _bootstrap_interval(
    pairs: Sequence[tuple[Mapping[str, object], Mapping[str, object]]],
    *,
    repeats: int,
    seed: int,
) -> list[float]:
    generator = np.random.default_rng(seed)
    gains = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        candidate_sum = reference_sum = 0.0
        for pair_index in generator.integers(0, len(pairs), size=len(pairs)):
            candidate, reference = pairs[int(pair_index)]
            left, right = candidate["blocks"], reference["blocks"]
            if len(left) != len(right) or not left:
                raise ValueError("Intel material-error paired blocks are not aligned")
            if any(
                (
                    candidate_block["start_offset"],
                    candidate_block["stop_offset"],
                    candidate_block["observed"],
                )
                != (
                    reference_block["start_offset"],
                    reference_block["stop_offset"],
                    reference_block["observed"],
                )
                for candidate_block, reference_block in zip(left, right)
            ):
                raise ValueError("Intel material-error paired block identities changed")
            for block_index in generator.integers(0, len(left), size=len(left)):
                candidate_sum += float(left[int(block_index)]["weighted_excess_sum_c_steps"])
                reference_sum += float(right[int(block_index)]["weighted_excess_sum_c_steps"])
        if reference_sum <= 0:
            raise ValueError("Intel material-error bootstrap reference is empty")
        gains[repeat] = 1.0 - candidate_sum / reference_sum
    return list(map(float, np.quantile(gains, (0.025, 0.975))))


def _aggregate(
    rows: Sequence[Mapping[str, object]], candidate: str, reference: str,
    seeds: Sequence[int], primary_id: str, config: Mapping[str, object],
) -> dict[str, object]:
    by_key = {(int(row["transport_seed"]), str(row["mechanism"])): row for row in rows}
    if len(by_key) != len(rows) or any(
        (int(seed), mechanism) not in by_key
        for seed in seeds for mechanism in (candidate, reference)
    ):
        raise ValueError("Intel material-error comparison roster is incomplete or duplicated")
    pairs = [(by_key[(int(seed), candidate)], by_key[(int(seed), reference)]) for seed in seeds]
    threshold_ids = tuple(pairs[0][0]["material"]["thresholds"])
    if not threshold_ids or any(
        tuple(row["material"]["thresholds"]) != threshold_ids
        for pair in pairs for row in pair
    ):
        raise ValueError("Intel material-error tolerance roster changed across paired rows")
    curve = {}
    for tolerance_id in threshold_ids:
        paired = [
            (left["material"]["thresholds"][tolerance_id], right["material"]["thresholds"][tolerance_id])
            for left, right in pairs
        ]
        if any(
            int(left["observed_cells"]) != int(right["observed_cells"])
            or float(left["tolerance_c"]) != float(right["tolerance_c"])
            for left, right in paired
        ):
            raise ValueError("Intel material-error paired tolerance or denominator changed")
        candidate_cost = sum(float(row[0]["mean_age_weighted_excess_c_steps"]) * int(row[0]["observed_cells"]) for row in paired)
        reference_cost = sum(float(row[1]["mean_age_weighted_excess_c_steps"]) * int(row[1]["observed_cells"]) for row in paired)
        candidate_age = sum(float(row[0]["mean_material_age_all_observed_steps"]) * int(row[0]["observed_cells"]) for row in paired)
        reference_age = sum(float(row[1]["mean_material_age_all_observed_steps"]) * int(row[1]["observed_cells"]) for row in paired)
        denominator = sum(int(row[0]["observed_cells"]) for row in paired)
        if reference_cost <= 0 or reference_age <= 0 or denominator <= 0:
            raise ValueError("Intel material-error comparison denominator is empty")
        seed_gains = [
            1.0 - float(left["mean_age_weighted_excess_c_steps"]) / float(right["mean_age_weighted_excess_c_steps"])
            for left, right in paired
        ]
        curve[tolerance_id] = {
            "tolerance_c": paired[0][0]["tolerance_c"],
            "observed_cells_across_seeds": denominator,
            "candidate_mean_age_weighted_excess_c_steps": candidate_cost / denominator,
            "reference_mean_age_weighted_excess_c_steps": reference_cost / denominator,
            "relative_age_weighted_excess_gain": 1.0 - candidate_cost / reference_cost,
            "candidate_mean_material_age_all_observed_steps": candidate_age / denominator,
            "reference_mean_material_age_all_observed_steps": reference_age / denominator,
            "relative_mean_material_age_gain": 1.0 - candidate_age / reference_age,
            "seed_relative_age_weighted_excess_gains": seed_gains,
            "positive_seed_gains": int(np.sum(np.asarray(seed_gains) > 0.0)),
        }
    primary_pairs = [
        (left["material"]["thresholds"][primary_id], right["material"]["thresholds"][primary_id])
        for left, right in pairs
    ]
    work = {}
    for axis in PRIMARY_WORK_AXES:
        left = float(np.mean([row[0]["task_network"]["network"][axis] for row in pairs]))
        right = float(np.mean([row[1]["task_network"]["network"][axis] for row in pairs]))
        work[axis] = {
            "candidate_mean": left,
            "reference_mean": right,
            "ratio": left / right if right else (1.0 if left == 0 else math.inf),
            "nonincrease": left <= right,
        }
    primary = curve[primary_id]
    return {
        "candidate": candidate,
        "reference": reference,
        "transport_seeds": list(map(int, seeds)),
        "threshold_curve": curve,
        "primary_tolerance": primary_id,
        "primary_bootstrap_95": _bootstrap_interval(
            primary_pairs,
            repeats=int(config["metric"]["bootstrap_replicates"]),
            seed=int(config["metric"]["bootstrap_seed"]),
        ),
        "candidate_mean_full_mse": float(np.mean([row[0]["task_network"]["full_mse"] for row in pairs])),
        "reference_mean_full_mse": float(np.mean([row[1]["task_network"]["full_mse"] for row in pairs])),
        "mean_work": work,
        "all_mean_work_axes_nonincrease": all(row["nonincrease"] for row in work.values()),
        "same_sensing_and_full_denominator": all(
            left["task_network"]["sensing_ops"] == right["task_network"]["sensing_ops"]
            and left["task_network"]["full_denominator"] == right["task_network"]["full_denominator"]
            for left, right in pairs
        ),
        "primary": primary,
    }


def _horizon(
    values: np.ndarray, observed: np.ndarray, ranges: Mapping[str, np.ndarray], matrix,
    base_config: Mapping[str, object], parent_config: Mapping[str, object],
    parent_horizon: Mapping[str, object], config: Mapping[str, object], *, minutes: int,
) -> dict[str, object]:
    model, normalized, calibration, static, diagonal_static, availability = _fit(
        values, observed, ranges, base_config
    )
    tolerances = fit_material_tolerances(
        values, observed, ranges["model_fit"], config["metric"]["tolerance_quantiles"]
    )
    primary_id = f"fit_q{int(round(float(config['metric']['primary_tolerance_quantile']) * 100)):02d}"
    tree = choose_etx_tree(
        matrix, min_prr=float(base_config["routing"]["minimum_directed_prr"]), max_hops=4
    )
    validation_event = build_action_trace(
        normalized, observed, ranges["mechanism_select"], model, calibration,
        static, "event_r20", budget_count=4,
    )
    hotspot = validation_logical_transmit_hotspot(
        validation_event, tree, EXPECTED_NODE_ROSTER
    )
    phase_rows = {}
    for phase, seeds in (
        ("mechanism_select", parent_config["transport_outcomes"]["design_seeds"]),
        ("consumed_audit", parent_config["transport_outcomes"]["sealed_confirmation_seeds"]),
    ):
        traces, _ = _action_traces(
            normalized, observed, ranges[phase], model, calibration, static,
            diagonal_static, tree, hotspot, parent_config,
        )
        traces["age_available_k4__diagonal"] = build_action_trace(
            normalized, observed, ranges[phase], model, calibration, static,
            "age_available_k4", budget_count=4,
        )
        parent_actions = parent_horizon["action_design"][phase]["actions"]
        for name in MECHANISMS:
            if name != "age_available_k4__diagonal" and traces[name].action_sha256 != parent_actions[name]["action_sha256"]:
                raise RuntimeError("Intel material-error action trace differs from retained parent")
        rows = []
        block_steps = max(8, int(round(int(config["metric"]["paired_block_hours"]) * 60 / minutes)))
        namespace = f"intel_event_load_feedback_v1__{minutes}min"
        for seed in seeds:
            for name in MECHANISMS:
                run = _run_one(
                    traces[name], _diagnostic_mechanism(name), tree, values, observed,
                    model, calibration, availability, base_config["transport"], int(seed),
                    namespace, block_steps,
                )
                material = material_error_age_metrics(
                    run.decoded, values, observed, model, tolerances, block_steps=block_steps
                )
                rows.append({
                    "phase": phase,
                    "transport_seed": int(seed),
                    "mechanism": name,
                    "action_sha256": traces[name].action_sha256,
                    "task_network": _compact_summary(run.summary),
                    "material": _compact_material(material, primary_id),
                })
        phase_rows[phase] = rows
    design_seeds = parent_config["transport_outcomes"]["design_seeds"]
    reference_scores = {
        name: _mean_cost(phase_rows["mechanism_select"], name, design_seeds, primary_id)
        for name in MATCHED_REFERENCES
    }
    selected_reference = min(reference_scores, key=lambda name: (reference_scores[name], name))
    audit_seeds = parent_config["transport_outcomes"]["sealed_confirmation_seeds"]
    comparisons = {
        name: _aggregate(
            phase_rows["consumed_audit"], name, selected_reference,
            audit_seeds, primary_id, config,
        )
        for name in MECHANISMS if name != selected_reference
    }
    primary = comparisons[CANDIDATE]
    curve = primary["threshold_curve"]
    primary_row = primary["primary"]
    decision = config["decision"]
    checks = {
        "primary_weighted_gain": primary_row["relative_age_weighted_excess_gain"]
        >= float(decision["minimum_primary_relative_gain"]),
        "primary_mean_age_gain": primary_row["relative_mean_material_age_gain"]
        >= float(decision["minimum_mean_age_relative_gain"]),
        "positive_primary_seed_count": primary_row["positive_seed_gains"]
        >= int(decision["minimum_positive_primary_seeds_of_8"]),
        "positive_primary_bootstrap_lower": primary["primary_bootstrap_95"][0] > 0.0,
        "positive_weighted_gain_at_every_tolerance": all(
            row["relative_age_weighted_excess_gain"] > 0.0 for row in curve.values()
        ),
        "same_sensing_and_full_denominator": primary["same_sensing_and_full_denominator"],
    }
    return {
        "bin_minutes": minutes,
        "tolerances": [
            {"id": row.id, "quantile": row.quantile, "value_c": row.value_c, "fit_pairs": row.fit_pairs}
            for row in tolerances
        ],
        "selected_reference": selected_reference,
        "reference_design_primary_costs": reference_scores,
        "design_rows": phase_rows["mechanism_select"],
        "audit_rows": phase_rows["consumed_audit"],
        "audit_comparisons": comparisons,
        "checks": checks,
        "supports_material_error_objective": all(checks.values()),
    }


def run_intel_material_error_age_diagnostic(
    readings: pd.DataFrame, coordinates: pd.DataFrame, connectivity: pd.DataFrame,
    base_config: Mapping[str, object], parent_config: Mapping[str, object],
    parent_result: Mapping[str, object], config: Mapping[str, object],
) -> dict[str, object]:
    if (
        parent_result.get("decision")
        != "INTEL_EVENT_EXPECTED_VALUE_PATH_PRICE_SUPPORTED_CONSUMED_TRANSPORT_SENSITIVITY"
        or parent_result.get("provenance", {}).get("config_canonical_sha256")
        != config["parent"]["config_canonical_sha256"]
    ):
        raise ValueError("Intel material-error retained parent identity changed")
    expected = tuple(base_config["task"]["expected_node_roster"])
    matrix = parse_selected_prr_matrix(connectivity, expected)
    parent_horizons = {int(row["bin_minutes"]): row for row in parent_result["horizons"]}
    horizons = []
    for minutes in config["matrix"]["horizons_minutes"]:
        tensor = build_wall_clock_node_tensor(
            readings, channels=(base_config["task"]["channel"],), bin_minutes=int(minutes),
            plausibility_bounds={base_config["task"]["channel"]: tuple(base_config["task"]["plausible_range"])},
            node_ids=tuple(map(int, expected)), start=base_config["source"]["model_fit"][0],
            end=base_config["source"]["consumed_audit"][1],
        )
        values, mask, timestamps, names, channels, metadata = tensor
        if set(names) != set(expected) or tuple(channels) != (base_config["task"]["channel"],):
            raise ValueError("Intel material-error node or channel roster changed")
        order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
        ranges = {key: _indices(timestamps, base_config["source"][key]) for key in RANGE_KEYS}
        row = _horizon(
            values[:, order, 0], mask[:, order, 0].astype(bool), ranges, matrix,
            base_config, parent_config, parent_horizons[int(minutes)], config,
            minutes=int(minutes),
        )
        horizons.append({**row, "clock_metadata": metadata})
    rows = sum(len(row["design_rows"]) + len(row["audit_rows"]) for row in horizons)
    if rows != int(config["matrix"]["expected_rows"]):
        raise AssertionError("Intel material-error matrix row count changed")
    supported = [row["bin_minutes"] for row in horizons if row["supports_material_error_objective"]]
    return {
        "schema": "autorole.intel_material_error_age_diagnostic_result.v1",
        "decision": (
            "INTEL_MATERIAL_ERROR_AGE_SUPPORTED_CONSUMED"
            if supported else "INTEL_MATERIAL_ERROR_AGE_NOT_SUPPORTED_CONSUMED"
        ),
        "supported_horizons_minutes": supported,
        "matrix_rows": rows,
        "horizons": horizons,
        "boundaries": {
            "task_and_transport_outcomes_were_already_consumed": True,
            "actions_and_outcome_seeds_are_replayed_without_reselection": True,
            "tolerances_use_parent_model_fit_native_changes_only": True,
            "continuous_material_error_age_is_not_discrete_state_aoii": True,
            "global_availability_age_is_unpriced_and_diagnostic_only": True,
            "system_work_is_reported_but_not_an_admission_gate": True,
            "no_fresh_native_radio_role_energy_firmware_hardware_deployment_or_ui_claim": True,
        },
    }


__all__ = [
    "CANDIDATE", "DEFAULT_CONFIG", "MATCHED_REFERENCES", "MECHANISMS",
    "canonical_config_sha256", "load_intel_material_error_age_config",
    "load_intel_material_error_age_config_bytes",
    "run_intel_material_error_age_diagnostic",
]
