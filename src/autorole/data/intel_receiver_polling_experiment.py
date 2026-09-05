"""Bounded five-minute Intel receiver-driven polling experiment."""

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
from autorole.data.intel_dynamic_receiver_teacher_experiment import (
    CONTROL_IDS,
    CONTROL_SOURCE_IDS,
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
from autorole.data.intel_receiver_polling import POLLING_MODES, run_receiver_polling
from autorole.data.intel_selector_decoder_attribution import (
    FOUR_HOUR_BLOCK_STEPS,
    validate_transport_seeds,
)
from autorole.data.intel_wall_clock import build_wall_clock_node_tensor


DEFAULT_CONFIG = Path("configs/tasks/intel_receiver_polling_v1.yaml")
EXPECTED_CONFIG_SHA256 = "186f8de7056c9e43ae2fdae2d3c9867f95ffa45600227905485481dee703ba89"


def _canonical(value: object) -> object:
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"non-canonical receiver-polling value: {type(value).__name__}")


def canonical_config_sha256(value: Mapping[str, object]) -> str:
    raw = json.dumps(
        _canonical(value), sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def _arm_specs(config: Mapping[str, object]) -> tuple[dict[str, object], ...]:
    rows = tuple(config["matrix"]["polling_arms"])
    normalized = tuple({
        "id": str(row["id"]),
        "mode": str(row["mode"]),
        "budget_count": int(row["budget_count"]),
        "lease_steps": int(row["lease_steps"]),
    } for row in rows)
    if (
        len(normalized) != 8
        or len({row["id"] for row in normalized}) != len(normalized)
        or any(row["mode"] not in POLLING_MODES for row in normalized)
        or any(row["budget_count"] not in (3, 4) for row in normalized)
        or any(row["lease_steps"] not in (1, 2, 4) for row in normalized)
    ):
        raise ValueError("Intel receiver-polling arm matrix changed")
    return normalized


def _validate_config(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any((
        value.get("schema") != "autorole.intel_receiver_polling",
        value.get("schema_version") != 1,
        value.get("id") != "intel_receiver_polling_v1",
        value.get("output_json") != "outputs/p1r_intel/intel_receiver_polling_v1.json",
    )):
        raise ValueError("Intel receiver-polling identity changed")
    inputs, matrix = value.get("inputs"), value.get("matrix")
    polling, metric = value.get("polling"), value.get("metric")
    decision, boundaries = value.get("decision"), value.get("boundaries")
    if not all(isinstance(row, dict) for row in (
        inputs, matrix, polling, metric, decision, boundaries,
    )):
        raise ValueError("Intel receiver-polling sections changed")
    specs = _arm_specs(value)
    seeds = validate_transport_seeds(tuple(matrix.get("transport_seeds", ())))
    hashes = inputs.get("expected_control_action_sha256")
    expected_ids = {row["id"] for row in specs}
    if not isinstance(hashes, dict) or any((
        inputs.get("source_config")
        != "configs/tasks/intel_event_load_feedback_frontier.yaml",
        inputs.get("trace_recipe_config")
        != "configs/tasks/intel_event_expected_value_frontier.yaml",
        int(inputs.get("horizon_minutes", -1)) != 5,
        tuple(inputs.get("fit_intervals", ())) != ("model_fit", "trigger_fit"),
        inputs.get("scored_interval") != "mechanism_select",
        tuple(inputs.get("forbidden_intervals", ())) != ("consumed_audit",),
        set(hashes) != set(CONTROL_SOURCE_IDS.values()),
        any(not isinstance(digest, str) or len(digest) != 64
            for digest in hashes.values()),
        tuple(matrix.get("controls", ())) != CONTROL_IDS,
        int(matrix.get("aggregate_iid_rows", -1))
        != len(seeds) * (len(CONTROL_IDS) + len(specs)),
        matrix.get("decoder") != "full_received",
        polling.get("schedule_cut")
        != "before_current_remote_sensing_and_availability",
        polling.get("current_remote_values_visible") is not False,
        polling.get("current_remote_availability_visible") is not False,
        polling.get("root_current_value_visible_before_remote_schedule") is not False,
        polling.get("dynamic_grant_transported_and_charged") is not False,
        polling.get("admission_eligible") is not False,
        metric.get("primary") != "fit_q90_mean_age_weighted_excess_c_steps",
        float(metric.get("fit_tolerance_quantile", -1)) != .90,
        int(metric.get("bootstrap_replicates", -1)) != 4000,
        decision.get("candidate") not in expected_ids,
        decision.get("matched_sensing_reference") not in expected_ids,
        decision.get("incumbent_task_reference") != CONTROL_IDS[1],
        float(decision.get("minimum_primary_gain_vs_matched_sensing", -1)) != .15,
        float(decision.get("minimum_primary_gain_vs_incumbent", -1)) != .15,
        float(decision.get("maximum_mse_increase_vs_incumbent", -1)) != .05,
        float(decision.get("maximum_sensing_ratio_vs_incumbent", -1)) != .30,
        int(decision.get("minimum_positive_seeds_of_8", -1)) != 6,
        int(decision.get("minimum_positive_blocks_of_21", -1)) != 14,
        boundaries.get("mechanism_select_is_already_consumed_design_data") is not True,
        boundaries.get("no_consumed_audit_or_indoor_lab2_values") is not True,
        boundaries.get("downstream_grant_missing_and_therefore_all_polling_arms_are_privileged")
        is not True,
        int(boundaries.get("numerical_threads", -1)) != 1,
        canonical_config_sha256(value) != EXPECTED_CONFIG_SHA256,
    )):
        raise ValueError("Intel receiver-polling boundary changed")
    return value


def load_receiver_polling_config_bytes(raw: bytes) -> dict[str, object]:
    if not isinstance(raw, bytes):
        raise TypeError("Intel receiver-polling config must be bytes")
    try:
        value = _canonical(yaml.safe_load(raw.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise ValueError("Intel receiver-polling config must be UTF-8") from exc
    return _validate_config(value)


def load_receiver_polling_config(path: str | Path = DEFAULT_CONFIG) -> dict[str, object]:
    return load_receiver_polling_config_bytes(Path(path).read_bytes())


def _polling_metadata(result) -> dict[str, object]:
    return {
        "mode": result.mode,
        "budget_count": result.budget_count,
        "lease_steps": result.lease_steps,
        "schedule_sha256": result.schedule_sha256,
        "stepwise_transport_sha256": result.stepwise_transport_sha256,
        "schedule_before_sense": result.schedule_before_sense,
        "current_remote_availability_visible": result.current_remote_availability_visible,
        "grant_charged": result.grant_charged,
        "scheduled_sensing_attempts": result.scheduled_sensing_attempts,
        "remote_sensing_attempts": result.remote_sensing_attempts,
        "missing_sensing_attempts": result.missing_sensing_attempts,
        "role_updates": result.role_updates,
        "role_transitions": result.role_transitions,
        "mean_reporter_dwell_steps": result.mean_reporter_dwell_steps,
        "scheduled_expected_path_work": result.scheduled_expected_path_work,
        "issued_expected_path_work": result.issued_expected_path_work,
        "prediction_replay_max_abs_error": result.prediction_replay_max_abs_error,
    }


def _resource_summary(rows: Sequence[Mapping[str, object]], arm: str) -> dict[str, float]:
    selected = [row for row in rows if row["arm_id"] == arm]
    if len(selected) != 8:
        raise ValueError("Intel receiver-polling arm is incomplete")
    fields = ("sensing_attempts", "role_updates", "role_transitions")
    return {field: float(np.mean([row[field] for row in selected])) for field in fields}


def _qualifies(comparison: Mapping[str, object], decision: Mapping[str, object],
               *, matched: bool) -> dict[str, bool]:
    metrics = comparison["metrics"]
    threshold = float(decision[
        "minimum_primary_gain_vs_matched_sensing"
        if matched else "minimum_primary_gain_vs_incumbent"
    ])
    checks = {
        "primary_gain": metrics["q90_weighted"]["relative_gain"] >= threshold,
        "age_nonincrease": metrics["mean_age"]["relative_gain"] >= 0.0,
        "mse_guard": (
            metrics["full_mse"]["relative_gain"] >= 0.0
            if matched else metrics["full_mse"]["relative_gain"]
            >= -float(decision["maximum_mse_increase_vs_incumbent"])
        ),
        "positive_seeds": metrics["q90_weighted"]["positive_seeds"]
        >= int(decision["minimum_positive_seeds_of_8"]),
        "positive_bootstrap_lower": metrics["q90_weighted"]["seed_bootstrap_95"][0]
        > 0.0,
        "positive_blocks": metrics["q90_weighted"]["positive_time_blocks"]
        >= int(decision["minimum_positive_blocks_of_21"]),
    }
    return {**checks, "passes": all(checks.values())}


def _evaluate(rows: Sequence[Mapping[str, object]], config: Mapping[str, object]
              ) -> dict[str, object]:
    specs = _arm_specs(config)
    arms = CONTROL_IDS + tuple(row["id"] for row in specs)
    seeds = set(validate_transport_seeds(tuple(config["matrix"]["transport_seeds"])))
    keys = [(row["arm_id"], row["transport_seed"]) for row in rows]
    if len(keys) != len(set(keys)) or set(keys) != {(arm, seed) for arm in arms for seed in seeds}:
        raise ValueError("Intel receiver-polling result roster is invalid")
    for row in rows:
        is_polling = row["arm_id"] not in CONTROL_IDS
        if (row["privileged"] is not is_polling
            or row["admission_eligible"] is not (not is_polling)
            or (row["polling"] is None) is is_polling
            or (is_polling and (row["polling"]["grant_charged"] is not False
                                or row["polling"]["schedule_before_sense"] is not True))):
            raise ValueError("Intel receiver-polling eligibility changed")
    decision = config["decision"]
    candidate = str(decision["candidate"])
    matched = str(decision["matched_sensing_reference"])
    incumbent = str(decision["incumbent_task_reference"])
    vs_matched = _comparison(rows, candidate, matched, config)
    vs_incumbent = _comparison(rows, candidate, incumbent, config)
    matched_gate = _qualifies(vs_matched, decision, matched=True)
    incumbent_gate = _qualifies(vs_incumbent, decision, matched=False)
    sensing_ratio = (
        _resource_summary(rows, candidate)["sensing_attempts"]
        / _resource_summary(rows, incumbent)["sensing_attempts"]
    )
    sensing_gate = sensing_ratio <= float(decision["maximum_sensing_ratio_vs_incumbent"])
    passes = matched_gate["passes"] and incumbent_gate["passes"] and sensing_gate
    outcome = (
        "INTEL_RECEIVER_POLLING_CEILING_SUPPORTS_PAID_GRANT_PILOT"
        if passes else "INTEL_RECEIVER_POLLING_CEILING_NOT_SUPPORTED"
    )
    return {
        "decision": outcome,
        "candidate": candidate,
        "arm_summaries": [
            {**_arm(rows, arm), **_resource_summary(rows, arm)} for arm in arms
        ],
        "candidate_vs_matched_sensing": vs_matched,
        "candidate_vs_incumbent": vs_incumbent,
        "matched_sensing_qualification": matched_gate,
        "incumbent_qualification": incumbent_gate,
        "sensing_ratio_vs_incumbent": sensing_ratio,
        "sensing_gate": sensing_gate,
        "passes": passes,
        "all_polling_arms_remain_admission_ineligible": True,
    }


def run_receiver_polling_experiment(
    readings: pd.DataFrame,
    connectivity: pd.DataFrame,
    base_config: Mapping[str, object],
    recipe_config: Mapping[str, object],
    experiment_config: Mapping[str, object],
) -> dict[str, object]:
    """Run the frozen receiver-polling architecture matrix."""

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
        raise ValueError("Intel receiver-polling tensor identity changed")
    order = np.asarray([names.index(node) for node in expected], dtype=np.int64)
    values, observed = values3[:, order, 0], mask3[:, order, 0].astype(bool)
    ranges = {key: _indices(timestamps, source[key])
              for key in ("model_fit", "trigger_fit", "mechanism_select")}
    if timestamps[ranges["mechanism_select"][-1]] >= pd.Timestamp(source["consumed_audit"][0]):
        raise AssertionError("Intel receiver-polling crossed consumed audit")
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
    for logical_id, trace in controls.items():
        source_id = CONTROL_SOURCE_IDS[logical_id]
        if trace.action_sha256 != config["inputs"]["expected_control_action_sha256"][source_id]:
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
    namespace = f"intel_event_load_feedback_v1__{minutes}min"
    rows = []
    designs = []
    for seed in validate_transport_seeds(tuple(config["matrix"]["transport_seeds"])):
        for logical_id, trace in controls.items():
            linked = _control_run(
                trace=trace, logical_id=logical_id, values=values, observed=observed,
                model=model, calibration=calibration, tree=tree,
                availability=availability, transport=transport, seed=seed,
                namespace=namespace, block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            row = _row(
                arm_id=logical_id, seed=seed, trace=trace, linked=linked,
                values=values, observed=observed, model=model, tolerance=tolerance,
                privileged=False, expected_budget=None,
            )
            rows.append({**row, "polling": None, "sensing_attempts": trace.sensing_ops,
                         "role_updates": 0, "role_transitions": 0})
        for spec in _arm_specs(config):
            result = run_receiver_polling(
                raw_values=values, observed=observed, model=model,
                calibration=calibration, indices=ranges["mechanism_select"],
                tree=tree, node_ids=expected, fit_availability=availability,
                delivery_probabilities=probabilities, expected_work_weights=weights,
                mode=spec["mode"], budget_count=spec["budget_count"],
                lease_steps=spec["lease_steps"], transport_seed=seed,
                outcome_namespace=namespace, transport=transport,
                block_steps=FOUR_HOUR_BLOCK_STEPS,
            )
            metadata = _polling_metadata(result)
            designs.append({"arm_id": spec["id"], "transport_seed": seed, **metadata})
            row = _row(
                arm_id=spec["id"], seed=seed, trace=result.source_trace,
                linked=result.linked, values=values, observed=observed, model=model,
                tolerance=tolerance, privileged=True, expected_budget=None,
            )
            rows.append({**row, "polling": metadata,
                         "sensing_attempts": result.scheduled_sensing_attempts,
                         "role_updates": result.role_updates,
                         "role_transitions": result.role_transitions})
    if len(rows) != int(config["matrix"]["aggregate_iid_rows"]):
        raise AssertionError("Intel receiver-polling row count changed")
    evaluation = _evaluate(rows, config)
    return {
        "schema": "autorole.intel_receiver_polling_result.v1",
        "decision": evaluation["decision"],
        "clock_metadata": clock,
        "boundaries": dict(config["boundaries"]),
        "model": {"alpha": model.alpha, "bias": model.bias,
                  "fit_pairs": model.fit_pairs},
        "tolerance": asdict(tolerance),
        "tree": {"root": tree.root,
                 "parent_edges": [list(row) for row in tree.parent_edges]},
        "transport": asdict(transport),
        "control_action_sha256": {
            logical_id: trace.action_sha256 for logical_id, trace in controls.items()
        },
        "polling_design": designs,
        "rows": rows,
        "evaluation": evaluation,
    }


__all__ = [
    "DEFAULT_CONFIG",
    "canonical_config_sha256",
    "load_receiver_polling_config",
    "load_receiver_polling_config_bytes",
    "run_receiver_polling_experiment",
]
