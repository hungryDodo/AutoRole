"""Paired root-cause matrix for native Örebro duplicate-alarm suppression."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Iterable, Mapping

from autorole.data.orebro_3dsen import Orebro3DSENData, OrebroExperiment
from autorole.data.orebro_release_detection import (
    _case_scores,
    _greedy_static_nodes,
    fit_zero_false_threshold,
)
from autorole.data.orebro_release_detection_models import DetectorSpec
from autorole.data.orebro_release_duplicate_suppression_config import SCHEMA
from autorole.data.orebro_release_suppression_protocol import (
    SuppressionSpec,
    aggregate_protocol_rows,
    evaluate_protocol_case,
)


def _digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _detector(config: Mapping[str, Any]) -> DetectorSpec:
    identity = str(config["parent"]["selected_detector"])
    result = DetectorSpec("population_variance", 0.0, "causal_exponential_trend", 0.5)
    if result.identity != identity:
        raise ValueError("Örebro suppression parent detector identity changed")
    return result


def _cases(
    experiments: Mapping[int, OrebroExperiment],
    experiment_ids: Iterable[int],
    parent_config: Mapping[str, Any],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    return _case_scores(experiments, experiment_ids, _detector(config), parent_config)


def _specs(config: Mapping[str, Any]) -> tuple[SuppressionSpec, ...]:
    backoff = tuple(
        SuppressionSpec(
            "weighted_backoff",
            "weighted_backoff",
            int(window),
            score_exponent=float(exponent),
        )
        for window in config["transport"]["shared_contention_window_slots"]
        for exponent in config["mechanisms"]["weighted_backoff_exponents"]
    )
    edges = config["mechanisms"]["unique_priority_ratio_edges_descending"]
    unique = SuppressionSpec(
        "unique_priority_timer", "unique_priority_timer", len(edges) * 27
    )
    return (*backoff, unique)


def _arm(
    cases: list[dict[str, Any]],
    spec: SuppressionSpec,
    config: Mapping[str, Any],
    *,
    network_seeds: Iterable[int],
) -> dict[str, Any]:
    parent = config["parent"]
    rows = [
        evaluate_protocol_case(
            case,
            spec,
            config,
            candidate_threshold=float(parent["candidate_threshold"]),
            static_nodes=tuple(int(value) for value in parent["static_nodes"]),
            static_threshold=float(parent["static_threshold"]),
            round_robin_threshold=float(parent["round_robin_threshold"]),
            network_seed=int(seed),
        )
        for case in cases
        for seed in network_seeds
    ]
    by_experiment = []
    for experiment_id in sorted({int(row["experiment_id"]) for row in rows}):
        selected = [row for row in rows if row["experiment_id"] == experiment_id]
        by_experiment.append({
            "experiment_id": experiment_id,
            **aggregate_protocol_rows(selected),
        })
    return {
        "identity": spec.identity,
        "spec": {
            "name": spec.name,
            "kind": spec.kind,
            "window_slots": spec.window_slots,
            "score_exponent": spec.score_exponent,
            "threshold_multiplier": spec.threshold_multiplier,
        },
        "aggregate": aggregate_protocol_rows(rows),
        "by_experiment": by_experiment,
        "case_rows": rows,
    }


def _controls(config: Mapping[str, Any]) -> tuple[SuppressionSpec, ...]:
    return (
        SuppressionSpec("unsuppressed_all_node_unique_slots", "unsuppressed", 27),
        SuppressionSpec("fixed_train_static_unique_slots", "static", 4),
        SuppressionSpec("deterministic_round_robin_unique_slots", "round_robin", 4),
    )


def _select_backoff(arms: Iterable[Mapping[str, Any]]) -> Mapping[str, Any]:
    candidates = [row for row in arms if row["spec"]["kind"] == "weighted_backoff"]
    if not candidates:
        raise ValueError("Örebro suppression backoff roster is empty")
    return min(candidates, key=lambda row: (
        row["aggregate"]["mean_decision_loss_s"],
        row["aggregate"]["false_alarm_rate"],
        row["aggregate"]["miss_rate"],
        row["aggregate"]["tx_frame_bytes"],
        row["aggregate"]["sensor_listen_slots"],
        row["identity"],
    ))


def _select_score_censor(
    cases: list[dict[str, Any]],
    reference: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    network_seeds: Iterable[int],
) -> tuple[Mapping[str, Any], list[dict[str, Any]]]:
    rows = []
    for multiplier in config["mechanisms"]["score_censor_multiplier_candidates"]:
        spec = SuppressionSpec(
            "score_tier_censor", "score_censor", 27, threshold_multiplier=float(multiplier)
        )
        rows.append(_arm(cases, spec, config, network_seeds=network_seeds))
    feasible = [
        row
        for row in rows
        if row["aggregate"]["false_alarm_count"] == 0
        and row["aggregate"]["miss_count"] == 0
        and row["aggregate"]["attempted_payload_bytes"]
        <= reference["aggregate"]["attempted_payload_bytes"]
    ]
    if not feasible:
        raise ValueError("no train-only score censor satisfies the frozen feasibility rule")
    selected = min(feasible, key=lambda row: (
        row["aggregate"]["mean_decision_loss_s"],
        row["aggregate"]["attempted_payload_bytes"],
        row["spec"]["threshold_multiplier"],
    ))
    summaries = [
        {"identity": row["identity"], "spec": row["spec"], "aggregate": row["aggregate"]}
        for row in rows
    ]
    return selected, summaries


def _assert_paired(candidate: Mapping[str, Any], reference: Mapping[str, Any]) -> None:
    def keys(arm: Mapping[str, Any]) -> set[tuple[int, int, int, str]]:
        return {
            (
                int(row["experiment_id"]),
                int(row["monitoring_start_block"]),
                int(row["network_seed"]),
                str(row["feature_trace_sha256"]),
            )
            for row in arm["case_rows"]
        }

    if keys(candidate) != keys(reference) or len(candidate["case_rows"]) != len(
        reference["case_rows"]
    ):
        raise ValueError("Örebro suppression arms are not exactly paired")


def _gate(
    candidate: Mapping[str, Any], reference: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    _assert_paired(candidate, reference)
    cand = candidate["aggregate"]
    ref = reference["aggregate"]
    gain = float(
        (ref["mean_decision_loss_s"] - cand["mean_decision_loss_s"])
        / ref["mean_decision_loss_s"]
    )
    reference_by = {row["experiment_id"]: row for row in reference["by_experiment"]}
    experiment_gains = [
        {
            "experiment_id": int(row["experiment_id"]),
            "gain": float(
                (reference_by[row["experiment_id"]]["mean_decision_loss_s"]
                 - row["mean_decision_loss_s"])
                / reference_by[row["experiment_id"]]["mean_decision_loss_s"]
            ),
        }
        for row in candidate["by_experiment"]
    ]
    task_pass = bool(
        gain >= config["gate"]["minimum_mean_task_gain_vs_fixed_static"]
        and sum(row["gain"] > 0.0 for row in experiment_gains)
        >= config["gate"]["minimum_positive_validation_experiments"]
        and cand["false_alarm_rate"] <= ref["false_alarm_rate"]
        and cand["miss_rate"] <= ref["miss_rate"]
    )
    payload_pass = bool(
        cand["attempted_payload_bytes"] <= ref["attempted_payload_bytes"]
    )
    axes = config["gate"]["strict_transport_axes_not_above_reference"]
    axis_pass = {axis: bool(cand[axis] <= ref[axis]) for axis in axes}
    latency_pass = bool(
        cand["maximum_alarm_transport_latency_us"]
        <= ref["maximum_alarm_transport_latency_us"]
    )
    transport_pass = bool(all(axis_pass.values()) and latency_pass)
    return {
        "candidate": candidate["identity"],
        "reference": reference["identity"],
        "mean_task_gain": gain,
        "by_experiment_task_gain": experiment_gains,
        "task_gate_pass": task_pass,
        "payload_gate_pass": payload_pass,
        "transport_axis_pass": axis_pass,
        "latency_gate_pass": latency_pass,
        "strict_transport_gate_pass": transport_pass,
        "overall_gate_pass": bool(task_pass and payload_pass and transport_pass),
        "decision": "PASS" if task_pass and payload_pass and transport_pass else "STOP",
    }


def run_orebro_release_duplicate_suppression(
    data: Orebro3DSENData,
    config: Mapping[str, Any],
    parent_config: Mapping[str, Any],
) -> dict[str, Any]:
    experiments = {item.condition.experiment_id: item for item in data.experiments}
    split = config["split"]
    opened = set(split["train_experiments"]) | set(split["data_quality_stress_experiments"]) | set(
        split["consumed_validation_experiments"]
    )
    if set(experiments) != opened or set(data.unopened_experiment_ids) != {4, 10}:
        raise ValueError("Örebro suppression matrix received the wrong partition")
    train_cases = _cases(experiments, split["train_experiments"], parent_config, config)
    validation_cases = _cases(
        experiments, split["consumed_validation_experiments"], parent_config, config
    )
    recomputed_threshold = fit_zero_false_threshold(
        train_cases, parent_config, mode="all_node_local_first_crossing_alarm"
    )
    if recomputed_threshold != config["parent"]["candidate_threshold"]:
        raise ValueError("Örebro suppression parent threshold does not reproduce")
    static_nodes, static_threshold, _, _ = _greedy_static_nodes(train_cases, parent_config)
    if list(static_nodes) != config["parent"]["static_nodes"] or (
        static_threshold != config["parent"]["static_threshold"]
    ):
        raise ValueError("Örebro suppression parent static reference does not reproduce")
    round_robin_threshold = fit_zero_false_threshold(
        train_cases, parent_config, mode="deterministic_round_robin_k_current_score"
    )
    if round_robin_threshold != config["parent"]["round_robin_threshold"]:
        raise ValueError("Örebro suppression parent round-robin reference does not reproduce")
    train_seeds = tuple(config["transport"]["train_network_seeds"])
    validation_seeds = tuple(config["transport"]["validation_network_seeds"])
    control_specs = _controls(config)
    train_controls = [
        _arm(train_cases, spec, config, network_seeds=train_seeds) for spec in control_specs
    ]
    train_reference = next(
        row for row in train_controls if row["spec"]["kind"] == "static"
    )
    train_mechanisms = [
        _arm(train_cases, spec, config, network_seeds=train_seeds) for spec in _specs(config)
    ]
    selected_backoff = _select_backoff(train_mechanisms)
    selected_censor, censor_screen = _select_score_censor(
        train_cases, train_reference, config, network_seeds=train_seeds
    )
    selected_specs = [
        SuppressionSpec(**selected_backoff["spec"]),
        next(spec for spec in _specs(config) if spec.kind == "unique_priority_timer"),
        SuppressionSpec(**selected_censor["spec"]),
        *control_specs,
    ]
    validation_arms = [
        _arm(validation_cases, spec, config, network_seeds=validation_seeds)
        for spec in selected_specs
    ]
    validation_reference = next(
        row for row in validation_arms if row["spec"]["kind"] == "static"
    )
    gates = [
        _gate(row, validation_reference, config)
        for row in validation_arms
        if row["spec"]["kind"] not in {"static", "round_robin"}
    ]
    primary = next(
        gate for gate in gates if gate["candidate"] == selected_backoff["identity"]
    )
    stress_cases = _cases(
        experiments, split["data_quality_stress_experiments"], parent_config, config
    )
    stress = _arm(
        stress_cases,
        SuppressionSpec(**selected_backoff["spec"]),
        config,
        network_seeds=validation_seeds,
    )
    if primary["overall_gate_pass"]:
        decision = "PROMOTE_PAID_DUPLICATE_SUPPRESSION"
    elif primary["task_gate_pass"] and primary["payload_gate_pass"]:
        decision = "REWORK_TRANSPORT_OVERHEAD_AFTER_DUPLICATE_PAYLOAD_SUPPRESSION"
    elif any(gate["task_gate_pass"] and gate["payload_gate_pass"] for gate in gates):
        decision = "RESELECT_TRAIN_ONLY_ARBITRATION_AFTER_MECHANISM_INTERACTION"
    else:
        decision = "REWORK_OR_CLOSE_DUPLICATE_SUPPRESSION_AFTER_ROOT_CAUSE"
    return {
        "schema": SCHEMA,
        "parent_reproduction": {
            "selected_detector": _detector(config).identity,
            "candidate_threshold": recomputed_threshold,
            "static_nodes": config["parent"]["static_nodes"],
            "tests_opened": [],
        },
        "train_parallel_screen": {
            "backoff_arms": train_mechanisms,
            "selected_backoff": selected_backoff["identity"],
            "score_censor_arms": censor_screen,
            "selected_score_censor": selected_censor["identity"],
            "controls": train_controls,
        },
        "consumed_validation": {
            "arms": validation_arms,
            "gates": gates,
            "primary_gate": primary,
        },
        "data_quality_stress": {"used_for_selection_or_gate": False, "arm": stress},
        "matrix_identity_sha256": _digest({
            "train": split["train_experiments"],
            "validation": split["consumed_validation_experiments"],
            "starts": parent_config["episodes"]["monitoring_start_blocks"],
            "train_seeds": list(train_seeds),
            "validation_seeds": list(validation_seeds),
            "mechanisms": [spec.identity for spec in _specs(config)],
        }),
        "decision": decision,
        "claim_boundary": (
            "Exploratory consumed-validation analytic single-hop evidence. Byte, frame, slot, "
            "collision and latency ledgers are protocol-model counts, not measured radio or energy."
        ),
    }


__all__ = ["run_orebro_release_duplicate_suppression"]
