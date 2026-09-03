"""Complete the nearest-control audit for the consumed Örebro contention route."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import NODE_IDS, Orebro3DSENData
from autorole.data.orebro_release_contention_completion_config import (
    EXPECTED_MAPPING_SHA256,
    SCHEMA,
)
from autorole.data.orebro_release_contention_diagnostic import (
    RESULT_SCHEMA as PARENT_RESULT_SCHEMA,
    BlockOutcome,
    _block,
    _normalize_legacy_row,
    _priority_colors,
    _restart_backoff_block,
)
from autorole.data.orebro_release_contention_diagnostic_evaluation import (
    ROW_SUM_FIELDS,
    aggregate_rows,
    assert_exact_pairing,
    compare_arms,
)
from autorole.data.orebro_release_spatial_contention import (
    ColorSchedule,
    _cases,
    evaluate_color_case,
    fit_first_crossing_colors,
)


RESULT_SCHEMA = "autorole.orebro-release-contention-root-cause-completion-result.v1"


def _arm_record(
    identity: str,
    spec: Mapping[str, Any],
    rows: list[dict[str, Any]],
    base_config: Mapping[str, Any],
) -> dict[str, Any]:
    experiment_ids = sorted({int(row["experiment_id"]) for row in rows})
    return {
        "identity": identity,
        "spec": dict(spec),
        "aggregate": aggregate_rows(rows, base_config),
        "by_experiment": [
            {
                "experiment_id": experiment_id,
                **aggregate_rows(
                    (row for row in rows if row["experiment_id"] == experiment_id),
                    base_config,
                ),
            }
            for experiment_id in experiment_ids
        ],
        "case_rows": rows,
    }


def _coalarm_arm(
    cases: list[dict[str, Any]],
    train_cases: list[dict[str, Any]],
    color_count: int,
    base_config: Mapping[str, Any],
) -> dict[str, Any]:
    threshold = float(base_config["parent"]["candidate_threshold"])
    colors = fit_first_crossing_colors(train_cases, threshold, color_count)
    schedule = ColorSchedule("train_first_crossing_color", color_count, colors)
    expected = EXPECTED_MAPPING_SHA256[str(color_count)]
    if schedule.mapping_sha256 != expected:
        raise ValueError("train co-alarm mapping no longer reproduces its earlier control")
    identity = f"train_first_crossing_color_k{color_count}"
    rows = [
        {
            **_normalize_legacy_row(
                evaluate_color_case(
                    case,
                    schedule,
                    base_config,
                    candidate_threshold=threshold,
                    network_seed=int(seed),
                )
            ),
            "mechanism": identity,
        }
        for case in cases
        for seed in base_config["network_seeds"]
    ]
    return _arm_record(
        identity,
        {
            "kind": "train_first_crossing_color",
            "color_count": color_count,
            "node_colors": list(colors),
            "mapping_sha256": schedule.mapping_sha256,
            "fit_experiments": [1, 2, 3, 6, 8],
        },
        rows,
        base_config,
    )


def priority_sift_block(
    nodes: tuple[int, ...],
    rank_by_node: tuple[int, ...],
    prefix_size: int,
    spec: Mapping[str, Any],
    base_config: Mapping[str, Any],
    *,
    seed: int,
    experiment_id: int,
    monitoring_start: int,
    absolute_block: int,
) -> BlockOutcome:
    """Use train-priority unique slots, then literal Sift for the remaining nodes."""

    if len(rank_by_node) != len(NODE_IDS) or sorted(rank_by_node) != list(range(len(NODE_IDS))):
        raise ValueError("priority-Sift rank map is not a node permutation")
    if prefix_size <= 0 or prefix_size >= len(NODE_IDS):
        raise ValueError("priority-Sift prefix size is invalid")
    transport = base_config["transport"]
    prefix_nodes = {node for node, rank in enumerate(rank_by_node) if rank < prefix_size}
    active_prefix = sorted(
        (node for node in nodes if node in prefix_nodes), key=lambda node: rank_by_node[node]
    )
    if active_prefix:
        winner = active_prefix[0]
        slot = rank_by_node[winner]
        return _block(
            attempted=1,
            delivered=1,
            alarm_frame=int(transport["alarm_frame_bytes"]),
            feedback_tx=0,
            feedback_rx=0,
            ack_frame=int(transport["ack_frame_bytes"]),
            peer_overhears=len(nodes) - 1,
            sink_listen=slot + 1,
            sensor_listen=slot + (len(nodes) - 1) * (slot + 1),
            collisions=0,
            collided_attempts=0,
            suppressed=len(nodes) - 1,
            rounds=1,
            completion_slots=slot + 1,
        )
    tail_spec = {
        "identity": str(spec["identity"]),
        "distribution": "sift_increasing_geometric",
        "window_slots": int(spec["tail_window_slots"]),
        "alpha": float(spec["tail_alpha"]),
        "maximum_rounds_per_block": int(spec["maximum_tail_rounds_per_block"]),
    }
    outcome = _restart_backoff_block(
        nodes,
        tail_spec,
        base_config,
        seed=seed,
        experiment_id=experiment_id,
        monitoring_start=monitoring_start,
        absolute_block=absolute_block,
    )
    return replace(
        outcome,
        sink_listen_slots=outcome.sink_listen_slots + prefix_size,
        sensor_listen_slots=outcome.sensor_listen_slots + len(nodes) * prefix_size,
        completion_slots=(
            None
            if outcome.completion_slots is None
            else prefix_size + outcome.completion_slots
        ),
    )


def _priority_sift_case(
    case: Mapping[str, Any],
    rank_by_node: tuple[int, ...],
    prefix_size: int,
    spec: Mapping[str, Any],
    base_config: Mapping[str, Any],
    *,
    seed: int,
) -> dict[str, Any]:
    scores = np.asarray(case["scores"], dtype=np.float64)
    threshold = float(base_config["parent"]["candidate_threshold"])
    transport = base_config["transport"]
    totals = {field: 0 for field in ROW_SUM_FIELDS}
    first: int | None = None
    completion_slots: int | None = None
    start = int(case["monitoring_start_block"])
    for relative, current in enumerate(scores):
        nodes = tuple(int(value) for value in np.flatnonzero(current >= threshold))
        outcome = priority_sift_block(
            nodes,
            rank_by_node,
            prefix_size,
            spec,
            base_config,
            seed=seed,
            experiment_id=int(case["experiment_id"]),
            monitoring_start=start,
            absolute_block=start + relative,
        )
        for field in ROW_SUM_FIELDS:
            if field == "attempted_payload_bytes":
                value = outcome.attempted_reports * int(transport["alarm_payload_bytes"])
            elif field == "delivered_payload_bytes":
                value = outcome.delivered_reports * int(transport["alarm_payload_bytes"])
            else:
                value = getattr(outcome, field)
            totals[field] += int(value)
        if outcome.delivered:
            first, completion_slots = relative, outcome.completion_slots
            break
    release = int(base_config["evaluation"]["release_block"])
    false_alarm = first is not None and first < release - start
    miss = first is None
    delay = None if false_alarm or miss else float((start + first + 1 - release) * 30)
    return {
        "experiment_id": int(case["experiment_id"]),
        "monitoring_start_block": start,
        "network_seed": int(seed),
        "feature_trace_sha256": str(case["feature_trace_sha256"]),
        "mechanism": str(spec["identity"]),
        "first_alarm_relative_block": first,
        "false_alarm": bool(false_alarm),
        "miss": bool(miss),
        "detection_delay_s": delay,
        "decision_loss_s": (
            float(base_config["evaluation"]["task_loss_censor_s"])
            if false_alarm or miss
            else delay
        ),
        "completion_latency_us": (
            None
            if completion_slots is None
            else completion_slots * int(transport["slot_duration_us"])
        ),
        **totals,
    }


def _priority_sift_arm(
    cases: list[dict[str, Any]],
    train_cases: list[dict[str, Any]],
    prefix_size: int,
    completion_config: Mapping[str, Any],
    base_config: Mapping[str, Any],
) -> dict[str, Any]:
    rank_by_node = _priority_colors(
        train_cases, float(base_config["parent"]["candidate_threshold"])
    )
    values = completion_config["new_controls"]["train_priority_sift"]
    identity = f"train_priority_prefix{prefix_size}_sift_w8"
    spec = {
        "identity": identity,
        "kind": "train_priority_sift",
        "prefix_size": prefix_size,
        "tail_window_slots": int(values["tail_window_slots"]),
        "tail_alpha": float(values["tail_alpha"]),
        "maximum_tail_rounds_per_block": int(values["maximum_tail_rounds_per_block"]),
        "rank_by_node": list(rank_by_node),
        "fit_experiments": [1, 2, 3, 6, 8],
    }
    rows = [
        _priority_sift_case(
            case, rank_by_node, prefix_size, spec, base_config, seed=int(seed)
        )
        for case in cases
        for seed in base_config["network_seeds"]
    ]
    return _arm_record(identity, spec, rows, base_config)


def _summaries(
    parent_arms: Iterable[Mapping[str, Any]], new_arms: Iterable[Mapping[str, Any]]
) -> list[dict[str, Any]]:
    result = []
    for source, arms in (("parent_result", parent_arms), ("this_result", new_arms)):
        result.extend(
            {
                "identity": arm["identity"],
                "spec": arm["spec"],
                "aggregate": arm["aggregate"],
                "by_experiment": arm["by_experiment"],
                "case_rows_retained_in": source,
            }
            for arm in arms
        )
    return result


def _first_contender_count(case: Mapping[str, Any], threshold: float) -> int:
    for current in np.asarray(case["scores"], dtype=np.float64):
        count = int(np.count_nonzero(current >= threshold))
        if count:
            return count
    return 0


def _new_arms(
    cases: list[dict[str, Any]],
    train_cases: list[dict[str, Any]],
    completion_config: Mapping[str, Any],
    base_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    color_counts = completion_config["new_controls"]["train_first_crossing_coloring"][
        "color_counts"
    ]
    prefix_sizes = [
        int(item["value"])
        for item in completion_config["new_controls"]["train_priority_sift"]["prefix_sizes"]
    ]
    return [
        *[_coalarm_arm(cases, train_cases, int(count), base_config) for count in color_counts],
        *[
            _priority_sift_arm(
                cases, train_cases, prefix, completion_config, base_config
            )
            for prefix in prefix_sizes
        ],
    ]


def run_contention_root_cause_completion(
    data: Orebro3DSENData,
    completion_config: Mapping[str, Any],
    parent_result: Mapping[str, Any],
    base_config: Mapping[str, Any],
    detector_config: Mapping[str, Any],
) -> dict[str, Any]:
    if completion_config.get("schema") != SCHEMA:
        raise ValueError("wrong Örebro contention completion schema")
    if parent_result.get("schema") != PARENT_RESULT_SCHEMA or parent_result.get(
        "config"
    ) != base_config:
        raise ValueError("contention completion parent result/config binding changed")
    if parent_result.get("provenance", {}).get("git_commit") != completion_config[
        "parent"
    ]["execution_commit"]:
        raise ValueError("contention completion parent execution changed")
    experiments = {item.condition.experiment_id: item for item in data.experiments}
    if set(experiments) != set(range(1, 11)) or set(data.opened_partitions) != {
        "train",
        "validation",
        "test",
    }:
        raise ValueError("contention completion requires the consumed ten-experiment source")
    split = completion_config["split"]
    train_cases = _cases(experiments, split["fit_experiments"], detector_config)
    primary_cases = _cases(
        experiments, split["primary_consumed_experiments"], detector_config
    )
    stress_cases = _cases(
        experiments, split["data_quality_stress_experiments"], detector_config
    )
    threshold = float(base_config["parent"]["candidate_threshold"])
    max_train_contenders = max(_first_contender_count(case, threshold) for case in train_cases)
    if max_train_contenders != 7:
        raise ValueError("priority-Sift maximum-fit-contender basis changed")
    new_primary = _new_arms(
        primary_cases, train_cases, completion_config, base_config
    )
    new_stress = _new_arms(stress_cases, train_cases, completion_config, base_config)
    parent_primary = parent_result["primary_consumed_diagnostic"]["arms"]
    parent_stress = parent_result["data_quality_stress"]["arms"]
    assert_exact_pairing([*parent_primary, *new_primary])
    assert_exact_pairing([*parent_stress, *new_stress])
    comparison = compare_arms([*parent_primary, *new_primary], base_config)
    new_identities = {arm["identity"] for arm in new_primary}
    new_dominators = [
        identity
        for identity in comparison["componentwise_dominators_of_frozen"]
        if identity in new_identities
    ]
    decision = (
        "NEAREST_CONTROL_DOMINATES_CLOSE_FIXED_COLORING_AS_PRIMARY_ROUTE"
        if new_dominators
        else "NEAREST_CONTROLS_FAIL_TO_DOMINATE_CLOSE_FIXED_COLORING_AS_PRIMARY_ROUTE"
    )
    return {
        "schema": RESULT_SCHEMA,
        "decision": decision,
        "parent_result": completion_config["parent"]["diagnostic_result"],
        "parent_result_sha256": completion_config["parent"]["diagnostic_result_sha256"],
        "primary_consumed_completion": {
            "new_arms": new_primary,
            "combined_arm_summaries": _summaries(parent_primary, new_primary),
            "combined_comparisons": comparison,
            "new_control_dominators": new_dominators,
        },
        "data_quality_stress": {
            "used_for_decision": False,
            "new_arms": new_stress,
            "parent_arms_referenced_from": completion_config["parent"]["diagnostic_result"],
        },
        "root_cause_completion": {
            "fit_experiments": list(split["fit_experiments"]),
            "maximum_fit_first_crossing_contender_count": max_train_contenders,
            "coalarm_mapping_sha256": EXPECTED_MAPPING_SHA256,
            "parent_arm_count": len(parent_primary),
            "new_arm_count": len(new_primary),
            "total_exactly_paired_arm_count": len(parent_primary) + len(new_primary),
            "interpretation": (
                "This closes fixed nominal or train-fitted coloring as AutoRole's primary route, "
                "not all MAC research. Strong whole controls remain available downstream."
            ),
        },
        "claim_boundary": (
            "Post-test consumed-data nearest-control completion. Not fresh confirmation, measured "
            "radio, energy, latency, topology, learner, role, simulator, firmware, hardware or "
            "deployment evidence."
        ),
    }


__all__ = [
    "RESULT_SCHEMA",
    "priority_sift_block",
    "run_contention_root_cause_completion",
]
