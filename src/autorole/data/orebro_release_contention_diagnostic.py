"""Prior-art contention controls for the consumed Örebro release task."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from autorole.data.orebro_3dsen import NODE_IDS, Orebro3DSENData
from autorole.data.orebro_release_spatial_contention import (
    ColorSchedule,
    _cases,
    evaluate_color_case,
)
from autorole.data.orebro_release_suppression_protocol import (
    SuppressionSpec,
    evaluate_protocol_case,
)
from autorole.data.orebro_release_contention_diagnostic_config import SCHEMA
from autorole.data.orebro_release_contention_diagnostic_evaluation import (
    ROW_SUM_FIELDS,
    aggregate_rows,
    assert_exact_pairing,
    compare_arms,
)


RESULT_SCHEMA = "autorole.orebro-release-contention-prior-art-diagnostic-result.v1"


@dataclass(frozen=True)
class BlockOutcome:
    attempted_reports: int
    delivered_reports: int
    alarm_tx_frame_bytes: int
    sink_rx_frame_bytes: int
    feedback_tx_frame_bytes: int
    feedback_rx_frame_bytes: int
    ack_tx_frame_bytes: int
    ack_rx_frame_bytes: int
    peer_overhear_rx_frame_bytes: int
    sink_listen_slots: int
    sensor_listen_slots: int
    collision_slots: int
    collided_tx_attempts: int
    suppressed_reports: int
    contention_rounds: int
    completion_slots: int | None

    @property
    def delivered(self) -> bool:
        return self.delivered_reports == 1


def sift_probabilities(window_slots: int, alpha: float) -> tuple[float, ...]:
    """Return Sift's truncated increasing geometric slot distribution."""

    if window_slots < 2 or not 0.0 < alpha < 1.0:
        raise ValueError("invalid Sift probability parameters")
    weights = np.asarray(
        [alpha ** (window_slots - slot - 1) for slot in range(window_slots)],
        dtype=np.float64,
    )
    probabilities = weights / float(weights.sum())
    if not np.all(np.diff(probabilities) > 0.0) or not math.isclose(
        float(probabilities.sum()), 1.0, rel_tol=0.0, abs_tol=1e-15
    ):
        raise AssertionError("Sift probability construction failed")
    return tuple(float(value) for value in probabilities)


def _keyed_uniform(parts: Sequence[object]) -> float:
    raw = ":".join(str(item) for item in parts).encode("ascii")
    integer = int.from_bytes(hashlib.sha256(raw).digest()[:8], "big")
    return (integer + 0.5) / float(2**64)


def _sample_slot(draw: float, probabilities: Sequence[float]) -> int:
    cumulative = 0.0
    for slot, probability in enumerate(probabilities):
        cumulative += float(probability)
        if draw < cumulative:
            return slot
    return len(probabilities) - 1


def _block(
    *,
    attempted: int,
    delivered: int,
    alarm_frame: int,
    feedback_tx: int,
    feedback_rx: int,
    ack_frame: int,
    peer_overhears: int,
    sink_listen: int,
    sensor_listen: int,
    collisions: int,
    collided_attempts: int,
    suppressed: int,
    rounds: int,
    completion_slots: int | None,
) -> BlockOutcome:
    return BlockOutcome(
        attempted_reports=attempted,
        delivered_reports=delivered,
        alarm_tx_frame_bytes=attempted * alarm_frame,
        sink_rx_frame_bytes=delivered * alarm_frame,
        feedback_tx_frame_bytes=feedback_tx,
        feedback_rx_frame_bytes=feedback_rx,
        ack_tx_frame_bytes=delivered * ack_frame,
        ack_rx_frame_bytes=delivered * ack_frame,
        peer_overhear_rx_frame_bytes=peer_overhears * alarm_frame,
        sink_listen_slots=sink_listen,
        sensor_listen_slots=sensor_listen,
        collision_slots=collisions,
        collided_tx_attempts=collided_attempts,
        suppressed_reports=suppressed,
        contention_rounds=rounds,
        completion_slots=completion_slots,
    )


def _restart_backoff_block(
    nodes: tuple[int, ...],
    spec: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    seed: int,
    experiment_id: int,
    monitoring_start: int,
    absolute_block: int,
) -> BlockOutcome:
    transport = config["transport"]
    window = int(spec["window_slots"])
    if not nodes:
        return _block(
            attempted=0, delivered=0, alarm_frame=int(transport["alarm_frame_bytes"]),
            feedback_tx=0, feedback_rx=0, ack_frame=int(transport["ack_frame_bytes"]),
            peer_overhears=0, sink_listen=window, sensor_listen=0, collisions=0,
            collided_attempts=0, suppressed=0, rounds=0, completion_slots=None,
        )
    if spec["distribution"] == "uniform":
        probabilities = (1.0 / window,) * window
    else:
        probabilities = sift_probabilities(window, float(spec["alpha"]))
    attempts = collisions = collided = sink_listen = sensor_listen = elapsed = 0
    max_rounds = int(spec["maximum_rounds_per_block"])
    for round_index in range(max_rounds):
        slots: dict[int, list[int]] = {}
        for node in nodes:
            draw = _keyed_uniform(
                (spec["identity"], seed, experiment_id, monitoring_start, absolute_block, round_index, node)
            )
            slot = _sample_slot(draw, probabilities)
            slots.setdefault(slot, []).append(node)
        first_slot = min(slots)
        transmitters = slots[first_slot]
        attempts += len(transmitters)
        sink_listen += first_slot + 1
        elapsed += first_slot + 1
        sensor_listen += sum(
            first_slot if node in transmitters else first_slot + 1 for node in nodes
        )
        if len(transmitters) == 1:
            return _block(
                attempted=attempts, delivered=1,
                alarm_frame=int(transport["alarm_frame_bytes"]), feedback_tx=0,
                feedback_rx=0, ack_frame=int(transport["ack_frame_bytes"]),
                peer_overhears=len(nodes) - 1, sink_listen=sink_listen,
                sensor_listen=sensor_listen, collisions=collisions,
                collided_attempts=collided, suppressed=len(nodes) - 1,
                rounds=round_index + 1, completion_slots=elapsed,
            )
        collisions += 1
        collided += len(transmitters)
    return _block(
        attempted=attempts, delivered=0, alarm_frame=int(transport["alarm_frame_bytes"]),
        feedback_tx=0, feedback_rx=0, ack_frame=int(transport["ack_frame_bytes"]),
        peer_overhears=0, sink_listen=sink_listen, sensor_listen=sensor_listen,
        collisions=collisions, collided_attempts=collided, suppressed=0,
        rounds=max_rounds, completion_slots=None,
    )


def _binary_query_block(
    nodes: tuple[int, ...], spec: Mapping[str, Any], config: Mapping[str, Any]
) -> BlockOutcome:
    transport = config["transport"]
    alarm_frame = int(transport["alarm_frame_bytes"])
    ack_frame = int(transport["ack_frame_bytes"])
    feedback_frame = int(transport["feedback_frame_bytes"])
    if not nodes:
        return _block(
            attempted=0, delivered=0, alarm_frame=alarm_frame, feedback_tx=0,
            feedback_rx=0, ack_frame=ack_frame, peer_overhears=0, sink_listen=1,
            sensor_listen=0, collisions=0, collided_attempts=0, suppressed=0,
            rounds=1, completion_slots=None,
        )
    bit_count = int(spec["identifier_bits"])
    identifiers = {node: format(node, f"0{bit_count}b") for node in nodes}
    queue: deque[str] = deque([""])
    attempts = collisions = collided = feedbacks = response_slots = 0
    sensor_listen = elapsed = 0
    while queue:
        prefix = queue.popleft()
        if prefix:
            feedbacks += 1
            elapsed += 1
            sensor_listen += len(nodes)
        group = tuple(node for node in nodes if identifiers[node].startswith(prefix))
        response_slots += 1
        elapsed += 1
        attempts += len(group)
        sensor_listen += len(nodes) - len(group)
        if len(group) == 1:
            return _block(
                attempted=attempts, delivered=1, alarm_frame=alarm_frame,
                feedback_tx=feedbacks * feedback_frame,
                feedback_rx=feedbacks * feedback_frame * len(nodes),
                ack_frame=ack_frame, peer_overhears=len(nodes) - 1,
                sink_listen=response_slots, sensor_listen=sensor_listen,
                collisions=collisions, collided_attempts=collided,
                suppressed=len(nodes) - 1, rounds=response_slots,
                completion_slots=elapsed,
            )
        if len(group) > 1:
            collisions += 1
            collided += len(group)
            if len(prefix) >= bit_count:
                raise AssertionError("binary query failed to separate public node identifiers")
            queue.appendleft(prefix + "1")
            queue.appendleft(prefix + "0")
    raise AssertionError("binary query exhausted its prefix tree without a singleton")


def _normalize_legacy_row(row: Mapping[str, Any]) -> dict[str, Any]:
    return {
        **{key: value for key, value in row.items() if key not in {"tx_frame_bytes", "alarm_transport_latency_us"}},
        "alarm_tx_frame_bytes": int(row["tx_frame_bytes"]),
        "feedback_tx_frame_bytes": 0,
        "feedback_rx_frame_bytes": 0,
        "contention_rounds": int(row["collision_slots"]) + int(row["delivered_reports"]),
        "completion_latency_us": row["alarm_transport_latency_us"],
    }


def _evaluate_new_case(
    case: Mapping[str, Any], spec: Mapping[str, Any], config: Mapping[str, Any], *, seed: int
) -> dict[str, Any]:
    scores = np.asarray(case["scores"], dtype=np.float64)
    threshold = float(config["parent"]["candidate_threshold"])
    transport = config["transport"]
    totals = {field: 0 for field in ROW_SUM_FIELDS}
    first: int | None = None
    completion_slots: int | None = None
    start = int(case["monitoring_start_block"])
    for relative_block, current in enumerate(scores):
        nodes = tuple(int(value) for value in np.flatnonzero(current >= threshold))
        if spec["kind"] == "restart_backoff":
            outcome = _restart_backoff_block(
                nodes, spec, config, seed=seed, experiment_id=int(case["experiment_id"]),
                monitoring_start=start, absolute_block=start + relative_block,
            )
        elif spec["kind"] == "binary_query_tree":
            outcome = _binary_query_block(nodes, spec, config)
        else:
            raise ValueError(f"unsupported new contention mechanism: {spec['kind']}")
        for field in ROW_SUM_FIELDS:
            if field == "attempted_payload_bytes":
                value = outcome.attempted_reports * int(transport["alarm_payload_bytes"])
            elif field == "delivered_payload_bytes":
                value = outcome.delivered_reports * int(transport["alarm_payload_bytes"])
            else:
                value = getattr(outcome, field)
            totals[field] += int(value)
        if outcome.delivered:
            first = relative_block
            completion_slots = outcome.completion_slots
            break
    release = int(config["evaluation"]["release_block"])
    false_alarm = first is not None and first < release - start
    miss = first is None
    delay = None if false_alarm or miss else float((start + first + 1 - release) * 30)
    loss = float(config["evaluation"]["task_loss_censor_s"]) if false_alarm or miss else delay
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
        "decision_loss_s": loss,
        "completion_latency_us": (
            None if completion_slots is None else completion_slots * int(transport["slot_duration_us"])
        ),
        **totals,
    }


def _priority_colors(train_cases: Iterable[Mapping[str, Any]], threshold: float) -> tuple[int, ...]:
    counts = np.zeros(len(NODE_IDS), dtype=np.int64)
    delay_sums = np.zeros(len(NODE_IDS), dtype=np.int64)
    for case in train_cases:
        for relative, current in enumerate(np.asarray(case["scores"], dtype=np.float64)):
            nodes = np.flatnonzero(current >= threshold)
            if nodes.size:
                counts[nodes] += 1
                delay_sums[nodes] += relative
                break
    order = sorted(
        range(len(NODE_IDS)),
        key=lambda node: (
            -int(counts[node]),
            float(delay_sums[node] / counts[node]) if counts[node] else math.inf,
            node,
        ),
    )
    rank = {node: slot for slot, node in enumerate(order)}
    return tuple(rank[node] for node in range(len(NODE_IDS)))


def contention_root_cause(
    cases: Iterable[Mapping[str, Any]], config: Mapping[str, Any]
) -> dict[str, Any]:
    """Describe the event-conditioned contention that invalidated nominal coloring."""

    threshold = float(config["parent"]["candidate_threshold"])
    frozen = next(
        item for item in config["mechanisms"] if item["kind"] == "frozen_grid"
    )
    colors = tuple(int(value) for value in frozen["node_colors"])
    rows: list[dict[str, Any]] = []
    contender_histogram: dict[int, int] = {}
    earliest_slot_collision_count = 0
    for case in cases:
        first_relative = None
        contenders: tuple[int, ...] = ()
        for relative, current in enumerate(np.asarray(case["scores"], dtype=np.float64)):
            selected = tuple(int(value) for value in np.flatnonzero(current >= threshold))
            if selected:
                first_relative, contenders = relative, selected
                break
        slot_groups: dict[int, list[int]] = {}
        for node in contenders:
            slot_groups.setdefault(colors[node], []).append(node)
        earliest_slot = min(slot_groups, default=None)
        earliest_nodes = tuple(slot_groups.get(earliest_slot, ()))
        collision = len(earliest_nodes) > 1
        earliest_slot_collision_count += int(collision)
        contender_histogram[len(contenders)] = contender_histogram.get(len(contenders), 0) + 1
        rows.append(
            {
                "experiment_id": int(case["experiment_id"]),
                "monitoring_start_block": int(case["monitoring_start_block"]),
                "first_threshold_crossing_relative_block": first_relative,
                "contender_nodes": list(contenders),
                "contender_node_ids": [NODE_IDS[node] for node in contenders],
                "frozen_grid_slot_groups": {
                    str(slot): list(nodes) for slot, nodes in sorted(slot_groups.items())
                },
                "earliest_occupied_slot": earliest_slot,
                "earliest_slot_nodes": list(earliest_nodes),
                "earliest_slot_collision": collision,
            }
        )
    return {
        "case_count": len(rows),
        "contender_count_histogram": {
            str(count): frequency for count, frequency in sorted(contender_histogram.items())
        },
        "earliest_slot_collision_count": earliest_slot_collision_count,
        "earliest_slot_collision_rate": (
            float(earliest_slot_collision_count / len(rows)) if rows else 0.0
        ),
        "diagnosis": (
            "Nominal sensing-grid adjacency does not determine event-conditioned simultaneous "
            "reporter contention; co-alarming non-neighbors can share the earliest slot."
        ),
        "rows": rows,
    }


def _legacy_rows(
    cases: list[dict[str, Any]], spec: Mapping[str, Any], config: Mapping[str, Any],
    train_cases: list[dict[str, Any]], seeds: Iterable[int],
) -> list[dict[str, Any]]:
    kind = spec["kind"]
    if kind == "frozen_grid":
        schedule = ColorSchedule(
            "frozen_nominal_grid", int(spec["color_count"]),
            tuple(int(value) for value in spec["node_colors"]), slot_phase=0,
        )
        evaluator = lambda case, seed: evaluate_color_case(
            case, schedule, config,
            candidate_threshold=float(config["parent"]["candidate_threshold"]),
            network_seed=seed,
        )
    elif kind in {"compact_unique", "train_frequency_unique"}:
        colors = (
            tuple(range(len(NODE_IDS))) if kind == "compact_unique"
            else _priority_colors(train_cases, float(config["parent"]["candidate_threshold"]))
        )
        schedule = ColorSchedule(spec["identity"], 27, colors)
        evaluator = lambda case, seed: evaluate_color_case(
            case, schedule, config,
            candidate_threshold=float(config["parent"]["candidate_threshold"]),
            network_seed=seed,
        )
    else:
        protocol_kind = {
            "retained_uniform_one_shot": "weighted_backoff",
            "retained_score_tier_unique": "unique_priority_timer",
            "fixed_static": "static",
        }[kind]
        protocol = SuppressionSpec(spec["identity"], protocol_kind, int(spec["window_slots"]))
        legacy_config = {**config, "mechanisms": {
            "unique_priority_ratio_edges_descending": [64.0, 16.0, 8.0, 4.0, 2.0, 1.0]
        }}
        evaluator = lambda case, seed: evaluate_protocol_case(
            case, protocol, legacy_config,
            candidate_threshold=float(config["parent"]["candidate_threshold"]),
            static_nodes=tuple(int(value) for value in config["parent"]["static_nodes"]),
            static_threshold=float(config["parent"]["static_threshold"]),
            round_robin_threshold=float(config["parent"]["candidate_threshold"]),
            network_seed=seed,
        )
    return [
        {**_normalize_legacy_row(evaluator(case, int(seed))), "mechanism": spec["identity"]}
        for case in cases for seed in seeds
    ]


def _arm(
    cases: list[dict[str, Any]], train_cases: list[dict[str, Any]], spec: Mapping[str, Any],
    config: Mapping[str, Any], seeds: tuple[int, ...],
) -> dict[str, Any]:
    if spec["kind"] in {"restart_backoff", "binary_query_tree"}:
        rows = [
            _evaluate_new_case(case, spec, config, seed=seed)
            for case in cases for seed in seeds
        ]
    else:
        rows = _legacy_rows(cases, spec, config, train_cases, seeds)
    experiments = sorted({int(row["experiment_id"]) for row in rows})
    return {
        "identity": spec["identity"],
        "spec": dict(spec),
        "aggregate": aggregate_rows(rows, config),
        "by_experiment": [
            {"experiment_id": experiment_id, **aggregate_rows(
                (row for row in rows if row["experiment_id"] == experiment_id), config
            )}
            for experiment_id in experiments
        ],
        "case_rows": rows,
    }


def run_orebro_contention_diagnostic(
    data: Orebro3DSENData,
    config: Mapping[str, Any],
    confirmation_result: Mapping[str, Any],
    detector_config: Mapping[str, Any],
) -> dict[str, Any]:
    if config.get("schema") != SCHEMA:
        raise ValueError("wrong Örebro contention diagnostic schema")
    if confirmation_result.get("decision") != "STOP_AND_DIAGNOSE_HELD_CONDITION_FAILURE":
        raise ValueError("contention diagnostic parent result changed")
    if confirmation_result.get("provenance", {}).get("test_experiments_used") != [4, 10]:
        raise ValueError("contention diagnostic parent did not consume the frozen test roster")
    experiments = {item.condition.experiment_id: item for item in data.experiments}
    if set(experiments) != set(range(1, 11)) or set(data.opened_partitions) != {"train", "validation", "test"}:
        raise ValueError("contention diagnostic requires the fully consumed ten-experiment source")
    split = config["split"]
    train_cases = _cases(experiments, [1, 2, 3, 6, 8], detector_config)
    primary_cases = _cases(experiments, split["primary_consumed_experiments"], detector_config)
    stress_cases = _cases(experiments, split["data_quality_stress_experiments"], detector_config)
    if {row["monitoring_start_block"] for row in primary_cases + stress_cases} != set(
        split["monitoring_start_blocks"]
    ):
        raise ValueError("contention diagnostic monitoring-start roster changed")
    seeds = tuple(int(seed) for seed in config["network_seeds"])
    primary = [_arm(primary_cases, train_cases, spec, config, seeds) for spec in config["mechanisms"]]
    stress = [_arm(stress_cases, train_cases, spec, config, seeds) for spec in config["mechanisms"]]
    assert_exact_pairing(primary)
    assert_exact_pairing(stress)
    comparisons = compare_arms(primary, config)
    return {
        "schema": RESULT_SCHEMA,
        "decision": comparisons["decision"],
        "primary_consumed_diagnostic": {"arms": primary, "comparisons": comparisons},
        "data_quality_stress": {"used_for_decision": False, "arms": stress},
        "root_cause": {
            "train_fit_cases": contention_root_cause(train_cases, config),
            "primary_consumed_cases": contention_root_cause(primary_cases, config),
            "data_quality_stress_cases": contention_root_cause(stress_cases, config),
            "stress_used_for_decision": False,
        },
        "replication_interpretation": {
            "whole_source_experiments": 9,
            "monitoring_starts_per_experiment": 5,
            "network_seed_repetitions": len(seeds),
            "network_seed_rows_are_not_independent_task_units": True,
            "test_experiments_4_and_10_were_already_consumed": True,
            "fresh_or_confirmatory_claim": False,
        },
        "claim_boundary": (
            "Post-test analytic route diagnostic comparing established event-contention controls. "
            "Not fresh confirmation, measured radio/energy, role, learner, simulator, firmware, "
            "hardware or deployment evidence."
        ),
    }


__all__ = [
    "RESULT_SCHEMA",
    "contention_root_cause",
    "run_orebro_contention_diagnostic",
    "sift_probabilities",
]
