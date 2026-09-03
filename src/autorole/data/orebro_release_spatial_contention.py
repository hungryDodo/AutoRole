"""Paired spatial-slot root-cause matrix for native Örebro release alarms."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Iterable, Mapping

import numpy as np

from autorole.data.orebro_3dsen import NODE_IDS, Orebro3DSENData
from autorole.data.orebro_release_detection import (
    _case_scores,
    _greedy_static_nodes,
    fit_zero_false_threshold,
)
from autorole.data.orebro_release_detection_models import DetectorSpec
from autorole.data.orebro_release_spatial_contention_config import SCHEMA
from autorole.data.orebro_release_suppression_protocol import (
    SuppressionSpec,
    aggregate_protocol_rows,
    evaluate_protocol_case,
)


@dataclass(frozen=True)
class ColorSchedule:
    name: str
    color_count: int
    node_colors: tuple[int, ...]
    slot_phase: int = 0

    def __post_init__(self) -> None:
        if not self.name or self.color_count < 2 or len(self.node_colors) != len(NODE_IDS):
            raise ValueError("invalid Örebro color schedule")
        if any(color < 0 or color >= self.color_count for color in self.node_colors):
            raise ValueError("Örebro color outside schedule window")
        if self.slot_phase < 0 or self.slot_phase >= self.color_count:
            raise ValueError("Örebro slot phase outside schedule window")

    @property
    def mapping_sha256(self) -> str:
        return hashlib.sha256(
            json.dumps(self.node_colors, separators=(",", ":")).encode("ascii")
        ).hexdigest()

    @property
    def identity(self) -> str:
        return (
            f"{self.name}:k{self.color_count}:p{self.slot_phase}:"
            f"{self.mapping_sha256[:12]}"
        )


def nominal_grid_colors(color_count: int) -> tuple[int, ...]:
    if color_count < 2:
        raise ValueError("Örebro nominal coloring requires at least two colors")
    return tuple(
        (node // 9 + (node // 3) % 3 + node % 3) % color_count
        for node in range(len(NODE_IDS))
    )


def cyclic_slot_phase(colors: tuple[int, ...], color_count: int, phase: int) -> tuple[int, ...]:
    if phase < 0 or phase >= color_count:
        raise ValueError("Örebro cyclic slot phase is invalid")
    return tuple((color - phase) % color_count for color in colors)


def public_hash_colors(color_count: int) -> tuple[int, ...]:
    if color_count < 2:
        raise ValueError("Örebro hash coloring requires at least two colors")
    return tuple(
        int.from_bytes(hashlib.sha256(node_id.encode("ascii")).digest()[:8], "big")
        % color_count
        for node_id in NODE_IDS
    )


def fit_first_crossing_colors(
    cases: Iterable[Mapping[str, Any]], threshold: float, color_count: int
) -> tuple[int, ...]:
    """Greedily separate train first-crossing pairs without validation access."""

    if color_count < 2:
        raise ValueError("Örebro co-crossing coloring requires at least two colors")
    weights = np.zeros((len(NODE_IDS), len(NODE_IDS)), dtype=np.int64)
    for case in cases:
        scores = np.asarray(case["scores"], dtype=np.float64)
        for current in scores:
            nodes = np.flatnonzero(current >= threshold)
            if nodes.size == 0:
                continue
            for offset, source in enumerate(nodes):
                for target in nodes[offset + 1 :]:
                    weights[source, target] += 1
                    weights[target, source] += 1
            break
    order = sorted(
        range(len(NODE_IDS)), key=lambda node: (-int(weights[node].sum()), node)
    )
    assigned: dict[int, int] = {}
    occupancy = [0] * color_count
    for node in order:
        costs = [
            (
                sum(
                    int(weights[node, other])
                    for other, other_color in assigned.items()
                    if other_color == color
                ),
                occupancy[color],
                color,
            )
            for color in range(color_count)
        ]
        selected = min(costs)[2]
        assigned[node] = selected
        occupancy[selected] += 1
    return tuple(assigned[node] for node in range(len(NODE_IDS)))


def _timer_block(schedule: Mapping[int, list[int]], window_slots: int) -> dict[str, Any]:
    attempts = collisions = collision_attempts = 0
    success_slot: int | None = None
    winner: int | None = None
    for slot, nodes in sorted(schedule.items()):
        attempts += len(nodes)
        if len(nodes) == 1:
            success_slot, winner = int(slot), int(nodes[0])
            break
        collisions += 1
        collision_attempts += len(nodes)
    sensor_listen = suppressed = peer_overhears = 0
    for slot, nodes in schedule.items():
        for _ in nodes:
            if success_slot is not None and slot > success_slot:
                sensor_listen += success_slot + 1
                suppressed += 1
                peer_overhears += 1
            else:
                sensor_listen += slot
    return {
        "attempts": attempts,
        "collisions": collisions,
        "collision_attempts": collision_attempts,
        "success_slot": success_slot,
        "winner": winner,
        "sink_listen": success_slot + 1 if success_slot is not None else window_slots,
        "sensor_listen": sensor_listen,
        "suppressed": suppressed,
        "peer_overhears": peer_overhears,
    }


def evaluate_color_case(
    row: Mapping[str, Any],
    schedule: ColorSchedule,
    config: Mapping[str, Any],
    *,
    candidate_threshold: float,
    network_seed: int,
) -> dict[str, Any]:
    scores = np.asarray(row["scores"], dtype=np.float64)
    if scores.ndim != 2 or scores.shape[1] != len(NODE_IDS) or not np.all(np.isfinite(scores)):
        raise ValueError("invalid Örebro spatial-contention score matrix")
    transport = config["transport"]
    counters = {field: 0 for field in (
        "attempted_reports", "delivered_reports", "tx_frame_bytes",
        "sink_rx_frame_bytes", "ack_tx_frame_bytes", "ack_rx_frame_bytes",
        "peer_overhear_rx_frame_bytes", "sink_listen_slots", "sensor_listen_slots",
        "collision_slots", "collided_tx_attempts", "suppressed_reports",
    )}
    first: int | None = None
    first_slot: int | None = None
    start = int(row["monitoring_start_block"])
    for relative_block, current in enumerate(scores):
        slots: dict[int, list[int]] = {}
        for value in np.flatnonzero(current >= candidate_threshold):
            node = int(value)
            slots.setdefault(schedule.node_colors[node], []).append(node)
        block = _timer_block(slots, schedule.color_count)
        attempts = int(block["attempts"])
        delivered = int(block["success_slot"] is not None)
        counters["attempted_reports"] += attempts
        counters["delivered_reports"] += delivered
        counters["tx_frame_bytes"] += attempts * int(transport["alarm_frame_bytes"])
        counters["sink_rx_frame_bytes"] += delivered * int(transport["alarm_frame_bytes"])
        counters["ack_tx_frame_bytes"] += delivered * int(transport["ack_frame_bytes"])
        counters["ack_rx_frame_bytes"] += delivered * int(transport["ack_frame_bytes"])
        counters["peer_overhear_rx_frame_bytes"] += int(block["peer_overhears"]) * int(
            transport["alarm_frame_bytes"]
        )
        counters["sink_listen_slots"] += int(block["sink_listen"])
        counters["sensor_listen_slots"] += int(block["sensor_listen"])
        counters["collision_slots"] += int(block["collisions"])
        counters["collided_tx_attempts"] += int(block["collision_attempts"])
        counters["suppressed_reports"] += int(block["suppressed"])
        if delivered:
            first = relative_block
            first_slot = int(block["success_slot"])
            break
    release_offset = 20 - start
    false_alarm = first is not None and first < release_offset
    miss = first is None
    delay = None if false_alarm or miss else float((start + first + 1 - 20) * 30)
    return {
        "experiment_id": int(row["experiment_id"]),
        "monitoring_start_block": start,
        "network_seed": int(network_seed),
        "mechanism": schedule.identity,
        "first_alarm_relative_block": first,
        "first_alarm_slot": first_slot,
        "false_alarm": bool(false_alarm),
        "miss": bool(miss),
        "detection_delay_s": delay,
        "decision_loss_s": 1230.0 if false_alarm or miss else delay,
        "attempted_payload_bytes": counters["attempted_reports"]
        * int(transport["alarm_payload_bytes"]),
        "delivered_payload_bytes": counters["delivered_reports"]
        * int(transport["alarm_payload_bytes"]),
        "alarm_transport_latency_us": (
            None
            if first_slot is None
            else (first_slot + 1) * int(transport["slot_duration_us"])
        ),
        "feature_trace_sha256": row["feature_trace_sha256"],
        **counters,
    }


def _resource_proxy(aggregate: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, float]:
    transport = config["transport"]
    proxy = config["resource_proxy"]
    byte_airtime_us = 8.0e6 / float(transport["phy_rate_bits_per_second"])
    data_tx_us = float(aggregate["tx_frame_bytes"]) * byte_airtime_us
    ack_tx_us = float(aggregate["ack_tx_frame_bytes"]) * byte_airtime_us
    ack_rx_us = float(aggregate["ack_rx_frame_bytes"]) * byte_airtime_us
    listen_us = float(
        aggregate["sink_listen_slots"] + aggregate["sensor_listen_slots"]
    ) * float(transport["slot_duration_us"])
    tx_charge = (data_tx_us + ack_tx_us) * float(proxy["tx_0dbm_current_mA"])
    rx_charge = (listen_us + ack_rx_us) * float(proxy["rx_current_mA"])
    charge = tx_charge + rx_charge
    return {
        "data_tx_airtime_us": data_tx_us,
        "ack_tx_airtime_us": ack_tx_us,
        "ack_rx_airtime_us": ack_rx_us,
        "rx_listen_window_us": listen_us,
        "datasheet_tx_charge_nC": tx_charge,
        "datasheet_rx_charge_nC": rx_charge,
        "datasheet_radio_charge_nC": charge,
        "datasheet_radio_energy_proxy_uJ": (
            charge * float(proxy["supply_voltage_V"]) / 1000.0
        ),
    }


def _aggregate(rows: Iterable[Mapping[str, Any]], config: Mapping[str, Any]) -> dict[str, Any]:
    aggregate = aggregate_protocol_rows(rows)
    return {**aggregate, **_resource_proxy(aggregate, config)}


def _color_arm(
    cases: list[dict[str, Any]], schedule: ColorSchedule, config: Mapping[str, Any],
    network_seeds: Iterable[int],
) -> dict[str, Any]:
    rows = [
        evaluate_color_case(
            case, schedule, config,
            candidate_threshold=float(config["parent"]["candidate_threshold"]),
            network_seed=int(seed),
        )
        for case in cases
        for seed in network_seeds
    ]
    return _arm_record(schedule.identity, rows, config, {
        "kind": schedule.name,
        "color_count": schedule.color_count,
        "slot_phase": schedule.slot_phase,
        "node_colors": list(schedule.node_colors),
        "mapping_sha256": schedule.mapping_sha256,
    })


def _control_arm(
    cases: list[dict[str, Any]], spec: SuppressionSpec, config: Mapping[str, Any],
    network_seeds: Iterable[int],
) -> dict[str, Any]:
    parent = config["parent"]
    protocol_config = {**config, "mechanisms": {
        "unique_priority_ratio_edges_descending": [64.0, 16.0, 8.0, 4.0, 2.0, 1.0]
    }}
    rows = [
        evaluate_protocol_case(
            case, spec, protocol_config,
            candidate_threshold=float(parent["candidate_threshold"]),
            static_nodes=tuple(int(node) for node in parent["static_nodes"]),
            static_threshold=float(parent["static_threshold"]),
            round_robin_threshold=float(parent["round_robin_threshold"]),
            network_seed=int(seed),
        )
        for case in cases
        for seed in network_seeds
    ]
    return _arm_record(spec.identity, rows, config, {
        "kind": spec.kind,
        "window_slots": spec.window_slots,
        "score_exponent": spec.score_exponent,
        "threshold_multiplier": spec.threshold_multiplier,
    })


def _arm_record(
    identity: str, rows: list[dict[str, Any]], config: Mapping[str, Any], spec: dict[str, Any]
) -> dict[str, Any]:
    by_experiment = []
    for experiment_id in sorted({int(row["experiment_id"]) for row in rows}):
        selected = [row for row in rows if row["experiment_id"] == experiment_id]
        by_experiment.append({"experiment_id": experiment_id, **_aggregate(selected, config)})
    return {
        "identity": identity,
        "spec": spec,
        "aggregate": _aggregate(rows, config),
        "by_experiment": by_experiment,
        "case_rows": rows,
    }


def _gate(
    candidate: Mapping[str, Any], reference: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any]:
    candidate_keys = {
        (
            row["experiment_id"], row["monitoring_start_block"],
            row["network_seed"], row["feature_trace_sha256"],
        )
        for row in candidate["case_rows"]
    }
    reference_keys = {
        (
            row["experiment_id"], row["monitoring_start_block"],
            row["network_seed"], row["feature_trace_sha256"],
        )
        for row in reference["case_rows"]
    }
    if candidate_keys != reference_keys or len(candidate["case_rows"]) != len(reference["case_rows"]):
        raise ValueError("Örebro spatial-contention arms are not paired")
    cand, ref = candidate["aggregate"], reference["aggregate"]
    gain = float((ref["mean_decision_loss_s"] - cand["mean_decision_loss_s"]) / ref["mean_decision_loss_s"])
    ref_by = {row["experiment_id"]: row for row in reference["by_experiment"]}
    by_experiment = [
        {
            "experiment_id": row["experiment_id"],
            "gain": float(
                (ref_by[row["experiment_id"]]["mean_decision_loss_s"] - row["mean_decision_loss_s"])
                / ref_by[row["experiment_id"]]["mean_decision_loss_s"]
            ),
        }
        for row in candidate["by_experiment"]
    ]
    gate = config["gate"]
    task_pass = bool(
        gain >= float(gate["minimum_mean_task_gain_vs_fixed_static"])
        and sum(row["gain"] > 0.0 for row in by_experiment)
        >= int(gate["minimum_positive_validation_experiments"])
        and cand["false_alarm_rate"] <= ref["false_alarm_rate"]
        and cand["miss_rate"] <= ref["miss_rate"]
    )
    payload_pass = cand["attempted_payload_bytes"] <= ref["attempted_payload_bytes"]
    latency_pass = cand["maximum_alarm_transport_latency_us"] <= ref["maximum_alarm_transport_latency_us"]
    charge_pass = cand["datasheet_radio_charge_nC"] <= ref["datasheet_radio_charge_nC"]
    axes = gate["separately_reported_non_gating_axes"]
    axis_pass = {axis: cand[axis] <= ref[axis] for axis in axes}
    overall = bool(task_pass and payload_pass and latency_pass and charge_pass)
    return {
        "candidate": candidate["identity"],
        "reference": reference["identity"],
        "mean_task_gain": gain,
        "by_experiment_task_gain": by_experiment,
        "task_gate_pass": task_pass,
        "payload_gate_pass": bool(payload_pass),
        "latency_gate_pass": bool(latency_pass),
        "datasheet_radio_charge_gate_pass": bool(charge_pass),
        "separate_axis_nonincrease": axis_pass,
        "all_separate_axes_nonincrease": bool(all(axis_pass.values())),
        "exploratory_promotion_gate_pass": overall,
        "decision": "PASS_EXPLORATORY" if overall else "STOP",
    }


def _detector() -> DetectorSpec:
    return DetectorSpec("population_variance", 0.0, "causal_exponential_trend", 0.5)


def _cases(
    experiments: Mapping[int, Any], ids: Iterable[int], detector_config: Mapping[str, Any]
) -> list[dict[str, Any]]:
    return _case_scores(experiments, ids, _detector(), detector_config)


def run_orebro_release_spatial_contention(
    data: Orebro3DSENData,
    config: Mapping[str, Any],
    suppression_config: Mapping[str, Any],
    detector_config: Mapping[str, Any],
) -> dict[str, Any]:
    if config["schema"] != SCHEMA:
        raise ValueError("wrong Örebro spatial-contention schema")
    experiments = {item.condition.experiment_id: item for item in data.experiments}
    split = config["split"]
    opened = set(split["train_experiments"]) | set(split["data_quality_stress_experiments"]) | set(split["consumed_validation_experiments"])
    if set(experiments) != opened or set(data.unopened_experiment_ids) != {4, 10}:
        raise ValueError("Örebro spatial-contention matrix received the wrong partition")
    if suppression_config["parent"]["selected_detector"] != _detector().identity:
        raise ValueError("Örebro spatial-contention detector identity changed")
    train_cases = _cases(experiments, split["train_experiments"], detector_config)
    validation_cases = _cases(experiments, split["consumed_validation_experiments"], detector_config)
    threshold = fit_zero_false_threshold(train_cases, detector_config, mode="all_node_local_first_crossing_alarm")
    static_nodes, static_threshold, _, _ = _greedy_static_nodes(train_cases, detector_config)
    round_threshold = fit_zero_false_threshold(train_cases, detector_config, mode="deterministic_round_robin_k_current_score")
    parent = config["parent"]
    if threshold != parent["candidate_threshold"] or list(static_nodes) != parent["static_nodes"] or static_threshold != parent["static_threshold"] or round_threshold != parent["round_robin_threshold"]:
        raise ValueError("Örebro spatial-contention parent decision does not reproduce")
    mechanism = config["mechanisms"]
    nominal = [
        ColorSchedule(
            "nominal_grid_color", count,
            cyclic_slot_phase(nominal_grid_colors(count), count, phase),
            slot_phase=phase,
        )
        for count in mechanism["nominal_grid_color_counts"]
        for phase in range(count)
    ]
    hashed = [
        ColorSchedule("public_hash_color", count, public_hash_colors(count))
        for count in mechanism["public_hash_color_counts"]
    ]
    fitted = [
        ColorSchedule(
            "train_first_crossing_color", count,
            fit_first_crossing_colors(train_cases, threshold, count),
        )
        for count in mechanism["train_cocrossing_color_counts"]
    ]
    train_seeds = tuple(int(seed) for seed in config["transport"]["train_network_seeds"])
    validation_seeds = tuple(int(seed) for seed in config["transport"]["validation_network_seeds"])
    train_arms = [_color_arm(train_cases, spec, config, train_seeds) for spec in (*nominal, *hashed, *fitted)]
    train_nominal = [row for row in train_arms if row["spec"]["kind"] == "nominal_grid_color"]
    selected = min(train_nominal, key=lambda row: (
        row["aggregate"]["mean_decision_loss_s"], row["aggregate"]["false_alarm_rate"],
        row["aggregate"]["miss_rate"], row["aggregate"]["attempted_payload_bytes"],
        row["aggregate"]["datasheet_radio_charge_nC"],
        row["aggregate"]["maximum_alarm_transport_latency_us"], row["identity"],
    ))
    schedules = {spec.identity: spec for spec in (*nominal, *hashed, *fitted)}
    validation_colors = [_color_arm(validation_cases, spec, config, validation_seeds) for spec in (*nominal, *hashed, *fitted)]
    control_specs = (
        SuppressionSpec("weighted_backoff", "weighted_backoff", 8, score_exponent=0.0),
        SuppressionSpec("unique_priority_timer", "unique_priority_timer", 162),
        SuppressionSpec("fixed_train_static_unique_slots", "static", 4),
    )
    validation_controls = [
        _control_arm(validation_cases, spec, config, validation_seeds)
        for spec in control_specs
    ]
    reference = next(row for row in validation_controls if row["spec"]["kind"] == "static")
    gates = [_gate(row, reference, config) for row in validation_colors]
    selected_validation = next(row for row in validation_colors if row["identity"] == selected["identity"])
    selected_gate = next(row for row in gates if row["candidate"] == selected["identity"])
    selected_count_phase_gates = [
        gate_row
        for arm, gate_row in zip(validation_colors, gates, strict=True)
        if arm["spec"]["kind"] == "nominal_grid_color"
        and arm["spec"]["color_count"] == selected["spec"]["color_count"]
    ]
    all_selected_count_phases_pass = all(
        row["exploratory_promotion_gate_pass"] for row in selected_count_phase_gates
    )
    stress_cases = _cases(experiments, split["data_quality_stress_experiments"], detector_config)
    stress = _color_arm(stress_cases, schedules[selected["identity"]], config, validation_seeds)
    decision = (
        "PROMOTE_NOMINAL_SPATIAL_COLORING_TO_FRESH_CONFIRMATION_DESIGN"
        if selected_gate["exploratory_promotion_gate_pass"]
        and all_selected_count_phases_pass
        else "REWORK_SPATIAL_CONTENTION_AFTER_PAIRED_ROOT_CAUSE"
    )
    return {
        "schema": SCHEMA,
        "decision": decision,
        "train_parallel_screen": {
            "arms": train_arms,
            "selected_nominal_grid": selected["identity"],
        },
        "consumed_validation": {
            "color_arms": validation_colors,
            "controls": validation_controls,
            "gates": gates,
            "selected_nominal_grid": selected_validation["identity"],
            "selected_gate": selected_gate,
            "selected_color_count_phase_robustness": {
                "color_count": selected["spec"]["color_count"],
                "phase_count": len(selected_count_phase_gates),
                "all_phases_pass": all_selected_count_phases_pass,
                "gates": selected_count_phase_gates,
            },
        },
        "data_quality_stress": {
            "used_for_selection_or_gate": False,
            "arm": stress,
        },
        "resource_interpretation": {
            "existing_project_ppk2_radio_included": False,
            "inspected_project_evidence_ids": config["project_measurement_audit"][
                "inspected_evidence_ids"
            ],
            "datasheet_proxy_used": True,
            "datasheet_proxy_is_measured_energy": False,
            "all_raw_protocol_axes_retained": True,
            "separate_axis_zero_peer_listen_reference_is_not_primary_gate": True,
        },
        "replication_interpretation": {
            "train_source_experiments": len(split["train_experiments"]),
            "validation_source_experiments": len(split["consumed_validation_experiments"]),
            "train_detector_case_rows": len(train_cases),
            "validation_detector_case_rows": len(validation_cases),
            "network_seed_repetitions": len(validation_seeds),
            "color_and_static_protocol_rows_are_seed_invariant": True,
            "network_seed_repetitions_are_not_independent_task_units": True,
            "statistical_interval_claim": False,
        },
        "claim_boundary": (
            "Post-consumed-validation analytic single-hop development evidence using nominal "
            "grid structure and an official-current proxy. Not measured radio, energy, "
            "homogeneous raw sensors, active sensing, role, deployment, firmware or hardware."
        ),
    }


__all__ = [
    "ColorSchedule",
    "cyclic_slot_phase",
    "evaluate_color_case",
    "fit_first_crossing_colors",
    "nominal_grid_colors",
    "public_hash_colors",
    "run_orebro_release_spatial_contention",
]
