"""Paired aggregate-link mechanisms for corrected Intel temperature traces."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.intel_directed_link import (
    AggregatePacket,
    DirectedDataTree,
    PUBLIC_AGGREGATE_SCOPE,
    SelectedPrrMatrix,
    build_directed_data_tree,
    simulate_directed_aggregate,
)
from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_event_attribution import (
    ActionStep,
    ActionTrace,
    DecodedTrace,
    REFERENCE_SELECTORS,
    decode_action_trace,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel


@dataclass(frozen=True)
class LinkMechanism:
    id: str
    source_trace_id: str
    decoder: str
    silence_mode: str
    max_retries: int
    reliable: bool
    fixed_silence_slots: bool
    admission_eligible: bool
    diagnostic_class: str

    def __post_init__(self) -> None:
        if (
            not self.id
            or not self.source_trace_id
            or self.decoder not in {"full", "diagonal"}
            or self.silence_mode not in {
                "received", "naive", "loss_weighted", "privileged_true_silence"
            }
            or self.max_retries not in {0, 1}
            or self.fixed_silence_slots != (self.silence_mode != "received")
            or self.reliable and self.silence_mode != "privileged_true_silence"
            or self.admission_eligible and self.diagnostic_class != "deployable_sensitivity"
        ):
            raise ValueError("Intel link mechanism is invalid")


def reference_mechanisms() -> tuple[LinkMechanism, ...]:
    return tuple(
        LinkMechanism(
            id=f"{selector}__ack_retry{retry}__{decoder}_received",
            source_trace_id=selector,
            decoder=decoder,
            silence_mode="received",
            max_retries=retry,
            reliable=False,
            fixed_silence_slots=False,
            admission_eligible=selector not in {
                "covariance_available_k4", "age_available_k4"
            },
            diagnostic_class=(
                "deployable_sensitivity"
                if selector not in {"covariance_available_k4", "age_available_k4"}
                else "privileged_current_availability_reference"
            ),
        )
        for selector in REFERENCE_SELECTORS
        for retry in (0, 1)
        for decoder in ("full", "diagonal")
    )


def event_mechanisms() -> tuple[LinkMechanism, ...]:
    rows = [
        LinkMechanism(
            "event_r20__reliable_true_silence_ceiling",
            "event_r20",
            "full", "privileged_true_silence", 0, True, True, False,
            "lossless_information_ceiling",
        ),
        LinkMechanism(
            "event_r20__lossy_naive_silence_negative",
            "event_r20",
            "full", "naive", 0, False, True, False,
            "incorrect_silence_negative_control",
        ),
        LinkMechanism(
            "event_r20__loss_weighted_silence_retry0",
            "event_r20",
            "full", "loss_weighted", 0, False, True, True,
            "deployable_sensitivity",
        ),
        LinkMechanism(
            "event_r20__loss_weighted_silence_retry1",
            "event_r20",
            "full", "loss_weighted", 1, False, True, True,
            "deployable_sensitivity",
        ),
        LinkMechanism(
            "event_r20__privileged_loss_label_ceiling",
            "event_r20",
            "full", "privileged_true_silence", 1, False, True, False,
            "hidden_loss_label_ceiling",
        ),
    ]
    rows.extend(
        LinkMechanism(
            id=f"event_r20__received_retry{retry}__{decoder}",
            source_trace_id="event_r20",
            decoder=decoder,
            silence_mode="received",
            max_retries=retry,
            reliable=False,
            fixed_silence_slots=False,
            admission_eligible=True,
            diagnostic_class="deployable_sensitivity",
        )
        for retry in (0, 1)
        for decoder in ("full", "diagonal")
    )
    rows.extend(
        LinkMechanism(
            id=f"event_r20_hb{heartbeat}__received_retry1__{decoder}",
            source_trace_id=f"event_r20_hb{heartbeat}",
            decoder=decoder,
            silence_mode="received",
            max_retries=1,
            reliable=False,
            fixed_silence_slots=False,
            admission_eligible=True,
            diagnostic_class="deployable_sensitivity",
        )
        for heartbeat in (4, 8, 12)
        for decoder in ("full", "diagonal")
    )
    rows.extend(
        LinkMechanism(
            id=f"event_r20_etx_penalty__received_retry{retry}__{decoder}",
            source_trace_id="event_r20_etx_penalty",
            decoder=decoder,
            silence_mode="received",
            max_retries=retry,
            reliable=False,
            fixed_silence_slots=False,
            admission_eligible=True,
            diagnostic_class="deployable_sensitivity",
        )
        for retry in (0, 1)
        for decoder in ("full", "diagonal")
    )
    return tuple(rows)


def choose_etx_tree(
    matrix: SelectedPrrMatrix,
    *,
    min_prr: float,
    max_hops: int,
) -> DirectedDataTree:
    """Select a root by total ETX, worst ETX, depth, then canonical node ID."""

    candidates = []
    for root in matrix.node_ids:
        try:
            tree = build_directed_data_tree(
                matrix, root=root, min_prr=min_prr, max_hops=max_hops
            )
        except ValueError:
            continue
        candidates.append((
            sum(path.bidirectional_etx for path in tree.paths),
            max(path.bidirectional_etx for path in tree.paths),
            tree.maximum_hops,
            matrix.node_ids.index(root),
            tree,
        ))
    if not candidates:
        raise ValueError("no Intel aggregate-PRR root reaches every selected node")
    return min(candidates, key=lambda row: row[:-1])[-1]


def _reliable_copy(tree: DirectedDataTree) -> DirectedDataTree:
    indices = {node: index for index, node in enumerate(tree.matrix.node_ids)}
    probabilities: list[list[float | None]] = [
        [None for _ in tree.matrix.node_ids] for _ in tree.matrix.node_ids
    ]
    for child, parent in tree.parent_edges:
        probabilities[indices[child]][indices[parent]] = 1.0
        probabilities[indices[parent]][indices[child]] = 1.0
    matrix = SelectedPrrMatrix(
        tree.matrix.node_ids,
        tuple(tuple(row) for row in probabilities),
        PUBLIC_AGGREGATE_SCOPE,
    )
    reliable = build_directed_data_tree(
        matrix, root=tree.root, min_prr=1.0, max_hops=tree.max_hops
    )
    if tuple(path.nodes for path in reliable.paths) != tuple(path.nodes for path in tree.paths):
        raise AssertionError("reliable Intel tree changed the fixed paths")
    return reliable


def _receiver_prior(
    trace: ActionTrace,
    normalized: np.ndarray,
    model: IntelEventModel,
    delivered: Mapping[int, set[int]],
    root_index: int,
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Build only the sink cache visible from prior delivered reports."""

    cache = np.full(model.node_count, np.nan)
    last_report = np.full(model.node_count, -1, dtype=np.int64)
    known_rows, center_rows = [], []
    for step in trace.steps:
        age = step.ordinal - last_report
        known = np.isfinite(cache)
        centers = model.local_center(np.nan_to_num(cache), np.maximum(age, 0))
        known_rows.append(known.copy())
        center_rows.append(centers.copy())
        visible = set(delivered[step.ordinal])
        if root_index in step.selected:
            visible.add(root_index)
        selected = np.asarray(sorted(visible), dtype=np.int64)
        cache[selected] = normalized[step.current_step, selected]
        last_report[selected] = step.ordinal
    return tuple(known_rows), tuple(center_rows)


@dataclass(frozen=True)
class LinkMechanismRun:
    summary: Mapping[str, object]
    decoded: DecodedTrace

    def __post_init__(self) -> None:
        if not isinstance(self.decoded, DecodedTrace) or not self.summary:
            raise ValueError("Intel link mechanism run is invalid")


def _path_data_probability(
    tree: DirectedDataTree,
    source: str,
    max_retries: int,
) -> float:
    probability = 1.0
    path = tree.path_for(source).nodes
    for left, right in zip(path, path[1:]):
        link = tree.matrix.probability(left, right)
        if link is None:
            raise ValueError("Intel tree contains an unmeasured data probability")
        probability *= 1.0 - (1.0 - link) ** (max_retries + 1)
    return probability


def _loss_weighted_noise(
    *,
    threshold: float,
    residual_variance: float,
    measurement_variance: float,
    availability: float,
    delivery_probability: float,
) -> float:
    """Moment-match no-reception under unavailable/non-event/lost-event causes."""

    radius = math.sqrt(threshold)
    density = math.exp(-0.5 * radius * radius) / math.sqrt(2.0 * math.pi)
    normal_cdf = 0.5 * (1.0 + math.erf(radius / math.sqrt(2.0)))
    non_event_probability = max(2.0 * normal_cdf - 1.0, 1.0e-12)
    event_probability = max(1.0 - non_event_probability, 1.0e-12)
    non_event_variance = residual_variance * max(
        1.0 - 2.0 * radius * density / non_event_probability, 1.0e-9
    )
    event_variance = residual_variance * (
        1.0 + radius * density / max(1.0 - normal_cdf, 1.0e-12)
    )
    weights = (
        (1.0 - availability, residual_variance),
        (availability * non_event_probability, non_event_variance),
        (
            availability * event_probability * (1.0 - delivery_probability),
            event_variance,
        ),
    )
    denominator = sum(weight for weight, _ in weights)
    if denominator <= 0:
        raise ValueError("Intel loss-weighted silence has zero no-reception probability")
    conditional_variance = sum(weight * variance for weight, variance in weights) / denominator
    return float(measurement_variance + conditional_variance)


def _packets(
    trace: ActionTrace,
    node_ids: Sequence[str],
    root: str,
    *,
    payload_bytes: int,
) -> tuple[AggregatePacket, ...]:
    packets = []
    for step in trace.steps:
        for node in step.selected:
            source = str(node_ids[node])
            if source != root:
                packets.append(AggregatePacket(
                    step.current_step, "temperature_measurement", source, payload_bytes
                ))
    return tuple(packets)


def _transport_action_hash(packets: Sequence[AggregatePacket]) -> str:
    raw = json.dumps(
        [packet.semantic_key for packet in packets],
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(raw).hexdigest()


def run_link_mechanism(
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    calibration: TriggerCalibration,
    source_trace: ActionTrace,
    source_trace_id: str,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    fit_availability: np.ndarray,
    mechanism: LinkMechanism,
    transport_seed: int,
    outcome_namespace: str,
    payload_bytes: int,
    frame_overhead_bytes: int,
    ack_bytes: int,
    bitrate_bps: int,
    propagation_delay_us: int,
    ack_turnaround_us: int,
    retry_backoff_us: int,
    deadline_us: int,
    block_steps: int,
    transport_key_schema: str = "path_hop_v1",
) -> LinkMechanismRun:
    """Apply one paired transport/decoder mechanism to a frozen source trace."""

    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    availability = np.asarray(fit_availability, dtype=np.float64)
    if (
        values.ndim != 2
        or mask.shape != values.shape
        or not node_ids
        or values.shape[1] != len(node_ids)
        or availability.shape != (model.node_count,)
        or np.any((availability < 0) | (availability > 1))
        or source_trace_id != mechanism.source_trace_id
        or mechanism.id.startswith("event_r20") != source_trace.selector.startswith("event_r20")
        or deadline_us <= 0
        or transport_key_schema not in {"path_hop_v1", "edge_v2"}
    ):
        raise ValueError("Intel link mechanism inputs are invalid")
    active_tree = _reliable_copy(tree) if mechanism.reliable else tree
    packets = _packets(source_trace, node_ids, tree.root, payload_bytes=payload_bytes)
    simulator = (
        simulate_directed_aggregate
        if transport_key_schema == "path_hop_v1"
        else simulate_directed_aggregate_v2
    )
    simulation = simulator(
        active_tree,
        packets,
        transport_seed=transport_seed,
        max_retries=mechanism.max_retries,
        frame_overhead_bytes=frame_overhead_bytes,
        ack_bytes=ack_bytes,
        bitrate_bps=bitrate_bps,
        propagation_delay_us=propagation_delay_us,
        ack_turnaround_us=ack_turnaround_us,
        retry_backoff_us=retry_backoff_us,
        outcome_namespace=outcome_namespace,
    )
    index_for_id = {str(node): index for index, node in enumerate(node_ids)}
    delivered: dict[int, set[int]] = {step.ordinal: set() for step in source_trace.steps}
    censored_latency = []
    deadline_failures = late_packets = 0
    source_requested: dict[str, int] = {}
    source_failures: dict[str, int] = {}
    interaction_edges: dict[tuple[str, str], int] = {}
    hop_bursts: dict[int, int] = {}
    ordinal_for_step = {step.current_step: step.ordinal for step in source_trace.steps}
    for outcome in simulation.outcomes:
        source_requested[outcome.packet.source] = (
            source_requested.get(outcome.packet.source, 0) + 1
        )
        on_time = (
            outcome.delivered
            and outcome.latency_us is not None
            and outcome.latency_us <= deadline_us
        )
        if on_time:
            delivered[ordinal_for_step[outcome.packet.logical_step]].add(
                index_for_id[outcome.packet.source]
            )
            censored_latency.append(int(outcome.latency_us))
        else:
            deadline_failures += 1
            source_failures[outcome.packet.source] = (
                source_failures.get(outcome.packet.source, 0) + 1
            )
            late_packets += int(outcome.delivered)
            censored_latency.append(deadline_us + 1)
        for hop in outcome.hops:
            hop_bursts[outcome.packet.logical_step] = (
                hop_bursts.get(outcome.packet.logical_step, 0) + len(hop.attempts)
            )
            if hop.delivered:
                edge = (hop.source, hop.destination)
                interaction_edges[edge] = interaction_edges.get(edge, 0) + 1
    normalized = model.normalize(values, mask)
    root_index = index_for_id[tree.root]
    known_rows, center_rows = _receiver_prior(
        source_trace, normalized, model, delivered, root_index
    )
    rate = 0.20
    threshold = calibration.thresholds[rate]
    default_silence_noise = threshold * model.local_residual_variance / 3.0
    decoded_steps = []
    for step, known, centers in zip(source_trace.steps, known_rows, center_rows):
        received = set(delivered[step.ordinal])
        if root_index in step.selected:
            received.add(root_index)
        silent: set[int]
        if mechanism.silence_mode == "received":
            silent = set()
        elif mechanism.silence_mode == "privileged_true_silence":
            silent = set(step.silent)
        else:
            silent = {
                node for node in range(model.node_count)
                if known[node] and node not in received
            }
            if root_index in step.silent:
                silent.add(root_index)
            else:
                silent.discard(root_index)
        silent_nodes = tuple(sorted(silent))
        silent_centers = tuple(float(centers[node]) for node in silent_nodes)
        source_silence = {
            node: (center, noise)
            for node, center, noise in zip(
                step.silent, step.silent_centers, step.silent_noise
            )
        }
        if mechanism.silence_mode == "loss_weighted":
            silent_noise = tuple(
                (
                    float(source_silence[node][1])
                    if node == root_index
                    else _loss_weighted_noise(
                        threshold=threshold,
                        residual_variance=model.local_residual_variance,
                        measurement_variance=float(model.measurement_variance[node]),
                        availability=float(availability[node]),
                        delivery_probability=_path_data_probability(
                            tree, str(node_ids[node]), mechanism.max_retries
                        ),
                    )
                )
                for node in silent_nodes
            )
        elif mechanism.silence_mode == "privileged_true_silence":
            silent_centers = tuple(float(source_silence[node][0]) for node in silent_nodes)
            silent_noise = tuple(float(source_silence[node][1]) for node in silent_nodes)
        else:
            silent_noise = tuple(
                (
                    float(source_silence[node][1])
                    if node == root_index
                    else float(model.measurement_variance[node] + default_silence_noise)
                )
                for node in silent_nodes
            )
        if root_index in silent_nodes and mechanism.silence_mode != "privileged_true_silence":
            centers_list = list(silent_centers)
            centers_list[silent_nodes.index(root_index)] = float(source_silence[root_index][0])
            silent_centers = tuple(centers_list)
        decoded_steps.append(ActionStep(
            ordinal=step.ordinal,
            current_step=step.current_step,
            target_step=step.target_step,
            selected=tuple(sorted(received)),
            silent=silent_nodes,
            silent_centers=silent_centers,
            silent_noise=silent_noise,
        ))
    delivered_trace = ActionTrace(
        selector=source_trace.selector,
        steps=tuple(decoded_steps),
        reports=source_trace.reports,
        steady_reports=source_trace.steady_reports,
        sensing_ops=source_trace.sensing_ops,
        missing_status_frames=source_trace.missing_status_frames,
        availability_probe_frames=source_trace.availability_probe_frames,
        action_sha256=source_trace.action_sha256,
    )
    decoder = f"{mechanism.decoder}_{'received' if mechanism.silence_mode == 'received' else 'silence'}"
    decoded = decode_action_trace(
        values, mask, model, delivered_trace, decoder, block_steps=block_steps
    )
    fixed_listener_units = (
        len(source_trace.steps)
        * 2
        * (mechanism.max_retries + 1)
        * sum(tree.path_for(node).hops for node in tree.matrix.node_ids if node != tree.root)
    )
    transport = asdict(simulation.totals)
    transport.update({
        "requested_network_reports": len(packets),
        "root_local_report_uses": sum(
            root_index in step.selected for step in source_trace.steps
        ),
        "deadline_failures": deadline_failures,
        "late_packets": late_packets,
        "deadline_failure_rate": deadline_failures / max(len(packets), 1),
        "maximum_source_deadline_failure_rate": max((
            source_failures.get(source, 0) / count
            for source, count in source_requested.items()
        ), default=0.0),
        "p95_censored_latency_us": (
            float(np.quantile(censored_latency, 0.95)) if censored_latency else None
        ),
        "listener_opportunity_units": (
            fixed_listener_units
            if mechanism.fixed_silence_slots
            else simulation.totals.hop_attempts + simulation.totals.ack_attempts
        ),
        "link_semantics": simulation.link_semantics,
        "transport_accounting_semantics": simulation.accounting_semantics,
        "fixed_silence_slot_listener_units": (
            fixed_listener_units if mechanism.fixed_silence_slots else 0
        ),
        "hop_attempt_burst_p95": (
            float(np.quantile(tuple(hop_bursts.values()), 0.95)) if hop_bursts else 0.0
        ),
        "hop_attempt_burst_max": max(hop_bursts.values(), default=0),
        "transport_key_schema": transport_key_schema,
        "transport_action_sha256": _transport_action_hash(packets),
        "maximum_per_node": asdict(simulation.maximum_per_node),
        "per_node": [
            {"node_id": row.node_id, **asdict(row.work)} for row in simulation.per_node
        ],
        "interaction_edge_deliveries": [
            {"source": edge[0], "destination": edge[1], "delivered_frames": count}
            for edge, count in sorted(interaction_edges.items())
        ],
    })
    summary = {
        **decoded.summary,
        "mechanism": asdict(mechanism),
        "network": transport,
        "root_node": tree.root,
        "route_maximum_hops": tree.maximum_hops,
        "boundaries": {
            "source_actions_are_open_loop_with_respect_to_transport_feedback": True,
            "aggregate_iid_link_sensitivity_not_native_radio_trace": True,
            "on_time_delivery_only_enters_current_decoder_cut": True,
            "fixed_silence_slots_charge_all_tree_receive_and_ack_opportunities": True,
            "shared_access_listener_units_are_an_optimistic_active_frame_lower_bound": True,
            "loss_weighted_silence_is_a_moment_matched_approximation": True,
            "deployable_silence_centers_use_sink_received_cache_only": True,
            "sender_sink_cache_divergence_is_not_exactly_marginalized": True,
            "per_hop_ack_is_not_end_to_end_source_delivery_feedback": True,
            "transport_key_schema": transport_key_schema,
        },
    }
    return LinkMechanismRun(summary, decoded)


__all__ = [
    "LinkMechanism",
    "LinkMechanismRun",
    "choose_etx_tree",
    "event_mechanisms",
    "reference_mechanisms",
    "run_link_mechanism",
]
