"""Closed-loop Intel event reporting with paid end-to-end delivery receipts."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.intel_directed_control import (
    DownstreamControlPacket,
    combine_link_accounting,
    simulate_downstream_control,
)
from autorole.data.intel_directed_link import (
    AggregatePacket,
    AggregateSimulationResult,
    DirectedDataTree,
    LinkAccounting,
)
from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel


@dataclass(frozen=True)
class AckAgeMechanism:
    id: str
    refresh_state: str
    max_age: int | None
    generate_receipts: bool
    decoder: str
    silence_mode: str = "received"
    admission_eligible: bool = True
    diagnostic_class: str = "deployable_aggregate_sensitivity"

    def __post_init__(self) -> None:
        if (
            not self.id
            or self.refresh_state not in {"none", "attempt_age", "confirmed_age"}
            or self.decoder not in {"full", "diagonal"}
            or self.silence_mode not in {"received", "loss_weighted"}
            or self.silence_mode == "loss_weighted" and self.decoder != "full"
            or (self.refresh_state == "none") != (self.max_age is None)
            or self.max_age is not None and (type(self.max_age) is not int or self.max_age <= 0)
            or self.refresh_state == "confirmed_age" and not self.generate_receipts
            or self.admission_eligible and self.diagnostic_class != "deployable_aggregate_sensitivity"
        ):
            raise ValueError("Intel ACK-age mechanism is invalid")


@dataclass(frozen=True)
class DeliveryReceipt:
    node_index: int
    generation_step: int
    available_ordinal: int

    def __post_init__(self) -> None:
        if any(type(value) is not int or value < 0 for value in (
            self.node_index, self.generation_step, self.available_ordinal,
        )):
            raise ValueError("delivery receipt identity is invalid")


class DeliveryReceiptInbox:
    """Release physical receipt outcomes only at a later decision ordinal."""

    def __init__(self) -> None:
        self._current_ordinal = -1
        self._pending: dict[int, list[DeliveryReceipt]] = {}

    def begin_ordinal(self, ordinal: int) -> tuple[DeliveryReceipt, ...]:
        if type(ordinal) is not int or ordinal != self._current_ordinal + 1:
            raise ValueError("receipt inbox ordinals must be consecutive")
        self._current_ordinal = ordinal
        return tuple(self._pending.pop(ordinal, ()))

    def schedule_next(self, node_index: int, generation_step: int) -> DeliveryReceipt:
        if self._current_ordinal < 0:
            raise RuntimeError("receipt cannot be scheduled before an ordinal begins")
        receipt = DeliveryReceipt(
            node_index, generation_step, self._current_ordinal + 1
        )
        self._pending.setdefault(receipt.available_ordinal, []).append(receipt)
        return receipt


def ack_age_mechanisms() -> tuple[AckAgeMechanism, ...]:
    rows = []
    for decoder in ("full", "diagonal"):
        rows.extend((
            AckAgeMechanism(f"event_r20_none__{decoder}", "none", None, False, decoder),
            AckAgeMechanism(
                f"event_r20_attempt_h4__{decoder}", "attempt_age", 4, False, decoder
            ),
            AckAgeMechanism(
                f"event_r20_attempt_h4_receipt_cost__{decoder}",
                "attempt_age", 4, True, decoder, admission_eligible=False,
                diagnostic_class="receipt_cost_only_control",
            ),
            AckAgeMechanism(
                f"event_r20_confirmed_h4__{decoder}", "confirmed_age", 4, True, decoder
            ),
            AckAgeMechanism(
                f"event_r20_confirmed_h8__{decoder}", "confirmed_age", 8, True, decoder
            ),
        ))
    rows.append(AckAgeMechanism(
        "event_r20_confirmed_h4__loss_weighted_negative",
        "confirmed_age", 4, True, "full", "loss_weighted", False,
        "moment_matched_loss_negative_control",
    ))
    return tuple(rows)


def _ordered(indices: Sequence[int], length: int) -> np.ndarray:
    result = np.sort(np.asarray(tuple(indices), dtype=np.int64))
    if (
        len(result) < 3 or result[0] < 0 or result[-1] >= length
        or np.any(result[1:] != result[:-1] + 1)
    ):
        raise ValueError("Intel ACK-age interval must be one contiguous slice")
    return result


def _transport_options(config: Mapping[str, object]) -> dict[str, int]:
    return {
        "max_retries": int(config["max_retries"]),
        "frame_overhead_bytes": int(config["frame_overhead_bytes"]),
        "ack_bytes": int(config["ack_frame_bytes"]),
        "bitrate_bps": int(config["bitrate_bps"]),
        "propagation_delay_us": int(config["propagation_delay_us"]),
        "ack_turnaround_us": int(config["ack_turnaround_us"]),
        "retry_backoff_us": int(config["retry_backoff_us"]),
    }


def _trace_hash(steps: Sequence[ActionStep]) -> str:
    digest = hashlib.sha256()
    for step in steps:
        digest.update(json.dumps(step.selected, separators=(",", ":")).encode())
    return digest.hexdigest()


def _accounting_dict(row: LinkAccounting) -> dict[str, int]:
    return {key: int(value) for key, value in asdict(row).items()}


def _network_batches_match(
    batches: Sequence[AggregateSimulationResult], expected: Mapping[str, object]
) -> None:
    combined = combine_link_accounting(
        batches[0].per_node and tuple(row.node_id for row in batches[0].per_node), batches
    )
    for name, value in _accounting_dict(combined.totals).items():
        if expected[name] != value:
            raise AssertionError(f"stepwise and frozen upstream accounting differ: {name}")


def run_ack_age_mechanism(
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    indices: Sequence[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    fit_availability: np.ndarray,
    mechanism: AckAgeMechanism,
    transport_seed: int,
    outcome_namespace: str,
    transport: Mapping[str, object],
    block_steps: int,
) -> LinkMechanismRun:
    """Interleave local actions, upstream delivery, and next-step receipt visibility."""

    values, mask = np.asarray(raw_values, dtype=np.float64), np.asarray(observed, dtype=bool)
    nodes = tuple(map(str, node_ids))
    availability = np.asarray(fit_availability, dtype=np.float64)
    ordered = _ordered(indices, len(values))
    if (
        not isinstance(mechanism, AckAgeMechanism)
        or values.ndim != 2 or mask.shape != values.shape
        or values.shape[1] != model.node_count or len(nodes) != model.node_count
        or set(tree.matrix.node_ids) != set(nodes)
        or tree.root not in nodes or availability.shape != (model.node_count,)
        or np.any(~np.isfinite(availability))
        or np.any((availability < 0) | (availability > 1))
        or block_steps <= 0 or not outcome_namespace
    ):
        raise ValueError("Intel ACK-age run inputs are invalid")
    normalized = model.normalize(values, mask)
    root_index = nodes.index(tree.root)
    threshold = calibration.thresholds[0.20]
    local_cache = np.full(model.node_count, np.nan)
    last_attempt = np.full(model.node_count, -1, dtype=np.int64)
    confirmed = np.full(model.node_count, -1, dtype=np.int64)
    confirmed_known = np.zeros(model.node_count, dtype=bool)
    receipt_inbox = DeliveryReceiptInbox()
    options = _transport_options(transport)
    deadline = int(transport["deadline_us"])
    payload_bytes = int(transport["measurement_payload_bytes"])
    receipt_bytes = int(transport["receipt_payload_bytes"])
    source_steps: list[ActionStep] = []
    data_batches, feedback_batches = [], []
    reports = forced_refreshes = first_reports = 0
    ack_age_samples: list[int] = []
    unknown_samples = 0
    feedback_generated = feedback_on_time = 0
    round_trip_latencies: list[int] = []
    scheduled_primary = scheduled_full_path = 0
    receipt_state_sha = hashlib.sha256()
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        for receipt in receipt_inbox.begin_ordinal(ordinal):
            if receipt.generation_step > confirmed[receipt.node_index]:
                confirmed[receipt.node_index] = receipt.generation_step
                confirmed_known[receipt.node_index] = True
        current_mask = mask[current_step]
        silent_nodes: tuple[int, ...] = ()
        silent_centers: tuple[float, ...] = ()
        silent_noise: tuple[float, ...] = ()
        if ordinal == 0:
            selected = tuple(map(int, np.flatnonzero(current_mask)))
            first_reports = len(selected)
        else:
            attempt_age = ordinal - last_attempt
            known = current_mask & np.isfinite(local_cache)
            centers = model.local_center(np.nan_to_num(local_cache), np.maximum(attempt_age, 0))
            score = np.full(model.node_count, np.inf)
            score[known] = (
                (normalized[current_step, known] - centers[known]) ** 2
                / model.local_residual_variance
            )
            forced = np.zeros(model.node_count, dtype=bool)
            if mechanism.refresh_state == "attempt_age":
                forced = known & (attempt_age >= int(mechanism.max_age))
            elif mechanism.refresh_state == "confirmed_age":
                forced = known & (
                    ~confirmed_known
                    | (int(current_step) - confirmed >= int(mechanism.max_age))
                )
            selected_mask = current_mask & (
                ~known | (score >= threshold) | forced
            )
            selected = tuple(map(int, np.flatnonzero(selected_mask)))
            forced_refreshes += int(np.sum(selected_mask & forced & (score < threshold)))
            silent_nodes = tuple(map(int, np.flatnonzero(known & ~selected_mask)))
            if silent_nodes:
                silent = np.asarray(silent_nodes, dtype=np.int64)
                ages = ordinal - last_attempt[silent]
                silent_centers = tuple(map(float, model.local_center(local_cache[silent], ages)))
                bound = threshold * model.local_residual_variance / 3.0
                silent_noise = tuple(map(float, model.measurement_variance[silent] + bound))
        selected = tuple(sorted(selected))
        selected_array = np.asarray(selected, dtype=np.int64)
        step = ActionStep(
            ordinal, int(current_step), int(target_step), selected,
            silent_nodes, silent_centers, silent_noise,
        )
        source_steps.append(step)
        packets = tuple(
            AggregatePacket(int(current_step), "temperature_measurement", nodes[node], payload_bytes)
            for node in selected if node != root_index
        )
        data = simulate_directed_aggregate_v2(
            tree, packets, transport_seed=transport_seed,
            outcome_namespace=outcome_namespace, **options,
        )
        data_batches.append(data)
        outcomes = {outcome.packet.source: outcome for outcome in data.outcomes}
        receipt_packets = []
        generation_for_target: dict[str, int] = {}
        for node in selected:
            if node == root_index:
                confirmed[node], confirmed_known[node] = int(current_step), True
                continue
            outcome = outcomes[nodes[node]]
            participated = len(outcome.hops)
            if mechanism.generate_receipts:
                scheduled_primary += 2 * (int(transport["max_retries"]) + 1) * participated
                scheduled_full_path += (
                    2 * (int(transport["max_retries"]) + 1) * tree.path_for(nodes[node]).hops
                )
            if (
                mechanism.generate_receipts and outcome.delivered
                and outcome.latency_us is not None and outcome.latency_us <= deadline
            ):
                receipt_packets.append(DownstreamControlPacket(
                    int(current_step), f"delivery_receipt:{nodes[node]}", nodes[node], receipt_bytes
                ))
                generation_for_target[nodes[node]] = int(current_step)
        feedback = simulate_downstream_control(
            tree, receipt_packets, transport_seed=transport_seed,
            outcome_namespace=f"{outcome_namespace}__delivery_receipt", **options,
        )
        feedback_batches.append(feedback)
        feedback_generated += len(receipt_packets)
        for outcome in feedback.outcomes:
            upstream = outcomes[outcome.packet.target]
            round_trip = (
                None if upstream.latency_us is None or outcome.latency_us is None
                else upstream.latency_us + outcome.latency_us
            )
            if outcome.delivered and round_trip is not None and round_trip <= deadline:
                node = nodes.index(outcome.packet.target)
                receipt_inbox.schedule_next(
                    node, generation_for_target[outcome.packet.target]
                )
                feedback_on_time += 1
                round_trip_latencies.append(round_trip)
        local_cache[selected_array] = normalized[current_step, selected_array]
        last_attempt[selected_array] = ordinal
        reports += len(selected)
        for node in range(model.node_count):
            if node == root_index:
                continue
            if confirmed_known[node]:
                ack_age_samples.append(int(current_step) - confirmed[node])
            else:
                unknown_samples += 1
        receipt_state_sha.update(json.dumps({
            "ordinal": ordinal,
            "selected": selected,
            "confirmed": [int(value) for value in confirmed],
            "known": confirmed_known.tolist(),
        }, sort_keys=True, separators=(",", ":")).encode())
    trace = ActionTrace(
        "event_r20", tuple(source_steps), reports, reports - first_reports,
        int(mask[ordered[:-1]].sum()), 0, 0, _trace_hash(source_steps),
    )
    decoder_mechanism = LinkMechanism(
        mechanism.id, "event_r20", mechanism.decoder, mechanism.silence_mode,
        int(transport["max_retries"]),
        False, mechanism.silence_mode != "received", mechanism.admission_eligible,
        (
            "deployable_sensitivity" if mechanism.admission_eligible
            else mechanism.diagnostic_class
        ),
    )
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=trace, source_trace_id="event_r20", tree=tree, node_ids=nodes,
        fit_availability=availability, mechanism=decoder_mechanism,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        payload_bytes=payload_bytes, frame_overhead_bytes=int(transport["frame_overhead_bytes"]),
        ack_bytes=int(transport["ack_frame_bytes"]), bitrate_bps=int(transport["bitrate_bps"]),
        propagation_delay_us=int(transport["propagation_delay_us"]),
        ack_turnaround_us=int(transport["ack_turnaround_us"]),
        retry_backoff_us=int(transport["retry_backoff_us"]), deadline_us=deadline,
        block_steps=block_steps, transport_key_schema="edge_v2",
    )
    _network_batches_match(data_batches, linked.summary["network"])
    combined = combine_link_accounting(tree.matrix.node_ids, (*data_batches, *feedback_batches))
    feedback_combined = combine_link_accounting(tree.matrix.node_ids, feedback_batches)
    forward = dict(linked.summary["network"])
    active_feedback_listener = (
        feedback_combined.totals.hop_attempts + feedback_combined.totals.ack_attempts
    )
    network = {
        **_accounting_dict(combined.totals),
        "requested_network_reports": combined.totals.requested_packets,
        "measurement_requested_network_reports": forward["requested_network_reports"],
        "root_local_report_uses": forward["root_local_report_uses"],
        "deadline_failures": forward["deadline_failures"],
        "late_packets": forward["late_packets"],
        "deadline_failure_rate": forward["deadline_failure_rate"],
        "maximum_source_deadline_failure_rate": forward[
            "maximum_source_deadline_failure_rate"
        ],
        "p95_censored_latency_us": forward["p95_censored_latency_us"],
        "listener_opportunity_units": (
            int(forward["listener_opportunity_units"]) + scheduled_primary
        ),
        "active_frame_listener_lower_bound": (
            int(forward["hop_attempts"])
            + int(forward["ack_attempts"])
            + active_feedback_listener
        ),
        "causal_scheduled_feedback_listener_units": scheduled_primary,
        "full_reverse_path_listener_upper_bound": scheduled_full_path,
        "maximum_per_node": _accounting_dict(combined.maximum_per_node),
        "per_node": [
            {"node_id": row.node_id, **_accounting_dict(row.work)}
            for row in combined.per_node
        ],
        "forward": forward,
        "feedback": {
            **_accounting_dict(feedback_combined.totals),
            "generated_receipts": feedback_generated,
            "on_time_receipts": feedback_on_time,
            "conditional_failure_rate": (
                1.0 - feedback_on_time / feedback_generated if feedback_generated else None
            ),
            "p95_round_trip_confirmation_us": (
                float(np.quantile(round_trip_latencies, 0.95))
                if round_trip_latencies else None
            ),
        },
        "ack_age": {
            "mean": float(np.mean(ack_age_samples)) if ack_age_samples else None,
            "p95": float(np.quantile(ack_age_samples, 0.95)) if ack_age_samples else None,
            "maximum": (
                int(max(ack_age_samples)) if ack_age_samples else None
            ),
            "unknown_fraction": unknown_samples / max(
                unknown_samples + len(ack_age_samples), 1
            ),
            "forced_refreshes": forced_refreshes,
        },
        "receipt_state_sha256": receipt_state_sha.hexdigest(),
    }
    summary = {
        **linked.summary,
        "mechanism": asdict(mechanism),
        "network": network,
        "boundaries": {
            **linked.summary["boundaries"],
            "receipts_confirm_sink_cache_acceptance_not_hop_ack": True,
            "same_step_receipt_never_changes_current_action": True,
            "receipt_visible_no_earlier_than_next_ordinal": True,
            "feedback_follows_exact_reverse_preinstalled_tree_path": True,
            "missing_sensor_cell_emits_no_measurement_or_receipt": True,
            "causal_scheduled_listener_is_primary_not_active_frame_lower_bound": True,
            "no_route_maintenance_queue_collision_native_burst_or_energy_claim": True,
        },
    }
    return LinkMechanismRun(summary, linked.decoded)


__all__ = [
    "AckAgeMechanism",
    "DeliveryReceipt",
    "DeliveryReceiptInbox",
    "ack_age_mechanisms",
    "run_ack_age_mechanism",
]
