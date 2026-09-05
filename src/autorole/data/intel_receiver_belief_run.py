"""Stepwise Intel receiver-belief scheduling with optional paid block feedback."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Mapping, Sequence

import numpy as np

from autorole.data.intel_block_feedback import (
    BlockFeedbackPacket,
    bitmap_from_indices,
    simulate_block_feedback_broadcast,
)
from autorole.data.intel_directed_control import combine_link_accounting
from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_directed_link import AggregatePacket, DirectedDataTree
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_material_error_age import MaterialTolerance
from autorole.data.intel_receiver_belief import (
    BELIEF_MODES,
    BeliefAttempt,
    ReceiverBelief,
    apply_unobserved_attempt,
    condition_on_block_delivery,
    expected_receiver_age,
    initial_receiver_belief,
    receiver_material_score,
)


@dataclass(frozen=True)
class ReceiverBeliefMechanism:
    id: str
    mode: str
    threshold: float
    maximum_hypotheses: int
    block_feedback_period: int | None = None
    maximum_expected_receiver_age: int | None = None

    def __post_init__(self) -> None:
        if (
            not self.id.startswith("event_r20_receiver_")
            or self.mode not in BELIEF_MODES
            or not math.isfinite(self.threshold) or self.threshold < 0.0
            or type(self.maximum_hypotheses) is not int
            or self.maximum_hypotheses < 2
            or (
                self.maximum_expected_receiver_age is not None
                and (
                    type(self.maximum_expected_receiver_age) is not int
                    or self.maximum_expected_receiver_age < 2
                )
            )
            or (
                self.block_feedback_period is not None
                and (
                    self.mode != "bounded_mixture"
                    or type(self.block_feedback_period) is not int
                    or self.block_feedback_period not in (4, 8)
                )
            )
        ):
            raise ValueError("Intel receiver-belief mechanism is invalid")


@dataclass(frozen=True)
class _PendingBlock:
    available_ordinal: int
    node_index: int
    prior: ReceiverBelief
    attempts: tuple[BeliefAttempt, ...]
    any_delivered: bool


def _transport_options(transport: Mapping[str, object]) -> dict[str, int]:
    return {
        "max_retries": int(transport["max_retries"]),
        "frame_overhead_bytes": int(transport["frame_overhead_bytes"]),
        "ack_bytes": int(transport["ack_frame_bytes"]),
        "bitrate_bps": int(transport["bitrate_bps"]),
        "propagation_delay_us": int(transport["propagation_delay_us"]),
        "ack_turnaround_us": int(transport["ack_turnaround_us"]),
        "retry_backoff_us": int(transport["retry_backoff_us"]),
    }


def _ordered(indices: Sequence[int], length: int) -> np.ndarray:
    rows = np.asarray(tuple(indices), dtype=np.int64)
    if (
        len(rows) < 3 or rows[0] < 0 or rows[-1] >= length
        or np.any(rows[1:] != rows[:-1] + 1)
    ):
        raise ValueError("Intel receiver-belief run interval must be contiguous")
    return rows


def _accounting(row) -> dict[str, int]:
    return {name: int(value) for name, value in asdict(row).items()}


def _trace_hash(steps: Sequence[ActionStep]) -> str:
    digest = hashlib.sha256()
    for step in steps:
        digest.update(json.dumps(step.selected, separators=(",", ":")).encode())
    return digest.hexdigest()


def _verify_upstream_batches(batches, expected: Mapping[str, object], node_ids) -> None:
    combined = combine_link_accounting(node_ids, batches)
    for name, value in _accounting(combined.totals).items():
        if expected[name] != value:
            raise AssertionError(f"receiver-belief upstream replay changed {name}")


def run_receiver_belief_mechanism(
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    indices: Sequence[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    fit_availability: np.ndarray,
    delivery_probabilities: Sequence[float],
    mechanism: ReceiverBeliefMechanism,
    transport_seed: int,
    outcome_namespace: str,
    transport: Mapping[str, object],
    metric_block_steps: int,
    base_event_threshold_multipliers: Sequence[float] | None = None,
    base_heartbeat_max_age: int | None = None,
) -> LinkMechanismRun:
    """Freeze each action before its transport and expose feedback next ordinal."""

    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    nodes = tuple(map(str, node_ids))
    probabilities = np.asarray(tuple(delivery_probabilities), dtype=np.float64)
    availability = np.asarray(fit_availability, dtype=np.float64)
    base_multipliers = (
        None if base_event_threshold_multipliers is None
        else np.asarray(tuple(base_event_threshold_multipliers), dtype=np.float64)
    )
    ordered = _ordered(indices, len(values))
    if (
        values.ndim != 2 or mask.shape != values.shape
        or values.shape[1] != model.node_count or len(nodes) != model.node_count
        or set(nodes) != set(tree.matrix.node_ids)
        or probabilities.shape != (model.node_count,)
        or np.any(~np.isfinite(probabilities))
        or np.any((probabilities <= 0.0) | (probabilities > 1.0))
        or availability.shape != (model.node_count,)
        or np.any(~np.isfinite(availability))
        or not isinstance(mechanism, ReceiverBeliefMechanism)
        or type(transport_seed) is not int or transport_seed < 0
        or not outcome_namespace or metric_block_steps <= 0
        or (
            base_multipliers is not None
            and (
                base_multipliers.shape != (model.node_count,)
                or np.any(~np.isfinite(base_multipliers))
                or np.any(base_multipliers <= 0.0)
            )
        )
        or (
            base_heartbeat_max_age is not None
            and (
                base_multipliers is None
                or type(base_heartbeat_max_age) is not int
                or base_heartbeat_max_age < 2
            )
        )
    ):
        raise ValueError("Intel receiver-belief run inputs are invalid")
    normalized = model.normalize(values, mask)
    root_index = nodes.index(tree.root)
    options = _transport_options(transport)
    deadline = int(transport["deadline_us"])
    payload_bytes = int(transport["measurement_payload_bytes"])
    beliefs = [
        initial_receiver_belief(mechanism.mode, mechanism.maximum_hypotheses)
        for _ in nodes
    ]
    local_cache = np.full(model.node_count, np.nan, dtype=np.float64)
    local_last_attempt = np.full(model.node_count, -1, dtype=np.int64)
    actual_latest = np.full(model.node_count, -1, dtype=np.int64)
    pending: dict[int, list[_PendingBlock]] = {}
    block_priors: list[ReceiverBelief] = []
    block_attempts: list[list[BeliefAttempt]] = [[] for _ in nodes]
    block_delivered = np.zeros(model.node_count, dtype=bool)
    source_steps = []
    data_batches, feedback_batches = [], []
    reports = sensing = first_reports = feedback_applied = 0
    expected_age_samples, actual_age_samples = [], []
    feedback_node_deliveries = feedback_node_opportunities = 0
    feedback_round_latencies = []
    state_digest = hashlib.sha256()
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        for event in pending.pop(ordinal, ()):
            beliefs[event.node_index] = condition_on_block_delivery(
                event.prior, event.attempts, any_delivered=event.any_delivered
            )
            feedback_applied += 1
        period = mechanism.block_feedback_period
        if period is not None and ordinal % period == 0:
            block_priors = list(beliefs)
            block_attempts = [[] for _ in nodes]
            block_delivered[:] = False
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        for node in range(model.node_count):
            if node == root_index:
                continue
            expected_age_samples.append(expected_receiver_age(beliefs[node], ordinal))
            actual_age_samples.append(float(max(ordinal - actual_latest[node], 1)))
        if ordinal == 0:
            selected_mask = current_mask.copy()
            first_reports = int(selected_mask.sum())
        else:
            scores = np.asarray([
                receiver_material_score(
                    beliefs[node], current_normalized=float(normalized[current_step, node]),
                    current_ordinal=ordinal, model=model, tolerance_c=tolerance.value_c,
                ) if current_mask[node] else -1.0
                for node in range(model.node_count)
            ])
            age_due = np.asarray([
                mechanism.maximum_expected_receiver_age is not None
                and expected_receiver_age(beliefs[node], ordinal)
                >= mechanism.maximum_expected_receiver_age
                for node in range(model.node_count)
            ])
            base = np.zeros(model.node_count, dtype=bool)
            if base_multipliers is not None:
                local_age = ordinal - local_last_attempt
                locally_known = current_mask & np.isfinite(local_cache)
                center = model.local_center(
                    np.nan_to_num(local_cache), np.maximum(local_age, 0)
                )
                event_score = np.full(model.node_count, np.inf)
                event_score[locally_known] = (
                    (normalized[current_step, locally_known] - center[locally_known]) ** 2
                    / model.local_residual_variance
                )
                base = current_mask & (
                    (~locally_known)
                    | (
                        event_score
                        >= calibration.thresholds[0.20] * base_multipliers
                    )
                    | (
                        locally_known & (local_age >= base_heartbeat_max_age)
                        if base_heartbeat_max_age is not None
                        else np.zeros(model.node_count, dtype=bool)
                    )
                )
            selected_mask = current_mask & (
                (scores > mechanism.threshold) | age_due | base
            )
        selected_mask[root_index] = current_mask[root_index]
        selected = tuple(map(int, np.flatnonzero(selected_mask)))
        source_steps.append(ActionStep(
            ordinal, int(current_step), int(target_step), selected, (), (), ()
        ))
        reports += len(selected)
        selected_array = np.asarray(selected, dtype=np.int64)
        local_cache[selected_array] = normalized[current_step, selected_array]
        local_last_attempt[selected_array] = ordinal
        packets = tuple(
            AggregatePacket(
                int(current_step), "temperature_measurement", nodes[node], payload_bytes
            )
            for node in selected if node != root_index
        )
        data = simulate_directed_aggregate_v2(
            tree, packets, transport_seed=transport_seed,
            outcome_namespace=outcome_namespace, **options,
        )
        data_batches.append(data)
        on_time = {
            outcome.packet.source for outcome in data.outcomes
            if outcome.delivered and outcome.latency_us is not None
            and outcome.latency_us <= deadline
        }
        for node in selected:
            delivered = node == root_index or nodes[node] in on_time
            if delivered:
                actual_latest[node] = ordinal
                block_delivered[node] = True
            attempt = BeliefAttempt(
                ordinal, float(normalized[current_step, node]),
                float(probabilities[node]),
            )
            beliefs[node] = apply_unobserved_attempt(beliefs[node], attempt)
            if period is not None:
                block_attempts[node].append(attempt)
        if period is not None and (ordinal + 1) % period == 0:
            bitmap = bitmap_from_indices(
                model.node_count, tuple(map(int, np.flatnonzero(block_delivered)))
            )
            packet = BlockFeedbackPacket(
                int(current_step), period, model.node_count, bitmap,
                int(math.ceil(model.node_count / 8)),
            )
            feedback = simulate_block_feedback_broadcast(
                tree, packet, transport_seed=transport_seed,
                outcome_namespace=f"{outcome_namespace}__block_feedback", **options,
            )
            feedback_batches.append(feedback)
            for node, outcome in enumerate(feedback.outcomes):
                if node == root_index:
                    continue
                feedback_node_opportunities += 1
                if (
                    outcome.delivered and outcome.latency_us is not None
                    and outcome.latency_us <= deadline
                ):
                    pending.setdefault(ordinal + 1, []).append(_PendingBlock(
                        ordinal + 1, node, block_priors[node],
                        tuple(block_attempts[node]), packet.delivered_for(node),
                    ))
                    feedback_node_deliveries += 1
                    feedback_round_latencies.append(outcome.latency_us)
        state_digest.update(json.dumps({
            "ordinal": ordinal,
            "selected": selected,
            "expected_age": [expected_receiver_age(row, ordinal) for row in beliefs],
            "pending": sorted(pending),
        }, sort_keys=True, separators=(",", ":")).encode())
    trace = ActionTrace(
        "event_r20", tuple(source_steps), reports, reports - first_reports,
        sensing, 0, 0, _trace_hash(source_steps),
    )
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=trace, source_trace_id="event_r20", tree=tree,
        node_ids=nodes, fit_availability=availability,
        mechanism=LinkMechanism(
            mechanism.id, "event_r20", "diagonal", "received",
            int(transport["max_retries"]), False, False, True,
            "deployable_sensitivity",
        ),
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        payload_bytes=payload_bytes,
        frame_overhead_bytes=int(transport["frame_overhead_bytes"]),
        ack_bytes=int(transport["ack_frame_bytes"]),
        bitrate_bps=int(transport["bitrate_bps"]),
        propagation_delay_us=int(transport["propagation_delay_us"]),
        ack_turnaround_us=int(transport["ack_turnaround_us"]),
        retry_backoff_us=int(transport["retry_backoff_us"]),
        deadline_us=deadline, block_steps=metric_block_steps,
        transport_key_schema="edge_v2",
    )
    _verify_upstream_batches(data_batches, linked.summary["network"], tree.matrix.node_ids)
    combined = combine_link_accounting(
        tree.matrix.node_ids, (*data_batches, *feedback_batches)
    )
    feedback = combine_link_accounting(tree.matrix.node_ids, feedback_batches)
    forward = dict(linked.summary["network"])
    scheduled_feedback = sum(
        row.scheduled_data_listener_units + row.totals.ack_attempts
        for row in feedback_batches
    )
    network = {
        **_accounting(combined.totals),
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
        "transport_action_sha256": forward["transport_action_sha256"],
        "listener_opportunity_units": (
            int(forward["listener_opportunity_units"]) + scheduled_feedback
        ),
        "maximum_per_node": _accounting(combined.maximum_per_node),
        "per_node": [
            {"node_id": row.node_id, **_accounting(row.work)} for row in combined.per_node
        ],
        "forward": forward,
        "feedback": {
            **_accounting(feedback.totals),
            "blocks_generated": len(feedback_batches),
            "node_delivery_opportunities": feedback_node_opportunities,
            "on_time_node_deliveries": feedback_node_deliveries,
            "node_delivery_failure_rate": (
                1.0 - feedback_node_deliveries / feedback_node_opportunities
                if feedback_node_opportunities else None
            ),
            "p95_node_latency_us": (
                float(np.quantile(feedback_round_latencies, 0.95))
                if feedback_round_latencies else None
            ),
            "scheduled_listener_units": scheduled_feedback,
            "active_frame_listener_lower_bound": sum(
                row.active_frame_listener_lower_bound for row in feedback_batches
            ),
        },
    }
    errors = np.asarray(expected_age_samples) - np.asarray(actual_age_samples)
    summary = {
        **linked.summary,
        "mechanism": asdict(mechanism),
        "network": network,
        "receiver_belief": {
            "expected_age_mean": float(np.mean(expected_age_samples)),
            "actual_age_mean": float(np.mean(actual_age_samples)),
            "age_mean_error": float(np.mean(errors)),
            "age_mean_absolute_error": float(np.mean(np.abs(errors))),
            "feedback_updates_applied": feedback_applied,
            "state_sha256": state_digest.hexdigest(),
            "base_event_enabled": base_multipliers is not None,
            "base_heartbeat_max_age": base_heartbeat_max_age,
            "base_event_threshold_multipliers_sha256": (
                hashlib.sha256(json.dumps(
                    list(map(float, base_multipliers)), separators=(",", ":")
                ).encode()).hexdigest()
                if base_multipliers is not None else None
            ),
        },
        "boundaries": {
            **linked.summary["boundaries"],
            "actions_freeze_before_same_step_transport": True,
            "no_ack_belief_uses_only_public_prr_and_own_action_history": True,
            "block_feedback_reports_any_sink_acceptance_not_attempt_identity": True,
            "block_feedback_visible_no_earlier_than_next_ordinal": True,
            "block_feedback_is_one_bitmap_forwarded_once_per_tree_edge": True,
            "feedback_content_never_keys_physical_outcomes": True,
            "actual_delivery_used_only_for_transport_evaluation_and_bitmap_generation": True,
            "optional_base_event_uses_only_own_local_attempt_history": True,
            "aggregate_iid_sensitivity_is_not_native_radio_evidence": True,
        },
    }
    return LinkMechanismRun(summary, linked.decoded)


__all__ = ["ReceiverBeliefMechanism", "run_receiver_belief_mechanism"]
