"""Paid receipts with a bounded joint receiver-posterior coordinator.

This is a privileged design diagnostic.  A centralized coordinator sees causal
same-cut local measurements and a joint posterior built only from older receipt
observations.  It preserves the H12 per-step report count and scalar expected
forward-work envelope.  The coordinator and dense feedback are not deployable
claims; their purpose is to isolate posterior representation from coordination.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.intel_delivery_receipt_belief import (
    PaidReceiptTransport,
    transport_kwargs,
    validate_receipt_round_trip_bound,
)
from autorole.data.intel_directed_control import (
    DownstreamControlPacket,
    combine_link_accounting,
    simulate_downstream_control,
)
from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_directed_link import (
    AggregatePacket,
    AggregateSimulationResult,
    DirectedDataTree,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_joint_receiver_posterior import (
    JointReceiptObservation,
    JointReceiverPosterior,
    POSTERIOR_RECEIPT_MODES,
    condition_joint_on_measurement,
    condition_joint_on_receipt_round,
    initial_joint_receiver_posterior,
    joint_dynamic_marginal,
    joint_expected_age,
    joint_posterior_sha256,
    predict_joint_receiver_posterior,
)
from autorole.data.intel_load_aware_tree import end_to_end_delivery_probabilities
from autorole.data.intel_paid_delivery_receipt import (
    PaidReceiptStep,
    _accounting,
    _sha,
    _validate_inputs,
)


STRUCTURED_COMPONENT_COUNTS = (1, 8)
_SELECTOR = "event_r20"
_WORK_TOLERANCE = 1.0e-7


@dataclass(frozen=True)
class StructuredPaidReceiptResult:
    mode: str
    maximum_components: int
    source_trace: ActionTrace
    linked: LinkMechanismRun
    step_rows: tuple[PaidReceiptStep, ...]
    expected_path_work: float
    envelope_expected_path_work: float
    posterior_state_sha256: str
    stepwise_transport_sha256: str
    maximum_components_observed: int
    privileged: bool = True
    admission_eligible: bool = False
    exact_forward_replay_verified: bool = True

    def __post_init__(self) -> None:
        if (
            self.mode not in POSTERIOR_RECEIPT_MODES
            or self.maximum_components not in STRUCTURED_COMPONENT_COUNTS
            or not isinstance(self.source_trace, ActionTrace)
            or not isinstance(self.linked, LinkMechanismRun)
            or len(self.step_rows) != len(self.source_trace.steps)
            or any(row.ordinal != index for index, row in enumerate(self.step_rows))
            or not math.isclose(
                self.expected_path_work,
                sum(row.selected_expected_work for row in self.step_rows),
                abs_tol=_WORK_TOLERANCE,
            )
            or not math.isclose(
                self.envelope_expected_path_work,
                sum(row.expected_work_allowance for row in self.step_rows),
                abs_tol=_WORK_TOLERANCE,
            )
            or len(self.posterior_state_sha256) != 64
            or len(self.stepwise_transport_sha256) != 64
            or not 1 <= self.maximum_components_observed <= self.maximum_components
            or self.privileged is not True
            or self.admission_eligible is not False
            or self.exact_forward_replay_verified is not True
        ):
            raise ValueError("Intel structured paid-receipt result is invalid")

    @property
    def decoded(self):
        return self.linked.decoded

    @property
    def network(self):
        return self.linked.summary["network"]


def _choose_structured(
    *, posterior: JointReceiverPosterior, count: int, allowance: float,
    candidates: tuple[int, ...], current_values: np.ndarray,
    model: IntelEventModel, delivery_probabilities: np.ndarray,
    work_weights: np.ndarray, generation_ordinal: int,
) -> tuple[int, ...]:
    chosen: list[int] = []
    working = posterior
    budget = float(allowance)
    while len(chosen) < count:
        slots_left = count - len(chosen)
        feasible = []
        for node in candidates:
            if node in chosen:
                continue
            remaining = sorted(
                float(work_weights[other]) for other in candidates
                if other not in chosen and other != node
            )
            need = slots_left - 1
            if (
                len(remaining) >= need
                and work_weights[node] + sum(remaining[:need])
                <= budget + _WORK_TOLERANCE
            ):
                value = joint_dynamic_marginal(
                    working, current_values, node, model,
                    float(delivery_probabilities[node]),
                )
                age = joint_expected_age(working, node, generation_ordinal)
                feasible.append(((value, age, -node), node))
        if not feasible:
            raise ValueError("structured posterior cannot fill the H12 envelope")
        node = max(feasible)[1]
        chosen.append(node)
        budget -= float(work_weights[node])
        working = condition_joint_on_measurement(
            working, node_index=node, generation_ordinal=generation_ordinal,
            normalized_value=float(current_values[node]),
            delivery_probability=float(delivery_probabilities[node]), model=model,
        )
    return tuple(chosen)


def _simulate_measurements(
    *, tree: DirectedDataTree, selected: Sequence[int], ids: tuple[str, ...],
    current_step: int, transport_seed: int, outcome_namespace: str,
    transport: PaidReceiptTransport,
) -> AggregateSimulationResult:
    packets = tuple(
        AggregatePacket(
            current_step, "temperature_measurement", ids[node],
            transport.measurement_payload_bytes,
        )
        for node in selected
    )
    return simulate_directed_aggregate_v2(
        tree, packets, transport_seed=transport_seed,
        outcome_namespace=outcome_namespace, **transport_kwargs(transport),
    )


def run_structured_paid_receipt(
    *, raw_values: np.ndarray, observed: np.ndarray, indices: Sequence[int],
    model: IntelEventModel, calibration: TriggerCalibration,
    h12_trace: ActionTrace, tree: DirectedDataTree, node_ids: Sequence[str],
    fit_availability: np.ndarray, expected_work_weights: np.ndarray,
    tolerance_c: float, mode: str, maximum_components: int,
    transport_seed: int, outcome_namespace: str,
    transport: PaidReceiptTransport = PaidReceiptTransport(),
    block_steps: int = 48,
) -> StructuredPaidReceiptResult:
    """Run one bounded joint-posterior arm and exact full-decoder replay."""

    if (
        not isinstance(model, IntelEventModel)
        or not isinstance(calibration, TriggerCalibration)
        or not isinstance(tree, DirectedDataTree)
        or not isinstance(transport, PaidReceiptTransport)
        or maximum_components not in STRUCTURED_COMPONENT_COUNTS
    ):
        raise TypeError("Intel structured paid-receipt inputs have invalid types")
    values, mask, ordered, ids, availability, weights = _validate_inputs(
        raw_values=raw_values, observed=observed, indices=indices, model=model,
        h12_trace=h12_trace, tree=tree, node_ids=node_ids,
        fit_availability=fit_availability, expected_work_weights=expected_work_weights,
        mode=mode, tolerance_c=tolerance_c, score_objective="material",
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        block_steps=block_steps,
    )
    validate_receipt_round_trip_bound(tree, transport)
    normalized = model.normalize(values, mask)
    root = ids.index(tree.root)
    probability_rows = end_to_end_delivery_probabilities(
        tree, max_retries=transport.max_retries,
    )
    forward_probabilities = np.asarray([
        1.0 if node == tree.root else probability_rows[node][0] for node in ids
    ], dtype=np.float64)
    reverse_probabilities = np.asarray([
        1.0 if node == tree.root else probability_rows[node][1] for node in ids
    ], dtype=np.float64)
    posterior = initial_joint_receiver_posterior(model, maximum_components)
    pending: tuple[JointReceiptObservation, ...] = ()
    steps: list[ActionStep] = []
    audit: list[PaidReceiptStep] = []
    data_batches: list[AggregateSimulationResult] = []
    feedback_batches = []
    visible_rows: list[tuple[int, ...]] = []
    action_digest = hashlib.sha256()
    state_digest = hashlib.sha256()
    scheduled_primary = scheduled_full_path = 0
    feedback_generated = feedback_arrived = 0
    round_trip_latencies: list[int] = []
    component_peak = 1
    index_for_id = {node: index for index, node in enumerate(ids)}
    kwargs = transport_kwargs(transport)

    for ordinal, envelope_step in enumerate(h12_trace.steps):
        if ordinal:
            posterior = condition_joint_on_receipt_round(
                posterior, pending, mode=mode, model=model,
            )
            posterior = predict_joint_receiver_posterior(posterior, model)
        component_peak = max(component_peak, len(posterior.components))
        current_step = envelope_step.current_step
        current_mask = mask[current_step]
        current_values = normalized[current_step]
        if current_mask[root]:
            posterior = condition_joint_on_measurement(
                posterior, node_index=root, generation_ordinal=ordinal,
                normalized_value=float(current_values[root]),
                delivery_probability=1.0, model=model,
            )
        envelope = tuple(sorted(
            node for node in envelope_step.selected if node != root
        ))
        allowance = float(weights[np.asarray(envelope, dtype=np.int64)].sum())
        candidates = tuple(
            int(node) for node in np.flatnonzero(current_mask) if node != root
        )
        if ordinal == 0:
            if not set(envelope).issubset(candidates):
                raise ValueError("H12 bootstrap contains unavailable structured reporters")
            selected_order = envelope
        else:
            selected_order = _choose_structured(
                posterior=posterior, count=len(envelope), allowance=allowance,
                candidates=candidates, current_values=current_values, model=model,
                delivery_probabilities=forward_probabilities,
                work_weights=weights, generation_ordinal=ordinal,
            )
        selected_nonroot = tuple(sorted(selected_order))
        selected_work = float(weights[np.asarray(selected_nonroot, dtype=np.int64)].sum())
        root_used = bool(current_mask[root])
        selected = tuple(sorted(
            selected_nonroot + ((root,) if root_used else ())
        ))
        step = ActionStep(
            ordinal, current_step, envelope_step.target_step, selected, (), (), (),
        )
        steps.append(step)
        action_digest.update(json.dumps(selected, separators=(",", ":")).encode())

        data = _simulate_measurements(
            tree=tree, selected=selected_nonroot, ids=ids,
            current_step=current_step, transport_seed=transport_seed,
            outcome_namespace=outcome_namespace, transport=transport,
        )
        data_batches.append(data)
        outcomes = {index_for_id[row.packet.source]: row for row in data.outcomes}
        delivered = tuple(sorted(
            node for node, row in outcomes.items()
            if row.delivered and row.latency_us is not None
            and row.latency_us <= transport.deadline_us
        ))
        receipt_packets = []
        for node in selected_nonroot:
            participated = len(outcomes[node].hops)
            scheduled_primary += 2 * (transport.max_retries + 1) * participated
            scheduled_full_path += (
                2 * (transport.max_retries + 1) * tree.path_for(ids[node]).hops
            )
            if node in delivered:
                receipt_packets.append(DownstreamControlPacket(
                    current_step, f"application_delivery_receipt:{ids[node]}",
                    ids[node], transport.receipt_payload_bytes,
                ))
        feedback = simulate_downstream_control(
            tree, receipt_packets, transport_seed=transport_seed,
            outcome_namespace=f"{outcome_namespace}__application_delivery_receipt",
            **kwargs,
        )
        feedback_batches.append(feedback)
        feedback_generated += len(receipt_packets)
        feedback_by_target = {
            index_for_id[row.packet.target]: row for row in feedback.outcomes
        }
        arrived = []
        next_pending = []
        for node in selected_nonroot:
            upstream = outcomes[node]
            downstream = feedback_by_target.get(node)
            round_trip = (
                None if downstream is None or upstream.latency_us is None
                or downstream.latency_us is None
                else upstream.latency_us + downstream.latency_us
            )
            receipt_arrived = bool(
                downstream is not None and downstream.delivered
                and round_trip is not None and round_trip <= transport.deadline_us
            )
            if receipt_arrived:
                arrived.append(node)
                feedback_arrived += 1
                round_trip_latencies.append(int(round_trip))
            next_pending.append(JointReceiptObservation(
                node, ordinal, float(current_values[node]),
                float(forward_probabilities[node]),
                float(reverse_probabilities[node]), receipt_arrived,
            ))
        pending = tuple(next_pending)
        arrived_tuple = tuple(sorted(arrived))
        visible = tuple(sorted(delivered + ((root,) if root_used else ())))
        visible_rows.append(visible)
        audit.append(PaidReceiptStep(
            ordinal, current_step, envelope_step.target_step, envelope,
            selected_order, selected_nonroot, delivered, delivered, arrived_tuple,
            allowance, selected_work,
        ))
        state_digest.update(json.dumps({
            "ordinal": ordinal,
            "posterior_at_cut": joint_posterior_sha256(posterior),
            "components": len(posterior.components),
            "selected": selected_nonroot,
            "receipt_arrived": arrived_tuple,
        }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

    reports = sum(len(row.selected) for row in steps)
    trace = ActionTrace(
        _SELECTOR, tuple(steps), reports, reports - len(steps[0].selected),
        int(mask[ordered[:-1]].sum()), int((~mask[ordered[:-1]]).sum()),
        len(steps) * model.node_count, action_digest.hexdigest(),
    )
    source_id = f"event_r20_joint_posterior_m{maximum_components}_{mode}"
    mechanism = LinkMechanism(
        f"{source_id}__full", source_id, "full", "received",
        transport.max_retries, False, False, False,
        "privileged_global_structured_posterior_paid_application_receipt",
    )
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=trace, source_trace_id=source_id, tree=tree, node_ids=ids,
        fit_availability=availability, mechanism=mechanism,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        payload_bytes=transport.measurement_payload_bytes,
        frame_overhead_bytes=transport.frame_overhead_bytes,
        ack_bytes=transport.ack_bytes, bitrate_bps=transport.bitrate_bps,
        propagation_delay_us=transport.propagation_delay_us,
        ack_turnaround_us=transport.ack_turnaround_us,
        retry_backoff_us=transport.retry_backoff_us,
        deadline_us=transport.deadline_us, block_steps=block_steps,
        transport_key_schema="edge_v2",
    )
    replay_visible = tuple(
        tuple(map(int, np.flatnonzero(row))) for row in linked.decoded.selected
    )
    if replay_visible != tuple(visible_rows):
        raise AssertionError("structured posterior forward delivery replay drifted")
    accounting_nodes = tree.matrix.node_ids
    stepwise_forward = combine_link_accounting(accounting_nodes, data_batches)
    forward = linked.summary["network"]
    if (
        _accounting(stepwise_forward.totals)
        != {key: forward[key] for key in _accounting(stepwise_forward.totals)}
        or [_accounting(row.work) for row in stepwise_forward.per_node]
        != [{key: row[key] for key in _accounting(stepwise_forward.totals)}
            for row in forward["per_node"]]
        or _accounting(stepwise_forward.maximum_per_node)
        != forward["maximum_per_node"]
    ):
        raise AssertionError("structured posterior forward accounting replay drifted")

    combined = combine_link_accounting(
        accounting_nodes, (*data_batches, *feedback_batches),
    )
    feedback_combined = combine_link_accounting(accounting_nodes, feedback_batches)
    active_feedback_listener = (
        feedback_combined.totals.hop_attempts + feedback_combined.totals.ack_attempts
    )
    network = {
        **_accounting(combined.totals),
        "requested_network_reports": combined.totals.requested_packets,
        "measurement_requested_network_reports": forward["requested_network_reports"],
        "root_local_report_uses": forward["root_local_report_uses"],
        "deadline_failures": forward["deadline_failures"],
        "late_packets": forward["late_packets"],
        "deadline_failure_rate": forward["deadline_failure_rate"],
        "maximum_source_deadline_failure_rate":
            forward["maximum_source_deadline_failure_rate"],
        "p95_censored_latency_us": forward["p95_censored_latency_us"],
        "listener_opportunity_units":
            int(forward["listener_opportunity_units"]) + scheduled_primary,
        "active_frame_listener_lower_bound":
            int(forward["hop_attempts"]) + int(forward["ack_attempts"])
            + active_feedback_listener,
        "causal_scheduled_feedback_listener_units": scheduled_primary,
        "full_reverse_path_listener_upper_bound": scheduled_full_path,
        "transport_action_sha256": _sha({
            "measurement": forward["transport_action_sha256"],
            "receipts": [outcome.packet.semantic_key for batch in feedback_batches
                         for outcome in batch.outcomes],
        }),
        "transport_key_schema": "edge_v2_measurement_and_reverse_receipt",
        "link_semantics": forward["link_semantics"],
        "transport_accounting_semantics":
            "combined_forward_and_reverse_full_intended_frame_rx_work",
        "maximum_per_node": _accounting(combined.maximum_per_node),
        "per_node": [
            {"node_id": row.node_id, **_accounting(row.work)}
            for row in combined.per_node
        ],
        "forward": forward,
        "feedback": {
            **_accounting(feedback_combined.totals),
            "generated_receipts": feedback_generated,
            "source_visible_receipts": feedback_arrived,
            "conditional_failure_rate": (
                1.0 - feedback_arrived / feedback_generated
                if feedback_generated else None
            ),
            "p95_round_trip_us": (
                float(np.quantile(round_trip_latencies, 0.95))
                if round_trip_latencies else None
            ),
        },
    }
    transport_digest = _sha({
        "forward": [asdict(outcome) for batch in data_batches
                    for outcome in batch.outcomes],
        "feedback": [asdict(outcome) for batch in feedback_batches
                     for outcome in batch.outcomes],
        "combined_totals": _accounting(combined.totals),
        "combined_per_node": network["per_node"],
    })
    summary = {
        **linked.summary,
        "network": network,
        "structured_posterior": {
            "maximum_components": maximum_components,
            "maximum_components_observed": component_peak,
            "receipt_mode": mode,
        },
        "boundaries": {
            **linked.summary["boundaries"],
            "joint_posterior_is_bounded_approximation_not_exact_filter": True,
            "global_coordinator_sees_same_cut_local_values": True,
            "same_step_receipt_never_changes_current_action": True,
            "receipt_or_absence_conditions_next_ordinal_posterior": True,
            "dense_receipt_cost_is_diagnostic_not_system_admission": True,
            "aggregate_iid_links_are_not_native_packet_traces": True,
        },
    }
    return StructuredPaidReceiptResult(
        mode, maximum_components, trace,
        LinkMechanismRun(summary, linked.decoded), tuple(audit),
        sum(row.selected_expected_work for row in audit),
        sum(row.expected_work_allowance for row in audit),
        state_digest.hexdigest(), transport_digest, component_peak,
    )


__all__ = [
    "STRUCTURED_COMPONENT_COUNTS", "StructuredPaidReceiptResult",
    "run_structured_paid_receipt",
]
