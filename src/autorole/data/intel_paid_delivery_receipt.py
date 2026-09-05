"""Paid application receipts for Intel receiver-belief diagnostics.

The two global mechanisms in this module share one causal local score and one
H12 count/work envelope.  Both pay for dense application receipts.  One ignores
receipt outcomes; the other conditions the sender's bounded sink-state belief
on a receipt (or its timed absence) at the next decision ordinal.  Global score
admission remains privileged, so neither mechanism is admission eligible.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.intel_directed_control import (
    DownstreamControlPacket,
    combine_link_accounting,
    simulate_downstream_control,
)
from autorole.data.intel_delivery_receipt_belief import (
    PaidReceiptTransport,
    PendingReceiptBeliefUpdate,
    application_receipt_absence_probability,
    condition_receiver_belief_on_receipt,
    transport_kwargs,
    validate_receipt_round_trip_bound,
)
from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_directed_link import (
    AggregatePacket,
    AggregateSimulationResult,
    DirectedDataTree,
    LinkAccounting,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_load_aware_tree import end_to_end_delivery_probabilities
from autorole.data.intel_receiver_belief import (
    BeliefAttempt,
    ReceiverBelief,
    apply_unobserved_attempt,
    expected_receiver_age,
    initial_receiver_belief,
    receiver_material_score,
)


PAID_RECEIPT_MODES = ("paid_receipt_ignored", "paid_receipt_visible")
RECEIPT_SCORE_OBJECTIVES = ("material", "coverage", "combined_h12")
_SELECTOR = "event_r20"
_WORK_TOLERANCE = 1.0e-7


@dataclass(frozen=True)
class PaidReceiptStep:
    ordinal: int
    current_step: int
    target_step: int
    envelope_nodes: tuple[int, ...]
    selected_order: tuple[int, ...]
    selected_nonroot: tuple[int, ...]
    delivered_nonroot: tuple[int, ...]
    generated_receipts: tuple[int, ...]
    delivered_receipts: tuple[int, ...]
    expected_work_allowance: float
    selected_expected_work: float

    def __post_init__(self) -> None:
        ordered = (
            self.envelope_nodes, self.selected_nonroot, self.delivered_nonroot,
            self.generated_receipts, self.delivered_receipts,
        )
        if (self.ordinal < 0 or self.current_step < 0
                or self.target_step != self.current_step + 1
                or any(tuple(sorted(set(row))) != row for row in ordered)
                or len(set(self.selected_order)) != len(self.selected_order)
                or set(self.selected_order) != set(self.selected_nonroot)
                or len(self.selected_nonroot) != len(self.envelope_nodes)
                or not set(self.delivered_nonroot).issubset(self.selected_nonroot)
                or not set(self.generated_receipts).issubset(self.delivered_nonroot)
                or not set(self.delivered_receipts).issubset(self.generated_receipts)
                or not math.isfinite(self.expected_work_allowance)
                or not math.isfinite(self.selected_expected_work)
                or self.selected_expected_work < 0.0
                or self.selected_expected_work
                > self.expected_work_allowance + _WORK_TOLERANCE):
            raise ValueError("Intel paid-receipt step is invalid")


@dataclass(frozen=True)
class PaidReceiptResult:
    mode: str
    score_objective: str
    source_trace: ActionTrace
    linked: LinkMechanismRun
    step_rows: tuple[PaidReceiptStep, ...]
    expected_path_work: float
    envelope_expected_path_work: float
    belief_state_sha256: str
    stepwise_transport_sha256: str
    privileged: bool = True
    admission_eligible: bool = False
    exact_forward_replay_verified: bool = True

    def __post_init__(self) -> None:
        if (self.mode not in PAID_RECEIPT_MODES
                or self.score_objective not in RECEIPT_SCORE_OBJECTIVES
                or not isinstance(self.source_trace, ActionTrace)
                or not isinstance(self.linked, LinkMechanismRun)
                or len(self.step_rows) != len(self.source_trace.steps)
                or any(row.ordinal != index
                       for index, row in enumerate(self.step_rows))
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
                or len(self.belief_state_sha256) != 64
                or len(self.stepwise_transport_sha256) != 64
                or self.privileged is not True
                or self.admission_eligible is not False
                or self.exact_forward_replay_verified is not True):
            raise ValueError("Intel paid-receipt result is invalid")

    @property
    def decoded(self):
        return self.linked.decoded

    @property
    def network(self):
        return self.linked.summary["network"]


def _accounting(row: LinkAccounting) -> dict[str, int]:
    return {key: int(value) for key, value in asdict(row).items()}


def _sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _belief_document(beliefs: Sequence[ReceiverBelief]) -> list[list[list[float]]]:
    return [[
        [float(row.mass), float(row.generation_ordinal), float(row.normalized_value)]
        for row in belief.hypotheses
    ] for belief in beliefs]


def _choose_global_score(
    *, count: int, allowance: float, candidates: tuple[int, ...],
    scores: np.ndarray, ages: np.ndarray, work_weights: np.ndarray,
    score_objective: str,
) -> tuple[int, ...]:
    chosen: list[int] = []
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
            if (len(remaining) >= need
                    and work_weights[node] + sum(remaining[:need])
                    <= budget + _WORK_TOLERANCE):
                if score_objective == "material":
                    key = (float(scores[node]), float(ages[node]), -node)
                elif score_objective == "coverage":
                    key = (float(ages[node]), float(scores[node]), -node)
                else:
                    key = (
                        float(ages[node]) >= 12.0, float(scores[node]),
                        float(ages[node]), -node,
                    )
                feasible.append((key, node))
        if not feasible:
            raise ValueError("global local-score selector cannot fill the H12 envelope")
        node = max(feasible)[1]
        chosen.append(node)
        budget -= float(work_weights[node])
    return tuple(chosen)


def _validate_inputs(
    *, raw_values: np.ndarray, observed: np.ndarray, indices: Sequence[int],
    model: IntelEventModel, h12_trace: ActionTrace, tree: DirectedDataTree,
    node_ids: Sequence[str], fit_availability: np.ndarray,
    expected_work_weights: np.ndarray, mode: str, tolerance_c: float,
    score_objective: str, transport_seed: int, outcome_namespace: str,
    block_steps: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[str, ...], np.ndarray, np.ndarray]:
    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    ordered = np.asarray(tuple(indices), dtype=np.int64)
    ids = tuple(map(str, node_ids))
    availability = np.asarray(fit_availability, dtype=np.float64)
    weights = np.asarray(expected_work_weights, dtype=np.float64)
    steps = h12_trace.steps if isinstance(h12_trace, ActionTrace) else ()
    if (mode not in PAID_RECEIPT_MODES
            or score_objective not in RECEIPT_SCORE_OBJECTIVES
            or values.ndim != 2 or mask.shape != values.shape
            or values.shape[1] != model.node_count
            or not np.all(np.isfinite(values[mask]))
            or len(ids) != model.node_count or len(set(ids)) != len(ids)
            or set(ids) != set(tree.matrix.node_ids)
            or availability.shape != (model.node_count,)
            or np.any(~np.isfinite(availability))
            or np.any((availability < 0.0) | (availability > 1.0))
            or weights.shape != (model.node_count,)
            or np.any(~np.isfinite(weights)) or np.any(weights < 0.0)
            or h12_trace.selector != _SELECTOR or len(steps) < 2
            or ordered.shape != (len(steps) + 1,)
            or not np.array_equal(ordered[:-1], [row.current_step for row in steps])
            or not np.array_equal(ordered[1:], [row.target_step for row in steps])
            or not math.isfinite(tolerance_c) or tolerance_c <= 0.0
            or type(transport_seed) is not int or transport_seed < 0
            or not outcome_namespace or block_steps <= 0):
        raise ValueError("Intel paid-receipt inputs are invalid")
    root = ids.index(tree.root)
    if abs(float(weights[root])) > _WORK_TOLERANCE:
        raise ValueError("Intel paid-receipt root work must be zero")
    return values, mask, ordered, ids, availability, weights


def run_paid_receipt_global_score(
    *, raw_values: np.ndarray, observed: np.ndarray, indices: Sequence[int],
    model: IntelEventModel, calibration: TriggerCalibration,
    h12_trace: ActionTrace, tree: DirectedDataTree, node_ids: Sequence[str],
    fit_availability: np.ndarray, expected_work_weights: np.ndarray,
    tolerance_c: float, mode: str, transport_seed: int,
    outcome_namespace: str, score_objective: str = "material",
    transport: PaidReceiptTransport = PaidReceiptTransport(),
    maximum_hypotheses: int = 4, block_steps: int = 48,
) -> PaidReceiptResult:
    """Run one paid-receipt global local-score arm and exact full replay."""

    if (not isinstance(model, IntelEventModel)
            or not isinstance(calibration, TriggerCalibration)
            or not isinstance(tree, DirectedDataTree)
            or not isinstance(transport, PaidReceiptTransport)
            or type(maximum_hypotheses) is not int or maximum_hypotheses < 2):
        raise TypeError("Intel paid-receipt frozen inputs have invalid types")
    values, mask, ordered, ids, availability, weights = _validate_inputs(
        raw_values=raw_values, observed=observed, indices=indices, model=model,
        h12_trace=h12_trace, tree=tree, node_ids=node_ids,
        fit_availability=fit_availability, expected_work_weights=expected_work_weights,
        mode=mode, tolerance_c=tolerance_c, score_objective=score_objective,
        transport_seed=transport_seed,
        outcome_namespace=outcome_namespace, block_steps=block_steps,
    )
    validate_receipt_round_trip_bound(tree, transport)
    normalized = model.normalize(values, mask)
    root = ids.index(tree.root)
    probability_rows = end_to_end_delivery_probabilities(
        tree, max_retries=transport.max_retries)
    forward_probabilities = np.asarray([
        1.0 if node == tree.root else probability_rows[node][0] for node in ids
    ], dtype=np.float64)
    reverse_probabilities = np.asarray([
        1.0 if node == tree.root else probability_rows[node][1] for node in ids
    ], dtype=np.float64)
    beliefs = [initial_receiver_belief("bounded_mixture", maximum_hypotheses)
               for _ in ids]
    pending: list[PendingReceiptBeliefUpdate | None] = [None for _ in ids]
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
    receipt_updates = ignored_updates = 0
    index_for_id = {node: index for index, node in enumerate(ids)}
    kwargs = transport_kwargs(transport)

    for ordinal, envelope_step in enumerate(h12_trace.steps):
        for node, update in enumerate(pending):
            if update is None:
                continue
            beliefs[node] = (
                apply_unobserved_attempt(update.prior, update.attempt)
                if mode == "paid_receipt_ignored"
                else condition_receiver_belief_on_receipt(update)
            )
            ignored_updates += int(mode == "paid_receipt_ignored")
            receipt_updates += int(mode == "paid_receipt_visible")
            pending[node] = None

        current_step = envelope_step.current_step
        current_mask = mask[current_step]
        envelope = tuple(sorted(
            node for node in envelope_step.selected if node != root
        ))
        allowance = float(weights[np.asarray(envelope, dtype=np.int64)].sum())
        candidates = tuple(
            int(node) for node in np.flatnonzero(current_mask) if node != root
        )
        if ordinal == 0:
            if not set(envelope).issubset(candidates):
                raise ValueError("H12 bootstrap contains unavailable paid reporters")
            selected_order = envelope
        else:
            scores = np.full(model.node_count, -math.inf)
            ages = np.full(model.node_count, -math.inf)
            for node in candidates:
                scores[node] = receiver_material_score(
                    beliefs[node], current_normalized=float(normalized[current_step, node]),
                    current_ordinal=ordinal, model=model, tolerance_c=tolerance_c,
                )
                ages[node] = expected_receiver_age(beliefs[node], ordinal)
            selected_order = _choose_global_score(
                count=len(envelope), allowance=allowance, candidates=candidates,
                scores=scores, ages=ages, work_weights=weights,
                score_objective=score_objective,
            )
        selected_nonroot = tuple(sorted(selected_order))
        selected_work = float(
            weights[np.asarray(selected_nonroot, dtype=np.int64)].sum()
        )
        root_used = bool(current_mask[root])
        selected = tuple(sorted(
            selected_nonroot + ((root,) if root_used else ())
        ))
        step = ActionStep(
            ordinal, current_step, envelope_step.target_step, selected, (), (), (),
        )
        steps.append(step)
        action_digest.update(json.dumps(selected, separators=(",", ":")).encode())

        packets = tuple(
            AggregatePacket(current_step, "temperature_measurement", ids[node],
                            transport.measurement_payload_bytes)
            for node in selected_nonroot
        )
        data = simulate_directed_aggregate_v2(
            tree, packets, transport_seed=transport_seed,
            outcome_namespace=outcome_namespace, **kwargs,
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
        arrived = []
        feedback_by_target = {index_for_id[row.packet.target]: row
                              for row in feedback.outcomes}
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
            attempt = BeliefAttempt(
                ordinal, float(normalized[current_step, node]),
                float(forward_probabilities[node]),
            )
            pending[node] = PendingReceiptBeliefUpdate(
                node, beliefs[node], attempt, float(reverse_probabilities[node]),
                receipt_arrived,
            )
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
            "beliefs_at_cut": _belief_document(beliefs),
            "selected": selected_nonroot,
            "receipt_arrived": arrived_tuple,
        }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())

    reports = sum(len(row.selected) for row in steps)
    trace = ActionTrace(
        _SELECTOR, tuple(steps), reports, reports - len(steps[0].selected),
        int(mask[ordered[:-1]].sum()), int((~mask[ordered[:-1]]).sum()),
        len(steps) * model.node_count, action_digest.hexdigest(),
    )
    source_id = f"event_r20_global_{score_objective}_score_{mode}"
    mechanism = LinkMechanism(
        f"{source_id}__full", source_id, "full", "received",
        transport.max_retries, False, False, False,
        "privileged_global_local_score_paid_application_receipt",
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
    replay_visible = tuple(tuple(map(int, np.flatnonzero(row)))
                           for row in linked.decoded.selected)
    if replay_visible != tuple(visible_rows):
        raise AssertionError("paid-receipt forward delivery replay drifted")
    accounting_nodes = tree.matrix.node_ids
    stepwise_forward = combine_link_accounting(accounting_nodes, data_batches)
    forward = linked.summary["network"]
    if (_accounting(stepwise_forward.totals)
            != {key: forward[key] for key in _accounting(stepwise_forward.totals)}
            or [_accounting(row.work) for row in stepwise_forward.per_node]
            != [{key: row[key] for key in _accounting(stepwise_forward.totals)}
                for row in forward["per_node"]]
            or _accounting(stepwise_forward.maximum_per_node)
            != forward["maximum_per_node"]):
        raise AssertionError("paid-receipt forward accounting replay drifted")

    combined = combine_link_accounting(
        accounting_nodes, (*data_batches, *feedback_batches)
    )
    feedback_combined = combine_link_accounting(accounting_nodes, feedback_batches)
    active_feedback_listener = (
        feedback_combined.totals.hop_attempts
        + feedback_combined.totals.ack_attempts
    )
    combined_action_sha = _sha({
        "measurement": forward["transport_action_sha256"],
        "receipts": [
            outcome.packet.semantic_key for batch in feedback_batches
            for outcome in batch.outcomes
        ],
    })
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
        "transport_action_sha256": combined_action_sha,
        "transport_key_schema": "edge_v2_measurement_and_reverse_receipt",
        "link_semantics": forward["link_semantics"],
        "transport_accounting_semantics": (
            "combined_forward_and_reverse_full_intended_frame_rx_work"
        ),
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
        "belief_updates": {
            "receipt_conditioned": receipt_updates,
            "outcome_ignored": ignored_updates,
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
        "paid_receipt_mode": mode,
        "receipt_score_objective": score_objective,
        "boundaries": {
            **linked.summary["boundaries"],
            "global_admission_sees_only_local_scores_and_availability": True,
            "same_step_receipt_never_changes_current_action": True,
            "receipt_or_absence_enters_sender_belief_at_next_ordinal": True,
            "receipt_confirms_sink_application_acceptance_not_hop_ack": True,
            "missing_sensor_cell_emits_no_measurement_or_receipt": True,
            "dense_receipt_cost_is_diagnostic_not_system_admission": True,
            "aggregate_iid_links_are_not_native_packet_traces": True,
        },
    }
    return PaidReceiptResult(
        mode, score_objective, trace,
        LinkMechanismRun(summary, linked.decoded), tuple(audit),
        sum(row.selected_expected_work for row in audit),
        sum(row.expected_work_allowance for row in audit),
        state_digest.hexdigest(), transport_digest,
    )


__all__ = [
    "PAID_RECEIPT_MODES",
    "RECEIPT_SCORE_OBJECTIVES",
    "PaidReceiptResult",
    "PaidReceiptStep",
    "PaidReceiptTransport",
    "PendingReceiptBeliefUpdate",
    "application_receipt_absence_probability",
    "condition_receiver_belief_on_receipt",
    "run_paid_receipt_global_score",
]
