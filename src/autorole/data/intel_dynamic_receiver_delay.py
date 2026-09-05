"""Privileged delay curve for exact Intel receiver-state information.

The selector at ordinal ``t`` sees exact remote sink deliveries only through
``t - receipt_delay_steps``. Root-local samples remain available at their
current cut. Forward actions freeze before current transport outcomes, and the
full task decoder always consumes actual on-time sink deliveries. These arms
isolate information-delay sensitivity; they do not charge a feedback protocol.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_directed_link import AggregatePacket, AggregateSimulationResult, DirectedDataTree
from autorole.data.intel_dynamic_receiver_teacher import (
    DynamicTeacherTransport,
    _choose_reporters,
    _delivery_sha,
    _root_first,
    _sha,
    _simulate_step,
    _simulation_document,
    _transport_kwargs,
    _validate_inputs,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import LinkMechanism, LinkMechanismRun, run_link_mechanism
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel, kalman_update


RECEIPT_DELAY_STEPS = (1, 4, 8)
_WORK_TOLERANCE = 1.0e-7
_PREDICTION_ATOL = 1.0e-9


@dataclass(frozen=True)
class DelayedReceiverStep:
    ordinal: int
    current_step: int
    target_step: int
    receipt_delay_steps: int
    revealed_through_ordinal: int
    envelope_nonroot: int
    envelope_nodes: tuple[int, ...]
    selected_order: tuple[int, ...]
    selected_nonroot: tuple[int, ...]
    delivered_nonroot: tuple[int, ...]
    root_local_used: bool
    expected_work_allowance: float
    selected_expected_work: float
    transport_sha256: str

    def __post_init__(self) -> None:
        ordered_sets = (self.envelope_nodes, self.selected_nonroot, self.delivered_nonroot)
        if (
            self.ordinal < 0
            or self.current_step < 0
            or self.target_step != self.current_step + 1
            or self.receipt_delay_steps not in RECEIPT_DELAY_STEPS
            or self.revealed_through_ordinal != max(-1, self.ordinal - self.receipt_delay_steps)
            or self.envelope_nonroot != len(self.envelope_nodes)
            or self.envelope_nonroot != len(self.selected_nonroot)
            or any(tuple(sorted(set(row))) != row for row in ordered_sets)
            or len(set(self.selected_order)) != len(self.selected_order)
            or set(self.selected_order) != set(self.selected_nonroot)
            or not set(self.delivered_nonroot).issubset(self.selected_nonroot)
            or type(self.root_local_used) is not bool
            or not math.isfinite(self.expected_work_allowance)
            or not math.isfinite(self.selected_expected_work)
            or self.expected_work_allowance < 0.0
            or self.selected_expected_work < 0.0
            or self.selected_expected_work > self.expected_work_allowance + _WORK_TOLERANCE
            or len(self.transport_sha256) != 64
        ):
            raise ValueError("Intel delayed receiver step is invalid")


@dataclass(frozen=True)
class DelayedReceiverTeacherResult:
    receipt_delay_steps: int
    source_trace: ActionTrace
    linked: LinkMechanismRun
    step_rows: tuple[DelayedReceiverStep, ...]
    expected_path_work: float
    envelope_expected_path_work: float
    requested_network_reports: int
    envelope_network_reports: int
    stepwise_delivery_sha256: str
    stepwise_transport_sha256: str
    prediction_replay_max_abs_error: float
    privileged: bool = True
    admission_eligible: bool = False
    physical_feedback_charged: bool = False
    exact_batch_replay_verified: bool = True

    def __post_init__(self) -> None:
        selected_work = sum(row.selected_expected_work for row in self.step_rows)
        envelope_work = sum(row.expected_work_allowance for row in self.step_rows)
        if (
            self.receipt_delay_steps not in RECEIPT_DELAY_STEPS
            or not isinstance(self.source_trace, ActionTrace)
            or not isinstance(self.linked, LinkMechanismRun)
            or len(self.step_rows) != len(self.source_trace.steps)
            or any(row.ordinal != index for index, row in enumerate(self.step_rows))
            or any(row.receipt_delay_steps != self.receipt_delay_steps for row in self.step_rows)
            or not math.isclose(self.expected_path_work, selected_work, abs_tol=1e-7)
            or not math.isclose(self.envelope_expected_path_work, envelope_work, abs_tol=1e-7)
            or self.requested_network_reports != sum(len(row.selected_nonroot) for row in self.step_rows)
            or self.envelope_network_reports != sum(row.envelope_nonroot for row in self.step_rows)
            or len(self.stepwise_delivery_sha256) != 64
            or len(self.stepwise_transport_sha256) != 64
            or not math.isfinite(self.prediction_replay_max_abs_error)
            or self.prediction_replay_max_abs_error > _PREDICTION_ATOL
            or self.privileged is not True
            or self.admission_eligible is not False
            or self.physical_feedback_charged is not False
            or self.exact_batch_replay_verified is not True
        ):
            raise ValueError("Intel delayed receiver teacher result is invalid")

    @property
    def decoded(self):
        return self.linked.decoded

    @property
    def network(self):
        return self.linked.summary["network"]


def _assimilate_remote(mean: np.ndarray, covariance: np.ndarray,
                       delivered: Sequence[int], current_values: np.ndarray,
                       model: IntelEventModel) -> tuple[np.ndarray, np.ndarray]:
    if not delivered:
        return mean, covariance
    nodes = np.asarray(tuple(delivered), dtype=np.int64)
    return kalman_update(
        mean, covariance, nodes, current_values[nodes], model.measurement_variance[nodes]
    )


def _advance_revealed_checkpoint(
    *, mean: np.ndarray, covariance: np.ndarray, revealed_through: int,
    cutoff: int, delivery_history: Sequence[Sequence[int]], normalized: np.ndarray,
    mask: np.ndarray, h12_trace: ActionTrace, root_index: int,
    model: IntelEventModel, latest_revealed: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int]:
    while revealed_through < cutoff:
        ordinal = revealed_through + 1
        if ordinal:
            mean = model.predict(mean)
            covariance = model.predict_covariance(covariance)
        current_step = h12_trace.steps[ordinal].current_step
        mean, covariance, root_used = _root_first(
            mean, covariance, normalized[current_step], mask[current_step], root_index, model
        )
        delivered = tuple(delivery_history[ordinal])
        mean, covariance = _assimilate_remote(
            mean, covariance, delivered, normalized[current_step], model
        )
        if delivered:
            latest_revealed[np.asarray(delivered, dtype=np.int64)] = ordinal
        if root_used:
            latest_revealed[root_index] = ordinal
        revealed_through = ordinal
    return mean, covariance, revealed_through


def _selection_cut(
    *, checkpoint_mean: np.ndarray, checkpoint_covariance: np.ndarray,
    revealed_through: int, ordinal: int, normalized: np.ndarray, mask: np.ndarray,
    h12_trace: ActionTrace, root_index: int, model: IntelEventModel,
) -> tuple[np.ndarray, np.ndarray, bool]:
    mean, covariance = checkpoint_mean.copy(), checkpoint_covariance.copy()
    root_used = False
    for replay_ordinal in range(revealed_through + 1, ordinal + 1):
        if replay_ordinal:
            mean = model.predict(mean)
            covariance = model.predict_covariance(covariance)
        current_step = h12_trace.steps[replay_ordinal].current_step
        mean, covariance, used = _root_first(
            mean, covariance, normalized[current_step], mask[current_step], root_index, model
        )
        if replay_ordinal == ordinal:
            root_used = used
    return mean, covariance, root_used


def run_delayed_receiver_teacher(
    *, raw_values: np.ndarray, observed: np.ndarray, model: IntelEventModel,
    calibration: TriggerCalibration, h12_trace: ActionTrace, indices: Sequence[int],
    tree: DirectedDataTree, node_ids: Sequence[str], fit_availability: np.ndarray,
    delivery_probabilities: np.ndarray, expected_work_weights: np.ndarray,
    receipt_delay_steps: int, transport_seed: int, outcome_namespace: str,
    transport: DynamicTeacherTransport = DynamicTeacherTransport(), block_steps: int = 48,
) -> DelayedReceiverTeacherResult:
    """Run one closed-loop delayed exact-receipt information ceiling."""

    if not isinstance(model, IntelEventModel) or not isinstance(calibration, TriggerCalibration):
        raise TypeError("model and calibration must be Intel fitted objects")
    if not isinstance(tree, DirectedDataTree) or not isinstance(transport, DynamicTeacherTransport):
        raise TypeError("tree and transport must use Intel receiver-delay types")
    if type(receipt_delay_steps) is not int or receipt_delay_steps not in RECEIPT_DELAY_STEPS:
        raise ValueError("Intel receiver delay is not frozen")
    values, mask, ids, availability, probabilities, weights = _validate_inputs(
        raw_values=raw_values, observed=observed, model=model, h12_trace=h12_trace,
        indices=indices, tree=tree, node_ids=node_ids, fit_availability=fit_availability,
        delivery_probabilities=delivery_probabilities,
        expected_work_weights=expected_work_weights, mode="exact_receipt_dynamic",
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        block_steps=block_steps,
    )
    normalized = model.normalize(values, mask)
    root_index = ids.index(tree.root)
    index_for_id = {node: index for index, node in enumerate(ids)}
    checkpoint_mean = np.zeros(model.node_count, dtype=np.float64)
    checkpoint_covariance = model.initial_covariance.copy()
    revealed_through = -1
    latest_revealed = np.full(model.node_count, -1, dtype=np.int64)
    scoring_mean = np.zeros(model.node_count, dtype=np.float64)
    scoring_covariance = model.initial_covariance.copy()
    delivery_history: list[tuple[int, ...]] = []
    scoring_predictions: list[np.ndarray] = []
    action_steps: list[ActionStep] = []
    audit_steps: list[DelayedReceiverStep] = []
    step_simulations: list[AggregateSimulationResult] = []
    action_digest = hashlib.sha256()
    sensing = statuses = 0

    for ordinal, envelope_step in enumerate(h12_trace.steps):
        cutoff = max(-1, ordinal - receipt_delay_steps)
        checkpoint_mean, checkpoint_covariance, revealed_through = _advance_revealed_checkpoint(
            mean=checkpoint_mean, covariance=checkpoint_covariance,
            revealed_through=revealed_through, cutoff=cutoff,
            delivery_history=delivery_history, normalized=normalized, mask=mask,
            h12_trace=h12_trace, root_index=root_index, model=model,
            latest_revealed=latest_revealed,
        )
        mean_at_cut, covariance_at_cut, root_used = _selection_cut(
            checkpoint_mean=checkpoint_mean, checkpoint_covariance=checkpoint_covariance,
            revealed_through=revealed_through, ordinal=ordinal, normalized=normalized,
            mask=mask, h12_trace=h12_trace, root_index=root_index, model=model,
        )
        current_step = envelope_step.current_step
        current_mask = mask[current_step]
        current_values = normalized[current_step]
        sensing += int(current_mask.sum())
        statuses += int((~current_mask).sum())
        envelope = tuple(sorted(node for node in envelope_step.selected if node != root_index))
        if len(envelope) != len(set(envelope)):
            raise ValueError("Intel H12 envelope contains duplicate nodes")
        allowance = float(weights[np.asarray(envelope, dtype=np.int64)].sum())
        candidates = tuple(int(node) for node in np.flatnonzero(current_mask) if node != root_index)
        if ordinal == 0:
            if not set(envelope).issubset(candidates):
                raise ValueError("Intel H12 bootstrap requests unavailable reporters")
            selected_order = envelope
        else:
            selected_order, _, _ = _choose_reporters(
                mode="exact_receipt_dynamic", count=len(envelope), allowance=allowance,
                candidates=candidates, mean=mean_at_cut, covariance=covariance_at_cut,
                current_values=current_values, model=model,
                delivery_probabilities=probabilities, work_weights=weights,
                ages=ordinal - latest_revealed,
            )
        selected_nonroot = tuple(sorted(selected_order))
        selected_work = float(weights[np.asarray(selected_nonroot, dtype=np.int64)].sum())
        if len(selected_nonroot) != len(envelope) or selected_work > allowance + _WORK_TOLERANCE:
            raise AssertionError("Intel delayed receiver teacher violated the H12 envelope")
        selected = tuple(sorted(selected_nonroot + ((root_index,) if root_used else ())))
        simulation = _simulate_step(
            tree=tree, selected=selected_nonroot, node_ids=ids, current_step=current_step,
            transport_seed=transport_seed, outcome_namespace=outcome_namespace,
            transport=transport,
        )
        step_simulations.append(simulation)
        delivered = tuple(sorted(
            index_for_id[outcome.packet.source] for outcome in simulation.outcomes
            if outcome.delivered and outcome.latency_us is not None
            and outcome.latency_us <= transport.deadline_us
        ))
        delivery_history.append(delivered)
        action_steps.append(ActionStep(
            ordinal, current_step, envelope_step.target_step, selected, (), (), ()
        ))
        action_digest.update(json.dumps(selected, separators=(",", ":")).encode())
        audit_steps.append(DelayedReceiverStep(
            ordinal, current_step, envelope_step.target_step, receipt_delay_steps,
            revealed_through, len(envelope), envelope, selected_order, selected_nonroot,
            delivered, root_used, allowance, selected_work,
            _sha(_simulation_document((simulation,))),
        ))

        if ordinal:
            scoring_mean = model.predict(scoring_mean)
            scoring_covariance = model.predict_covariance(scoring_covariance)
        scoring_mean, scoring_covariance, scoring_root = _root_first(
            scoring_mean, scoring_covariance, current_values, current_mask, root_index, model
        )
        if scoring_root != root_used:
            raise AssertionError("Intel delayed receiver root visibility drifted")
        scoring_mean, scoring_covariance = _assimilate_remote(
            scoring_mean, scoring_covariance, delivered, current_values, model
        )
        scoring_predictions.append(model.predict(scoring_mean))

    reports = sum(len(step.selected) for step in action_steps)
    source_trace = ActionTrace(
        "event_r20", tuple(action_steps), reports, reports - len(action_steps[0].selected),
        sensing, statuses, len(action_steps) * model.node_count, action_digest.hexdigest(),
    )
    source_trace_id = f"event_r20_delayed_exact_receipt_d{receipt_delay_steps}"
    mechanism = LinkMechanism(
        f"{source_trace_id}__teacher_full", source_trace_id, "full", "received",
        transport.max_retries, False, False, False,
        "privileged_delayed_receiver_state_teacher",
    )
    packets = tuple(
        AggregatePacket(step.current_step, "temperature_measurement", ids[node], transport.payload_bytes)
        for step, audit in zip(action_steps, audit_steps) for node in audit.selected_nonroot
    )
    batch_simulation = simulate_directed_aggregate_v2(
        tree, packets, transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        **_transport_kwargs(transport),
    )
    stepwise_transport = _simulation_document(step_simulations)
    batch_transport = _simulation_document((batch_simulation,))
    if stepwise_transport != batch_transport:
        raise AssertionError("Intel delayed receiver stepwise/batch transport drifted")
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=source_trace, source_trace_id=source_trace_id, tree=tree,
        node_ids=ids, fit_availability=availability, mechanism=mechanism,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        block_steps=block_steps, transport_key_schema="edge_v2",
        **{key: value for key, value in asdict(transport).items() if key != "max_retries"},
    )
    visible_rows = tuple(
        tuple(sorted(row.delivered_nonroot + ((root_index,) if row.root_local_used else ())))
        for row in audit_steps
    )
    replay_rows = tuple(tuple(map(int, np.flatnonzero(row))) for row in linked.decoded.selected)
    if replay_rows != visible_rows:
        raise AssertionError("Intel delayed receiver stepwise/batch delivery drifted")
    network = linked.summary["network"]
    requested_reports = sum(len(row.selected_nonroot) for row in audit_steps)
    if int(network["requested_network_reports"]) != requested_reports:
        raise AssertionError("Intel delayed receiver batch report count drifted")
    accounting = {
        "totals": {name: network[name] for name in batch_transport["totals"]},
        "per_node": network["per_node"],
        "maximum_per_node": network["maximum_per_node"],
    }
    if accounting != {name: batch_transport[name] for name in accounting}:
        raise AssertionError("Intel delayed receiver link accounting replay drifted")
    prediction_error = float(np.max(np.abs(
        np.asarray(scoring_predictions, dtype=np.float64) - linked.decoded.predictions
    )))
    if not np.allclose(scoring_predictions, linked.decoded.predictions,
                       rtol=_PREDICTION_ATOL, atol=_PREDICTION_ATOL):
        raise AssertionError("Intel delayed receiver prediction replay drifted")
    return DelayedReceiverTeacherResult(
        receipt_delay_steps, source_trace, linked, tuple(audit_steps),
        sum(row.selected_expected_work for row in audit_steps),
        sum(row.expected_work_allowance for row in audit_steps), requested_reports,
        sum(row.envelope_nonroot for row in audit_steps), _delivery_sha(visible_rows),
        _sha(stepwise_transport), prediction_error,
    )


__all__ = ["RECEIPT_DELAY_STEPS", "DelayedReceiverStep",
           "DelayedReceiverTeacherResult", "run_delayed_receiver_teacher"]
