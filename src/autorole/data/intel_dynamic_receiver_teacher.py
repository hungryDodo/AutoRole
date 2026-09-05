"""Privileged receiver-state teachers for bounded Intel diagnostics.

These teachers see every currently available value before choosing reporters and
coordinate those choices globally.  They are opportunity ceilings, never
deployable policies or admission-eligible evidence.  The exact-receipt variants
may use a transport result only after the action for that logical step is frozen.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_directed_link import (
    AggregatePacket,
    AggregateSimulationResult,
    DirectedDataTree,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import LinkMechanism, LinkMechanismRun, run_link_mechanism
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel, kalman_update


TEACHER_MODES = ("modeled_no_feedback_dynamic", "exact_receipt_dynamic", "exact_receipt_coverage")
_SELECTOR_FAMILY = "event_r20"
_WORK_TOLERANCE = 1.0e-7
_PREDICTION_ATOL = 1.0e-9


@dataclass(frozen=True)
class DynamicTeacherTransport:
    payload_bytes: int = 2
    frame_overhead_bytes: int = 9
    ack_bytes: int = 4
    bitrate_bps: int = 250_000
    propagation_delay_us: int = 1
    ack_turnaround_us: int = 192
    retry_backoff_us: int = 320
    deadline_us: int = 100_000
    max_retries: int = 1

    def __post_init__(self) -> None:
        positive = (self.payload_bytes, self.ack_bytes, self.bitrate_bps, self.deadline_us)
        nonnegative = (self.frame_overhead_bytes, self.propagation_delay_us,
                       self.ack_turnaround_us, self.retry_backoff_us)
        if (any(type(value) is not int or value <= 0 for value in positive)
                or any(type(value) is not int or value < 0 for value in nonnegative)
                or type(self.max_retries) is not int or self.max_retries not in (0, 1)):
            raise ValueError("Intel dynamic-teacher transport is invalid")


@dataclass(frozen=True)
class DynamicTeacherStep:
    ordinal: int
    current_step: int
    target_step: int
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
        ordered_sets = (self.envelope_nodes, self.selected_nonroot,
                        self.delivered_nonroot)
        if (self.ordinal < 0 or self.current_step < 0
            or self.target_step != self.current_step + 1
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
            or len(self.transport_sha256) != 64):
            raise ValueError("Intel dynamic-teacher step is invalid")


@dataclass(frozen=True)
class DynamicReceiverTeacherResult:
    mode: str
    source_trace: ActionTrace
    linked: LinkMechanismRun
    step_rows: tuple[DynamicTeacherStep, ...]
    expected_path_work: float
    envelope_expected_path_work: float
    requested_network_reports: int
    envelope_network_reports: int
    stepwise_delivery_sha256: str
    stepwise_transport_sha256: str
    prediction_replay_max_abs_error: float | None
    privileged: bool = True
    admission_eligible: bool = False
    exact_batch_replay_verified: bool = True

    def __post_init__(self) -> None:
        selected_work = sum(row.selected_expected_work for row in self.step_rows)
        envelope_work = sum(row.expected_work_allowance for row in self.step_rows)
        modeled = self.mode == "modeled_no_feedback_dynamic"
        prediction_invalid = (
            modeled and self.prediction_replay_max_abs_error is not None
        ) or (
            not modeled and (
                self.prediction_replay_max_abs_error is None
                or not math.isfinite(self.prediction_replay_max_abs_error)
                or self.prediction_replay_max_abs_error > _PREDICTION_ATOL))
        if (self.mode not in TEACHER_MODES
            or not isinstance(self.source_trace, ActionTrace)
            or not isinstance(self.linked, LinkMechanismRun)
            or len(self.step_rows) != len(self.source_trace.steps)
            or any(row.ordinal != index for index, row in enumerate(self.step_rows))
            or not math.isclose(self.expected_path_work, selected_work, abs_tol=1e-7)
            or not math.isclose(self.envelope_expected_path_work, envelope_work, abs_tol=1e-7)
            or self.requested_network_reports != sum(
                len(row.selected_nonroot) for row in self.step_rows)
            or self.envelope_network_reports != sum(
                row.envelope_nonroot for row in self.step_rows)
            or len(self.stepwise_delivery_sha256) != 64
            or len(self.stepwise_transport_sha256) != 64
            or prediction_invalid
            or self.privileged is not True
            or self.admission_eligible is not False
            or self.exact_batch_replay_verified is not True):
            raise ValueError("Intel dynamic receiver teacher result is invalid")

    @property
    def decoded(self):
        """The full-covariance batch replay decoded trace."""
        return self.linked.decoded

    @property
    def network(self):
        """The batch replay's aggregate-IID transport accounting."""
        return self.linked.summary["network"]

    @property
    def stepwise_delivery_sha(self) -> str:
        """Compatibility alias for the explicitly suffixed digest field."""
        return self.stepwise_delivery_sha256


def dynamic_receiver_marginal(mean: np.ndarray, covariance: np.ndarray,
                              current_values: np.ndarray, node: int,
                              model: IntelEventModel, delivery_probability: float) -> float:
    """Expected next-step squared reconstruction reduction for one report."""

    state = np.asarray(mean, dtype=np.float64)
    posterior = np.asarray(covariance, dtype=np.float64)
    values = np.asarray(current_values, dtype=np.float64)
    if (state.shape != (model.node_count,)
        or values.shape != state.shape
        or posterior.shape != (model.node_count, model.node_count)
        or type(node) is not int
        or not 0 <= node < model.node_count
        or not math.isfinite(delivery_probability)
        or not 0.0 <= delivery_probability <= 1.0
        or not np.all(np.isfinite(state))
        or not np.all(np.isfinite(posterior))
        or not np.isfinite(values[node])):
        raise ValueError("Intel dynamic receiver marginal input is invalid")
    column = posterior[:, node]
    denominator = posterior[node, node] + model.measurement_variance[node]
    if not math.isfinite(float(denominator)) or denominator <= 0.0:
        raise ValueError("Intel dynamic receiver marginal has invalid innovation")
    innovation = values[node] - state[node]
    gain = column / denominator
    alpha_squared = model.alpha**2
    correction = alpha_squared * innovation**2 * float(gain @ gain)
    uncertainty = alpha_squared * float(column @ column) / denominator
    return float(delivery_probability * (correction + uncertainty))


def _expected_update(mean: np.ndarray, covariance: np.ndarray, values: np.ndarray,
                     node: int, model: IntelEventModel,
                     probability: float) -> tuple[np.ndarray, np.ndarray]:
    column = covariance[:, node].copy()
    denominator = float(covariance[node, node] + model.measurement_variance[node])
    if denominator <= 0.0:
        raise ValueError("Intel dynamic teacher has invalid innovation variance")
    gain = column / denominator
    updated_mean = mean + probability * gain * (values[node] - mean[node])
    updated_covariance = covariance - probability * np.outer(column, column) / denominator
    updated_covariance = (updated_covariance + updated_covariance.T) * 0.5
    return updated_mean, updated_covariance


def _root_first(mean: np.ndarray, covariance: np.ndarray, normalized_row: np.ndarray,
                observed_row: np.ndarray, root_index: int,
                model: IntelEventModel) -> tuple[np.ndarray, np.ndarray, bool]:
    if not observed_row[root_index]:
        return mean.copy(), covariance.copy(), False
    nodes = np.asarray((root_index,), dtype=np.int64)
    updated = kalman_update(mean, covariance, nodes, normalized_row[nodes],
                            model.measurement_variance[nodes])
    return *updated, True


def _choose_reporters(*, mode: str, count: int, allowance: float,
                      candidates: tuple[int, ...], mean: np.ndarray,
                      covariance: np.ndarray, current_values: np.ndarray,
                      model: IntelEventModel, delivery_probabilities: np.ndarray,
                      work_weights: np.ndarray,
                      ages: np.ndarray) -> tuple[tuple[int, ...], np.ndarray, np.ndarray]:
    chosen: list[int] = []
    working_mean, working_covariance = mean.copy(), covariance.copy()
    budget_left = float(allowance)
    while len(chosen) < count:
        slots_left = count - len(chosen)
        feasible = []
        for node in candidates:
            if node in chosen:
                continue
            remaining = sorted(work_weights[other] for other in candidates
                               if other not in chosen and other != node)
            need = slots_left - 1
            if (len(remaining) >= need
                and work_weights[node] + sum(remaining[:need])
                <= budget_left + _WORK_TOLERANCE):
                value = dynamic_receiver_marginal(
                    working_mean, working_covariance, current_values, node, model,
                    float(delivery_probabilities[node]))
                key = ((float(ages[node]), value, -node)
                       if mode == "exact_receipt_coverage"
                       else (value, float(ages[node]), -node))
                feasible.append((key, node))
        if not feasible:
            raise ValueError("Intel dynamic teacher cannot fill the H12 envelope")
        node = max(feasible)[1]
        chosen.append(node)
        budget_left -= float(work_weights[node])
        working_mean, working_covariance = _expected_update(
            working_mean, working_covariance, current_values, node, model,
            float(delivery_probabilities[node]))
    return tuple(chosen), working_mean, working_covariance


def _transport_kwargs(transport: DynamicTeacherTransport) -> dict[str, int]:
    return {
        "max_retries": transport.max_retries,
        "frame_overhead_bytes": transport.frame_overhead_bytes,
        "ack_bytes": transport.ack_bytes,
        "bitrate_bps": transport.bitrate_bps,
        "propagation_delay_us": transport.propagation_delay_us,
        "ack_turnaround_us": transport.ack_turnaround_us,
        "retry_backoff_us": transport.retry_backoff_us,
    }


def _simulate_step(*, tree: DirectedDataTree, selected: Sequence[int],
                   node_ids: tuple[str, ...], current_step: int,
                   transport_seed: int, outcome_namespace: str,
                   transport: DynamicTeacherTransport) -> AggregateSimulationResult:
    packets = tuple(
        AggregatePacket(current_step, "temperature_measurement", node_ids[node],
                        transport.payload_bytes)
        for node in selected
    )
    return simulate_directed_aggregate_v2(
        tree, packets, transport_seed=transport_seed,
        outcome_namespace=outcome_namespace, **_transport_kwargs(transport))


def _simulation_document(simulations: Sequence[AggregateSimulationResult]
                         ) -> dict[str, object]:
    """Canonicalize concatenated step simulations as one batch simulation."""

    rows = tuple(simulations)
    if not rows:
        raise ValueError("Intel dynamic teacher transport replay is empty")
    semantics = {(row.link_semantics, row.native_trace, row.accounting_semantics)
                 for row in rows}
    if len(semantics) != 1:
        raise AssertionError("Intel dynamic teacher step transport semantics drifted")
    nodes = tuple(row.node_id for row in rows[0].per_node)
    fields = tuple(asdict(rows[0].totals))
    totals = {name: sum(getattr(row.totals, name) for row in rows) for name in fields}
    per_node = []
    for node in nodes:
        work = {name: sum(getattr(row.work_for(node), name) for row in rows)
                for name in fields}
        per_node.append({"node_id": node, **work})
    maxima = {name: max(row[name] for row in per_node) for name in fields}
    outcomes = [outcome for row in rows for outcome in row.outcomes]
    latencies = [outcome.latency_us for outcome in outcomes if outcome.delivered]
    return {"schema": "autorole.intel-dynamic-teacher-edge-v2-replay.v1",
        "outcomes": [{"semantic_key": outcome.packet.semantic_key,
                      "record": asdict(outcome)} for outcome in outcomes],
        "totals": totals,
        "per_node": per_node,
        "maximum_per_node": maxima,
        "mean_delivery_latency_us": sum(latencies) / len(latencies) if latencies else None,
        "maximum_delivery_latency_us": max(latencies, default=None),
        "link_semantics": rows[0].link_semantics,
        "native_trace": rows[0].native_trace,
        "accounting_semantics": rows[0].accounting_semantics,
    }


def _sha(document: object) -> str:
    raw = json.dumps(document, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _delivery_sha(rows: Sequence[Sequence[int]]) -> str:
    return _sha({
        "schema": "autorole.intel-dynamic-teacher-delivery.v1",
        "visible_nodes": [list(map(int, row)) for row in rows],
    })


def _validate_inputs(*, raw_values: np.ndarray, observed: np.ndarray,
                     model: IntelEventModel, h12_trace: ActionTrace,
                     tree: DirectedDataTree, node_ids: Sequence[str],
                     indices: Sequence[int], fit_availability: np.ndarray,
                     delivery_probabilities: np.ndarray,
                     expected_work_weights: np.ndarray, mode: str,
                     transport_seed: int, outcome_namespace: str,
                     block_steps: int) -> tuple[np.ndarray, np.ndarray, tuple[str, ...],
                                np.ndarray, np.ndarray, np.ndarray]:
    if not isinstance(h12_trace, ActionTrace):
        raise TypeError("h12_trace must be an Intel ActionTrace")
    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    ids = tuple(str(node) for node in node_ids)
    availability = np.asarray(fit_availability, dtype=np.float64)
    probabilities = np.asarray(delivery_probabilities, dtype=np.float64)
    weights = np.asarray(expected_work_weights, dtype=np.float64)
    node_count = model.node_count
    steps = h12_trace.steps
    ordered = np.asarray(tuple(indices), dtype=np.int64)
    vector_invalid = any((
        availability.shape != (node_count,), probabilities.shape != (node_count,),
        weights.shape != (node_count,), np.any(~np.isfinite(availability)),
        np.any((availability < 0.0) | (availability > 1.0)),
        np.any(~np.isfinite(probabilities)),
        np.any((probabilities < 0.0) | (probabilities > 1.0)),
        np.any(~np.isfinite(weights)), np.any(weights < 0.0),
    ))
    trace_invalid = (
        h12_trace.selector != _SELECTOR_FAMILY or len(steps) < 2
        or ordered.shape != (len(steps) + 1,)
        or not np.array_equal(ordered[:-1], [step.current_step for step in steps])
        or not np.array_equal(ordered[1:], [step.target_step for step in steps])
        or any(step.current_step >= len(values) or step.target_step >= len(values)
               or any(node < 0 or node >= node_count for node in step.selected)
               or (index and step.current_step != steps[index - 1].current_step + 1)
               for index, step in enumerate(steps)))
    if (mode not in TEACHER_MODES or values.ndim != 2 or mask.shape != values.shape
        or values.shape[1] != node_count or not np.all(np.isfinite(values[mask]))
        or len(ids) != node_count or len(set(ids)) != node_count
        or set(ids) != set(tree.matrix.node_ids) or vector_invalid or trace_invalid
        or type(transport_seed) is not int or transport_seed < 0
        or not isinstance(outcome_namespace, str) or not outcome_namespace
        or type(block_steps) is not int or block_steps <= 0):
        raise ValueError("Intel dynamic receiver teacher input is invalid")
    root_index = ids.index(tree.root)
    if abs(float(weights[root_index])) > _WORK_TOLERANCE:
        raise ValueError("Intel dynamic teacher root work must be zero")
    return values, mask, ids, availability, probabilities, weights


def run_dynamic_receiver_teacher(*, raw_values: np.ndarray, observed: np.ndarray,
                                 model: IntelEventModel,
                                 calibration: TriggerCalibration,
                                 h12_trace: ActionTrace, indices: Sequence[int],
                                 tree: DirectedDataTree,
                                 node_ids: Sequence[str], fit_availability: np.ndarray,
                                 delivery_probabilities: np.ndarray,
                                 expected_work_weights: np.ndarray, mode: str,
                                 transport_seed: int, outcome_namespace: str,
                                 transport: DynamicTeacherTransport = DynamicTeacherTransport(),
                                 block_steps: int = 48) -> DynamicReceiverTeacherResult:
    """Build, transport, and exactly batch-replay one privileged teacher trace."""

    if not isinstance(model, IntelEventModel) or not isinstance(calibration, TriggerCalibration):
        raise TypeError("model and calibration must be Intel fitted objects")
    if not isinstance(tree, DirectedDataTree) or not isinstance(transport, DynamicTeacherTransport):
        raise TypeError("tree and transport must use Intel dynamic-teacher types")
    values, mask, ids, availability, probabilities, weights = _validate_inputs(
        raw_values=raw_values, observed=observed, model=model, h12_trace=h12_trace,
        indices=indices, tree=tree, node_ids=node_ids,
        fit_availability=fit_availability,
        delivery_probabilities=delivery_probabilities,
        expected_work_weights=expected_work_weights, mode=mode,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        block_steps=block_steps)
    normalized = model.normalize(values, mask)
    root_index = ids.index(tree.root)
    mean = np.zeros(model.node_count, dtype=np.float64)
    covariance = model.initial_covariance.copy()
    latest_receipt = np.full(model.node_count, -1, dtype=np.int64)
    expected_age = np.ones(model.node_count, dtype=np.float64)
    action_digest = hashlib.sha256()
    action_steps: list[ActionStep] = []
    audit_steps: list[DynamicTeacherStep] = []
    visible_rows: list[tuple[int, ...]] = []
    step_simulations: list[AggregateSimulationResult] = []
    exact_predictions: list[np.ndarray] = []
    index_for_id = {node: index for index, node in enumerate(ids)}
    sensing = statuses = 0

    for ordinal, envelope_step in enumerate(h12_trace.steps):
        current_step = envelope_step.current_step
        if ordinal:
            mean = model.predict(mean)
            covariance = model.predict_covariance(covariance)
        current_mask = mask[current_step]
        current_values = normalized[current_step]
        sensing += int(current_mask.sum())
        statuses += int((~current_mask).sum())
        mean_at_cut, covariance_at_cut, root_used = _root_first(
            mean, covariance, current_values, current_mask, root_index, model)
        envelope = tuple(sorted(node for node in envelope_step.selected
                                if node != root_index))
        if len(envelope) != len(set(envelope)):
            raise ValueError("Intel H12 envelope contains duplicate nodes")
        allowance = float(weights[np.asarray(envelope, dtype=np.int64)].sum())
        candidates = tuple(int(node) for node in np.flatnonzero(current_mask)
                           if node != root_index)
        if ordinal == 0:
            if not set(envelope).issubset(candidates):
                raise ValueError("Intel H12 bootstrap requests unavailable reporters")
            selected_order = envelope
            working_mean, working_covariance = mean_at_cut, covariance_at_cut
            for node in selected_order:
                working_mean, working_covariance = _expected_update(
                    working_mean, working_covariance, current_values, node, model,
                    float(probabilities[node]))
        else:
            ages = (expected_age if mode == "modeled_no_feedback_dynamic"
                    else ordinal - latest_receipt)
            selected_order, working_mean, working_covariance = _choose_reporters(
                mode=mode, count=len(envelope), allowance=allowance,
                candidates=candidates, mean=mean_at_cut, covariance=covariance_at_cut,
                current_values=current_values,
                model=model,
                delivery_probabilities=probabilities,
                work_weights=weights, ages=ages)
        selected_nonroot = tuple(sorted(selected_order))
        selected_work = float(weights[np.asarray(selected_nonroot, dtype=np.int64)].sum())
        if (len(selected_nonroot) != len(envelope)
                or selected_work > allowance + _WORK_TOLERANCE):
            raise AssertionError("Intel dynamic teacher violated the H12 envelope")
        selected = tuple(sorted(selected_nonroot + ((root_index,) if root_used else ())))
        step_simulation = _simulate_step(
            tree=tree, selected=selected_nonroot, node_ids=ids,
            current_step=current_step, transport_seed=transport_seed,
            outcome_namespace=outcome_namespace, transport=transport)
        step_simulations.append(step_simulation)
        delivered = tuple(sorted(
            index_for_id[outcome.packet.source]
            for outcome in step_simulation.outcomes
            if outcome.delivered and outcome.latency_us is not None
            and outcome.latency_us <= transport.deadline_us
        ))
        visible = tuple(sorted(delivered + ((root_index,) if root_used else ())))
        visible_rows.append(visible)
        action_steps.append(ActionStep(
            ordinal, current_step, envelope_step.target_step, selected, (), (), ()))
        action_digest.update(json.dumps(selected, separators=(",", ":")).encode())
        audit_steps.append(DynamicTeacherStep(
            ordinal, current_step, envelope_step.target_step, len(envelope), envelope,
            selected_order, selected_nonroot, delivered, root_used, allowance,
            selected_work, _sha(_simulation_document((step_simulation,)))))

        if mode == "modeled_no_feedback_dynamic":
            mean, covariance = working_mean, working_covariance
            selected_set = set(selected_nonroot)
            for node in range(model.node_count):
                if node == root_index and root_used:
                    expected_age[node] = 1.0
                elif node in selected_set:
                    expected_age[node] = 1.0 + (1.0 - probabilities[node]) * expected_age[node]
                else:
                    expected_age[node] += 1.0
        else:
            mean, covariance = mean_at_cut, covariance_at_cut
            if delivered:
                delivered_array = np.asarray(delivered, dtype=np.int64)
                mean, covariance = kalman_update(
                    mean, covariance, delivered_array, current_values[delivered_array],
                    model.measurement_variance[delivered_array])
                latest_receipt[delivered_array] = ordinal
            if root_used:
                latest_receipt[root_index] = ordinal
            exact_predictions.append(model.predict(mean))

    reports = sum(len(step.selected) for step in action_steps)
    source_trace = ActionTrace(
        _SELECTOR_FAMILY, tuple(action_steps), reports,
        reports - len(action_steps[0].selected), sensing, statuses,
        len(action_steps) * model.node_count, action_digest.hexdigest())
    source_trace_id = f"event_r20_{mode}"
    mechanism = LinkMechanism(
        f"{source_trace_id}__teacher_full", source_trace_id, "full", "received",
        transport.max_retries, False, False, False,
        "privileged_dynamic_receiver_teacher")
    packets = tuple(
        AggregatePacket(step.current_step, "temperature_measurement", ids[node],
                        transport.payload_bytes)
        for step, audit in zip(action_steps, audit_steps)
        for node in audit.selected_nonroot
    )
    batch_simulation = simulate_directed_aggregate_v2(
        tree, packets, transport_seed=transport_seed,
        outcome_namespace=outcome_namespace, **_transport_kwargs(transport))
    stepwise_transport = _simulation_document(step_simulations)
    batch_transport = _simulation_document((batch_simulation,))
    if stepwise_transport != batch_transport:
        raise AssertionError("Intel dynamic teacher stepwise/batch transport drifted")
    transport_sha = _sha(stepwise_transport)
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=source_trace, source_trace_id=source_trace_id, tree=tree,
        node_ids=ids, fit_availability=availability, mechanism=mechanism,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        block_steps=block_steps, transport_key_schema="edge_v2",
        **{key: value for key, value in asdict(transport).items()
           if key != "max_retries"})
    replay_rows = tuple(tuple(map(int, np.flatnonzero(row)))
                        for row in linked.decoded.selected)
    if replay_rows != tuple(visible_rows):
        raise AssertionError("Intel dynamic teacher stepwise/batch delivery drifted")
    network = linked.summary["network"]
    replay_reports = int(network["requested_network_reports"])
    requested_reports = sum(len(row.selected_nonroot) for row in audit_steps)
    if replay_reports != requested_reports:
        raise AssertionError("Intel dynamic teacher batch report count drifted")
    accounting = {
        "totals": {name: network[name] for name in batch_transport["totals"]},
        "per_node": network["per_node"],
        "maximum_per_node": network["maximum_per_node"],
    }
    if accounting != {name: batch_transport[name] for name in accounting}:
        raise AssertionError("Intel dynamic teacher link accounting replay drifted")
    prediction_error = None
    if mode != "modeled_no_feedback_dynamic":
        stepwise_predictions = np.asarray(exact_predictions, dtype=np.float64)
        prediction_error = float(np.max(np.abs(
            stepwise_predictions - linked.decoded.predictions)))
        if not np.allclose(
            stepwise_predictions, linked.decoded.predictions,
            rtol=_PREDICTION_ATOL, atol=_PREDICTION_ATOL,
        ):
            raise AssertionError("Intel dynamic teacher prediction replay drifted")
    return DynamicReceiverTeacherResult(
        mode=mode,
        source_trace=source_trace,
        linked=linked,
        step_rows=tuple(audit_steps),
        expected_path_work=sum(row.selected_expected_work for row in audit_steps),
        envelope_expected_path_work=sum(row.expected_work_allowance for row in audit_steps),
        requested_network_reports=requested_reports,
        envelope_network_reports=sum(row.envelope_nonroot for row in audit_steps),
        stepwise_delivery_sha256=_delivery_sha(visible_rows),
        stepwise_transport_sha256=transport_sha,
        prediction_replay_max_abs_error=prediction_error,
    )


__all__ = [
    "TEACHER_MODES",
    "DynamicReceiverTeacherResult",
    "DynamicTeacherStep",
    "DynamicTeacherTransport",
    "dynamic_receiver_marginal",
    "run_dynamic_receiver_teacher",
]
