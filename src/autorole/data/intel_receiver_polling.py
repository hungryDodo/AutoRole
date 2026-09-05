"""Receiver-driven sensing schedules for the Intel report-only task.

The sink chooses a reporter role set before remote nodes observe the current
sample.  Selection may use only the receiver covariance and delivery history
through the previous ordinal.  The resulting schedule is an architectural
ceiling until its downstream grant is transported and charged.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Sequence

import numpy as np

from autorole.data.intel_directed_data_v2 import simulate_directed_aggregate_v2
from autorole.data.intel_directed_link import AggregatePacket, DirectedDataTree
from autorole.data.intel_dynamic_receiver_teacher import (
    DynamicTeacherTransport,
    _simulation_document,
    _transport_kwargs,
)
from autorole.data.intel_event_attribution import ActionStep, ActionTrace
from autorole.data.intel_event_link_mechanisms import (
    LinkMechanism,
    LinkMechanismRun,
    run_link_mechanism,
)
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_event_model import IntelEventModel, kalman_update


POLLING_MODES = (
    "periodic",
    "static_covariance",
    "receiver_covariance",
    "receiver_age_covariance",
)
_SELECTOR_CARRIER = "periodic_k4"
_PREDICTION_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class ReceiverPollingStep:
    ordinal: int
    current_step: int
    target_step: int
    scheduled_nonroot: tuple[int, ...]
    observed_nonroot: tuple[int, ...]
    delivered_nonroot: tuple[int, ...]
    root_observed: bool
    role_changes: int
    schedule_refreshed: bool
    scheduled_expected_path_work: float
    issued_expected_path_work: float

    def __post_init__(self) -> None:
        node_sets = (
            self.scheduled_nonroot,
            self.observed_nonroot,
            self.delivered_nonroot,
        )
        if (
            self.ordinal < 0
            or self.current_step < 0
            or self.target_step != self.current_step + 1
            or any(tuple(sorted(set(row))) != row for row in node_sets)
            or not set(self.observed_nonroot).issubset(self.scheduled_nonroot)
            or not set(self.delivered_nonroot).issubset(self.observed_nonroot)
            or type(self.root_observed) is not bool
            or type(self.schedule_refreshed) is not bool
            or self.role_changes < 0
            or not math.isfinite(self.scheduled_expected_path_work)
            or not math.isfinite(self.issued_expected_path_work)
            or self.issued_expected_path_work < 0.0
            or self.scheduled_expected_path_work < self.issued_expected_path_work
        ):
            raise ValueError("Intel receiver-polling step is invalid")


@dataclass(frozen=True)
class ReceiverPollingResult:
    mode: str
    budget_count: int
    lease_steps: int
    source_trace: ActionTrace
    linked: LinkMechanismRun
    step_rows: tuple[ReceiverPollingStep, ...]
    schedule_sha256: str
    stepwise_transport_sha256: str
    scheduled_sensing_attempts: int
    remote_sensing_attempts: int
    missing_sensing_attempts: int
    role_updates: int
    role_transitions: int
    mean_reporter_dwell_steps: float
    scheduled_expected_path_work: float
    issued_expected_path_work: float
    prediction_replay_max_abs_error: float
    schedule_before_sense: bool = True
    current_remote_availability_visible: bool = False
    grant_charged: bool = False
    privileged: bool = True
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        scheduled = sum(row.scheduled_expected_path_work for row in self.step_rows)
        issued = sum(row.issued_expected_path_work for row in self.step_rows)
        transitions = sum(row.role_changes for row in self.step_rows)
        updates = sum(row.schedule_refreshed for row in self.step_rows)
        missing = sum(
            len(row.scheduled_nonroot) - len(row.observed_nonroot)
            for row in self.step_rows
        )
        if (
            self.mode not in POLLING_MODES
            or self.budget_count <= 0
            or self.lease_steps <= 0
            or len(self.step_rows) != len(self.source_trace.steps)
            or any(row.ordinal != index for index, row in enumerate(self.step_rows))
            or len(self.schedule_sha256) != 64
            or len(self.stepwise_transport_sha256) != 64
            or self.scheduled_sensing_attempts
            != (self.budget_count + 1) * len(self.step_rows)
            or self.remote_sensing_attempts != self.budget_count * len(self.step_rows)
            or self.missing_sensing_attempts != missing
            or self.role_updates != updates
            or self.role_transitions != transitions
            or not math.isclose(self.scheduled_expected_path_work, scheduled)
            or not math.isclose(self.issued_expected_path_work, issued)
            or not math.isfinite(self.mean_reporter_dwell_steps)
            or self.mean_reporter_dwell_steps <= 0.0
            or not math.isfinite(self.prediction_replay_max_abs_error)
            or self.prediction_replay_max_abs_error > _PREDICTION_TOLERANCE
            or self.schedule_before_sense is not True
            or self.current_remote_availability_visible is not False
            or self.grant_charged is not False
            or self.privileged is not True
            or self.admission_eligible is not False
        ):
            raise ValueError("Intel receiver-polling result is invalid")

    @property
    def decoded(self):
        return self.linked.decoded

    @property
    def network(self):
        return self.linked.summary["network"]


def receiver_covariance_marginal(
    covariance: np.ndarray,
    node: int,
    model: IntelEventModel,
    delivery_probability: float,
) -> float:
    """Expected next-step full-field trace reduction from polling one node."""

    posterior = np.asarray(covariance, dtype=np.float64)
    if (
        posterior.shape != (model.node_count, model.node_count)
        or type(node) is not int
        or not 0 <= node < model.node_count
        or not np.all(np.isfinite(posterior))
        or not math.isfinite(delivery_probability)
        or not 0.0 <= delivery_probability <= 1.0
    ):
        raise ValueError("Intel receiver-polling marginal input is invalid")
    column = posterior[:, node]
    denominator = float(posterior[node, node] + model.measurement_variance[node])
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ValueError("Intel receiver-polling innovation variance is invalid")
    return float(
        delivery_probability
        * model.alpha**2
        * float(column @ column)
        / denominator
    )


def _expected_covariance_update(
    covariance: np.ndarray,
    node: int,
    model: IntelEventModel,
    probability: float,
) -> np.ndarray:
    column = covariance[:, node].copy()
    denominator = float(covariance[node, node] + model.measurement_variance[node])
    updated = covariance - probability * np.outer(column, column) / denominator
    return (updated + updated.T) * 0.5


def _covariance_schedule(
    covariance: np.ndarray,
    ages: np.ndarray,
    candidates: tuple[int, ...],
    count: int,
    model: IntelEventModel,
    probabilities: np.ndarray,
    *,
    age_first: bool,
) -> tuple[int, ...]:
    work = covariance.copy()
    chosen: list[int] = []
    for _ in range(count):
        choices = []
        for node in candidates:
            if node in chosen:
                continue
            value = receiver_covariance_marginal(
                work, node, model, float(probabilities[node])
            )
            key = (
                (float(ages[node]), value, -node)
                if age_first
                else (value, float(ages[node]), -node)
            )
            choices.append((key, node))
        node = max(choices)[1]
        chosen.append(node)
        work = _expected_covariance_update(
            work, node, model, float(probabilities[node])
        )
    return tuple(sorted(chosen))


def _scheduled_nodes(
    *,
    mode: str,
    ordinal: int,
    refresh_index: int,
    previous: tuple[int, ...],
    static_nodes: tuple[int, ...],
    candidates: tuple[int, ...],
    count: int,
    mean_covariance: np.ndarray,
    latest_delivery: np.ndarray,
    model: IntelEventModel,
    probabilities: np.ndarray,
) -> tuple[int, ...]:
    if previous:
        return previous
    if mode == "periodic":
        start = (refresh_index * count) % len(candidates)
        return tuple(sorted(candidates[(start + offset) % len(candidates)]
                            for offset in range(count)))
    if mode == "static_covariance":
        return static_nodes
    ages = ordinal - latest_delivery
    return _covariance_schedule(
        mean_covariance, ages, candidates, count, model, probabilities,
        age_first=mode == "receiver_age_covariance",
    )


def _sha(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def run_receiver_polling(
    *,
    raw_values: np.ndarray,
    observed: np.ndarray,
    model: IntelEventModel,
    calibration: TriggerCalibration,
    indices: Sequence[int],
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    fit_availability: np.ndarray,
    delivery_probabilities: np.ndarray,
    expected_work_weights: np.ndarray,
    mode: str,
    budget_count: int,
    lease_steps: int,
    transport_seed: int,
    outcome_namespace: str,
    transport: DynamicTeacherTransport = DynamicTeacherTransport(),
    block_steps: int = 48,
) -> ReceiverPollingResult:
    """Schedule sensing before the current sample, then replay exact transport."""

    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    ordered = np.asarray(tuple(indices), dtype=np.int64)
    ids = tuple(map(str, node_ids))
    availability = np.asarray(fit_availability, dtype=np.float64)
    probabilities = np.asarray(delivery_probabilities, dtype=np.float64)
    weights = np.asarray(expected_work_weights, dtype=np.float64)
    node_count = model.node_count
    if (
        mode not in POLLING_MODES
        or values.ndim != 2
        or mask.shape != values.shape
        or values.shape[1] != node_count
        or len(ids) != node_count
        or len(set(ids)) != node_count
        or set(ids) != set(tree.matrix.node_ids)
        or ordered.ndim != 1
        or len(ordered) < 3
        or ordered[0] < 0
        or ordered[-1] >= len(values)
        or np.any(ordered[1:] != ordered[:-1] + 1)
        or availability.shape != (node_count,)
        or probabilities.shape != (node_count,)
        or weights.shape != (node_count,)
        or np.any(~np.isfinite(availability))
        or np.any((availability < 0.0) | (availability > 1.0))
        or np.any(~np.isfinite(probabilities))
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or type(budget_count) is not int
        or not 0 < budget_count < node_count
        or type(lease_steps) is not int
        or lease_steps <= 0
        or type(transport_seed) is not int
        or transport_seed < 0
        or not outcome_namespace
        or block_steps <= 0
    ):
        raise ValueError("Intel receiver-polling input is invalid")
    root = ids.index(tree.root)
    if weights[root] != 0.0:
        raise ValueError("Intel receiver-polling root path work must be zero")
    candidates = tuple(node for node in range(node_count) if node != root)
    if budget_count > len(candidates):
        raise ValueError("Intel receiver-polling budget exceeds remote roster")
    normalized = model.normalize(values, mask)
    static = _covariance_schedule(
        model.initial_covariance, np.zeros(node_count), candidates, budget_count,
        model, probabilities, age_first=False,
    )
    mean = np.zeros(node_count, dtype=np.float64)
    covariance = model.initial_covariance.copy()
    latest = np.full(node_count, -1, dtype=np.int64)
    schedule: tuple[int, ...] = ()
    action_steps: list[ActionStep] = []
    audit_steps: list[ReceiverPollingStep] = []
    simulations = []
    exact_predictions = []
    visible_rows = []
    action_digest = hashlib.sha256()
    schedule_digest = hashlib.sha256()
    role_entries = budget_count
    refresh_index = 0

    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        if ordinal:
            mean = model.predict(mean)
            covariance = model.predict_covariance(covariance)
        refreshed = ordinal % lease_steps == 0
        previous = schedule
        schedule = _scheduled_nodes(
            mode=mode, ordinal=ordinal, refresh_index=refresh_index,
            previous=() if refreshed else schedule, static_nodes=static,
            candidates=candidates, count=budget_count, mean_covariance=covariance,
            latest_delivery=latest, model=model, probabilities=probabilities,
        )
        if refreshed:
            refresh_index += 1
        changes = len(set(previous) ^ set(schedule)) if previous else budget_count
        if previous:
            role_entries += len(set(schedule) - set(previous))
        current_mask = mask[current_step]
        observed_remote = tuple(node for node in schedule if current_mask[node])
        root_observed = bool(current_mask[root])
        simulation = simulate_directed_aggregate_v2(
            tree,
            tuple(AggregatePacket(int(current_step), "temperature_measurement",
                                  ids[node], transport.payload_bytes)
                  for node in observed_remote),
            transport_seed=transport_seed,
            outcome_namespace=outcome_namespace,
            **_transport_kwargs(transport),
        )
        simulations.append(simulation)
        delivered = tuple(sorted(
            ids.index(outcome.packet.source)
            for outcome in simulation.outcomes
            if outcome.delivered and outcome.latency_us is not None
            and outcome.latency_us <= transport.deadline_us
        ))
        visible = tuple(sorted(delivered + ((root,) if root_observed else ())))
        visible_rows.append(visible)
        selected = tuple(sorted(observed_remote + ((root,) if root_observed else ())))
        action_steps.append(ActionStep(
            ordinal, int(current_step), int(target_step), selected, (), (), (),
        ))
        action_digest.update(json.dumps(selected, separators=(",", ":")).encode())
        schedule_digest.update(json.dumps(schedule, separators=(",", ":")).encode())
        audit_steps.append(ReceiverPollingStep(
            ordinal, int(current_step), int(target_step), schedule, observed_remote,
            delivered, root_observed, changes, refreshed,
            float(weights[list(schedule)].sum()),
            float(weights[list(observed_remote)].sum()),
        ))
        if visible:
            nodes = np.asarray(visible, dtype=np.int64)
            mean, covariance = kalman_update(
                mean, covariance, nodes, normalized[current_step, nodes],
                model.measurement_variance[nodes],
            )
            latest[nodes] = ordinal
        exact_predictions.append(model.predict(mean))

    reports = sum(len(step.selected) for step in action_steps)
    trace = ActionTrace(
        _SELECTOR_CARRIER, tuple(action_steps), reports,
        reports - len(action_steps[0].selected),
        (budget_count + 1) * len(action_steps), 0, 0,
        action_digest.hexdigest(),
    )
    source_id = f"receiver_polling_{mode}_k{budget_count}_lease{lease_steps}"
    mechanism = LinkMechanism(
        f"{source_id}__full", source_id, "full", "received",
        transport.max_retries, False, False, False,
        "unpriced_receiver_polling_ceiling",
    )
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=trace, source_trace_id=source_id, tree=tree, node_ids=ids,
        fit_availability=availability, mechanism=mechanism,
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        block_steps=block_steps, transport_key_schema="edge_v2",
        **{key: value for key, value in asdict(transport).items()
           if key != "max_retries"},
    )
    batch = simulate_directed_aggregate_v2(
        tree,
        tuple(AggregatePacket(step.current_step, "temperature_measurement", ids[node],
                              transport.payload_bytes)
              for step, row in zip(action_steps, audit_steps)
              for node in row.observed_nonroot),
        transport_seed=transport_seed,
        outcome_namespace=outcome_namespace,
        **_transport_kwargs(transport),
    )
    step_document = _simulation_document(simulations)
    batch_document = _simulation_document((batch,))
    if step_document != batch_document:
        raise AssertionError("Intel receiver-polling step/batch transport drifted")
    replay_visible = tuple(tuple(map(int, np.flatnonzero(row)))
                           for row in linked.decoded.selected)
    if replay_visible != tuple(visible_rows):
        raise AssertionError("Intel receiver-polling delivery replay drifted")
    prediction_error = float(np.max(np.abs(
        np.asarray(exact_predictions) - linked.decoded.predictions
    )))
    if not np.allclose(
        exact_predictions, linked.decoded.predictions,
        rtol=_PREDICTION_TOLERANCE, atol=_PREDICTION_TOLERANCE,
    ):
        raise AssertionError("Intel receiver-polling prediction replay drifted")
    network = linked.summary["network"]
    expected_accounting = {
        "totals": batch_document["totals"],
        "per_node": batch_document["per_node"],
        "maximum_per_node": batch_document["maximum_per_node"],
    }
    actual_accounting = {
        "totals": {name: network[name] for name in batch_document["totals"]},
        "per_node": network["per_node"],
        "maximum_per_node": network["maximum_per_node"],
    }
    if actual_accounting != expected_accounting:
        raise AssertionError("Intel receiver-polling accounting replay drifted")
    total_slots = budget_count * len(action_steps)
    return ReceiverPollingResult(
        mode, budget_count, lease_steps, trace, linked, tuple(audit_steps),
        schedule_digest.hexdigest(), _sha(step_document),
        (budget_count + 1) * len(action_steps), total_slots,
        sum(budget_count - len(row.observed_nonroot) for row in audit_steps),
        sum(row.schedule_refreshed for row in audit_steps),
        sum(row.role_changes for row in audit_steps),
        total_slots / role_entries,
        sum(row.scheduled_expected_path_work for row in audit_steps),
        sum(row.issued_expected_path_work for row in audit_steps),
        prediction_error,
    )


__all__ = [
    "POLLING_MODES",
    "ReceiverPollingResult",
    "ReceiverPollingStep",
    "receiver_covariance_marginal",
    "run_receiver_polling",
]
