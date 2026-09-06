"""Hybrid local-push and receiver-pull ceilings for the Intel field task.

The fast path is the existing fit-frozen, current-local event trigger without a
sender attempt-age heartbeat.  Before current remote values or availability are
visible, the sink may request at most one stale source using exact receiver state
through the previous ordinal.  The downstream request is deliberately unpriced:
this module decides whether a paid grant is worth implementing, not whether the
hybrid is deployable.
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
from autorole.data.intel_receiver_polling import receiver_covariance_marginal


HYBRID_PULL_MODES = ("receiver_age_covariance", "receiver_material_risk")
_SELECTOR_CARRIER = "event_r20"
_PREDICTION_TOLERANCE = 1.0e-9


@dataclass(frozen=True)
class HybridPushPullStep:
    ordinal: int
    current_step: int
    target_step: int
    pull_requested: int | None
    pull_observed: bool
    pull_duplicate_local: bool
    pull_receiver_age: int | None
    pull_priority: float | None
    local_push_nonroot: tuple[int, ...]
    selected_nonroot: tuple[int, ...]
    delivered_nonroot: tuple[int, ...]
    root_local_used: bool
    selected_expected_path_work: float
    transport_sha256: str

    def __post_init__(self) -> None:
        ordered = (
            self.local_push_nonroot,
            self.selected_nonroot,
            self.delivered_nonroot,
        )
        no_pull = self.pull_requested is None
        pull_invalid = (
            (no_pull and any((self.pull_observed, self.pull_duplicate_local,
                              self.pull_receiver_age is not None,
                              self.pull_priority is not None)))
            or (not no_pull and (
                type(self.pull_requested) is not int
                or self.pull_requested < 0
                or type(self.pull_receiver_age) is not int
                or self.pull_receiver_age <= 0
                or not isinstance(self.pull_priority, float)
                or not math.isfinite(self.pull_priority)
                or self.pull_priority < 0.0
                or self.pull_observed != (self.pull_requested in self.selected_nonroot)
                or self.pull_duplicate_local
                != (self.pull_requested in self.local_push_nonroot)
            ))
        )
        if (
            self.ordinal < 0
            or self.current_step < 0
            or self.target_step != self.current_step + 1
            or any(tuple(sorted(set(row))) != row for row in ordered)
            or not set(self.local_push_nonroot).issubset(self.selected_nonroot)
            or not set(self.delivered_nonroot).issubset(self.selected_nonroot)
            or type(self.root_local_used) is not bool
            or not math.isfinite(self.selected_expected_path_work)
            or self.selected_expected_path_work < 0.0
            or len(self.transport_sha256) != 64
            or pull_invalid
        ):
            raise ValueError("Intel hybrid push-pull step is invalid")


@dataclass(frozen=True)
class HybridPushPullResult:
    mode: str
    receiver_age_threshold: int
    source_trace: ActionTrace
    linked: LinkMechanismRun
    step_rows: tuple[HybridPushPullStep, ...]
    pull_requests: int
    observed_pull_requests: int
    duplicate_pull_requests: int
    local_push_reports: int
    requested_network_reports: int
    expected_path_work: float
    stepwise_transport_sha256: str
    prediction_replay_max_abs_error: float
    pull_updates_local_push_cache: bool
    pull_is_pre_current: bool = True
    current_remote_availability_visible_to_pull: bool = False
    downstream_grant_charged: bool = False
    privileged: bool = True
    admission_eligible: bool = False

    def __post_init__(self) -> None:
        if (
            self.mode not in HYBRID_PULL_MODES
            or self.receiver_age_threshold <= 0
            or len(self.step_rows) != len(self.source_trace.steps)
            or any(row.ordinal != index for index, row in enumerate(self.step_rows))
            or self.pull_requests != sum(row.pull_requested is not None
                                         for row in self.step_rows)
            or self.observed_pull_requests != sum(row.pull_observed
                                                  for row in self.step_rows)
            or self.duplicate_pull_requests != sum(row.pull_duplicate_local
                                                   for row in self.step_rows)
            or self.local_push_reports != sum(len(row.local_push_nonroot)
                                              for row in self.step_rows)
            or self.requested_network_reports != sum(len(row.selected_nonroot)
                                                     for row in self.step_rows)
            or not math.isclose(
                self.expected_path_work,
                sum(row.selected_expected_path_work for row in self.step_rows),
                abs_tol=1.0e-7,
            )
            or len(self.stepwise_transport_sha256) != 64
            or not math.isfinite(self.prediction_replay_max_abs_error)
            or self.prediction_replay_max_abs_error > _PREDICTION_TOLERANCE
            or type(self.pull_updates_local_push_cache) is not bool
            or self.pull_is_pre_current is not True
            or self.current_remote_availability_visible_to_pull is not False
            or self.downstream_grant_charged is not False
            or self.privileged is not True
            or self.admission_eligible is not False
        ):
            raise ValueError("Intel hybrid push-pull result is invalid")

    @property
    def decoded(self):
        return self.linked.decoded

    @property
    def network(self):
        return self.linked.summary["network"]


def _expected_absolute_excess(stddev: np.ndarray, threshold: float) -> np.ndarray:
    values = np.asarray(stddev, dtype=np.float64)
    if (
        values.ndim != 1
        or np.any(~np.isfinite(values))
        or np.any(values <= 0.0)
        or not math.isfinite(threshold)
        or threshold <= 0.0
    ):
        raise ValueError("Intel expected-excess input is invalid")
    output = np.empty_like(values)
    for index, sigma in enumerate(values):
        ratio = threshold / float(sigma)
        density = math.exp(-0.5 * ratio * ratio) / math.sqrt(2.0 * math.pi)
        tail = 0.5 * math.erfc(ratio / math.sqrt(2.0))
        output[index] = max(2.0 * (sigma * density - threshold * tail), 0.0)
    return output


def receiver_material_risk_reduction(
    covariance: np.ndarray,
    receiver_ages: np.ndarray,
    node: int,
    model: IntelEventModel,
    delivery_probability: float,
    tolerance_c: float,
) -> float:
    """Expected next-target age-weighted absolute-excess reduction.

    This is a fit-model Gaussian proxy, not the realized material-error metric.
    It uses no current remote value and applies the delivery probability before
    propagating covariance to the next target.
    """

    posterior = np.asarray(covariance, dtype=np.float64)
    ages = np.asarray(receiver_ages, dtype=np.float64)
    if (
        model.transform != "identity"
        or posterior.shape != (model.node_count, model.node_count)
        or ages.shape != (model.node_count,)
        or np.any(~np.isfinite(posterior))
        or np.any(~np.isfinite(ages))
        or np.any(ages < 0.0)
        or type(node) is not int
        or not 0 <= node < model.node_count
        or not math.isfinite(delivery_probability)
        or not 0.0 <= delivery_probability <= 1.0
        or not math.isfinite(tolerance_c)
        or tolerance_c <= 0.0
    ):
        raise ValueError("Intel receiver material-risk input is invalid")
    column = posterior[:, node].copy()
    denominator = float(posterior[node, node] + model.measurement_variance[node])
    if denominator <= 0.0 or not math.isfinite(denominator):
        raise ValueError("Intel receiver material-risk innovation is invalid")
    expected_post = posterior - (
        delivery_probability * np.outer(column, column) / denominator
    )
    expected_post = (expected_post + expected_post.T) * 0.5
    before = model.predict_covariance(posterior)
    after = model.predict_covariance(expected_post)
    before_std = np.sqrt(np.maximum(
        np.diag(before) + model.measurement_variance, 1.0e-15,
    )) * model.transform_scale
    after_std = np.sqrt(np.maximum(
        np.diag(after) + model.measurement_variance, 1.0e-15,
    )) * model.transform_scale
    weights = ages + 1.0
    reduction = float(weights @ (
        _expected_absolute_excess(before_std, tolerance_c)
        - _expected_absolute_excess(after_std, tolerance_c)
    ))
    return max(reduction, 0.0)


def choose_receiver_pull(
    *,
    mode: str,
    covariance: np.ndarray,
    latest_delivery: np.ndarray,
    ordinal: int,
    candidates: Sequence[int],
    model: IntelEventModel,
    delivery_probabilities: np.ndarray,
    receiver_age_threshold: int,
    tolerance_c: float,
) -> tuple[int | None, int | None, float | None]:
    """Choose one request before current remote values and availability exist."""

    latest = np.asarray(latest_delivery, dtype=np.int64)
    probabilities = np.asarray(delivery_probabilities, dtype=np.float64)
    requested = tuple(sorted(set(map(int, candidates))))
    if (
        mode not in HYBRID_PULL_MODES
        or covariance.shape != (model.node_count, model.node_count)
        or latest.shape != (model.node_count,)
        or probabilities.shape != (model.node_count,)
        or np.any(~np.isfinite(probabilities))
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
        or type(ordinal) is not int
        or ordinal < 0
        or type(receiver_age_threshold) is not int
        or receiver_age_threshold <= 0
        or any(node < 0 or node >= model.node_count for node in requested)
    ):
        raise ValueError("Intel receiver-pull choice input is invalid")
    ages = ordinal - latest
    eligible = tuple(node for node in requested
                     if int(ages[node]) >= receiver_age_threshold)
    if not eligible:
        return None, None, None
    scored = []
    for node in eligible:
        if mode == "receiver_age_covariance":
            priority = receiver_covariance_marginal(
                covariance, node, model, float(probabilities[node]),
            )
            key = (float(ages[node]), priority, -node)
        else:
            priority = receiver_material_risk_reduction(
                covariance, ages, node, model, float(probabilities[node]), tolerance_c,
            )
            key = (priority, float(ages[node]), -node)
        scored.append((key, node, priority))
    _, node, priority = max(scored)
    return int(node), int(ages[node]), float(priority)


def _local_push(
    normalized_row: np.ndarray,
    observed_row: np.ndarray,
    cache: np.ndarray,
    last_attempt: np.ndarray,
    ordinal: int,
    model: IntelEventModel,
    calibration: TriggerCalibration,
    multipliers: np.ndarray,
) -> tuple[int, ...]:
    if ordinal == 0:
        return tuple(map(int, np.flatnonzero(observed_row)))
    ages = ordinal - last_attempt
    known = observed_row & np.isfinite(cache)
    centers = model.local_center(np.nan_to_num(cache), np.maximum(ages, 0))
    score = np.full(model.node_count, np.inf)
    score[known] = (
        (normalized_row[known] - centers[known]) ** 2
        / model.local_residual_variance
    )
    selected = observed_row & (
        (~known) | (score >= calibration.thresholds[0.20] * multipliers)
    )
    return tuple(map(int, np.flatnonzero(selected)))


def _sha(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()).hexdigest()


def run_hybrid_push_pull(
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
    event_threshold_multipliers: np.ndarray,
    material_tolerance_c: float,
    mode: str,
    transport_seed: int,
    outcome_namespace: str,
    receiver_age_threshold: int = 12,
    pull_updates_local_push_cache: bool = True,
    transport: DynamicTeacherTransport = DynamicTeacherTransport(),
    block_steps: int = 48,
) -> HybridPushPullResult:
    """Run one exact-receiver, unpriced-grant hybrid and verify batch replay."""

    values = np.asarray(raw_values, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    ordered = np.asarray(tuple(indices), dtype=np.int64)
    ids = tuple(map(str, node_ids))
    availability = np.asarray(fit_availability, dtype=np.float64)
    probabilities = np.asarray(delivery_probabilities, dtype=np.float64)
    weights = np.asarray(expected_work_weights, dtype=np.float64)
    multipliers = np.asarray(event_threshold_multipliers, dtype=np.float64)
    nodes = model.node_count
    if (
        mode not in HYBRID_PULL_MODES
        or values.ndim != 2
        or mask.shape != values.shape
        or values.shape[1] != nodes
        or len(ids) != nodes
        or len(set(ids)) != nodes
        or set(ids) != set(tree.matrix.node_ids)
        or ordered.ndim != 1
        or len(ordered) < 3
        or ordered[0] < 0
        or ordered[-1] >= len(values)
        or np.any(ordered[1:] != ordered[:-1] + 1)
        or any(row.shape != (nodes,) for row in (
            availability, probabilities, weights, multipliers,
        ))
        or np.any(~np.isfinite(availability))
        or np.any((availability < 0.0) | (availability > 1.0))
        or np.any(~np.isfinite(probabilities))
        or np.any((probabilities < 0.0) | (probabilities > 1.0))
        or np.any(~np.isfinite(weights))
        or np.any(weights < 0.0)
        or np.any(~np.isfinite(multipliers))
        or np.any(multipliers <= 0.0)
        or type(transport_seed) is not int
        or transport_seed < 0
        or not outcome_namespace
        or type(receiver_age_threshold) is not int
        or receiver_age_threshold <= 0
        or type(pull_updates_local_push_cache) is not bool
        or not math.isfinite(material_tolerance_c)
        or material_tolerance_c <= 0.0
        or block_steps <= 0
    ):
        raise ValueError("Intel hybrid push-pull input is invalid")
    if mode == "receiver_material_risk" and model.transform != "identity":
        raise ValueError("Intel hybrid material-risk proxy requires identity transform")
    root = ids.index(tree.root)
    if weights[root] != 0.0:
        raise ValueError("Intel hybrid push-pull root work must be zero")
    candidates = tuple(node for node in range(nodes) if node != root)
    normalized = model.normalize(values, mask)
    mean = np.zeros(nodes, dtype=np.float64)
    covariance = model.initial_covariance.copy()
    latest = np.full(nodes, -1, dtype=np.int64)
    sender_cache = np.full(nodes, np.nan)
    sender_last = np.full(nodes, -1, dtype=np.int64)
    actions: list[ActionStep] = []
    audit: list[HybridPushPullStep] = []
    simulations = []
    exact_predictions = []
    visible_rows = []
    digest = hashlib.sha256()
    sensing = statuses = 0

    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        if ordinal:
            mean = model.predict(mean)
            covariance = model.predict_covariance(covariance)
        pull, pull_age, pull_priority = (None, None, None)
        if ordinal:
            pull, pull_age, pull_priority = choose_receiver_pull(
                mode=mode, covariance=covariance, latest_delivery=latest,
                ordinal=ordinal, candidates=candidates, model=model,
                delivery_probabilities=probabilities,
                receiver_age_threshold=receiver_age_threshold,
                tolerance_c=material_tolerance_c,
            )
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        statuses += int((~current_mask).sum())
        pushed = _local_push(
            normalized[current_step], current_mask, sender_cache, sender_last,
            ordinal, model, calibration, multipliers,
        )
        local_nonroot = tuple(node for node in pushed if node != root)
        pull_observed = pull is not None and bool(current_mask[pull])
        selected_nonroot = tuple(sorted(set(local_nonroot) | (
            {pull} if pull_observed else set()
        )))
        root_used = bool(current_mask[root])
        selected = tuple(sorted(selected_nonroot + ((root,) if root_used else ())))
        simulation = simulate_directed_aggregate_v2(
            tree,
            tuple(AggregatePacket(
                int(current_step), "temperature_measurement", ids[node],
                transport.payload_bytes,
            ) for node in selected_nonroot),
            transport_seed=transport_seed,
            outcome_namespace=outcome_namespace,
            **_transport_kwargs(transport),
        )
        simulations.append(simulation)
        delivered = tuple(sorted(
            ids.index(outcome.packet.source)
            for outcome in simulation.outcomes
            if outcome.delivered
            and outcome.latency_us is not None
            and outcome.latency_us <= transport.deadline_us
        ))
        visible = tuple(sorted(delivered + ((root,) if root_used else ())))
        visible_rows.append(visible)
        cache_updates = set(local_nonroot)
        if root_used:
            cache_updates.add(root)
        if pull_updates_local_push_cache and pull_observed:
            cache_updates.add(pull)
        if cache_updates:
            update_array = np.asarray(tuple(sorted(cache_updates)), dtype=np.int64)
            sender_cache[update_array] = normalized[current_step, update_array]
            sender_last[update_array] = ordinal
        if visible:
            visible_array = np.asarray(visible, dtype=np.int64)
            mean, covariance = kalman_update(
                mean, covariance, visible_array,
                normalized[current_step, visible_array],
                model.measurement_variance[visible_array],
            )
            latest[visible_array] = ordinal
        exact_predictions.append(model.predict(mean))
        actions.append(ActionStep(
            ordinal, int(current_step), int(target_step), selected, (), (), (),
        ))
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
        audit.append(HybridPushPullStep(
            ordinal, int(current_step), int(target_step), pull, bool(pull_observed),
            bool(pull is not None and pull in local_nonroot), pull_age, pull_priority,
            local_nonroot, selected_nonroot, delivered, root_used,
            float(weights[list(selected_nonroot)].sum()),
            _sha(_simulation_document((simulation,))),
        ))

    reports = sum(len(step.selected) for step in actions)
    trace = ActionTrace(
        _SELECTOR_CARRIER, tuple(actions), reports,
        reports - len(actions[0].selected), sensing, statuses, 0,
        digest.hexdigest(),
    )
    source_id = f"event_r20_hybrid_push_pull_{mode}"
    linked = run_link_mechanism(
        raw_values=values, observed=mask, model=model, calibration=calibration,
        source_trace=trace, source_trace_id=source_id, tree=tree, node_ids=ids,
        fit_availability=availability,
        mechanism=LinkMechanism(
            f"{source_id}__full", source_id, "full", "received",
            transport.max_retries, False, False, False,
            "unpriced_downstream_pull_ceiling",
        ),
        transport_seed=transport_seed, outcome_namespace=outcome_namespace,
        payload_bytes=transport.payload_bytes,
        frame_overhead_bytes=transport.frame_overhead_bytes,
        ack_bytes=transport.ack_bytes, bitrate_bps=transport.bitrate_bps,
        propagation_delay_us=transport.propagation_delay_us,
        ack_turnaround_us=transport.ack_turnaround_us,
        retry_backoff_us=transport.retry_backoff_us,
        deadline_us=transport.deadline_us, block_steps=block_steps,
        transport_key_schema="edge_v2",
    )
    batch = simulate_directed_aggregate_v2(
        tree,
        tuple(AggregatePacket(
            step.current_step, "temperature_measurement", ids[node],
            transport.payload_bytes,
        ) for step, row in zip(actions, audit) for node in row.selected_nonroot),
        transport_seed=transport_seed,
        outcome_namespace=outcome_namespace,
        **_transport_kwargs(transport),
    )
    step_document = _simulation_document(simulations)
    batch_document = _simulation_document((batch,))
    if step_document != batch_document:
        raise AssertionError("Intel hybrid push-pull transport drifted")
    replay_visible = tuple(tuple(map(int, np.flatnonzero(row)))
                           for row in linked.decoded.selected)
    if replay_visible != tuple(visible_rows):
        raise AssertionError("Intel hybrid push-pull delivery replay drifted")
    prediction_error = float(np.max(np.abs(
        np.asarray(exact_predictions) - linked.decoded.predictions
    )))
    if not np.allclose(
        exact_predictions, linked.decoded.predictions,
        rtol=_PREDICTION_TOLERANCE, atol=_PREDICTION_TOLERANCE,
    ):
        raise AssertionError("Intel hybrid push-pull prediction replay drifted")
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
        raise AssertionError("Intel hybrid push-pull accounting replay drifted")
    summary = dict(linked.summary)
    boundaries = dict(summary["boundaries"])
    boundaries.update({
        "source_actions_are_open_loop_with_respect_to_transport_feedback": False,
        "pull_uses_only_exact_sink_state_through_previous_ordinal": True,
        "pull_is_frozen_before_current_remote_values_and_availability": True,
        "downstream_pull_grant_is_not_transported_or_charged": True,
    })
    summary["boundaries"] = boundaries
    linked = LinkMechanismRun(summary, linked.decoded)
    return HybridPushPullResult(
        mode, receiver_age_threshold, trace, linked, tuple(audit),
        sum(row.pull_requested is not None for row in audit),
        sum(row.pull_observed for row in audit),
        sum(row.pull_duplicate_local for row in audit),
        sum(len(row.local_push_nonroot) for row in audit),
        sum(len(row.selected_nonroot) for row in audit),
        sum(row.selected_expected_path_work for row in audit),
        _sha(step_document), prediction_error, pull_updates_local_push_cache,
    )


__all__ = [
    "HYBRID_PULL_MODES",
    "HybridPushPullResult",
    "HybridPushPullStep",
    "choose_receiver_pull",
    "receiver_material_risk_reduction",
    "run_hybrid_push_pull",
]
