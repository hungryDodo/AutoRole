"""Causal sender beliefs about Intel sink state under aggregate packet loss.

The sender never observes realized uplink delivery unless an explicitly paid block
feedback packet reaches it.  No-ACK beliefs use only own samples, own action history,
and the public aggregate-IID path probability.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Iterable, Sequence

import numpy as np

from autorole.data.intel_directed_link import DirectedDataTree
from autorole.data.intel_event_attribution import ActionStep, ActionTrace, build_action_trace
from autorole.data.intel_event_model import IntelEventModel
from autorole.data.intel_event_mechanisms import TriggerCalibration
from autorole.data.intel_load_aware_tree import end_to_end_delivery_probabilities
from autorole.data.intel_material_error_age import MaterialTolerance


BELIEF_MODES = ("expected_state", "bounded_mixture")


@dataclass(frozen=True)
class ReceiverHypothesis:
    mass: float
    generation_ordinal: float
    normalized_value: float

    def __post_init__(self) -> None:
        if (
            not math.isfinite(self.mass) or not 0.0 < self.mass <= 1.0
            or not math.isfinite(self.generation_ordinal)
            or not math.isfinite(self.normalized_value)
        ):
            raise ValueError("Intel receiver hypothesis is invalid")


@dataclass(frozen=True)
class ReceiverBelief:
    mode: str
    hypotheses: tuple[ReceiverHypothesis, ...]
    maximum_hypotheses: int

    def __post_init__(self) -> None:
        total = sum(row.mass for row in self.hypotheses)
        if (
            self.mode not in BELIEF_MODES
            or type(self.maximum_hypotheses) is not int
            or self.maximum_hypotheses < 2
            or not self.hypotheses
            or len(self.hypotheses) > self.maximum_hypotheses
            or not math.isclose(total, 1.0, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError("Intel receiver belief is invalid")


@dataclass(frozen=True)
class BeliefAttempt:
    generation_ordinal: int
    normalized_value: float
    success_probability: float

    def __post_init__(self) -> None:
        if (
            type(self.generation_ordinal) is not int or self.generation_ordinal < 0
            or not math.isfinite(self.normalized_value)
            or not math.isfinite(self.success_probability)
            or not 0.0 < self.success_probability <= 1.0
        ):
            raise ValueError("Intel receiver-belief attempt is invalid")


@dataclass(frozen=True)
class ReceiverBeliefCalibration:
    mode: str
    threshold: float
    maximum_hypotheses: int
    maximum_expected_receiver_age: int | None
    target_network_reports: int
    achieved_network_reports: int
    target_expected_work: float
    fixed_expected_work: float
    achieved_measurement_expected_work: float
    achieved_expected_work: float
    candidate_thresholds: int
    unique_action_traces: int
    fit_steps: int
    action_sha256: str

    def __post_init__(self) -> None:
        if (
            self.mode not in BELIEF_MODES
            or not math.isfinite(self.threshold) or self.threshold < 0.0
            or self.maximum_hypotheses < 2
            or (
                self.maximum_expected_receiver_age is not None
                and (
                    type(self.maximum_expected_receiver_age) is not int
                    or self.maximum_expected_receiver_age < 2
                )
            )
            or self.target_network_reports <= 0
            or not 0 < self.achieved_network_reports <= self.target_network_reports
            or self.target_expected_work <= 0.0
            or not 0.0 <= self.fixed_expected_work < self.target_expected_work
            or not 0.0 <= self.achieved_measurement_expected_work
            or not 0.0 <= self.achieved_expected_work <= self.target_expected_work + 1e-9
            or not math.isclose(
                self.achieved_expected_work,
                self.achieved_measurement_expected_work + self.fixed_expected_work,
                rel_tol=1e-12,
                abs_tol=1e-9,
            )
            or self.candidate_thresholds < 3 or self.unique_action_traces < 1
            or self.fit_steps < 2 or len(self.action_sha256) != 64
        ):
            raise ValueError("Intel receiver-belief calibration is invalid")


def initial_receiver_belief(mode: str, maximum_hypotheses: int) -> ReceiverBelief:
    """Use the sink decoder's normalized zero prior before any accepted sample."""

    return ReceiverBelief(
        mode, (ReceiverHypothesis(1.0, -1.0, 0.0),), maximum_hypotheses
    )


def _collapse(rows: Sequence[ReceiverHypothesis]) -> tuple[ReceiverHypothesis, ...]:
    return (ReceiverHypothesis(
        1.0,
        sum(row.mass * row.generation_ordinal for row in rows),
        sum(row.mass * row.normalized_value for row in rows),
    ),)


def _bounded(
    rows: Sequence[ReceiverHypothesis], maximum_hypotheses: int
) -> tuple[ReceiverHypothesis, ...]:
    normalized = list(rows)
    total = sum(row.mass for row in normalized)
    normalized = [ReceiverHypothesis(
        row.mass / total, row.generation_ordinal, row.normalized_value
    ) for row in normalized]
    if len(normalized) <= maximum_hypotheses:
        return tuple(normalized)
    kept = normalized[: maximum_hypotheses - 1]
    tail = normalized[maximum_hypotheses - 1 :]
    mass = sum(row.mass for row in tail)
    kept.append(ReceiverHypothesis(
        mass,
        sum(row.mass * row.generation_ordinal for row in tail) / mass,
        sum(row.mass * row.normalized_value for row in tail) / mass,
    ))
    return tuple(kept)


def apply_unobserved_attempt(
    belief: ReceiverBelief, attempt: BeliefAttempt
) -> ReceiverBelief:
    """Bayes-predict one hidden delivery; no realized outcome is consumed."""

    if not isinstance(belief, ReceiverBelief) or not isinstance(attempt, BeliefAttempt):
        raise TypeError("receiver belief and attempt must use frozen types")
    probability = attempt.success_probability
    rows = [ReceiverHypothesis(
        probability, float(attempt.generation_ordinal), attempt.normalized_value
    )]
    rows.extend(ReceiverHypothesis(
        row.mass * (1.0 - probability),
        row.generation_ordinal,
        row.normalized_value,
    ) for row in belief.hypotheses if row.mass * (1.0 - probability) > 1e-15)
    hypotheses = (
        _collapse(rows) if belief.mode == "expected_state"
        else _bounded(rows, belief.maximum_hypotheses)
    )
    return ReceiverBelief(belief.mode, hypotheses, belief.maximum_hypotheses)


def condition_on_block_delivery(
    prior: ReceiverBelief,
    attempts: Sequence[BeliefAttempt],
    *,
    any_delivered: bool,
) -> ReceiverBelief:
    """Condition on a paid block bit without revealing which attempt succeeded."""

    if not isinstance(prior, ReceiverBelief) or prior.mode != "bounded_mixture":
        raise ValueError("block feedback requires a bounded-mixture prior")
    rows = tuple(attempts)
    if any(not isinstance(row, BeliefAttempt) for row in rows):
        raise TypeError("block attempts must use BeliefAttempt")
    if any(
        right.generation_ordinal <= left.generation_ordinal
        for left, right in zip(rows, rows[1:])
    ):
        raise ValueError("block attempts must be strictly ordered")
    if not any_delivered:
        return prior
    if not rows:
        raise ValueError("an empty block cannot report a delivery")
    probability_none = math.prod(1.0 - row.success_probability for row in rows)
    denominator = 1.0 - probability_none
    if denominator <= 0.0:
        raise ValueError("block delivery event has zero probability")
    latest_raw = []
    later_failure = 1.0
    for row in reversed(rows):
        latest_raw.append((
            row.success_probability * later_failure / denominator,
            float(row.generation_ordinal), row.normalized_value,
        ))
        later_failure *= 1.0 - row.success_probability
    total = sum(row[0] for row in latest_raw)
    latest = tuple(
        ReceiverHypothesis(mass / total, generation, value)
        for mass, generation, value in latest_raw
    )
    return ReceiverBelief(
        prior.mode,
        _bounded(latest, prior.maximum_hypotheses),
        prior.maximum_hypotheses,
    )


def receiver_material_score(
    belief: ReceiverBelief,
    *,
    current_normalized: float,
    current_ordinal: int,
    model: IntelEventModel,
    tolerance_c: float,
) -> float:
    """Expected error duration plus tolerance-scaled magnitude at the sink."""

    if (
        not isinstance(belief, ReceiverBelief)
        or type(current_ordinal) is not int or current_ordinal < 0
        or not math.isfinite(current_normalized)
        or not math.isfinite(tolerance_c) or tolerance_c <= 0.0
    ):
        raise ValueError("Intel receiver material-score input is invalid")
    mass = np.asarray([row.mass for row in belief.hypotheses], dtype=np.float64)
    generations = np.asarray(
        [row.generation_ordinal for row in belief.hypotheses], dtype=np.float64
    )
    values = np.asarray(
        [row.normalized_value for row in belief.hypotheses], dtype=np.float64
    )
    ages = np.maximum(float(current_ordinal) - generations, 1.0)
    predictions = model.native(model.local_center(values, ages))
    current = float(model.native(np.asarray([current_normalized]))[0])
    if belief.mode == "expected_state":
        expected_age = float(np.dot(mass, ages))
        excess = max(abs(current - float(np.dot(mass, predictions))) - tolerance_c, 0.0)
        return expected_age * ((1.0 if excess > 0.0 else 0.0) + excess / tolerance_c)
    excess = np.maximum(np.abs(current - predictions) - tolerance_c, 0.0)
    return float(np.dot(mass, ages * ((excess > 0.0) + excess / tolerance_c)))


def expected_receiver_age(belief: ReceiverBelief, current_ordinal: int) -> float:
    if (
        not isinstance(belief, ReceiverBelief)
        or type(current_ordinal) is not int or current_ordinal < 0
    ):
        raise ValueError("Intel expected receiver-age input is invalid")
    return float(sum(
        row.mass * max(float(current_ordinal) - row.generation_ordinal, 1.0)
        for row in belief.hypotheses
    ))


def expected_delivery_probabilities(
    tree: DirectedDataTree, node_ids: Sequence[str], *, max_retries: int
) -> np.ndarray:
    nodes = tuple(map(str, node_ids))
    if set(nodes) != set(tree.matrix.node_ids) or len(nodes) != len(set(nodes)):
        raise ValueError("Intel receiver-belief node roster changed")
    values = end_to_end_delivery_probabilities(tree, max_retries=max_retries)
    return np.asarray([
        1.0 if node == tree.root else values[node][0] for node in nodes
    ], dtype=np.float64)


def expected_transport_work_weights(
    tree: DirectedDataTree,
    node_ids: Sequence[str],
    *,
    max_retries: int,
    data_frame_bytes: int,
    ack_bytes: int,
) -> np.ndarray:
    """Expected combined TX+RX bytes per source under the exact retry seam."""

    if max_retries not in (0, 1) or data_frame_bytes <= 0 or ack_bytes <= 0:
        raise ValueError("Intel expected transport-work parameters are invalid")
    output = []
    for node in map(str, node_ids):
        reach, total = 1.0, 0.0
        path = tree.path_for(node).nodes
        for source, destination in zip(path, path[1:]):
            data = tree.matrix.probability(source, destination)
            ack = tree.matrix.probability(destination, source)
            if data is None or ack is None:
                raise ValueError("Intel expected-work path is unmeasured")
            attempts = sum((1.0 - data * ack) ** index for index in range(max_retries + 1))
            receptions = data * attempts
            total += reach * 2.0 * (
                attempts * data_frame_bytes + receptions * ack_bytes
            )
            reach *= 1.0 - (1.0 - data) ** (max_retries + 1)
        output.append(total)
    result = np.asarray(output, dtype=np.float64)
    if np.any(~np.isfinite(result)) or np.any(result < 0.0):
        raise ValueError("Intel expected transport-work vector is invalid")
    return result


def trace_expected_work(trace: ActionTrace, weights: Sequence[float]) -> float:
    vector = np.asarray(tuple(weights), dtype=np.float64)
    if (
        not isinstance(trace, ActionTrace) or vector.ndim != 1
        or np.any(~np.isfinite(vector)) or np.any(vector < 0.0)
        or any(node >= len(vector) for step in trace.steps for node in step.selected)
    ):
        raise ValueError("Intel receiver-belief trace-work input is invalid")
    return float(sum(vector[list(step.selected)].sum() for step in trace.steps))


def _ordered(indices: Iterable[int], length: int) -> np.ndarray:
    rows = np.asarray(tuple(indices), dtype=np.int64)
    if (
        len(rows) < 3 or rows[0] < 0 or rows[-1] >= length
        or np.any(rows[1:] != rows[:-1] + 1)
    ):
        raise ValueError("Intel receiver-belief interval must be contiguous")
    return rows


def build_receiver_belief_action(
    normalized: np.ndarray,
    observed: np.ndarray,
    indices: Iterable[int],
    model: IntelEventModel,
    tolerance: MaterialTolerance,
    *,
    delivery_probabilities: Sequence[float],
    mode: str,
    maximum_hypotheses: int,
    threshold: float,
    local_sink_index: int,
    maximum_expected_receiver_age: int | None = None,
) -> ActionTrace:
    """Build a local no-feedback trace from modeled receiver state only."""

    values = np.asarray(normalized, dtype=np.float64)
    mask = np.asarray(observed, dtype=bool)
    probabilities = np.asarray(tuple(delivery_probabilities), dtype=np.float64)
    ordered = _ordered(indices, len(values))
    if (
        values.ndim != 2 or mask.shape != values.shape
        or values.shape[1] != model.node_count
        or probabilities.shape != (model.node_count,)
        or np.any(~np.isfinite(probabilities))
        or np.any((probabilities <= 0.0) | (probabilities > 1.0))
        or mode not in BELIEF_MODES or maximum_hypotheses < 2
        or not math.isfinite(threshold) or threshold < 0.0
        or type(local_sink_index) is not int
        or not 0 <= local_sink_index < model.node_count
        or (
            maximum_expected_receiver_age is not None
            and (
                type(maximum_expected_receiver_age) is not int
                or maximum_expected_receiver_age < 2
            )
        )
    ):
        raise ValueError("Intel receiver-belief action input is invalid")
    beliefs = [initial_receiver_belief(mode, maximum_hypotheses) for _ in range(model.node_count)]
    digest = hashlib.sha256()
    steps = []
    reports = sensing = missing = first_reports = 0
    for ordinal, (current_step, target_step) in enumerate(zip(ordered[:-1], ordered[1:])):
        current_mask = mask[current_step]
        sensing += int(current_mask.sum())
        missing += int((~current_mask).sum())
        if ordinal == 0:
            selected_mask = current_mask.copy()
            first_reports = int(selected_mask.sum())
        else:
            scores = np.asarray([
                receiver_material_score(
                    beliefs[node], current_normalized=float(values[current_step, node]),
                    current_ordinal=ordinal, model=model, tolerance_c=tolerance.value_c,
                ) if current_mask[node] else -1.0
                for node in range(model.node_count)
            ])
            age_due = np.asarray([
                maximum_expected_receiver_age is not None
                and expected_receiver_age(beliefs[node], ordinal)
                >= maximum_expected_receiver_age
                for node in range(model.node_count)
            ])
            selected_mask = current_mask & ((scores > threshold) | age_due)
        selected_mask[local_sink_index] = current_mask[local_sink_index]
        selected = tuple(map(int, np.flatnonzero(selected_mask)))
        for node in selected:
            beliefs[node] = apply_unobserved_attempt(
                beliefs[node], BeliefAttempt(
                    ordinal, float(values[current_step, node]), float(probabilities[node])
                )
            )
        steps.append(ActionStep(
            ordinal, int(current_step), int(target_step), selected, (), (), ()
        ))
        reports += len(selected)
        digest.update(json.dumps(selected, separators=(",", ":")).encode())
    return ActionTrace(
        "event_r20", tuple(steps), reports, reports - first_reports,
        sensing, missing, 0, digest.hexdigest(),
    )


def fit_receiver_belief_calibration(
    normalized: np.ndarray,
    observed: np.ndarray,
    fit_indices: Iterable[int],
    model: IntelEventModel,
    calibration: TriggerCalibration,
    tolerance: MaterialTolerance,
    static_nodes: Sequence[int],
    *,
    delivery_probabilities: Sequence[float],
    expected_work_weights: Sequence[float],
    mode: str,
    maximum_hypotheses: int,
    threshold_grid_quantiles: int,
    local_sink_index: int,
    fixed_expected_work: float = 0.0,
    maximum_expected_receiver_age: int | None = None,
) -> ReceiverBeliefCalibration:
    """Fit to periodic report and expected-work budgets without task labels."""

    if (
        threshold_grid_quantiles < 33
        or not math.isfinite(fixed_expected_work)
        or fixed_expected_work < 0.0
        or type(local_sink_index) is not int
        or not 0 <= local_sink_index < model.node_count
        or (
            maximum_expected_receiver_age is not None
            and (
                type(maximum_expected_receiver_age) is not int
                or maximum_expected_receiver_age < 2
            )
        )
    ):
        raise ValueError("Intel receiver-belief threshold grid is too small")
    ordered = _ordered(fit_indices, len(normalized))
    periodic = build_action_trace(
        normalized, observed, ordered, model, calibration, static_nodes,
        "periodic_k4", budget_count=4,
    )
    target_network_reports = sum(
        len(tuple(node for node in step.selected if node != local_sink_index))
        for step in periodic.steps
    )
    target_work = trace_expected_work(periodic, expected_work_weights)
    if fixed_expected_work >= target_work:
        raise ValueError("Intel receiver-belief fixed work exhausts the fit budget")
    probe = build_receiver_belief_action(
        normalized, observed, ordered, model, tolerance,
        delivery_probabilities=delivery_probabilities, mode=mode,
        maximum_hypotheses=maximum_hypotheses, threshold=0.0,
        local_sink_index=local_sink_index,
        maximum_expected_receiver_age=maximum_expected_receiver_age,
    )
    high = build_receiver_belief_action(
        normalized, observed, ordered, model, tolerance,
        delivery_probabilities=delivery_probabilities, mode=mode,
        maximum_hypotheses=maximum_hypotheses,
        threshold=float(np.finfo(np.float64).max),
        local_sink_index=local_sink_index,
        maximum_expected_receiver_age=maximum_expected_receiver_age,
    )
    # Re-run only source-local scores along the two deterministic boundary traces.
    candidates = {0.0}
    for trace in (probe, high):
        beliefs = [initial_receiver_belief(mode, maximum_hypotheses) for _ in range(model.node_count)]
        values = np.asarray(normalized, dtype=np.float64)
        mask = np.asarray(observed, dtype=bool)
        for step in trace.steps:
            for node in np.flatnonzero(mask[step.current_step]):
                if node == local_sink_index:
                    continue
                score = receiver_material_score(
                    beliefs[int(node)], current_normalized=float(values[step.current_step, node]),
                    current_ordinal=step.ordinal, model=model,
                    tolerance_c=tolerance.value_c,
                )
                if score > 0.0:
                    candidates.add(float(score))
            for node in step.selected:
                beliefs[node] = apply_unobserved_attempt(
                    beliefs[node], BeliefAttempt(
                        step.ordinal, float(values[step.current_step, node]),
                        float(tuple(delivery_probabilities)[node]),
                    )
                )
    positive = np.asarray(sorted(candidates - {0.0}), dtype=np.float64)
    if not len(positive):
        raise ValueError("Intel receiver-belief fit has no positive scores")
    thresholds = sorted(set([
        0.0,
        *map(float, np.quantile(
            positive, np.linspace(0.0, 1.0, threshold_grid_quantiles)
        )),
        *map(float, np.geomspace(
            max(float(positive[0]), 1.0e-12),
            float(positive[-1]),
            threshold_grid_quantiles,
        )),
        float(np.nextafter(positive[-1], np.inf)),
    ]))
    evaluated: dict[str, tuple[ActionTrace, float, float]] = {}
    for threshold in thresholds:
        action = build_receiver_belief_action(
            normalized, observed, ordered, model, tolerance,
            delivery_probabilities=delivery_probabilities, mode=mode,
            maximum_hypotheses=maximum_hypotheses, threshold=threshold,
            local_sink_index=local_sink_index,
            maximum_expected_receiver_age=maximum_expected_receiver_age,
        )
        work = trace_expected_work(action, expected_work_weights)
        evaluated.setdefault(action.action_sha256, (action, work, threshold))
    feasible = [
        row for row in evaluated.values()
        if sum(
            len(tuple(node for node in step.selected if node != local_sink_index))
            for step in row[0].steps
        ) <= target_network_reports
        and row[1] + fixed_expected_work <= target_work + 1e-9
    ]
    if not feasible:
        raise RuntimeError("Intel receiver-belief fit has no budget-feasible trace")
    action, achieved_work, threshold = min(feasible, key=lambda row: (
        target_work - row[1],
        target_network_reports - sum(
            len(tuple(node for node in step.selected if node != local_sink_index))
            for step in row[0].steps
        ),
        row[2],
    ))
    return ReceiverBeliefCalibration(
        mode, threshold, maximum_hypotheses, maximum_expected_receiver_age,
        target_network_reports,
        sum(
            len(tuple(node for node in step.selected if node != local_sink_index))
            for step in action.steps
        ),
        target_work, fixed_expected_work, achieved_work,
        achieved_work + fixed_expected_work, len(thresholds), len(evaluated),
        len(ordered) - 1, action.action_sha256,
    )


__all__ = [
    "BELIEF_MODES", "BeliefAttempt", "ReceiverBelief", "ReceiverBeliefCalibration",
    "ReceiverHypothesis", "apply_unobserved_attempt", "build_receiver_belief_action",
    "condition_on_block_delivery", "expected_delivery_probabilities",
    "expected_receiver_age", "expected_transport_work_weights",
    "fit_receiver_belief_calibration",
    "initial_receiver_belief", "receiver_material_score", "trace_expected_work",
]
