"""Source-free, ideal one-hop TDMA control loop for local receipt histories.

This deliberately models neither a radio backend nor coordination.  Every cycle has
one preset slot per node; a report broadcasts once and is reliably delivered only to
listening one-hop neighbours.  Byte counts are logical payload bytes, not ndarray
memory. Decoder inference, setup/synchronization, delay, collision, and energy are
outside this abstraction. Policy callbacks are trusted local code: callers that need
state resets must provide fresh policy instances themselves.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from autorole.data.local_receipt_history import LocalDecisionSnapshot, LocalReceiptHistory, LocalReceiptSnapshot


@dataclass(frozen=True)
class LocalAction:
    """A local action; reporting requires sensing a current sample."""

    sense: bool
    report: bool
    listen: bool

    def __post_init__(self) -> None:
        if any(type(value) is not bool for value in (self.sense, self.report, self.listen)):
            raise ValueError("LocalAction fields must be boolean")


@dataclass(frozen=True)
class LocalControlCosts:
    sense_count: int
    report_count: int
    receive_count: int
    tx_bytes: int
    rx_bytes: int
    listening_node_slots: int
    action_switches: int
    policy_evaluations: int
    coordination_frames: int = 0


@dataclass(frozen=True)
class LocalControlResult:
    """Run output; snapshots are indexed ``[observer][time]`` for decoders."""

    snapshots: tuple[tuple[LocalReceiptSnapshot, ...], ...]
    sense: np.ndarray
    report: np.ndarray
    listen: np.ndarray
    receipt_edges: np.ndarray
    costs: LocalControlCosts

    @property
    def received(self) -> np.ndarray:
        """Alias for actual ``[time, receiver, sender]`` receipt edges."""
        return self.receipt_edges


LocalPolicy = Callable[[LocalDecisionSnapshot, bool, bool], LocalAction]


def run_local_control(
    values: object,
    policies: Sequence[LocalPolicy],
    mesh: object,
    *,
    credit_period: int = 13,
    credit_refill: int = 3,
    credit_capacity: int = 13,
    payload_bytes: int | None = None,
) -> LocalControlResult:
    """Run a causal local policy loop over ``values[T, N, C]``.

    Policies receive a past-only local decision snapshot and current credit
    availability, never a node identifier or raw value array.  At each time all
    policies finish before any current value is indexed.  Thus unsensed cells may
    contain NaNs, while selected sensing/report payloads are validated by
    :class:`LocalReceiptHistory`.
    """
    source = _checked_values(values)
    steps, nodes, channels = source.shape
    _checked_mesh(mesh, nodes)
    if not isinstance(policies, Sequence) or isinstance(policies, (str, bytes)) or len(policies) != nodes:
        raise ValueError("policies must be a sequence with one callable per node")
    if not all(callable(policy) for policy in policies):
        raise ValueError("each policy must be callable")
    period, refill, capacity = _checked_credits(credit_period, credit_refill, credit_capacity)
    if payload_bytes is None:
        packet_bytes = channels * 4 + 9
    elif _is_int(payload_bytes) and payload_bytes > 0:
        packet_bytes = payload_bytes
    else:
        raise ValueError("payload_bytes must be a positive integer or None")

    neighbours = tuple(frozenset(int(peer) for peer in mesh.nodes_within_hops(node, 1) if peer != node)
                       for node in range(nodes))
    histories = [LocalReceiptHistory(channels, nodes - 1) for _ in range(nodes)]
    sense = np.zeros((steps, nodes), dtype=bool)
    report = np.zeros_like(sense)
    listen = np.zeros_like(sense)
    edges = np.zeros((steps, nodes, nodes), dtype=bool)
    sense_credit = np.full(nodes, capacity, dtype=np.int64)
    report_credit = np.full(nodes, capacity, dtype=np.int64)
    per_observer: list[list[LocalReceiptSnapshot]] = [[] for _ in range(nodes)]

    for step in range(steps):
        if step:
            sense_credit = np.minimum(capacity, sense_credit + refill)
            report_credit = np.minimum(capacity, report_credit + refill)
        actions: list[LocalAction] = []
        for node, policy in enumerate(policies):
            action = policy(
                histories[node].decision_view(step),
                bool(sense_credit[node] >= period),
                bool(sense_credit[node] >= period and report_credit[node] >= period),
            )
            if not isinstance(action, LocalAction):
                raise ValueError("policy must return LocalAction")
            actions.append(action)
        for node, action in enumerate(actions):
            if action.report and not action.sense:
                raise ValueError("report requires sense")
            if action.sense and sense_credit[node] < period:
                raise ValueError("sense action exceeds credit")
            if action.report and report_credit[node] < period:
                raise ValueError("report action exceeds credit")
            sense[step, node], report[step, node], listen[step, node] = action.sense, action.report, action.listen
        sense_credit -= sense[step].astype(np.int64) * period
        report_credit -= report[step].astype(np.int64) * period

        # This is the first current-value access in the step, after every policy call.
        own = [source[step, node] if sense[step, node] else None for node in range(nodes)]
        for receiver in range(nodes):
            if listen[step, receiver]:
                for sender in neighbours[receiver]:
                    edges[step, receiver, sender] = report[step, sender]
            receipts = [(sender, source[step, sender]) for sender in range(nodes) if edges[step, receiver, sender]]
            per_observer[receiver].append(histories[receiver].advance(step, own[receiver], receipts))

    costs = LocalControlCosts(
        sense_count=int(sense.sum()),
        report_count=int(report.sum()),
        receive_count=int(edges.sum()),
        tx_bytes=int(report.sum()) * packet_bytes,
        rx_bytes=int(edges.sum()) * packet_bytes,
        listening_node_slots=int((listen * (nodes - report.astype(int))).sum()),
        action_switches=0 if steps < 2 else int(np.not_equal(
            np.stack((sense[1:], report[1:], listen[1:])), np.stack((sense[:-1], report[:-1], listen[:-1]))
        ).sum()),
        policy_evaluations=steps * nodes,
    )
    return LocalControlResult(tuple(tuple(rows) for rows in per_observer), sense, report, listen, edges, costs)


def _checked_values(values: object) -> np.ndarray:
    source = np.asarray(values)
    if source.ndim != 3 or min(source.shape) < 1 or np.iscomplexobj(source) or not np.issubdtype(source.dtype, np.number):
        raise ValueError("values must be a nonempty real numeric [time, node, channel] array")
    return source


def _checked_mesh(mesh: object, nodes: int) -> None:
    if getattr(mesh, "node_count", None) != nodes or not callable(getattr(mesh, "nodes_within_hops", None)):
        raise ValueError("mesh must match values node dimension and provide nodes_within_hops")


def _is_int(value: object) -> bool:
    return type(value) is int


def _checked_credits(period: object, refill: object, capacity: object) -> tuple[int, int, int]:
    if not all(_is_int(value) for value in (period, refill, capacity)):
        raise ValueError("credit values must be integers")
    maximum = np.iinfo(np.int64).max
    if (period < 1 or refill < 0 or capacity < period or refill > period
            or any(value > maximum for value in (period, refill, capacity))
            or capacity + refill > maximum):
        raise ValueError("credits require period >= 1, capacity >= period, and 0 <= refill <= period")
    return period, refill, capacity


__all__ = ["LocalAction", "LocalControlCosts", "LocalControlResult", "LocalPolicy", "run_local_control"]
