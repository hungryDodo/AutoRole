"""Source-free, ideal one-hop TDMA control loop for local receipt histories.

This models no radio backend. Optional paid pair coordination precedes data. Every cycle has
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
    coordination: tuple = ()  # (step, PairCoordinationResult); never decoder receipts

    @property
    def received(self) -> np.ndarray:
        """Alias for actual ``[time, receiver, sender]`` receipt edges."""
        return self.receipt_edges


LocalPolicy = Callable[[LocalDecisionSnapshot, bool, bool], LocalAction]


class QuotaSensingPolicy:
    """Exact local sample/report quota with a causal score, not a role algorithm.

    Step zero pays for own sensing/reporting but does not listen, preserving the
    retained decoder's own-only bootstrap. Each subsequent complete block spends
    exactly ``quota`` samples: take a high-score opportunity or force the remaining
    samples before the block ends. Incomplete terminal blocks need separate budget
    comparison. Supply a fresh instance per node/run; score receives no node ID.

    For the default 6/26 quota and token cost/refill 13/3, capacity 123 covers the
    worst boundary burst: 12 reports minus 11 intervening refills. Bootstrap plus
    six earliest samples requires only 73. This is a burst allowance, not fixed K.
    Score fitting, scoring compute and decoder quality remain caller responsibilities.
    """

    def __init__(self, score: Callable[[LocalDecisionSnapshot], float], *,
                 threshold: float = 0., block_steps: int = 26, quota: int = 6):
        if (not callable(score) or type(block_steps) is not int or type(quota) is not int
                or not 1 <= quota <= block_steps):
            raise ValueError('invalid quota policy parameters')
        self.score, self.threshold = score, _finite_score(threshold)
        self.block_steps, self.quota = block_steps, quota
        self._next_step, self._remaining = 0, quota
        self.score_calls = 0

    def __call__(self, view: LocalDecisionSnapshot, sensing_available: bool,
                 reporting_available: bool) -> LocalAction:
        if view.step != self._next_step:
            raise ValueError('quota policy requires consecutive steps starting at zero')
        if view.step == 0:
            if not sensing_available or not reporting_available:
                raise ValueError('bootstrap exceeds credit')
            self._next_step = 1
            return LocalAction(True, True, False)
        offset = (view.step - 1) % self.block_steps
        remaining = self.quota if offset == 0 else self._remaining
        slots_left = self.block_steps - offset
        chosen = remaining == slots_left
        if remaining > 0 and not chosen:
            value = _finite_score(self.score(view))
            self.score_calls += 1
            chosen = bool(value >= self.threshold)
        if chosen and not (sensing_available and reporting_available):
            raise ValueError('quota action exceeds credit')
        self._remaining = remaining - int(chosen)
        self._next_step += 1
        return LocalAction(chosen, chosen, True)


class ReservedSensingPolicy:
    """One causal choice in each of six nonoverlapping windows per 26 steps.

    ``slots`` are preset phase anchors, not learned roles or free distributed
    coordination. A window starts at its anchor and ends after ``width`` slots,
    truncated at the cycle boundary. Earliest acceptance reproduces the preset
    schedule exactly. Caller must account for phase provisioning and clock sync.
    Fresh instance per node/run; no new sensing values enter the score function.
    """

    def __init__(self, score, *, slots, threshold=0., width=3):
        anchors = tuple(slots)
        if (not callable(score) or type(width) is not int or not 1 <= width <= 26
                or len(anchors) != 6 or any(not isinstance(s, (int, np.integer))
                    or isinstance(s, (bool, np.bool_)) or not 0 <= s < 26 for s in anchors)
                or tuple(sorted(set(anchors))) != anchors):
            raise ValueError('six ordered unique reservation anchors required')
        windows = tuple((int(s), min(int(s) + width, 26)) for s in anchors)
        if any(a[1] > b[0] for a,b in zip(windows,windows[1:])):
            raise ValueError('reservation windows overlap')
        self.score, self.threshold = score, _finite_score(threshold)
        self.windows = windows
        self._next_step, self._window, self._used = 0, None, False
        self.score_calls = self.forced_count = 0

    def __call__(self, view, sensing_available, reporting_available):
        if view.step != self._next_step:
            raise ValueError('reservation policy requires consecutive steps starting at zero')
        if view.step == 0:
            if not sensing_available or not reporting_available:
                raise ValueError('bootstrap exceeds credit')
            self._next_step = 1
            return LocalAction(True, True, False)
        cycle, offset = divmod(view.step - 1, 26)
        window = next(((cycle,i) for i,(start,end) in enumerate(self.windows)
                       if start <= offset < end), None)
        used = self._used if window == self._window else False
        chosen = forced = False
        if window is not None and not used:
            forced = offset == self.windows[window[1]][1] - 1
            if forced:
                chosen = True
            else:
                value = _finite_score(self.score(view))
                self.score_calls += 1
                chosen = value >= self.threshold
        if chosen and not (sensing_available and reporting_available):
            raise ValueError('reservation action exceeds credit')
        self._window, self._used = window, used or chosen
        self._next_step += 1
        self.forced_count += int(chosen and forced)
        return LocalAction(bool(chosen), bool(chosen), True)


def _finite_score(value: object) -> float:
    if np.ndim(value) != 0 or np.iscomplexobj(value):
        raise ValueError('quota score must be finite, real and scalar')
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError('quota score must be finite, real and scalar') from error
    if not np.isfinite(result):
        raise ValueError('quota score must be finite, real and scalar')
    return result


def run_local_control(
    values: object,
    policies: Sequence[LocalPolicy],
    mesh: object,
    *,
    credit_period: int = 13,
    credit_refill: int = 3,
    credit_capacity: int = 13,
    payload_bytes: int | None = None,
    pair_coordination=None,
) -> LocalControlResult:
    """Run a causal local policy loop over ``values[T, N, C]``.

    Policies receive a past-only local decision snapshot and current credit
    availability, never a node identifier or raw value array.  At each time all
    policies finish before any current value is indexed.  Thus unsensed cells may
    contain NaNs, while selected sensing/report payloads are validated by
    :class:`LocalReceiptHistory`. Optional pair coordination consumes a separate
    explicit TX/RX budget before sensing. Total bytes/receives/listening and
    callback counts include it; report_count remains data reports and action_switches
    counts only cycle-level data actions, not control-phase radio transitions.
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
    coordination = []
    control_bytes = control_frames = 0
    if pair_coordination is not None:
        from .local_pair_coordination import PairCoordinationPlan, coordinate_pairs, minimum_schedule_credits
        if (not isinstance(pair_coordination, PairCoordinationPlan)
                or type(pair_coordination.budget_bytes) is not int or pair_coordination.budget_bytes < 0
                or pair_coordination.mode not in ('adaptive', 'retain')
                or not callable(pair_coordination.score)):
            raise ValueError('valid pair plan and explicit control byte budget required')
        pair_steps = {t: tuple(tuple(pair) for pair in pairs)
                      for t, pairs in pair_coordination.pairs_by_step.items()}
        if any(type(t) is not int or not 1 <= t < steps for t in pair_steps):
            raise ValueError('pair steps must be after bootstrap and inside replay')
        if sum(28*len(pairs) for pairs in pair_steps.values()) > pair_coordination.budget_bytes:
            raise ValueError('coordination plan exceeds control byte budget')
        graph = np.array([[s in neighbours[r] for s in range(nodes)] for r in range(nodes)], bool)
        reserved = pair_coordination.reserved_actions
        required = None
        if reserved is not None:
            reserved = np.asarray(reserved).copy()
            if reserved.shape != (steps, nodes):
                raise ValueError('reserved actions must cover the whole replay')
            required = minimum_schedule_credits(reserved, period=period, refill=refill, capacity=capacity)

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
        if pair_coordination is not None and required is not None:
            if any(a.sense != a.report or a.report != reserved[step, n] for n, a in enumerate(actions)):
                raise ValueError('policy baseline differs from reserved actions')
        if pair_coordination is not None and step in pair_steps:
            if any(a.sense != a.report or not a.listen for a in actions):
                raise ValueError('pair phase requires sense==report and all-listen data actions')
            eligibility = (sense_credit >= period) & (report_credit >= period)
            if required is not None:
                reserve = np.maximum(0, required[step+1]-refill) if step+1 < steps else np.zeros(nodes, dtype=np.int64)
                eligibility &= (sense_credit-period >= reserve) & (report_credit-period >= reserve)
            exchange = coordinate_pairs(
                [h.decision_view(step) for h in histories],
                np.array([a.report for a in actions], bool), graph, pair_steps[step],
                eligibility,
                pair_coordination.score, mode=pair_coordination.mode)
            control_bytes += exchange.costs['tx_bytes']
            control_frames += exchange.costs['coordination_frames']
            if control_bytes > pair_coordination.budget_bytes:
                raise ValueError('coordination exceeds control byte budget')
            coordination.append((step, exchange))
            actions = [LocalAction(bool(chosen), bool(chosen), True) for chosen in exchange.selected]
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
        receive_count=int(edges.sum()) + control_frames,
        tx_bytes=int(report.sum()) * packet_bytes + control_bytes,
        rx_bytes=int(edges.sum()) * packet_bytes + control_bytes,
        listening_node_slots=int((listen * (nodes - report.astype(int))).sum()) + control_frames,
        action_switches=0 if steps < 2 else int(np.not_equal(
            np.stack((sense[1:], report[1:], listen[1:])), np.stack((sense[:-1], report[:-1], listen[:-1]))
        ).sum()),
        policy_evaluations=steps * nodes + control_frames,
        coordination_frames=control_frames,
    )
    return LocalControlResult(tuple(tuple(rows) for rows in per_observer), sense, report, listen, edges, costs,
                              tuple(coordination))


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


__all__ = ["LocalAction", "LocalControlCosts", "LocalControlResult", "LocalPolicy", "QuotaSensingPolicy", "run_local_control"]
