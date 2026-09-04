"""Packet-exact receiver-driven forwarding mechanisms and work accounting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import permutations
from typing import Mapping

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_packet_mechanisms import (
    TwoStageVariant,
    _phase_indices,
    _posterior,
    _two_stage_scores,
)


WORK_AXES = (
    "probe_tx", "probe_sink_rx", "route_command_link_hops",
    "route_command_candidate_id_bytes", "block_ack_link_hops",
    "requested_source_tx_capacity", "requested_relay_tx_capacity",
    "candidate_listen_windows", "sink_listen_windows",
    "realized_source_tx", "realized_relay_tx",
    "successful_first_hop_rx", "sink_rx_frames", "duplicate_sink_rx",
    "multi_receiver_contention_packets", "priority_wait_slots",
)


@dataclass(frozen=True)
class PriorityPlan:
    name: str
    orders: np.ndarray
    probe_attempts: int
    probe_successes: np.ndarray
    causal: bool
    accounted: bool
    provenance: str

    def __post_init__(self) -> None:
        if self.orders.ndim != 4 or self.orders.shape[-1] not in (1, 2, 3):
            raise ValueError("priority plan has invalid shape")
        if self.probe_successes.shape != self.orders.shape[:2]:
            raise ValueError("priority plan probe accounting is misaligned")
        if self.probe_attempts < 0 or np.any(self.probe_successes < 0):
            raise ValueError("priority plan has invalid probe accounting")
        if np.any(self.probe_successes > self.probe_attempts):
            raise ValueError("priority plan received more probes than attempted")
        for order in self.orders.reshape(-1, self.orders.shape[-1]):
            if len(set(int(value) for value in order)) != len(order):
                raise ValueError("priority plan repeats a relay")
        self.orders.setflags(write=False)
        self.probe_successes.setflags(write=False)

    @property
    def candidate_size(self) -> int:
        return int(self.orders.shape[-1])


@dataclass(frozen=True)
class ForwardingArm:
    name: str
    losses: np.ndarray
    work: tuple[tuple[str, np.ndarray], ...]
    candidate_size: int
    mode: str
    causal: bool
    accounted: bool
    boundary: str

    def __post_init__(self) -> None:
        if self.losses.ndim != 2 or not np.all(np.isfinite(self.losses)):
            raise ValueError("forwarding losses are invalid")
        if np.any((self.losses < 0) | (self.losses > 1)):
            raise ValueError("forwarding losses leave [0,1]")
        rows = dict(self.work)
        if tuple(rows) != WORK_AXES:
            raise ValueError("forwarding work axes changed")
        if any(value.shape != self.losses.shape for value in rows.values()):
            raise ValueError("forwarding work is not aligned with losses")
        if any(value.dtype.kind not in "iu" or np.any(value < 0) for value in rows.values()):
            raise ValueError("forwarding work must be nonnegative integers")
        if self.candidate_size not in (1, 2, 3):
            raise ValueError("forwarding candidate size is invalid")
        self.losses.setflags(write=False)
        for value in rows.values():
            value.setflags(write=False)

    @property
    def per_test_loss(self) -> np.ndarray:
        return self.losses.mean(axis=0)

    @property
    def mean_loss(self) -> float:
        return float(self.losses.mean())

    def work_totals(self) -> dict[str, int]:
        return {name: int(values.sum()) for name, values in self.work}


def _order(
    source: int,
    pool: tuple[int, ...],
    first_prior: Mapping[tuple[int, int], float],
    second: Mapping[int, float],
    size: int,
) -> tuple[int, ...]:
    selected = sorted(
        pool, key=lambda relay: (-first_prior[source, relay] * second[relay], relay),
    )[:size]
    return tuple(sorted(selected, key=lambda relay: (-second[relay], relay)))


def _tile_orders(
    orders: tuple[tuple[int, ...], ...], phases: int, tests: int,
) -> np.ndarray:
    row = np.asarray(orders, dtype=np.int16)
    return np.broadcast_to(row, (phases, tests, *row.shape)).copy()


def _uniform_probe_estimates(
    trace: FlockLabPacketTrace,
    relays: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    means = np.empty((len(offsets), len(trace.test_ids), len(relays)), dtype=float)
    received = np.zeros((len(offsets), len(trace.test_ids)), dtype=np.int32)
    counts = tuple(4 if index < 2 else 3 for index in range(len(relays)))
    if sum(counts) != 32:
        raise ValueError("uniform probe schedule changed")
    for phase, offset in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            for index, (relay, count) in enumerate(zip(relays, counts)):
                successes = int(trace.streams[
                    test, relay, sink, _phase_indices(offset, count)
                ].sum())
                means[phase, test, index] = _posterior(successes, count, 0.5, 0.0)[0]
                received[phase, test] += successes
    return means, received


def _two_stage_probe_estimates(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...],
    sink: int,
    first_prior: Mapping[tuple[int, int], float],
    second_prior: Mapping[int, float],
    offsets: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    variant = TwoStageVariant(2, "variance_incidence", 3, 0.0)
    means_out = np.empty((len(offsets), len(trace.test_ids), len(relays)), dtype=float)
    received = np.zeros((len(offsets), len(trace.test_ids)), dtype=np.int32)
    for phase, offset in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            successes: dict[int, int] = {}
            means: dict[int, float] = {}
            variances: dict[int, float] = {}
            for relay in relays:
                successes[relay] = int(trace.streams[
                    test, relay, sink, _phase_indices(offset, 2)
                ].sum())
                means[relay], variances[relay] = _posterior(
                    successes[relay], 2, second_prior[relay], 0.0,
                )
            scores = _two_stage_scores(
                variant, sources, pools, relays, first_prior, means, variances,
            )
            focused = sorted(relays, key=lambda relay: (-scores[relay], relay))[:3]
            extra = Counter(focused[index % 3] for index in range(12))
            for index, relay in enumerate(relays):
                count = 2 + extra[relay]
                successes[relay] = int(trace.streams[
                    test, relay, sink, _phase_indices(offset, count)
                ].sum())
                means_out[phase, test, index] = _posterior(
                    successes[relay], count, second_prior[relay], 0.0,
                )[0]
                received[phase, test] += successes[relay]
    return means_out, received


def priority_plans(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...],
    sink: int,
    first_prior: Mapping[tuple[int, int], float],
    second_prior: Mapping[int, float],
    offsets: tuple[int, ...],
) -> dict[str, PriorityPlan]:
    uniform, uniform_rx = _uniform_probe_estimates(trace, relays, sink, offsets)
    two_stage, two_stage_rx = _two_stage_probe_estimates(
        trace, sources, pools, relays, sink, first_prior, second_prior, offsets,
    )
    relay_index = {relay: index for index, relay in enumerate(relays)}
    result: dict[str, PriorityPlan] = {}
    for size in (1, 2, 3):
        historical = tuple(
            _order(source, pools[source], first_prior, second_prior, size)
            for source in sources
        )
        result[f"historical_prior_k{size}"] = PriorityPlan(
            f"historical_prior_k{size}",
            _tile_orders(historical, len(offsets), len(trace.test_ids)),
            32, uniform_rx.copy(), True, True, "past_months_with_32_outcome_ignored_dummy_probes",
        )
        for name, estimates, received in (
            ("uniform_32", uniform, uniform_rx),
            ("selected_two_stage_32", two_stage, two_stage_rx),
        ):
            orders = np.empty(
                (len(offsets), len(trace.test_ids), len(sources), size), dtype=np.int16,
            )
            for phase in range(len(offsets)):
                for test in range(len(trace.test_ids)):
                    second = {
                        relay: float(estimates[phase, test, relay_index[relay]])
                        for relay in relays
                    }
                    for source_index, source in enumerate(sources):
                        orders[phase, test, source_index] = _order(
                            source, pools[source], first_prior, second, size,
                        )
            key = f"{name}_k{size}"
            result[key] = PriorityPlan(
                key, orders, 32, received.copy(), True, True,
                "current_prefix_relay_to_sink_native_probe_bits",
            )
    return result


def full_prefix_plans(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...],
    sink: int,
    first_prior: Mapping[tuple[int, int], float],
    offsets: tuple[int, ...],
) -> dict[str, PriorityPlan]:
    received = np.zeros((len(offsets), len(trace.test_ids)), dtype=np.int32)
    orders = {
        size: np.empty((len(offsets), len(trace.test_ids), len(sources), size), dtype=np.int16)
        for size in (1, 2, 3)
    }
    for test in range(len(trace.test_ids)):
        second = {
            relay: float(trace.streams[test, relay, sink, :32].mean()) for relay in relays
        }
        count = sum(int(trace.streams[test, relay, sink, :32].sum()) for relay in relays)
        for phase in range(len(offsets)):
            received[phase, test] = count
            for size in (1, 2, 3):
                for source_index, source in enumerate(sources):
                    orders[size][phase, test, source_index] = _order(
                        source, pools[source], first_prior, second, size,
                    )
    return {
        f"full_prefix_320_k{size}": PriorityPlan(
            f"full_prefix_320_k{size}", orders[size], 320, received.copy(), True, False,
            "all_ten_relay_prefixes_unaccounted_causal_diagnostic",
        )
        for size in (1, 2, 3)
    }


def suffix_oracle_plans(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> dict[str, PriorityPlan]:
    orders = {
        size: np.empty((len(offsets), len(trace.test_ids), len(sources), size), dtype=np.int16)
        for size in (1, 2, 3)
    }
    for test in range(len(trace.test_ids)):
        first = {
            (source, relay): float(trace.streams[test, source, relay, 32:].mean())
            for source in sources for relay in pools[source]
        }
        second = {
            relay: float(trace.streams[test, relay, sink, 32:].mean()) for relay in relays
        }
        for phase in range(len(offsets)):
            for size in (1, 2, 3):
                for source_index, source in enumerate(sources):
                    orders[size][phase, test, source_index] = _order(
                        source, pools[source], first, second, size,
                    )
    zeros = np.zeros((len(offsets), len(trace.test_ids)), dtype=np.int32)
    return {
        f"suffix_oracle_k{size}": PriorityPlan(
            f"suffix_oracle_k{size}", orders[size], 0, zeros.copy(), False, False,
            "current_suffix_noncausal_priority_diagnostic",
        )
        for size in (1, 2, 3)
    }


def _source_order_loss(
    trace: FlockLabPacketTrace,
    source: int,
    order: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> float:
    delivered = total = 0
    for shift in offsets:
        for test in range(len(trace.test_ids)):
            for packet in range(68):
                chosen = next(
                    (relay for relay in order if trace.streams[test, source, relay, 32 + packet]),
                    None,
                )
                delivered += int(chosen is not None and trace.streams[
                    test, int(chosen), sink, 32 + ((packet + shift) % 68)
                ])
                total += 1
    return 1.0 - delivered / total


def fit_fixed_orders(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    sink: int,
    offsets: tuple[int, ...],
) -> dict[int, tuple[tuple[int, ...], ...]]:
    result = {}
    for size in (1, 2, 3):
        rows = []
        for source in sources:
            rows.append(min(
                permutations(pools[source], size),
                key=lambda order: (_source_order_loss(trace, source, order, sink, offsets), order),
            ))
        result[size] = tuple(rows)
    return result


def fixed_fit_plan(
    name: str,
    orders: tuple[tuple[int, ...], ...],
    phases: int,
    tests: int,
    dummy_probe_successes: np.ndarray,
) -> PriorityPlan:
    return PriorityPlan(
        name, _tile_orders(orders, phases, tests), 32, dummy_probe_successes.copy(),
        True, True, "full_2019_11_fit_then_frozen_with_matched_dummy_probes",
    )


def anchored_fallback_plan(
    name: str,
    primary: PriorityPlan,
    expanded: PriorityPlan,
) -> PriorityPlan:
    if primary.candidate_size != 1 or expanded.candidate_size not in (2, 3):
        raise ValueError("anchored fallback requires K1 and K2/K3 plans")
    if primary.orders.shape[:3] != expanded.orders.shape[:3]:
        raise ValueError("anchored fallback plans are not aligned")
    orders = np.empty_like(expanded.orders)
    for index in np.ndindex(primary.orders.shape[:3]):
        anchor = int(primary.orders[index][0])
        expanded_order = tuple(int(value) for value in expanded.orders[index])
        if anchor not in expanded_order:
            raise ValueError("expanded candidate set dropped the K1 anchor")
        orders[index] = (anchor,) + tuple(value for value in expanded_order if value != anchor)
    return PriorityPlan(
        name, orders, expanded.probe_attempts, expanded.probe_successes.copy(),
        primary.causal and expanded.causal, primary.accounted and expanded.accounted,
        "k1_choice_first_then_same_estimator_fallbacks",
    )


def rotate_receiver_suffixes(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
) -> FlockLabPacketTrace:
    streams = trace.streams.copy()
    for test in range(len(trace.test_ids)):
        for source_index, source in enumerate(sources):
            for receiver_index, relay in enumerate(pools[source]):
                shift = (17 * (receiver_index + 1) + 7 * source_index + 11 * test) % 68
                streams[test, source, relay, 32:] = np.roll(
                    streams[test, source, relay, 32:], shift,
                )
    return FlockLabPacketTrace(
        trace.test_ids, trace.node_ids, streams,
        {**trace.audit, "control": "independent_circular_receiver_suffix_rotation"},
    )


def _empty_work(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    return {name: np.zeros(shape, dtype=np.int64) for name in WORK_AXES}


def roll_forwarding(
    name: str,
    trace: FlockLabPacketTrace,
    plan: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
    *,
    mode: str = "priority",
) -> ForwardingArm:
    if plan.orders.shape[:3] != (len(offsets), len(trace.test_ids), len(sources)):
        raise ValueError("forwarding plan and packet trace are not aligned")
    if mode not in {"priority", "dummy", "round_robin", "flood", "oracle"}:
        raise ValueError("unknown receiver-driven forwarding mode")
    shape = plan.orders.shape[:2]
    work = _empty_work(shape)
    delivered = np.zeros(shape, dtype=np.int64)
    logical = 68 * len(sources)
    size = plan.candidate_size
    for phase, shift in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            work["probe_tx"][phase, test] = plan.probe_attempts
            work["probe_sink_rx"][phase, test] = plan.probe_successes[phase, test]
            work["route_command_link_hops"][phase, test] = 2 * len(sources)
            work["route_command_candidate_id_bytes"][phase, test] = size * len(sources)
            work["block_ack_link_hops"][phase, test] = 2 * len(sources)
            work["requested_source_tx_capacity"][phase, test] = logical
            work["requested_relay_tx_capacity"][phase, test] = (
                logical * size if mode == "flood" else logical
            )
            work["candidate_listen_windows"][phase, test] = (
                logical if mode == "round_robin" else logical * size
            )
            work["sink_listen_windows"][phase, test] = (
                logical * size if mode == "flood" else logical
            )
            work["realized_source_tx"][phase, test] = logical
            for source_index, source in enumerate(sources):
                order = tuple(int(value) for value in plan.orders[phase, test, source_index])
                for packet in range(68):
                    second_packet = 32 + ((packet + shift) % 68)
                    active = (order[packet % size],) if mode == "round_robin" else order
                    received = tuple(
                        relay for relay in active if trace.streams[test, source, relay, 32 + packet]
                    )
                    work["successful_first_hop_rx"][phase, test] += len(received)
                    work["multi_receiver_contention_packets"][phase, test] += int(len(received) > 1)
                    if mode == "dummy":
                        forwarders = received[:1] if received and received[0] == order[0] else ()
                    elif mode == "flood":
                        forwarders = received
                    elif mode == "oracle":
                        successful = tuple(
                            relay for relay in received if trace.streams[test, relay, sink, second_packet]
                        )
                        forwarders = successful[:1] or received[:1]
                    else:
                        forwarders = received[:1]
                    work["realized_relay_tx"][phase, test] += len(forwarders)
                    successes = sum(
                        int(trace.streams[test, relay, sink, second_packet])
                        for relay in forwarders
                    )
                    work["sink_rx_frames"][phase, test] += successes
                    work["duplicate_sink_rx"][phase, test] += max(0, successes - 1)
                    delivered[phase, test] += int(successes > 0)
                    if mode in {"priority", "dummy", "oracle"}:
                        rank = order.index(forwarders[0]) + 1 if forwarders else size
                        work["priority_wait_slots"][phase, test] += rank
    losses = 1.0 - delivered.astype(float) / logical
    return ForwardingArm(
        name, losses, tuple((axis, work[axis]) for axis in WORK_AXES), size, mode,
        plan.causal, plan.accounted and mode != "oracle",
        "perfect_priority_suppression_unmeasured" if mode == "priority" else mode,
    )


def roll_static_retry(
    name: str,
    trace: FlockLabPacketTrace,
    plan: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
    attempts: int,
) -> ForwardingArm:
    if plan.candidate_size != 1 or attempts not in (2, 3):
        raise ValueError("static retry requires a K1 plan and two or three attempts")
    shape = plan.orders.shape[:2]
    work = _empty_work(shape)
    delivered = np.zeros(shape, dtype=np.int64)
    logical = 68 * len(sources)
    for phase, shift in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            work["probe_tx"][phase, test] = plan.probe_attempts
            work["probe_sink_rx"][phase, test] = plan.probe_successes[phase, test]
            work["route_command_link_hops"][phase, test] = 2 * len(sources)
            work["route_command_candidate_id_bytes"][phase, test] = len(sources)
            work["block_ack_link_hops"][phase, test] = 2 * len(sources)
            for axis in (
                "requested_source_tx_capacity", "requested_relay_tx_capacity",
            ):
                work[axis][phase, test] = attempts * logical
            for source_index, source in enumerate(sources):
                relay = int(plan.orders[phase, test, source_index, 0])
                for packet in range(68):
                    for attempt in range(attempts):
                        index = (packet + attempt) % 68
                        work["realized_source_tx"][phase, test] += 1
                        work["candidate_listen_windows"][phase, test] += 1
                        work["sink_listen_windows"][phase, test] += 1
                        received = int(trace.streams[test, source, relay, 32 + index])
                        work["successful_first_hop_rx"][phase, test] += received
                        if not received:
                            continue
                        work["realized_relay_tx"][phase, test] += 1
                        success = int(trace.streams[
                            test, relay, sink, 32 + ((index + shift) % 68)
                        ])
                        work["sink_rx_frames"][phase, test] += success
                        if success:
                            delivered[phase, test] += 1
                            break
    return ForwardingArm(
        name, 1.0 - delivered.astype(float) / logical,
        tuple((axis, work[axis]) for axis in WORK_AXES), 1, f"static_retry_{attempts}",
        plan.causal, plan.accounted, "overlapping_suffix_bits_are_a_bounded_retry_control",
    )


__all__ = [
    "ForwardingArm", "PriorityPlan", "WORK_AXES", "anchored_fallback_plan",
    "fit_fixed_orders", "fixed_fit_plan", "full_prefix_plans", "priority_plans",
    "roll_forwarding", "roll_static_retry", "rotate_receiver_suffixes",
    "suffix_oracle_plans",
]
