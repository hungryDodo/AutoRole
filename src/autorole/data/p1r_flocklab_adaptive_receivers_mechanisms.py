"""Variable receiver-set mechanisms for the consumed native packet task."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_opportunistic_mechanisms import (
    PriorityPlan,
    _two_stage_probe_estimates,
)


WORK_AXES = (
    "probe_tx", "probe_sink_rx", "route_command_link_hops",
    "route_command_candidate_id_bytes", "block_ack_link_hops",
    "requested_source_tx_capacity", "requested_relay_tx_capacity",
    "primary_listen_windows", "backup_listen_windows", "sink_listen_windows",
    "realized_source_tx", "realized_relay_tx", "successful_first_hop_rx",
    "sink_rx_frames", "duplicate_sink_rx", "multi_receiver_contention_packets",
    "priority_wait_slots", "responsibility_switches", "suppression_miss_packets",
)


@dataclass(frozen=True)
class ReceiverActivationPlan:
    name: str
    primary_orders: np.ndarray
    expanded_orders: np.ndarray
    backup_active: np.ndarray
    probe_attempts: int
    probe_successes: np.ndarray
    causal: bool
    selectable: bool
    boundary: str

    def __post_init__(self) -> None:
        if self.primary_orders.ndim != 4 or self.primary_orders.shape[-1] != 1:
            raise ValueError("receiver activation primary order is invalid")
        if self.expanded_orders.shape != (*self.primary_orders.shape[:-1], 2):
            raise ValueError("receiver activation expanded order is invalid")
        expected_mask = (*self.primary_orders.shape[:-1], 68)
        if self.backup_active.shape != expected_mask or self.backup_active.dtype.kind != "b":
            raise ValueError("receiver activation mask is invalid")
        if self.probe_successes.shape != self.primary_orders.shape[:2]:
            raise ValueError("receiver activation probe accounting is invalid")
        if self.probe_attempts != 32 or np.any(self.probe_successes < 0):
            raise ValueError("receiver activation probe budget changed")
        for primary, expanded in zip(
            self.primary_orders.reshape(-1, 1), self.expanded_orders.reshape(-1, 2)
        ):
            if int(primary[0]) not in {int(value) for value in expanded}:
                raise ValueError("expanded receiver set dropped the primary")
            if int(expanded[0]) == int(expanded[1]):
                raise ValueError("expanded receiver set repeats a relay")
        for value in (
            self.primary_orders, self.expanded_orders, self.backup_active,
            self.probe_successes,
        ):
            value.setflags(write=False)


@dataclass(frozen=True)
class AdaptiveReceiverArm:
    name: str
    losses: np.ndarray
    work: tuple[tuple[str, np.ndarray], ...]
    causal: bool
    selectable: bool
    boundary: str

    def __post_init__(self) -> None:
        rows = dict(self.work)
        if tuple(rows) != WORK_AXES or self.losses.ndim != 2:
            raise ValueError("adaptive receiver result shape changed")
        if any(value.shape != self.losses.shape for value in rows.values()):
            raise ValueError("adaptive receiver work is misaligned")
        if np.any(~np.isfinite(self.losses)) or np.any(self.losses < 0):
            raise ValueError("adaptive receiver loss is invalid")
        if any(value.dtype.kind not in "iu" or np.any(value < 0) for value in rows.values()):
            raise ValueError("adaptive receiver work is invalid")
        if np.any(rows["realized_source_tx"] > rows["requested_source_tx_capacity"]):
            raise ValueError("realized source work exceeds requested capacity")
        if np.any(rows["realized_relay_tx"] > rows["requested_relay_tx_capacity"]):
            raise ValueError("realized relay work exceeds requested capacity")
        if not np.array_equal(rows["primary_listen_windows"], rows["realized_source_tx"]):
            raise ValueError("primary listening and source attempts diverged")
        self.losses.setflags(write=False)
        for value in rows.values():
            value.setflags(write=False)

    @property
    def mean_loss(self) -> float:
        return float(self.losses.mean())

    @property
    def per_test_loss(self) -> np.ndarray:
        return self.losses.mean(axis=0)

    def mean_work(self) -> dict[str, float]:
        denominator = self.losses.shape[0] * self.losses.shape[1]
        return {name: int(values.sum()) / denominator for name, values in self.work}


def _validate_pair(primary: PriorityPlan, expanded: PriorityPlan) -> None:
    if primary.candidate_size != 1 or expanded.candidate_size != 2:
        raise ValueError("adaptive receiver plans require K1 and K2")
    if primary.orders.shape[:-1] != expanded.orders.shape[:-1]:
        raise ValueError("adaptive receiver K1/K2 plans are not aligned")
    if not np.array_equal(primary.probe_successes, expanded.probe_successes):
        raise ValueError("adaptive receiver K1/K2 probe outcomes differ")


def activation_plan(
    name: str,
    primary: PriorityPlan,
    expanded: PriorityPlan,
    backup_active: np.ndarray,
    *,
    causal: bool,
    selectable: bool,
    boundary: str,
) -> ReceiverActivationPlan:
    _validate_pair(primary, expanded)
    return ReceiverActivationPlan(
        name, primary.orders.copy(), expanded.orders.copy(),
        np.asarray(backup_active, dtype=bool).copy(), primary.probe_attempts,
        primary.probe_successes.copy(), causal, selectable, boundary,
    )


def block_source_mask(
    shape: tuple[int, int, int], selected_sources: tuple[int, ...]
) -> np.ndarray:
    mask = np.zeros((*shape, 68), dtype=bool)
    if len(set(selected_sources)) != len(selected_sources) or any(
        source < 0 or source >= shape[2] for source in selected_sources
    ):
        raise ValueError("selected source roster is invalid")
    mask[:, :, selected_sources, :] = True
    return mask


def ranked_block_mask(scores: np.ndarray, budget: int) -> np.ndarray:
    if scores.ndim != 3 or budget < 0 or budget > scores.shape[2]:
        raise ValueError("ranked receiver activation input is invalid")
    mask = np.zeros((*scores.shape, 68), dtype=bool)
    for phase in range(scores.shape[0]):
        for test in range(scores.shape[1]):
            order = sorted(
                range(scores.shape[2]), key=lambda source: (-scores[phase, test, source], source)
            )[:budget]
            mask[phase, test, order, :] = True
    return mask


def temporal_rotation_mask(shape: tuple[int, int, int], budget: int) -> np.ndarray:
    if budget < 0 or budget > shape[2]:
        raise ValueError("temporal receiver budget is invalid")
    mask = np.zeros((*shape, 68), dtype=bool)
    for phase in range(shape[0]):
        for test in range(shape[1]):
            for packet in range(68):
                start = (packet + phase + test) % shape[2]
                for offset in range(budget):
                    mask[phase, test, (start + offset) % shape[2], packet] = True
    return mask


def _expected_delivery(
    source: int,
    order: tuple[int, ...],
    first: Mapping[tuple[int, int], float],
    second: Mapping[int, float],
) -> float:
    remaining = 1.0
    delivered = 0.0
    for relay in order:
        reception = float(first[source, relay])
        delivered += remaining * reception * float(second[relay])
        remaining *= 1.0 - reception
    return delivered


def expected_gain_scores(
    trace: FlockLabPacketTrace,
    sources: tuple[int, ...],
    pools: Mapping[int, tuple[int, ...]],
    relays: tuple[int, ...],
    sink: int,
    first_prior: Mapping[tuple[int, int], float],
    second_prior: Mapping[int, float],
    offsets: tuple[int, ...],
    primary: PriorityPlan,
    expanded: PriorityPlan,
    *,
    current_prefix: bool,
) -> np.ndarray:
    _validate_pair(primary, expanded)
    if current_prefix:
        estimates, _ = _two_stage_probe_estimates(
            trace, sources, pools, relays, sink, first_prior, second_prior, offsets,
        )
    else:
        row = np.asarray([second_prior[relay] for relay in relays], dtype=float)
        estimates = np.broadcast_to(
            row, (len(offsets), len(trace.test_ids), len(relays))
        ).copy()
    relay_index = {relay: index for index, relay in enumerate(relays)}
    scores = np.empty(primary.orders.shape[:-1], dtype=float)
    for phase in range(scores.shape[0]):
        for test in range(scores.shape[1]):
            second = {
                relay: float(estimates[phase, test, relay_index[relay]]) for relay in relays
            }
            for index, source in enumerate(sources):
                one = tuple(int(value) for value in primary.orders[phase, test, index])
                two = tuple(int(value) for value in expanded.orders[phase, test, index])
                scores[phase, test, index] = (
                    _expected_delivery(source, two, first_prior, second)
                    - _expected_delivery(source, one, first_prior, second)
                )
    scores.setflags(write=False)
    return scores


def _source_loss_arrays(
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    expanded: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    _validate_pair(primary, expanded)
    shape = (*primary.orders.shape[:2], len(sources))
    one = np.zeros(shape, dtype=float)
    two = np.zeros(shape, dtype=float)
    for phase, shift in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            for index, source in enumerate(sources):
                delivered = [0, 0]
                for packet in range(68):
                    second_packet = 32 + ((packet + shift) % 68)
                    for arm, orders in enumerate((primary.orders, expanded.orders)):
                        order = tuple(int(value) for value in orders[phase, test, index])
                        chosen = next(
                            (relay for relay in order if trace.streams[test, source, relay, 32 + packet]),
                            None,
                        )
                        delivered[arm] += int(
                            chosen is not None
                            and trace.streams[test, int(chosen), sink, second_packet]
                        )
                one[phase, test, index] = 1.0 - delivered[0] / 68
                two[phase, test, index] = 1.0 - delivered[1] / 68
    one.setflags(write=False)
    two.setflags(write=False)
    return one, two


def exact_gain_scores(
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    expanded: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> np.ndarray:
    one, two = _source_loss_arrays(trace, primary, expanded, sources, sink, offsets)
    scores = one - two
    scores.setflags(write=False)
    return scores


def fit_source_order(scores: np.ndarray) -> tuple[int, ...]:
    if scores.ndim != 3:
        raise ValueError("fit source scores are invalid")
    means = scores.mean(axis=(0, 1))
    return tuple(sorted(range(len(means)), key=lambda source: (-means[source], source)))


def _empty_work(shape: tuple[int, int]) -> dict[str, np.ndarray]:
    return {name: np.zeros(shape, dtype=np.int64) for name in WORK_AXES}


def _switch_count(mask: np.ndarray) -> int:
    if mask.ndim != 2 or mask.shape[1] != 68:
        raise ValueError("receiver activation switch mask is invalid")
    return int(mask[:, 0].sum() + np.not_equal(mask[:, 1:], mask[:, :-1]).sum())


def roll_activation(
    trace: FlockLabPacketTrace,
    plan: ReceiverActivationPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
    *,
    suppression: str = "perfect_priority",
) -> AdaptiveReceiverArm:
    if plan.primary_orders.shape[:3] != (len(offsets), len(trace.test_ids), len(sources)):
        raise ValueError("receiver activation plan and trace are not aligned")
    if suppression not in {"perfect_priority", "native_link_hearing", "no_suppression_flood"}:
        raise ValueError("unknown suppression model")
    shape = plan.primary_orders.shape[:2]
    work = _empty_work(shape)
    delivered = np.zeros(shape, dtype=np.int64)
    logical = 68 * len(sources)
    for phase, shift in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            mask = plan.backup_active[phase, test]
            active_sources = int(np.any(mask, axis=1).sum())
            work["probe_tx"][phase, test] = plan.probe_attempts
            work["probe_sink_rx"][phase, test] = plan.probe_successes[phase, test]
            work["route_command_link_hops"][phase, test] = 2 * len(sources)
            work["route_command_candidate_id_bytes"][phase, test] = len(sources) + active_sources
            work["block_ack_link_hops"][phase, test] = 2 * len(sources)
            work["requested_source_tx_capacity"][phase, test] = logical
            work["requested_relay_tx_capacity"][phase, test] = (
                logical if suppression == "perfect_priority" else logical + int(mask.sum())
            )
            work["primary_listen_windows"][phase, test] = logical
            work["backup_listen_windows"][phase, test] = int(mask.sum())
            work["sink_listen_windows"][phase, test] = logical
            work["realized_source_tx"][phase, test] = logical
            work["responsibility_switches"][phase, test] = _switch_count(mask)
            for source_index, source in enumerate(sources):
                for packet in range(68):
                    active = bool(mask[source_index, packet])
                    orders = plan.expanded_orders if active else plan.primary_orders
                    order = tuple(int(value) for value in orders[phase, test, source_index])
                    received = tuple(
                        relay for relay in order
                        if trace.streams[test, source, relay, 32 + packet]
                    )
                    work["successful_first_hop_rx"][phase, test] += len(received)
                    work["multi_receiver_contention_packets"][phase, test] += int(
                        len(received) > 1
                    )
                    second_packet = 32 + ((packet + shift) % 68)
                    if suppression == "no_suppression_flood":
                        forwarders = received
                    elif suppression == "native_link_hearing" and received:
                        winner = received[0]
                        missed = tuple(
                            relay for relay in received[1:]
                            if not trace.streams[test, winner, relay, second_packet]
                        )
                        forwarders = (winner, *missed)
                        work["suppression_miss_packets"][phase, test] += int(bool(missed))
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
                    work["priority_wait_slots"][phase, test] += (
                        order.index(forwarders[0]) + 1 if forwarders else len(order)
                    )
    losses = 1.0 - delivered.astype(float) / logical
    return AdaptiveReceiverArm(
        f"{plan.name}_{suppression}", losses,
        tuple((axis, work[axis]) for axis in WORK_AXES), plan.causal,
        plan.selectable and suppression == "perfect_priority",
        plan.boundary if suppression == "perfect_priority" else suppression,
    )


def roll_selective_retry(
    name: str,
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
    retry_sources: tuple[int, ...],
) -> AdaptiveReceiverArm:
    if primary.candidate_size != 1 or len(set(retry_sources)) != len(retry_sources):
        raise ValueError("selective retry roster is invalid")
    enabled = set(retry_sources)
    if any(source < 0 or source >= len(sources) for source in enabled):
        raise ValueError("selective retry source is out of range")
    shape = primary.orders.shape[:2]
    work = _empty_work(shape)
    delivered = np.zeros(shape, dtype=np.int64)
    logical = 68 * len(sources)
    for phase, shift in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            capacity = logical + 68 * len(enabled)
            work["probe_tx"][phase, test] = primary.probe_attempts
            work["probe_sink_rx"][phase, test] = primary.probe_successes[phase, test]
            work["route_command_link_hops"][phase, test] = 2 * len(sources)
            work["route_command_candidate_id_bytes"][phase, test] = len(sources)
            work["block_ack_link_hops"][phase, test] = 2 * len(sources)
            work["requested_source_tx_capacity"][phase, test] = capacity
            work["requested_relay_tx_capacity"][phase, test] = capacity
            work["responsibility_switches"][phase, test] = len(enabled)
            for source_index, source in enumerate(sources):
                relay = int(primary.orders[phase, test, source_index, 0])
                attempts = 2 if source_index in enabled else 1
                for packet in range(68):
                    for attempt in range(attempts):
                        index = (packet + attempt) % 68
                        work["realized_source_tx"][phase, test] += 1
                        work["primary_listen_windows"][phase, test] += 1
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
    return AdaptiveReceiverArm(
        name, 1.0 - delivered.astype(float) / logical,
        tuple((axis, work[axis]) for axis in WORK_AXES), True, True,
        "fit_selected_sources_receive_at_most_one_retry",
    )


def fit_retry_source_order(
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> tuple[int, ...]:
    base = roll_selective_retry("base", trace, primary, sources, sink, offsets, ())
    gains = []
    for source in range(len(sources)):
        arm = roll_selective_retry(
            "single", trace, primary, sources, sink, offsets, (source,)
        )
        gains.append(base.mean_loss - arm.mean_loss)
    return tuple(sorted(range(len(sources)), key=lambda source: (-gains[source], source)))


__all__ = [
    "AdaptiveReceiverArm", "ReceiverActivationPlan", "WORK_AXES", "activation_plan",
    "block_source_mask", "exact_gain_scores", "expected_gain_scores",
    "fit_retry_source_order", "fit_source_order", "ranked_block_mask",
    "roll_activation", "roll_selective_retry", "temporal_rotation_mask",
]
