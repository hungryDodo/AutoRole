"""Packet-timescale receiver-set ceilings on native FlockLab outcomes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autorole.data.flocklab_packet_trace import FlockLabPacketTrace
from autorole.data.p1r_flocklab_adaptive_receivers_mechanisms import (
    AdaptiveReceiverArm,
    ReceiverActivationPlan,
    activation_plan,
    roll_activation,
)
from autorole.data.p1r_flocklab_opportunistic_mechanisms import PriorityPlan


FEEDBACK_WORK_AXES = (
    "feedback_decision_windows",
    "feedback_ack_success_events",
    "feedback_ack_link_transmissions_lower_bound",
    "feedback_ack_payload_link_bytes_lower_bound",
    "feedback_timeout_windows",
)


@dataclass(frozen=True)
class BurstFeedbackArm:
    arm: AdaptiveReceiverArm
    mask: np.ndarray
    feedback_work: tuple[tuple[str, np.ndarray], ...]

    def __post_init__(self) -> None:
        rows = dict(self.feedback_work)
        if tuple(rows) != FEEDBACK_WORK_AXES:
            raise ValueError("burst feedback work axes changed")
        if self.mask.shape != (*self.arm.losses.shape, 16, 68):
            raise ValueError("burst feedback mask is not aligned")
        if self.mask.dtype.kind != "b":
            raise ValueError("burst feedback mask must be Boolean")
        if any(value.shape != self.arm.losses.shape for value in rows.values()):
            raise ValueError("burst feedback work is not aligned")
        if any(value.dtype.kind not in "iu" or np.any(value < 0) for value in rows.values()):
            raise ValueError("burst feedback work is invalid")
        self.mask.setflags(write=False)
        for value in rows.values():
            value.setflags(write=False)

    def mean_feedback_work(self) -> dict[str, float]:
        denominator = self.arm.losses.size
        return {
            name: int(values.sum()) / denominator
            for name, values in self.feedback_work
        }


def _validate_inputs(
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    expanded: PriorityPlan,
    sources: tuple[int, ...],
    offsets: tuple[int, ...],
) -> None:
    expected = (len(offsets), len(trace.test_ids), len(sources))
    if primary.orders.shape != (*expected, 1) or expanded.orders.shape != (*expected, 2):
        raise ValueError("burst receiver plans are not aligned")
    if not np.array_equal(primary.probe_successes, expanded.probe_successes):
        raise ValueError("burst receiver probe outcomes differ")
    if len(sources) != 16 or len(offsets) != 6:
        raise ValueError("burst receiver frozen roster changed")


def packet_delivery_bits(
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    expanded: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact K1/K2 delivery bits without exposing them to causal policies."""

    _validate_inputs(trace, primary, expanded, sources, offsets)
    shape = (*primary.orders.shape[:3], 68)
    one = np.zeros(shape, dtype=bool)
    two = np.zeros(shape, dtype=bool)
    for phase, shift in enumerate(offsets):
        for test in range(len(trace.test_ids)):
            for source_index, source in enumerate(sources):
                for packet in range(68):
                    first_packet = 32 + packet
                    second_packet = 32 + ((packet + shift) % 68)
                    for output, orders in ((one, primary.orders), (two, expanded.orders)):
                        order = tuple(int(value) for value in orders[phase, test, source_index])
                        relay = next(
                            (
                                candidate for candidate in order
                                if trace.streams[test, source, candidate, first_packet]
                            ),
                            None,
                        )
                        output[phase, test, source_index, packet] = bool(
                            relay is not None
                            and trace.streams[test, int(relay), sink, second_packet]
                        )
    one.setflags(write=False)
    two.setflags(write=False)
    return one, two


def exact_packet_oracle_mask(
    one: np.ndarray,
    two: np.ndarray,
    budget: int,
    fit_order: tuple[int, ...],
) -> np.ndarray:
    """Select the exact top-M realized K2-minus-K1 deltas for every packet."""

    if one.shape != two.shape or one.ndim != 4 or one.dtype.kind != "b":
        raise ValueError("packet oracle delivery arrays are invalid")
    sources = one.shape[2]
    if sorted(fit_order) != list(range(sources)) or not 0 <= budget <= sources:
        raise ValueError("packet oracle budget or fit rank is invalid")
    fit_rank = {source: rank for rank, source in enumerate(fit_order)}
    mask = np.zeros(one.shape, dtype=bool)
    for phase in range(one.shape[0]):
        for test in range(one.shape[1]):
            for packet in range(one.shape[3]):
                order = sorted(
                    range(sources),
                    key=lambda source: (
                        -int(two[phase, test, source, packet])
                        + int(one[phase, test, source, packet]),
                        fit_rank[source],
                    ),
                )
                mask[phase, test, order[:budget], packet] = True
    mask.setflags(write=False)
    return mask


def causal_ack_lease_mask(
    one: np.ndarray,
    two: np.ndarray,
    budget: int,
    fit_order: tuple[int, ...],
    lease_packets: int,
    *,
    static_fill: bool,
) -> np.ndarray:
    """Choose packet t from only executed-delivery ACK state through t-1."""

    if one.shape != two.shape or one.ndim != 4 or one.dtype.kind != "b":
        raise ValueError("ACK lease delivery arrays are invalid")
    sources = one.shape[2]
    if (
        sorted(fit_order) != list(range(sources))
        or not 0 <= budget <= sources
        or lease_packets <= 0
    ):
        raise ValueError("ACK lease policy boundary is invalid")
    fit_rank = {source: rank for rank, source in enumerate(fit_order)}
    mask = np.zeros(one.shape, dtype=bool)
    for phase in range(one.shape[0]):
        for test in range(one.shape[1]):
            expires = np.full(sources, -1, dtype=np.int64)
            for packet in range(one.shape[3]):
                urgent = [source for source in range(sources) if expires[source] >= packet]
                urgent.sort(key=lambda source: (-(expires[source] - packet), fit_rank[source]))
                selected = urgent[:budget]
                if static_fill and len(selected) < budget:
                    selected.extend(
                        source for source in fit_order
                        if source not in selected
                    )
                    selected = selected[:budget]
                mask[phase, test, selected, packet] = True
                for source in range(sources):
                    delivered = (
                        two[phase, test, source, packet]
                        if mask[phase, test, source, packet]
                        else one[phase, test, source, packet]
                    )
                    if not delivered:
                        expires[source] = max(expires[source], packet + lease_packets)
    mask.setflags(write=False)
    return mask


def _feedback_work(
    arm: AdaptiveReceiverArm,
    *,
    enabled: bool,
    ack_payload_bytes: int,
    ack_link_hops: int,
) -> tuple[tuple[str, np.ndarray], ...]:
    shape = arm.losses.shape
    work = {name: np.zeros(shape, dtype=np.int64) for name in FEEDBACK_WORK_AXES}
    if enabled:
        logical = 16 * 68
        delivered = np.rint((1.0 - arm.losses) * logical).astype(np.int64)
        if np.any(np.abs((1.0 - arm.losses) * logical - delivered) > 1e-8):
            raise ValueError("burst arm loss is not an exact packet count")
        work["feedback_decision_windows"][:] = logical
        work["feedback_ack_success_events"][:] = delivered
        work["feedback_ack_link_transmissions_lower_bound"][:] = ack_link_hops * delivered
        work["feedback_ack_payload_link_bytes_lower_bound"][:] = (
            ack_payload_bytes * ack_link_hops * delivered
        )
        work["feedback_timeout_windows"][:] = logical - delivered
    return tuple((name, work[name]) for name in FEEDBACK_WORK_AXES)


def roll_burst_mask(
    name: str,
    trace: FlockLabPacketTrace,
    primary: PriorityPlan,
    expanded: PriorityPlan,
    sources: tuple[int, ...],
    sink: int,
    offsets: tuple[int, ...],
    mask: np.ndarray,
    *,
    causal: bool,
    selectable: bool,
    feedback_enabled: bool,
    boundary: str,
    ack_payload_bytes: int = 1,
    ack_link_hops: int = 2,
) -> BurstFeedbackArm:
    plan: ReceiverActivationPlan = activation_plan(
        name, primary, expanded, mask, causal=causal,
        selectable=selectable, boundary=boundary,
    )
    arm = roll_activation(trace, plan, sources, sink, offsets)
    return BurstFeedbackArm(
        arm=arm,
        mask=mask.copy(),
        feedback_work=_feedback_work(
            arm, enabled=feedback_enabled, ack_payload_bytes=ack_payload_bytes,
            ack_link_hops=ack_link_hops,
        ),
    )


__all__ = [
    "BurstFeedbackArm", "FEEDBACK_WORK_AXES", "causal_ack_lease_mask",
    "exact_packet_oracle_mask", "packet_delivery_bits", "roll_burst_mask",
]
