"""Causal bounded-belief updates for paid Intel application receipts."""

from __future__ import annotations

from dataclasses import dataclass
import math

from autorole.data.intel_directed_link import DirectedDataTree
from autorole.data.intel_receiver_belief import (
    BeliefAttempt,
    ReceiverBelief,
    ReceiverHypothesis,
    apply_unobserved_attempt,
)


@dataclass(frozen=True)
class PaidReceiptTransport:
    measurement_payload_bytes: int = 2
    receipt_payload_bytes: int = 4
    frame_overhead_bytes: int = 9
    ack_bytes: int = 4
    bitrate_bps: int = 250_000
    propagation_delay_us: int = 1
    ack_turnaround_us: int = 192
    retry_backoff_us: int = 320
    deadline_us: int = 100_000
    max_retries: int = 1

    def __post_init__(self) -> None:
        positive = (
            self.measurement_payload_bytes, self.receipt_payload_bytes,
            self.ack_bytes, self.bitrate_bps, self.deadline_us,
        )
        nonnegative = (
            self.frame_overhead_bytes, self.propagation_delay_us,
            self.ack_turnaround_us, self.retry_backoff_us,
        )
        if (any(type(value) is not int or value <= 0 for value in positive)
                or any(type(value) is not int or value < 0 for value in nonnegative)
                or type(self.max_retries) is not int
                or self.max_retries not in (0, 1)):
            raise ValueError("Intel paid-receipt transport is invalid")


@dataclass(frozen=True)
class PendingReceiptBeliefUpdate:
    node_index: int
    prior: ReceiverBelief
    attempt: BeliefAttempt
    reverse_delivery_probability: float
    receipt_arrived: bool

    def __post_init__(self) -> None:
        if (type(self.node_index) is not int or self.node_index < 0
                or not isinstance(self.prior, ReceiverBelief)
                or not isinstance(self.attempt, BeliefAttempt)
                or not math.isfinite(self.reverse_delivery_probability)
                or not 0.0 <= self.reverse_delivery_probability <= 1.0
                or type(self.receipt_arrived) is not bool):
            raise ValueError("Intel pending receipt-belief update is invalid")


def application_receipt_absence_probability(
    forward_delivery_probability: float,
    reverse_delivery_probability: float,
) -> float:
    """Return P(sink accepted | no end-to-end application receipt)."""

    forward = float(forward_delivery_probability)
    reverse = float(reverse_delivery_probability)
    if (not math.isfinite(forward) or not math.isfinite(reverse)
            or not 0.0 <= forward <= 1.0
            or not 0.0 <= reverse <= 1.0):
        raise ValueError("Intel receipt probabilities are invalid")
    denominator = 1.0 - forward * reverse
    if denominator <= 1.0e-15:
        raise ValueError("receipt absence has zero modeled probability")
    return forward * (1.0 - reverse) / denominator


def condition_receiver_belief_on_receipt(
    update: PendingReceiptBeliefUpdate,
) -> ReceiverBelief:
    """Apply a next-cut exact receipt or its causally observed absence."""

    if not isinstance(update, PendingReceiptBeliefUpdate):
        raise TypeError("receipt belief update must use the frozen type")
    if update.receipt_arrived:
        return ReceiverBelief(
            update.prior.mode,
            (ReceiverHypothesis(
                1.0, float(update.attempt.generation_ordinal),
                update.attempt.normalized_value,
            ),),
            update.prior.maximum_hypotheses,
        )
    conditional = application_receipt_absence_probability(
        update.attempt.success_probability, update.reverse_delivery_probability,
    )
    if conditional <= 1.0e-15:
        return update.prior
    return apply_unobserved_attempt(
        update.prior,
        BeliefAttempt(
            update.attempt.generation_ordinal,
            update.attempt.normalized_value,
            conditional,
        ),
    )


def transport_kwargs(transport: PaidReceiptTransport) -> dict[str, int]:
    if not isinstance(transport, PaidReceiptTransport):
        raise TypeError("transport must use PaidReceiptTransport")
    return {
        "max_retries": transport.max_retries,
        "frame_overhead_bytes": transport.frame_overhead_bytes,
        "ack_bytes": transport.ack_bytes,
        "bitrate_bps": transport.bitrate_bps,
        "propagation_delay_us": transport.propagation_delay_us,
        "ack_turnaround_us": transport.ack_turnaround_us,
        "retry_backoff_us": transport.retry_backoff_us,
    }


def validate_receipt_round_trip_bound(
    tree: DirectedDataTree, transport: PaidReceiptTransport,
) -> None:
    """Reject configs where the analytic delivery model ignores deadline censoring."""

    if not isinstance(tree, DirectedDataTree) or not isinstance(transport, PaidReceiptTransport):
        raise TypeError("receipt bound inputs use frozen types")

    def hop_bound(payload: int) -> int:
        data = math.ceil(
            (payload + transport.frame_overhead_bytes) * 8_000_000
            / transport.bitrate_bps
        )
        ack = math.ceil(transport.ack_bytes * 8_000_000 / transport.bitrate_bps)
        attempt = (data + transport.propagation_delay_us
                   + transport.ack_turnaround_us + ack
                   + transport.propagation_delay_us)
        return ((transport.max_retries + 1) * attempt
                + transport.max_retries * transport.retry_backoff_us)

    bound = tree.maximum_hops * (
        hop_bound(transport.measurement_payload_bytes)
        + hop_bound(transport.receipt_payload_bytes)
    )
    if bound > transport.deadline_us:
        raise ValueError("receipt round-trip deadline censors the probability model")


__all__ = [
    "PaidReceiptTransport",
    "PendingReceiptBeliefUpdate",
    "application_receipt_absence_probability",
    "condition_receiver_belief_on_receipt",
    "transport_kwargs",
    "validate_receipt_round_trip_bound",
]
