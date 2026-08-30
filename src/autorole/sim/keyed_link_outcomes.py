"""Policy-order-independent frame-loss draws for paired simulator arms.

The default event-network backend intentionally keeps its historical sequential RNG.
This optional provider instead partitions loss state by a caller-supplied logical packet
and path hop.  An unrelated packet can therefore consume no randomness or burst state
belonging to a packet shared by two policy arms.

Burst state evolves over the actual data/ACK/retry frames of one logical path hop.  It
does not carry across logical packets; this bounded semantic is deliberate and should not
be presented as the default backend's cross-packet Gilbert process.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Literal, Protocol


FrameType = Literal["data", "ack"]


class BurstLossLike(Protocol):
    good_drop_probability: float
    bad_drop_probability: float
    good_to_bad_probability: float
    bad_to_good_probability: float
    initial_bad: bool


def _non_negative_integer(value: int, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


@dataclass(frozen=True)
class KeyedPacketIdentity:
    """Stable identity for one physical hop of one logical application packet.

    ``logical_packet`` is a semantic slot shared across paired arms, such as a
    source/sample-generation number.  It must never be an arm-local send ordinal:
    inserting an earlier policy-specific packet would then rename the common packet
    and defeat pairing.
    """

    logical_step: int
    logical_packet: int
    packet_src: int
    packet_dst: int
    path_hop: int
    link_src: int
    link_dst: int

    def __post_init__(self) -> None:
        for name in (
            "logical_step",
            "logical_packet",
            "packet_src",
            "packet_dst",
            "path_hop",
            "link_src",
            "link_dst",
        ):
            _non_negative_integer(getattr(self, name), name)
        if self.link_src == self.link_dst:
            raise ValueError("keyed link endpoints must differ")

    def as_tuple(self) -> tuple[int, ...]:
        return (
            self.logical_step,
            self.logical_packet,
            self.packet_src,
            self.packet_dst,
            self.path_hop,
            self.link_src,
            self.link_dst,
        )


@dataclass(frozen=True)
class KeyedFrameSample:
    lost: bool
    bad_before: bool
    bad_after: bool
    drop_probability: float
    transition_probability: float


class KeyedLinkOutcomes:
    """Produce deterministic loss samples without consuming a shared RNG stream."""

    SCHEMA = "autorole.keyed-link-outcomes.v1"

    def __init__(self, transport_seed: int) -> None:
        self.transport_seed = _non_negative_integer(transport_seed, "transport_seed")
        self._bad: dict[KeyedPacketIdentity, bool] = {}
        self._samples: dict[
            tuple[KeyedPacketIdentity, int, FrameType], KeyedFrameSample
        ] = {}

    @property
    def descriptor(self) -> dict[str, object]:
        return {
            "schema": self.SCHEMA,
            "transport_seed": self.transport_seed,
            "state_scope": "logical_packet_path_hop",
        }

    def sample(
        self,
        identity: KeyedPacketIdentity,
        *,
        retry_attempt: int,
        frame_type: FrameType,
        burst_loss: BurstLossLike,
    ) -> KeyedFrameSample:
        if not isinstance(identity, KeyedPacketIdentity):
            raise TypeError("identity must be KeyedPacketIdentity")
        attempt = _non_negative_integer(retry_attempt, "retry_attempt")
        if attempt < 1:
            raise ValueError("retry_attempt must start at one")
        if frame_type not in ("data", "ack"):
            raise ValueError("frame_type must be 'data' or 'ack'")
        cache_key = (identity, attempt, frame_type)
        cached = self._samples.get(cache_key)
        if cached is not None:
            return cached

        bad_before = self._bad.get(identity, bool(burst_loss.initial_bad))
        drop_probability = float(
            burst_loss.bad_drop_probability
            if bad_before
            else burst_loss.good_drop_probability
        )
        transition_probability = float(
            burst_loss.bad_to_good_probability
            if bad_before
            else burst_loss.good_to_bad_probability
        )
        lost = self._uniform(identity, attempt, frame_type, "drop") < drop_probability
        changed = (
            self._uniform(identity, attempt, frame_type, "transition")
            < transition_probability
        )
        bad_after = not bad_before if changed else bad_before
        sample = KeyedFrameSample(
            lost=lost,
            bad_before=bad_before,
            bad_after=bad_after,
            drop_probability=drop_probability,
            transition_probability=transition_probability,
        )
        self._samples[cache_key] = sample
        self._bad[identity] = bad_after
        return sample

    def _uniform(
        self,
        identity: KeyedPacketIdentity,
        attempt: int,
        frame_type: FrameType,
        purpose: str,
    ) -> float:
        document = {
            "schema": self.SCHEMA,
            "transport_seed": self.transport_seed,
            "identity": identity.as_tuple(),
            "retry_attempt": attempt,
            "frame_type": frame_type,
            "purpose": purpose,
        }
        encoded = json.dumps(
            document, sort_keys=True, separators=(",", ":")
        ).encode("ascii")
        value = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")
        return value / float(1 << 64)


__all__ = [
    "FrameType",
    "KeyedFrameSample",
    "KeyedLinkOutcomes",
    "KeyedPacketIdentity",
]
