"""Finite, causal query-authority tokens for CASA-style local controllers.

This is deliberately not a network or receiver implementation.  A token only
authorizes a node's query at a later tick; it exposes neither observations nor
labels and does not infer a query from missing traffic.
"""
from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral


NODES = 31
WORD_BYTES = 6
UINT32_MAX = (1 << 32) - 1


def _integer(value, name, lower, upper):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(name + " must be an integer")
    value = int(value)
    if not lower <= value <= upper:
        raise ValueError(name + " is out of range")
    return value


@dataclass(frozen=True)
class Grant:
    """One canonical six-byte, local query permission."""

    node: int
    valid_from: int
    span: int
    schedule: int

    def __post_init__(self):
        node = _integer(self.node, "node", 0, NODES - 1)
        start = _integer(self.valid_from, "valid_from", 0, UINT32_MAX)
        span = _integer(self.span, "span", 1, 30)
        schedule = _integer(self.schedule, "schedule", 0, 1)
        if start + span > UINT32_MAX + 1:
            raise ValueError("grant end overflows uint32")
        object.__setattr__(self, "node", node)
        object.__setattr__(self, "valid_from", start)
        object.__setattr__(self, "span", span)
        object.__setattr__(self, "schedule", schedule)

    @property
    def end(self):
        """Exclusive end, represented exactly (it may equal ``2**32``)."""
        return self.valid_from + self.span

    def encode(self):
        word = self.node | (self.valid_from << 5) | (self.span << 37) | (self.schedule << 42)
        return word.to_bytes(WORD_BYTES, "little")


def encode_grant(node, valid_from, span, schedule):
    return Grant(node, valid_from, span, schedule).encode()


def decode_grant(packet):
    """Decode only a six-byte canonical word; all spare bits must be zero."""
    if not isinstance(packet, (bytes, bytearray, memoryview)):
        raise ValueError("grant packet must be bytes")
    packet = bytes(packet)
    if len(packet) != WORD_BYTES:
        raise ValueError("grant packet width")
    word = int.from_bytes(packet, "little")
    if word >> 43:
        raise ValueError("grant padding is nonzero")
    return Grant(word & 31, (word >> 5) & UINT32_MAX, (word >> 37) & 31, (word >> 42) & 1)


def _pair(pair):
    if not isinstance(pair, tuple) or len(pair) != 2:
        raise ValueError("pair must be a sorted two-node tuple")
    left, right = (_integer(value, "pair node", 0, NODES - 1) for value in pair)
    if left >= right:
        raise ValueError("pair must be sorted and unique")
    return left, right


def lease_grants(mode, pair, boundary):
    """Build next-lease grants, without transmitting or applying them.

    ``static`` produces the addressed pair for ticks ``boundary+1..+29``.
    ``cyclic`` produces one public-clock token for each node for ticks
    ``boundary+16..+29``.  The latter is a list of individually addressed
    packets, not an implicit broadcast privilege.
    """
    pair = _pair(pair)
    boundary = _integer(boundary, "boundary", 0, UINT32_MAX)
    if mode == "static":
        start, span, schedule, nodes = boundary + 1, 29, 1, pair
    elif mode == "cyclic":
        start, span, schedule, nodes = boundary + 16, 14, 0, range(NODES)
    else:
        raise ValueError("mode must be static or cyclic")
    return tuple(encode_grant(node, start, span, schedule) for node in nodes)


def explicit_grants(pair, delivery):
    """One-tick private grants for a controller's addressed pair."""
    pair = _pair(pair)
    delivery = _integer(delivery, "delivery", 0, UINT32_MAX)
    return tuple(encode_grant(node, delivery + 1, 1, 1) for node in pair)


class TokenAuthority:
    """Per-node causal grant store, independent of sensing and receiver state."""

    def __init__(self):
        self._grant = [None] * NODES

    @staticmethod
    def _tick(tick):
        return _integer(tick, "tick", 0, UINT32_MAX)

    def _expire(self, tick):
        for node, grant in enumerate(self._grant):
            if grant is not None and tick >= grant.end:
                self._grant[node] = None

    def receive(self, packet, deliverytick):
        """Atomically accept one addressed future/current token, or reject it."""
        delivery = self._tick(deliverytick)
        grant = decode_grant(packet)  # all packet validation occurs before mutation
        prior = self._grant[grant.node]
        if grant.valid_from <= delivery:
            raise ValueError("grant must begin strictly after delivery")
        if prior is not None and delivery < prior.end:
            raise ValueError("existing grant is still unexpired at delivery")
        self._grant[grant.node] = grant
        return grant

    def receive_batch(self, packets, deliverytick):
        """Atomically receive a controller batch of at most two addresses."""
        if not isinstance(packets, (tuple, list)) or len(packets) > 2:
            raise ValueError("controller batch must contain at most two packets")
        delivery = self._tick(deliverytick)
        grants = tuple(decode_grant(packet) for packet in packets)
        if len({grant.node for grant in grants}) != len(grants):
            raise ValueError("controller batch repeats an address")
        for grant in grants:
            prior = self._grant[grant.node]
            if grant.valid_from <= delivery or (prior is not None and delivery < prior.end):
                raise ValueError("invalid controller batch")
        for grant in grants:
            self._grant[grant.node] = grant
        return grants

    def allowed(self, node, tick):
        node = _integer(node, "node", 0, NODES - 1)
        tick = self._tick(tick)
        self._expire(tick)
        grant = self._grant[node]
        if grant is None or not grant.valid_from <= tick < grant.end:
            return False
        return grant.schedule == 1 or node in ((2 * tick) % NODES, (2 * tick + 1) % NODES)

    def active_queries(self, tick):
        tick = self._tick(tick)
        self._expire(tick)
        active = []
        for node, grant in enumerate(self._grant):
            if grant is None or not grant.valid_from <= tick < grant.end:
                continue
            if grant.schedule == 1 or node in ((2 * tick) % NODES, (2 * tick + 1) % NODES):
                active.append(node)
        active = tuple(active)
        if len(active) > 2:
            raise ValueError("more than two local queries require a network controller")
        return active

    def packed_state(self, tick=None):
        """Exactly 31 six-byte slots; an all-zero slot denotes no live token."""
        if tick is not None:
            self._expire(self._tick(tick))
        now = None if tick is None else self._tick(tick)
        return b"".join(b"\0" * WORD_BYTES if grant is None or (now is not None and now >= grant.end)
                        else grant.encode() for grant in self._grant)

    def has_grant(self, node, tick=None):
        node = _integer(node, "node", 0, NODES - 1)
        if tick is None:
            return self._grant[node] is not None
        tick = self._tick(tick)
        grant = self._grant[node]
        return grant is not None and tick < grant.end

    def snapshot(self, tick=None):
        """Alias for the fixed 31-by-6-byte serialized token state."""
        return self.packed_state(tick)

    @staticmethod
    def logical_work(grant_packets=0):
        """Transparent logical accounting only; this is not a CPU measurement.

        Each tick visits 31 slots for expiry and 31 for eligibility. Receipt
        checks the prior slot once per packet, then validates one six-byte word.
        """
        packets = _integer(grant_packets, "grant_packets", 0, NODES)
        return {"eligibility_predicate_calls": NODES,
                "expiry_slot_visits": NODES,
                "token_slot_reads": 2 * NODES + packets,
                "grant_validation_words": packets,
                "grant_packet_bytes": packets * WORD_BYTES,
                "per_node_token_bytes": WORD_BYTES,
                "excludes": "measured CPU, timing, radio framing, and host allocation"}


LocalAuthority = TokenAuthority

__all__ = ["Grant", "TokenAuthority", "LocalAuthority", "encode_grant", "decode_grant", "lease_grants", "explicit_grants", "NODES", "WORD_BYTES"]
