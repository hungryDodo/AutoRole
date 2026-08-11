from __future__ import annotations

from dataclasses import dataclass

import numpy as np


MAILBOX_SCHEMA_VERSION = 1
EMPTY_SENDER_ID = 0xFFFF
_UINT16_MAX = 0xFFFF
_UINT16_HALF_RANGE = 0x8000


@dataclass
class MailboxState:
    payload: np.ndarray  # [N, M, D]
    age: np.ndarray      # [N, M]
    valid: np.ndarray    # [N, M]
    sender: np.ndarray   # [N, M]
    sequence: np.ndarray # [N, M], uint16 transport sequence


class Mailbox:
    """Fixed-slot mailbox for variable-degree neighbors.

    The mailbox keeps a maximum number of neighbor slots per node. Empty or stale
    slots are represented with `valid=0`; neural aggregation then stays fixed-size.
    """

    def __init__(self, num_nodes: int, max_neighbors: int, message_dim: int, ttl: int = 4):
        if num_nodes <= 0 or max_neighbors <= 0 or message_dim <= 0:
            raise ValueError("mailbox dimensions must be positive")
        if not 0 <= ttl < _UINT16_MAX:
            raise ValueError("mailbox ttl must fit the deployed age domain")
        self.num_nodes = int(num_nodes)
        self.max_neighbors = int(max_neighbors)
        self.message_dim = int(message_dim)
        self.ttl = int(ttl)
        self._topology_sequence = 0
        self.state = MailboxState(
            payload=np.zeros((num_nodes, max_neighbors, message_dim), dtype=np.float32),
            age=np.zeros((num_nodes, max_neighbors), dtype=np.uint8),
            valid=np.zeros((num_nodes, max_neighbors), dtype=np.float32),
            sender=np.full((num_nodes, max_neighbors), EMPTY_SENDER_ID, dtype=np.uint16),
            sequence=np.zeros((num_nodes, max_neighbors), dtype=np.uint16),
        )

    @staticmethod
    def _is_newer_sequence(candidate: int, current: int) -> bool:
        """Return true exactly for the RFC-1982-style uint16 forward half-range."""

        delta = (int(candidate) - int(current)) & _UINT16_MAX
        return 0 < delta < _UINT16_HALF_RANGE

    def _validate_delivery(
        self, receiver: int, sender: int, sequence: int, payload: np.ndarray
    ) -> np.ndarray:
        def wire_integer(value: object, label: str) -> int:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"mailbox {label} must be an integer")
            return int(value)

        receiver = wire_integer(receiver, "receiver")
        sender = wire_integer(sender, "sender")
        sequence = wire_integer(sequence, "sequence")
        if not 0 <= receiver < self.num_nodes:
            raise ValueError("mailbox receiver is outside the configured node range")
        if not 0 <= sender < EMPTY_SENDER_ID:
            raise ValueError("mailbox sender is outside the uint16 wire domain")
        if not 0 <= sequence <= _UINT16_MAX:
            raise ValueError("mailbox sequence is outside the uint16 wire domain")
        values = np.asarray(payload)
        if values.shape != (self.message_dim,) or not np.issubdtype(values.dtype, np.number):
            raise ValueError("mailbox payload must be a numeric [message_dim] vector")
        if not np.all(np.isfinite(values)):
            raise ValueError("mailbox payload must be finite")
        return values

    def accept(
        self, receiver: int, *, sender: int, sequence: int, payload: np.ndarray
    ) -> bool:
        """Apply one current AR1 delivery using deployed stale-sequence semantics.

        The method intentionally does not impose Q7 on the generic simulator's
        floating payloads.  Exact-Q7 callers bind the same shape and sequence
        contract while quantization remains the export/reference responsibility.
        """

        values = self._validate_delivery(receiver, sender, sequence, payload)
        receiver = int(receiver)
        sender = int(sender)
        sequence = int(sequence)
        sender_slots = np.where(self.state.sender[receiver] == sender)[0]
        if sender_slots.size:
            slot = int(sender_slots[0])
            if self.state.valid[receiver, slot] and not self._is_newer_sequence(
                sequence, int(self.state.sequence[receiver, slot])
            ):
                return False
        else:
            empty = np.where(self.state.valid[receiver] == 0)[0]
            slot = int(empty[0]) if empty.size else int(np.argmax(self.state.age[receiver]))
        self.state.payload[receiver, slot] = values
        self.state.age[receiver, slot] = 0
        self.state.valid[receiver, slot] = 1
        self.state.sender[receiver, slot] = sender
        self.state.sequence[receiver, slot] = sequence
        self._canonicalize_receiver(receiver)
        return True

    def tick(self) -> None:
        active = self.state.valid.astype(bool)
        self.state.age[active] = np.minimum(
            self.state.age[active].astype(np.uint16) + 1, 255
        ).astype(np.uint8)
        self.state.valid[(self.state.age > self.ttl) & active] = 0
        for receiver in range(self.num_nodes):
            self._canonicalize_receiver(receiver)

    def _canonicalize_receiver(self, receiver: int) -> None:
        """Compact active slots in ascending sender order, exactly as firmware does."""

        active = np.flatnonzero(self.state.valid[receiver])
        ordered = active[np.argsort(self.state.sender[receiver, active], kind="stable")]
        payload = self.state.payload[receiver, ordered].copy()
        age = self.state.age[receiver, ordered].copy()
        sender = self.state.sender[receiver, ordered].copy()
        sequence = self.state.sequence[receiver, ordered].copy()
        self.state.payload[receiver].fill(0)
        self.state.age[receiver].fill(0)
        self.state.valid[receiver].fill(0)
        self.state.sender[receiver].fill(EMPTY_SENDER_ID)
        self.state.sequence[receiver].fill(0)
        count = len(ordered)
        self.state.payload[receiver, :count] = payload
        self.state.age[receiver, :count] = age
        self.state.valid[receiver, :count] = 1
        self.state.sender[receiver, :count] = sender
        self.state.sequence[receiver, :count] = sequence

    def update_from_topology(
        self, outgoing: np.ndarray, neighbors: np.ndarray, *, sequence: int | None = None
    ) -> None:
        """Copy outgoing messages into each receiver's slots according to topology."""
        outgoing = np.asarray(outgoing)
        neighbors = np.asarray(neighbors)
        if outgoing.shape != (self.num_nodes, self.message_dim):
            raise ValueError("outgoing must have shape [nodes, message_dim]")
        if neighbors.ndim != 2 or neighbors.shape[0] != self.num_nodes:
            raise ValueError("neighbors must have shape [nodes, slots]")
        if neighbors.shape[1] > self.max_neighbors:
            raise ValueError("topology degree exceeds mailbox capacity")
        if sequence is None:
            sequence = self._topology_sequence
            self._topology_sequence = (self._topology_sequence + 1) & _UINT16_MAX
        self.tick()
        for receiver in range(self.num_nodes):
            for sender_raw in neighbors[receiver]:
                sender = int(sender_raw)
                if sender < 0:
                    continue
                self.accept(
                    receiver, sender=sender, sequence=sequence, payload=outgoing[sender]
                )

    def snapshot(self) -> MailboxState:
        return MailboxState(
            payload=self.state.payload.copy(),
            age=self.state.age.copy(),
            valid=self.state.valid.copy(),
            sender=self.state.sender.copy(),
            sequence=self.state.sequence.copy(),
        )
