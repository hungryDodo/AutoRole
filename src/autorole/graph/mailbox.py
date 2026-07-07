from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MailboxState:
    payload: np.ndarray  # [N, M, D]
    age: np.ndarray      # [N, M]
    valid: np.ndarray    # [N, M]
    sender: np.ndarray   # [N, M]


class Mailbox:
    """Fixed-slot mailbox for variable-degree neighbors.

    The mailbox keeps a maximum number of neighbor slots per node. Empty or stale
    slots are represented with `valid=0`; neural aggregation then stays fixed-size.
    """

    def __init__(self, num_nodes: int, max_neighbors: int, message_dim: int, ttl: int = 4):
        self.num_nodes = int(num_nodes)
        self.max_neighbors = int(max_neighbors)
        self.message_dim = int(message_dim)
        self.ttl = int(ttl)
        self.state = MailboxState(
            payload=np.zeros((num_nodes, max_neighbors, message_dim), dtype=np.float32),
            age=np.full((num_nodes, max_neighbors), ttl + 1, dtype=np.float32),
            valid=np.zeros((num_nodes, max_neighbors), dtype=np.float32),
            sender=-np.ones((num_nodes, max_neighbors), dtype=np.int32),
        )

    def tick(self) -> None:
        self.state.age += 1
        self.state.valid = (self.state.age <= self.ttl).astype(np.float32) * self.state.valid

    def update_from_topology(self, outgoing: np.ndarray, neighbors: np.ndarray) -> None:
        """Copy outgoing messages into each receiver's slots according to topology."""
        self.tick()
        n, m = neighbors.shape
        for i in range(n):
            for slot in range(m):
                j = int(neighbors[i, slot])
                if j < 0:
                    continue
                self.state.payload[i, slot] = outgoing[j]
                self.state.age[i, slot] = 0
                self.state.valid[i, slot] = 1
                self.state.sender[i, slot] = j

    def snapshot(self) -> MailboxState:
        return MailboxState(
            payload=self.state.payload.copy(),
            age=self.state.age.copy(),
            valid=self.state.valid.copy(),
            sender=self.state.sender.copy(),
        )
