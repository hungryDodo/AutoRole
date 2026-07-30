from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from autorole.graph.topology import Topology


TraceSink = Callable[[dict], None]


@dataclass
class NetworkFaultModel:
    drop_probability: float = 0.0
    delay_steps: int = 0
    disconnected_nodes: set[int] = field(default_factory=set)

    def validate(self) -> None:
        if not 0.0 <= self.drop_probability <= 1.0:
            raise ValueError("drop_probability must be in [0, 1]")
        if self.delay_steps < 0:
            raise ValueError("delay_steps must be non-negative")


@dataclass(frozen=True)
class DeliveredMessage:
    receiver: int
    sender: int
    sequence: int
    payload: np.ndarray


class NetworkBackend(Protocol):
    def send(self, outgoing: np.ndarray, sequence: int) -> None: ...

    def deliver(self, sequence: int) -> list[DeliveredMessage]: ...

    def disconnect(self, node: int) -> None: ...

    def recover(self, node: int) -> None: ...


class InMemoryNetworkBackend:
    """Seeded message transport with trace-compatible ns-3/Renode boundary."""

    def __init__(
        self,
        topology: Topology,
        fault_model: NetworkFaultModel | None = None,
        seed: int = 0,
        trace_sink: TraceSink | None = None,
    ):
        self.topology = topology
        self.fault_model = fault_model or NetworkFaultModel()
        self.fault_model.validate()
        self.rng = np.random.default_rng(seed)
        self.trace_sink = trace_sink
        self._pending: list[tuple[int, DeliveredMessage]] = []

    def _trace(self, event: dict) -> None:
        if self.trace_sink is not None:
            self.trace_sink(event)

    def send(self, outgoing: np.ndarray, sequence: int) -> None:
        outgoing = np.asarray(outgoing)
        for receiver in range(self.topology.num_nodes):
            for sender_raw in self.topology.neighbors[receiver]:
                sender = int(sender_raw)
                if sender < 0:
                    continue
                if receiver in self.fault_model.disconnected_nodes or sender in self.fault_model.disconnected_nodes:
                    self._trace({"event": "drop_disconnected", "seq": sequence, "src": sender, "dst": receiver})
                    continue
                if self.rng.random() < self.fault_model.drop_probability:
                    self._trace({"event": "drop_random", "seq": sequence, "src": sender, "dst": receiver})
                    continue
                message = DeliveredMessage(receiver, sender, sequence, outgoing[sender].copy())
                delivery_step = int(sequence) + self.fault_model.delay_steps
                self._pending.append((delivery_step, message))
                self._trace({"event": "enqueue", "seq": sequence, "deliver": delivery_step, "src": sender, "dst": receiver})

    def deliver(self, sequence: int) -> list[DeliveredMessage]:
        ready = [message for due, message in self._pending if due <= sequence]
        self._pending = [(due, message) for due, message in self._pending if due > sequence]
        for message in ready:
            self._trace({"event": "deliver", "seq": message.sequence, "at": sequence, "src": message.sender, "dst": message.receiver})
        return ready

    def disconnect(self, node: int) -> None:
        self.fault_model.disconnected_nodes.add(int(node))
        self._trace({"event": "disconnect", "node": int(node)})

    def recover(self, node: int) -> None:
        self.fault_model.disconnected_nodes.discard(int(node))
        self._trace({"event": "recover", "node": int(node)})


__all__ = [
    "DeliveredMessage",
    "InMemoryNetworkBackend",
    "NetworkBackend",
    "NetworkFaultModel",
    "TraceSink",
]
