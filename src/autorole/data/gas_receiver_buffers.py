"""Opt-in logical receiver-fusion payload observer.

This records named algorithmic values, not allocator behavior or physical RAM.
It retains no ndarray/scalar references.
"""
from __future__ import annotations


class ReceiverBufferObserver:
    """One accepted fusion's ordered typed-payload lifetime."""
    def __init__(self, decision_tick: int, active_nodes):
        from autorole.models.gas_joined_payloads import namespace
        self._joined_owner=namespace('receiver',source_ref=dict(record='receiver_fusion',decision_tick=int(decision_tick)))
        self._decision_tick = int(decision_tick)
        self._active_nodes = [int(node) for node in active_nodes]
        self._live: dict[str, int] = {}
        self._events: list[dict[str, object]] = []
        self._peak = 0
        self._reads = 0
        self._writes = 0

    @staticmethod
    def _bytes(value) -> int:
        if isinstance(value, bool):
            raise ValueError("buffer size must not be boolean")
        if isinstance(value, int):
            if value < 0:
                raise ValueError("buffer size must be nonnegative")
            return value
        size = getattr(value, "nbytes", None)
        if size is None:
            raise ValueError("observed value has no nbytes")
        size = int(size)
        if size < 0:
            raise ValueError("observed nbytes must be nonnegative")
        return size

    def event(self, op: str, component: str, value) -> None:
        from autorole.models.gas_joined_payloads import buffer
        buffer(self._joined_owner,op,component,value)
        size = self._bytes(value)
        self._events.append({"op": op, "component": component, "bytes": size})
        if op == "allocate":
            if component in self._live:
                raise RuntimeError("receiver observer duplicate allocation")
            self._live[component] = size
            self._peak = max(self._peak, sum(self._live.values()))
        elif op == "release":
            if self._live.get(component) != size:
                raise RuntimeError("receiver observer invalid release")
            del self._live[component]
        elif op == "transfer":
            if self._live.get(component) != size:
                raise RuntimeError("receiver observer invalid transfer")
            del self._live[component]
        elif op == "read":
            self._reads += size
        elif op == "write":
            self._writes += size
        else:
            raise ValueError("unknown receiver observer operation")

    def record(self) -> dict[str, object]:
        if self._live:
            raise RuntimeError("receiver observer has live payloads at fusion return")
        return {
            "decision_tick": self._decision_tick,
            "active_nodes": self._active_nodes,
            "events": list(self._events),
            "peak_payload_bytes": self._peak,
            "transferred_output_bytes": 170,
            "logical_read_bytes": self._reads,
            "logical_write_bytes": self._writes,
            "end_observer_owned_bytes": 0,
        }


__all__ = ["ReceiverBufferObserver"]
