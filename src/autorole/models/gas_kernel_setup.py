"""Explicit constructor/reset payload observation for the gas ctypes bridge."""
from __future__ import annotations

from numbers import Integral


class SetupObserver:
    """Ordered named setup payload events; retained ctypes buffers are allowed."""
    def __init__(self):
        from .gas_joined_payloads import namespace
        self._joined_owner=namespace('setup')
        self._events: list[dict[str, object]] = []
        self._live: dict[str, int] = {}
        self._reads = self._writes = self._peak = 0

    def event(self, op: str, component: str, size: int) -> None:
        from .gas_joined_payloads import buffer
        domain='workspace'if component=='ctypes_workspace'else 'model'if component=='ctypes_model'else 'persistent'if component=='ctypes_state'else 'deployment'
        buffer(self._joined_owner,op,component,size,domain)
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
            raise ValueError("setup payload bytes must be nonnegative integers")
        size = int(size)
        if op == "allocate":
            if component in self._live: raise ValueError("setup payload already allocated")
            self._live[component] = size
        elif op == "release":
            if self._live.get(component) != size: raise ValueError("setup release differs from allocation")
            del self._live[component]
        elif op == "read": self._reads += size
        elif op in {"write", "zero"}: self._writes += size
        else: raise ValueError("unknown setup payload operation")
        self._peak = max(self._peak, sum(self._live.values()))
        self._events.append({"op": op, "component": component, "bytes": size})

    def record(self) -> dict[str, object]:
        return {"schema": "autorole.gas-kernel-setup-buffers.v1", "events": list(self._events),
                "peak_payload_bytes": self._peak, "logical_read_bytes": self._reads,
                "logical_write_bytes": self._writes, "reserved_at_end_bytes": sum(self._live.values()),
                "reserved_components": dict(self._live),
                "scope": "named ctypes model/state/workspace payload construction; excludes ABI padding, telemetry and physical RAM"}
