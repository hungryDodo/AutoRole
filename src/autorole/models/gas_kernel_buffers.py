"""Named successful-call bridge payloads; no arrays or addresses retained."""
from numbers import Integral


class BridgeBufferObserver:
    def __init__(self, source_ref=None):
        from .gas_joined_payloads import namespace
        self._joined_owner=namespace('bridge',source_ref=source_ref)
        self._events, self._live = [], {}
        self._peak = self._reads = self._writes = self._transferred = 0

    def event(self, op, name, size, *, source_value=None):
        from .gas_joined_payloads import buffer
        buffer(self._joined_owner,op,name,size if source_value is None else source_value)
        if isinstance(size, bool) or not isinstance(size, Integral) or size < 0:
            raise ValueError("bridge payload bytes must be nonnegative integers")
        size = int(size)
        if op == "allocate":
            if name in self._live: raise ValueError("bridge payload already allocated")
            self._live[name] = size
        elif op in {"release", "transfer"}:
            if self._live.get(name) != size: raise ValueError("bridge release differs from allocation")
            del self._live[name]
            if op == "transfer": self._transferred += size
        elif op == "read":
            self._reads += size
        elif op == "write":
            self._writes += size
        else:
            raise ValueError("unknown bridge payload operation")
        self._peak = max(self._peak, sum(self._live.values()))
        self._events.append({"op": op, "component": name, "bytes": size})

    def record(self):
        if self._live: raise ValueError("bridge still owns named payloads")
        return {"schema": "autorole.gas-bridge-buffers.v1", "events": list(self._events),
                "peak_payload_bytes": self._peak, "logical_read_bytes": self._reads,
                "logical_write_bytes": self._writes, "transferred_output_bytes": self._transferred,
                "end_bridge_owned_bytes": 0,
                "scope": "named bridge input copy, C output and returned NumPy payload; excludes validation, constructor initialization, actor return lifetimes, Python/NumPy internals and physical RAM"}
