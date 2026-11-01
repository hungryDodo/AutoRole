"""Weak-reference accounting for caller-visible kernel return arrays.

This deliberately describes Python return-object lifetime, not C workspaces or
physical host memory.  It keeps weak references exclusively, so its own
instrumentation cannot extend a returned array's lifetime.
"""
from __future__ import annotations

import weakref
from collections.abc import Mapping

import numpy as np


class ReturnBufferObserver:
    """Observe concrete ``int32[10]`` model returns without retaining them."""
    def __init__(self) -> None:
        self._refs: dict[str, weakref.ReferenceType[np.ndarray]] = {}
        self.events: list[dict[str, object]] = []
        self._event_ordinal = 0
        self._peak_live_bytes = 0

    def _append(self, event: Mapping[str, object]) -> None:
        row = {"ordinal": self._event_ordinal, **event}
        self._event_ordinal += 1
        self.events.append(row)

    def _live(self) -> tuple[list[str], int]:
        tokens = sorted(token for token, reference in self._refs.items() if reference() is not None)
        return tokens, 40 * len(tokens)

    def checkpoint(self, checkpoint: str, *, tick: int | None = None, node: int | None = None,
                   kind: str | None = None, call_ordinal: int | None = None) -> None:
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:joined._emit('checkpoint',site=checkpoint,tick=tick,node=node,kind=kind,call_ordinal=call_ordinal)
        tokens, live_bytes = self._live()
        event: dict[str, object] = {"event": "checkpoint", "checkpoint": checkpoint,
                                    "live_token_ids": tokens, "live_bytes": live_bytes}
        if tick is not None: event["tick"] = int(tick)
        if node is not None: event["node"] = int(node)
        if kind is not None: event["kind"] = kind
        if call_ordinal is not None: event["call_ordinal"] = int(call_ordinal)
        self._append(event)

    def watch(self, output: object, *, kind: str, node: int, call_ordinal: int,
              output_sha256: str) -> None:
        from .gas_joined_payloads import active
        joined=active()
        if joined is not None:joined.adopt_array(output,'model_output','returned_output_i32')
        if joined is not None:joined.bind_array_source(output,dict(record='kernel_return',ordinal=call_ordinal))
        if not isinstance(output, np.ndarray) or output.shape != (10,) or output.dtype != np.int32:
            raise RuntimeError("observed kernel return must be exact int32[10]")
        token = f"{kind}:{node}:{call_ordinal}"
        if token in self._refs:
            raise RuntimeError("duplicate observed caller-return token")
        self._append({"event": "allocation", "token": token, "kind": kind, "node": int(node),
                      "call_ordinal": int(call_ordinal), "output_sha256": output_sha256,
                      "bytes": 40, "shape": [10], "dtype": "int32"})
        observer_ref = weakref.ref(self)
        def released(_reference: weakref.ReferenceType[np.ndarray], *, token: str = token,
                     kind: str = kind, node: int = int(node), call_ordinal: int = int(call_ordinal),
                     output_sha256: str = output_sha256, observer_ref: weakref.ReferenceType[ReturnBufferObserver] = observer_ref) -> None:
            observer = observer_ref()
            if observer is not None:
                if joined is not None and joined.sources is not None:joined.sources.release(dict(record='kernel_return',ordinal=call_ordinal))
                observer._refs.pop(token, None)
                observer._append({"event": "release", "token": token, "kind": kind, "node": node,
                                  "call_ordinal": call_ordinal, "output_sha256": output_sha256, "bytes": 40})
        self._refs[token] = weakref.ref(output, released)
        _, live_bytes = self._live()
        self._peak_live_bytes = max(self._peak_live_bytes, live_bytes)

    def record(self, *, mode: str, input_feature_sha256: str) -> dict[str, object]:
        tokens, end_live_bytes = self._live()
        allocations = sum(event["event"] == "allocation" for event in self.events)
        releases = sum(event["event"] == "release" for event in self.events)
        checkpoints = sum(event["event"] == "checkpoint" for event in self.events)
        return {"schema": "autorole.gas-caller-returns.v1", "mode": mode,
                "input_feature_sha256": input_feature_sha256, "events": list(self.events),
                "totals": {"allocation_count": allocations, "release_count": releases,
                           "checkpoint_count": checkpoints, "peak_live_bytes": self._peak_live_bytes,
                           "expected_peak_live_bytes": 40, "end_live_bytes": end_live_bytes,
                           "end_live_token_ids": tokens},
                "scope": "explicit weakref-observed NumPy model return arrays only",
                "excludes": "packets, predictions, raw inputs, gate copied features/contexts, cache copies, constructors, validation, Python/NumPy internals, allocator and physical RAM"}


__all__ = ["ReturnBufferObserver"]
