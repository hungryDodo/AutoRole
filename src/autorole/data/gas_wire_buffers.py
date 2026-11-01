"""Opt-in metadata-only observations of canonical gas wire payloads.

The observer is intentionally a logical named-payload trace, not an allocator
or Python-object memory measurement.  A single instance may be shared by an
actor's receiver and belief states.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import math
import struct
import weakref


class WireBufferObserver:
    """Collect completed canonical codec and decoded-payload operations.

    ``operation`` scopes one real operation.  Inputs not allocated by that
    operation (packets and caller arrays) are recorded as borrowed reads;
    allocated payloads must be released or transferred before scope exit.
    """
    def __init__(self):
        self._calls: list[dict[str, object]] = []
        self._next_ordinal = 0
        self._decoded_events: list[dict[str, object]] = []
        self._decoded_live: dict[int, tuple[str, int, weakref.ReferenceType]] = {}
        self._decoded_next_token = 0
        self._decoded_peak = 0
        self._receiver_scales = None

    def bind_receiver_scales(self, scales):
        values = [float(v) for v in scales]
        if len(values)!=2 or not all(math.isfinite(v)and v>0 for v in values):
            raise ValueError("wire receiver scales must be two positive finite values")
        if self._receiver_scales is not None and self._receiver_scales != values:
            raise ValueError("wire observer cannot merge different receiver models")
        self._receiver_scales = values

    @staticmethod
    def _bytes(value) -> int:
        if isinstance(value, bytes):
            return len(value)
        size = getattr(value, "nbytes", None)
        if size is None:
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError("wire payload bytes must be nonnegative")
            return value
        return int(size)

    @staticmethod
    def _digest(value) -> str:
        if isinstance(value, bytes):
            raw = value
        else:
            raw = value.tobytes()
        return hashlib.sha256(raw).hexdigest()

    @contextmanager
    def operation(self, op: str, *, tick: int | None = None, node_id: int | None = None,
                  branch: int | None = None, packet: bytes | None = None):
        from autorole.models.gas_joined_payloads import namespace,buffer
        joined_owner=namespace('wire',source_ref=dict(record='wire_call',ordinal=len(self._calls)))
        if not isinstance(op, str) or not op:
            raise ValueError("wire operation must be named")
        call = {"call_ordinal": None, "op": op, "tick": None if tick is None else int(tick),
                "node_id": None if node_id is None else int(node_id),
                "branch": None if branch is None else int(branch),
                "packet_hex": None if packet is None else packet.hex(),
                "payload_sha256": {}, "events": [], "peak_payload_bytes": 0,
                "logical_read_bytes": 0, "logical_write_bytes": 0,
                "transferred_output_bytes": 0, "end_observer_owned_bytes": 0}
        live: dict[str, int] = {}

        def event(kind: str, component: str, value, *, digest=False) -> None:
            buffer(joined_owner,kind,component,value)
            size = self._bytes(value)
            if digest:
                call["payload_sha256"][component] = self._digest(value)
            if kind == "allocate":
                if component in live:
                    raise RuntimeError("wire payload already allocated")
                live[component] = size
            elif kind in {"release", "transfer"}:
                if live.get(component) != size:
                    raise RuntimeError("wire payload release differs from allocation")
                del live[component]
                if kind == "transfer":
                    call["transferred_output_bytes"] += size
            elif kind == "read":
                call["logical_read_bytes"] += size
            elif kind == "write":
                call["logical_write_bytes"] += size
            else:
                raise ValueError("unknown wire payload operation")
            call["peak_payload_bytes"] = max(call["peak_payload_bytes"], sum(live.values()))
            call["events"].append({"op": kind, "component": component, "bytes": size})

        def bind_metadata(*, tick=None, node_id=None, branch=None) -> None:
            if tick is not None:
                call["tick"] = int(tick)
            if node_id is not None:
                call["node_id"] = int(node_id)
            if branch is not None:
                call["branch"] = int(branch)

        def bind_packet(value: bytes) -> None:
            if not isinstance(value, bytes):
                raise ValueError("wire packet metadata must be bytes")
            call["packet_hex"] = value.hex()

        def track_decoded(value, component: str) -> None:
            self._track_decoded(value, component, at_call_ordinal=len(self._calls))

        event.bind_metadata = bind_metadata
        event.bind_packet = bind_packet
        event.track_decoded = track_decoded

        try:
            yield event
        except Exception:
            # Failed codec/causal validation has no completed wire operation.
            raise
        else:
            if live:
                raise RuntimeError("wire operation returned with owned payloads")
            call["call_ordinal"] = self._next_ordinal
            self._next_ordinal += 1
            self._calls.append(call)

    def _track_decoded(self, value, component: str, *, at_call_ordinal: int) -> None:
        """Track a decoder-owned ndarray until its last Python reference dies."""
        size = self._bytes(value)
        if component not in {"score_acc_i32", "feedback_codes_u8"}:
            raise ValueError("only decoded wire arrays have tracked lifetimes")
        token = self._decoded_next_token
        self._decoded_next_token += 1
        observer_ref = weakref.ref(self)

        def released(_reference, *, token=token, observer_ref=observer_ref):
            observer = observer_ref()
            if observer is not None:
                observer._release_decoded(token)

        reference = weakref.ref(value, released)
        self._decoded_live[token] = (component, size, reference)
        self._decoded_events.append({"op": "allocate", "token": token,
                                     "component": component, "bytes": size,
                                     "at_call_ordinal": at_call_ordinal})
        self._decoded_peak = max(self._decoded_peak,
                                 sum(item[1] for item in self._decoded_live.values()))

    def _release_decoded(self, token: int) -> None:
        entry = self._decoded_live.pop(token, None)
        if entry is None:
            return
        component, size, _reference = entry
        self._decoded_events.append({"op": "release", "token": token,
                                     "component": component, "bytes": size,
                                     "after_completed_calls": len(self._calls)})

    def belief_copy(self, decoded_codes, *, tick: int, node_id: int,
                    packet: bytes | None = None) -> None:
        """Record a flat-H8 consumer's real read of already-decoded codes."""
        with self.operation("belief_receive", tick=tick, node_id=node_id, packet=packet) as observe:
            observe("read", "decoded_feedback_codes_u8", decoded_codes, digest=True)

    def record(self, *, mode: str, input_feature_sha256: str) -> dict[str, object]:
        """Return a detached actor-bound trace without retaining payload objects."""
        calls = deepcopy(self._calls)
        decoded_lifetimes = {"events": deepcopy(self._decoded_events),
                             "peak_live_payload_bytes": self._decoded_peak,
                             "live_payload_bytes_at_record": sum(item[1] for item in self._decoded_live.values()),
                             "scope": "weak-reference lifetime of decoder-allocated score_acc_i32 and feedback_codes_u8 ndarrays only; packet bytes and caller-return ownership remain outside this trace"}
        return {"schema": "autorole.gas-wire-buffers.v1", "mode": mode,
                "input_feature_sha256": input_feature_sha256, "calls": calls,
                "receiver_branch_scales_f64": None if self._receiver_scales is None else list(self._receiver_scales),
                "receiver_branch_scales_sha256": None if self._receiver_scales is None else hashlib.sha256(struct.pack('=2d',*self._receiver_scales)).hexdigest(),
                "decoded_lifetimes": decoded_lifetimes,
                "totals": {"calls": len(calls),
                           "logical_read_bytes": sum(call["logical_read_bytes"] for call in calls),
                           "logical_write_bytes": sum(call["logical_write_bytes"] for call in calls),
                           "logical_highwater_bytes": max((call["peak_payload_bytes"] for call in calls), default=0)},
                "scope": {"payload": "canonical score/feedback packets and decoded score/codes payloads",
                          "operation_peak_payload_bytes": "maximum observer-owned payload within one operation, not a whole-wire-domain live peak; decoded_lifetimes supplies cross-operation decoded-array liveness",
                          "borrowed_inputs": "caller arrays and packet bytes are reads, not observer-owned allocations",
                          "excludes": "persistent cache/belief state traffic, Python objects/strings/struct internals, validation temporaries, allocator behavior, trace retention and physical RAM; packet/caller-return lifetimes remain unresolved",
                          "complete_live_buffer_axis": False}}


__all__ = ["WireBufferObserver"]
