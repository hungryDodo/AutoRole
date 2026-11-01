"""Five-byte nullable uint32 clock with source-site logical access evidence."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import struct

import numpy as np

SCOPE = 'packed logical uint32 value plus validity byte; source-value accesses only, not physical RAM'
EXCLUDES = 'NumPy/Python object storage, allocator/interpreter work and physical memory'


def _sha(value): return hashlib.sha256(bytes(value)).hexdigest()


def _slot(slot, payload, operation):
    dtype, shape = ("<u4", []) if slot == "value_u32" else ("|u1", [])
    return {"operation": operation, "slot": slot, "dtype": dtype, "shape": shape,
            "bytes": len(payload), "sourcevalue_hex": bytes(payload).hex(), "sha256": _sha(payload)}


class NullableU32Clock:
    """Own a packed little-endian value/validity clock; zero is a legal value."""
    def __init__(self):
        self._state = np.zeros(5, dtype=np.uint8)
        self._value_view = self._state[:4].view('<u4')
        self._valid_view = self._state[4:5]
        self._operations = []
        self._append("init", {}, None, [_slot("value_u32", self._state[:4], "write"),
                                         _slot("valid_u8", self._state[4:5], "write")])

    def _append(self, op, args, result, events):
        self._operations.append({"ordinal": len(self._operations), "op": op, "args": args,
                                 "result": result, "events": events, "stateafter_sha256": _sha(self._state)})

    def read(self):
        valid = int(self._valid_view[0])
        events = [_slot("valid_u8", self._state[4:5], "read")]
        if not valid:
            self._append("read", {}, None, events)
            return None
        value = int(self._value_view[0])
        events.append(_slot("value_u32", self._state[:4], "read"))
        self._append("read", {}, value, events)
        return value

    def set(self, value):
        if value is None:
            stored, valid, result = 0, 0, None
        else:
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                raise ValueError("clock value must be None or uint32")
            value = int(value)
            if not 0 <= value <= 0xffffffff: raise ValueError("clock value outside uint32")
            stored, valid, result = value, 1, value
        self._value_view[0] = stored; self._valid_view[0] = valid
        self._append("set", {"value": result}, result, [_slot("value_u32", self._state[:4], "write"),
                                                           _slot("valid_u8", self._state[4:5], "write")])

    def record(self):
        events = [event for operation in self._operations for event in operation["events"]]
        return {"schema": "autorole.gas-nullable-u32-clock.v1", "source": "src/autorole/data/gas_nullable_clock.py",
                "capacity_bytes": 5, "operations": deepcopy(self._operations),
                "totals": {"read_bytes": sum(event["bytes"] for event in events if event["operation"] == "read"),
                           "write_bytes": sum(event["bytes"] for event in events if event["operation"] == "write")},
                "scope": SCOPE, "excludes": EXCLUDES}


def validate_nullable_clock(record, expected_calls=None):
    """Independently replay packed bytes and reject altered access evidence."""
    keys = {"schema", "source", "capacity_bytes", "operations", "totals", "scope", "excludes"}
    if not isinstance(record, dict) or set(record) != keys or record.get("schema") != "autorole.gas-nullable-u32-clock.v1" or record.get("source") != "src/autorole/data/gas_nullable_clock.py" or record.get("capacity_bytes") != 5: raise ValueError("nullable clock schema/capacity differs")
    operations = record["operations"]
    if type(record['capacity_bytes']) is not int or record['scope'] != SCOPE or record['excludes'] != EXCLUDES:
        raise ValueError('nullable clock capacity type/scope differs')
    if not isinstance(operations, list) or not operations: raise ValueError("nullable clock operations differ")
    state, reads, writes = bytearray(5), 0, 0
    for ordinal, operation in enumerate(operations):
        if not isinstance(operation, dict) or set(operation) != {"ordinal", "op", "args", "result", "events", "stateafter_sha256"} or type(operation['ordinal']) is not int or operation["ordinal"] != ordinal: raise ValueError("nullable clock operation order differs")
        op, args, events = operation["op"], operation["args"], operation["events"]
        if ordinal == 0:
            if (op, args, operation["result"]) != ("init", {}, None): raise ValueError("nullable clock initialization differs")
            expected = [("write", "value_u32", bytes(4)), ("write", "valid_u8", b"\0")]
        elif op == "read":
            expected = [("read", "valid_u8", bytes([state[4]]))]
            value = None if not state[4] else struct.unpack("<I", state[:4])[0]
            if value is not None: expected.append(("read", "value_u32", bytes(state[:4])))
            if args != {} or operation["result"] != value: raise ValueError("nullable clock read result differs")
            if value is not None and type(operation['result']) is not int: raise ValueError('nullable clock read type differs')
        elif op == "set":
            value = args.get("value") if isinstance(args, dict) and set(args) == {"value"} else object()
            if isinstance(value, bool) or (value is not None and (not isinstance(value, int) or not 0 <= value <= 0xffffffff)): raise ValueError("nullable clock set value differs")
            raw, valid = (bytes(4), b"\0") if value is None else (struct.pack("<I", value), b"\1")
            state[:4], state[4] = raw, valid[0]
            expected = [("write", "value_u32", raw), ("write", "valid_u8", valid)]
            if operation["result"] != value: raise ValueError("nullable clock set result differs")
            if value is not None and type(operation['result']) is not int: raise ValueError('nullable clock set type differs')
        else: raise ValueError("nullable clock operation differs")
        if not isinstance(events, list) or len(events) != len(expected): raise ValueError("nullable clock event count differs")
        for event, (kind, slot, payload) in zip(events, expected):
            dtype = "<u4" if slot == "value_u32" else "|u1"
            if not isinstance(event, dict) or set(event) != {"operation", "slot", "dtype", "shape", "bytes", "sourcevalue_hex", "sha256"} or (event["operation"], event["slot"], event["dtype"], event["shape"], event["bytes"]) != (kind, slot, dtype, [], len(payload)) or event["sourcevalue_hex"] != payload.hex() or event["sha256"] != _sha(payload): raise ValueError("nullable clock slot evidence differs")
            if type(event['bytes']) is not int: raise ValueError('nullable clock byte type differs')
            reads += len(payload) if kind == "read" else 0; writes += len(payload) if kind == "write" else 0
        if operation["stateafter_sha256"] != _sha(state): raise ValueError("nullable clock state hash differs")
    if record["totals"] != {"read_bytes": reads, "write_bytes": writes}: raise ValueError("nullable clock totals differ")
    if any(type(record['totals'][key]) is not int for key in ['read_bytes','write_bytes']): raise ValueError('nullable clock total type differs')
    if expected_calls is not None and [{"op": op["op"], **op["args"], **({"result": op["result"]} if op["op"] == "read" else {})} for op in operations[1:]] != expected_calls: raise ValueError("nullable clock caller schedule differs")
    return deepcopy(record), {"read_bytes": reads, "write_bytes": writes, "capacity_bytes": 5}


class NullableClockOwner:
    """Shared private boundary for opt-in wire-state clock representations."""
    def _initialize_decision_clock(self, typed_clock):
        if type(typed_clock) is not bool: raise ValueError('typed_clock must be boolean')
        self._decision_clock = NullableU32Clock() if typed_clock else None

    @property
    def _last_decision_tick(self):
        return self._decision_clock.read() if self._decision_clock is not None else self._legacy_last_decision_tick

    @_last_decision_tick.setter
    def _last_decision_tick(self, value):
        if self._decision_clock is None: self._legacy_last_decision_tick = value
        else: self._decision_clock.set(value)

    def clock_execution_record(self):
        return None if self._decision_clock is None else self._decision_clock.record()


__all__ = ["NullableU32Clock", "validate_nullable_clock"]
