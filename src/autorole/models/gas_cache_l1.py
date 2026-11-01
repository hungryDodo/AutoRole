"""Observed LOCAL_CACHE L1 distance with typed logical payload lifetimes."""
from __future__ import annotations

import hashlib
import struct
import weakref

import numpy as np

SCOPE = 'named source-value arrays/scalar for the exact LOCAL_CACHE L1 expression; borrowed input views are not allocations'
EXCLUDES = 'Python/NumPy allocator behavior, object headers, interpreter work and physical memory'


def _array(value, name):
    if not isinstance(value, np.ndarray) or value.dtype != np.int8 or value.shape != (32,):
        raise ValueError(f"{name} must be exact int8[32]")
    return value


def _identity(value):
    array = np.asarray(value)
    payload = np.ascontiguousarray(array.astype(array.dtype.newbyteorder("<"), copy=False)).tobytes()
    return {"dtype": array.dtype.newbyteorder("<").str, "shape": list(array.shape),
            "bytes": len(payload), "snapshot_hex": payload.hex(),
            "sha256": hashlib.sha256(payload).hexdigest()}


class _Observer:
    def __init__(self, source_ref=None):
        from .gas_joined_payloads import namespace
        self._joined_owner=namespace('cache_l1',source_ref=source_ref)
        self.events, self._live, self._refs = [], {}, []
        self.reads = self.writes = self.peak = 0

    def event(self, operation, field, value, *, borrowed=False):
        from .gas_joined_payloads import buffer
        buffer(self._joined_owner,operation,field,value)
        identity = _identity(value)
        row = {"ordinal": len(self.events), "operation": operation, "field": field,
               "borrowed": borrowed, **identity}
        self.events.append(row)
        size = identity["bytes"]
        if operation == "allocate":
            if field in self._live: raise RuntimeError("duplicate L1 allocation")
            self._live[field] = size; self.peak = max(self.peak, sum(self._live.values()))
        elif operation == "read": self.reads += size
        elif operation == "write": self.writes += size
        elif operation == "release":
            if self._live.pop(field, None) != size: raise RuntimeError("invalid L1 release")
        return row

    def watch(self, field, value):
        identity = _identity(value)
        def released(_):
            from .gas_joined_payloads import source_buffer_weak_release
            source_buffer_weak_release(self._joined_owner,field,identity['bytes'])
            if self._live.pop(field, None) != identity['bytes']:
                raise RuntimeError('invalid weak L1 release')
            self.events.append(dict(ordinal=len(self.events), operation='release', field=field,
                                    borrowed=False, **identity))
        self._refs.append(weakref.ref(value, released))


def observe_cache_l1(current, previous, *, source_ref=None):
    """Evaluate the actor's exact L1 expression and retain a source-site record."""
    current, previous = _array(current, "current"), _array(previous, "previous")
    observer = _Observer(source_ref)
    observer.event("read", "current_i8_borrowed", current, borrowed=True)
    current_i16 = current.astype(np.int16)
    observer.event("allocate", "current_i16", current_i16); observer.event("write", "current_i16", current_i16); observer.watch("current_i16", current_i16)
    observer.event("read", "previous_i8_borrowed", previous, borrowed=True)
    previous_i16 = previous.astype(np.int16)
    observer.event("allocate", "previous_i16", previous_i16); observer.event("write", "previous_i16", previous_i16); observer.watch("previous_i16", previous_i16)
    observer.event("read", "current_i16", current_i16); observer.event("read", "previous_i16", previous_i16)
    delta_i16 = current_i16 - previous_i16
    observer.event("allocate", "delta_i16", delta_i16); observer.event("write", "delta_i16", delta_i16); observer.watch("delta_i16", delta_i16)
    del current_i16, previous_i16
    observer.event("read", "delta_i16", delta_i16)
    absolute_i16 = np.abs(delta_i16)
    observer.event("allocate", "absolute_i16", absolute_i16); observer.event("write", "absolute_i16", absolute_i16); observer.watch("absolute_i16", absolute_i16)
    del delta_i16
    observer.event("read", "absolute_i16", absolute_i16)
    sum_i64 = absolute_i16.sum(dtype=np.int64)
    observer.event("allocate", "sum_i64", sum_i64); observer.event("write", "sum_i64", sum_i64)
    del absolute_i16
    observer.event("read", "sum_i64", sum_i64)
    result = int(sum_i64)
    observer.event("release", "sum_i64", sum_i64)
    del sum_i64
    if observer._live: raise RuntimeError("L1 values remain live after result")
    record = {"schema": "autorole.gas-cache-l1.v1", "source": "src/autorole/models/gas_policy.py", "site": "_rollout_policy_rows.LOCAL_CACHE_L1", "result": result, "events": observer.events,
              "logical_read_bytes": observer.reads, "logical_write_bytes": observer.writes,
              "peak_live_bytes": observer.peak, "end_live_bytes": 0,
              "scope": SCOPE, "excludes": EXCLUDES}
    return result, record


def validate_cache_l1(record, expected_current_sha=None, expected_previous_sha=None, expected_result=None):
    """Replay one record using literal signed-byte/short/integer arithmetic."""
    if not isinstance(record, dict) or set(record) != {"schema", "source", "site", "result", "events", "logical_read_bytes", "logical_write_bytes", "peak_live_bytes", "end_live_bytes", "scope", "excludes"} or record["schema"] != "autorole.gas-cache-l1.v1" or record["source"] != "src/autorole/models/gas_policy.py" or record["site"] != "_rollout_policy_rows.LOCAL_CACHE_L1": raise ValueError("cache L1 record schema differs")
    events = record["events"]
    if record['scope'] != SCOPE or record['excludes'] != EXCLUDES:raise ValueError('cache L1 scope differs')
    if not isinstance(events, list): raise ValueError("cache L1 events differ")
    fields = [("read", "current_i8_borrowed", True), ("allocate", "current_i16", False), ("write", "current_i16", False), ("read", "previous_i8_borrowed", True), ("allocate", "previous_i16", False), ("write", "previous_i16", False), ("read", "current_i16", False), ("read", "previous_i16", False), ("allocate", "delta_i16", False), ("write", "delta_i16", False), ("release", "current_i16", False), ("release", "previous_i16", False), ("read", "delta_i16", False), ("allocate", "absolute_i16", False), ("write", "absolute_i16", False), ("release", "delta_i16", False), ("read", "absolute_i16", False), ("allocate", "sum_i64", False), ("write", "sum_i64", False), ("release", "absolute_i16", False), ("read", "sum_i64", False), ("release", "sum_i64", False)]
    if len(events) != len(fields): raise ValueError("cache L1 event count differs")
    for ordinal, (event, expected) in enumerate(zip(events, fields)):
        if not isinstance(event, dict) or set(event) != {"ordinal", "operation", "field", "borrowed", "dtype", "shape", "bytes", "snapshot_hex", "sha256"} or (event["ordinal"], event["operation"], event["field"], event["borrowed"]) != (ordinal, *expected): raise ValueError("cache L1 event order differs")
        payload = bytes.fromhex(event["snapshot_hex"])
        scalar = event['field'] == 'sum_i64'
        borrowed = event['field'] in {'current_i8_borrowed', 'previous_i8_borrowed'}
        dtype, shape, size = ('<i8', [], 8) if scalar else ('|i1', [32], 32) if borrowed else ('<i2', [32], 64)
        if (type(event['ordinal']) is not int or type(event['bytes']) is not int
                or type(event['borrowed']) is not bool
                or (event['dtype'],event['shape'],event['bytes']) != (dtype,shape,size)
                or event['snapshot_hex'] != payload.hex()):
            raise ValueError('cache L1 typed payload differs')
        if event["bytes"] != len(payload) or event["sha256"] != hashlib.sha256(payload).hexdigest(): raise ValueError("cache L1 event hash differs")
    current, previous = bytes.fromhex(events[0]["snapshot_hex"]), bytes.fromhex(events[3]["snapshot_hex"])
    if len(current) != 32 or len(previous) != 32 or events[0]["dtype"] not in {"|i1", "<i1"} or events[3]["dtype"] not in {"|i1", "<i1"} or events[0]["shape"] != [32] or events[3]["shape"] != [32]: raise ValueError("cache L1 operands differ")
    if expected_current_sha is not None and hashlib.sha256(current).hexdigest() != expected_current_sha: raise ValueError("cache L1 current binding differs")
    if expected_previous_sha is not None and hashlib.sha256(previous).hexdigest() != expected_previous_sha: raise ValueError("cache L1 previous binding differs")
    left, right = struct.unpack("<32b", current), struct.unpack("<32b", previous)
    delta = tuple(a - b for a, b in zip(left, right)); absolute = tuple(abs(value) for value in delta); result = sum(absolute)
    expected_payloads = [current, struct.pack("<32h", *left), struct.pack("<32h", *left), previous, struct.pack("<32h", *right), struct.pack("<32h", *right), struct.pack("<32h", *left), struct.pack("<32h", *right), struct.pack("<32h", *delta), struct.pack("<32h", *delta), struct.pack("<32h", *left), struct.pack("<32h", *right), struct.pack("<32h", *delta), struct.pack("<32h", *absolute), struct.pack("<32h", *absolute), struct.pack("<32h", *delta), struct.pack("<32h", *absolute), struct.pack("<q", result), struct.pack("<q", result), struct.pack("<32h", *absolute), struct.pack("<q", result), struct.pack("<q", result)]
    if any(bytes.fromhex(event["snapshot_hex"]) != payload for event, payload in zip(events, expected_payloads)): raise ValueError("cache L1 value replay differs")
    if type(record['result']) is not int or record["result"] != result or (expected_result is not None and result != expected_result): raise ValueError("cache L1 result differs")
    if any(type(record[k])is not int for k in ['logical_read_bytes','logical_write_bytes','peak_live_bytes','end_live_bytes']):raise ValueError('cache L1 total types differ')
    if (record["logical_read_bytes"], record["logical_write_bytes"], record["peak_live_bytes"], record["end_live_bytes"]) != (328, 264, 192, 0): raise ValueError("cache L1 traffic/lifetime differs")
    return dict(record)


__all__ = ["observe_cache_l1", "validate_cache_l1"]
