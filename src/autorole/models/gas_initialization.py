"""Source-site initialization evidence helpers for the gas deployment model.

These records describe observed logical value operations.  They intentionally
do not turn declared capacity, ctypes ABI layout, or host validation into
initialization traffic.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib

import numpy as np


_OPERATIONS = frozenset(("read", "write", "capacity", "unresolved"))
_MISSING = object()


def event(source, site, field, operation, *, dtype=None, shape=None, value=_MISSING,
          byte_count=None):
    """Build one typed source-site event with a little-endian value snapshot."""
    if operation not in _OPERATIONS:
        raise ValueError("unknown initialization operation")
    if operation in {"read", "write"}:
        if dtype is None or shape is None or value is _MISSING:
            raise ValueError("typed read/write requires dtype, shape, and value")
        array = np.asarray(value, dtype=np.dtype(dtype).newbyteorder("<")).reshape(shape)
        payload = array.tobytes(order="C")
        if byte_count is not None and int(byte_count) != len(payload):
            raise ValueError("typed initialization byte count differs from snapshot")
        dtype, shape, byte_count = array.dtype.str, list(array.shape), len(payload)
        snapshot_hex, digest = payload.hex(), hashlib.sha256(payload).hexdigest()
    else:
        if value is not _MISSING:
            raise ValueError("capacity/unresolved events do not carry value snapshots")
        if byte_count is not None:
            byte_count = int(byte_count)
            if byte_count < 0:
                raise ValueError("initialization byte count must be nonnegative")
        snapshot_hex = digest = None
        if operation == "unresolved":
            dtype = shape = byte_count = None
        elif shape is not None:
            shape = list(shape)
    return {"source": source, "site": site, "field": field, "operation": operation,
            "dtype": dtype, "shape": shape, "bytes": byte_count,
            "snapshot_hex": snapshot_hex, "sha256": digest}


def typed_event(source, site, field, operation, value, *, dtype=None, shape=None):
    """Convenience wrapper for an actual typed read/write source value.

    Callers may omit ``dtype`` and ``shape`` only when the value itself has a
    concrete NumPy dtype and shape.  The stored snapshot is still normalized to
    explicit little-endian bytes by :func:`event`.
    """
    array = np.asarray(value)
    return event(source, site, field, operation,
                 dtype=array.dtype if dtype is None else dtype,
                 shape=array.shape if shape is None else shape, value=value)


def append_group(groups, owner, origin, reset_index, events):
    """Append one immutable-looking reset group to an instance-local record."""
    if origin not in {"constructor", "reset"} or reset_index != len(groups):
        raise ValueError("initialization groups must be ordered constructor then resets")
    groups.append({"origin": origin, "reset_index": reset_index, "events": list(events)})


def record(owner, groups):
    """Return a detached public record, so callers cannot mutate future state."""
    return {"schema": "autorole.gas_initialization_record.v1", "owner": owner,
            "resets": deepcopy(groups)}


__all__ = ["append_group", "event", "record", "typed_event"]
