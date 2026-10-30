"""Compact Freiburg residual frames reconstructed from public receiver context."""

from __future__ import annotations

import struct

import numpy as np


_FRAME = struct.Struct("<HIbB")
_COMPACT = struct.Struct("<bB")


def _integer(value: object, name: str, low: int, high: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{name} outside supported range")
    return value


def _valid(value: object) -> int:
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    return _integer(value, "valid", 0, 1)


def encode_context(code: int, valid: bool) -> bytes:
    """Encode one residual and validity bit into the two-byte compact payload."""
    code = _integer(code, "code", -127, 127)
    valid = _valid(valid)
    if not valid and code:
        raise ValueError("invalid compact payload must have zero code")
    return _COMPACT.pack(code, valid)


def decode_context(payload: bytes | None, sender: int, tick: int) -> bytes:
    """Recreate the canonical eight-byte frame using receiver-public context."""
    sender = _integer(sender, "sender", 0, 65535)
    tick = _integer(tick, "tick", 0, 2**32 - 1)
    if payload is None:
        return b"\0" * _FRAME.size
    if not isinstance(payload, bytes) or len(payload) != _COMPACT.size:
        raise ValueError("compact payload must be exactly two bytes")
    code, valid = _COMPACT.unpack(payload)
    if valid not in (0, 1):
        raise ValueError("compact validity flag")
    if code == -128 or (not valid and code):
        raise ValueError("invalid compact payload")
    return _FRAME.pack(sender, tick, code, valid)


def reconstruct_frames(
    compact: np.ndarray, present: np.ndarray, sender_ids: np.ndarray
) -> np.ndarray:
    """Vectorially reconstruct ``[H, N, A, 8]`` frames from public tick and sender IDs."""
    if (not isinstance(compact, np.ndarray) or compact.dtype != np.uint8
            or compact.ndim != 4 or compact.shape[-1] != _COMPACT.size):
        raise ValueError("compact must be uint8[H,N,A,2]")
    if not isinstance(present, np.ndarray) or present.dtype != np.bool_ or present.shape != compact.shape[:-1]:
        raise ValueError("present must be bool[H,N,A]")
    if (not isinstance(sender_ids, np.ndarray) or sender_ids.ndim != 1
            or sender_ids.shape != (compact.shape[1],) or sender_ids.dtype == np.bool_
            or not np.issubdtype(sender_ids.dtype, np.integer)):
        raise ValueError("sender_ids must be integer[N]")
    ids = sender_ids.astype(np.int64, copy=False)
    if np.any((ids < 0) | (ids > 65535)):
        raise ValueError("sender outside supported range")

    flags = compact[..., 1]
    codes = compact[..., 0]
    if (np.any((flags[present] != 0) & (flags[present] != 1))
            or np.any(codes[present] == 128)
            or np.any((flags == 0) & present & (codes != 0))):
        raise ValueError("invalid compact payload")

    height, _, _, _ = compact.shape
    if height > 2**32:
        raise ValueError('tick outside supported uint32 range')
    frames = np.zeros(compact.shape[:-1] + (_FRAME.size,), dtype=np.uint8)
    frames[..., 0] = (ids & 0xFF)[None, :, None]
    frames[..., 1] = (ids >> 8)[None, :, None]
    ticks = np.arange(height, dtype=np.uint32)[:, None, None]
    for byte in range(4):
        frames[..., 2 + byte] = (ticks >> (8 * byte)).astype(np.uint8)
    frames[..., 6][present] = codes[present]
    frames[..., 7][present] = flags[present]
    frames[~present] = 0
    return frames


__all__ = ["encode_context", "decode_context", "reconstruct_frames"]
