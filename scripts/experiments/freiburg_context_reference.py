"""Independent scalar reconstruction for the frozen Freiburg CONTEXT2 frame.

This module deliberately shares no serialization or inference implementation
with the native producer.  It uses only the public logical tick, provisioned
sender identity, compact bytes, and the forty-byte own-history state layout.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


_I8_MIN, _I8_MAX = -(1 << 7), (1 << 7) - 1
_I32_MIN, _I32_MAX = -(1 << 31), (1 << 31) - 1
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1
_Q30 = 1 << 30


def _require_int(value: object, low: int, high: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer")
    value = int(value)
    if not low <= value <= high:
        raise ValueError(f"{label} outside frozen range")
    return value


def _div_even(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("nonpositive divisor")
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    return sign * (quotient + int(2 * remainder > denominator or
                                  (2 * remainder == denominator and quotient & 1)))


def _as_u8(array: object, shape: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(array)
    if result.dtype != np.uint8 or result.shape != shape:
        raise ValueError(f"invalid {label}")
    return result


def _as_bool(array: object, shape: tuple[int, ...], label: str) -> np.ndarray:
    result = np.asarray(array)
    if result.dtype != np.bool_ or result.shape != shape:
        raise ValueError(f"invalid {label}")
    return result


def _i32_le(raw: np.ndarray, offset: int) -> int:
    value = (int(raw[offset]) | (int(raw[offset + 1]) << 8) |
             (int(raw[offset + 2]) << 16) | (int(raw[offset + 3]) << 24))
    return value - (1 << 32) if value & (1 << 31) else value


def decode_context_reference(payload: bytes | None, sender: int, tick: int) -> bytes:
    """Expand a two-byte CONTEXT2 payload into the canonical eight-byte frame."""
    sender = _require_int(sender, 0, (1 << 16) - 1, "sender")
    tick = _require_int(tick, 0, (1 << 32) - 1, "tick")
    if payload is None:
        return bytes(8)
    if not isinstance(payload, bytes) or len(payload) != 2:
        raise ValueError("payload must be exactly two bytes")
    encoded, valid = payload[0], payload[1]
    if valid not in (0, 1):
        raise ValueError("invalid compact validity")
    residual = encoded - 256 if encoded & 128 else encoded
    if not _I8_MIN < residual <= _I8_MAX:
        raise ValueError("compact residual outside frozen code domain")
    if not valid and encoded:
        raise ValueError("invalid compact frame has nonzero code")
    if not valid:
        residual = 0
    return bytes((sender & 255, (sender >> 8) & 255,
                  tick & 255, (tick >> 8) & 255, (tick >> 16) & 255,
                  (tick >> 24) & 255, residual & 255, valid))


def reconstruct_frames_reference(compact: np.ndarray, present: np.ndarray,
                                 sender_ids: Sequence[int]) -> np.ndarray:
    """Reconstruct frames exclusively from compact payloads and public context."""
    compact = np.asarray(compact)
    if compact.dtype != np.uint8 or compact.ndim != 4 or compact.shape[-1] != 2:
        raise ValueError("invalid compact frames")
    h, n, a, _ = compact.shape
    present = _as_bool(present, (h, n, a), "presence")
    if len(sender_ids) != n:
        raise ValueError("sender identity count mismatch")
    senders = [_require_int(value, 0, (1 << 16) - 1, "sender") for value in sender_ids]
    frames = np.zeros((h, n, a, 8), dtype=np.uint8)
    for tick in range(h):
        for node in range(n):
            sender = senders[node]
            for arm in range(a):
                if present[tick, node, arm]:
                    frames[tick, node, arm] = np.frombuffer(
                        decode_context_reference(bytes(compact[tick, node, arm]), sender, tick),
                        dtype=np.uint8)
    return frames


def _curve_codes(curve: Mapping[str, object]) -> list[int]:
    if not isinstance(curve, Mapping) or "codes" not in curve:
        raise ValueError("missing frozen curve codes")
    values = curve["codes"]
    if not isinstance(values, Sequence) or len(values) != 24:
        raise ValueError("invalid frozen curve codes")
    return [_require_int(value, _I8_MIN, _I8_MAX, "curve code") for value in values]


def _head(models: Mapping[str, object], name: str) -> tuple[list[int], int, int]:
    if not isinstance(models, Mapping) or name not in models or not isinstance(models[name], Mapping):
        raise ValueError(f"missing frozen {name} head")
    payload = models[name]
    integer = payload.get("integer", payload)
    if not isinstance(integer, Mapping):
        raise ValueError("invalid frozen integer head")
    weights = integer.get("weights")
    if not isinstance(weights, Sequence) or len(weights) != 5:
        raise ValueError("invalid frozen head weights")
    parsed = [_require_int(value, _I8_MIN, _I8_MAX, "head weight") for value in weights]
    bias = _require_int(integer.get("bias"), _I32_MIN, _I32_MAX, "head bias")
    multiplier = _require_int(integer.get("multiplier"), _I64_MIN, _I64_MAX, "head multiplier")
    return parsed, bias, multiplier


def _forward(codes: list[int], head: tuple[list[int], int, int]) -> tuple[int, int]:
    weights, bias, multiplier = head
    accumulator = bias + sum(code * weight for code, weight in zip(codes, weights, strict=True))
    if not _I32_MIN <= accumulator <= _I32_MAX:
        raise ValueError("frozen int32 accumulator overflow")
    product = accumulator * multiplier
    if not _I64_MIN <= product <= _I64_MAX:
        raise ValueError("frozen int64 rescale overflow")
    residual = _div_even(product, _Q30)
    if not _I64_MIN <= residual <= _I64_MAX:
        raise ValueError("frozen int64 residual overflow")
    return residual, accumulator


def _own_residuals(own: np.ndarray, tick: int, curve: list[int]) -> tuple[bool, list[int], int, bool]:
    values = [_i32_le(own, 5 * (slot % 6)) for slot in range(tick - 5, tick + 1)]
    valid = [int(own[5 * (slot % 6) + 4]) for slot in range(tick - 5, tick + 1)]
    if any(flag not in (0, 1) for flag in valid):
        raise ValueError("invalid own-history validity")
    ready = tick >= 5 and all(valid)
    residuals = []
    if ready:
        for index in range(5):
            raw = _div_even(values[index + 1] - values[index] - 10 * curve[(tick - 5 + index) % 24], 100)
            residuals.append(min(_I8_MAX, max(-127, raw)))
    last_anchor = _i32_le(own, 30)
    has_anchor = int(own[34])
    if has_anchor not in (0, 1):
        raise ValueError("invalid anchor validity")
    return ready, residuals, last_anchor, bool(has_anchor)


def regenerate_reference(state: np.ndarray, received8: np.ndarray, presence: np.ndarray,
                         curve: Mapping[str, object], models: Mapping[str, object],
                         arm_names: Sequence[str]) -> dict[str, np.ndarray]:
    """Regenerate scalar heads from own state and current reconstructed frames only."""
    state = np.asarray(state)
    if state.dtype != np.uint8 or state.ndim != 4 or state.shape[-1] != 70:
        raise ValueError("invalid matched state")
    h, n, a, _ = state.shape
    received8 = _as_u8(received8, (h, n, a, 8), "reconstructed frames")
    presence = _as_bool(presence, (h, n, a), "presence")
    if len(arm_names) != a or any(not isinstance(name, str) for name in arm_names):
        raise ValueError("invalid arm names")
    curve_codes = _curve_codes(curve)
    own_head, current_head = _head(models, "OWN5"), _head(models, "CURRENT_PEER")
    validity = received8[..., 7][presence]
    received_codes = received8[..., 6][presence]
    if np.any((validity != 0) & (validity != 1)):
        raise ValueError("invalid reconstructed frame validity")
    if np.any((validity == 0) & (received_codes != 0)):
        raise ValueError("invalid reconstructed frame has nonzero code")
    if np.any((validity == 1) & (received_codes == 128)):
        raise ValueError("reconstructed residual outside frozen code domain")
    codes = np.zeros((h, n, a, 5), dtype=np.int8)
    heads = np.full((h, n, a), -1, dtype=np.int8)
    accumulators = np.zeros((h, n, a), dtype=np.int64)
    residuals = np.zeros((h, n, a), dtype=np.int64)
    predictions = np.full((h, n, a), np.nan, dtype=np.float64)
    for tick in range(h):
        for node in range(n):
            for arm, name in enumerate(arm_names):
                ready, own_codes, anchor, has_anchor = _own_residuals(state[tick, node, arm, :40], tick, curve_codes)
                if not ready:
                    if has_anchor:
                        heads[tick, node, arm] = 0
                        predictions[tick, node, arm] = anchor / 1000.0
                    continue
                local = name in ("LOCAL_MATCHED", "LOCAL_ECONOMICAL")
                paid_valid = (not local and presence[tick, node, arm] and
                              int(received8[tick, node, arm, 7]) == 1)
                feature = own_codes if not paid_valid else own_codes[1:] + [
                    0 if name == "PAID_ZERO" else
                    (int(received8[tick, node, arm, 6]) - 256 if int(received8[tick, node, arm, 6]) & 128
                     else int(received8[tick, node, arm, 6]))]
                selected = current_head if paid_valid else own_head
                residual, accumulator = _forward(feature, selected)
                codes[tick, node, arm] = feature
                heads[tick, node, arm] = 2 if paid_valid else 1
                accumulators[tick, node, arm] = accumulator
                residuals[tick, node, arm] = residual
                current_milli = _i32_le(state[tick, node, arm, :40], 5 * (tick % 6))
                predictions[tick, node, arm] = (current_milli + 10 * curve_codes[tick % 24] + residual) / 1000.0
    return {"codes": codes, "head": heads, "accumulators": accumulators,
            "residual_predictions": residuals, "predictions": predictions}
