"""Causal received-message context construction for N1 fixture sequences."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


def _nonnegative_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{label} must be a non-negative integer")
    return value


def _positive_int(value: object, label: str) -> int:
    result = _nonnegative_int(value, label)
    if result == 0:
        raise ValueError(f"{label} must be a positive integer")
    return result


def _immutable_array(value: object, *, dtype: np.dtype, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != dtype or array.shape != shape:
        raise ValueError(f"{label} has invalid dtype or shape")
    encoded = np.ascontiguousarray(array, dtype=dtype).tobytes()
    return np.frombuffer(encoded, dtype=dtype).reshape(shape)


@dataclass(frozen=True)
class DeliveredMessage:
    """A payload that was actually delivered strictly after send and before use."""

    sender_id: str
    recipient_id: str
    sent_step: int
    delivered_step: int
    ttl_steps: int
    payload: np.ndarray

    def __post_init__(self) -> None:
        if not isinstance(self.sender_id, str) or not self.sender_id:
            raise ValueError("message sender ID must be a non-empty string")
        if not isinstance(self.recipient_id, str) or not self.recipient_id:
            raise ValueError("message recipient ID must be a non-empty string")
        sent = _nonnegative_int(self.sent_step, "message sent step")
        delivered = _nonnegative_int(self.delivered_step, "message delivered step")
        _positive_int(self.ttl_steps, "message TTL")
        if sent >= delivered:
            raise ValueError("message delivery must occur strictly after send")
        values = np.asarray(self.payload)
        if values.dtype != np.float32 or values.ndim != 1 or not len(values) or not np.isfinite(values).all():
            raise ValueError("message payload must be a non-empty finite float32 vector")
        object.__setattr__(self, "payload", _immutable_array(
            values, dtype=np.dtype(np.float32), shape=values.shape, label="message payload"
        ))


@dataclass(frozen=True)
class ReceivedContext:
    values: np.ndarray
    valid_mask: np.ndarray
    age_steps: np.ndarray
    ttl_remaining_steps: np.ndarray
    sender_ids: tuple[str | None, ...]

    def __post_init__(self) -> None:
        values = np.asarray(self.values)
        if values.dtype != np.float32 or values.ndim != 2 or not values.shape[0] or not values.shape[1] or not np.isfinite(values).all():
            raise ValueError("received context values must be a non-empty finite float32 matrix")
        slots = values.shape[0]
        valid = _immutable_array(self.valid_mask, dtype=np.dtype(bool), shape=(slots,), label="received context valid mask")
        ages = _immutable_array(self.age_steps, dtype=np.dtype(np.int64), shape=(slots,), label="received context ages")
        remaining = _immutable_array(self.ttl_remaining_steps, dtype=np.dtype(np.int64), shape=(slots,), label="received context TTL")
        if np.any(ages < 0) or np.any(remaining < 0):
            raise ValueError("received context age and TTL must be non-negative")
        if not isinstance(self.sender_ids, tuple) or len(self.sender_ids) != slots:
            raise ValueError("received context sender IDs must match slots")
        for index, (is_valid, sender) in enumerate(zip(valid, self.sender_ids, strict=True)):
            if is_valid:
                if not isinstance(sender, str) or not sender:
                    raise ValueError("valid received context slots require a non-empty sender ID")
                if ages[index] < 1:
                    raise ValueError("valid received context slots require age at least one")
            elif sender is not None:
                raise ValueError("invalid received context slots require sender exactly None")
            elif np.any(values[index] != 0) or ages[index] != 0 or remaining[index] != 0:
                raise ValueError("invalid received context slots must be zeroed")
        object.__setattr__(self, "values", _immutable_array(
            values, dtype=np.dtype(np.float32), shape=values.shape, label="received context values"
        ))
        object.__setattr__(self, "valid_mask", valid)
        object.__setattr__(self, "age_steps", ages)
        object.__setattr__(self, "ttl_remaining_steps", remaining)


def build_received_context(
    messages: Sequence[DeliveredMessage],
    *,
    recipient_id: str,
    current_step: int,
    message_dim: int,
    max_slots: int,
) -> ReceivedContext:
    """Build a fixed-slot context from prior deliveries only, never source truth.

    Every supplied record must be addressed to ``recipient_id`` and delivered strictly
    before ``current_step``. Expired deliveries are represented by invalid slots rather
    than being refreshed from a later value.
    """

    if not isinstance(recipient_id, str) or not recipient_id:
        raise ValueError("context recipient ID must be a non-empty string")
    now = _nonnegative_int(current_step, "context current step")
    width = _positive_int(message_dim, "context message dimension")
    slots = _positive_int(max_slots, "context max slots")
    usable: list[DeliveredMessage] = []
    for message in messages:
        if not isinstance(message, DeliveredMessage):
            raise ValueError("context messages must be DeliveredMessage records")
        if message.recipient_id != recipient_id:
            raise ValueError("context cannot read another recipient's delivery")
        if message.delivered_step >= now:
            raise ValueError("context cannot use same-time or future delivery")
        if message.payload.dtype != np.float32 or not np.isfinite(message.payload).all():
            raise ValueError("context message payload must remain finite float32")
        if len(message.payload) != width:
            raise ValueError("context payload dimension differs from message dimension")
        if now - message.delivered_step <= message.ttl_steps:
            usable.append(message)
    usable.sort(key=lambda item: (-item.delivered_step, item.sender_id, item.sent_step))
    values = np.zeros((slots, width), dtype=np.float32)
    valid = np.zeros(slots, dtype=bool)
    ages = np.zeros(slots, dtype=np.int64)
    ttl_remaining = np.zeros(slots, dtype=np.int64)
    sender_ids: list[str | None] = [None] * slots
    for index, message in enumerate(usable[:slots]):
        age = now - message.delivered_step
        values[index] = message.payload
        valid[index] = True
        ages[index] = age
        ttl_remaining[index] = message.ttl_steps - age
        sender_ids[index] = message.sender_id
    return ReceivedContext(values, valid, ages, ttl_remaining, tuple(sender_ids))


__all__ = ["DeliveredMessage", "ReceivedContext", "build_received_context"]
