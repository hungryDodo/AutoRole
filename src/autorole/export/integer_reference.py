from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np


_MACRO_RE = re.compile(r"^#define\s+(AUTOROLE_[A-Z0-9_]+)\s+(-?\d+)\s*$", re.MULTILINE)
_ARRAY_RE = re.compile(
    r"static const int8_t\s+(autorole_[a-zA-Z0-9_]+)\[\d+\]\s*=\s*\{([^}]*)\};",
    re.MULTILINE,
)


def _clamp_s8(value: int) -> int:
    return max(-128, min(127, int(value)))


def _round_shift_q7(value: int) -> int:
    value = int(value)
    if value >= 0:
        return (value + 64) >> 7
    return -((-value + 64) >> 7)


def _trunc_div(numerator: int, denominator: int) -> int:
    """C/C++ signed integer division (truncate toward zero)."""

    if denominator <= 0:
        raise ValueError("denominator must be positive")
    sign = -1 if numerator < 0 else 1
    return sign * (abs(int(numerator)) // int(denominator))


@dataclass
class IntegerMessageSlot:
    payload: np.ndarray
    valid: bool = False
    age: int = 0


@dataclass(frozen=True)
class IntegerRoleAction:
    gates: np.ndarray


@dataclass
class IntegerState:
    hidden: np.ndarray
    role_latent: np.ndarray
    outgoing: np.ndarray
    task_logits: np.ndarray
    action: IntegerRoleAction
    role: int = 1


class IntegerAutoRoleReference:
    """Bit-exact Python reference for firmware contract ``legacy_q7_v1``.

    This deliberately models the deployed integer graph, not the floating PyTorch graph.
    It is the acceptance oracle for export/C++ parity and quantized evaluation.
    """

    def __init__(self, macros: dict[str, int], arrays: dict[str, np.ndarray]):
        self.macros = macros
        self.arrays = arrays
        legacy_contract = macros.get("AUTOROLE_QUANT_CONTRACT_Q7_V1", 0) == 1
        continuous_contract = (
            macros.get("AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2", 0) == 1
        )
        if legacy_contract == continuous_contract:
            raise ValueError("header must declare exactly one supported Q7 contract")
        if macros.get("AUTOROLE_Q7_FRACTION_BITS") != 7:
            raise ValueError("Q7 contracts require seven fractional bits")
        self.continuous_role_message = continuous_contract
        if self.continuous_role_message != (
            macros.get("AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7", 0) == 1
        ):
            raise ValueError("role-message macro disagrees with the Q7 contract")

        self.sensor_dim = macros["AUTOROLE_SENSOR_DIM"]
        self.hidden_dim = macros["AUTOROLE_HIDDEN_DIM"]
        self.message_dim = macros["AUTOROLE_MESSAGE_DIM"]
        self.task_dim = macros["AUTOROLE_TASK_DIM"]
        self.meta_dim = macros["AUTOROLE_META_DIM"]
        self.sensor_embed_dim = macros["AUTOROLE_SENSOR_EMBED_DIM"]
        self.msg_embed_dim = macros["AUTOROLE_MSG_EMBED_DIM"]
        self.state_depth = macros.get("AUTOROLE_STATE_DEPTH", 2)
        if self.state_depth < 2 or self.state_depth > 4:
            raise ValueError("integer reference supports AUTOROLE_STATE_DEPTH 2..4")
        self.role_count = macros["AUTOROLE_ROLE_COUNT"]
        self.max_neighbors = int(macros.get("AUTOROLE_MAX_NEIGHBORS", 6))

    @classmethod
    def from_header(cls, path: str | Path, max_neighbors: int = 6) -> "IntegerAutoRoleReference":
        text = Path(path).read_text(encoding="utf-8")
        macros = {name: int(value) for name, value in _MACRO_RE.findall(text)}
        macros.setdefault("AUTOROLE_MAX_NEIGHBORS", int(max_neighbors))
        arrays = {
            name: np.fromstring(values, dtype=np.int16, sep=",").astype(np.int8)
            for name, values in _ARRAY_RE.findall(text)
        }
        return cls(macros, arrays)

    def initial_state(self) -> IntegerState:
        return IntegerState(
            hidden=np.zeros(self.hidden_dim, dtype=np.int8),
            role_latent=np.zeros(self.role_count, dtype=np.int8),
            outgoing=np.zeros(self.message_dim, dtype=np.int8),
            task_logits=np.zeros(self.task_dim, dtype=np.int8),
            action=IntegerRoleAction(np.full(5, 128, dtype=np.uint8)),
            role=1,
        )

    def empty_slots(self) -> list[IntegerMessageSlot]:
        return [
            IntegerMessageSlot(np.zeros(self.message_dim, dtype=np.int8))
            for _ in range(self.max_neighbors)
        ]

    def _dense(self, x: np.ndarray, layer: str, output_dim: int, relu: bool) -> np.ndarray:
        x = np.asarray(x, dtype=np.int8).reshape(-1)
        weight = self.arrays[f"autorole_{layer}_weight"].reshape(output_dim, x.size)
        bias = self.arrays[f"autorole_{layer}_bias"].reshape(output_dim)
        output = np.empty(output_dim, dtype=np.int8)
        for out_idx in range(output_dim):
            acc = int(bias[out_idx]) * 128
            for in_idx in range(x.size):
                acc += int(x[in_idx]) * int(weight[out_idx, in_idx])
            value = _round_shift_q7(acc)
            if relu and value < 0:
                value = 0
            output[out_idx] = _clamp_s8(value)
        return output

    def _encode_sensor(self, sensor: np.ndarray, mask: np.ndarray) -> np.ndarray:
        sensor = np.asarray(sensor, dtype=np.int8)
        mask = np.asarray(mask, dtype=np.uint8)
        x = np.zeros(self.sensor_dim * 2, dtype=np.int8)
        x[: self.sensor_dim] = np.where(mask != 0, sensor, 0)
        x[self.sensor_dim :] = np.where(mask != 0, 127, 0)
        hidden = self._dense(x, "sensor_encoder_0", self.sensor_embed_dim, relu=True)
        return self._dense(hidden, "sensor_encoder_2", self.sensor_embed_dim, relu=True)

    def _encode_slot(self, slot: IntegerMessageSlot, slot_index: int) -> np.ndarray:
        x = np.zeros(self.message_dim + self.meta_dim, dtype=np.int8)
        x[: self.message_dim] = np.asarray(slot.payload, dtype=np.int8)
        x[self.message_dim] = 127 if slot.valid else 0
        x[self.message_dim + 1] = _clamp_s8(int(slot.age) * 8)
        x[self.message_dim + 2] = 127
        x[self.message_dim + 3] = _clamp_s8(((slot_index + 1) * 127) // self.max_neighbors)
        hidden = self._dense(x, "message_encoder_0", self.msg_embed_dim, relu=True)
        return self._dense(hidden, "message_encoder_2", self.msg_embed_dim, relu=True)

    def _aggregate(self, slots: Iterable[IntegerMessageSlot]) -> np.ndarray:
        slots = list(slots)
        if len(slots) != self.max_neighbors:
            raise ValueError(f"expected {self.max_neighbors} mailbox slots, got {len(slots)}")
        total = np.zeros(self.msg_embed_dim, dtype=np.int32)
        maximum = np.full(self.msg_embed_dim, -128, dtype=np.int16)
        degree = 0
        for slot_index, slot in enumerate(slots):
            if not slot.valid:
                continue
            encoded = self._encode_slot(slot, slot_index)
            degree += 1
            total += encoded.astype(np.int32)
            maximum = np.maximum(maximum, encoded.astype(np.int16))

        aggregate = np.zeros(self.msg_embed_dim * 2 + 2, dtype=np.int8)
        if degree:
            aggregate[: self.msg_embed_dim] = np.array(
                [_clamp_s8(_trunc_div(int(value), degree)) for value in total], dtype=np.int8
            )
            aggregate[self.msg_embed_dim : self.msg_embed_dim * 2] = maximum.astype(np.int8)
        degree_q7 = _clamp_s8((degree * 127) // self.max_neighbors)
        aggregate[-2] = degree_q7
        aggregate[-1] = _clamp_s8(127 - degree_q7)
        return aggregate

    def step(
        self,
        state: IntegerState,
        sensor: np.ndarray,
        mask: np.ndarray,
        slots: Iterable[IntegerMessageSlot],
    ) -> IntegerState:
        sensor_encoded = self._encode_sensor(sensor, mask)
        mailbox_aggregate = self._aggregate(slots)
        state_input = np.concatenate([state.hidden, sensor_encoded, mailbox_aggregate])
        state_hidden = self._dense(
            state_input, "state_update_0", self.hidden_dim * 2, relu=True
        )
        for layer in range(1, self.state_depth - 1):
            state_hidden = self._dense(
                state_hidden,
                f"state_update_{layer * 2}",
                self.hidden_dim * 2,
                relu=True,
            )
        delta = self._dense(
            state_hidden,
            f"state_update_{(self.state_depth - 1) * 2}",
            self.hidden_dim,
            relu=False,
        )
        hidden = np.array(
            [_clamp_s8(int(old) + int(change)) for old, change in zip(state.hidden, delta)],
            dtype=np.int8,
        )
        role_logits = self._dense(hidden, "role_head", self.role_count, relu=False)
        action = IntegerRoleAction(
            np.array(
                [int(role_logits[index % self.role_count]) + 128 for index in range(5)],
                dtype=np.uint8,
            )
        )
        role = int(np.argmax(role_logits))
        role_condition = role_logits
        if not self.continuous_role_message:
            role_condition = np.zeros(self.role_count, dtype=np.int8)
            role_condition[role] = 127
        outgoing = self._dense(
            np.concatenate([hidden, role_condition]), "msg_head", self.message_dim, relu=False
        )
        task_logits = self._dense(hidden, "task_head", self.task_dim, relu=False)
        return IntegerState(
            hidden=hidden,
            role_latent=role_logits,
            outgoing=outgoing,
            task_logits=task_logits,
            action=action,
            role=role,
        )


__all__ = [
    "IntegerAutoRoleReference",
    "IntegerMessageSlot",
    "IntegerRoleAction",
    "IntegerState",
]
