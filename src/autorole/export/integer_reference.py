from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import numpy as np


_MACRO_RE = re.compile(r"^#define\s+(AUTOROLE_[A-Z0-9_]+)\s+(-?\d+)\s*$", re.MULTILINE)
_STRING_MACRO_RE = re.compile(
    r'^#define\s+(AUTOROLE_[A-Z0-9_]+)\s+"([^"]*)"\s*$', re.MULTILINE
)
_ARRAY_RE = re.compile(
    r"static const int8_t\s+(autorole_[a-zA-Z0-9_]+)\[\d+\]\s*=\s*\{([^}]*)\};",
    re.MULTILINE,
)
_U8_ARRAY_RE = re.compile(
    r"static const uint8_t\s+(autorole_[a-zA-Z0-9_]+)\[\d+\]\s*=\s*\{([^}]*)\};",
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
    message_head_credit_q8: int
    task_head_credit_q8: int
    message_head_active: bool
    task_head_active: bool
    role: int = 1


class IntegerAutoRoleReference:
    """Bit-exact Python reference for the legacy and continuous Q7 contracts.

    This deliberately models the deployed integer graph, not the floating PyTorch graph.
    It is the acceptance oracle for export/C++ parity and quantized evaluation.
    """

    def __init__(
        self,
        macros: dict[str, int],
        arrays: dict[str, np.ndarray],
        uint8_arrays: dict[str, np.ndarray] | None = None,
        string_macros: dict[str, str] | None = None,
    ):
        self.macros = macros
        self.arrays = arrays
        self.uint8_arrays = {} if uint8_arrays is None else uint8_arrays
        self.string_macros = {} if string_macros is None else string_macros
        self.export_has_trained_checkpoint = (
            macros.get("AUTOROLE_EXPORT_HAS_TRAINED_CHECKPOINT", 0) == 1
        )
        self.export_qat_q7 = macros.get("AUTOROLE_EXPORT_QAT_Q7", 0) == 1
        self.export_checkpoint_sha256 = self.string_macros.get(
            "AUTOROLE_EXPORT_CHECKPOINT_SHA256"
        )
        self.export_data_fingerprint = self.string_macros.get(
            "AUTOROLE_EXPORT_DATA_FINGERPRINT"
        )
        self.export_checkpoint_stage = self.string_macros.get(
            "AUTOROLE_EXPORT_CHECKPOINT_STAGE"
        )
        legacy_contract = macros.get("AUTOROLE_QUANT_CONTRACT_Q7_V1", 0) == 1
        continuous_contract = (
            macros.get("AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_V2", 0) == 1
        )
        scaled_task_contract = (
            macros.get("AUTOROLE_QUANT_CONTRACT_CONTINUOUS_Q7_TASK_SCALE_V3", 0)
            == 1
        )
        if sum((legacy_contract, continuous_contract, scaled_task_contract)) != 1:
            raise ValueError("header must declare exactly one supported Q7 contract")
        if macros.get("AUTOROLE_Q7_FRACTION_BITS") != 7:
            raise ValueError("Q7 contracts require seven fractional bits")
        self.continuous_role_message = continuous_contract or scaled_task_contract
        if self.continuous_role_message != (
            macros.get("AUTOROLE_ROLE_MESSAGE_CONTINUOUS_Q7", 0) == 1
        ):
            raise ValueError("role-message macro disagrees with the Q7 contract")
        role_action_continuous = (
            macros.get("AUTOROLE_ROLE_ACTION_CONTRACT_CONTINUOUS_Q7_V1", 0) == 1
        )
        role_action_legacy = (
            macros.get("AUTOROLE_ROLE_ACTION_CONTRACT_LEGACY_Q8_V1", 0) == 1
        )
        if role_action_continuous == role_action_legacy:
            raise ValueError("header must declare exactly one role action contract")
        if role_action_continuous != self.continuous_role_message:
            raise ValueError("role action macro disagrees with the Q7 contract")
        self.conditional_head_execution = (
            macros.get("AUTOROLE_CONDITIONAL_HEAD_EXECUTION", 0) == 1
        )
        if self.conditional_head_execution != (
            macros.get(
                "AUTOROLE_CONDITIONAL_HEAD_EXECUTION_MODE_SCHEDULED_DUTY_CYCLE", 0
            )
            == 1
        ):
            raise ValueError("conditional execution enable and mode macros disagree")
        self.head_credit_denominator_q8 = int(
            macros.get("AUTOROLE_HEAD_CREDIT_DENOMINATOR_Q8", 255)
        )
        if self.head_credit_denominator_q8 != 255:
            raise ValueError("conditional head credit denominator must be 255")
        if self.conditional_head_execution and not self.continuous_role_message:
            raise ValueError("conditional head execution requires continuous role mode")
        self.task_output_scale_log2 = int(
            macros.get("AUTOROLE_TASK_OUTPUT_SCALE_LOG2", 0)
        )
        if (
            not 0 <= self.task_output_scale_log2 <= 7
            or scaled_task_contract != (self.task_output_scale_log2 > 0)
        ):
            raise ValueError("task-output scale disagrees with the Q7 contract")
        self.task_output_scale = float(1 << self.task_output_scale_log2)
        self.quantization_contract = (
            "continuous_q7_task_scale_v3"
            if scaled_task_contract
            else "continuous_q7_v2"
            if continuous_contract
            else "legacy_q7_v1"
        )
        if self.conditional_head_execution and (
            macros.get("AUTOROLE_MESSAGE_HEAD_OFF_RETAIN_PREVIOUS", 0) != 1
            or macros.get("AUTOROLE_TASK_HEAD_OFF_RETAIN_PREVIOUS", 0) != 1
        ):
            raise ValueError("integer reference requires retained outputs for skipped heads")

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
        self.hard_dual_expert_message = (
            macros.get("AUTOROLE_MESSAGE_HEAD_HARD_DUAL_EXPERT_V1", 0) == 1
        )
        self.role_gated_residual_message = (
            macros.get("AUTOROLE_MESSAGE_HEAD_ROLE_GATED_RESIDUAL_V1", 0) == 1
        )
        if self.hard_dual_expert_message and self.role_gated_residual_message:
            raise ValueError("message-head architecture macros are mutually exclusive")
        if (
            self.hard_dual_expert_message or self.role_gated_residual_message
        ) and not self.continuous_role_message:
            raise ValueError("role-routed message heads require continuous roles")
        self.max_neighbors = int(macros.get("AUTOROLE_MAX_NEIGHBORS", 6))
        if not self.continuous_role_message:
            table = self.uint8_arrays.get("autorole_legacy_action_table_q8")
            if table is None or table.size != self.role_count * 5:
                raise ValueError("legacy Q7 contract requires a role action table")
            self.legacy_action_table = table.reshape(self.role_count, 5)
        else:
            self.legacy_action_table = None
        self.reset_head_execution_counters()
        self._numeric_profile_enabled = False
        self._numeric_layers: dict[str, dict[str, int]] = {}

    @classmethod
    def from_header(cls, path: str | Path, max_neighbors: int = 6) -> "IntegerAutoRoleReference":
        text = Path(path).read_text(encoding="utf-8")
        macros = {name: int(value) for name, value in _MACRO_RE.findall(text)}
        macros.setdefault("AUTOROLE_MAX_NEIGHBORS", int(max_neighbors))
        arrays = {
            name: np.fromstring(values, dtype=np.int16, sep=",").astype(np.int8)
            for name, values in _ARRAY_RE.findall(text)
        }
        uint8_arrays = {
            name: np.fromstring(values, dtype=np.int16, sep=",").astype(np.uint8)
            for name, values in _U8_ARRAY_RE.findall(text)
        }
        string_macros = dict(_STRING_MACRO_RE.findall(text))
        return cls(macros, arrays, uint8_arrays, string_macros)

    def initial_state(self) -> IntegerState:
        return IntegerState(
            hidden=np.zeros(self.hidden_dim, dtype=np.int8),
            role_latent=np.zeros(self.role_count, dtype=np.int8),
            outgoing=np.zeros(self.message_dim, dtype=np.int8),
            task_logits=np.zeros(self.task_dim, dtype=np.int8),
            action=IntegerRoleAction(
                np.full(5, 128, dtype=np.uint8)
                if self.continuous_role_message
                else self.legacy_action_table[1].copy()
            ),
            message_head_credit_q8=0,
            task_head_credit_q8=0,
            message_head_active=not self.conditional_head_execution,
            task_head_active=not self.conditional_head_execution,
            role=1,
        )

    def _duty_step(self, credit: int, gate_q8: int) -> tuple[int, bool]:
        total = int(credit) + int(gate_q8)
        active = total >= self.head_credit_denominator_q8
        return total - (self.head_credit_denominator_q8 if active else 0), active

    def empty_slots(self) -> list[IntegerMessageSlot]:
        return [
            IntegerMessageSlot(np.zeros(self.message_dim, dtype=np.int8))
            for _ in range(self.max_neighbors)
        ]

    def reset_head_execution_counters(self) -> None:
        self._head_execution_counters = {
            "message_head_calls": 0,
            "task_head_calls": 0,
            "message_head_skips": 0,
            "task_head_skips": 0,
        }

    def head_execution_counters(self) -> dict[str, int]:
        return dict(self._head_execution_counters)

    def reset_numeric_profile(self, *, enabled: bool = True) -> None:
        """Start a fresh, optional Q7 boundary-occupancy profile."""

        self._numeric_profile_enabled = bool(enabled)
        self._numeric_layers = {}

    @staticmethod
    def _boundary_count(values: np.ndarray) -> int:
        array = np.asarray(values, dtype=np.int8)
        return int(np.count_nonzero((array == -128) | (array == 127)))

    def _record_numeric_layer(
        self, layer: str, inputs: np.ndarray, outputs: np.ndarray
    ) -> None:
        if not self._numeric_profile_enabled:
            return
        row = self._numeric_layers.setdefault(
            layer,
            {
                "calls": 0,
                "input_elements": 0,
                "input_q7_boundary": 0,
                "output_elements": 0,
                "output_q7_boundary": 0,
                "output_min_q7": 127,
                "output_max_q7": -128,
            },
        )
        row["calls"] += 1
        row["input_elements"] += int(inputs.size)
        row["input_q7_boundary"] += self._boundary_count(inputs)
        row["output_elements"] += int(outputs.size)
        row["output_q7_boundary"] += self._boundary_count(outputs)
        if outputs.size:
            row["output_min_q7"] = min(
                row["output_min_q7"], int(np.min(outputs))
            )
            row["output_max_q7"] = max(
                row["output_max_q7"], int(np.max(outputs))
            )

    def numeric_profile(self) -> dict:
        """Return JSON-safe dynamic activation and static parameter boundary counts."""

        layers = {}
        for name, values in sorted(self._numeric_layers.items()):
            row = dict(values)
            row["input_q7_boundary_fraction"] = (
                row["input_q7_boundary"] / row["input_elements"]
                if row["input_elements"]
                else 0.0
            )
            row["output_q7_boundary_fraction"] = (
                row["output_q7_boundary"] / row["output_elements"]
                if row["output_elements"]
                else 0.0
            )
            layers[name] = row
        parameters = {}
        for name, values in sorted(self.arrays.items()):
            if not (name.endswith("_weight") or name.endswith("_bias")):
                continue
            parameters[name] = {
                "elements": int(values.size),
                "q7_boundary": self._boundary_count(values),
                "q7_boundary_fraction": (
                    self._boundary_count(values) / int(values.size)
                    if values.size
                    else 0.0
                ),
                "min_q7": int(np.min(values)) if values.size else 0,
                "max_q7": int(np.max(values)) if values.size else 0,
            }
        return {
            "boundary_definition": "int8_equals_negative_128_or_positive_127",
            "boundary_is_clipping_risk_not_proof_of_prequantization_clipping": True,
            "layers": layers,
            "parameters": parameters,
        }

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
        self._record_numeric_layer(layer, x, output)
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
        role = int(np.argmax(role_logits))
        if self.continuous_role_message:
            action_gates = np.array(
                [int(role_logits[index % self.role_count]) + 128 for index in range(5)],
                dtype=np.uint8,
            )
        else:
            action_gates = self.legacy_action_table[role].copy()
        action = IntegerRoleAction(action_gates)
        role_condition = role_logits
        if not self.continuous_role_message:
            role_condition = np.zeros(self.role_count, dtype=np.int8)
            role_condition[role] = 127
        message_credit = state.message_head_credit_q8
        task_credit = state.task_head_credit_q8
        if self.conditional_head_execution:
            message_credit, message_active = self._duty_step(
                message_credit, int(action.gates[3])
            )
            task_credit, task_active = self._duty_step(
                task_credit, int(action.gates[4])
            )
        else:
            message_active = task_active = True
        if message_active:
            if self.hard_dual_expert_message:
                route_logits = self._dense(
                    role_logits, "msg_head_router", 2, relu=False
                )
                expert = (
                    "msg_head_expert0"
                    if int(route_logits[0]) >= int(route_logits[1])
                    else "msg_head_expert1"
                )
                outgoing = self._dense(hidden, expert, self.message_dim, relu=False)
            elif self.role_gated_residual_message:
                base = self._dense(
                    hidden, "msg_head_base", self.message_dim, relu=False
                )
                residual = self._dense(
                    hidden, "msg_head_residual", self.message_dim, relu=False
                )
                gate_q8 = int(action.gates[3])
                outgoing = np.array(
                    [
                        _clamp_s8(
                            int(base_value)
                            + (
                                (abs(int(residual_value)) * gate_q8 + 127) // 255
                            )
                            * (-1 if int(residual_value) < 0 else 1)
                        )
                        for base_value, residual_value in zip(base, residual)
                    ],
                    dtype=np.int8,
                )
            else:
                outgoing = self._dense(
                    np.concatenate([hidden, role_condition]),
                    "msg_head",
                    self.message_dim,
                    relu=False,
                )
            self._head_execution_counters["message_head_calls"] += 1
        else:
            outgoing = state.outgoing.copy()
            self._head_execution_counters["message_head_skips"] += 1
        if task_active:
            task_logits = self._dense(hidden, "task_head", self.task_dim, relu=False)
            self._head_execution_counters["task_head_calls"] += 1
        else:
            task_logits = state.task_logits.copy()
            self._head_execution_counters["task_head_skips"] += 1
        return IntegerState(
            hidden=hidden,
            role_latent=role_logits,
            outgoing=outgoing,
            task_logits=task_logits,
            action=action,
            message_head_credit_q8=message_credit,
            task_head_credit_q8=task_credit,
            message_head_active=message_active,
            task_head_active=task_active,
            role=role,
        )


__all__ = [
    "IntegerAutoRoleReference",
    "IntegerMessageSlot",
    "IntegerRoleAction",
    "IntegerState",
]
