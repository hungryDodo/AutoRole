"""Fast host replay of the fixed continuous-role trajectory ABI."""

from __future__ import annotations

import ctypes
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .integer_reference import IntegerMessageSlot


_ROOT = Path(__file__).resolve().parents[3]
_FIRMWARE = _ROOT / "firmware" / "nrf52840"
_TRAJECTORY = _FIRMWARE / "generated" / "continuous_role_trajectory_v1"
_INPUT_SIZE = 75
_OUTPUT_SIZE = 47


def build_library(output: Path) -> Path:
    """Build the fixed-weight, host-only replay shared library at *output*."""

    compiler = shutil.which("g++")
    if compiler is None:
        raise RuntimeError("g++ is required to build the host trajectory replay")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        compiler,
        "-std=c++17",
        "-O3",
        "-DNDEBUG",
        "-fPIC",
        "-shared",
        "-DAUTOROLE_HOST_REPLAY=1",
        "-DAUTOROLE_SENSOR_DIM=1",
        "-DAUTOROLE_HIDDEN_DIM=16",
        "-DAUTOROLE_MESSAGE_DIM=8",
        "-DAUTOROLE_TASK_DIM=1",
        "-DAUTOROLE_META_DIM=4",
        "-DAUTOROLE_SENSOR_EMBED_DIM=16",
        "-DAUTOROLE_MSG_EMBED_DIM=16",
        "-DAUTOROLE_STATE_DEPTH=2",
        "-DAUTOROLE_ROLE_COUNT=5",
        "-DAUTOROLE_MAX_NEIGHBORS=6",
        f"-I{_FIRMWARE / 'include'}",
        f"-I{_TRAJECTORY}",
        str(_FIRMWARE / "src" / "dense_q7.cpp"),
        str(_FIRMWARE / "src" / "int8_nn.cpp"),
        str(_FIRMWARE / "src" / "mailbox.cpp"),
        str(_FIRMWARE / "src" / "roles.cpp"),
        str(_FIRMWARE / "src" / "trajectory_replay.cpp"),
        "-o",
        str(output),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)
    return output


class HostReplay:
    """Serial ctypes facade over the production C++ inference path."""

    def __init__(self, path: Path):
        library = ctypes.CDLL(str(Path(path).resolve(strict=True)))
        function = library.autorole_host_replay
        function.argtypes = (
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
        )
        function.restype = ctypes.c_int
        self._replay = function

    def replay(self, inputs: bytes) -> bytes:
        """Replay contiguous 75-byte input records into contiguous 47-byte outputs."""

        if type(inputs) is not bytes:
            raise TypeError("inputs must be bytes")
        if len(inputs) % _INPUT_SIZE:
            raise ValueError(f"input length must be a multiple of {_INPUT_SIZE}")
        if not inputs:
            return b""
        source = (ctypes.c_uint8 * len(inputs)).from_buffer_copy(inputs)
        result = (ctypes.c_uint8 * (len(inputs) // _INPUT_SIZE * _OUTPUT_SIZE))()
        if self._replay(source, len(inputs), result) != 0:
            raise RuntimeError("host replay rejected the input stream")
        return bytes(result)


def _slot_stream(record: memoryview, model) -> list[IntegerMessageSlot]:
    offset = 7 + model.sensor_dim * 2
    slots: list[IntegerMessageSlot] = []
    for _ in range(model.max_neighbors):
        valid = bool(record[offset])
        # The stream carries a uint16 age, while the deployed mailbox retains
        # its low uint8 bits before encoding it into the graph.
        age = int(record[offset + 1])
        payload = np.frombuffer(record[offset + 3 : offset + 3 + model.message_dim],
                                dtype=np.int8).copy()
        if valid:
            slots.append(IntegerMessageSlot(payload, valid=True, age=age))
        offset += 3 + model.message_dim
    slots.extend(IntegerMessageSlot(np.zeros(model.message_dim, dtype=np.int8))
                 for _ in range(model.max_neighbors - len(slots)))
    return slots


def reference_replay(inputs: bytes, model) -> bytes:
    """Replay the same stream through ``IntegerAutoRoleReference`` for comparison."""

    if type(inputs) is not bytes:
        raise TypeError("inputs must be bytes")
    if len(inputs) % _INPUT_SIZE:
        raise ValueError(f"input length must be a multiple of {_INPUT_SIZE}")
    state = model.initial_state()
    previous = None
    output = bytearray()
    view = memoryview(inputs)
    for offset in range(0, len(inputs), _INPUT_SIZE):
        record = view[offset : offset + _INPUT_SIZE]
        reset = bool(record[6])
        if reset:
            state = model.initial_state()
            previous = None
        sensor = np.frombuffer(record[7 : 7 + model.sensor_dim], dtype=np.int8)
        mask_offset = 7 + model.sensor_dim
        mask = np.frombuffer(record[mask_offset : mask_offset + model.sensor_dim],
                             dtype=np.uint8)
        slots = _slot_stream(record, model)
        state = model.step(state, sensor, mask, slots)
        output.extend(state.hidden.astype(np.int8).tobytes())
        output.extend(state.role_latent.astype(np.int8).tobytes())
        output.extend(state.action.gates.astype(np.uint8).tobytes())
        output.extend(state.outgoing.astype(np.int8).tobytes())
        output.extend(state.task_logits.astype(np.int8).tobytes())
        output.extend((state.role, state.message_head_credit_q8,
                       state.task_head_credit_q8, int(state.message_head_active),
                       int(state.task_head_active)))
        switch_l1 = 0 if previous is None else int(
            np.abs(state.action.gates.astype(np.int16) - previous.astype(np.int16)).sum()
        )
        output.extend(switch_l1.to_bytes(2, "little"))
        output.extend((sum(slot.valid for slot in slots), 1, int(reset),
                       int(state.message_head_active), int(state.task_head_active)))
        previous = state.action.gates.copy()
    return bytes(output)


def fixture_io() -> tuple[bytes, bytes]:
    """Return input/output projections from the tracked 256-record fixture."""

    binary = (_TRAJECTORY / "node0_trajectory.bin").read_bytes()
    record_size = _INPUT_SIZE + _OUTPUT_SIZE
    if len(binary) % record_size:
        raise ValueError("trajectory fixture has an invalid record size")
    return (
        b"".join(binary[offset : offset + _INPUT_SIZE]
                 for offset in range(0, len(binary), record_size)),
        b"".join(binary[offset + _INPUT_SIZE : offset + record_size]
                 for offset in range(0, len(binary), record_size)),
    )


__all__ = ["HostReplay", "build_library", "fixture_io", "reference_replay"]
