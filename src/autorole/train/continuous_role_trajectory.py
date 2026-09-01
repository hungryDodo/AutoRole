"""Binary artifacts for deterministic continuous-role firmware replay."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import struct
from typing import Mapping, Sequence
import zlib


SCHEMA = "autorole.continuous-role-integer-trajectory.v1"


def _bytes(values, *, signed: bool) -> bytes:
    integers = [int(value) for value in values]
    lower, upper = (-128, 127) if signed else (0, 255)
    if any(value < lower or value > upper for value in integers):
        raise ValueError("trajectory byte value is outside its integer range")
    code = "b" if signed else "B"
    return struct.pack(f"<{len(integers)}{code}", *integers)


def _dimensions(records: Sequence[Mapping[str, object]]) -> dict[str, int]:
    if not records:
        raise ValueError("continuous-role trajectory has no records")
    first = records[0]
    slots = first["mailbox_slots"]
    if not isinstance(slots, Sequence):
        raise ValueError("trajectory mailbox slots are invalid")
    return {
        "sensor_dim": len(first["sensor_q7"]),
        "max_neighbors": len(slots),
        "message_dim": len(first["outgoing_q7"]),
        "hidden_dim": len(first["hidden_q7"]),
        "role_latent_dim": len(first["role_latent_q7"]),
        "role_action_dim": len(first["action_q8"]),
        "task_dim": len(first["task_q7"]),
    }


def _encode_input(record: Mapping[str, object], dims: Mapping[str, int]) -> bytes:
    sensor = record["sensor_q7"]
    mask = record["sensor_mask"]
    slots = record["mailbox_slots"]
    if len(sensor) != dims["sensor_dim"] or len(mask) != dims["sensor_dim"]:
        raise ValueError("trajectory sensor dimensions changed between records")
    if len(slots) != dims["max_neighbors"]:
        raise ValueError("trajectory mailbox dimensions changed between records")
    encoded = bytearray(
        struct.pack(
            "<HIB",
            int(record["step"]),
            int(record["source_index"]),
            int(bool(record["state_reset_event"])),
        )
    )
    encoded.extend(_bytes(sensor, signed=True))
    encoded.extend(_bytes(mask, signed=False))
    for slot in slots:
        payload = slot["payload_q7"]
        if len(payload) != dims["message_dim"]:
            raise ValueError("trajectory mailbox payload dimension changed")
        encoded.extend(
            struct.pack("<BH", int(bool(slot["valid"])), int(slot["age"]))
        )
        encoded.extend(_bytes(payload, signed=True))
    return bytes(encoded)


def _encode_output(record: Mapping[str, object], dims: Mapping[str, int]) -> bytes:
    vectors = (
        ("hidden_q7", dims["hidden_dim"], True),
        ("role_latent_q7", dims["role_latent_dim"], True),
        ("action_q8", dims["role_action_dim"], False),
        ("outgoing_q7", dims["message_dim"], True),
        ("task_q7", dims["task_dim"], True),
    )
    encoded = bytearray()
    for name, expected, signed in vectors:
        values = record[name]
        if len(values) != expected:
            raise ValueError(f"trajectory {name} dimension changed between records")
        encoded.extend(_bytes(values, signed=signed))
    encoded.extend(
        struct.pack(
            "<BBBBBHB",
            int(record["legacy_argmax_role"]),
            int(record["message_head_credit_q8"]),
            int(record["task_head_credit_q8"]),
            int(bool(record["message_head_active"])),
            int(bool(record["task_head_active"])),
            int(record["role_switch_l1_q8"]),
            int(record["mailbox_valid_count"]),
        )
    )
    encoded.extend(
        struct.pack(
            "<BBBB",
            int(bool(record["role_update_event"])),
            int(bool(record["state_reset_event"])),
            int(bool(record["message_head_execute_event"])),
            int(bool(record["task_head_execute_event"])),
        )
    )
    return bytes(encoded)


def encode_integer_role_trajectory(
    records: Sequence[Mapping[str, object]],
) -> tuple[bytes, bytes, bytes, dict[str, int]]:
    """Encode interleaved records and their input/output projections."""

    dims = _dimensions(records)
    inputs = bytearray()
    outputs = bytearray()
    combined = bytearray()
    input_size = output_size = None
    for record in records:
        input_row = _encode_input(record, dims)
        output_row = _encode_output(record, dims)
        if input_size is None:
            input_size, output_size = len(input_row), len(output_row)
        if len(input_row) != input_size or len(output_row) != output_size:
            raise ValueError("trajectory record size is not fixed")
        inputs.extend(input_row)
        outputs.extend(output_row)
        combined.extend(input_row)
        combined.extend(output_row)
    layout = {
        **dims,
        "input_record_size": int(input_size),
        "output_record_size": int(output_size),
        "record_size": int(input_size + output_size),
    }
    return bytes(combined), bytes(inputs), bytes(outputs), layout


def write_integer_role_trajectory(
    manifest_path: str | Path,
    records: Sequence[Mapping[str, object]],
    identity: Mapping[str, object],
) -> dict:
    """Write a fixed binary stream and a fail-closed identity manifest."""

    path = Path(manifest_path)
    binary, inputs, outputs, layout = encode_integer_role_trajectory(records)
    if (
        layout["role_latent_dim"] != 5
        or layout["role_action_dim"] != 5
        or not str(identity["quantization_contract"]).startswith("continuous_q7")
    ):
        raise ValueError("trajectory artifact requires the continuous 5D Q7 contract")
    binary_path = path.with_suffix(".bin")
    source_reset = b"".join(
        struct.pack(
            "<IB", int(record["source_index"]), int(bool(record["state_reset_event"]))
        )
        for record in records
    )
    action_vectors = [tuple(int(value) for value in row["action_q8"]) for row in records]
    latent_vectors = [
        tuple(int(value) for value in row["role_latent_q7"]) for row in records
    ]
    manifest = {
        "schema": SCHEMA,
        "encoding": "fixed-record-interleaved-input-output",
        "endianness": "little",
        "steps": len(records),
        "node_index": int(identity["node_index"]),
        "split": str(identity["split"]),
        "held_out_test_consulted": bool(identity["held_out_test_consulted"]),
        "quantization_contract": str(identity["quantization_contract"]),
        "task_output_scale_log2": int(identity["task_output_scale_log2"]),
        "continuous_role": True,
        "layout": layout,
        "mask": dict(identity["mask"]),
        "topology": dict(identity["topology"]),
        "provenance": dict(identity["provenance"]),
        "trajectory_summary": {
            "source_index_first": int(records[0]["source_index"]),
            "source_index_last": int(records[-1]["source_index"]),
            "state_reset_count": sum(
                bool(record["state_reset_event"]) for record in records
            ),
            "unique_role_latent_vectors": len(set(latent_vectors)),
            "unique_action_vectors": len(set(action_vectors)),
            "action_change_transitions": sum(
                current != previous
                for previous, current in zip(action_vectors, action_vectors[1:])
            ),
        },
        "binary_file": binary_path.name,
        "binary_sha256": hashlib.sha256(binary).hexdigest(),
        "input_stream_sha256": hashlib.sha256(inputs).hexdigest(),
        "expected_output_stream_sha256": hashlib.sha256(outputs).hexdigest(),
        "expected_output_crc32_ieee": f"{zlib.crc32(outputs) & 0xFFFFFFFF:08x}",
        "source_index_reset_sha256": hashlib.sha256(source_reset).hexdigest(),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    binary_path.write_bytes(binary)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def validate_integer_role_trajectory(manifest_path: str | Path) -> dict:
    """Validate an artifact before it is admitted to firmware or measurement."""

    path = Path(manifest_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != SCHEMA or manifest.get("endianness") != "little":
        raise ValueError("unsupported continuous-role trajectory manifest")
    binary = (path.parent / str(manifest["binary_file"])).read_bytes()
    if hashlib.sha256(binary).hexdigest() != manifest.get("binary_sha256"):
        raise ValueError("continuous-role trajectory binary SHA-256 mismatch")
    layout = manifest["layout"]
    record_size = int(layout["record_size"])
    input_size = int(layout["input_record_size"])
    output_size = int(layout["output_record_size"])
    if record_size != input_size + output_size or len(binary) != record_size * int(
        manifest["steps"]
    ):
        raise ValueError("continuous-role trajectory binary size mismatch")
    inputs = b"".join(
        binary[offset : offset + input_size]
        for offset in range(0, len(binary), record_size)
    )
    outputs = b"".join(
        binary[offset + input_size : offset + record_size]
        for offset in range(0, len(binary), record_size)
    )
    source_reset = b"".join(
        struct.pack(
            "<IB",
            struct.unpack_from("<I", binary, offset + 2)[0],
            binary[offset + 6],
        )
        for offset in range(0, len(binary), record_size)
    )
    checks = {
        "input_stream_sha256": hashlib.sha256(inputs).hexdigest(),
        "expected_output_stream_sha256": hashlib.sha256(outputs).hexdigest(),
        "expected_output_crc32_ieee": f"{zlib.crc32(outputs) & 0xFFFFFFFF:08x}",
        "source_index_reset_sha256": hashlib.sha256(source_reset).hexdigest(),
    }
    if any(manifest.get(name) != value for name, value in checks.items()):
        raise ValueError("continuous-role trajectory stream digest mismatch")
    return manifest


def render_trajectory_header(manifest_path: str | Path) -> str:
    """Render a validated binary artifact as a Flash-resident C++ array."""

    manifest = validate_integer_role_trajectory(manifest_path)
    path = Path(manifest_path)
    binary = (path.parent / manifest["binary_file"]).read_bytes()
    layout = manifest["layout"]
    values = [
        ", ".join(f"0x{value:02x}" for value in binary[offset : offset + 16])
        for offset in range(0, len(binary), 16)
    ]
    array = ",\n    ".join(values)
    return f"""// Generated by scripts/export/generate_trajectory_header.py. Do not edit.
#pragma once
#include <stdint.h>

#define AUTOROLE_TRAJECTORY_SCHEMA_VERSION 1
#define AUTOROLE_TRAJECTORY_STEPS {manifest['steps']}
#define AUTOROLE_TRAJECTORY_RECORD_SIZE {layout['record_size']}
#define AUTOROLE_TRAJECTORY_INPUT_SIZE {layout['input_record_size']}
#define AUTOROLE_TRAJECTORY_OUTPUT_SIZE {layout['output_record_size']}
#define AUTOROLE_TRAJECTORY_SENSOR_DIM {layout['sensor_dim']}
#define AUTOROLE_TRAJECTORY_HIDDEN_DIM {layout['hidden_dim']}
#define AUTOROLE_TRAJECTORY_MESSAGE_DIM {layout['message_dim']}
#define AUTOROLE_TRAJECTORY_TASK_DIM {layout['task_dim']}
#define AUTOROLE_TRAJECTORY_ROLE_DIM {layout['role_latent_dim']}
#define AUTOROLE_TRAJECTORY_MAX_NEIGHBORS {layout['max_neighbors']}
#define AUTOROLE_TRAJECTORY_EXPECTED_OUTPUT_CRC32 0x{manifest['expected_output_crc32_ieee']}U
#define AUTOROLE_TRAJECTORY_BINARY_SHA256 \"{manifest['binary_sha256']}\"
#define AUTOROLE_TRAJECTORY_CHECKPOINT_SHA256 \"{manifest['provenance']['checkpoint_sha256']}\"

static const uint8_t autorole_continuous_trajectory[{len(binary)}] = {{
    {array}
}};
"""


__all__ = [
    "SCHEMA",
    "encode_integer_role_trajectory",
    "render_trajectory_header",
    "validate_integer_role_trajectory",
    "write_integer_role_trajectory",
]
