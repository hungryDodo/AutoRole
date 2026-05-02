"""Role-Aware Profile Schema for Phase 4.4-v3 AutoRole.

Extends the Phase 4.3 model_profile_schema with role-aware scheduling fields.
Adds fields for backbone and role-head inference profiling, role switching
overhead, and flash memory characterization.

Fields:
    role_id, role_type, backbone_inference_us, role_head_inference_us,
    total_inference_us, arena_peak_bytes, flash_read_bytes,
    role_switch_overhead_us, flash_model_load_us

Inherits all fields from Phase 4.3 plus role-aware extensions.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Any

#: All fields in the role-aware characterization schema, in order.
#: Extends Phase 4.3 FIELDS with role-aware fields.
FIELDS = [
    # Phase 4.3 base fields
    "model_id",
    "architecture",
    "variant",
    "input_shape",
    "num_classes",
    "dtype",
    "quantization",
    "params",
    "tflite_size",
    "espdl_size",
    "c_array_size",
    "binary_size",
    "op_list",
    "largest_tensor",
    "estimated_peak_activation",
    "tflm_min_arena",
    "tflm_allocate_success",
    "tflm_invoke_us",
    "espdl_internal_ram",
    "espdl_psram",
    "espdl_invoke_us",
    "free_heap",
    "psram_used",
    "protocol_bytes",
    "accuracy",
    "macro_f1",
    "notes",
    # Phase 4.4-v3 role-aware fields
    "role_id",
    "role_type",
    "backbone_inference_us",
    "role_head_inference_us",
    "total_inference_us",
    "arena_peak_bytes",
    "flash_read_bytes",
    "role_switch_overhead_us",
    "flash_model_load_us",
]

#: Fields that are required (non-computed) measurement fields.
REQUIRED_FIELDS = [
    "model_id",
    "architecture",
    "num_classes",
    # Phase 4.4-v3 role-aware required fields
    "role_id",
    "role_type",
]

#: Role types supported in role-aware profiling.
ROLE_TYPES = ["classifier", "detector", "anomaly", "encoder", "decoder", "fusion"]


def _serialize(value: Any) -> str:
    """Serialize a value to a string for CSV storage."""
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _deserialize(value: str, field: str) -> Any:
    """Deserialize a CSV string back to a Python value."""
    if value == "" or value is None:
        return None
    if field in ("num_classes", "params", "largest_tensor", "estimated_peak_activation",
                     "tflm_min_arena", "espdl_internal_ram", "espdl_psram",
                     "free_heap", "psram_used", "protocol_bytes",
                     # Phase 4.4-v3 role-aware integer fields
                     "arena_peak_bytes", "flash_read_bytes",
                     "role_switch_overhead_us", "flash_model_load_us"):
        return int(value) if value else None
    if field in ("tflite_size", "espdl_size", "c_array_size", "binary_size",
                     "tflm_invoke_us", "espdl_invoke_us",
                     "accuracy", "macro_f1",
                     # Phase 4.4-v3 role-aware float fields
                     "backbone_inference_us", "role_head_inference_us", "total_inference_us"):
        return float(value) if value else None
    if field in ("tflm_allocate_success",):
        return True if value in ("1", "true", "True") else False if value in ("0", "false", "False") else None
    if field in ("input_shape", "op_list"):
        if ";" in value:
            return value.split(";")
        return value
    return value


def create_schema_csv(path: str | Path) -> None:
    """Create an empty CSV file with the schema header.

    Args:
        path: Path to the CSV file to create.
              Will be overwritten if it already exists.
    """
    path = Path(path)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)


def append_profile(path: str | Path, row_dict: dict[str, Any]) -> None:
    """Append a characterization row to a CSV file.

    Args:
        path: Path to the CSV file.
        row_dict: Dictionary of field values. Keys must match FIELDS.
                  Missing fields are written as empty strings.

    Raises:
        ValueError: If a required field is missing from row_dict.
    """
    path = Path(path)

    # Validate required fields
    for field in REQUIRED_FIELDS:
        if field not in row_dict:
            raise ValueError(f"Missing required field: {field}")

    # Build row in field order
    row = []
    for field in FIELDS:
        value = row_dict.get(field, "")
        row.append(_serialize(value))

    # Create file with header if it doesn't exist
    if not path.exists():
        create_schema_csv(path)

    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def load_profiles(path: str | Path) -> list[dict[str, Any]]:
    """Load all characterization records from a CSV file.

    Args:
        path: Path to the CSV file.

    Returns:
        List of dictionaries, one per row.
    """
    path = Path(path)
    if not path.exists():
        return []

    profiles = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            deserialized = {}
            for field in FIELDS:
                if field in row:
                    deserialized[field] = _deserialize(row[field], field)
            profiles.append(deserialized)

    return profiles


def validate_profile(row_dict: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate that a profile row has all required fields.

    Args:
        row_dict: Dictionary of field values.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    errors = []
    for field in REQUIRED_FIELDS:
        if field not in row_dict or row_dict[field] is None or row_dict[field] == "":
            errors.append(f"Missing required field: {field}")

    # Validate role_type if present
    if "role_type" in row_dict and row_dict["role_type"] is not None:
        if row_dict["role_type"] not in ROLE_TYPES:
            errors.append(f"Invalid role_type: {row_dict['role_type']}. Must be one of {ROLE_TYPES}")

    return len(errors) == 0, errors


def validate_role_aware_fields(row_dict: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate role-aware specific fields for consistency.

    Args:
        row_dict: Dictionary of field values.

    Returns:
        Tuple of (is_valid, list of error messages).
    """
    errors = []

    # Check that total_inference_us equals backbone + role_head when all are present
    backbone = row_dict.get("backbone_inference_us")
    role_head = row_dict.get("role_head_inference_us")
    total = row_dict.get("total_inference_us")

    if all(v is not None for v in (backbone, role_head, total)):
        expected_total = backbone + role_head
        if abs(total - expected_total) > 1e-6:
            errors.append(
                f"total_inference_us ({total}) should equal "
                f"backbone_inference_us ({backbone}) + "
                f"role_head_inference_us ({role_head})"
            )

    return len(errors) == 0, errors