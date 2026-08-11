"""Pure validation helpers for the firmware BOOT numerical identity."""

from __future__ import annotations


BOOT_QUANTIZATION_CONTRACTS = frozenset(
    {"legacy_q7_v1", "continuous_q7_v2", "continuous_q7_task_scale_v3"}
)


def validate_boot_quantization(
    quantization_contract: object,
    role_mode: object,
    task_output_scale_log2: object,
) -> tuple[str, int]:
    """Validate the exact quantization/role/task-scale tuple emitted by firmware."""

    if quantization_contract not in BOOT_QUANTIZATION_CONTRACTS:
        raise ValueError("BOOT quantization contract is missing or unsupported")
    if isinstance(task_output_scale_log2, bool) or not isinstance(
        task_output_scale_log2, int
    ):
        raise ValueError("BOOT task output scale log2 must be an integer")
    scale = int(task_output_scale_log2)
    if not 0 <= scale <= 7:
        raise ValueError("BOOT task output scale log2 must be between zero and seven")
    expected_role = (
        "legacy_discrete"
        if quantization_contract == "legacy_q7_v1"
        else "continuous"
    )
    if role_mode != expected_role:
        raise ValueError("BOOT quantization contract and role_mode disagree")
    scaled_contract = quantization_contract == "continuous_q7_task_scale_v3"
    if scaled_contract != (scale > 0):
        raise ValueError("BOOT quantization contract and task output scale disagree")
    return str(quantization_contract), scale


__all__ = ["BOOT_QUANTIZATION_CONTRACTS", "validate_boot_quantization"]
