"""Shared quality and deployment-contract validation."""

from __future__ import annotations

from typing import Iterable, Mapping

from autorole.hardware.capacity_estimates import (
    canonical_sha256,
    deployment_config_sha256,
    deployment_io_contract,
    deployment_quantization_contract,
    deployment_role_contract,
    quantization_contract,
)
from autorole.models.quant import validate_task_output_runtime_contract


RESOURCE_KERNELS = frozenset(
    {"scalar_q7", "direct_smlad_q7", "cmsis_s8_s32_tile"}
)
_SHA256_LENGTH = 64
_MODEL_IO_FIELDS = {
    "sensor_dim",
    "sensor_mask_dim",
    "hidden_state_dim",
    "message_dim",
    "task_dim",
    "meta_dim",
    "role_count",
    "role_latent_dim",
    "max_mailbox_neighbors",
    "role_mode",
    "mailbox_schema_version",
    "mailbox_slot_order",
    "mailbox_link_mode",
}
_RUNTIME_QUANT_FIELDS = {
    "contract_id",
    "weight_dtype",
    "activation_dtype",
    "bias_dtype",
    "accumulator_dtype",
    "fraction_bits",
    "requant_shift",
    "rounding",
    "saturation",
    "state_activation",
    "message_activation",
    "task_output_storage_dtype",
    "task_output_scale_log2",
    "task_output_storage_scale",
    "task_output_representable_range",
}
_QUALITY_COMPATIBILITY_FIELDS = (
    "deployment_config_sha256",
    "quantization_contract",
    "quantization_runtime_contract",
    "training_quantization_config",
    "role_contract",
    "model_io_contract",
    "compatible_kernels",
)


def quality_deployment_contract(cfg: dict) -> dict[str, object]:
    """Create deployment compatibility fields plus source-config provenance."""

    return {
        "schema": "autorole.quality-deployment-contract",
        "schema_version": 1,
        "source_config_sha256": canonical_sha256(cfg),
        "deployment_config_sha256": deployment_config_sha256(cfg),
        "quantization_contract": quantization_contract(cfg),
        "quantization_runtime_contract": deployment_quantization_contract(cfg),
        "training_quantization_config": dict(
            cfg["model"].get("quantization", {})
        ),
        "role_contract": deployment_role_contract(cfg),
        "model_io_contract": deployment_io_contract(cfg),
        "compatible_kernels": sorted(RESOURCE_KERNELS),
    }


def _require_sha256(value: object, field: str) -> str:
    text = str(value)
    if len(text) != _SHA256_LENGTH or any(
        character not in "0123456789abcdef" for character in text.lower()
    ):
        raise ValueError(f"resource report {field} must be a SHA-256")
    return text.lower()


def _shape_key(shape: Mapping[str, int]) -> tuple[int, int, int, int, int]:
    fields = (
        "hidden_dim",
        "sensor_embed_dim",
        "msg_embed_dim",
        "message_dim",
        "state_depth",
    )
    if any(
        not isinstance(shape.get(name), int)
        or isinstance(shape.get(name), bool)
        or int(shape[name]) <= 0
        for name in fields
    ):
        raise ValueError("successful resource row has an invalid model shape")
    if shape["state_depth"] not in {2, 3, 4}:
        raise ValueError("successful resource row has an invalid state depth")
    return tuple(int(shape[name]) for name in fields)


def _validate_model_io(model_io: object, context: str) -> Mapping[str, object]:
    if not isinstance(model_io, Mapping) or not _MODEL_IO_FIELDS.issubset(model_io):
        raise ValueError(f"{context} is missing the complete model I/O contract")
    dimensions = _MODEL_IO_FIELDS - {
        "role_mode", "mailbox_slot_order", "mailbox_link_mode"
    }
    if any(
        not isinstance(model_io[name], int)
        or isinstance(model_io[name], bool)
        or model_io[name] <= 0
        for name in dimensions
    ):
        raise ValueError(f"{context} has invalid model I/O dimensions")
    if model_io["sensor_mask_dim"] != model_io["sensor_dim"]:
        raise ValueError(f"{context} sensor and mask dimensions disagree")
    if model_io["role_mode"] not in {"legacy_discrete", "continuous"}:
        raise ValueError(f"{context} has an unsupported role mode")
    if model_io["mailbox_schema_version"] != 1:
        raise ValueError(f"{context} has an unsupported mailbox schema")
    if model_io["mailbox_slot_order"] != "sender_id_ascending_compact_v1":
        raise ValueError(f"{context} has an unsupported mailbox slot order")
    if model_io["mailbox_link_mode"] != "firmware_constant_q7_127":
        raise ValueError(f"{context} has an undeployable mailbox link mode")
    return model_io


def _validate_role_contract(
    role: object, model_io: Mapping[str, object], context: str
) -> None:
    if not isinstance(role, Mapping):
        raise ValueError(f"{context} is missing its complete role contract")
    roles = role.get("roles")
    if (
        role.get("model_role_count") != model_io.get("role_count")
        or role.get("model_role_latent_dim") != model_io.get("role_latent_dim")
        or not isinstance(roles, Mapping)
        or roles.get("mode") != model_io.get("role_mode")
    ):
        raise ValueError(f"{context} role and model I/O contracts disagree")
    if roles.get("mode") == "legacy_discrete":
        names = roles.get("names")
        behavior = roles.get("behavior")
        if (
            not isinstance(names, list)
            or len(names) != model_io["role_count"]
            or not isinstance(behavior, Mapping)
            or not all(name in behavior for name in names)
        ):
            raise ValueError(f"{context} legacy role table is incomplete")
    expected_action = (
        "continuous_q7_role_decoder_v1"
        if roles.get("mode") == "continuous"
        else "legacy_q8_role_table_v1"
    )
    if role.get("action_decoder_contract") != expected_action:
        raise ValueError(f"{context} role action decoder contract is incomplete")


def _validate_runtime_quantization(
    contract_id: object, runtime: object, context: str
) -> Mapping[str, object]:
    if not isinstance(runtime, Mapping) or not _RUNTIME_QUANT_FIELDS.issubset(runtime):
        raise ValueError(f"{context} is missing the complete quantization contract")
    try:
        validate_task_output_runtime_contract(contract_id, runtime)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{context} has invalid task-output quantization metadata"
        ) from error
    return runtime


def validate_quality_contract(contract: Mapping[str, object]) -> None:
    if (
        contract.get("schema") != "autorole.quality-deployment-contract"
        or contract.get("schema_version") != 1
    ):
        raise ValueError("quality run uses an unsupported deployment contract")
    _require_sha256(contract.get("source_config_sha256"), "quality source config")
    _require_sha256(
        contract.get("deployment_config_sha256"), "quality deployment config"
    )
    if not set(_QUALITY_COMPATIBILITY_FIELDS).issubset(contract):
        raise ValueError("quality run has an incomplete deployment contract")
    for field in (
        "quantization_runtime_contract",
        "training_quantization_config",
        "role_contract",
        "model_io_contract",
    ):
        if not isinstance(contract[field], Mapping):
            raise ValueError(f"quality deployment {field} must be a mapping")
    model_io = _validate_model_io(contract["model_io_contract"], "quality run")
    _validate_runtime_quantization(
        contract.get("quantization_contract"),
        contract["quantization_runtime_contract"],
        "quality run",
    )
    _validate_role_contract(contract["role_contract"], model_io, "quality")
    if (
        contract["quantization_runtime_contract"].get("contract_id")
        != contract.get("quantization_contract")
    ):
        raise ValueError("quality quantization contracts disagree")
    kernels = contract["compatible_kernels"]
    if (
        not isinstance(kernels, (list, tuple))
        or not kernels
        or not set(kernels).issubset(RESOURCE_KERNELS)
    ):
        raise ValueError("quality deployment compatible_kernels is invalid")


def validate_quality_contracts(
    contracts: Iterable[object],
) -> Mapping[str, object]:
    """Return a common deployment contract while allowing seed-specific SHA values."""

    contracts = list(contracts)
    if not contracts or not all(isinstance(item, Mapping) for item in contracts):
        raise ValueError("candidate seeds have incomplete deployment contracts")
    for contract in contracts:
        validate_quality_contract(contract)
    first = contracts[0]
    if any(
        any(contract.get(name) != first.get(name) for name in _QUALITY_COMPATIBILITY_FIELDS)
        for contract in contracts[1:]
    ):
        raise ValueError("candidate seeds have incompatible deployment contracts")
    return first


__all__ = [
    "RESOURCE_KERNELS",
    "quality_deployment_contract",
    "validate_quality_contract",
    "validate_quality_contracts",
]
