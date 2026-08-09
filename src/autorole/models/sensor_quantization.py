"""Traceable sensor-front-end contract for the fixed-Q7 actor kernel."""

from __future__ import annotations

from collections.abc import Mapping
import math

import numpy as np

from autorole.data.types import validated_normalization_stats
from autorole.models.quant import quantize_array_q7


SCHEMA = "autorole.sensor-input-quantization"
SCHEMA_VERSION = 1


def build_affine_q7_sensor_contract(data) -> dict[str, object]:
    """Bind train-fitted normalization required before the int8 actor input."""

    stats = getattr(data, "normalization", None)
    if stats is None:
        raise ValueError("QAT sensor input requires fitted normalization statistics")
    validated_normalization_stats(
        stats,
        list(stats.channel_names),
        split=getattr(data, "split", None),
        metadata=getattr(data, "metadata", None),
        data_shape=tuple(data.x.shape),
    )
    contract = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "encoding": "affine_normalize_then_q0.7",
        "channel_names": list(stats.channel_names),
        "mean": [float(value) for value in stats.mean],
        "denominator": [float(value) for value in stats.std],
        "normalization_contract": dict(stats.contract),
        "quantized_dtype": "int8",
        "fraction_bits": 7,
        "rounding": "half_away_from_zero",
        "saturation": "signed_int8",
    }
    return validate_sensor_input_contract(contract, int(data.x.shape[-1]))


def legacy_prequantized_q7_contract(sensor_dim: int) -> dict[str, object]:
    if int(sensor_dim) <= 0:
        raise ValueError("sensor_dim must be positive")
    return {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "encoding": "prequantized_q0.7_legacy_unspecified_frontend",
        "sensor_dim": int(sensor_dim),
        "quantized_dtype": "int8",
        "fraction_bits": 7,
        "rounding": "half_away_from_zero",
        "saturation": "signed_int8",
    }


def validate_sensor_input_contract(
    value: Mapping[str, object], sensor_dim: int
) -> dict[str, object]:
    """Return a canonical JSON-compatible contract or fail closed."""

    sensor_dim = int(sensor_dim)
    if sensor_dim <= 0:
        raise ValueError("sensor_dim must be positive")
    contract = dict(value)
    if (
        contract.get("schema") != SCHEMA
        or contract.get("schema_version") != SCHEMA_VERSION
        or contract.get("quantized_dtype") != "int8"
        or contract.get("fraction_bits") != 7
        or contract.get("rounding") != "half_away_from_zero"
        or contract.get("saturation") != "signed_int8"
    ):
        raise ValueError("unsupported sensor-input quantization contract")
    encoding = contract.get("encoding")
    if encoding == "prequantized_q0.7_legacy_unspecified_frontend":
        if contract.get("sensor_dim") != sensor_dim:
            raise ValueError("legacy sensor-input contract has the wrong dimension")
        return contract
    if encoding != "affine_normalize_then_q0.7":
        raise ValueError("unsupported sensor-input encoding")
    names = contract.get("channel_names")
    means = contract.get("mean")
    denominators = contract.get("denominator")
    normalization = contract.get("normalization_contract")
    if not all(isinstance(item, list) for item in (names, means, denominators)):
        raise ValueError("affine sensor-input arrays must be lists")
    if not isinstance(normalization, Mapping):
        raise ValueError("affine sensor input is missing its normalization contract")
    if len(names) != sensor_dim or len(means) != sensor_dim or len(denominators) != sensor_dim:
        raise ValueError("affine sensor-input arrays disagree with sensor_dim")
    if len(set(str(name) for name in names)) != sensor_dim:
        raise ValueError("sensor-input channel names must be unique")
    numeric = [float(value) for value in means] + [float(value) for value in denominators]
    if not all(math.isfinite(value) for value in numeric) or any(
        float(value) <= 0 for value in denominators
    ):
        raise ValueError("sensor-input normalization values must be finite and positive")
    contract["channel_names"] = [str(name) for name in names]
    contract["mean"] = [float(value) for value in means]
    contract["denominator"] = [float(value) for value in denominators]
    contract["normalization_contract"] = dict(normalization)
    return contract


def sensor_input_contract_from_config(cfg: Mapping[str, object]) -> dict[str, object]:
    model = cfg.get("model")
    if not isinstance(model, Mapping):
        raise ValueError("model config must be a mapping")
    sensor_dim = int(model["sensor_dim"])
    quantization = model.get("quantization")
    if not isinstance(quantization, Mapping) or "sensor_input" not in quantization:
        return legacy_prequantized_q7_contract(sensor_dim)
    raw = quantization["sensor_input"]
    if not isinstance(raw, Mapping):
        raise ValueError("model.quantization.sensor_input must be a mapping")
    return validate_sensor_input_contract(raw, sensor_dim)


def quantize_raw_sensor_q7(
    raw: np.ndarray, contract: Mapping[str, object]
) -> np.ndarray:
    """Reference raw-unit affine front end for adapters and future MCU goldens."""

    values = np.asarray(raw, dtype=np.float64)
    if not values.ndim:
        raise ValueError("raw sensor input needs a channel dimension")
    canonical = validate_sensor_input_contract(contract, values.shape[-1])
    if canonical["encoding"] != "affine_normalize_then_q0.7":
        raise ValueError("raw sensor quantization requires an affine front-end contract")
    mean = np.asarray(canonical["mean"], dtype=np.float64)
    denominator = np.asarray(canonical["denominator"], dtype=np.float64)
    quantized, _ = quantize_array_q7((values - mean) / denominator)
    return quantized


__all__ = [
    "build_affine_q7_sensor_contract",
    "legacy_prequantized_q7_contract",
    "quantize_raw_sensor_q7",
    "sensor_input_contract_from_config",
    "validate_sensor_input_contract",
]
