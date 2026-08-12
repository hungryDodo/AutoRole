"""Immutable AdamW factory settings for a future N1 runner; no optimizer is constructed."""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
import math
from typing import Any, Final


N1_ADAMW_LEARNING_RATE: Final[float] = 0.0003
N1_ADAMW_WEIGHT_DECAY: Final[float] = 0.0001
N1_GRADIENT_CLIP_NORM: Final[float] = 1.0
_SEALED_SPEC_JSON: Final[bytes] = b'{"gradient_clip_norm":1.0,"learning_rate":0.0003,"weight_decay":0.0001}'
_SEALED_SPEC_SHA256: Final[str] = "7dc4e54fede48c5a4d7929dc53889b7bf544bebe434d9ee80205aeb80681ed10"
_CONFIG_KEYS: Final[frozenset[str]] = frozenset({
    "learning_rate", "weight_decay", "gradient_clip_norm",
})


def _sealed_spec() -> dict[str, float]:
    if sha256(_SEALED_SPEC_JSON).hexdigest() != _SEALED_SPEC_SHA256:
        raise ValueError("N1 AdamW sealed specification SHA-256 is invalid")
    value = json.loads(_SEALED_SPEC_JSON)
    if not isinstance(value, dict) or set(value) != _CONFIG_KEYS or any(type(item) is not float for item in value.values()):
        raise ValueError("N1 AdamW sealed specification is malformed")
    return value


def _exact_float(value: object, expected: float, label: str) -> float:
    if type(value) is not float or not math.isfinite(value) or value != expected:
        raise ValueError(f"{label} must exactly equal the immutable N1 AdamW scalar")
    return value


def validate_adamw_config(config: Mapping[str, Any]) -> dict[str, float]:
    """Validate exact scalar settings only; no parameters, state, or optimizer enter this API."""

    if not isinstance(config, Mapping) or set(config) != _CONFIG_KEYS:
        raise ValueError("N1 AdamW config has unexpected keys")
    sealed = _sealed_spec()
    return {key: _exact_float(config[key], sealed[key], key.replace("_", " ")) for key in sorted(_CONFIG_KEYS)}


def adamw_factory_kwargs(config: Mapping[str, Any]) -> dict[str, float]:
    """Return fresh factory keywords after exact validation; caller mutation cannot alter the spec."""

    sealed = validate_adamw_config(config)
    return {"lr": sealed["learning_rate"], "weight_decay": sealed["weight_decay"]}


__all__ = [
    "N1_ADAMW_LEARNING_RATE", "N1_ADAMW_WEIGHT_DECAY", "N1_GRADIENT_CLIP_NORM",
    "adamw_factory_kwargs", "validate_adamw_config",
]
