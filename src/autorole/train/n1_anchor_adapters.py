"""Pure immutable N1 feature adapters; normalization and task heads stay external."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Final, Mapping

import numpy as np


EXACT_ANCHOR_INPUT_ROSTER: Final[tuple[tuple[str, int], ...]] = (
    ("uci_hydraulic_ps1", 1), ("indoor_fire", 5), ("intel_lab", 4),
)
SHARED_FEATURE_DIM: Final[int] = 16
ANCHOR_INPUT_DIMS: Final[Mapping[str, int]] = MappingProxyType(dict(EXACT_ANCHOR_INPUT_ROSTER))


def _positive_int(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _input_dim(dataset_id: str) -> int:
    for candidate_id, input_dim in EXACT_ANCHOR_INPUT_ROSTER:
        if dataset_id == candidate_id:
            return input_dim
    raise ValueError("N1 adapter dataset is not an approved anchor")


def _seed_for(dataset_id: str, seed: int) -> int:
    digest = sha256(f"n1-anchor-adapter-v2:{dataset_id}:{seed}".encode()).digest()
    return int.from_bytes(digest[:8], "little", signed=False)


def _readonly_float32(value: object, shape: tuple[int, ...], label: str) -> np.ndarray:
    array = np.asarray(value)
    if array.dtype != np.float32 or array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{label} must be finite float32 with the declared shape")
    encoded = np.ascontiguousarray(array, dtype=np.float32).tobytes()
    return np.frombuffer(encoded, dtype=np.float32).reshape(shape)


@dataclass(frozen=True)
class AnchorFeatureAdapter:
    """An independently owned raw projection into the one frozen shared feature width."""

    dataset_id: str
    input_dim: int
    shared_feature_dim: int
    seed: int
    weight: np.ndarray
    bias: np.ndarray

    def __post_init__(self) -> None:
        expected = _input_dim(self.dataset_id)
        if _positive_int(self.input_dim, "adapter input dimension") != expected:
            raise ValueError("adapter input dimension differs from its frozen dataset roster")
        if _positive_int(self.shared_feature_dim, "shared feature dimension") != SHARED_FEATURE_DIM:
            raise ValueError("adapter shared feature dimension differs from the frozen common width")
        _positive_int(self.seed, "adapter seed")
        object.__setattr__(self, "weight", _readonly_float32(
            self.weight, (expected, SHARED_FEATURE_DIM), "adapter weight"
        ))
        object.__setattr__(self, "bias", _readonly_float32(
            self.bias, (SHARED_FEATURE_DIM,), "adapter bias"
        ))

    def transform(self, raw: np.ndarray) -> np.ndarray:
        """Project raw float32 channels only and return a copied read-only float32 output."""

        values = np.asarray(raw)
        if values.dtype != np.float32 or values.ndim < 1 or values.shape[-1] != self.input_dim:
            raise ValueError("raw adapter input must be float32 with the exact final channel dimension")
        if not np.isfinite(values).all():
            raise ValueError("raw adapter input must be finite")
        output = np.asarray(values @ self.weight + self.bias, dtype=np.float32)
        return _readonly_float32(output, output.shape, "adapter output")


def build_anchor_adapter(dataset_id: str, *, seed: int) -> AnchorFeatureAdapter:
    """Build one deterministic adapter; its output width cannot vary by dataset or caller."""

    input_dim = _input_dim(dataset_id)
    checked_seed = _positive_int(seed, "adapter seed")
    rng = np.random.default_rng(_seed_for(dataset_id, checked_seed))
    scale = np.float32(1.0 / input_dim**0.5)
    weight = rng.normal(0.0, scale, size=(input_dim, SHARED_FEATURE_DIM)).astype(np.float32)
    bias = np.zeros(SHARED_FEATURE_DIM, dtype=np.float32)
    return AnchorFeatureAdapter(dataset_id, input_dim, SHARED_FEATURE_DIM, checked_seed, weight, bias)


def build_anchor_adapter_bundle(*, seed: int) -> Mapping[str, AnchorFeatureAdapter]:
    """Build exactly one immutable three-anchor bundle with the common frozen width."""

    adapters = {dataset_id: build_anchor_adapter(dataset_id, seed=seed) for dataset_id, _ in EXACT_ANCHOR_INPUT_ROSTER}
    if (
        tuple(adapters) != tuple(dataset_id for dataset_id, _ in EXACT_ANCHOR_INPUT_ROSTER)
        or {adapter.shared_feature_dim for adapter in adapters.values()} != {SHARED_FEATURE_DIM}
    ):
        raise ValueError("N1 adapter bundle lost its exact roster or common shared width")
    return MappingProxyType(adapters)


__all__ = [
    "ANCHOR_INPUT_DIMS", "EXACT_ANCHOR_INPUT_ROSTER", "SHARED_FEATURE_DIM",
    "AnchorFeatureAdapter", "build_anchor_adapter", "build_anchor_adapter_bundle",
]
