"""Fixed public-geometry bases and deterministic spatial-sketch decoder."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json

import numpy as np

from autorole.experiment.persistent_signed_spatial_sketch_codec import (
    IntegerLinearSketchCodec,
    SketchFrame,
)
from autorole.experiment.persistent_signed_spatial_sketch_contract import (
    DirectCandidateContract,
)
from autorole.sim.physical_world import PhysicalWorld


RBF_SIGMA_NORMALIZED = 0.70
_POLY_NAME = "fixed_polynomial_1_x_y_xy_q10_extent_normalized_minus1_plus1"
_RBF6_NAME = (
    "public_geometry_bias_plus_five_fixed_extent_rbf_centers_"
    "sigma0p70_q10_no_truth_fit"
)
_RBF8_NAME = (
    "public_geometry_eight_fixed_extent_rbf_centers_"
    "sigma0p70_q9_no_truth_fit"
)
_RBF5_CENTERS = (
    (-0.75, -0.75),
    (0.75, -0.75),
    (0.0, 0.0),
    (-0.75, 0.75),
    (0.75, 0.75),
)
_RBF8_CENTERS = (
    (-0.75, -0.75),
    (0.0, -0.75),
    (0.75, -0.75),
    (-0.75, 0.0),
    (0.75, 0.0),
    (-0.75, 0.75),
    (0.0, 0.75),
    (0.75, 0.75),
)


def _sha(value: str, name: str) -> str:
    if type(value) is not str or len(value) != 64:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    try:
        canonical = bytes.fromhex(value).hex()
    except ValueError as error:
        raise ValueError(f"{name} must be a lowercase SHA-256") from error
    if canonical != value:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _canonical_sha(document: dict[str, object], array: np.ndarray) -> str:
    digest = hashlib.sha256(
        json.dumps(
            document, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
    )
    contiguous = np.ascontiguousarray(array, dtype="<i2")
    digest.update(np.asarray(contiguous.shape, dtype="<i8").tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()


def _round_divide_signed(numerator: int, denominator: int) -> int:
    if denominator <= 0:
        raise ValueError("denominator must be positive")
    magnitude = (abs(numerator) + denominator // 2) // denominator
    return magnitude if numerator >= 0 else -magnitude


def _normalized_positions(world: PhysicalWorld) -> np.ndarray:
    extent = np.asarray(world.spec.extent_m, dtype=np.float64)
    normalized = 2.0 * np.asarray(world.positions_m, dtype=np.float64) / extent - 1.0
    if normalized.shape != (world.spec.node_count, 2) or not np.isfinite(normalized).all():
        raise ValueError("physical positions cannot form a finite normalized basis")
    return normalized


def _basis_float(candidate: DirectCandidateContract, world: PhysicalWorld) -> np.ndarray:
    positions = _normalized_positions(world)
    x, y = positions[:, 0], positions[:, 1]
    if candidate.geometry_basis == _POLY_NAME:
        values = np.column_stack((np.ones_like(x), x, y, x * y))
    elif candidate.geometry_basis in (_RBF6_NAME, _RBF8_NAME):
        centers = (
            _RBF5_CENTERS
            if candidate.geometry_basis == _RBF6_NAME
            else _RBF8_CENTERS
        )
        columns = []
        if candidate.geometry_basis == _RBF6_NAME:
            columns.append(np.ones_like(x))
        for center_x, center_y in centers:
            squared = (x - center_x) ** 2 + (y - center_y) ** 2
            columns.append(np.exp(-squared / (2.0 * RBF_SIGMA_NORMALIZED**2)))
        values = np.column_stack(columns)
    else:
        raise ValueError("candidate geometry basis has no reviewed implementation")
    if values.shape != (world.spec.node_count, candidate.component_count):
        raise ValueError("basis shape differs from the frozen candidate")
    if not np.isfinite(values).all() or np.max(np.abs(values)) > 1.0 + 1e-12:
        raise ValueError("fixed geometry basis must remain finite in [-1, 1]")
    return values


@dataclass(frozen=True)
class FixedGeometryBasis:
    candidate_name: str
    coordinate_sha256: str
    component_count: int
    fraction_bits: int
    ridge_denominator: int
    basis_q: tuple[tuple[int, ...], ...]
    basis_sha256: str

    def __post_init__(self) -> None:
        rows = tuple(tuple(row) for row in self.basis_q)
        if not rows or any(len(row) != self.component_count for row in rows):
            raise ValueError("basis_q must contain one fixed-width row per node")
        if any(type(value) is not int for row in rows for value in row):
            raise ValueError("basis_q must contain integers")
        if not 1 <= self.fraction_bits <= 15 or self.ridge_denominator < 1:
            raise ValueError("basis scale and ridge denominator must be positive")
        _sha(self.coordinate_sha256, "coordinate_sha256")
        _sha(self.basis_sha256, "basis_sha256")
        expected = _canonical_sha(self.document(include_sha=False), np.asarray(rows))
        if expected != self.basis_sha256:
            raise ValueError("basis_sha256 differs from its canonical integer matrix")
        object.__setattr__(self, "basis_q", rows)

    @property
    def node_count(self) -> int:
        return len(self.basis_q)

    @property
    def scale(self) -> int:
        return 1 << self.fraction_bits

    def document(self, *, include_sha: bool = True) -> dict[str, object]:
        result = {
            "schema": "autorole.fixed-spatial-sketch-basis.v1",
            "candidate_name": self.candidate_name,
            "coordinate_sha256": self.coordinate_sha256,
            "component_count": self.component_count,
            "fraction_bits": self.fraction_bits,
            "ridge_denominator": self.ridge_denominator,
            "node_count": len(self.basis_q),
            "rbf_sigma_normalized": RBF_SIGMA_NORMALIZED,
        }
        if include_sha:
            result["basis_sha256"] = self.basis_sha256
        return result


def build_fixed_geometry_basis(
    candidate: DirectCandidateContract, world: PhysicalWorld
) -> FixedGeometryBasis:
    if not isinstance(candidate, DirectCandidateContract):
        raise TypeError("candidate must be DirectCandidateContract")
    if not isinstance(world, PhysicalWorld):
        raise TypeError("world must be PhysicalWorld")
    scale = 1 << candidate.basis_fraction_bits
    quantized = np.rint(_basis_float(candidate, world) * scale).astype(np.int16)
    rows = tuple(tuple(int(value) for value in row) for row in quantized)
    document = {
        "schema": "autorole.fixed-spatial-sketch-basis.v1",
        "candidate_name": candidate.name,
        "coordinate_sha256": world.coordinate_sha256,
        "component_count": candidate.component_count,
        "fraction_bits": candidate.basis_fraction_bits,
        "ridge_denominator": candidate.decoder_ridge_denominator,
        "node_count": world.spec.node_count,
        "rbf_sigma_normalized": RBF_SIGMA_NORMALIZED,
    }
    return FixedGeometryBasis(
        candidate_name=candidate.name,
        coordinate_sha256=world.coordinate_sha256,
        component_count=candidate.component_count,
        fraction_bits=candidate.basis_fraction_bits,
        ridge_denominator=candidate.decoder_ridge_denominator,
        basis_q=rows,
        basis_sha256=_canonical_sha(document, quantized),
    )


class FixedSpatialSketchDecoder:
    """Reviewed projection/solve implementation; accepts no task tape or callback."""

    __slots__ = ("basis", "codec", "_basis_float")

    def __init__(
        self, basis: FixedGeometryBasis, codec: IntegerLinearSketchCodec
    ) -> None:
        if not isinstance(basis, FixedGeometryBasis):
            raise TypeError("basis must be FixedGeometryBasis")
        if not isinstance(codec, IntegerLinearSketchCodec):
            raise TypeError("codec must be IntegerLinearSketchCodec")
        if (
            codec.spec.component_count != basis.component_count
            or codec.spec.node_count != basis.node_count
        ):
            raise ValueError("codec and fixed basis shapes differ")
        self.basis = basis
        self.codec = codec
        self._basis_float = np.asarray(basis.basis_q, dtype=np.float64) / basis.scale

    def local_components(self, node: int, sample_q7: int) -> tuple[int, ...]:
        if type(node) is not int or not 0 <= node < self.basis.node_count:
            raise ValueError("node is outside the fixed basis")
        if type(sample_q7) is not int or not -127 <= sample_q7 <= 127:
            raise ValueError("sample_q7 must be a signed Q7 integer")
        return tuple(
            _round_divide_signed(value * sample_q7, self.basis.scale)
            for value in self.basis.basis_q[node]
        )

    def decode_frame(self, frame: SketchFrame) -> tuple[int, ...]:
        components = np.asarray(
            self.codec.require_decodable(frame, maximum_contribution_age=0),
            dtype=np.float64,
        )
        contributors = tuple(
            node
            for node in range(self.basis.node_count)
            if frame.contributor_bitmap & (1 << node)
        )
        if not contributors:
            raise RuntimeError("a decodable frame must name at least one contributor")
        observed = self._basis_float[np.asarray(contributors, dtype=np.int64)]
        ridge = 1.0 / self.basis.ridge_denominator
        normal = observed.T @ observed + ridge * np.eye(self.basis.component_count)
        coefficients = np.linalg.solve(normal, components)
        prediction = self._basis_float @ coefficients
        if not np.isfinite(prediction).all():
            raise RuntimeError("fixed spatial decoder produced a non-finite prediction")
        clipped = np.clip(np.rint(prediction), -127, 127).astype(np.int16)
        return tuple(int(value) for value in clipped)

    def manifest(self) -> dict[str, object]:
        return {
            **self.basis.document(),
            "wire_bytes": self.codec.wire_bytes,
            "decoder": "float64_ridge_solve_from_integer_linear_sufficient_statistic",
            "rounding": "signed_nearest_for_projection_then_numpy_rint_and_q7_clip",
        }


__all__ = [
    "FixedGeometryBasis",
    "FixedSpatialSketchDecoder",
    "RBF_SIGMA_NORMALIZED",
    "build_fixed_geometry_basis",
]
