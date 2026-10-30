"""Independent contract tests for the Freiburg five-feature affine ABI."""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest

from autorole.models.int8_affine import (
    canonical_millic,
    export_affine,
    forward_affine,
    quantize_millic,
    round_div_even,
)


I32_MAX = (1 << 31) - 1
I64_MAX = (1 << 63) - 1
Q30 = 1 << 30


def _independent_round(numerator: int, denominator: int) -> int:
    sign = -1 if numerator < 0 else 1
    quotient, remainder = divmod(abs(numerator), denominator)
    return sign * (quotient + int(2 * remainder > denominator or (2 * remainder == denominator and quotient % 2)))


def _independent_forward(codes: np.ndarray, model: dict[str, object]) -> np.ndarray:
    values = []
    for row in codes.tolist():
        accumulator = int(model["bias"]) + sum(int(a) * int(b) for a, b in zip(row, model["weights"], strict=True))
        values.append(_independent_round(accumulator * int(model["multiplier"]), Q30))
    return np.asarray(values, dtype=np.int64)


def test_signed_ties_are_even_and_negative() -> None:
    assert [round_div_even(value, 10) for value in (5, 15, 25, -5, -15, -25)] == [0, 2, 2, 0, -2, -2]
    assert canonical_millic(1.2345) == 1234
    assert canonical_millic(-1.2345) == -1234
    assert int(quantize_millic(50)) == 0
    assert int(quantize_millic(150)) == 2
    assert int(quantize_millic(-150)) == -2


def test_export_and_forward_match_independent_bigint_extremes() -> None:
    # Unit scale makes these exact binary halves, rather than a decimal
    # quotient infinitesimally below a half after floating-point division.
    model = export_affine(np.array([127.0, -63.5, 0.0, 31.75, -127.0]), 0.3)
    codes = np.array([[-127, -127, -127, -127, -127], [127, 127, 127, 127, 127], [1, -1, 2, -2, 0]], dtype=np.int8)
    assert model["weights"] == [127, -64, 0, 32, -127]
    assert forward_affine(codes, model).dtype == np.int64
    np.testing.assert_array_equal(forward_affine(codes, model), _independent_forward(codes, model))


def test_zero_weight_scale_clipping_and_model_overflow_rejections() -> None:
    zero = export_affine(np.zeros(5), 0.0)
    assert zero["scale"] == 1.0 / 127.0
    assert zero["weights"] == [0] * 5
    assert int(quantize_millic(100_000)) == 127
    assert int(quantize_millic(-100_000)) == -127
    with pytest.raises(ValueError, match="accumulator"):
        forward_affine(np.zeros((1, 5), dtype=np.int8), {"weights": [127] * 5, "bias": I32_MAX, "scale": 1.0, "multiplier": 0})
    with pytest.raises(ValueError, match="rescale"):
        forward_affine(np.zeros((1, 5), dtype=np.int8), {"weights": [1, 0, 0, 0, 0], "bias": 0, "scale": 1.0, "multiplier": I64_MAX})
    with pytest.raises(ValueError, match="codes"):
        forward_affine(np.full((1, 5), -128, dtype=np.int8), zero)


@pytest.fixture(scope="module")
def affine_c_library(tmp_path_factory: pytest.TempPathFactory):
    root = Path(__file__).resolve().parents[1]
    shared = tmp_path_factory.mktemp("int8_affine") / "int8_affine.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", str(root / "src/autorole/models/int8_affine.c"), "-o", str(shared)], check=True)
    library = ctypes.CDLL(str(shared))
    library.affine_forward.argtypes = [ctypes.POINTER(ctypes.c_int8), ctypes.c_size_t, ctypes.POINTER(ctypes.c_int8), ctypes.c_int32, ctypes.c_int64, ctypes.POINTER(ctypes.c_int64)]
    library.affine_forward.restype = ctypes.c_int
    return library


def test_c_kernel_matches_independent_reference_and_rejects_bad_inputs(affine_c_library) -> None:
    model = export_affine([0.2, -0.1, 0.0, 0.05, -0.2], -0.3)
    codes = np.array([[-127, 127, 0, -1, 1], [127, -127, 3, 4, -5]], dtype=np.int8)
    output = np.empty(codes.shape[0], dtype=np.int64)
    weights = np.asarray(model["weights"], dtype=np.int8)
    status = affine_c_library.affine_forward(codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), codes.shape[0], weights.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), model["bias"], model["multiplier"], output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))
    assert status == 1
    np.testing.assert_array_equal(output, _independent_forward(codes, model))
    invalid = codes.copy(); invalid[0, 0] = -128
    assert affine_c_library.affine_forward(invalid.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), invalid.shape[0], weights.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), model["bias"], model["multiplier"], output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))) == 0
    bad_weights = np.array([-128, 0, 0, 0, 0], dtype=np.int8)
    assert affine_c_library.affine_forward(codes.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), codes.shape[0], bad_weights.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), 0, 0, output.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))) == 0
