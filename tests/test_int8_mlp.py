from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from autorole.models.int8_linear import quantize_head
from autorole.models.int8_mlp import accumulate_mlp, dequantize_mlp_logits, quantize_mlp, write_c_header


def _params():
    """Small, deterministic 18 -> 32 -> 19 fixture with nonzero biases."""
    w1 = (np.arange(18 * 32, dtype=np.float64).reshape(18, 32) - 270) / 91.0
    b1 = np.linspace(-0.25, 0.25, 32)
    w2 = (np.arange(32 * 19, dtype=np.float64).reshape(32, 19) - 300) / 37.0
    b2 = np.linspace(-0.5, 0.5, 19)
    return w1, b1, w2, b2


def _manual_positive_requantize(accumulator, multiplier):
    product = accumulator.astype(np.int64) * np.int64(multiplier)
    return np.clip((product + (1 << 29)) >> 30, 0, 127).astype(np.int8)


def test_quantize_mlp_uses_frozen_18_32_relu6_19_math_and_generic_bounds(tmp_path):
    model = quantize_mlp(_params())
    assert model["dimension"] == 18 and model["hidden"] == 32 and model["n_classes"] == 19
    assert model["W1"].dtype == np.int8 and model["b1"].dtype == np.int32
    assert model["W2"].dtype == np.int8 and model["b2"].dtype == np.int32
    assert not np.any(model["W1"] == -128) and not np.any(model["W2"] == -128)
    assert 0 < model["hidden_multiplier_q30"] <= np.iinfo(np.int32).max
    qx = np.array([[127] * 18, [-127] * 18], dtype=np.int8)
    output, hidden = accumulate_mlp(model, qx, hidden_codes=True)
    layer1 = qx.astype(np.int64) @ model["W1"].astype(np.int64) + model["b1"].astype(np.int64)
    expected_hidden = _manual_positive_requantize(layer1, model["hidden_multiplier_q30"])
    expected_output = expected_hidden.astype(np.int64) @ model["W2"].astype(np.int64) + model["b2"].astype(np.int64)
    assert np.array_equal(hidden, expected_hidden)
    assert np.array_equal(output, expected_output.astype(np.int32))
    header = tmp_path / "model.h"
    write_c_header(model, header)
    with pytest.raises(FileExistsError):
        write_c_header(model, header)


def test_output_scale_roundtrips_existing_head_math_and_hidden_width_exceeds_classes():
    w1, b1, w2, b2 = _params()
    model = quantize_mlp((w1, b1, w2, b2))
    second = quantize_head(np.vstack((6.0 * w2, b2)), n_classes=19)
    assert model["output_scale"] == pytest.approx(second["input_scale"] * second["weight_scale"])
    accumulators = np.arange(38, dtype=np.int32).reshape(2, 19)
    assert np.array_equal(dequantize_mlp_logits(model, accumulators), accumulators.astype(np.float64) * model["output_scale"])
    wide = quantize_mlp((np.zeros((18, 33)), np.zeros(33), np.zeros((33, 19)), np.zeros(19)))
    assert wide["hidden"] == 33 and accumulate_mlp(wide, np.zeros((1, 18), dtype=np.int8)).shape == (1, 19)


def test_relu6_q30_ties_are_half_away_and_saturation_is_exact():
    w1, b1, w2, b2 = _params()
    w1.fill(0.0)
    w1[0, 0] = 381.0  # W1 scale 3, hence frozen multiplier is exactly 2**29.
    b1.fill(0.0)
    b1[0] = 3.0 / 127.0  # exactly one layer-1 accumulator code.
    model = quantize_mlp((w1, b1, w2, b2))
    assert model["hidden_multiplier_q30"] == 1 << 29
    qx = np.zeros((1, 18), dtype=np.int8)
    _, hidden = accumulate_mlp(model, qx, hidden_codes=True)
    assert hidden[0, 0] == 1
    saturated_qx = qx.copy()
    saturated_qx[0, 0] = 127
    _, saturated_hidden = accumulate_mlp(model, saturated_qx, hidden_codes=True)
    assert saturated_hidden[0, 0] == 127


@pytest.mark.parametrize("params", [
    (np.zeros((0, 32)), np.zeros(32), np.zeros((32, 19)), np.zeros(19)),
    (np.zeros((18, 129)), np.zeros(129), np.zeros((129, 19)), np.zeros(19)),
    (np.zeros((18, 32)), np.zeros(31), np.zeros((32, 19)), np.zeros(19)),
    (np.full((18, 32), np.nan), np.zeros(32), np.zeros((32, 19)), np.zeros(19)),
])
def test_quantize_mlp_rejects_bad_shapes_and_nonfinite_parameters(params):
    with pytest.raises(ValueError):
        quantize_mlp(params)


def test_model_bounds_and_input_poison_are_rejected():
    model = quantize_mlp(_params())
    bad = dict(model)
    bad["b2"] = np.full(19, np.iinfo(np.int32).max, dtype=np.int32)
    bad["W2"] = np.full((32, 19), 127, dtype=np.int8)
    with pytest.raises(ValueError, match="bound"):
        accumulate_mlp(bad, np.zeros((1, 18), dtype=np.int8))
    with pytest.raises(ValueError):
        accumulate_mlp(model, np.zeros((1, 17), dtype=np.int8))
    with pytest.raises(ValueError):
        accumulate_mlp(model, np.full((1, 18), -128, dtype=np.int8))


def test_c_mlp_parity_streaming_failures_and_exclusive_output(tmp_path):
    compiler = shutil.which("cc")
    assert compiler, "a C compiler is required for INT8 MLP qualification"
    model = quantize_mlp(_params())
    header = tmp_path / "model.h"
    write_c_header(model, header)
    assert "MODEL_HIDDEN 32" in header.read_text(encoding="ascii")
    source = Path(__file__).resolve().parents[1] / "src/autorole/models/int8_mlp.c"
    binary = tmp_path / "mlp"
    subprocess.run([compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path),
                    str(source), "-o", str(binary)], check=True, timeout=10)
    qx = np.array([[5] * 18, [-7] * 18], dtype=np.int8)
    inp, output = tmp_path / "input.bin", tmp_path / "output.bin"
    inp.write_bytes(qx.tobytes())
    subprocess.run([str(binary), str(inp), str(output)], check=True, timeout=10)
    actual = np.asarray(struct.unpack("<38i", output.read_bytes()), dtype=np.int32).reshape(2, 19)
    assert np.array_equal(actual, accumulate_mlp(model, qx))
    assert subprocess.run([str(binary), str(inp), str(output)], timeout=10).returncode != 0
    poisoned = tmp_path / "poisoned.bin"
    poisoned.write_bytes(qx[:1].tobytes() + bytes([128]) + bytes(17))
    poison_out = tmp_path / "poisoned.out"
    assert subprocess.run([str(binary), str(poisoned), str(poison_out)], timeout=10).returncode != 0
    assert poison_out.read_bytes() == output.read_bytes()[:19 * 4]
    truncated = tmp_path / "truncated.bin"
    truncated.write_bytes(qx[:1].tobytes() + b"\x01")
    trunc_out = tmp_path / "truncated.out"
    assert subprocess.run([str(binary), str(truncated), str(trunc_out)], timeout=10).returncode != 0
    assert trunc_out.read_bytes() == output.read_bytes()[:19 * 4]
