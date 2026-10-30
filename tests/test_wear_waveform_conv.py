from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from autorole.models.wear_waveform_conv import (
    PARAM_SHAPES, accumulate_conv, dequantize_conv_logits, initialize_parameters,
    loss_gradient, predict_float, quantize_conv, write_c_header,
)


def _params():
    return tuple((np.arange(np.prod(shape), dtype=np.float64).reshape(shape) - np.prod(shape) / 2.0) / 97.0
                 if len(shape) == 3 or index == 6 else np.linspace(-.2, .2, np.prod(shape)).reshape(shape)
                 for index, shape in enumerate(PARAM_SHAPES))


def _input(rows=2):
    q = np.zeros((rows, 100, 4), dtype=np.int8)
    q[:, :, :3] = 7; q[:, :, 3] = 127
    return q


def test_shapes_initialization_and_float_contract():
    params = initialize_parameters(np.random.default_rng(17))
    assert tuple(value.shape for value in params) == PARAM_SHAPES
    assert all(value.dtype == np.float64 for value in params)
    assert np.array_equal(params[1], np.zeros(8)) and np.array_equal(params[7], np.zeros(19))
    x = _input().astype(np.float64) / 127.0
    assert predict_float(params, x).shape == (2, 19)
    with pytest.raises(ValueError): predict_float(params, x.astype(np.float32))


def test_initializer_uses_layer_fan_in_and_preserves_pcg64_draw_order():
    actual = initialize_parameters(np.random.default_rng(29))
    rng = np.random.default_rng(29)
    expected = []
    for index, shape in enumerate(PARAM_SHAPES):
        if index % 2:
            expected.append(np.zeros(shape, dtype=np.float64))
        else:
            fan_in = 8 if index == 6 else shape[0] * shape[1]
            expected.append(rng.normal(0.0, 1.0 / np.sqrt(fan_in), shape))
    assert all(np.array_equal(value, reference) for value, reference in zip(actual, expected))


def test_quantization_dtype_mask_zero_and_bounds_contract(tmp_path):
    model = quantize_conv(_params())
    assert [model[f"W{i}"].dtype for i in range(1, 5)] == [np.int8] * 4
    assert [model[f"b{i}"].dtype for i in range(1, 5)] == [np.int32] * 4
    assert model["conv_scales"].dtype == np.float64 and model["multipliers_q30"].dtype == np.int32
    output, hidden = accumulate_conv(model, _input(), hidden_codes=True)
    assert output.shape == (2, 19) and output.dtype == np.int32 and hidden.shape == (2, 200) and hidden.dtype == np.int8
    assert dequantize_conv_logits(model, output).dtype == np.float64
    header = tmp_path / "model.h"; write_c_header(model, header)
    assert "MODEL_W1[8][5][4]" in header.read_text(encoding="ascii")
    with pytest.raises(FileExistsError): write_c_header(model, header)
    bad = _input(); bad[0, 0, 3] = 1
    with pytest.raises(ValueError): accumulate_conv(model, bad)
    bad = _input(); bad[0, 0, 3] = 0; bad[0, 0, 0] = 1
    with pytest.raises(ValueError): accumulate_conv(model, bad)
    bad = _input(); bad[0, 0, 0] = -128
    with pytest.raises(ValueError): accumulate_conv(model, bad)
    broken = dict(model); broken["b1"] = np.full(8, np.iinfo(np.int32).max, dtype=np.int32)
    with pytest.raises(ValueError, match="bound"): accumulate_conv(broken, _input())


def test_loss_gradient_tuple_and_finite_difference_boundary():
    params = tuple(np.array(value, copy=True) for value in _params())
    x = _input(1).astype(np.float64) / 127.0; y = np.array([3], dtype=np.int64); weights = np.ones(1, dtype=np.float64)
    loss, gradients = loss_gradient(params, x, y, weights, 1e-4)
    assert np.isfinite(loss) and tuple(value.shape for value in gradients) == PARAM_SHAPES


def test_c_python_parity_trace_layout_and_malformed_rejection(tmp_path):
    compiler = shutil.which("cc")
    assert compiler, "a C compiler is required for waveform convolution qualification"
    model = quantize_conv(_params()); write_c_header(model, tmp_path / "model.h")
    source = Path(__file__).resolve().parents[1] / "src/autorole/models/wear_waveform_conv.c"; binary = tmp_path / "waveform"
    subprocess.run([compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path), str(source), "-o", str(binary)], check=True, timeout=10)
    q = _input(); input_path, output_path, trace_path = tmp_path / "input.bin", tmp_path / "output.bin", tmp_path / "trace.bin"
    input_path.write_bytes(q.tobytes()); subprocess.run([str(binary), str(input_path), str(output_path), str(trace_path)], check=True, timeout=10)
    expected, hidden = accumulate_conv(model, q, hidden_codes=True)
    assert np.array_equal(np.frombuffer(output_path.read_bytes(), dtype="<i4").reshape(2, 19), expected)
    trace = trace_path.read_bytes(); assert len(trace) == 2 * 300
    assert trace[:200] == hidden[0].tobytes() and struct.unpack_from("<3Q", trace, 276) == (4888, 219, 200)
    malformed = tmp_path / "malformed.bin"; malformed.write_bytes(q[:1].tobytes() + b"x")
    assert subprocess.run([str(binary), str(malformed), str(tmp_path / "malformed.out")], timeout=10).returncode != 0
