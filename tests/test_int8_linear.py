from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest

from autorole.models.int8_linear import accumulate, quantize_head, quantize_input, write_c_header


def test_quantizer_sign_scales_bias_and_header_transposition(tmp_path):
    theta = np.array([[1., -2., .5], [-.5, 0., 2.], [.25, -.5, .75]])
    model = quantize_head(theta)
    assert model["dimension"] == 2 and model["weight_scale"] == pytest.approx(2 / 127)
    assert model["bias"].tolist() == np.rint(theta[-1] / ((1 / 127) * (2 / 127))).astype(np.int32).tolist()
    header = tmp_path / "model.h"; write_c_header(model, header)
    assert "MODEL_WEIGHTS[3][MODEL_DIM]" in header.read_text()
    assert str(int(model["W"][0, 1])) in header.read_text()


def test_int32_accumulation_promotes_wide_190_dimension_and_rejects_bad_inputs():
    theta = np.vstack((np.full((190, 3), 1.), np.zeros((1, 3))))
    model = quantize_head(theta); qx = np.full((1, 190), 127, dtype=np.int8)
    assert accumulate(model, qx).dtype == np.int32
    assert accumulate(model, qx)[0, 0] == 190 * 127 * 127
    with pytest.raises(ValueError): accumulate(model, np.full((1, 190), -128, dtype=np.int8))
    with pytest.raises(ValueError): quantize_head(np.full((2, 3), np.nan))


def test_shape_bias_and_bound_failures():
    with pytest.raises(ValueError): quantize_head(np.zeros((3, 2)))
    model = quantize_head(np.zeros((2, 3))); model["bias"] = np.array([np.iinfo(np.int32).max, 0, 0], dtype=np.int32); model["W"][:] = 127
    with pytest.raises(ValueError, match="bound"): accumulate(model, np.zeros((1, 1), dtype=np.int8))
    tiny = np.nextafter(0., 1.)
    with pytest.raises(ValueError, match="scale"):
        quantize_head(np.array([[tiny, tiny, tiny], [0., 0., 0.]]))


@pytest.mark.skipif(shutil.which("cc") is None, reason="C compiler unavailable")
def test_c_reference_signed_parity_and_truncated_input(tmp_path):
    theta = np.array([[1., -1., .5], [.25, .5, -.5], [.1, -.2, .3]])
    model = quantize_head(theta); write_c_header(model, tmp_path / "model.h")
    source = Path(__file__).resolve().parents[1] / "src/autorole/models/int8_head.c"; binary = tmp_path / "head"
    compile_args = ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(tmp_path), str(source), "-o", str(binary)]
    subprocess.run(compile_args, check=True, timeout=10)
    qx = np.array([[5, 127], [-7, -127]], dtype=np.int8); inp = tmp_path / "input.bin"; inp.write_bytes(qx.tobytes())
    output = tmp_path / "output.bin"; subprocess.run([str(binary), str(inp), str(output)], check=True, timeout=10)
    assert np.array_equal(np.array(struct.unpack("<6i", output.read_bytes()), dtype=np.int32).reshape(2, 3), accumulate(model, qx))
    (tmp_path / "truncated.bin").write_bytes(b"\x01")
    assert subprocess.run([str(binary), str(tmp_path / "truncated.bin"), str(tmp_path / "bad.bin")], timeout=10).returncode != 0
    (tmp_path / "reserved.bin").write_bytes(b"\x80\x00")
    assert subprocess.run([str(binary), str(tmp_path / "reserved.bin"), str(tmp_path / "reserved.out")], timeout=10).returncode != 0
    assert subprocess.run([str(binary), str(inp), str(output)], timeout=10).returncode != 0
    bad = tmp_path / "bad"; bad.mkdir()
    (bad / "model.h").write_text("#include <stdint.h>\n#define MODEL_DIM 2\nstatic const int8_t MODEL_WEIGHTS[3][MODEL_DIM]={{127,127},{0,0},{0,0}};\nstatic const int32_t MODEL_BIAS[3]={2147483647,0,0};\n")
    bad_binary = bad / "head"; subprocess.run([*compile_args[:6], "-I", str(bad), str(source), "-o", str(bad_binary)], check=True, timeout=10)
    assert subprocess.run([str(bad_binary), str(inp), str(bad / "out")], timeout=10).returncode == 2
