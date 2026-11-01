"""Differential ctypes tests; compilation occurs only in this test fixture."""
from pathlib import Path
import ctypes as ct
import shutil
import subprocess

import numpy as np
import pytest

from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.int8_incremental import IncrementalAffine, IncrementalMLP
from autorole.models.int8_linear import accumulate
from autorole.models.int8_mlp import accumulate_mlp
from autorole.models.gas_training import export, initialize


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    if shutil.which("cc") is None: pytest.skip("C compiler unavailable")
    root, library = Path(__file__).resolve().parents[1], tmp_path_factory.mktemp("inc") / "libgas_incremental.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                    str(root / "src/autorole/models/gas_incremental.c"), "-o", str(library)], check=True, timeout=10)
    return load_gas_incremental(library)


def _models(seed): return export("cheap", initialize("cheap", seed)["params"]), export("full", initialize("full", seed)["params"])


def _same(reference, candidate):
    np.testing.assert_array_equal(reference.outputs, candidate.outputs); assert reference.counters == candidate.counters
    for key, value in reference.state.items():
        if isinstance(value, np.ndarray): np.testing.assert_array_equal(value, candidate.state[key])
        else: assert value == candidate.state[key]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_generated_models_match_per_invocation_state_counters_and_dense_oracle(bridge, seed):
    affine, mlp = _models(seed); rng = np.random.default_rng(seed + 100)
    q0 = rng.integers(-127, 128, 32, dtype=np.int16).astype(np.int8)
    sequence, current = [], q0.copy()
    for index in range(52):
        # Repeated calls, one-code deltas, whole-vector changes, and irregular
        # source-frame gaps are represented only by the next delivered code.
        if index % 4 == 1:
            current = current.copy(); current[(3 * index) % 32] = np.int8(0 if current[(3 * index) % 32] else 1)
        elif index % 4 == 2:
            current = np.where(current == 127, -127, current + 1).astype(np.int8)
        elif index % 4 == 3:
            current = rng.integers(-127, 128, 32, dtype=np.int16).astype(np.int8)
        sequence.append(current.copy())
    for model, py, make, dense in ((affine, IncrementalAffine, bridge.affine, lambda q: accumulate(affine, q[None])[0]),
                                   (mlp, IncrementalMLP, bridge.mlp, lambda q: accumulate_mlp(mlp, q[None])[0])):
        reference, candidate = py(model), make(model)
        for q in sequence:
            np.testing.assert_array_equal(reference.infer(q), dense(q)); np.testing.assert_array_equal(candidate.infer(q), dense(q)); _same(reference, candidate)


def test_strided_input_atomic_rejection_and_optional_telemetry(bridge):
    affine, _ = _models(0); candidate, reference = bridge.affine(affine), IncrementalAffine(affine)
    base = np.arange(64, dtype=np.int8); strided = base[::2]
    np.testing.assert_array_equal(candidate.infer(strided), reference.infer(strided)); _same(reference, candidate)
    state, counters = candidate.state, candidate.counters
    with pytest.raises(ValueError): candidate.infer(np.full(32, -128, dtype=np.int8))
    assert candidate.counters == counters
    np.testing.assert_array_equal(candidate.state["output"], state["output"])
    silent = bridge.affine(affine, telemetry=False)
    np.testing.assert_array_equal(silent.infer(strided), reference.outputs)
    assert silent.counters == {}


def test_fixed_dimensions_and_logical_state_sizes(bridge):
    affine, mlp = _models(1)
    bad = dict(affine); bad["W"] = np.zeros((31, 10), dtype=np.int8); bad["dimension"] = 31
    with pytest.raises(ValueError): bridge.affine(bad)
    bad = dict(mlp); bad["hidden"] = 31
    with pytest.raises(ValueError): bridge.mlp(bad)
    assert bridge._cdll.gas_inc_affine_logical_state_bytes() == 72
    assert bridge._cdll.gas_inc_mlp_logical_state_bytes() == 232


@pytest.mark.parametrize("kind", ["affine", "mlp"])
def test_late_counter_overflow_preserves_state_counters_and_caller_output(bridge, kind):
    affine, mlp = _models(0)
    runner = getattr(bridge, kind)(affine if kind == "affine" else mlp)
    q = np.zeros(32, dtype=np.int8)
    runner.infer(q)
    runner._counters.state_write_bytes = (1 << 64) - 1
    state_before = bytes(runner._state)
    counters_before = bytes(runner._counters)
    output = (ct.c_int32 * 10)(*range(10))
    output_before = bytes(output)
    q[0] = 1
    result = getattr(bridge._cdll, f"gas_inc_{kind}_infer")(
        ct.byref(runner._model), ct.byref(runner._state), ct.byref(runner._workspace),
        ct.byref(runner._counters), q.ctypes.data_as(ct.POINTER(ct.c_int8)), output)
    assert result == 0
    assert bytes(runner._state) == state_before
    assert bytes(runner._counters) == counters_before
    assert bytes(output) == output_before


def test_zero_and_clipped_hidden_models_reset_exactly(bridge):
    _, model = _models(2); q = np.full(32, 127, dtype=np.int8)
    for bias in (0, np.iinfo(np.int32).max // 2):
        altered = dict(model); altered["W1"] = np.zeros((32, 32), dtype=np.int8)
        altered["b1"] = np.full(32, bias, dtype=np.int32)
        reference, candidate = IncrementalMLP(altered), bridge.mlp(altered)
        np.testing.assert_array_equal(reference.infer(q), candidate.infer(q)); _same(reference, candidate)
        expected = 0 if bias == 0 else 127
        assert np.all(candidate.state["hidden"] == expected)
        candidate.reset(); reference.reset(); _same(reference, candidate)


def test_explicit_loader_resolves_existing_file_only(bridge, tmp_path):
    assert bridge.path.is_absolute() and bridge.path.is_file()
    with pytest.raises(ValueError): load_gas_incremental(tmp_path / "missing.so")
    with pytest.raises(ValueError): load_gas_incremental(tmp_path)
