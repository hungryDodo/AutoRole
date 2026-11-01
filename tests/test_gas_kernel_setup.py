"""Direct constructor/reset setup observations; compile happens only in pytest."""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import weakref

import numpy as np
import pytest

from autorole.models.gas_incremental import load_gas_incremental


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    if shutil.which("cc") is None: pytest.skip("C compiler unavailable")
    root = Path(__file__).resolve().parents[1]
    output = tmp_path_factory.mktemp("gas_setup") / "libgas_incremental.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                    str(root / "src/autorole/models/gas_incremental.c"), "-o", str(output)], check=True, timeout=10)
    return load_gas_incremental(output)


def _affine():
    return {"W": np.zeros((32, 10), dtype=np.int8), "bias": np.arange(10, dtype=np.int32),
            "dimension": 32, "n_classes": 10, "input_scale": 1 / 127, "weight_scale": 1 / 127}


def _mlp():
    return {"W1": np.zeros((32, 32), dtype=np.int8), "b1": np.zeros(32, dtype=np.int32),
            "W2": np.zeros((32, 10), dtype=np.int8), "b2": np.arange(10, dtype=np.int32),
            "dimension": 32, "hidden": 32, "n_classes": 10, "w1_scale": 6., "output_scale": 1.,
            "hidden_multiplier_q30": 1 << 30}


@pytest.mark.parametrize("kind,model,reads,writes", [("affine", _affine, 360, 72), ("mlp", _mlp, 1516, 232)])
def test_constructor_traffic_snapshots_and_reset_record(library, kind, model, reads, writes):
    runner = getattr(library, kind)(model(), observe_payload=True)
    record = runner.setup_record()
    assert record is not None and record["origin"] == "constructor" and record["reset_index"] == 0
    assert record["c_payload_traffic"]["model_read_bytes"] == reads
    assert record["c_payload_traffic"]["state_write_bytes"] == writes
    assert all(record["c_payload_traffic"][key] == 0 for key in record["c_payload_traffic"] if key not in {"model_read_bytes", "state_write_bytes"})
    assert set(record["snapshots"]) == {"model_sha256", "state_sha256", "workspace_sha256", "model_field_sha256"}
    constructor = runner.setup_record(); runner.infer(np.zeros(32, dtype=np.int8)); runner.reset()
    assert runner.setup_record() == constructor
    reset = runner.reset_setup_records()[-1]
    assert reset["origin"] == "reset" and reset["reset_index"] == 1
    assert reset["c_payload_traffic"]["model_read_bytes"] == reads and reset["c_payload_traffic"]["state_write_bytes"] == writes
    assert runner.counters["invocations"] == 0


@pytest.mark.parametrize("kind,model", [("affine", _affine), ("mlp", _mlp)])
def test_setup_c_rejection_is_atomic(library, kind, model):
    runner = getattr(library, kind)(model())
    fn = getattr(library._cdll, f"gas_inc_{kind}_initialize_observed")
    state = bytes(runner._state); traffic = (ct.c_uint64 * 7)(*range(7)); before = bytes(traffic)
    assert fn(ct.byref(runner._model), ct.byref(runner._state), ct.byref(runner._state)) == 0
    assert bytes(runner._state) == state
    assert fn(None, ct.byref(runner._state), traffic) == 0
    assert bytes(traffic) == before


def test_strided_source_copy_releases_and_telemetry_off(library, monkeypatch):
    model = _affine(); backing = np.zeros((32, 20), dtype=np.int8); model["W"] = backing[:, ::2]
    original = np.ascontiguousarray; refs = []
    def contiguous(value):
        result = original(value)
        if result is not value: refs.append(weakref.ref(result))
        return result
    monkeypatch.setattr(np, "ascontiguousarray", contiguous)
    runner = library.affine(model, observe_payload=True, telemetry=False)
    assert any(event["component"] == "model_contiguous_weights" and event["op"] == "release" for event in runner.setup_record()["bridge_buffers"]["events"])
    assert refs and refs[0]() is None and runner.counters == {}


def test_setup_capability_fallback_uses_legacy_initialize(library, monkeypatch):
    monkeypatch.setattr(library, "supports_setup_traffic", False)
    runner = library.affine(_affine(), observe_payload=True)
    assert runner.setup_record() is None
    runner.infer(np.zeros(32, dtype=np.int8)); runner.reset()
    assert runner.reset_setup_records() == []
