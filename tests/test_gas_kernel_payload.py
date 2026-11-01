"""Payload-traffic ABI and bridge lifetime regression checks."""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import weakref

import numpy as np
import pytest

from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_training import export, initialize
from autorole.models.gas_kernel_buffers import BridgeBufferObserver


@pytest.fixture(scope="module")
def bridge(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("C compiler unavailable")
    root = Path(__file__).resolve().parents[1]
    library = tmp_path_factory.mktemp("gas_payload") / "libgas_incremental.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                    str(root / "src/autorole/models/gas_incremental.c"), "-o", str(library)], check=True, timeout=10)
    return load_gas_incremental(library)


def _models(seed=0):
    return export("cheap", initialize("cheap", seed)["params"]), export("full", initialize("full", seed)["params"])


@pytest.mark.parametrize("kind", ["affine", "mlp"])
def test_observed_payload_memo_and_rejection_are_atomic(bridge, kind):
    affine, mlp = _models(); runner = getattr(bridge, kind)(affine if kind == "affine" else mlp, observe_payload=True)
    q = np.zeros(32, dtype=np.int8)
    runner.infer(q); dense = runner.payload_traffic.copy(); dense_buffers = runner.bridge_buffers.copy()
    runner.infer(q); memo = runner.payload_traffic.copy()
    assert memo["caller_output_write_bytes"] == 40
    assert memo["workspace_read_bytes"] == memo["workspace_write_bytes"] == 0
    assert memo["model_read_bytes"] > 0 and dense["workspace_write_bytes"] > 0
    assert runner.bridge_buffers["end_bridge_owned_bytes"] == 0
    before_state, before_counters = bytes(runner._state), bytes(runner._counters)
    before_traffic, before_buffers = runner.payload_traffic.copy(), runner.bridge_buffers.copy()
    runner._counters.invocations = (1 << 64) - 1
    before_counters = bytes(runner._counters)
    changed = q.copy(); changed[0] = 1
    with pytest.raises(ValueError): runner.infer(changed)
    assert bytes(runner._state) == before_state and bytes(runner._counters) == before_counters
    assert runner.payload_traffic == before_traffic and runner.bridge_buffers == before_buffers
    assert dense_buffers["schema"] == "autorole.gas-bridge-buffers.v1"
    runner.reset()
    assert runner.payload_traffic is None and runner.bridge_buffers is None


@pytest.mark.parametrize("kind", ["affine", "mlp"])
def test_raw_observed_rejection_preserves_caller_output_and_traffic(bridge, kind):
    affine, mlp = _models(); runner = getattr(bridge, kind)(affine if kind == "affine" else mlp)
    output = (ct.c_int32 * 10)(*range(10)); output_before = bytes(output)
    traffic = (ct.c_uint64 * 7)(*range(7)); traffic_before = bytes(traffic)
    invalid = np.full(32, -128, dtype=np.int8)
    function = getattr(bridge._cdll, f"gas_inc_{kind}_infer_observed")
    assert function(ct.byref(runner._model), ct.byref(runner._state), ct.byref(runner._workspace),
                    ct.byref(runner._counters), invalid.ctypes.data_as(ct.POINTER(ct.c_int8)), output,
                    traffic) == 0
    assert bytes(output) == output_before and bytes(traffic) == traffic_before
    # Late rejection occurs after candidate workspace computation, before the
    # commit point; scratch may change but every externally committed region
    # must remain unchanged.
    valid = np.zeros(32, dtype=np.int8)
    runner._counters.invocations = (1 << 64) - 1
    state_before, counters_before = bytes(runner._state), bytes(runner._counters)
    assert function(ct.byref(runner._model), ct.byref(runner._state), ct.byref(runner._workspace),
                    ct.byref(runner._counters), valid.ctypes.data_as(ct.POINTER(ct.c_int8)), output,
                    traffic) == 0
    assert bytes(runner._state) == state_before and bytes(runner._counters) == counters_before
    assert bytes(output) == output_before and bytes(traffic) == traffic_before


def test_affine_delta_and_strided_bridge_copy(bridge):
    affine, _ = _models(1); runner = bridge.affine(affine, observe_payload=True)
    base = np.arange(64, dtype=np.int8); runner.infer(base[::2])
    assert any(event["component"] == "input_copy_i8" for event in runner.bridge_buffers["events"])
    dense = runner.payload_traffic.copy(); q = base[::2].copy(); q[0] += 1; runner.infer(q)
    delta = runner.payload_traffic
    assert delta["model_read_bytes"] < dense["model_read_bytes"]
    assert delta["workspace_read_bytes"] == dense["workspace_read_bytes"] == 80


def test_payload_traffic_abi_size_and_legacy_opt_in(bridge):
    assert bridge.supports_payload_traffic
    assert bridge._cdll.gas_inc_payload_traffic_sizeof() == 7 * ct.sizeof(ct.c_uint64)
    affine, _ = _models(2); ordinary = bridge.affine(affine)
    ordinary.infer(np.zeros(32, dtype=np.int8))
    assert ordinary.payload_traffic is None and ordinary.bridge_buffers is None


@pytest.mark.parametrize("kind", ["affine", "mlp"])
@pytest.mark.parametrize("strided", [False, True])
def test_bridge_declared_release_drops_ctypes_and_input_copy_aliases(bridge, monkeypatch, kind, strided):
    affine, mlp = _models()
    runner = getattr(bridge, kind)(affine if kind=="affine" else mlp, observe_payload=True)
    original_contiguous, original_array = np.ascontiguousarray, np.ctypeslib.as_array
    original_event = BridgeBufferObserver.event
    references = {}
    def contiguous(value):
        result = original_contiguous(value)
        if result is not value: references["input_copy"] = weakref.ref(result)
        return result
    def array(value, *args, **kwargs):
        if isinstance(value, ct.Array) and len(value)==10:
            references["C_output"] = weakref.ref(value)
        return original_array(value, *args, **kwargs)
    def event(observer, op, name, size):
        if op=="transfer":
            assert references["C_output"]() is None
            if strided: assert references["input_copy"]() is None
        return original_event(observer, op, name, size)
    monkeypatch.setattr(np, "ascontiguousarray", contiguous)
    monkeypatch.setattr(np.ctypeslib, "as_array", array)
    monkeypatch.setattr(BridgeBufferObserver, "event", event)
    backing = np.zeros(64 if strided else 32, dtype=np.int8)
    runner.infer(backing[::2] if strided else backing)
