"""Observed combined C gate ABI boundaries (intentionally narrow)."""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess
import weakref

import numpy as np
import pytest

from autorole.models.gas_gate import encode_features, export_gate
from autorole.models.gas_gate_execution import GateExecution, make_gate_execution
from autorole.models.gas_gate_execution import _Model, _Workspace, _Traffic
from autorole.models.gas_incremental import load_gas_incremental
from autorole.models.gas_kernel_buffers import BridgeBufferObserver


@pytest.fixture(scope="module")
def gate_library(tmp_path_factory):
    if shutil.which("cc") is None:
        pytest.skip("C compiler unavailable")
    root = Path(__file__).resolve().parents[1]
    target = tmp_path_factory.mktemp("gate_execution") / "libgas_gate.so"
    subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
                    str(root / "src/autorole/models/gas_incremental.c"), str(root / "src/autorole/models/gas_gate.c"),
                    "-o", str(target)], check=True, timeout=10)
    return load_gas_incremental(target)


def _model():
    return {"weights": [1, -2] + [0] * 28, "bias": 3,
            "output_scale": 1., "fit_logit_max_abs_accumulator": 254}


def test_actual_c_gate_reuses_boundary_features_strict_tie_and_typed_counts(gate_library):
    model, counter = _model(), {}
    runner = GateExecution(gate_library, model, 3, "DIRECT_CONTEXT_H1")
    cheap = np.array([-1, 1, 254] + [0] * 7, dtype=np.int32)
    probability = np.array([26, 255, 0] + [17] * 7, dtype=np.uint8)
    actual, full = runner.decide(cheap, probability, 4, 8, 21, counter)
    features = encode_features(cheap, probability, 4, 8, 254)
    assert int(actual) == 3 + int(features[0]) - 2 * int(features[1])
    assert full is False  # strict equality must remain cheap.
    assert counter["gate_macs"] == 30 and counter["gate_strict_threshold_comparisons"] == 1
    call = runner.calls[0]
    assert call["ordinal"] == 0 and call["tick"] == 21 and call["node"] == 8
    assert call["feature_codes_sha256"] == __import__("hashlib").sha256(features.tobytes()).hexdigest()
    assert set(call["payload_traffic"]) == {"model_read_bytes", "input_read_bytes", "workspace_read_bytes", "workspace_write_bytes", "output_write_bytes"}
    assert call["payload_traffic"]["workspace_write_bytes"] == 30


def test_gate_record_binds_nine_workspaces_model_threshold_and_actual_calls(gate_library):
    runner = GateExecution(gate_library, _model(), 3, "DIRECT_CONTEXT_H1")
    runner.decide(np.zeros(10, dtype=np.int32), np.zeros(10, dtype=np.uint8), 9, 0, 21)
    record = runner.record("a" * 64)
    assert record["reserved_workspace_bytes_total"] == 9 * 30
    assert record["model_threshold_binding"]["threshold"] == 3
    assert record["calls"][0]["accumulator"] == 3 and record["calls"][0]["choose_full"] is False
    assert record["ctypes_abi_sizes"] == {"gas_gate_model_sizeof": 44, "gas_gate_workspace_sizeof": 30,
                                            "gas_gate_traffic_sizeof": 40, "gas_gate_accumulator_sizeof": 4,
                                            "gas_gate_choice_sizeof": 1}


def test_missing_gate_symbols_preserves_old_kernel_only_fallback(gate_library):
    class Old:
        _cdll = object()
        def ensure_unchanged(self): raise AssertionError("must not hash unsupported library")
    assert make_gate_execution(Old(), _model(), 0, "DIRECT_CONTEXT_H1") is None
    assert make_gate_execution(gate_library, _model(), 0, "DIRECT_CONTEXT_H1") is not None


def test_raw_failure_keeps_outputs_and_traffic_while_workspace_is_scratch(gate_library):
    class Model(ct.Structure):
        _fields_ = [("weights", ct.c_int8 * 30), ("bias", ct.c_int32), ("fit_max_abs_accumulator", ct.c_int32), ("threshold", ct.c_int32)]
    class Workspace(ct.Structure): _fields_ = [("features", ct.c_int8 * 30)]
    model, workspace = Model(), Workspace()
    # Configure the concrete signature without executing a numerical gate call.
    GateExecution(gate_library, _model(), 0, "DIRECT_CONTEXT_H1")
    model.weights[:] = [-128] + [0] * 29; model.fit_max_abs_accumulator = 1
    cheap, probability = (ct.c_int32 * 10)(), (ct.c_uint8 * 10)()
    accumulator, choice = ct.c_int32(123), ct.c_uint8(7)
    traffic = (ct.c_uint64 * 5)(*range(5)); before = bytes(accumulator), bytes(choice), bytes(traffic)
    function = gate_library._cdll.gas_gate_execute_observed
    assert function(ct.cast(ct.byref(model), function.argtypes[0]), cheap, probability, 0, 0,
                    ct.cast(ct.byref(workspace), function.argtypes[5]), ct.byref(accumulator), ct.byref(choice),
                    ct.cast(traffic, function.argtypes[8])) == 0
    assert (bytes(accumulator), bytes(choice), bytes(traffic)) == before


def test_validation_rejects_bad_call_inputs_before_c_execution(gate_library):
    runner = GateExecution(gate_library, _model(), 0, "DIRECT_CONTEXT_H1")
    with pytest.raises(ValueError): runner.decide(np.zeros(9, dtype=np.int32), np.zeros(10, dtype=np.uint8), 0, 0, 21)
    with pytest.raises(ValueError): runner.decide(np.zeros(10, dtype=np.int32), np.zeros(10, dtype=np.uint8), 0, 9, 21)
    assert runner.calls == []


@pytest.mark.parametrize("strided", [False, True])
def test_gate_bridge_releases_copies_and_scalar_output_aliases(gate_library,monkeypatch,strided):
    runner=GateExecution(gate_library,_model(),3,"DIRECT_CONTEXT_H1")
    references=[];original_copy=np.copy;original_byref=ct.byref;original_record=BridgeBufferObserver.record
    def copy(value,**kwargs):
        result=original_copy(value,**kwargs);references.append(weakref.ref(result));return result
    def byref(value,*args):
        if type(value)in(ct.c_int32,ct.c_uint8):references.append(weakref.ref(value))
        return original_byref(value,*args)
    def record(observer):
        assert len(references)==4 and all(reference()is None for reference in references)
        return original_record(observer)
    monkeypatch.setattr(np,"copy",copy);monkeypatch.setattr(ct,"byref",byref)
    monkeypatch.setattr(BridgeBufferObserver,"record",record)
    scores=np.zeros(20 if strided else 10,dtype=np.int32)
    probabilities=np.zeros(20 if strided else 10,dtype=np.uint8)
    runner.decide(scores[::2]if strided else scores,probabilities[::2]if strided else probabilities,8,0,21)


@pytest.mark.parametrize("failure", ["null_model","null_traffic","overlap","node"])
def test_raw_region_and_node_guards_preserve_outputs(gate_library,failure):
    GateExecution(gate_library,_model(),0,"DIRECT_CONTEXT_H1")
    model,workspace=_Model(),_Workspace();model.fit_max_abs_accumulator=1
    cheap,probability=(ct.c_int32*10)(),(ct.c_uint8*10)()
    accumulator,choice,traffic=ct.c_int32(123),ct.c_uint8(7),_Traffic(1,2,3,4,5)
    before=bytes(model),bytes(accumulator),bytes(choice),bytes(traffic)
    args=[ct.byref(model),cheap,probability,0,0,ct.byref(workspace),ct.byref(accumulator),ct.byref(choice),ct.byref(traffic)]
    if failure=="null_model":args[0]=None
    elif failure=="null_traffic":args[8]=None
    elif failure=="overlap":args[6]=ct.cast(ct.byref(model,_Model.bias.offset),ct.POINTER(ct.c_int32))
    else:args[4]=9
    assert gate_library._cdll.gas_gate_execute_observed(*args)==0
    assert(bytes(model),bytes(accumulator),bytes(choice),bytes(traffic))==before
