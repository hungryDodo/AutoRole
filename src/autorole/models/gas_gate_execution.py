"""Opt-in concrete C execution of the frozen integer gas gate.

This bridge only records successful C calls.  Its traffic is named typed
source-value payload traffic, rather than a claim about host RAM or CPU loads.
Constructor validation, NumPy/ctypes mechanics, scalar age/node arguments and
logical counter bookkeeping are deliberately outside that traffic scope.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
from collections.abc import Mapping, MutableMapping
from pathlib import Path

import numpy as np

from .gas_gate import FEATURES, LOGITS, _I32, _integer, _model
from .gas_initialization import append_group, event, record
from .gas_kernel_buffers import BridgeBufferObserver
from .gas_policy_accounting import add as _count


class _Model(ct.Structure):
    _fields_ = [("weights", ct.c_int8 * FEATURES), ("bias", ct.c_int32),
                ("fit_max_abs_accumulator", ct.c_int32), ("threshold", ct.c_int32)]


class _Workspace(ct.Structure):
    _fields_ = [("features", ct.c_int8 * FEATURES)]


class _Traffic(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in ("model_read_bytes", "input_read_bytes",
                "workspace_read_bytes", "workspace_write_bytes", "output_write_bytes")]


def _logical_model_snapshot(model: _Model) -> np.ndarray:
    """Actual 42 logical field bytes, deliberately excluding ctypes padding."""
    return np.frombuffer(
        np.ctypeslib.as_array(model.weights).tobytes()
        + np.asarray((model.bias, model.fit_max_abs_accumulator, model.threshold), dtype="<i4").tobytes(),
        dtype=np.uint8,
    )


_SYMBOLS = ("gas_gate_execute_observed", "gas_gate_model_sizeof", "gas_gate_workspace_sizeof",
            "gas_gate_traffic_sizeof", "gas_gate_accumulator_sizeof", "gas_gate_choice_sizeof")
_COUNTS = {"gate_feature_logit_multiplications": LOGITS, "gate_feature_logit_divisions": LOGITS,
           "gate_feature_logit_roundings": LOGITS, "gate_feature_logit_clamp_comparisons": 2 * LOGITS,
           "gate_feature_probability_multiplications": LOGITS, "gate_feature_probability_divisions": LOGITS,
           "gate_feature_probability_roundings": LOGITS, "gate_feature_probability_adds": LOGITS,
           "gate_feature_age_multiplications": 1, "gate_feature_age_divisions": 1,
           "gate_feature_age_roundings": 1, "gate_feature_age_clamp_comparisons": 1,
           "gate_feature_identity_comparisons": 9, "gate_feature_identity_writes": 9,
           "gate_macs": FEATURES, "gate_bias_adds": 1, "gate_strict_threshold_comparisons": 1}


def _library_ok(library: object) -> bool:
    return hasattr(library, "_cdll") and hasattr(library, "ensure_unchanged") and all(hasattr(library._cdll, name) for name in _SYMBOLS)


class GateExecution:
    """Nine caller-owned model/workspace instances for the observed C gate."""
    def __init__(self, library: object, model: Mapping[str, object], threshold: object, mode: object):
        if not _library_ok(library):
            raise ValueError("library lacks observed gas gate ABI")
        weights, bias, _, fit_maximum = _model(model)
        threshold = _integer(threshold, "threshold", _I32.min, _I32.max)
        library.ensure_unchanged()
        self.library, self.mode, self.calls = library, mode, []
        self._models, self._workspaces = [], []
        self._initialization_groups = []
        initialization_events = []
        for node in range(9):
            fixed = _Model()
            zero_snapshot = _logical_model_snapshot(fixed)
            ct.memmove(ct.addressof(fixed.weights), np.ascontiguousarray(weights).ctypes.data, FEATURES)
            fixed.bias, fixed.fit_max_abs_accumulator, fixed.threshold = bias, fit_maximum, threshold
            workspace = _Workspace()
            from .gas_joined_payloads import active
            joined=active()
            if joined is not None:joined.allocate('gate_workspace',ct.sizeof(workspace),'workspace',source_ref=dict(record='gate_workspace',node=node))
            self._models.append(fixed); self._workspaces.append(workspace)
            prefix = f"model[{node}]"
            initialization_events.extend((
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"{prefix}.logical_fields", "write", dtype="<u1", shape=(42,), value=zero_snapshot),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", "model_binding.weights_i8", "read", dtype="<i1", shape=(FEATURES,), value=weights),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"{prefix}.weights_i8", "write", dtype="<i1", shape=(FEATURES,), value=np.ctypeslib.as_array(fixed.weights)),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", "model_binding.bias_i32", "read", dtype="<i4", shape=(), value=bias),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"{prefix}.bias_i32", "write", dtype="<i4", shape=(), value=fixed.bias),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", "model_binding.fit_max_abs_accumulator_i32", "read", dtype="<i4", shape=(), value=fit_maximum),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"{prefix}.fit_max_abs_accumulator_i32", "write", dtype="<i4", shape=(), value=fixed.fit_max_abs_accumulator),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", "model_binding.threshold_i32", "read", dtype="<i4", shape=(), value=threshold),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"{prefix}.threshold_i32", "write", dtype="<i4", shape=(), value=fixed.threshold),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"workspace[{node}].features", "write", dtype="<i1", shape=(FEATURES,), value=np.ctypeslib.as_array(workspace.features)),
                event("src/autorole/models/gas_gate_execution.py", "GateExecution.__init__", f"{prefix}.ctypes_abi", "capacity", dtype="ctypes_abi", shape=(44,), byte_count=ct.sizeof(_Model)),
            ))
        append_group(self._initialization_groups, "GateExecution", "constructor", 0,
                     initialization_events)
        self.model_binding = {"weights_i8": [int(value) for value in weights],
                              "weights_sha256": hashlib.sha256(weights.tobytes()).hexdigest(),
                              "bias": bias, "fit_max_abs_accumulator": fit_maximum, "threshold": threshold}
        self._configure()

    def _configure(self) -> None:
        lib = self.library._cdll
        lib.gas_gate_execute_observed.argtypes = [ct.POINTER(_Model), ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint8),
            ct.c_uint32, ct.c_uint8, ct.POINTER(_Workspace), ct.POINTER(ct.c_int32), ct.POINTER(ct.c_uint8), ct.POINTER(_Traffic)]
        lib.gas_gate_execute_observed.restype = ct.c_int
        for name in _SYMBOLS[1:]:
            getattr(lib, name).argtypes = []; getattr(lib, name).restype = ct.c_size_t
        expected = {"gas_gate_model_sizeof": ct.sizeof(_Model), "gas_gate_workspace_sizeof": ct.sizeof(_Workspace),
                    "gas_gate_traffic_sizeof": ct.sizeof(_Traffic), "gas_gate_accumulator_sizeof": ct.sizeof(ct.c_int32),
                    "gas_gate_choice_sizeof": ct.sizeof(ct.c_uint8)}
        if any(getattr(lib, name)() != size for name, size in expected.items()):
            raise RuntimeError("gas gate C ABI layout mismatch")

    def decide(self, cheap_acc: object, prob_codes: object, age: object, node: object, tick: object,
               counters: MutableMapping[str, int] | None = None) -> tuple[np.int32, bool]:
        self.library.ensure_unchanged()
        scores, probabilities = np.asarray(cheap_acc), np.asarray(prob_codes)
        if scores.shape != (LOGITS,) or scores.dtype != np.int32:
            raise ValueError("C gate requires exact int32[10] cheap accumulators")
        if probabilities.shape != (LOGITS,) or probabilities.dtype != np.uint8:
            raise ValueError("C gate requires exact uint8[10] probability codes")
        age = _integer(age, "age", 0, 0xffffffff); node = _integer(node, "node", 0, 8)
        tick = _integer(tick, "tick", 0, 0xffffffff)
        observer = BridgeBufferObserver(dict(record='gate_call', ordinal=len(self.calls), tick=tick, node=node))
        observer.event("read", "caller_cheap_accumulators_i32", 4 * LOGITS,source_value=scores)
        cheap = np.copy(scores, order="C")
        observer.event("allocate", "gate_cheap_accumulators_i32", cheap.nbytes)
        observer.event("write", "gate_cheap_accumulators_i32", 4 * LOGITS)
        observer.event("read", "caller_probability_codes_u8", LOGITS,source_value=probabilities)
        probability = np.copy(probabilities, order="C")
        observer.event("allocate", "gate_probability_codes_u8", probability.nbytes)
        observer.event("write", "gate_probability_codes_u8", LOGITS)
        accumulator, choice, traffic = ct.c_int32(), ct.c_uint8(), _Traffic()
        observer.event("allocate", "gate_accumulator_i32", 4); observer.event("allocate", "gate_choice_u8", 1)
        arguments = (ct.byref(self._models[node]), cheap.ctypes.data_as(ct.POINTER(ct.c_int32)),
                     probability.ctypes.data_as(ct.POINTER(ct.c_uint8)), age, node, ct.byref(self._workspaces[node]),
                     ct.byref(accumulator), ct.byref(choice), ct.byref(traffic))
        if not self.library._cdll.gas_gate_execute_observed(*arguments):
            raise ValueError("C gas gate rejected input/model")
        del arguments
        observer.event("read", "gate_accumulator_i32", 4); observer.event("read", "gate_choice_u8", 1)
        output, selected = np.int32(accumulator.value), bool(choice.value)
        features = np.ctypeslib.as_array(self._workspaces[node].features).copy()
        observer.event("release", "gate_accumulator_i32", 4); observer.event("release", "gate_choice_u8", 1)
        del accumulator, choice
        observer.event("release", "gate_cheap_accumulators_i32", 4 * LOGITS)
        observer.event("release", "gate_probability_codes_u8", LOGITS)
        del cheap, probability
        bridge_record = observer.record()
        bridge_record["scope"] = "named C gate input copies and scalar output buffers; excludes returned scalar values, constructor/validation internals, Python/NumPy mechanics and physical RAM"
        _count(counters, **_COUNTS)
        self.calls.append({"ordinal": len(self.calls), "tick": tick, "node": node,
            "cheap_accumulators_i32": [int(value) for value in scores],
            "probability_codes_u8": [int(value) for value in probabilities], "age_u32": age,
            "cheap_accumulators_sha256": hashlib.sha256(scores.astype(np.int32, copy=False).tobytes()).hexdigest(),
            "probability_codes_sha256": hashlib.sha256(probabilities.astype(np.uint8, copy=False).tobytes()).hexdigest(),
            "input_codes_sha256": hashlib.sha256(scores.astype(np.int32, copy=False).tobytes() + probabilities.astype(np.uint8, copy=False).tobytes()).hexdigest(),
            "feature_codes_i8": [int(value) for value in features],
            "feature_codes_sha256": hashlib.sha256(features.tobytes()).hexdigest(), "accumulator": int(output), "choose_full": selected,
            "payload_traffic": {name: int(getattr(traffic, name)) for name, _ in _Traffic._fields_}, "bridge_buffers": bridge_record})
        return output, selected

    def record(self, input_feature_sha256: str) -> dict[str, object]:
        self.library.ensure_unchanged()
        cdll, path = self.library._cdll, Path(self.library.path)
        sizes = {name: int(getattr(cdll, name)()) for name in _SYMBOLS[1:]}
        return {"schema": "autorole.gas-gate-execution.v1", "backend": "c_gate30", "mode": self.mode,
                "input_feature_sha256": input_feature_sha256, "library": {"path": str(path), "sha256": self.library.sha256},
                "model_threshold_binding": dict(self.model_binding), "ctypes_abi_sizes": sizes, "calls": list(self.calls),
                "reserved_workspace_bytes_total": 9 * sizes["gas_gate_workspace_sizeof"],
                "scope": "successful concrete C gate calls, explicit C source-value payload accesses, named bridge copies and nine caller workspaces",
                "excludes": "constructor/Python model validation, scalar age/node/tick arguments, logical counters, telemetry, Python/NumPy/ctypes internals, compiler stack and physical RAM"}

    def initialization_record(self):
        return record("GateExecution", self._initialization_groups)


def make_gate_execution(library: object, model: Mapping[str, object], threshold: object, mode: object) -> GateExecution | None:
    """Return no backend for old kernel-only libraries; otherwise validate once."""
    if not _library_ok(library):
        return None
    return GateExecution(library, model, threshold, mode)


__all__ = ["GateExecution", "make_gate_execution"]
