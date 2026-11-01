"""Explicit ctypes bridge for the fixed 32/32/10 gas incremental C ABI.

Loading is opt-in: this module neither compiles nor searches for a library.
ctypes input/output copies and Python object retention are host bridge details,
not deployment-memory accounting.
Counters reproduce the reference's abstract primitive/array-traffic schedule;
extra C state scans, validation and telemetry are excluded. They are not
measured C memory accesses or a complete operation/cost vector.
"""
from __future__ import annotations

import ctypes as ct
import hashlib
from pathlib import Path
from typing import Mapping

import numpy as np

from .int8_incremental import _COUNTER_KEYS, _input_codes
from .int8_linear import _validated_model
from .int8_mlp import _validate


D, H, C = 32, 32, 10


class _Counters(ct.Structure):
    _fields_ = [(name, ct.c_uint64) for name in _COUNTER_KEYS]


class _AffineModel(ct.Structure):
    _fields_ = [("weights", (ct.c_int8 * C) * D), ("bias", ct.c_int32 * C)]


class _MLPModel(ct.Structure):
    _fields_ = [("w1", (ct.c_int8 * H) * D), ("b1", ct.c_int32 * H),
                ("w2", (ct.c_int8 * C) * H), ("b2", ct.c_int32 * C),
                ("hidden_multiplier_q30", ct.c_int32)]


class _AffineState(ct.Structure):
    _fields_ = [("last_input", ct.c_int8 * D), ("output", ct.c_int32 * C)]


class _MLPState(ct.Structure):
    _fields_ = [("last_input", ct.c_int8 * D), ("preactivation", ct.c_int32 * H),
                ("hidden", ct.c_int8 * H), ("output", ct.c_int32 * C)]


class _AffineWorkspace(ct.Structure):
    _fields_ = [("candidate_output", ct.c_int64 * C)]


class _MLPWorkspace(ct.Structure):
    _fields_ = [("candidate_preactivation", ct.c_int64 * H), ("candidate_hidden", ct.c_int8 * H),
                ("candidate_output", ct.c_int64 * C)]


def _copy_array(destination: object, source: np.ndarray) -> None:
    ct.memmove(ct.addressof(destination), source.ctypes.data, source.nbytes)


def _fixed_affine(model: Mapping[str, object]) -> _AffineModel:
    dimension, classes, weights, bias = _validated_model(model)
    if dimension != D or classes != C:
        raise ValueError("gas affine bridge requires dimension=32 and n_classes=10")
    result = _AffineModel()
    _copy_array(result.weights, np.ascontiguousarray(weights))
    _copy_array(result.bias, np.ascontiguousarray(bias))
    return result


def _fixed_mlp(model: Mapping[str, object]) -> _MLPModel:
    dimension, hidden, classes, w1, b1, w2, b2, multiplier = _validate(model)
    if (dimension, hidden, classes) != (D, H, C):
        raise ValueError("gas MLP bridge requires dimension=32, hidden=32, n_classes=10")
    result = _MLPModel()
    _copy_array(result.w1, np.ascontiguousarray(w1)); _copy_array(result.b1, np.ascontiguousarray(b1))
    _copy_array(result.w2, np.ascontiguousarray(w2)); _copy_array(result.b2, np.ascontiguousarray(b2))
    result.hidden_multiplier_q30 = multiplier
    return result


class _BaseKernel:
    def __init__(self, library: "GasIncrementalLibrary", model: object, *, telemetry: bool):
        self._library, self._model, self._telemetry = library, model, telemetry
        self._counters = _Counters() if telemetry else None

    @property
    def counters(self) -> dict[str, int]:
        if not self._telemetry:
            return {}
        assert self._counters is not None
        return {name: int(getattr(self._counters, name)) for name in _COUNTER_KEYS}

    @property
    def outputs(self) -> np.ndarray:
        return np.ctypeslib.as_array(self._state.output).copy()


class GasIncrementalAffine(_BaseKernel):
    dimension, n_classes = D, C
    def __init__(self, library: "GasIncrementalLibrary", model: Mapping[str, object], *, telemetry: bool = True):
        fixed = _fixed_affine(model)
        if not library._cdll.gas_inc_affine_validate_model(ct.byref(fixed)):
            raise ValueError("C gas affine model validation failed")
        super().__init__(library, fixed, telemetry=telemetry)
        self._state, self._workspace = _AffineState(), _AffineWorkspace()
        self.reset()

    def reset(self) -> None:
        self._library._cdll.gas_inc_affine_state_reset(ct.byref(self._state))
        if self._telemetry: self._library._cdll.gas_inc_affine_counters_reset(ct.byref(self._counters))

    def infer(self, q: object) -> np.ndarray:
        codes = np.ascontiguousarray(_input_codes(q, D)); output = (ct.c_int32 * C)()
        counters = ct.byref(self._counters) if self._telemetry else None
        if not self._library._cdll.gas_inc_affine_infer(ct.byref(self._model), ct.byref(self._state), ct.byref(self._workspace), counters,
                                                        codes.ctypes.data_as(ct.POINTER(ct.c_int8)), output):
            raise ValueError("C gas affine inference rejected input/model")
        return np.ctypeslib.as_array(output).copy()

    @property
    def state(self) -> dict[str, object]:
        last, output = (ct.c_int8 * D)(), (ct.c_int32 * C)()
        if not self._library._cdll.gas_inc_affine_state_snapshot(ct.byref(self._state), last, output): raise RuntimeError("C affine snapshot failed")
        return {"last_input": np.ctypeslib.as_array(last).copy(), "output": np.ctypeslib.as_array(output).copy(), "persistent_state_bytes": 72}


class GasIncrementalMLP(_BaseKernel):
    dimension, hidden, n_classes = D, H, C
    def __init__(self, library: "GasIncrementalLibrary", model: Mapping[str, object], *, telemetry: bool = True):
        fixed = _fixed_mlp(model)
        if not library._cdll.gas_inc_mlp_validate_model(ct.byref(fixed)):
            raise ValueError("C gas MLP model validation failed")
        super().__init__(library, fixed, telemetry=telemetry)
        self._state, self._workspace = _MLPState(), _MLPWorkspace()
        self.reset()

    def reset(self) -> None:
        self._library._cdll.gas_inc_mlp_state_reset(ct.byref(self._state))
        if self._telemetry: self._library._cdll.gas_inc_mlp_counters_reset(ct.byref(self._counters))

    def infer(self, q: object) -> np.ndarray:
        codes = np.ascontiguousarray(_input_codes(q, D)); output = (ct.c_int32 * C)()
        counters = ct.byref(self._counters) if self._telemetry else None
        if not self._library._cdll.gas_inc_mlp_infer(ct.byref(self._model), ct.byref(self._state), ct.byref(self._workspace), counters,
                                                     codes.ctypes.data_as(ct.POINTER(ct.c_int8)), output):
            raise ValueError("C gas MLP inference rejected input/model")
        return np.ctypeslib.as_array(output).copy()

    @property
    def state(self) -> dict[str, object]:
        last, pre, hidden, output = (ct.c_int8 * D)(), (ct.c_int32 * H)(), (ct.c_int8 * H)(), (ct.c_int32 * C)()
        if not self._library._cdll.gas_inc_mlp_state_snapshot(ct.byref(self._state), last, pre, hidden, output): raise RuntimeError("C MLP snapshot failed")
        return {"last_input": np.ctypeslib.as_array(last).copy(), "preactivation": np.ctypeslib.as_array(pre).copy(),
                "hidden": np.ctypeslib.as_array(hidden).copy(), "output": np.ctypeslib.as_array(output).copy(), "persistent_state_bytes": 232}


class GasIncrementalLibrary:
    """A loaded, caller-specified ABI library; no implicit build or lookup."""
    def __init__(self, path: str | Path):
        try:
            resolved = Path(path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError("gas incremental library path must name an existing file") from exc
        if not resolved.is_file():
            raise ValueError("gas incremental library path must name a file")
        self.path = resolved
        self.sha256 = self._file_sha256()
        self._cdll = ct.CDLL(str(resolved))
        self._configure(); self._verify_sizes()
        self.ensure_unchanged()

    def _file_sha256(self) -> str:
        return hashlib.sha256(self.path.read_bytes()).hexdigest()

    def ensure_unchanged(self) -> None:
        if self._file_sha256() != self.sha256:
            raise RuntimeError("gas incremental library changed after explicit load")

    def _configure(self) -> None:
        lib = self._cdll
        for name in ("gas_inc_affine_validate_model", "gas_inc_mlp_validate_model"):
            getattr(lib, name).argtypes = [ct.c_void_p]; getattr(lib, name).restype = ct.c_int
        for name in ("gas_inc_affine_state_reset", "gas_inc_mlp_state_reset", "gas_inc_affine_counters_reset", "gas_inc_mlp_counters_reset"):
            getattr(lib, name).argtypes = [ct.c_void_p]; getattr(lib, name).restype = None
        for name in ("gas_inc_affine_infer", "gas_inc_mlp_infer"):
            getattr(lib, name).argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]
            getattr(lib, name).restype = ct.c_int
        lib.gas_inc_affine_state_snapshot.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p]; lib.gas_inc_affine_state_snapshot.restype = ct.c_int
        lib.gas_inc_mlp_state_snapshot.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p]; lib.gas_inc_mlp_state_snapshot.restype = ct.c_int
        for name in ("gas_inc_affine_model_sizeof", "gas_inc_affine_state_sizeof", "gas_inc_affine_workspace_sizeof", "gas_inc_mlp_model_sizeof", "gas_inc_mlp_state_sizeof", "gas_inc_mlp_workspace_sizeof", "gas_inc_counters_sizeof", "gas_inc_input_sizeof", "gas_inc_output_sizeof", "gas_inc_affine_logical_state_bytes", "gas_inc_mlp_logical_state_bytes"):
            getattr(lib, name).argtypes = []; getattr(lib, name).restype = ct.c_size_t

    def _verify_sizes(self) -> None:
        pairs = (("gas_inc_affine_model_sizeof", _AffineModel), ("gas_inc_affine_state_sizeof", _AffineState), ("gas_inc_affine_workspace_sizeof", _AffineWorkspace),
                 ("gas_inc_mlp_model_sizeof", _MLPModel), ("gas_inc_mlp_state_sizeof", _MLPState), ("gas_inc_mlp_workspace_sizeof", _MLPWorkspace), ("gas_inc_counters_sizeof", _Counters))
        if any(getattr(self._cdll, name)() != ct.sizeof(kind) for name, kind in pairs) or self._cdll.gas_inc_input_sizeof() != D or self._cdll.gas_inc_output_sizeof() != 4 * C:
            raise RuntimeError("gas incremental C ABI layout mismatch")
        if self._cdll.gas_inc_affine_logical_state_bytes() != 72 or self._cdll.gas_inc_mlp_logical_state_bytes() != 232:
            raise RuntimeError("gas incremental C logical state contract mismatch")

    def affine(self, model: Mapping[str, object], *, telemetry: bool = True) -> GasIncrementalAffine:
        return GasIncrementalAffine(self, model, telemetry=telemetry)

    def mlp(self, model: Mapping[str, object], *, telemetry: bool = True) -> GasIncrementalMLP:
        return GasIncrementalMLP(self, model, telemetry=telemetry)

    IncrementalAffine = affine
    IncrementalMLP = mlp


def load_gas_incremental(path: str | Path) -> GasIncrementalLibrary:
    return GasIncrementalLibrary(path)


__all__ = ["GasIncrementalAffine", "GasIncrementalLibrary", "GasIncrementalMLP", "load_gas_incremental"]
