"""Exact stateful incremental execution for the repository INT8 references.

The counters in this module are logical primitive counts, not timing or energy
estimates.  ``macs`` includes multiply-accumulate operations; ``adds`` counts
the explicit bias additions on dense affine paths.  State byte counters count
only the persistent input/preactivation/hidden/output arrays (model reads and
the caller's input are deliberately outside this state accounting).

Arithmetic counters describe validated-input logical affine kernels, not every
Python/NumPy instruction. Input/model validation, overflow guard scans, branch
reductions and instrumentation are excluded. Requantization and clamp are
compound operations. State traffic counts persistent-array accesses, including
delta rereads and the returned output copy; it excludes model/input traffic.
"""
from __future__ import annotations

from typing import Mapping

import numpy as np

from .int8_linear import _validated_model
from .int8_mlp import _validate


_I32 = np.iinfo(np.int32)


_COUNTER_KEYS = (
    "invocations", "memoized_calls", "macs", "adds", "comparisons",
    "subtracts", "requantizations", "clamps", "state_read_bytes",
    "state_write_bytes", "input_changed_codes", "hidden_changed_codes",
    "dense_first_layer_calls", "delta_first_layer_calls",
    "dense_output_calls", "delta_output_calls", "persistent_state_bytes",
)


def _empty_counters(state_bytes: int) -> dict[str, int]:
    counters = {key: 0 for key in _COUNTER_KEYS}
    counters["persistent_state_bytes"] = state_bytes
    return counters


def _input_codes(q: object, dimension: int) -> np.ndarray:
    from .gas_validation_payloads import validation_scope
    with validation_scope('kernel_input_validation') as v:
        codes = v.asarray('codes', q)
        if codes.ndim != 1 or codes.shape != (dimension,) or codes.dtype != np.int8:
            raise ValueError("q must be [D] int8")
        if v.call('codes_any', 'any', v.call('codes_minus128', 'equal', codes, -128)):
            raise ValueError("q must not contain -128")
    return codes


class IncrementalAffine:
    """Incremental exact execution of a ``quantize_head`` affine model.

    ``infer(q)`` accepts one INT8 vector.  It compares every input code with
    the last *actual* invocation, returns a memoized output if none changed,
    and otherwise uses dense evaluation on a tie with the delta path.
    """

    def __init__(self, model: Mapping[str, object]):
        dimension, classes, weights, bias = _validated_model(model)
        self.dimension, self.n_classes = dimension, classes
        self._weights = weights.copy()
        self._bias = bias.copy()
        # -128 is an invalid caller code, so it is an exact no-extra-byte
        # first-call sentinel rather than an uncounted validity flag.
        self._last_input = np.full(dimension, -128, dtype=np.int8)
        self._output = np.zeros(classes, dtype=np.int32)
        self._state_bytes = dimension + 4 * classes
        self._counters = _empty_counters(self._state_bytes)

    @property
    def counters(self) -> dict[str, int]:
        """Lifetime logical counters, returned as a copy."""
        return dict(self._counters)

    @property
    def state(self) -> dict[str, object]:
        """A copy of the complete persistent execution state."""
        return {"last_input": self._last_input.copy(), "output": self._output.copy(),
                "persistent_state_bytes": self._state_bytes}

    @property
    def outputs(self) -> np.ndarray:
        """The cached INT32 output from the last actual invocation."""
        return self._output.copy()

    def reset(self) -> None:
        """Reset input/output state and lifetime counters."""
        self._last_input.fill(-128)
        self._output.fill(0)
        self._counters = _empty_counters(self._state_bytes)

    def infer(self, q: object) -> np.ndarray:
        codes = _input_codes(q, self.dimension)
        changed = codes != self._last_input
        changed_count = int(np.count_nonzero(changed))
        c = self._counters
        c["invocations"] += 1
        c["comparisons"] += self.dimension
        c["state_read_bytes"] += self.dimension
        c["input_changed_codes"] += changed_count
        if not changed_count:
            c["memoized_calls"] += 1
            c["state_read_bytes"] += 4 * self.n_classes
            return self.outputs

        if changed_count * self.n_classes < self.dimension * self.n_classes:
            delta = codes[changed].astype(np.int16) - self._last_input[changed].astype(np.int16)
            update = delta.astype(np.int64) @ self._weights[changed].astype(np.int64)
            output = self._output.astype(np.int64) + update
            c["delta_output_calls"] += 1
            c["macs"] += changed_count * self.n_classes
            c["subtracts"] += changed_count
            c["state_read_bytes"] += changed_count + 4 * self.n_classes
        else:
            output = codes.astype(np.int64) @ self._weights.astype(np.int64) + self._bias.astype(np.int64)
            c["dense_output_calls"] += 1
            c["macs"] += self.dimension * self.n_classes
            c["adds"] += self.n_classes
        if np.any(output < _I32.min) or np.any(output > _I32.max):
            raise ValueError("int32 accumulator bound exceeded")
        self._last_input[changed] = codes[changed]
        self._output[:] = output.astype(np.int32)
        c["state_write_bytes"] += changed_count + 4 * self.n_classes
        c["state_read_bytes"] += 4 * self.n_classes
        return self.outputs


class IncrementalMLP:
    """Exact incremental affine-ReLU6-affine execution for ``quantize_mlp``.

    The first layer's dense/delta choice uses only already-paid input-change
    comparisons.  Hidden codes are then requantized and compared before the
    second layer is selected.  Thus no future hidden-change lookahead is free.
    """

    def __init__(self, model: Mapping[str, object]):
        dimension, hidden, classes, w1, b1, w2, b2, multiplier = _validate(model)
        self.dimension, self.hidden, self.n_classes = dimension, hidden, classes
        self._w1, self._b1 = w1.copy(), b1.copy()
        self._w2, self._b2 = w2.copy(), b2.copy()
        self._multiplier = multiplier
        self._last_input = np.full(dimension, -128, dtype=np.int8)
        self._preactivation = np.zeros(hidden, dtype=np.int32)
        self._hidden = np.full(hidden, -128, dtype=np.int8)
        self._output = np.zeros(classes, dtype=np.int32)
        self._state_bytes = dimension + 5 * hidden + 4 * classes
        self._counters = _empty_counters(self._state_bytes)

    @property
    def counters(self) -> dict[str, int]:
        return dict(self._counters)

    @property
    def state(self) -> dict[str, object]:
        return {"last_input": self._last_input.copy(),
                "preactivation": self._preactivation.copy(),
                "hidden": self._hidden.copy(), "output": self._output.copy(),
                "persistent_state_bytes": self._state_bytes}

    @property
    def outputs(self) -> np.ndarray:
        return self._output.copy()

    def reset(self) -> None:
        self._last_input.fill(-128)
        self._preactivation.fill(0)
        self._hidden.fill(-128)
        self._output.fill(0)
        self._counters = _empty_counters(self._state_bytes)

    def infer(self, q: object) -> np.ndarray:
        codes = _input_codes(q, self.dimension)
        changed = codes != self._last_input
        changed_count = int(np.count_nonzero(changed))
        c = self._counters
        c["invocations"] += 1
        c["comparisons"] += self.dimension
        c["state_read_bytes"] += self.dimension
        c["input_changed_codes"] += changed_count
        if not changed_count:
            c["memoized_calls"] += 1
            c["state_read_bytes"] += 4 * self.n_classes
            return self.outputs

        if changed_count * self.hidden < self.dimension * self.hidden:
            delta = codes[changed].astype(np.int16) - self._last_input[changed].astype(np.int16)
            preactivation = self._preactivation.astype(np.int64) + delta.astype(np.int64) @ self._w1[changed].astype(np.int64)
            c["delta_first_layer_calls"] += 1
            c["macs"] += changed_count * self.hidden
            c["subtracts"] += changed_count
            c["state_read_bytes"] += changed_count + 4 * self.hidden
        else:
            preactivation = codes.astype(np.int64) @ self._w1.astype(np.int64) + self._b1.astype(np.int64)
            c["dense_first_layer_calls"] += 1
            c["macs"] += self.dimension * self.hidden
            c["adds"] += self.hidden
        if np.any(preactivation < _I32.min) or np.any(preactivation > _I32.max):
            raise ValueError("int32 accumulator bound exceeded")
        product = np.maximum(preactivation, 0) * np.int64(self._multiplier)
        hidden = np.clip((product + (1 << 29)) >> 30, 0, 127).astype(np.int8)
        hidden_changed = hidden != self._hidden
        hidden_changed_count = int(np.count_nonzero(hidden_changed))
        c["requantizations"] += self.hidden
        c["clamps"] += self.hidden
        c["comparisons"] += self.hidden
        c["hidden_changed_codes"] += hidden_changed_count
        c["state_read_bytes"] += self.hidden

        # Invalid -128 initial hidden codes make the already-paid comparison
        # find H changes on the first call, so the tie forces dense evaluation.
        if hidden_changed_count * self.n_classes < self.hidden * self.n_classes:
            delta_hidden = hidden[hidden_changed].astype(np.int16) - self._hidden[hidden_changed].astype(np.int16)
            output = self._output.astype(np.int64) + delta_hidden.astype(np.int64) @ self._w2[hidden_changed].astype(np.int64)
            c["delta_output_calls"] += 1
            c["macs"] += hidden_changed_count * self.n_classes
            c["subtracts"] += hidden_changed_count
            c["state_read_bytes"] += hidden_changed_count + 4 * self.n_classes
        else:
            output = hidden.astype(np.int64) @ self._w2.astype(np.int64) + self._b2.astype(np.int64)
            c["dense_output_calls"] += 1
            c["macs"] += self.hidden * self.n_classes
            c["adds"] += self.n_classes
        if np.any(output < _I32.min) or np.any(output > _I32.max):
            raise ValueError("int32 accumulator bound exceeded")
        self._last_input[changed] = codes[changed]
        self._preactivation[:] = preactivation.astype(np.int32)
        self._hidden[:] = hidden
        self._output[:] = output.astype(np.int32)
        c["state_write_bytes"] += changed_count + 5 * self.hidden + 4 * self.n_classes
        c["state_read_bytes"] += 4 * self.n_classes
        return self.outputs


# Explicit aliases make the intended INT8 boundary easy to discover at call sites.
Int8IncrementalAffine = IncrementalAffine
Int8IncrementalMLP = IncrementalMLP


__all__ = ["IncrementalAffine", "IncrementalMLP", "Int8IncrementalAffine", "Int8IncrementalMLP"]
