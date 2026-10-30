"""Pure NumPy evaluation helpers for the frozen 19-class WEAR pilot.

This module deliberately contains no model, state, history, or training logic.
"""
from __future__ import annotations

import numpy as np


CLASSES = 19
NODES = 4
_FLOOR = 1e-12
_MODE_NAMES = ("FULL", "CHEAP")
_PREDICTOR_NAMES = (
    "local0", "local1", "local2", "local3", "coverage_weighted", "equal",
)


def _probabilities(values, *, ndim=None):
    """Validate finite, non-negative, normalized fixed-19 probabilities."""
    array = np.asarray(values, dtype=np.float64)
    if ((ndim is not None and array.ndim != ndim) or array.ndim < 2
            or array.shape[-1] != CLASSES or not np.isfinite(array).all()
            or np.any(array < 0.0)
            or not np.allclose(array.sum(axis=-1), 1.0, rtol=0.0, atol=1e-12)):
        raise ValueError("probabilities must be finite non-negative normalized fixed-19 rows")
    return array


def _labels(labels, rows):
    array = np.asarray(labels)
    if (array.ndim != 1 or array.shape[0] != rows
            or array.dtype.kind not in "iu" or np.any(array < 0)
            or np.any(array >= CLASSES)):
        raise ValueError("labels must be an integer vector of fixed-19 classes")
    return array.astype(np.int64, copy=False)


def stable_softmax(logits):
    """Return stable float64 probabilities for a two-dimensional 19-logit batch."""
    array = np.asarray(logits, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != CLASSES or not np.isfinite(array).all():
        raise ValueError("logits must be finite two-dimensional fixed-19 rows")
    shifted = array - np.max(array, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _coverage(coverage, probability_shape, *, features):
    array = np.asarray(coverage)
    expected = probability_shape[:-1] + (18,) if features else probability_shape[:-1]
    if array.shape != expected or array.dtype.kind not in "iu":
        raise ValueError("coverage must be aligned integer codes in [0, 127]")
    selected = array[..., 15] if features else array
    if np.any(selected < 0) or np.any(selected > 127):
        raise ValueError("coverage must be aligned integer codes in [0, 127]")
    return selected.astype(np.float64, copy=False)


def _weighted(probabilities, weights):
    total = weights.sum(axis=-1, keepdims=True)
    weighted = (probabilities * weights[..., :, None]).sum(axis=-2)
    uniform = np.full_like(weighted, 1.0 / CLASSES, dtype=np.float64)
    return np.divide(weighted, total, out=uniform, where=total > 0.0)


def coverage_fusion(probabilities, qcoverage):
    """Fuse four node posteriors using only frontend q-feature 15.

    All-zero weights intentionally produce the fixed uniform 19-class prior;
    rows are never filtered for unavailable or empty histories.
    """
    values = _probabilities(probabilities)
    if values.shape[-2] != NODES:
        raise ValueError("coverage fusion requires exactly four nodes")
    coverage = _coverage(qcoverage, values.shape, features=True)
    return _weighted(values, coverage)


def equal_fusion(probabilities):
    """Return the unweighted arithmetic mean of all four node posteriors."""
    values = _probabilities(probabilities)
    if values.shape[-2] != NODES:
        raise ValueError("equal fusion requires exactly four nodes")
    return values.mean(axis=-2)


def classifier_metrics(probabilities, labels):
    """Return JSON-safe fixed-19 classifier metrics for every supplied row."""
    values = _probabilities(probabilities, ndim=2)
    y = _labels(labels, values.shape[0])
    if not y.size:
        raise ValueError("at least one labelled row is required")
    prediction = np.argmax(values, axis=1)  # NumPy's first maximum resolves ties.
    confusion = np.zeros((CLASSES, CLASSES), dtype=np.int64)
    np.add.at(confusion, (y, prediction), 1)
    true_positive = np.diag(confusion).astype(np.float64)
    denominator = confusion.sum(axis=0) + confusion.sum(axis=1)
    f1 = np.divide(2.0 * true_positive, denominator,
                   out=np.zeros(CLASSES, dtype=np.float64), where=denominator > 0)
    selected = values[np.arange(y.size), y]
    nll = -np.log(np.maximum(selected, _FLOOR)).mean()
    one_hot = np.zeros_like(values)
    one_hot[np.arange(y.size), y] = 1.0
    return {
        "macro_f1": float(f1.mean()),
        "nll_nats": float(nll),
        "mean_brier_sum": float(np.square(values - one_hot).sum(axis=1).mean()),
        "accuracy": float((prediction == y).mean()),
        "class_counts": np.bincount(y, minlength=CLASSES).astype(int).tolist(),
        "confusion": confusion.astype(int).tolist(),
    }


def quantization_comparisons(float_probabilities, int8_probabilities, coverage, labels):
    """Return 12 JSON rows for two modes, six predictors, and both precisions.

    ``coverage`` is the already extracted q-feature-15 byte, aligned as
    ``[R, 2, 4]``.  It is used identically for both precision branches.
    """
    floating = _probabilities(float_probabilities)
    quantized = _probabilities(int8_probabilities)
    if (floating.shape != quantized.shape or floating.ndim != 4
            or floating.shape[1:3] != (len(_MODE_NAMES), NODES)):
        raise ValueError("probabilities must have shape [R, 2, 4, 19]")
    qcoverage = _coverage(coverage, floating.shape, features=False)
    y = _labels(labels, floating.shape[0])
    rows = []
    for mode_index, mode_name in enumerate(_MODE_NAMES):
        float_local = [floating[:, mode_index, node] for node in range(NODES)]
        int8_local = [quantized[:, mode_index, node] for node in range(NODES)]
        weights = qcoverage[:, mode_index]
        float_predictors = [*float_local, _weighted(floating[:, mode_index], weights),
                            equal_fusion(floating[:, mode_index])]
        int8_predictors = [*int8_local, _weighted(quantized[:, mode_index], weights),
                           equal_fusion(quantized[:, mode_index])]
        for name, float_values, int8_values in zip(
                _PREDICTOR_NAMES, float_predictors, int8_predictors):
            float_metrics = classifier_metrics(float_values, y)
            int8_metrics = classifier_metrics(int8_values, y)
            f1_loss = float_metrics["macro_f1"] - int8_metrics["macro_f1"]
            nll_increase = int8_metrics["nll_nats"] - float_metrics["nll_nats"]
            rows.append({
                "mode": mode_name, "predictor": name,
                "float": float_metrics, "int8": int8_metrics,
                "macro_f1_loss": float(f1_loss),
                "nll_increase_nats": float(nll_increase),
                "quantization_gate": {
                    "maximum_macro_f1_loss": 0.01,
                    "maximum_nll_increase_nats": 0.05,
                    "passed": bool(f1_loss <= 0.01 and nll_increase <= 0.05),
                },
            })
    return rows


__all__ = [
    "classifier_metrics", "coverage_fusion", "equal_fusion",
    "quantization_comparisons", "stable_softmax",
]
