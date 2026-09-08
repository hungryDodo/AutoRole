"""Observed-only AR2 residual and covariance primitives.

These helpers describe an observed multilevel AR2 residual, not a true latent
process innovation: it includes measurement and model error.  They support a
constant-step online diagnostic, not batch maximum-likelihood estimation, and
make no Gaussian-fidelity claim about the source data.
"""
from __future__ import annotations

import numpy as np

from autorole.data.indoor_spatial_received_covariance import (
    _selected_indices,
    _symmetric,
    _validate_psd,
)


def observed_ar2_residual(
    values: np.ndarray,
    report_mask: np.ndarray,
    coefficients: np.ndarray,
    time_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and AR2 increment residuals using four actual reports only.

    A node is eligible exactly when it reported at ``t-3`` through ``t``.  The
    returned residual is ``d_t - a1*d_(t-1) - a2*d_(t-2)`` with
    ``d_k = values[k] - values[k-1]``.  Availability is defined solely by the
    boolean mask; values in every other cell, including future cells, are not
    read.
    """
    source = np.asarray(values)
    mask = np.asarray(report_mask)
    if source.ndim != 2 or mask.shape != source.shape or mask.dtype != bool:
        raise ValueError("values and report_mask must be matching [time, node] arrays with a boolean mask")
    if not isinstance(time_index, (int, np.integer)) or isinstance(time_index, (bool, np.bool_)):
        raise ValueError("time_index must be an integer")
    step = int(time_index)
    if step < 0 or step >= source.shape[0]:
        raise ValueError("time_index is out of range")
    ar = np.asarray(coefficients, dtype=np.float64)
    if ar.shape != (2,) or not np.isfinite(ar).all():
        raise ValueError("coefficients must be two finite AR2 values")
    if step < 3:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.float64)

    rows = np.asarray((step, step - 1, step - 2, step - 3), dtype=np.intp)
    selected = np.flatnonzero(mask[rows].all(axis=0))
    if not len(selected):
        return selected, np.empty(0, dtype=np.float64)
    # Index only after mask selection: hidden and future placeholders are not inputs.
    reported = np.asarray(source[np.ix_(rows, selected)], dtype=np.float64)
    if not np.isfinite(reported).all():
        raise ValueError("actually reported values must be finite")
    # Match the train-fit residual's difference order, including cancellation.
    increments = reported[:-1] - reported[1:]
    residual = increments[0] - ar[0] * increments[1] - ar[1] * increments[2]
    return selected, residual


def conditional_observed_second_moment(
    Q: np.ndarray, selected: np.ndarray, observed: np.ndarray,
) -> np.ndarray:
    """Return ``E[z z.T | z[selected] = observed]`` for zero-mean ``z~N(0,Q)``.

    Singular observed covariance blocks use a Moore--Penrose solve only when
    the reported vector lies in that block's covariance support.  Otherwise a
    zero-probability observation is rejected instead of inventing a condition.
    """
    covariance = np.asarray(Q, dtype=np.float64)
    _validate_psd(covariance, "Q")
    nodes = covariance.shape[0]
    chosen = _selected_indices(selected, nodes)
    received = np.asarray(observed, dtype=np.float64)
    if received.shape != (len(chosen),) or not np.isfinite(received).all():
        raise ValueError("observed must be a finite vector matching selected nodes")
    if not len(chosen):
        return covariance.copy()

    observed_covariance = covariance[np.ix_(chosen, chosen)]
    inverse = np.linalg.pinv(observed_covariance)
    support_error = received - observed_covariance @ (inverse @ received)
    if not np.allclose(support_error, 0.0, rtol=1.0e-10, atol=1.0e-12 * max(1.0, np.linalg.norm(received))):
        raise ValueError("observed vector lies outside the covariance support")
    if len(chosen) == nodes:
        canonical = np.empty(nodes, dtype=np.float64)
        canonical[chosen] = received
        return np.outer(canonical, canonical)
    cross = covariance[:, chosen]
    mean = cross @ (inverse @ received)
    result = covariance - cross @ inverse @ covariance[chosen, :] + np.outer(mean, mean)
    result = _symmetric(result)
    # Conditioning fixes this block exactly; make that invariant explicit.
    result[np.ix_(chosen, chosen)] = np.outer(received, received)
    return result


__all__ = ["conditional_observed_second_moment", "observed_ar2_residual"]
