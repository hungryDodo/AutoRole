"""Bounded discrete square-root Gaussian belief updates.

Prediction follows the SVD concatenation construction related to Schmidt et
al. (2024), section 3.2, equation 17.  This is a discrete truncation rule,
not that work's continuous-time DLRA process-noise generator.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RankBeliefStep:
    """Posterior low-rank Gaussian state and bounded-work shape metadata."""

    mean: np.ndarray
    factor: np.ndarray
    discarded_trace: float
    persistent_mean_factor_scalars: int
    prediction_workspace_dimensions: tuple[int, int]
    correction_workspace_dimensions: tuple[int, int]

    @property
    def workspace_dimensions(self) -> dict[str, tuple[int, int]]:
        """Shapes of the temporary concatenation and retained correction system."""
        return {
            "prediction_concatenation": self.prediction_workspace_dimensions,
            "correction_system": self.correction_workspace_dimensions,
        }


def _real_array(value: object, name: str, ndim: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{name} must be a real numeric array")
    try:
        array = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if array.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}-dimensional")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def _indices(value: object, states: int) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 1:
        raise ValueError("observation_indices must be a one-dimensional integer array")
    # Empty Python lists infer a floating dtype; with no elements there is no
    # non-integer index to reject.
    if raw.size == 0:
        return np.empty(0, dtype=np.intp)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.integer):
        raise ValueError("observation_indices must be a one-dimensional integer array")
    indices = np.asarray(raw, dtype=np.intp)
    if np.any(indices < 0) or np.any(indices >= states):
        raise ValueError("observation_indices contains an out-of-range state")
    if np.unique(indices).size != indices.size:
        raise ValueError("observation_indices must not contain duplicates")
    return indices


def _variance(value: object, observations: int) -> np.ndarray:
    raw = np.asarray(value)
    if np.iscomplexobj(raw) or raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError("measurement_variance must be real")
    try:
        variance = np.asarray(raw, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("measurement_variance must be real") from exc
    if variance.ndim == 0:
        if not np.isfinite(variance) or variance <= 0.0:
            raise ValueError("measurement_variance must be strictly positive and finite")
        return np.full(observations, float(variance))
    if variance.ndim != 1 or variance.shape != (observations,):
        raise ValueError("measurement_variance must be a scalar or match observations")
    if not np.isfinite(variance).all() or np.any(variance <= 0.0):
        raise ValueError("measurement_variance must be strictly positive and finite")
    return variance


def rank_belief_step(
    mean: object,
    posterior_factor: object,
    transition: object,
    process_factor: object,
    observation_indices: object,
    observed_values: object,
    measurement_variance: object,
    retained_rank: int,
) -> RankBeliefStep:
    """Predict then correct a Gaussian belief using only a retained subspace.

    ``posterior_factor`` and the returned ``factor`` represent covariance as
    ``S @ S.T``.  The correction never forms a state-by-state covariance.
    """
    state_mean = _real_array(mean, "mean", 1)
    states = state_mean.size
    if states == 0:
        raise ValueError("mean must not be empty")
    prior = _real_array(posterior_factor, "posterior_factor", 2)
    dynamics = _real_array(transition, "transition", 2)
    noise = _real_array(process_factor, "process_factor", 2)
    if prior.shape[0] != states or noise.shape[0] != states:
        raise ValueError("factors must have one row per state")
    if dynamics.shape != (states, states):
        raise ValueError("transition must have shape (d, d)")
    if isinstance(retained_rank, (bool, np.bool_)) or not isinstance(retained_rank, (int, np.integer)):
        raise ValueError("retained_rank must be an integer")
    retained_rank = int(retained_rank)
    if not 1 <= retained_rank <= states:
        raise ValueError("retained_rank must satisfy 1 <= retained_rank <= d")
    indices = _indices(observation_indices, states)
    values = _real_array(observed_values, "observed_values", 1)
    if values.shape != indices.shape:
        raise ValueError("observed_values must match observation_indices")
    variance = _variance(measurement_variance, indices.size)

    try:
        with np.errstate(over="raise", invalid="raise"):
            propagated_factor = dynamics @ prior
            predicted_mean = dynamics @ state_mean
            concatenated = np.concatenate((propagated_factor, noise), axis=1)
    except FloatingPointError as exc:
        raise ValueError("prediction produced non-finite values") from exc
    if not np.isfinite(predicted_mean).all() or not np.isfinite(concatenated).all():
        raise ValueError("prediction produced non-finite values")
    try:
        left, singular_values, _ = np.linalg.svd(concatenated, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("prediction SVD failed") from exc
    if not np.isfinite(left).all() or not np.isfinite(singular_values).all():
        raise ValueError("prediction SVD produced non-finite values")
    keep = min(retained_rank, singular_values.size)
    try:
        with np.errstate(over="raise", invalid="raise"):
            factor = left[:, :keep] * singular_values[:keep]
            discarded_trace = float(np.sum(np.square(singular_values[keep:])))
    except FloatingPointError as exc:
        raise ValueError("prediction truncation produced non-finite values") from exc
    if not np.isfinite(factor).all() or not np.isfinite(discarded_trace):
        raise ValueError("prediction truncation produced non-finite values")

    if indices.size:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                selected = factor[indices, :]
                weighted_selected = selected / variance[:, None]
                system = np.eye(keep) + selected.T @ weighted_selected
                innovation = (values - predicted_mean[indices]) / variance
                information = selected.T @ innovation
            if not np.isfinite(system).all() or not np.isfinite(information).all():
                raise ValueError("retained measurement system is not finite")
            lower = np.linalg.cholesky(system)
            with np.errstate(over="raise", invalid="raise"):
                mean_add = factor @ np.linalg.solve(system, information)
            # S L^-T is a square-root of S A^-1 S.T for A = L L.T.
            corrected_factor = np.linalg.solve(lower, factor.T).T
        except (FloatingPointError, np.linalg.LinAlgError) as exc:
            raise ValueError("retained measurement system factorization failed") from exc
        try:
            with np.errstate(over="raise", invalid="raise"):
                corrected_mean = predicted_mean + mean_add
        except FloatingPointError as exc:
            raise ValueError("belief update produced non-finite values") from exc
    else:
        corrected_mean = predicted_mean
        corrected_factor = factor
        system_shape = (keep, keep)
    if not np.isfinite(corrected_mean).all() or not np.isfinite(corrected_factor).all():
        raise ValueError("belief update produced non-finite values")
    return RankBeliefStep(
        mean=corrected_mean,
        factor=corrected_factor,
        discarded_trace=discarded_trace,
        persistent_mean_factor_scalars=int(corrected_mean.size + corrected_factor.size),
        prediction_workspace_dimensions=concatenated.shape,
        correction_workspace_dimensions=system.shape if indices.size else system_shape,
    )
