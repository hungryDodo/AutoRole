"""Received-data model weights; no hidden targets or model-parameter updates."""
from __future__ import annotations

import numpy as np


def predictive_log_density(mean, covariance, value) -> float:
    mean, covariance, value = np.asarray(mean), np.asarray(covariance), np.asarray(value)
    if (mean.ndim != 1 or value.shape != mean.shape or covariance.shape != (len(mean), len(mean))
            or not all(np.isfinite(x).all() for x in (mean, covariance, value))
            or not np.allclose(covariance, covariance.T, atol=1e-12, rtol=0)):
        raise ValueError('invalid predictive Gaussian inputs')
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as error:
        raise ValueError('predictive covariance is not positive definite') from error
    whitened = np.linalg.solve(factor, value - mean)
    return float(-.5 * (len(mean) * np.log(2 * np.pi) + 2 * np.log(np.diag(factor)).sum() + whitened @ whitened))


def model_weights(received_log_density, *, alpha: float, floor: float) -> np.ndarray:
    """Raftery et al eq17/19/20 model-weight adaptation with fixed expert parameters."""
    scores = np.asarray(received_log_density)
    if (scores.ndim != 2 or min(scores.shape) < 1 or scores.shape[1] < 2
            or not np.isfinite(scores).all() or not 0 < alpha <= 1 or not np.isfinite(floor) or floor < 0):
        raise ValueError('invalid model score matrix or weight parameters')
    log_probability = np.full(scores.shape[1], -np.log(scores.shape[1]))
    log_floor = np.log(floor) if floor else -np.inf
    weights = np.empty_like(scores, dtype=float)
    for step, score in enumerate(scores):
        log_prior = np.logaddexp(alpha * log_probability, log_floor)
        updated = log_prior + score
        normalizer = updated.max() + np.log(np.exp(updated - updated.max()).sum())
        log_probability = updated - normalizer
        weights[step] = np.exp(log_probability)
    weights.setflags(write=False)
    return weights


def mix_predictions(predictions, weights) -> np.ndarray:
    predictions, weights = np.asarray(predictions), np.asarray(weights)
    if (predictions.ndim != 3 or weights.shape != (len(predictions), predictions.shape[-1])
            or not np.isfinite(predictions).all() or not np.isfinite(weights).all()
            or np.any(weights < 0) or not np.allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)):
        raise ValueError('invalid expert predictions or probabilities')
    return np.einsum('tnk,tk->tn', predictions, weights)
