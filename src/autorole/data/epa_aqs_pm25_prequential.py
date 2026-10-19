"""Prequential full-versus-diagonal Gaussian point controls.

The pair has one public periodic acquisition path.  Its adaptive mixture is a
readout only: each expert conditions independently on the same paid samples,
and feedback compares only a selected, successful measurement with the
prediction made before that measurement was acquired.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Mapping

import numpy as np

from autorole.data.epa_aqs_pm25_history_estimators import point_readout
from autorole.data.epa_aqs_pm25_paid_history import PaidWindow, _integer, _readonly
from autorole.data.epa_aqs_pm25_partial_history import WindowReplay
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, condition_current, posterior_window,
)


_ARMS = ('full_covariance', 'diagonal_covariance')


@dataclass(frozen=True)
class PrequentialPair:
    """Matched point replays plus causal, long-memory feedback diagnostics.

    ``counts`` and ``cumulative_losses`` are snapshots after each hour.  Loss
    arm order is ``full_covariance``, then ``diagonal_covariance``.  The
    feedback accumulator deliberately lasts beyond the 24-hour decoder window
    and is reset by every call to :func:`replay_pair`.
    """
    runs: Mapping[str, WindowReplay]
    predictions: Mapping[str, np.ndarray]
    weights: np.ndarray
    counts: np.ndarray
    cumulative_losses: np.ndarray
    feedback_successes: np.ndarray
    feedback_losses: np.ndarray

    @property
    def feedback(self) -> Mapping[str, np.ndarray]:
        """Named diagnostics for report writers without changing core readouts."""
        return MappingProxyType({
            'successes': self.feedback_successes,
            'loss_sums': self.feedback_losses,
            'counts': self.counts,
            'cumulative_losses': self.cumulative_losses,
        })


def _point_run(attempted: np.ndarray, acquired: np.ndarray, means: np.ndarray) -> WindowReplay:
    """Use the production point adapter, retaining no uncertainty assertion."""
    zeros = np.zeros_like(means)
    node_scores = np.zeros_like(means)
    field_scores = np.zeros(len(means))
    gaussian = WindowReplay(*(_readonly(value) for value in (
        attempted, acquired, means, zeros, node_scores, field_scores)))
    return point_readout(gaussian)


def _stable_sigmoid(value: float) -> float:
    if value >= 0:
        return float(1. / (1. + np.exp(-value)))
    exp_value = float(np.exp(value))
    return exp_value / (1. + exp_value)


def replay_pair(raw_values: np.ndarray, model: GaussianWindowModel, *, budget: int = 4) -> PrequentialPair:
    """Replay one W=24 periodic paid path for full and diagonal experts.

    The hour ``t`` weight and both current-value predictions are frozen before
    reading the selected source cells.  Only finite selected cells are feedback;
    unselected source values never enter this function's state.
    """
    if np.iscomplexobj(raw_values):
        raise ValueError('pair replay needs real raw values')
    try:
        raw = np.asarray(raw_values, dtype=float)
    except (TypeError, ValueError) as error:
        raise ValueError('pair replay needs numeric raw values') from error
    nodes = len(model.mean)
    if (model.window != 24 or raw.ndim != 2 or raw.shape[0] == 0
            or raw.shape[1] != nodes or nodes < 2):
        raise ValueError('pair replay needs a nonempty real W=24 trace matching at least two model nodes')
    _integer(budget, 'budget', minimum=1)
    if budget > nodes:
        raise ValueError('invalid pair replay budget')

    diagonal = replace(model, spatial_covariance=np.diag(np.diag(model.spatial_covariance)))
    models = (model, diagonal)
    hours = len(raw)
    history = PaidWindow(nodes=nodes, budget=budget, window=24)
    attempted = np.zeros(raw.shape, dtype=bool)
    acquired = np.full(raw.shape, np.nan)
    means = np.empty((2, hours, nodes))
    predictions = np.empty((2, hours, nodes))
    weights = np.empty(hours)
    counts = np.empty((hours, nodes), dtype=int)
    cumulative_losses = np.empty((hours, 2, nodes))
    feedback_successes = np.empty(hours, dtype=int)
    feedback_losses = np.zeros((hours, 2))
    loss = np.zeros((2, nodes))
    count = np.zeros(nodes, dtype=int)
    variance = np.diag(model.spatial_covariance)

    for hour in range(hours):
        priors = tuple(posterior_window(candidate, history.view(), before_next=True)
                       for candidate in models)
        predictions[:, hour] = np.stack([prior.mean[nodes:] for prior in priors])
        # Equal-node averaging gives unseen nodes their required zero contribution.
        difference = (loss[0] - loss[1]) / np.maximum(1, count)
        weights[hour] = _stable_sigmoid(-float(difference.mean()))
        selected = tuple((budget * hour + offset) % nodes for offset in range(budget))
        observations = raw[hour, list(selected)]
        # One advance even when every paid attempt fails, so old samples expire.
        history.advance(hour, selected, observations)
        attempted[hour, list(selected)] = True
        acquired[hour, list(selected)] = observations
        posteriors = tuple(condition_current(candidate, prior, selected, observations)
                           for candidate, prior in zip(models, priors))
        means[:, hour] = np.stack([posterior.mean[:nodes] for posterior in posteriors])

        successful = np.isfinite(observations)
        feedback_successes[hour] = int(successful.sum())
        for local, node in enumerate(selected):
            if not successful[local]:
                continue
            residual = observations[local] - predictions[:, hour, node]
            increment = residual ** 2 / variance[node]
            if not np.isfinite(residual).all() or not np.isfinite(increment).all():
                raise ValueError('nonfinite prequential feedback loss')
            loss[:, node] += increment
            if not np.isfinite(loss).all():
                raise ValueError('nonfinite cumulative prequential feedback loss')
            feedback_losses[hour] += increment
            count[node] += 1
        counts[hour] = count
        cumulative_losses[hour] = loss

    readonly_attempted, readonly_acquired = _readonly(attempted), _readonly(acquired)
    point_runs = {
        arm: _point_run(readonly_attempted, readonly_acquired, means[index])
        for index, arm in enumerate(_ARMS)
    }
    point_predictions = {arm: _readonly(predictions[index]) for index, arm in enumerate(_ARMS)}
    return PrequentialPair(
        MappingProxyType(point_runs), MappingProxyType(point_predictions), _readonly(weights),
        _readonly(counts), _readonly(cumulative_losses), _readonly(feedback_successes),
        _readonly(feedback_losses),
    )


def mix_replay(pair: PrequentialPair, weights: float | np.ndarray) -> WindowReplay:
    """Return a point-only convex mixture without changing paid actions or cost."""
    full, diagonal = (pair.runs[arm] for arm in _ARMS)
    horizon = full.means.shape[0]
    supplied = np.asarray(weights, dtype=float)
    if supplied.ndim == 0:
        supplied = np.full(horizon, float(supplied))
    if (supplied.shape != (horizon,) or not np.isfinite(supplied).all()
            or np.any((supplied < 0) | (supplied > 1))):
        raise ValueError('mixture weights must be a finite scalar or one value per hour in [0, 1]')
    if (not np.array_equal(full.attempted, diagonal.attempted)
            or not np.array_equal(full.acquired, diagonal.acquired, equal_nan=True)):
        raise ValueError('pair arms must share the same paid acquisition path')
    means = supplied[:, None] * full.means + (1. - supplied[:, None]) * diagonal.means
    return _point_run(full.attempted, full.acquired, means)


def fit_static_weight(pair: PrequentialPair, target_means: np.ndarray, valid: np.ndarray) -> float:
    """Fit the constrained full-expert weight on explicitly valid training cells."""
    full, diagonal = (pair.runs[arm].means for arm in _ARMS)
    target = np.asarray(target_means, dtype=float)
    mask = np.asarray(valid)
    if (target.shape != full.shape or mask.shape != full.shape or mask.dtype != np.bool_
            or not np.isfinite(target[mask]).all()):
        raise ValueError('target means and valid mask must match the pair point grid')
    usable = mask & np.isfinite(target)
    if not usable.any():
        raise ValueError('static mixture fit needs at least one valid finite target')
    delta = (full - diagonal)[usable]
    residual = (target - diagonal)[usable]
    denominator = float(delta @ delta)
    if denominator == 0:
        return .5
    return float(np.clip((delta @ residual) / denominator, 0., 1.))
