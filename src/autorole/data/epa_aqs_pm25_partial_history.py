"""Shared acquisition/decoder replay and alarm calibration for the EPA successor.

No native loader or evaluation-year fitting is performed here. The caller owns
the recorded source/split boundary. A field score is a ranking score, not a
joint field-event probability.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import PaidWindow, _integer, _readonly
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, WindowPosterior, condition_current, posterior_window,
    select_information,
)


POLICIES = ('fit_static', 'public_periodic', 'fit_periodic', 'variance', 'threshold_brier', 'all_nodes')


def posterior_scores(posterior: WindowPosterior, *, threshold: float = 15.) -> np.ndarray:
    """Marginal latent rolling-mean exceedance probabilities, not native truth."""
    nodes = len(posterior.mean) // 2
    mean = posterior.mean[:nodes]
    variance = np.diag(posterior.covariance)[:nodes]
    if (not np.isfinite(threshold) or not np.isfinite(mean).all()
            or not np.isfinite(variance).all() or np.any(variance <= 0)):
        raise ValueError('invalid marginal Gaussian probability')
    return np.fromiter((.5 * math.erfc((threshold - m) / math.sqrt(2 * v))
                        for m, v in zip(mean, variance)), dtype=float, count=nodes)


@dataclass(frozen=True)
class WindowReplay:
    attempted: np.ndarray
    acquired: np.ndarray
    means: np.ndarray
    variances: np.ndarray
    node_scores: np.ndarray
    field_scores: np.ndarray

    @property
    def total_attempts(self) -> int:
        return int(self.attempted.sum())

    @property
    def total_successes(self) -> int:
        return int(np.isfinite(self.acquired).sum())


def replay_window_policy(
    raw_values: np.ndarray, model: GaussianWindowModel, *, policy: str,
    budget: int = 4, static_nodes: tuple[int, ...] | None = None,
    stride: int | None = None, phase: int = 0,
) -> WindowReplay:
    """Same predecision, acquisition and posterior path for all comparison arms."""
    raw = np.asarray(raw_values)
    nodes = len(model.mean)
    if raw.ndim != 2 or raw.shape[1] != nodes or not raw.shape[0] or nodes < 2:
        raise ValueError('replay needs a nonempty trace matching at least two model nodes')
    if policy not in POLICIES:
        raise ValueError('unknown window policy')
    history = PaidWindow(nodes=nodes, budget=budget, window=model.window)
    if policy == 'fit_static':
        if static_nodes is None:
            raise ValueError('static policy needs fit-selected nodes')
        static_nodes = history.checked_nodes(static_nodes)
    elif static_nodes is not None:
        raise ValueError('static nodes supplied to a nonstatic policy')
    if policy == 'fit_periodic':
        if stride is None:
            raise ValueError('fitted periodic policy needs a selected stride')
        _integer(stride, 'stride', minimum=1)
        _integer(phase, 'phase')
        if stride not in (1, budget) or phase >= nodes:
            raise ValueError('periodic plan outside specified family')
    elif stride is not None or phase != 0:
        raise ValueError('periodic parameters supplied to an unfitted policy')
    if policy == 'all_nodes' and budget != nodes:
        raise ValueError('all-node reference must charge N attempts')
    acquired = np.full(raw.shape, np.nan)
    attempted = np.zeros(raw.shape, dtype=bool)
    means, variances, probabilities = (np.empty(raw.shape) for _ in range(3))
    for hour in range(len(raw)):
        prior = posterior_window(model, history.view(), before_next=True)
        if policy == 'fit_static':
            selected = static_nodes
        elif policy in ('public_periodic', 'fit_periodic'):
            selected = tuple(((budget if stride is None else stride) * hour + phase + j) % nodes
                             for j in range(budget))
        elif policy == 'all_nodes':
            selected = tuple(range(nodes))
        else:
            selected = select_information(model, prior, budget=budget, objective=policy)
        observations = raw[hour, list(selected)]
        # Advance validates selected data before it can change the decoding state.
        history.advance(hour, selected, observations)
        posterior = condition_current(model, prior, selected, observations)
        acquired[hour, list(selected)] = observations
        attempted[hour, list(selected)] = True
        means[hour] = posterior.mean[:nodes]
        variances[hour] = np.diag(posterior.covariance)[:nodes]
        probabilities[hour] = posterior_scores(posterior)
    field_scores = np.partition(probabilities, nodes - 2, axis=1)[:, -2]
    return WindowReplay(*(_readonly(array) for array in (
        attempted, acquired, means, variances, probabilities, field_scores)))


def fit_alarm_threshold(scores: np.ndarray, event: np.ndarray, valid: np.ndarray) -> float:
    """Freeze a per-policy threshold at <=1% calibration negative-hour alarms.

    The exact order-statistic rule respects tied scores, including a no-alarm
    threshold above one. This makes no evaluation false-alarm guarantee.
    """
    score = np.asarray(scores, dtype=float)
    event, valid = np.asarray(event), np.asarray(valid)
    if (score.ndim != 1 or event.shape != score.shape or valid.shape != score.shape
            or event.dtype != np.bool_ or valid.dtype != np.bool_
            or not np.isfinite(score[valid]).all()
            or np.any((score[valid] < 0) | (score[valid] > 1))):
        raise ValueError('invalid alarm calibration rows')
    negatives = score[valid & ~event]
    if len(negatives) < 100:
        raise ValueError('need at least 100 valid calibration negatives')
    allowed = len(negatives) // 100
    descending = np.sort(negatives)[::-1]
    return float(np.nextafter(descending[allowed], np.inf))
