"""Received-only online adaptation of an identity random-walk process covariance.

The adaptation statistic conditions a process increment on the innovation that
was actually received at the current step.  It deliberately does not use
unreported current values, and its updated covariance is first used at the
following prediction step.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_patterns_reporting import _kalman_update


_PSD_ATOL = 1.0e-10


def _symmetric(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) * .5


def _validate_psd(matrix: np.ndarray, name: str) -> None:
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError(f'{name} must be a finite square covariance')
    scale = max(1.0, float(np.max(np.abs(np.diag(matrix)))))
    if (not np.allclose(matrix, matrix.T, rtol=0, atol=_PSD_ATOL * scale)
            or float(np.linalg.eigvalsh(_symmetric(matrix)).min()) < -_PSD_ATOL * scale):
        raise ValueError(f'{name} must be symmetric positive semidefinite')


def _project_psd(matrix: np.ndarray) -> np.ndarray:
    """Remove only round-off negative eigenvalues from a theoretical PSD update."""
    symmetric = _symmetric(matrix)
    values, vectors = np.linalg.eigh(symmetric)
    scale = max(1.0, float(np.max(np.abs(np.diag(symmetric)))))
    if values.min() < -_PSD_ATOL * scale:
        raise ValueError('conditional covariance update is not positive semidefinite')
    values = np.maximum(values, 0.0)
    return _symmetric((vectors * values) @ vectors.T)


def _selected_indices(selected: np.ndarray, nodes: int) -> np.ndarray:
    chosen = np.asarray(selected)
    if chosen.ndim != 1 or not np.issubdtype(chosen.dtype, np.integer):
        raise ValueError('selected nodes must be a one-dimensional integer roster')
    chosen = chosen.astype(np.intp, copy=False)
    if (np.any(chosen < 0) or np.any(chosen >= nodes)
            or len(np.unique(chosen)) != len(chosen)):
        raise ValueError('selected nodes must be unique and in range')
    return chosen


def conditional_increment_moment(
    P: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    selected: np.ndarray,
    innovation: np.ndarray,
) -> np.ndarray:
    """Return ``E[w w.T | innovation]`` for a received subset of an RW step.

    Here ``P`` is the posterior covariance before prediction, ``w ~ N(0, Q)``,
    and the received innovation has covariance
    ``V = (P + Q)[S,S] + diag(R[S])``.  This is a raw second moment, rather
    than only the conditional covariance, so it retains the innovation-driven
    outer-product term.
    """
    prior, process, noise = (np.asarray(value, dtype=np.float64) for value in (P, Q, R))
    _validate_psd(prior, 'P')
    _validate_psd(process, 'Q')
    nodes = prior.shape[0]
    if process.shape != (nodes, nodes) or noise.shape != (nodes,) or not np.isfinite(noise).all() or np.any(noise <= 0):
        raise ValueError('Q and R dimensions or values are invalid')
    chosen = _selected_indices(selected, nodes)
    received = np.asarray(innovation, dtype=np.float64)
    if received.shape != (len(chosen),) or not np.isfinite(received).all():
        raise ValueError('innovation must match the selected received nodes')
    if not len(chosen):
        return process.copy()
    cross = process[:, chosen]
    innovation_covariance = _symmetric(prior + process)[np.ix_(chosen, chosen)] + np.diag(noise[chosen])
    solved_cross = np.linalg.solve(innovation_covariance, cross.T)
    conditional_mean = cross @ np.linalg.solve(innovation_covariance, received)
    result = process - cross @ solved_cross + np.outer(conditional_mean, conditional_mean)
    return _symmetric(result)


def _validate_models(models_per_channel: Sequence[LinearFieldModel], nodes: int, channels: int) -> tuple[LinearFieldModel, ...]:
    if not isinstance(models_per_channel, Sequence) or len(models_per_channel) != channels:
        raise ValueError('models_per_channel must contain one model per value channel')
    models = tuple(models_per_channel)
    for model in models:
        if not isinstance(model, LinearFieldModel) or model.node_count != nodes or not model.fixed_random_walk:
            raise ValueError('adaptive received covariance requires one fixed random-walk LinearFieldModel per channel')
        if not np.array_equal(model.transition, np.eye(nodes)):
            raise ValueError('adaptive received covariance requires exact identity dynamics')
        _validate_psd(model.initial_covariance, 'model initial covariance')
        _validate_psd(model.process_covariance, 'model process covariance')
        if (model.measurement_variance.shape != (nodes,) or not np.isfinite(model.measurement_variance).all()
                or np.any(model.measurement_variance <= 0)):
            raise ValueError('model measurement variance is invalid')
    return models


def _variance_only_update(initial: np.ndarray, old: np.ndarray, moment: np.ndarray, gamma: float) -> np.ndarray:
    """Blend variances while retaining the initial covariance correlation form."""
    if gamma == 0:
        return old.copy()
    initial_diagonal = np.diag(initial)
    target = (1.0 - gamma) * np.diag(old) + gamma * np.diag(moment)
    # A PSD matrix with a zero diagonal has a zero row/column.  Keep that
    # invariant explicit instead of forming an undefined correlation there.
    zero = initial_diagonal <= _PSD_ATOL * max(1.0, float(initial_diagonal.max()))
    target[zero] = 0.0
    target = np.maximum(target, 0.0)
    scale = np.zeros_like(target)
    positive = ~zero
    scale[positive] = np.sqrt(target[positive] / initial_diagonal[positive])
    return _symmetric(initial * np.outer(scale, scale))


def exchangeable_covariance(covariance: np.ndarray) -> np.ndarray:
    """Project a positive-diagonal covariance onto exchangeable correlation.

    The covariance diagonal is retained exactly.  Its normalized correlation is
    replaced by the Frobenius projection onto ``(1-rho) I + rho 11.T``, where
    ``rho`` is the clipped mean off-diagonal correlation.  This is a covariance
    structure constraint, not a covariance MLE or an online EM update.
    """
    source = np.asarray(covariance, dtype=np.float64)
    _validate_psd(source, 'exchangeable covariance source')
    diagonal = np.diag(source)
    if np.any(diagonal <= 0):
        raise ValueError('exchangeable covariance requires positive diagonal entries')
    nodes = len(diagonal)
    if nodes == 1:
        return source.copy()
    scale = np.sqrt(diagonal)
    correlation = _symmetric(source / np.outer(scale, scale))
    rho = float(correlation[~np.eye(nodes, dtype=bool)].mean())
    rho = float(np.clip(rho, -1.0 / (nodes - 1), 1.0))
    exchangeable = np.full((nodes, nodes), rho, dtype=np.float64)
    np.fill_diagonal(exchangeable, 1.0)
    result = _symmetric(exchangeable * np.outer(scale, scale))
    np.fill_diagonal(result, diagonal)
    return result


def cross_covariance(diagonal_source: np.ndarray, correlation_source: np.ndarray) -> np.ndarray:
    """Cross two already-causal covariance states for attribution, without fitting.

    Both inputs must come from the same pre-decision time cut. This helper does
    not make offline or future-derived states legal. A full/variance comparison
    changes both marginals and correlations; this congruence separates them.
    """
    diagonal_source = np.asarray(diagonal_source, dtype=float)
    correlation_source = np.asarray(correlation_source, dtype=float)
    _validate_psd(diagonal_source, 'diagonal source')
    _validate_psd(correlation_source, 'correlation source')
    if diagonal_source.shape != correlation_source.shape:
        raise ValueError('crossed covariance dimensions differ')
    d, c = np.diag(diagonal_source), np.diag(correlation_source)
    if np.any(d <= 0) or np.any(c <= 0):
        raise ValueError('crossed correlation requires positive diagonal entries')
    scale = np.sqrt(d / c)
    return _symmetric(correlation_source * np.outer(scale, scale))


def _freeze_result(result: dict) -> dict:
    for value in result.values():
        if isinstance(value, dict):
            _freeze_result(value)
        elif isinstance(value, np.ndarray):
            value.setflags(write=False)
    return result


def replay_covariance_trajectory(values, models_per_channel, actions, q_history):
    """Replay a prescribed causal shadow trajectory using Q[t-1] at step t.

    q_history[t] denotes a statistic available AFTER receipt t. This function
    does not fit a covariance or turn a hindsight-derived trajectory causal.
    """
    x, mask, history = np.asarray(values, dtype=float), np.asarray(actions), np.asarray(q_history, dtype=float)
    if (x.ndim != 3 or len(x) < 3 or mask.shape != x.shape[:2] or mask.dtype != bool
            or not mask[0].all() or not mask[1:].any(axis=1).all()
            or not np.isfinite(x[mask]).all()
            or history.shape != (len(x), x.shape[1], x.shape[1], x.shape[2])):
        raise ValueError('invalid covariance trajectory stream')
    models = _validate_models(models_per_channel, x.shape[1], x.shape[2])
    state = x[0].copy()
    covariance = [model.initial_covariance.copy() for model in models]
    base = np.empty_like(x[1:])
    for t in range(1, len(x)):
        selected = np.flatnonzero(mask[t])
        for c, model in enumerate(models):
            q = history[t - 1, :, :, c]
            _validate_psd(q, 'pre-receipt process covariance')
            prediction = model.predict_mean(state[:, c])
            predicted_p = _symmetric(covariance[c] + q)
            state[:, c], covariance[c] = _kalman_update(prediction, predicted_p, selected,
                x[t, selected, c], model.measurement_variance[selected])
            state[selected, c] = x[t, selected, c]
        base[t - 1] = state
    base.setflags(write=False)
    return base


def adaptive_received(
    values: np.ndarray,
    models_per_channel: Sequence[LinearFieldModel],
    actions: np.ndarray,
    *,
    mode: str = 'fixed',
    gamma: float = 1.0 / 288,
    reporter_copy: str = 'state_and_output',
    innovation_diagnostics: bool = False,
) -> dict:
    """Decode a received stream while adapting only the next RW covariance.

    ``mode='full'`` convexly blends the received conditional increment moment.
    ``mode='variance_only'`` blends its diagonal while restoring the initial
    process-covariance correlation by diagonal congruence.
    ``mode='exchangeable'`` projects the newly blended covariance correlation
    onto its exchangeable family while retaining that blend's variances.
    ``fixed`` leaves process covariance untouched.  The returned ``base`` follows
    :func:`received_features`: reporters are copied exactly after Kalman
    assimilation, while the posterior covariance remains the Kalman update's
    unmodified covariance approximation. Opt-in ``reporter_copy='output_only'``
    instead retains the noisy posterior mean for recurrence and copies actual
    measurements only into the returned output. This does not fit a new noise
    model or establish which convention is more useful on native data.
    Optional innovation diagnostics observe the pre-assimilation received set
    without changing predictions or adaptation; they are descriptive, not fitted.
    """
    source = np.asarray(values, dtype=np.float64)
    mask = np.asarray(actions)
    if (source.ndim != 3 or len(source) < 3
            or mask.shape != source.shape[:2] or mask.dtype != bool
            or not mask[0].all() or not mask[1:].any(axis=1).all()
            or not np.isfinite(source[mask]).all()):
        raise ValueError('invalid received covariance stream')
    if mode not in ('fixed', 'variance_only', 'full', 'exchangeable'):
        raise ValueError('mode must be fixed, variance_only, full, or exchangeable')
    if reporter_copy not in ('state_and_output', 'output_only'):
        raise ValueError('reporter_copy must be state_and_output or output_only')
    if not isinstance(innovation_diagnostics, bool):
        raise ValueError('innovation_diagnostics must be bool')
    if not np.isscalar(gamma) or not np.isfinite(gamma) or not 0.0 <= float(gamma) <= 1.0:
        raise ValueError('gamma must be finite and in [0, 1]')
    rate = float(gamma)
    steps, nodes, channels = source.shape
    models = _validate_models(models_per_channel, nodes, channels)

    state = [source[0, :, channel].copy() for channel in range(channels)]
    covariance = [model.initial_covariance.copy() for model in models]
    initial_q = [model.process_covariance.copy() for model in models]
    process = [q.copy() for q in initial_q]
    base = np.empty((steps - 1, nodes, channels), dtype=np.float64)
    innovations = np.zeros((steps - 1, nodes, channels), dtype=np.float64)
    q_history = np.empty((steps, nodes, nodes, channels), dtype=np.float64)
    conditions = np.empty((steps - 1, channels), dtype=np.float64)
    moment_trace = np.empty((steps - 1, channels), dtype=np.float64)
    update_trace = np.empty((steps - 1, channels), dtype=np.float64)
    if innovation_diagnostics:
        standardized = np.full_like(innovations, np.nan)
        nis = np.empty((steps - 1, channels), dtype=np.float64)
    for channel, q in enumerate(process):
        q_history[0, :, :, channel] = q

    for step in range(1, steps):
        chosen = np.flatnonzero(mask[step])
        for channel, model in enumerate(models):
            # P is deliberately retained before prediction: y=x_prev+w+noise.
            previous_covariance = covariance[channel]
            predicted_state = model.predict_mean(state[channel])
            predicted_covariance = _symmetric(previous_covariance + process[channel])
            received = source[step, chosen, channel] - predicted_state[chosen]
            innovations[step - 1, chosen, channel] = received
            innovation_covariance = predicted_covariance[np.ix_(chosen, chosen)] + np.diag(model.measurement_variance[chosen])
            conditions[step - 1, channel] = np.linalg.cond(innovation_covariance)
            if innovation_diagnostics:
                standardized[step - 1, chosen, channel] = received / np.sqrt(np.diag(innovation_covariance))
                nis[step - 1, channel] = received @ np.linalg.solve(innovation_covariance, received)
            moment = conditional_increment_moment(previous_covariance, process[channel], model.measurement_variance,
                chosen, received)
            moment_trace[step - 1, channel] = float(np.trace(moment))

            state[channel], covariance[channel] = _kalman_update(predicted_state, predicted_covariance, chosen,
                source[step, chosen, channel], model.measurement_variance[chosen])
            # Legacy recurrence intentionally overwrites the noisy posterior mean.
            # The alternative keeps mean/P consistent, while output remains exact.
            if reporter_copy == 'state_and_output':
                state[channel][chosen] = source[step, chosen, channel]
            base[step - 1, :, channel] = state[channel]
            base[step - 1, chosen, channel] = source[step, chosen, channel]

            old = process[channel]
            if mode == 'fixed' or rate == 0:
                updated = old.copy()
            elif mode == 'full':
                updated = _project_psd((1.0 - rate) * old + rate * moment)
            elif mode == 'exchangeable':
                updated = exchangeable_covariance(_project_psd((1.0 - rate) * old + rate * moment))
            else:
                updated = _variance_only_update(initial_q[channel], old, moment, rate)
            process[channel] = updated
            update_trace[step - 1, channel] = float(np.trace(updated) - np.trace(old))
            q_history[step, :, :, channel] = updated

    extra = {}
    if innovation_diagnostics:
        from autorole.data.indoor_spatial_innovation_diagnostics import summarize_innovations
        extra['innovation_calibration'] = summarize_innovations(standardized, mask[1:], nis)
    return _freeze_result({'base': base, 'q_history': q_history, 'innovation': innovations,
        'mask': mask[1:].copy(), 'diagnostics': {'mode': mode, 'gamma': rate,
            **extra,
            **({'reporter_copy': reporter_copy} if reporter_copy == 'output_only' else {}),
            'innovation_condition_number': conditions, 'conditional_moment_trace': moment_trace,
            'process_trace_update': update_trace}})


__all__ = ('adaptive_received', 'conditional_increment_moment', 'cross_covariance',
           'exchangeable_covariance', 'replay_covariance_trajectory')
