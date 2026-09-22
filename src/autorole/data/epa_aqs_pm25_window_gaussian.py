"""Fit-only separable Gaussian baseline for paid partial-window monitoring.

K((t,i),(s,j)) = rho**abs(t-s) * C[i,j]. This is a stationary empirical
prior, not evidence that native pollution is Gaussian or that geometry is radio.
Conditioning predicts the COMPLETE calendar-window latent mean, not the raw
18-of-24 missingness-dependent evaluator label. Calibration/task mismatch must
be evaluated separately. No hidden native availability enters this model.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import PaidView, _integer, _readonly


@dataclass(frozen=True)
class GaussianWindowModel:
    mean: np.ndarray
    spatial_covariance: np.ndarray
    rho: float
    window: int = 24
    nugget_fraction: float = 1e-6

    def __post_init__(self) -> None:
        if np.iscomplexobj(self.mean) or np.iscomplexobj(self.spatial_covariance):
            raise ValueError('prior must be real')
        mean = np.asarray(self.mean, dtype=float)
        covariance = np.asarray(self.spatial_covariance, dtype=float)
        _integer(self.window, 'window', minimum=1)
        if (mean.ndim != 1 or not len(mean) or covariance.shape != (len(mean), len(mean))
                or not np.isfinite(mean).all() or not np.isfinite(covariance).all()
                or not np.isfinite(self.rho) or abs(self.rho) >= 1
                or not np.isfinite(self.nugget_fraction) or self.nugget_fraction <= 0
                or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-12)
                or np.linalg.eigvalsh(covariance).min() <= 0):
            raise ValueError('invalid stationary Gaussian window prior')
        object.__setattr__(self, 'mean', _readonly(mean))
        object.__setattr__(self, 'spatial_covariance', _readonly(covariance))

    @property
    def measurement_nugget(self) -> np.ndarray:
        # Numerical regularization, NOT measured sensor noise or a radio model.
        return np.diag(self.spatial_covariance) * self.nugget_fraction


def fit_window_model(values: np.ndarray, *, window: int = 24) -> GaussianWindowModel:
    """Fit on the caller's training slice only; no labels/validation arguments.

    Pairwise standardized products with missing observations are projected to a
    positive correlation matrix and shrunk 10% to identity. A single pooled AR1
    rho preserves separability. Constant channels use a fixed 1e-6 variance floor.
    These are predeclared modeling choices, not evaluation-tuned hyperparameters.
    """
    if np.iscomplexobj(values):
        raise ValueError('fit values must be real')
    raw = np.asarray(values, dtype=float)
    if raw.ndim != 2 or not raw.shape[1] or np.isinf(raw).any():
        raise ValueError('fit values must be an hourly real matrix with NaN missingness')
    known = np.isfinite(raw)
    if np.any(known.sum(axis=0) < 48):
        raise ValueError('each fit node needs at least 48 observed hours')
    mean = np.nanmean(raw, axis=0)
    variance = np.maximum(np.nanmean((raw - mean) ** 2, axis=0), 1e-6)
    standardized = np.where(known, (raw - mean) / np.sqrt(variance), 0.)
    counts = known.astype(float).T @ known.astype(float)
    if np.any(counts < 24):
        raise ValueError('each fit node pair needs at least 24 common hours')
    correlation = standardized.T @ standardized / counts
    np.fill_diagonal(correlation, 1.)
    eigenvalues, vectors = np.linalg.eigh((correlation + correlation.T) / 2)
    positive = (vectors * np.maximum(eigenvalues, 1e-6)) @ vectors.T
    scale = np.sqrt(np.diag(positive))
    correlation = positive / scale[:, None] / scale[None, :]
    correlation = .9 * correlation + .1 * np.eye(raw.shape[1])
    paired = known[:-1] & known[1:]
    if np.any(paired.sum(axis=0) < 24):
        raise ValueError('each fit node needs at least 24 consecutive pairs')
    left, right = standardized[:-1][paired], standardized[1:][paired]
    denominator = float(left @ left)
    rho = float(np.clip(left @ right / denominator, -.99, .99)) if denominator else 0.
    covariance = correlation * np.sqrt(variance[:, None] * variance[None, :])
    return GaussianWindowModel(mean, covariance, rho, window)


@dataclass(frozen=True)
class WindowPosterior:
    """Joint order: N calendar-window averages, then N current-hour values."""
    mean: np.ndarray
    covariance: np.ndarray


def posterior_window(
    model: GaussianWindowModel, view: PaidView, *, before_next: bool = False,
) -> WindowPosterior:
    """Condition solely on successful paid observations within the target window.

    At a decision cut, discard the expiring oldest hour and append one unknown
    current row. Thus the prior and after-acquisition decoder use the same target
    and conditioning history, including when acquisition fails.
    """
    nodes, window = len(model.mean), model.window
    if (view.values.shape != (window, nodes) or view.attempted.shape != view.values.shape
            or view.attempted.dtype != np.bool_
            or view.hours.shape != (window,) or np.any(np.diff(view.hours) != 1)
            or np.iscomplexobj(view.values) or np.isinf(view.values).any()
            or np.any(np.isfinite(view.values) & ~view.attempted)
            or np.any(view.attempted[view.hours < 0])):
        raise ValueError('invalid paid window or unacquired finite observation')
    values = view.values
    if before_next:
        values = np.vstack([values[1:], np.full((1, nodes), np.nan)])
    times, origins = np.nonzero(np.isfinite(values))
    axis = np.arange(window)
    temporal = model.rho ** np.abs(axis[:, None] - axis[None, :])
    spatial = model.spatial_covariance
    rolling_factor = float(temporal.mean())
    current_factor = float(temporal[-1].mean())
    covariance = np.block([[rolling_factor * spatial, current_factor * spatial],
                          [current_factor * spatial, spatial]])
    mean = np.tile(model.mean, 2)
    if len(times):
        observed_cov = spatial[np.ix_(origins, origins)] * temporal[np.ix_(times, times)]
        observed_cov += np.diag(model.measurement_nugget[origins])
        cross = np.vstack([spatial[:, origins] * temporal.mean(axis=0)[times],
                           spatial[:, origins] * temporal[-1, times]])
        targets = np.column_stack([values[times, origins] - model.mean[origins], cross.T])
        solved = np.linalg.solve(observed_cov, targets)
        mean = mean + cross @ solved[:, 0]
        covariance = covariance - cross @ solved[:, 1:]
    covariance = (covariance + covariance.T) / 2
    if not np.isfinite(mean).all() or not np.isfinite(covariance).all():
        raise ValueError('nonfinite posterior')
    return WindowPosterior(_readonly(mean), _readonly(covariance))


_LEGENDRE_POINTS, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(32)


def condition_current(
    model: GaussianWindowModel, prior: WindowPosterior,
    selected: tuple[int, ...], observations: np.ndarray,
) -> WindowPosterior:
    """Update a predecision joint posterior from only selected current values.

    Algebraically equivalent to rebuilding the same paid window after advance;
    useful for real decoding and separately labeled sampled action-oracle checks.
    It does not grant the actor access to unselected current observations.
    """
    nodes = len(model.mean)
    chosen = tuple(_integer(node, 'selected node') for node in selected)
    if (not chosen or len(set(chosen)) != len(chosen) or max(chosen) >= nodes
            or np.iscomplexobj(observations)):
        raise ValueError('invalid selected observations')
    observed = np.asarray(observations, dtype=float)
    if (observed.shape != (len(chosen),) or np.isinf(observed).any()
            or prior.mean.shape != (2 * nodes,)
            or prior.covariance.shape != (2 * nodes, 2 * nodes)
            or not np.isfinite(prior.mean).all() or not np.isfinite(prior.covariance).all()):
        raise ValueError('invalid selected observations or prior')
    success = np.isfinite(observed)
    local = np.asarray(chosen)[success]
    if not len(local):
        return WindowPosterior(_readonly(prior.mean), _readonly(prior.covariance))
    indices = local + nodes
    covariance = prior.covariance[np.ix_(indices, indices)] + np.diag(model.measurement_nugget[local])
    cross = prior.covariance[:, indices]
    solved = np.linalg.solve(covariance, np.column_stack([
        observed[success] - prior.mean[indices], cross.T]))
    mean = prior.mean + cross @ solved[:, 0]
    posterior_cov = prior.covariance - cross @ solved[:, 1:]
    return WindowPosterior(_readonly(mean), _readonly((posterior_cov + posterior_cov.T) / 2))


def threshold_brier_gain(
    mean: np.ndarray, variance: np.ndarray, reduction: np.ndarray, *, threshold: float = 15.,
) -> np.ndarray:
    """Expected per-node threshold Brier-risk reduction from Gaussian information.

    Let r = reduction/variance and z = (mean-threshold)/sqrt(variance).
    Var(P(Y>threshold|new data)) = Phi_2(z,z;r)-Phi(z)^2
      = integral_0^asin(r) exp(-z^2/(1+sin(theta))) dtheta / (2*pi).
    The smooth transformed integral uses 32-point Gauss-Legendre quadrature.
    This is NOT a joint field-event probability or an EPA performance guarantee.
    """
    mean, variance, reduction = (np.asarray(value, dtype=float) for value in (mean, variance, reduction))
    if (mean.ndim != 1 or mean.shape != variance.shape or mean.shape != reduction.shape
            or not all(np.isfinite(value).all() for value in (mean, variance, reduction))
            or not np.isfinite(threshold) or np.any(variance <= 0)
            or np.any(reduction < -1e-8 * np.maximum(variance, 1e-12))
            or np.any(reduction > variance + 1e-8 * np.maximum(variance, 1e-12))):
        raise ValueError('invalid Gaussian information variance reduction')
    angle = np.arcsin(np.clip(reduction / variance, 0., 1.))
    theta = angle[:, None] * (_LEGENDRE_POINTS[None, :] + 1.) / 2
    z_squared = (mean - threshold) ** 2 / variance
    integrand = np.exp(-z_squared[:, None] / (1. + np.sin(theta)))
    return angle * (integrand @ _LEGENDRE_WEIGHTS) / (4 * np.pi)


def select_information(
    model: GaussianWindowModel, posterior: WindowPosterior, *, budget: int,
    objective: str, threshold: float = 15.,
) -> tuple[int, ...]:
    """Greedy K acquisitions based on premeasurement expected total information.

    No imagined outcome is fed into the mean. For each candidate subset S, use
    its JOINT variance reduction rather than adding redundant independent gains.
    All current candidates are assumed available here; missing attempts still
    cost K in replay and update no observation. Availability is not looked up.
    """
    nodes = len(model.mean)
    _integer(budget, 'budget', minimum=1)
    if (budget > nodes or objective not in ('threshold_brier', 'variance')
            or posterior.mean.shape != (2 * nodes,)
            or posterior.covariance.shape != (2 * nodes, 2 * nodes)
            or not np.isfinite(posterior.mean).all() or not np.isfinite(posterior.covariance).all()):
        raise ValueError('invalid information selector')
    cross = posterior.covariance[:nodes, nodes:]
    current = posterior.covariance[nodes:, nodes:] + np.diag(model.measurement_nugget)
    variance = np.diag(posterior.covariance)[:nodes]
    if np.any(variance <= 0):
        raise ValueError('nonpositive target variance')
    selected: list[int] = []
    for _ in range(budget):
        best_node, best_utility = -1, -np.inf
        for node in range(nodes):
            if node in selected:
                continue
            subset = selected + [node]
            columns = cross[:, subset]
            solved = np.linalg.solve(current[np.ix_(subset, subset)], columns.T)
            reduction = np.sum(columns * solved.T, axis=1)
            if objective == 'threshold_brier':
                utility = float(threshold_brier_gain(posterior.mean[:nodes], variance,
                                                    reduction, threshold=threshold).sum())
            else:
                utility = float(reduction.sum())
            # Stable index tie-break; do not manufacture churn from roundoff.
            if utility > best_utility + 1e-12:
                best_node, best_utility = node, utility
        selected.append(best_node)
    return tuple(sorted(selected))
