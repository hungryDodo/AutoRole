"""Shared pre-sensing risk regression; supervised training, not a role policy."""
from dataclasses import dataclass
import numpy as np
from .local_receipt_history import LocalDecisionSnapshot


def risk_features(view: LocalDecisionSnapshot) -> np.ndarray:
    own = np.asarray(view.own_value, dtype=float)
    peers = np.asarray(view.peer_tokens, dtype=float)
    if (own.ndim != 1 or peers.shape != (view.peer_count, len(own) + 1)
            or view.own_age < 0 or not np.isfinite(own).all()
            or not np.isfinite(peers).all() or np.any(peers[:, -1] < 0)):
        raise ValueError('invalid local decision features')
    own = own if view.own_known else np.zeros_like(own)
    mean = peers[:, :-1].mean(0) if len(peers) else np.zeros_like(own)
    disagreement = ((peers[:, :-1] - own) ** 2).mean(0) if len(peers) else np.zeros_like(own)
    age = np.log1p(peers[:, -1]).mean() if len(peers) else 0.
    return np.r_[float(view.own_known), view.own_age / 26., np.log1p(view.own_age),
                 own, np.log1p(len(peers)), mean, disagreement, age]


@dataclass(frozen=True)
class LocalRiskModel:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    nonnegative: bool = True

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != len(self.mean) or not np.isfinite(x).all():
            raise ValueError('invalid risk query')
        value = ((x - self.mean) / self.scale) @ self.weights[1:] + self.weights[0]
        return np.maximum(0., value) if self.nonnegative else value

    def to_dict(self):
        result = {key: getattr(self, key).tolist() for key in ('mean', 'scale', 'weights')}
        if not self.nonnegative:
            result['nonnegative'] = False
        return result


def fit_risk(features, targets, *, alpha):
    return _fit_linear(features, targets, alpha=alpha, nonnegative=True)


def fit_signed_utility(features, targets, *, alpha):
    """Fit signed team effects without clipping harmful actions to zero."""
    return _fit_linear(features, targets, alpha=alpha, nonnegative=False)


def _fit_linear(features, targets, *, alpha, nonnegative):
    x, y = np.asarray(features, dtype=float), np.asarray(targets, dtype=float)
    if (x.ndim != 2 or len(x) < 2 or y.shape != (len(x),) or x.shape[1] < 1
            or not np.isfinite(x).all() or not np.isfinite(y).all() or (nonnegative and np.any(y < 0))
            or not np.isfinite(alpha) or alpha <= 0):
        raise ValueError('invalid risk fit')
    mean, scale = x.mean(0), x.std(0)
    scale[scale < 1e-12] = 1.
    design = np.c_[np.ones(len(x)), (x - mean) / scale]
    penalty = np.eye(design.shape[1]) * alpha
    penalty[0, 0] = 0.
    weights = np.linalg.solve(design.T @ design / len(x) + penalty, design.T @ y / len(x))
    if not np.isfinite(weights).all():
        raise ValueError('nonfinite risk fit')
    return LocalRiskModel(mean, scale, weights, nonnegative)
