"""Pure frozen-protocol helpers for outer static-pair selection and lease utility."""
from __future__ import annotations

import numpy as np

from autorole.data.casas_static_pair import select_pair


def _integer(value, name):
    value = np.asarray(value)
    if value.dtype.kind not in 'iu' or value.dtype.kind == 'b':
        raise ValueError(name + ' integer dtype')
    return value


def select_outer_pair(codes, y, ticks, fold, day_ticks=8640):
    """Select on the opposite five day-reset days; never expose outer-held labels."""
    codes = np.asarray(codes); y = _integer(y, 'y'); ticks = _integer(ticks, 'ticks')
    if (isinstance(fold, (bool, np.bool_)) or not isinstance(fold, (int, np.integer)) or int(fold) not in (0, 1) or isinstance(day_ticks, (bool, np.bool_)) or
            not isinstance(day_ticks, (int, np.integer)) or day_ticks <= 0):
        raise ValueError('outer fold/day_ticks')
    if (codes.ndim != 2 or codes.shape[1] != 31 or codes.dtype != np.uint8 or np.any(codes > 15) or
            y.ndim != 1 or ticks.ndim != 1 or len(codes) == 0 or len(y) != len(codes) or len(ticks) != len(codes) or
            np.any(y < 0) or np.any(y >= 11) or np.any(ticks < 0) or np.any(ticks >= 10 * day_ticks) or np.any(ticks[1:] <= ticks[:-1])):
        raise ValueError('frozen outer selection arrays')
    days = (ticks // day_ticks).astype(np.int64)
    held = days < 5 if fold == 0 else days >= 5
    train = ~held
    if not held.any() or not train.any():
        raise ValueError('outer fold requires held and train rows')
    start_day = 5 if fold == 0 else 0
    selected = select_pair(codes[train], y[train], ticks[train] - start_day * day_ticks,
                           n_classes=11, day_ticks=int(day_ticks), n_days=5, history_ticks=1)
    selected.update(train_day_ids=days[train].copy(), original_train_row_indices=np.flatnonzero(train),
                    original_held_row_indices=np.flatnonzero(held), outer_fold=int(fold))
    return selected


def _features(X):
    X = np.asarray(X)
    if X.ndim != 2 or not len(X) or not X.shape[1] or X.dtype.kind not in 'fiu':
        raise ValueError('nonempty numeric 2D features')
    X = X.astype(np.float64, copy=False)
    if not np.isfinite(X).all():
        raise ValueError('finite features')
    return X


def fit_utility(X, y):
    """Fit the fixed all-coefficient ridge objective in train-only standardized space."""
    X = _features(X); y = np.asarray(y)
    if y.ndim != 1 or len(y) != len(X) or y.dtype.kind not in 'fiu':
        raise ValueError('numeric utility target shape')
    y = y.astype(np.float64, copy=False)
    if not np.isfinite(y).all():
        raise ValueError('finite utility targets')
    mean = X.mean(axis=0); std = X.std(axis=0); std[std == 0] = 1.
    design = np.column_stack((np.ones(len(X)), (X - mean) / std))
    normal = design.T @ design + len(X) * np.eye(design.shape[1])
    rhs = design.T @ y; theta = np.linalg.solve(normal, rhs)
    residual = normal @ theta - rhs
    relative_inf = float(np.max(np.abs(residual)) / max(1., float(np.max(np.abs(rhs)))))
    if not np.isfinite(theta).all() or relative_inf > 1e-8:
        raise ValueError('ridge normal residual')
    prediction = design @ theta; objective = float(np.mean((prediction - y) ** 2) / 2 + np.sum(theta ** 2) / 2)
    return {'theta': theta, 'mean': mean, 'std': std,
            'objective': objective, 'normal_residual_relative_inf': relative_inf,
            'rows': len(X), 'width': X.shape[1]}


def predict_utility(model, X):
    X = _features(X)
    try:
        theta = np.asarray(model['theta'], np.float64); mean = np.asarray(model['mean'], np.float64); std = np.asarray(model['std'], np.float64)
    except (KeyError, TypeError):
        raise ValueError('utility model') from None
    if (theta.shape != (X.shape[1] + 1,) or mean.shape != (X.shape[1],) or std.shape != (X.shape[1],) or
            not np.isfinite(theta).all() or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError('utility model dimensions')
    return theta[0] + ((X - mean) / std) @ theta[1:]


def choose_modes(model, X):
    return (predict_utility(model, X) > 0).astype(np.uint8)


__all__ = ['select_outer_pair', 'fit_utility', 'predict_utility', 'choose_modes']
