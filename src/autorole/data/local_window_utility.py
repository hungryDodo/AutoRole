"""Local window-start timing regression from training-only cumulative labels.

An offline fixed-context predictability diagnostic, not closed-loop policy value.
Training-only team labels may use privileged outcomes; inputs may not.
"""
import numpy as np

from .local_risk import fit_signed_utility


def temporal_partition(rows, *, cut, horizon):
    """Prevent any fit label horizon from reaching calibration time.

    Calibration may retain causal training-period history. Node/roster copies at
    the same time stay in the same partition. Boundary-straddling labels are
    excluded, never assigned by random per-window splitting.
    """
    if not isinstance(cut, int) or not isinstance(horizon, int) or cut < 1 or horizon < 1:
        raise ValueError('positive integer temporal boundary required')
    fit, cal, excluded = [], [], []
    for row in rows:
        step = row['step']
        if not isinstance(step, int) or isinstance(step, bool) or step < 1:
            raise ValueError('invalid window step')
        if step + horizon <= cut: fit.append(row)
        elif step >= cut: cal.append(row)
        else: excluded.append(row)
    return fit, cal, excluded


def _features(row):
    x = np.asarray(row['features'], dtype=float)
    width = row['width']
    if x.shape != (11,) or not np.isfinite(x).all() or width not in (1, 2, 3):
        raise ValueError('eleven local features and legal window width required')
    # Width is a known reservation constraint, not node ID or future information.
    return np.r_[x, width / 3.]


def _losses(row):
    c = np.asarray(row['cumulative_mse'], dtype=float)
    if c.shape != (row['width'],) or not np.isfinite(c).all() or (c < 0).any():
        raise ValueError('finite per-offset cumulative losses required')
    return c


def fit_window_policy(rows, *, alpha):
    """Fit two shared signed advantage regressors and a width-matched constant.

    Call only with temporally isolated training rows. Pool all nodes/rosters;
    average decoder labels upstream so duplicated feature rows are not weighted
    as independent samples. No calibration outcomes accepted by this API.
    """
    models = {}
    for offset in (1, 2):
        eligible = [r for r in rows if r['width'] > offset]
        x = np.array([_features(r) for r in eligible])
        y = np.array([_losses(r)[0] - _losses(r)[offset] for r in eligible])
        models[offset] = fit_signed_utility(x, y, alpha=alpha)
    constants = {1: 0}
    for width in (2, 3):
        eligible = [r for r in rows if r['width'] == width]
        if not eligible: raise ValueError('missing width-matched training baseline')
        constants[width] = int(np.mean([_losses(r) for r in eligible], axis=0).argmin())
    return models, constants


def choose_offset(row, models):
    """Decision reads only local features and reservation width, never labels."""
    x = _features(row)
    scores = [0.] + [float(models[i].predict(x)) for i in range(1, row['width'])]
    if not np.isfinite(scores).all(): raise ValueError('nonfinite timing score')
    return int(np.argmax(scores))


def evaluate_window_policy(rows, models, constants):
    """Report each fixed-context decision; no summed joint schedule claim."""
    decisions = []
    for row in rows:
        selected = choose_offset(row, models)
        loss = _losses(row)
        decisions.append(dict(step=row['step'], actor=row['actor'], width=row['width'],
            selected_offset=selected, constant_offset=constants[row['width']],
            early=float(loss[0]), late=float(loss[-1]),
            constant=float(loss[constants[row['width']]]), learned=float(loss[selected]),
            oracle=float(loss.min())))
    if not decisions: raise ValueError('empty calibration set')
    means = {k: float(np.mean([r[k] for r in decisions]))
             for k in ('early', 'late', 'constant', 'learned', 'oracle')}
    return dict(decisions=decisions, means=means,
        beats_static_controls=means['learned'] < min(means[k] for k in ('early','late','constant')))
