"""Train-only scalar correction controls, not online or group-DRO reproduction."""
from __future__ import annotations

import numpy as np
import torch

from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, grouped_schedules
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import _trace, covariance_schedule
from autorole.data.indoor_spatial_shared_residual import SharedResidual, received_features, residual_predictions


def calibrate_moments(alignment, energy, count):
    """Minimize pooled or worst-group excess quadratic loss over gains in [0,1]."""
    a, e, n = map(lambda x: np.asarray(x, dtype=float), (alignment, energy, count))
    if (a.ndim != 2 or a.shape != e.shape or n.shape != (len(a),) or not len(a)
            or np.any(e < 0) or np.any(n <= 0) or not all(np.isfinite(x).all() for x in (a, e, n))):
        raise ValueError('invalid calibration moments')
    total = e.sum(axis=0)
    mean = np.clip(np.divide(a.sum(axis=0), total, out=np.zeros_like(total), where=total > 0), 0, 1)
    worst = []
    for c in range(a.shape[1]):
        ac, ec = a[:, c] / n, e[:, c] / n
        # The convex upper envelope is minimized at an endpoint, a stationary
        # point of an active quadratic, or an intersection of two quadratics.
        candidates = [0., 1.] + [v / w for v, w in zip(ac, ec) if w > 0]
        for i in range(len(ac)):
            for j in range(i):
                if ec[i] != ec[j]:
                    candidates.append(2 * (ac[i] - ac[j]) / (ec[i] - ec[j]))
        candidates = sorted(set(float(np.clip(v, 0, 1)) for v in candidates))
        worst.append(min(candidates, key=lambda g: (float(np.max(ec * g * g - 2 * ac * g)), g)))
    return {'mean': mean.tolist(), 'worst_excess': worst}


def fit_calibrations(train, banks, fields, parent, config, positions):
    traces = {'coverage': covariance_schedule(len(train), fields, count=3, policy='coverage_covariance'),
        'rotation': grouped_schedules(len(train), [m.initial_covariance for m in fields], count=3)[0]['rotating']}
    rng = np.random.default_rng(config['mask_seed'])
    actions = np.zeros(train.shape[:2], dtype=bool)
    actions[0] = True
    for row in actions[1:]:
        row[rng.choice(train.shape[1], 3, replace=False)] = True
    traces['random'] = _trace(actions, 'train_random_K3')
    if {k: t.action_sha256 for k, t in traces.items()} != parent['result']['train_trace_hashes']:
        raise ValueError('calibration training masks differ')
    views = {k: received_features(train, banks, t.actions) for k, t in traces.items()}
    fits = {}
    for arm in ('nonlinear', 'no_current'):
        fits[arm] = []
        for fit in parent['result']['fits'][arm]:
            model = SharedResidual(9, 2, hidden=config['hidden'], no_current=arm == 'no_current', center_history=True,
                geometry_free=config.get('geometry_free', False))
            model.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
            alignments, energies, counts, groups = [], [], [], []
            for schedule, f in views.items():
                correction = residual_predictions(model.eval(), f, positions) - f['base']
                residual = train[1:] - f['base']
                steps = config['day_block_steps'] * 3
                for start in range(0, len(residual), steps):
                    stop = min(start + steps, len(residual))
                    mask = ~f['mask'][start:stop]
                    alignments.append((residual[start:stop] * correction[start:stop])[mask].sum(axis=0))
                    energies.append((correction[start:stop] ** 2)[mask].sum(axis=0))
                    counts.append(int(mask.sum()))
                    groups.append({'schedule': schedule, 'first_steady_step': start + 1, 'last_steady_step': stop})
            fits[arm].append(dict(calibrate_moments(alignments, energies, counts), seed=fit['seed'],
                group_alignment=np.asarray(alignments).tolist(), group_energy=np.asarray(energies).tolist(),
                group_cells=counts, groups=groups))
    return fits


def evaluate_calibrations(base_loss, residual, corrections, original_loss, fits, trace, scales, config):
    from autorole.data.indoor_spatial_residual_regimes import partition_errors

    names, output = config['channels'], {}
    block_steps = config['day_block_steps'] * 3
    labels = np.broadcast_to((np.arange(len(residual)) // block_steps)[:, None], (len(residual), len(names)))
    for method in ('mean', 'worst_excess'):
        per_seed = [(residual - correction * np.array(fit[method])) ** 2 for correction, fit in zip(corrections, fits)]
        loss = np.mean(per_seed, axis=0)
        output[method] = {
            'per_seed_channels': [{n: _summary(e[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)} for e in per_seed],
            'seed_mean_channels': {n: _summary(loss[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)},
            'vs_uniform': _contrast(base_loss, loss, trace.actions, trace.actions, names, config),
            'vs_original': _contrast(original_loss, loss, trace.actions, trace.actions, names, config),
            'all_base_sse': base_loss.sum(axis=(0, 1)).tolist(), 'all_model_sse': loss.sum(axis=(0, 1)).tolist(),
            'blocks': partition_errors(base_loss, loss, labels, int(labels.max()) + 1)}
    return output
