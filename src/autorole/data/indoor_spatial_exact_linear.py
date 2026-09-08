"""Train-only affine optimum of the shared linear masked-message decoder.

Linear message/readout composition collapses to own history, selected mean history
and innovations, selected mean relative geometry, and an intercept (24 columns).
This is an optimization control, not a new information set or deployment claim.
"""
from __future__ import annotations

import time
import numpy as np
import torch

from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, grouped_schedules, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import _trace, covariance_schedule
from autorole.data.indoor_spatial_shared_residual import SharedResidual, received_features, residual_predictions


def affine_features(features, positions, *, centered=False, no_current=False):
    node = np.asarray(features['node'], dtype=np.float64)
    mask = np.asarray(features['mask'])
    if node.ndim != 3 or node.shape[-1] != 9 or mask.shape != node.shape[:2] or mask.dtype != bool or not mask.any(axis=1).all():
        raise ValueError('expected nonempty received masks and nine history features')
    if centered:
        level = node[..., 6:8].mean(axis=1, keepdims=True)
        node = np.concatenate((node[..., :3] - level[..., :1], node[..., 3:6] - level[..., 1:2],
                               node[..., 6:8] - level, node[..., 8:]), axis=-1)
    weights = mask / mask.sum(axis=1, keepdims=True)
    innovation = np.where(mask[..., None], features['innovation'], 0.)
    if no_current:
        innovation = np.zeros_like(innovation)
    sender = np.concatenate((node, innovation), axis=-1)
    pooled = np.einsum('tn,tnf->tf', weights, sender)
    positions = np.asarray(positions, dtype=np.float64)
    relative = positions[None] - positions[:, None]
    geometry = np.concatenate((relative, (relative ** 2).sum(axis=-1, keepdims=True)), axis=-1)
    return np.concatenate((node, np.broadcast_to(pooled[:, None], (*node.shape[:2], 11)),
        np.einsum('ts,nsd->tnd', weights, geometry), np.ones((*node.shape[:2], 1))), axis=-1)


def collapsed_weights(weights):
    message = np.asarray(weights['message.0.weight'], dtype=np.float64)
    readout = np.asarray(weights['readout.0.weight'], dtype=np.float64)
    shared = readout[:, 9:] @ message
    bias = np.asarray(weights['readout.0.bias']) + readout[:, 9:] @ np.asarray(weights['message.0.bias'])
    return np.concatenate((readout[:, :9].T, shared.T, bias[None]), axis=0)


def solve_affine(z, response, mask, *, rcond):
    design, labels = z[~mask], np.asarray(response, dtype=np.float64)[~mask]
    if not np.isfinite(design).all() or not np.isfinite(labels).all() or not 0 < rcond < 1:
        raise ValueError('nonfinite fit or invalid fixed SVD cutoff')
    started = time.perf_counter()
    coefficients, _, rank, singular = np.linalg.lstsq(design, labels, rcond=rcond)
    error = design @ coefficients - labels
    return {'coefficients': coefficients.tolist(), 'rank': int(rank), 'singular_values': singular.tolist(),
        'retained_condition': float(singular[0] / singular[rank - 1]) if rank else None,
        'train_mse': (error ** 2).mean(axis=0).tolist(),
        'normal_equation_residual_max': float(np.abs(design.T @ error / len(design)).max()),
        'seconds': time.perf_counter() - started, 'rcond': rcond, 'fit_rows': len(design)}


def channel_columns(channel, *, no_current=False):
    if channel not in (0, 1):
        raise ValueError('two declared channels only')
    own = [3 * channel + i for i in range(3)] + [6 + channel, 8]
    return own + [9 + i for i in own] + ([] if no_current else [18 + channel]) + [20, 21, 22, 23]


def solve_channel_affine(z, response, mask, *, arm, rcond):
    if arm not in ('separate', 'tied', 'separate_no_current'):
        raise ValueError('undeclared channel control')
    columns = [channel_columns(c, no_current=arm == 'separate_no_current') for c in range(2)]
    coefficients = np.zeros((24, 2))
    if arm == 'tied':
        design = np.concatenate([z[..., cols] for cols in columns])
        target = np.concatenate([response[..., c:c + 1] for c in range(2)])
        result = solve_affine(design, target, np.concatenate([mask, mask]), rcond=rcond)
        fits = [result]
        for c in range(2):
            coefficients[columns[c], c] = np.asarray(result['coefficients'])[:, 0]
    else:
        fits = [solve_affine(z[..., cols], response[..., c:c + 1], mask, rcond=rcond) for c, cols in enumerate(columns)]
        for c, result in enumerate(fits):
            coefficients[columns[c], c] = np.asarray(result['coefficients'])[:, 0]
    return {'coefficients': coefficients.tolist(), 'arm': arm, 'fit_rows': int((~mask).sum()),
        'train_mse': ((z @ coefficients - response) ** 2)[~mask].mean(axis=0).tolist(),
        'parameter_count': len(columns[0]) * (1 if arm == 'tied' else 2),
        'normal_equation_residual_max': max(f['normal_equation_residual_max'] for f in fits),
        'ranks': [f['rank'] for f in fits], 'retained_conditions': [f['retained_condition'] for f in fits],
        'seconds': sum(f['seconds'] for f in fits), 'rcond': rcond}


def run_exact_linear(fit_native, rep_native, empirical, bridge, parents, config, positions, mixture_parent=None):
    torch.set_num_threads(1)
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    banks, fields = [bank[n] for n in names], [models[n]['legacy'] for n in names]
    positions = (positions - positions.mean(axis=0)) / parents['absolute']['result']['coordinate_scale_m']
    for parent in parents.values():
        np.testing.assert_array_equal(positions, parent['result']['positions_normalized'])
    train = np.stack([(split_and_bin(fit_native[n], config['rows_per_bin'])[0]
        - bridge['result']['fits'][n]['train_mean']) / scales[n] for n in names], axis=-1)
    started = time.perf_counter()
    pilot_trace = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    pilot_features = received_features(np.zeros((128, train.shape[1], 2)), banks, pilot_trace.actions)
    z = affine_features(pilot_features, positions)
    solve_affine(z, np.zeros((*z.shape[:2], 2)), pilot_features['mask'], rcond=config['svd_rcond'])
    pilot_seconds = time.perf_counter() - started
    total_steps = 3 * len(train) + 2 * sum(len(v) for v in splits[names[0]].values())
    projection = pilot_seconds * total_steps / 128 * 4  # Conservative three fits plus replay overhead.
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('exact affine pilot exceeds declared cost')
    traces = {'coverage': covariance_schedule(len(train), fields, count=3, policy='coverage_covariance'),
        'rotation': grouped_schedules(len(train), [m.initial_covariance for m in fields], count=3)[0]['rotating']}
    rng = np.random.default_rng(config['mask_seed'])
    actions = np.zeros(train.shape[:2], dtype=bool)
    actions[0] = True
    for row in actions[1:]:
        row[rng.choice(train.shape[1], 3, replace=False)] = True
    traces['random'] = _trace(actions, 'train_random_K3')
    for parent in parents.values():
        if {k: t.action_sha256 for k, t in traces.items()} != parent['result']['train_trace_hashes']:
            raise ValueError('parent training masks changed')
    views = [received_features(train, banks, t.actions) for t in traces.values()]
    features = {k: np.concatenate([v[k] for v in views]) for k in views[0]}
    response = np.concatenate([train[1:]] * len(views)) - features['base']
    channel_control = config.get('channel_control', False)
    mask_control = mixture_parent is not None and not channel_control
    fits = {}
    arms = ('separate', 'tied', 'separate_no_current') if channel_control else tuple(traces) if mask_control else ('absolute', 'centered', 'centered_no_current')
    for arm in arms:
        z = affine_features(features, positions, centered=arm != 'absolute', no_current=arm == 'centered_no_current')
        fit_rows = slice(None)
        if mask_control:
            offset = list(traces).index(arm) * (len(train) - 1)
            fit_rows = slice(offset, offset + len(train) - 1)
        fit = (solve_channel_affine(z, response, features['mask'], arm=arm, rcond=config['svd_rcond']) if channel_control
            else solve_affine(z[fit_rows], response[fit_rows], features['mask'][fit_rows], rcond=config['svd_rcond']))
        fit['train_loss_by_mask'] = {name: ((z[i * (len(train) - 1):(i + 1) * (len(train) - 1)] @ fit['coefficients']
            - response[i * (len(train) - 1):(i + 1) * (len(train) - 1)]) ** 2)[~views[i]['mask']].mean(axis=0).tolist()
            for i, name in enumerate(traces)}
        if not mask_control and not channel_control and arm != 'centered_no_current':
            fit['adam_train_mse'] = [((z @ collapsed_weights(f['weights']) - response) ** 2)[~features['mask']].mean(axis=0).tolist()
                for f in parents[arm]['result']['fits']['linear']]
            if np.any(np.asarray(fit['train_mse']) > np.asarray(fit['adam_train_mse']) + 1e-9):
                raise ValueError('affine optimum worse than its representable Adam control')
        fits[arm] = fit
    phases, largest_difference = {}, 0.
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        schedules = {'coverage_legacy': fields, 'ensemble_coverage': [m for b in banks for m in b]}
        rows = {}
        for schedule, schedule_fields in schedules.items():
            trace = covariance_schedule(len(x), schedule_fields, count=3, policy='coverage_covariance')
            features = received_features(x, banks, trace.actions)
            losses = {'uniform': (features['base'] - x[1:]) ** 2}
            for arm, fit in fits.items():
                z = affine_features(features, positions, centered=arm != 'absolute', no_current=arm == 'centered_no_current')
                correction = z @ fit['coefficients']
                correction[features['mask']] = 0
                losses[arm] = (features['base'] + correction - x[1:]) ** 2
            if mixture_parent is not None:
                z = affine_features(features, positions, centered=True)
                correction = z @ mixture_parent['result']['fits']['centered']['coefficients']
                correction[features['mask']] = 0
                losses['mixture'] = (features['base'] + correction - x[1:]) ** 2
                saved = mixture_parent['result']['phases'][phase][schedule]
                if saved['action_sha256'] != trace.action_sha256 or any(
                        _summary(losses['mixture'][:, :, c], trace.actions, scales[n]) != saved['channels']['centered'][n] for c, n in enumerate(names)):
                    raise ValueError('saved mixture affine replay differs')
            for arm, parent in parents.items():
                old = parent['result']['phases'][phase][schedule]
                if trace.action_sha256 != old['action_sha256'] or any(
                        _summary(losses['uniform'][:, :, c], trace.actions, scales[n]) != old['baseline'][n] for c, n in enumerate(names)):
                    raise ValueError('saved baseline or mask differs')
                for method in ('linear', 'nonlinear'):
                    per_seed = []
                    for i, fit in enumerate(parent['result']['fits'][method]):
                        model = SharedResidual(9, 2, hidden=config['hidden'], nonlinear=method != 'linear', center_history=arm == 'centered')
                        model.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
                        prediction = residual_predictions(model.eval(), features, positions)
                        error = (prediction - x[1:]) ** 2
                        if any(_summary(error[:, :, c], trace.actions, scales[n]) != old['arms'][method]['per_seed_channels'][i][n]
                               for c, n in enumerate(names)):
                            raise ValueError('saved neural model replay differs')
                        if method == 'linear':
                            z = affine_features(features, positions, centered=arm == 'centered')
                            correction = z @ collapsed_weights(fit['weights'])
                            correction[features['mask']] = 0
                            delta = float(np.abs(features['base'] + correction - prediction).max())
                            largest_difference = max(largest_difference, delta)
                            if delta > 1e-6:
                                raise ValueError('native affine equivalence exceeds declared tolerance')
                        per_seed.append(error)
                    losses[arm + '_' + method + '_adam'] = np.mean(per_seed, axis=0)
            pairs = [(a, 'uniform') for a in fits] + [(a, a + '_linear_adam') for a in ('absolute', 'centered')]
            pairs += [('centered', 'centered_no_current'), ('centered', 'centered_nonlinear_adam')]
            if mask_control:
                pairs = [(a, b) for a in fits for b in ('uniform', 'mixture')]
                pairs += [('coverage', 'centered_nonlinear_adam')]
            if channel_control:
                pairs = [(a, b) for a in fits for b in ('uniform', 'mixture')]
                pairs += [('separate', 'separate_no_current'), ('separate', 'centered_nonlinear_adam')]
            rows[schedule] = {'channels': {a: {n: _summary(e[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)} for a, e in losses.items()},
                'contrasts': {a + '_vs_' + b: _contrast(losses[b], losses[a], trace.actions, trace.actions, names, config) for a, b in pairs},
                'work': vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9), 'action_sha256': trace.action_sha256}
        phases[phase] = rows
    primary = 'separate' if channel_control else 'coverage' if mask_control else 'centered'
    comparisons = ['uniform', 'mixture'] if mixture_parent is not None else ['uniform']
    robust = all(p['coverage_legacy']['contrasts'][primary + '_vs_' + b]['pooled']['3']['absolute_95_interval'][0] > 0
        for p in phases.values() for b in comparisons)
    return {'status': ('CHANNEL_SEPARATED_GAIN' if robust else 'CHANNEL_SEPARATED_PRIMARY_GAIN_NOT_ROBUST') if channel_control
            else ('TRAIN_MASK_MATCHED_GAIN' if robust else 'TRAIN_MASK_MATCHED_PRIMARY_GAIN_NOT_ROBUST') if mask_control
            else 'EXACT_AFFINE_DECODER_GAIN' if robust else 'EXACT_AFFINE_PRIMARY_GAIN_NOT_ROBUST',
        'fits': fits, 'phases': phases, 'pilot_seconds': pilot_seconds, 'projected_seconds': projection,
        'native_affine_max_difference': largest_difference, 'parent_replay_exact': True,
        'feature_columns': 24, 'coefficient_count': 48, 'numerical_threads': 1,
        'training_mask_control': mask_control, 'channel_control': channel_control, 'mixture_parent_replay_exact': mixture_parent is not None,
        'fit_boundary': ('train_only_SVD_fixed_cutoff;restricted_or_tied_channel_function_class;capacity_difference_declared' if channel_control
            else 'train_only_SVD_fixed_cutoff;different_optimizer_same_affine_function_class;not_equal_training_compute'),
        'channel_boundary': 'separate30_tied15_no_current28_vs_joint48parameters;structural_capacity_change_not_equal_parameter_intervention',
        'information_boundary': 'same_received_history_and_current_K3;centralized_six_filter_teacher_not_local_int8',
        'no_current_boundary': 'linear_residual_content_only;uniform_baseline_still_consumes_current_reports',
        'held_opened': False, 'independent_reproduction': False, 'role_claim': False}
