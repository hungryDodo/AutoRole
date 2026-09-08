"""No-refit support and selected-age intervention on saved affine decoders."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_exact_linear import affine_features
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, grouped_schedules
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import _trace, covariance_schedule
from autorole.data.indoor_spatial_shared_residual import received_features


def support_statistics(z, mask):
    values = z[~mask]
    return {key: value.tolist() for key, value in {
        'mean': values.mean(axis=0), 'std': values.std(axis=0), 'min': values.min(axis=0),
        'max': values.max(axis=0), 'q01': np.quantile(values, .01, axis=0),
        'q99': np.quantile(values, .99, axis=0)}.items()}


def impute_selected_age(z, weights, baseline, mask, train_mean):
    correction = z @ weights
    correction[mask] = 0
    delta = (train_mean - z[..., 17, None]) * weights[17]
    delta[mask] = 0
    prediction = baseline + correction
    return prediction, prediction + delta, delta


def audit_affine_support(fit_native, rep_native, empirical, bridge, learned, mixture, mask_parent, config, positions):
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    banks, fields = [bank[n] for n in names], [models[n]['legacy'] for n in names]
    positions = (positions - positions.mean(axis=0)) / learned['result']['coordinate_scale_m']
    np.testing.assert_array_equal(positions, learned['result']['positions_normalized'])
    train = np.stack([(split_and_bin(fit_native[n], config['rows_per_bin'])[0]
        - bridge['result']['fits'][n]['train_mean']) / scales[n] for n in names], axis=-1)
    started = time.perf_counter()
    probe_trace = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    probe = received_features(np.zeros((128, train.shape[1], 2)), banks, probe_trace.actions)
    support_statistics(affine_features(probe, positions, centered=True), probe['mask'])
    projection = (time.perf_counter() - started) / 128 * (3 * len(train) + 2 * sum(len(v) for v in splits[names[0]].values())) * 4
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('affine support pilot exceeds declared cost')
    traces = {'coverage': covariance_schedule(len(train), fields, count=3, policy='coverage_covariance'),
        'rotation': grouped_schedules(len(train), [m.initial_covariance for m in fields], count=3)[0]['rotating']}
    rng = np.random.default_rng(config['mask_seed'])
    actions = np.zeros(train.shape[:2], dtype=bool)
    actions[0] = True
    for row in actions[1:]:
        row[rng.choice(train.shape[1], 3, replace=False)] = True
    traces['random'] = _trace(actions, 'train_random_K3')
    if {k: t.action_sha256 for k, t in traces.items()} != learned['result']['train_trace_hashes']:
        raise ValueError('audit training masks changed')
    train_z, train_masks, train_stats = [], [], {}
    fits = dict(mask_parent['result']['fits'], mixture=mixture['result']['fits']['centered'])
    for name, trace in traces.items():
        f = received_features(train, banks, trace.actions)
        z = affine_features(f, positions, centered=True)
        error = (z @ fits[name]['coefficients'] - (train[1:] - f['base'])) ** 2
        np.testing.assert_allclose(error[~f['mask']].mean(axis=0), fits[name]['train_mse'], atol=0, rtol=0)
        train_stats[name] = support_statistics(z, f['mask'])
        train_z.append(z)
        train_masks.append(f['mask'])
    train_stats['mixture'] = support_statistics(np.concatenate(train_z), np.concatenate(train_masks))
    phases = {}
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        rows = {}
        for schedule, schedule_fields in {'coverage_legacy': fields, 'ensemble_coverage': [m for b in banks for m in b]}.items():
            trace = covariance_schedule(len(x), schedule_fields, count=3, policy='coverage_covariance')
            f = received_features(x, banks, trace.actions)
            z = affine_features(f, positions, centered=True)
            values = z[~f['mask']]
            arms = {}
            for name, fit in fits.items():
                w = np.asarray(fit['coefficients'])
                stats = train_stats[name]
                pred, imputed, delta = impute_selected_age(z, w, f['base'], f['mask'], stats['mean'][17])
                original_loss, altered_loss = (pred - x[1:]) ** 2, (imputed - x[1:]) ** 2
                old = (mixture if name == 'mixture' else mask_parent)['result']['phases'][phase][schedule]
                key = 'centered' if name == 'mixture' else name
                if trace.action_sha256 != old['action_sha256'] or any(
                        _summary(original_loss[:, :, c], trace.actions, scales[n]) != old['channels'][key][n] for c, n in enumerate(names)):
                    raise ValueError('saved affine audit replay differs')
                residual, change = (x[1:] - pred)[~f['mask']], delta[~f['mask']]
                signed = (residual * change).mean(axis=0)
                energy = (change ** 2).mean(axis=0)
                np.testing.assert_allclose((original_loss - altered_loss)[~f['mask']].mean(axis=0), 2 * signed - energy, atol=1e-12, rtol=1e-12)
                component = values[:, 17, None] * w[17] + w[23]
                arms[name] = {
                    'outside_train_range': ((values < stats['min']) | (values > stats['max'])).mean(axis=0).tolist(),
                    'outside_train_1_99': ((values < stats['q01']) | (values > stats['q99'])).mean(axis=0).tolist(),
                    'age_and_intercept_mean': component.mean(axis=0).tolist(),
                    'age_and_intercept_energy': (component ** 2).mean(axis=0).tolist(),
                    'imputation_signed_alignment': signed.tolist(), 'imputation_energy': energy.tolist(),
                    'imputed_channels': {n: _summary(altered_loss[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)},
                    'imputed_vs_original': _contrast(original_loss, altered_loss, trace.actions, trace.actions, names, config),
                    'imputed_vs_uniform': _contrast((f['base'] - x[1:]) ** 2, altered_loss, trace.actions, trace.actions, names, config)}
            rows[schedule] = {'eval_support': support_statistics(z, f['mask']), 'arms': arms, 'action_sha256': trace.action_sha256}
        phases[phase] = rows
    return {'status': 'AFFINE_SUPPORT_AND_TRAIN_MEAN_INTERVENTION_AUDIT_COMPLETE',
        'train_support': train_stats, 'phases': phases, 'projected_seconds': projection,
        'training_masks_and_losses_exact': True, 'saved_eval_exact': True, 'new_residual_fits': 0,
        'feature17': 'mean_selected_log1p_time_since_last_delivery_before_current_report',
        'scope': 'posthoc_attribution_not_confirmatory_or_model_selection;train_defined_mean_only',
        'held_opened': False, 'independent_reproduction': False, 'role_or_local_int8_claim': False}
