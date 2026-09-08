"""Shared scalar field parameters instantiated at arbitrary node coordinates."""
from __future__ import annotations

from itertools import product
import time
import numpy as np

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_gaussian_calibration import kernel, split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, bin_field
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import received_features


def _fit_covariance(moment, positions, candidates):
    records = []
    for parameters in candidates:
        k = kernel(positions, **parameters)
        amplitude = max(float(np.sum(moment * k) / np.sum(k * k)), 1e-8)
        score = float(np.sum((moment - amplitude * k) ** 2) / max(np.sum(moment ** 2), 1e-16))
        records.append({'parameters': parameters, 'amplitude': amplitude, 'relative_frobenius_squared': score})
    index = min(range(len(records)), key=lambda i: (records[i]['relative_frobenius_squared'], i))
    return dict(records[index], candidate_count=len(records))


def fit_portable(train, positions, grid):
    x, p = np.asarray(train, dtype=float), np.asarray(positions, dtype=float)
    if (x.ndim != 2 or len(x) < 100 or p.shape != (x.shape[1], 2)
            or not np.isfinite(x).all() or not np.isfinite(p).all() or x.std() <= 1e-12):
        raise ValueError('invalid portable training input')
    mean, scale = float(x.mean()), float(x.std())
    z = (x - mean) / scale
    raw_alpha = float(np.sum(z[:-1] * z[1:]) / np.sum(z[:-1] ** 2))
    alpha = float(np.clip(raw_alpha, 0, .9999))
    ar, rw = z[1:] - alpha * z[:-1], np.diff(z, axis=0)
    moments = {k: values.T @ values / len(values) for k, values in
        {'initial': z, 'ar_process': ar, 'rw_process': rw}.items()}
    distance = np.linalg.norm(p[:, None] - p[None], axis=-1)
    median_distance = float(np.median(distance[np.triu_indices(len(p), 1)]))
    if median_distance <= 0:
        raise ValueError('degenerate training geometry')
    independent = [{'length': 1., 'common': 0., 'nugget': 1.}]
    common = independent + [{'length': 1., 'common': 1., 'nugget': n} for n in grid['nuggets'] if n < 1]
    spatial = common + [{'length': median_distance * l, 'common': c, 'nugget': n}
        for l, c, n in product(grid['length_ratios'], grid['common_weights'], grid['nuggets']) if n < 1]
    families = {name: {k: _fit_covariance(m, p, candidates) for k, m in moments.items()}
        for name, candidates in {'independent': independent, 'common': common, 'matern': spatial}.items()}
    return {'mean': mean, 'scale': scale, 'alpha': alpha, 'unclipped_alpha': raw_alpha,
        'measurement_variance': max(float(np.mean(ar ** 2)) * 1e-4, 1e-8),
        'families': families, 'train_steps': len(x), 'training_median_distance_m': median_distance,
        'fit_rule': 'pooled_channel_statistics;zero_shared_mean_second_moments;train_only_Frobenius_kernel_projection',
        'noise_boundary': 'shared_AR_innovation_variance_times1e-4_floor1e-8_is_a_proxy_not_measured_sensor_noise'}


def instantiate_bank(fit, positions, family):
    p = np.asarray(positions, dtype=float)
    cov = {k: row['amplitude'] * kernel(p, **row['parameters']) for k, row in fit['families'][family].items()}
    n = len(p)
    mean, alpha = np.zeros(n), np.full(n, fit['alpha'])
    noise = np.full(n, fit['measurement_variance'])
    diagonal = FieldModel(mean.copy(), alpha.copy(), np.diag(np.diag(cov['initial'])),
        np.diag(np.diag(cov['ar_process'])), noise.copy())
    structured = FieldModel(mean.copy(), alpha.copy(), cov['initial'].copy(), cov['ar_process'].copy(), noise.copy())
    walk = LinearFieldModel(mean.copy(), np.eye(n), cov['initial'].copy(), cov['rw_process'].copy(), noise.copy(), True)
    return (diagonal, structured, walk)


def run_portable(fit_native, rep_native, empirical, bridge, parent, config, positions):
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    fits = {n: fit_portable(split_and_bin(fit_native[n], config['rows_per_bin'])[0], positions, config['portable_grid']) for n in names}
    means, shared_scales = np.array([fits[n]['mean'] for n in names]), np.array([fits[n]['scale'] for n in names])
    legacy_scales = np.stack([scales[n] for n in names], axis=-1)
    banks = {'fullbank': [bank[n] for n in names]}
    banks.update({f: [instantiate_bank(fits[n], positions, f) for n in names] for f in config['portable_families']})
    fields = [models[n]['legacy'] for n in names]
    started = time.perf_counter()
    pilot_trace = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    for b in banks.values():
        received_features(np.zeros((128, len(positions), len(names))), b, pilot_trace.actions)
    projection = (time.perf_counter() - started) / 128 * 2 * sum(len(v) for v in splits[names[0]].values())
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('portable bank pilot exceeds cost')
    phases = {}
    for phase in ('selection', 'replication'):
        physical = np.stack([split_and_bin(fit_native[n], config['rows_per_bin'])[1] if phase == 'selection'
            else bin_field(rep_native[n], config['rows_per_bin']) for n in names], axis=-1)
        common_z = (physical - means) / shared_scales
        old_z = np.stack([splits[n][phase] for n in names], axis=-1)
        rows = {}
        for schedule, sf in {'coverage_legacy': fields, 'ensemble_coverage': [m for b in banks['fullbank'] for m in b]}.items():
            trace = covariance_schedule(len(physical), sf, count=3, policy='coverage_covariance')
            expected = parent['result']['phases'][phase]['arms'][schedule]
            if trace.action_sha256 != expected['action_sha256']:
                raise ValueError('portable baseline mask differs')
            arms, losses = {}, {}
            for family, b in banks.items():
                z = old_z if family == 'fullbank' else common_z
                f = received_features(z, b, trace.actions)
                error = (f['base'] - z[1:]) ** 2
                if family == 'fullbank' and any(_summary(error[:, :, c], trace.actions, scales[n])
                        != expected['channels'][n]['variants']['uniform'] for c, n in enumerate(names)):
                    raise ValueError('portable fullbank baseline replay differs')
                physical_error = error * (legacy_scales if family == 'fullbank' else shared_scales) ** 2
                losses[family] = physical_error / shared_scales ** 2
                if np.any(physical_error[trace.actions[1:]] != 0):
                    raise ValueError('portable reporter copies differ')
                arms[family] = {'channels': {n: _summary(losses[family][:, :, c], trace.actions,
                        np.full(len(positions), shared_scales[c])) for c, n in enumerate(names)},
                    'legacy_metric_channels': {n: _summary(error[:, :, c] if family == 'fullbank'
                        else physical_error[:, :, c] / scales[n] ** 2, trace.actions, scales[n]) for c, n in enumerate(names)},
                    'physical_node_mse': physical_error.mean(axis=0).tolist()}
            contrasts = {f + '_vs_fullbank': _contrast(losses['fullbank'], losses[f], trace.actions, trace.actions, names, config)
                for f in config['portable_families']}
            contrasts['matern_vs_common'] = _contrast(losses['common'], losses['matern'], trace.actions, trace.actions, names, config)
            contrasts['common_vs_independent'] = _contrast(losses['independent'], losses['common'], trace.actions, trace.actions, names, config)
            rows[schedule] = {'arms': arms, 'contrasts': contrasts, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9)}
        phases[phase] = rows
    return {'status': 'PORTABLE_FIELD_BANK_DEVELOPMENT_COMPLETE', 'phases': phases, 'fits': fits,
        'projected_seconds': projection, 'parent_replay_exact': True, 'held_opened': False,
        'independent_reproduction': False, 'role_or_local_int8_claim': False,
        'metric_boundary': 'same_physical_targets;pooled_metric_uses_one_train_scale_per_channel;legacy_metric_retained',
        'scope': 'nativeN13_only;portable_parameterization_not_crossN_or_crossdeployment_validation',
        'bank_boundary': 'portable_shared_diagonal_AR_structured_AR_RW_vs_old_node_specific_AR_VAR_RW;three_components_not_equal_capacity',
        'schedule_boundary': 'frozen_LAB1_schedules_for_decoder_fairness;not_yet_portable_schedule_validation'}
