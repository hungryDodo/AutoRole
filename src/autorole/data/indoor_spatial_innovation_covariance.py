"""Fixed train-only Q intervention, with separate allocation and estimation contrasts."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, grouped_schedules, vector_work
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, bin_field, decode_action_trace, fit_field_model
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule


def innovation_variants(train: np.ndarray, base: FieldModel) -> dict[str, FieldModel]:
    """Change Q only; do not refit R, alpha, means or initial state covariance."""
    raw = fit_field_model(train, covariance_shrinkage=0.0)
    for key in ('mean', 'alpha'):
        np.testing.assert_array_equal(getattr(raw, key), getattr(base, key))
    variants = {'legacy': base}
    for name, q in (('empirical', raw.process_covariance),
                    ('diagonal', np.diag(np.diag(base.process_covariance)))):
        variants[name] = FieldModel(base.mean, base.alpha, base.initial_covariance, q, base.measurement_variance)
    return variants


def risk_summary(loss, posterior, actions, measurement_variance) -> dict:
    """Score only unreported targets: state P and observation P+R are distinct."""
    loss, posterior = np.asarray(loss), np.asarray(posterior)
    mask = ~np.asarray(actions)[1:]
    noise = np.asarray(measurement_variance)
    if (loss.shape != posterior.shape or loss.shape != mask.shape or noise.shape != loss.shape[1:]
            or not mask.any() or not np.all(np.isfinite(loss)) or np.any(loss < 0)
            or not np.all(np.isfinite(posterior)) or np.any(posterior <= 0)
            or not np.all(np.isfinite(noise)) or np.any(noise <= 0)):
        raise ValueError('invalid uncertainty scoring arrays or empty unreported mask')
    target = posterior + noise

    def score(errors, state_variance, target_variance):
        if errors.size == 0:
            return {'unreported_cells': 0}
        return {'unreported_cells': int(errors.size), 'actual_sse': float(errors.sum()),
                'posterior_variance_sum': float(state_variance.sum()),
                'target_variance_sum': float(target_variance.sum()),
                'sse_over_posterior_variance': float(errors.sum() / state_variance.sum()),
                'sse_over_target_variance': float(errors.sum() / target_variance.sum()),
                'target_95_coverage': float(np.mean(errors <= 1.959963984540054 ** 2 * target_variance)),
                'target_gaussian_nll': float(np.mean(.5 * (np.log(2 * np.pi * target_variance) + errors / target_variance)))}

    row = score(loss[mask], posterior[mask], target[mask])
    row['per_node'] = [score(loss[:, n][mask[:, n]], posterior[:, n][mask[:, n]], target[:, n][mask[:, n]])
                       for n in range(loss.shape[1])]
    row['boundary'] = 'model_gaussian_target_diagnostic_not_calibration_guarantee_reporter_copies_excluded'
    return row


def prepare_fields(fit_native, replication_native, empirical, bridge, config):
    """Reuse exact train fits and split boundaries for covariance/coverage attribution."""
    names = config['channels']
    covariances = [np.asarray(empirical['channels'][n]['models']['empirical']['fit']['covariance']) for n in names]
    models, splits, scales, fit_rows = {}, {}, {}, {}
    for name in names:
        fit = bridge['result']['fits'][name]
        base = FieldModel(*(np.asarray(fit[key]) for key in (
            'normalized_train_mean', 'alpha', 'initial_covariance', 'process_covariance', 'measurement_variance')))
        train, selection, _ = split_and_bin(fit_native[name], config['rows_per_bin'])
        mean, scale = np.asarray(fit['train_mean']), np.asarray(fit['train_scale'])
        np.testing.assert_array_equal(train.mean(axis=0), mean)
        np.testing.assert_array_equal(train.std(axis=0), scale)
        normalized = (train - mean) / scale
        replay = fit_field_model(normalized, covariance_shrinkage=0.15)
        for key in ('mean', 'alpha', 'initial_covariance', 'process_covariance', 'measurement_variance'):
            np.testing.assert_array_equal(getattr(base, key), getattr(replay, key))
        models[name] = innovation_variants(normalized, base)
        scales[name] = scale
        splits[name] = {'selection': (selection - mean) / scale,
                       'replication': (bin_field(replication_native[name], config['rows_per_bin']) - mean) / scale}
        fit_rows[name] = {variant: {'process_covariance': model.process_covariance.tolist(),
            'minimum_eigenvalue': float(np.linalg.eigvalsh(model.process_covariance).min()),
            'max_diagonal_difference_from_legacy': float(np.max(np.abs(np.diag(model.process_covariance - base.process_covariance))))}
            for variant, model in models[name].items()}
    return models, splits, scales, fit_rows, covariances


def run_innovation(fit_native, replication_native, empirical, bridge, attribution, config) -> dict:
    names = config['channels']
    models, splits, scales, fit_rows, covariances = prepare_fields(
        fit_native, replication_native, empirical, bridge, config)
    pilot = {}
    for variant in ('legacy', 'empirical'):
        started = time.perf_counter()
        covariance_schedule(128, [models[n][variant] for n in names], count=3, policy='exact_covariance')
        pilot[variant] = time.perf_counter() - started
    total_steps = sum(len(v) for v in splits[names[0]].values())
    if sum(pilot.values()) * total_steps / 128 > config['maximum_scheduler_projection_seconds']:
        raise RuntimeError('model-only scheduling pilot exceeds declared cost')
    phases = {}
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        standard, _ = grouped_schedules(steps, covariances, count=3)
        refresh, _ = refresh_trace(steps, covariances, anchor_count=2)
        traces = {'old_static': standard['static'], 'refresh': refresh}
        timings = {}
        for variant in ('legacy', 'empirical'):
            started = time.perf_counter()
            traces['exact_' + variant] = covariance_schedule(
                steps, [models[n][variant] for n in names], count=3, policy='exact_covariance')
            timings[variant] = time.perf_counter() - started
        rows, losses = {}, {}
        for arm, trace in traces.items():
            channels, errors = {}, {v: [] for v in ('legacy', 'empirical', 'diagonal')}
            for name in names:
                channels[name] = {}
                for variant, model in models[name].items():
                    decoded = decode_action_trace(splits[name][phase], model, trace, 'full_received',
                        block_steps=config['day_block_steps'], retain_squared_error=True, retain_posterior_variance=True)
                    channels[name][variant] = {'loss': _summary(decoded.squared_error, trace.actions, scales[name]),
                        'risk': risk_summary(decoded.squared_error, decoded.posterior_variance, trace.actions, model.measurement_variance)}
                    errors[variant].append(decoded.squared_error)
            parent_arm = {'old_static': 'old_static', 'refresh': 'refresh', 'exact_legacy': 'exact_covariance'}.get(arm)
            if parent_arm:
                retained = attribution['result']['phases'][phase]['arms'][parent_arm]
                if trace.action_sha256 != retained['action_sha256'] or any(
                        channels[n]['legacy']['loss'] != retained['channels'][n]['full_received'] for n in names):
                    raise ValueError('legacy action or mean-prediction replay differs')
            losses[arm] = {v: np.stack(e, axis=-1) for v, e in errors.items()}
            rows[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=config['bytes_per_channel'],
                                    overhead=config['packet_overhead_bytes'])}
        contrasts = {}
        for arm in traces:
            for variant in ('empirical', 'diagonal'):
                contrasts[arm + '__decoder_' + variant + '_vs_legacy'] = _contrast(
                    losses[arm]['legacy'], losses[arm][variant], traces[arm].actions, traces[arm].actions, names, config)
        for variant in ('legacy', 'empirical'):
            contrasts['allocation_empirical_vs_legacy__decoder_' + variant] = _contrast(
                losses['exact_legacy'][variant], losses['exact_empirical'][variant],
                traces['exact_legacy'].actions, traces['exact_empirical'].actions, names, config)
        contrasts['refresh_vs_exact__empirical_decoder'] = _contrast(
            losses['exact_empirical']['empirical'], losses['refresh']['empirical'],
            traces['exact_empirical'].actions, traces['refresh'].actions, names, config)
        phases[phase] = {'arms': rows, 'contrasts': contrasts, 'scheduler_seconds': timings}
    return {'status': 'FIXED_Q_INTERVENTION_COMPLETE__REVIEW_POINT_RISK_AND_ALLOCATION_SEPARATELY',
            'phases': phases, 'process_covariance_fits': fit_rows, 'model_only_pilot_seconds': pilot,
            'legacy_actions_and_mean_losses_reproduced_exactly': True,
            'independent_reproduction': False, 'held_opened': False,
            'fit_boundary': 'Sample00_first_raw_half_only__means_alpha_initialP_and_R_frozen_from_bridge',
            'calibrated_generator_role_or_local_learner_claim': False}
