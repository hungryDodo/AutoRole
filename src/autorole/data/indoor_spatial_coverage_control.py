"""Coverage-constrained analytic controls and native residual-model diagnosis."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_innovation_covariance import prepare_fields, risk_summary
from autorole.data.indoor_spatial_patterns_reporting import decode_action_trace
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule


def residual_audit(values, model) -> dict:
    """Offline source diagnostic, never an input to scheduling or test-time fitting."""
    values = np.asarray(values)
    if values.ndim != 2 or len(values) < 30 or values.shape[1] != model.node_count or not np.isfinite(values).all():
        raise ValueError('invalid residual diagnostic source')
    residual = values[1:] - model.predict_mean(values[:-1])
    variance = residual.var(axis=0)
    if np.any(variance <= 0):
        raise ValueError('degenerate innovation channel')
    lag_rows = {}
    for lag in (1, 2, 3, 12):
        left, right = residual[lag:], residual[:-lag]
        left, right = left - left.mean(axis=0), right - right.mean(axis=0)
        corr = (left.T @ right / len(left)) / np.maximum(left.std(axis=0)[:, None] * right.std(axis=0)[None, :], 1e-15)
        cross = corr.copy()
        np.fill_diagonal(cross, 0)
        lag_rows[str(lag)] = {'self_correlation': np.diag(corr).tolist(),
            'max_absolute_crossnode_correlation': float(np.max(np.abs(cross))),
            'correlation_matrix': corr.tolist()}
    return {'steps': len(residual), 'one_step_mse': np.mean(residual ** 2, axis=0).tolist(),
        'residual_mean': residual.mean(axis=0).tolist(),
        'variance_over_train_Q_diagonal': (variance / np.diag(model.process_covariance)).tolist(),
        'lags': lag_rows, 'boundary': 'offline_diagnostic_only_no_policy_access_no_iid_significance_claim'}


def run_coverage(fit_native, replication_native, empirical, bridge, innovation, config) -> dict:
    names = config['channels']
    models, splits, scales, _, covariances = prepare_fields(fit_native, replication_native, empirical, bridge, config)
    audits = {}
    for name in names:
        train = split_and_bin(fit_native[name], config['rows_per_bin'])[0]
        normalized_train = (train - bridge['result']['fits'][name]['train_mean']) / scales[name]
        audits[name] = {phase: residual_audit(x, models[name]['empirical'])
                       for phase, x in {'train': normalized_train, **splits[name]}.items()}
    pilot = {}
    for q in ('legacy', 'empirical'):
        started = time.perf_counter()
        covariance_schedule(128, [models[n][q] for n in names], count=3, policy='coverage_covariance')
        pilot[q] = time.perf_counter() - started
    steps_total = sum(len(v) for v in splits[names[0]].values())
    if sum(pilot.values()) * steps_total / 128 > config['maximum_scheduler_projection_seconds']:
        raise RuntimeError('coverage pilot exceeds scheduler budget')
    phases, chosen_reference, chosen_candidate = {}, None, None
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        traces = {'refresh': refresh_trace(steps, covariances, anchor_count=2)[0]}
        timings = {}
        for arm, policy, q in (
            ('exact_legacy', 'exact_covariance', 'legacy'), ('exact_empirical', 'exact_covariance', 'empirical'),
            ('age_error_index', 'age_error_index', 'legacy'),
            ('coverage_legacy', 'coverage_covariance', 'legacy'), ('coverage_empirical', 'coverage_covariance', 'empirical')):
            started = time.perf_counter()
            traces[arm] = covariance_schedule(steps, [models[n][q] for n in names], count=3, policy=policy)
            timings[arm] = time.perf_counter() - started
        rows, losses = {}, {}
        for arm, trace in traces.items():
            channels, errors = {}, {'legacy': [], 'empirical': []}
            for name in names:
                channels[name] = {}
                for q in errors:
                    model = models[name][q]
                    decoded = decode_action_trace(splits[name][phase], model, trace, 'full_received',
                        block_steps=config['day_block_steps'], retain_squared_error=True, retain_posterior_variance=True)
                    channels[name][q] = {'loss': _summary(decoded.squared_error, trace.actions, scales[name]),
                        'risk': risk_summary(decoded.squared_error, decoded.posterior_variance, trace.actions, model.measurement_variance)}
                    errors[q].append(decoded.squared_error)
            if arm in ('refresh', 'exact_legacy', 'exact_empirical'):
                parent = innovation['result']['phases'][phase]['arms'][arm]
                if trace.action_sha256 != parent['action_sha256'] or any(
                    channels[n][q] != parent['channels'][n][q] for n in names for q in errors):
                    raise ValueError('inherited loss/risk/action reproduction differs')
            age, maximum_age = np.zeros(trace.actions.shape[1], dtype=int), np.zeros(trace.actions.shape[1], dtype=int)
            for mask in trace.actions[1:]:
                age += 1
                age[mask] = 0
                maximum_age = np.maximum(maximum_age, age)
            rows[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'report_counts_by_node': trace.actions[1:].sum(axis=0).tolist(),
                'maximum_unreported_age_by_node': maximum_age.tolist(),
                'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=config['bytes_per_channel'],
                                    overhead=config['packet_overhead_bytes'])}
            if arm.startswith('coverage_') and maximum_age.max() > trace.actions.shape[1] - 1:
                raise ValueError('coverage guarantee violated')
            losses[arm] = {q: np.stack(e, axis=-1) for q, e in errors.items()}
        if phase == 'selection':
            choose = lambda arms: min(((a, q) for a in arms for q in losses[a]), key=lambda x: (float(losses[x[0]][x[1]].mean()), x))
            chosen_reference = choose(('exact_legacy', 'exact_empirical', 'refresh', 'age_error_index'))
            chosen_candidate = choose(('coverage_legacy', 'coverage_empirical'))
        contrasts = {}
        for scheduler_q in ('legacy', 'empirical'):
            for decoder_q in ('legacy', 'empirical'):
                parent, candidate = 'exact_' + scheduler_q, 'coverage_' + scheduler_q
                contrasts['coverage_' + scheduler_q + '__decoder_' + decoder_q] = _contrast(
                    losses[parent][decoder_q], losses[candidate][decoder_q], traces[parent].actions, traces[candidate].actions, names, config)
        ref, cand = chosen_reference, chosen_candidate
        contrasts['selected_coverage_vs_strongest_reference'] = _contrast(
            losses[ref[0]][ref[1]], losses[cand[0]][cand[1]], traces[ref[0]].actions, traces[cand[0]].actions, names, config)
        phases[phase] = {'arms': rows, 'contrasts': contrasts, 'scheduler_seconds': timings}
    success = all(p['contrasts']['selected_coverage_vs_strongest_reference']['pooled']['3']['absolute_95_interval'][0] > 0
                  for p in phases.values())
    return {'status': 'COVERAGE_SURVIVES_MATCHED_REFERENCES' if success else 'COVERAGE_NOT_ROBUSTLY_SUPERIOR_TO_MATCHED_REFERENCES',
        'phases': phases, 'source_residual_audit': audits, 'model_only_pilot_seconds': pilot,
        'selected_on_sample00': {'reference': list(chosen_reference), 'coverage': list(chosen_candidate)},
        'parents_actions_losses_and_risks_reproduced_exactly': True, 'held_opened': False,
        'independent_reproduction': False, 'role_necessity_or_deployment_claim': False}
