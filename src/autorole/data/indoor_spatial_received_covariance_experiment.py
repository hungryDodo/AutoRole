"""Received-only adaptive covariance replay on frozen indoor schedules.

This is a centralized dense-filter development evaluator.  It neither selects a
role policy nor establishes a local or integer implementation.
"""
from __future__ import annotations

import time

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import bin_field
from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import received_features


def _phase_values(fit_native, replication_native, names, config, means, shared, phase):
    raw = [split_and_bin(fit_native[name], config['rows_per_bin'])[1] if phase == 'selection'
           else bin_field(replication_native[name], config['rows_per_bin']) for name in names]
    return (np.stack(raw, axis=-1) - means) / shared


def _q_stats(history, day_steps):
    """Keep compact adaptation evidence rather than an enormous covariance history."""
    q = np.asarray(history)
    if q.ndim != 4 or len(q) < 1:
        raise ValueError('adaptive covariance history shape differs')
    # np.diagonal returns (time, channel, node), intentionally retaining both.
    diagonal = np.diagonal(q, axis1=1, axis2=2)
    condition = np.stack([[np.linalg.cond(row[:, :, c]) for c in range(q.shape[-1])] for row in q])
    return {'initial_process_covariance': q[0].tolist(), 'final_process_covariance': q[-1].tolist(),
            'per_day_process_variance': [diagonal[start:min(start + day_steps, len(q))].mean(axis=0).tolist()
                                          for start in range(0, len(q), day_steps)],
            'per_day_condition_number': [condition[start:min(start + day_steps, len(q))].mean(axis=0).tolist()
                                         for start in range(0, len(q), day_steps)]}


def _fullbank_shared_loss(old_base, old_values, legacy_scales, shared_scales):
    """Express old-bank normalized error in the common portable coordinates."""
    old_base, old_values = np.asarray(old_base), np.asarray(old_values)
    legacy_scales, shared_scales = np.asarray(legacy_scales), np.asarray(shared_scales)
    if (old_base.ndim != 3 or old_values.shape != (len(old_base) + 1, *old_base.shape[1:])
            or legacy_scales.shape != old_base.shape[1:] or shared_scales.shape != (old_base.shape[-1],)):
        raise ValueError('old-bank/common coordinate shapes differ')
    old_error = (old_base - old_values[1:]) ** 2
    result = old_error * legacy_scales ** 2 / shared_scales ** 2
    if result.shape != old_base.shape:
        raise AssertionError('old-bank/common coordinate conversion broadcast differs')
    return result


def _diagnostic_summary(diagnostics, day_steps):
    """JSON-safe, channel-preserving traces for the adaptive core."""
    result = {'mode': diagnostics['mode'], 'gamma': float(diagnostics['gamma'])}
    for name in ('innovation_condition_number', 'conditional_moment_trace', 'process_trace_update'):
        values = np.asarray(diagnostics[name])
        result[name] = {'min_by_channel': values.min(axis=0).tolist(),
                        'mean_by_channel': values.mean(axis=0).tolist(),
                        'max_by_channel': values.max(axis=0).tolist(),
                        'per_day_mean_by_channel': [values[start:start + day_steps].mean(axis=0).tolist()
                                                    for start in range(0, len(values), day_steps)]}
    return result


def run_received_covariance(fit_native, replication_native, empirical, bridge, portable_parent,
                            factorial_parent, config, positions):
    """Evaluate fixed and two received-only covariance adaptation modes."""
    from autorole.data.indoor_spatial_received_covariance import adaptive_received

    names = config['channels']
    gamma = config['gamma']
    if gamma != 1 / 288 or config['modes'] != ['fixed', 'variance_only', 'full']:
        raise ValueError('received covariance design differs')
    models, splits, scales, bank = prepare_expert_bank(
        fit_native, replication_native, empirical, bridge, config)
    fits = {name: fit_portable(split_and_bin(fit_native[name], config['rows_per_bin'])[0], positions,
                               config['portable_grid']) for name in names}
    if fits != portable_parent['result']['fits']:
        raise ValueError('received covariance frozen fit differs')
    means = np.array([fits[name]['mean'] for name in names])
    shared = np.array([fits[name]['scale'] for name in names])
    common = [instantiate_bank(fits[name], positions, 'common')[2] for name in names]
    fields = [models[name]['legacy'] for name in names]
    pilot = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    started = time.perf_counter()
    for mode in config['modes']:
        pilot_result = adaptive_received(np.zeros((128, len(positions), len(names))), common, pilot.actions,
                                         mode=mode, gamma=gamma)
        _q_stats(pilot_result['q_history'], config['day_block_steps'])
        _diagnostic_summary(pilot_result['diagnostics'], config['day_block_steps'])
    received_features(np.zeros((128, len(positions), len(names))), [bank[name] for name in names], pilot.actions)
    projected = (time.perf_counter() - started) / 128 * 2 * sum(len(v) for v in splits[names[0]].values())
    if projected > config['maximum_projection_seconds']:
        return {'status': 'RECEIVED_COVARIANCE_PILOT_COST_EXCEEDED',
                'projected_seconds': projected, 'maximum_seconds': config['maximum_projection_seconds'],
                'native_evaluation_executed': False, 'held_opened': False,
                'scope': 'model_only_zero_field_cost_pilot;no_new_quality_result'}

    phases, replay_max = {}, 0.0
    for phase in ('selection', 'replication'):
        z = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
        rows, losses = {}, {}
        for schedule, schedule_fields in {
                'coverage_legacy': fields,
                'ensemble_coverage': [model for channel in bank.values() for model in channel]}.items():
            trace = covariance_schedule(len(z), schedule_fields, count=3, policy='coverage_covariance')
            expected = factorial_parent['result']['phases'][phase][schedule]
            if trace.action_sha256 != expected['action_sha256']:
                raise ValueError('received covariance action replay differs')
            arm_rows, arm_losses = {}, {}
            for mode in config['modes']:
                result = adaptive_received(z, common, trace.actions, mode=mode, gamma=gamma)
                loss = (result['base'] - z[1:]) ** 2
                arm_losses[mode] = loss
                channel_rows = {name: _summary(loss[:, :, c], trace.actions, np.full(len(positions), shared[c]))
                                for c, name in enumerate(names)}
                if np.any(loss[trace.actions[1:]] != 0):
                    raise ValueError('received covariance reporter copies differ')
                if mode == 'fixed':
                    reference = expected['arms']['common_111']['channels']
                    for name in names:
                        for key, value in channel_rows[name].items():
                            delta = float(np.max(np.abs(np.asarray(value) - np.asarray(reference[name][key]))))
                            replay_max = max(replay_max, delta)
                            np.testing.assert_allclose(value, reference[name][key], rtol=1e-11, atol=1e-12)
                cut = min(config['day_block_steps'], len(loss))
                arm_rows[mode] = {'channels': channel_rows,
                    'first_day': {'steps': cut, 'channel_mse': loss[:cut].mean(axis=(0, 1)).tolist()},
                    'later': {'steps': len(loss) - cut,
                              'channel_mse': loss[cut:].mean(axis=(0, 1)).tolist() if cut < len(loss) else None},
                    'per_node_normalized_mse': loss.mean(axis=(0, 2)).tolist(),
                    'adaptation': {**_q_stats(result['q_history'], config['day_block_steps']),
                                   'diagnostics': _diagnostic_summary(result['diagnostics'], config['day_block_steps'])}}
            old_z = np.stack([splits[name][phase] for name in names], axis=-1)
            fullbank = received_features(old_z, [bank[name] for name in names], trace.actions)
            fullbank_loss = _fullbank_shared_loss(fullbank['base'], old_z,
                                                   np.stack([scales[name] for name in names], axis=-1), shared)
            arm_losses['fullbank_mixture'] = fullbank_loss
            full_rows = {name: _summary(fullbank_loss[:, :, c], trace.actions,
                                        np.full(len(positions), shared[c])) for c, name in enumerate(names)}
            for name in names:
                for key, value in full_rows[name].items():
                    delta = float(np.max(np.abs(np.asarray(value) - np.asarray(
                        expected['arms']['fullbank_mixture']['channels'][name][key]))))
                    replay_max = max(replay_max, delta)
                    np.testing.assert_allclose(value, expected['arms']['fullbank_mixture']['channels'][name][key],
                                               rtol=1e-11, atol=1e-12)
            arm_rows['fullbank_mixture'] = {'channels': full_rows,
                'first_day': {'steps': min(config['day_block_steps'], len(fullbank_loss)),
                              'channel_mse': fullbank_loss[:config['day_block_steps']].mean(axis=(0, 1)).tolist()},
                'later': {'steps': max(0, len(fullbank_loss) - config['day_block_steps']),
                          'channel_mse': fullbank_loss[config['day_block_steps']:].mean(axis=(0, 1)).tolist()
                          if len(fullbank_loss) > config['day_block_steps'] else None},
                'per_node_normalized_mse': fullbank_loss.mean(axis=(0, 2)).tolist()}
            contrasts = {f'{mode}_vs_fixed': _contrast(arm_losses['fixed'], arm_losses[mode], trace.actions,
                         trace.actions, names, config) for mode in ('variance_only', 'full')}
            contrasts.update({f'{mode}_vs_fullbank': _contrast(arm_losses['fullbank_mixture'], arm_losses[mode],
                              trace.actions, trace.actions, names, config) for mode in config['modes']})
            contrasts['full_vs_variance_only'] = _contrast(arm_losses['variance_only'], arm_losses['full'],
                trace.actions, trace.actions, names, config)
            rows[schedule] = {'arms': arm_rows, 'contrasts': contrasts, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9)}
        phases[phase] = rows
    full_positive = all(
        rows['contrasts']['full_vs_fixed']['pooled']['3']['absolute_95_interval'][0] > 0
        for phase in phases.values() for rows in phase.values())
    return {'status': ('RECEIVED_COVARIANCE_FULL_POSITIVE_VS_FIXED_DEVELOPMENT_ONLY' if full_positive
                       else 'RECEIVED_COVARIANCE_NO_POSITIVE_3DAY_ADVANTAGE__DIAGNOSIS_ONLY'),
            'full_positive_paired_3day_vs_fixed_every_phase_schedule': full_positive, 'phases': phases,
            'projected_seconds': projected, 'parent_summary_max_absolute_error': replay_max,
            'parent_replay_within_declared_tolerance': True, 'held_opened': False,
            'independent_reproduction': False, 'role_or_local_int8_claim': False,
            'scope': 'development_N13_central_dense_received_only_adaptation;not_local_int8_or_measured_energy',
            'semantic_method_deviations': [
                'full_and_variance_only_are_online_conditional_second_moment_updates_not_full_likelihood_EM',
                'adapted_Q_is_used_only_on_the_following prediction step',
                'reported values are copied after Kalman assimilation while posterior P remains the noisy update approximation',
                'fullbank_mixture remains a fixed stronger old-bank reference in its original per-node coordinates',
            ]}
