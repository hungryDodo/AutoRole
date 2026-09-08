"""Causal crossed-Q attribution on frozen received-covariance schedules.

This is a dense centralized diagnostic.  It crosses two received-only shadow
states to attribute marginal and correlation effects; it is not a deployable
online covariance estimator or a policy-selection procedure.
"""
from __future__ import annotations

import time

import numpy as np

from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_received_covariance import (
    adaptive_received, cross_covariance, replay_covariance_trajectory,
)
from autorole.data.indoor_spatial_received_covariance_experiment import (
    _diagnostic_summary, _fullbank_shared_loss, _phase_values, _q_stats,
)
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import received_features


_CELL_SOURCES = {
    'diagonal_variance__correlation_variance': ('variance_only', 'variance_only'),
    'diagonal_variance__correlation_full': ('variance_only', 'full'),
    'diagonal_full__correlation_variance': ('full', 'variance_only'),
    'diagonal_full__correlation_full': ('full', 'full'),
}


def cross_q_history(diagonal_history, correlation_history):
    """Cross causal Q histories timestep/channel-wise, returning independent storage.

    The inputs are post-receipt shadow states.  Their row ``t`` is only used by
    replay at decision ``t + 1``; this function cannot make hindsight states
    legal.  The result has no writable or memory alias with either input.
    """
    diagonal = np.asarray(diagonal_history, dtype=np.float64)
    correlation = np.asarray(correlation_history, dtype=np.float64)
    if (diagonal.ndim != 4 or diagonal.shape != correlation.shape
            or diagonal.shape[0] < 3 or diagonal.shape[1] != diagonal.shape[2]
            or not np.isfinite(diagonal).all() or not np.isfinite(correlation).all()):
        raise ValueError('crossed Q histories must be finite (time, node, node, channel) arrays')
    crossed = np.empty_like(diagonal)
    for step in range(diagonal.shape[0]):
        for channel in range(diagonal.shape[-1]):
            crossed[step, :, :, channel] = cross_covariance(
                diagonal[step, :, :, channel], correlation[step, :, :, channel])
    crossed.setflags(write=False)
    return crossed


def _require_design(config):
    if config['gamma'] != 1 / 288 or config['modes'] != ['fixed', 'variance_only', 'full']:
        raise ValueError('Q trajectory cross design differs from frozen received covariance design')
    if (config.get('cross_cells') != list(_CELL_SOURCES)
            or config.get('time_cut') != 'Q_t_minus_1'):
        raise ValueError('Q trajectory cross fixed source/method cells or time cut differs')
    if config['maximum_projection_seconds'] > 180:
        raise ValueError('Q trajectory cross maximum cost exceeds the approved 180 seconds')


def _row(loss, trace, names, shared, positions):
    if np.any(loss[trace.actions[1:]] != 0):
        raise ValueError('received reporter copies differ')
    result = {'channels': {name: _summary(loss[:, :, channel], trace.actions,
                                          np.full(len(positions), shared[channel]))
                           for channel, name in enumerate(names)},
              'per_node_normalized_mse': loss.mean(axis=(0, 2)).tolist()}
    return result


def _metrics(loss, trace, names, shared, positions, day_steps, *, q_history=None, diagnostics=None):
    result = _row(loss, trace, names, shared, positions)
    cut = min(day_steps, len(loss))
    result.update({'first_day': {'steps': cut, 'channel_mse': loss[:cut].mean(axis=(0, 1)).tolist()},
                   'later': {'steps': len(loss) - cut,
                             'channel_mse': loss[cut:].mean(axis=(0, 1)).tolist()
                             if cut < len(loss) else None}})
    if q_history is not None:
        result['adaptation'] = {'q_trajectory': _q_stats(q_history, day_steps),
                                'diagnostics': diagnostics}
    return result


def _assert_parent_channels(actual, parent, *, maximum):
    """Validate retained summaries in their common normalized coordinates."""
    for name, expected in parent['channels'].items():
        for key, value in actual['channels'][name].items():
            difference = float(np.max(np.abs(np.asarray(value) - np.asarray(expected[key]))))
            maximum[0] = max(maximum[0], difference)
            np.testing.assert_allclose(value, expected[key], atol=1e-12, rtol=1e-11)


def _coreport_context(actions):
    """Schedule-only context for whether pair correlations were co-observed."""
    counts = np.asarray(actions[1:], dtype=np.int64).T @ np.asarray(actions[1:], dtype=np.int64)
    upper = counts[np.triu_indices(len(counts), 1)]
    return {'upper_triangle_min_median_max': [int(upper.min()), float(np.median(upper)), int(upper.max())],
            'zero_observed_pairs': int((upper == 0).sum()),
            'interpretation': 'exploratory schedule-only correlation-identifiability context;not an outcome metric'}


def _validate_action_parents(trace, phase, schedule, factorial_parent, received_parent):
    factorial = factorial_parent['result']['phases'][phase][schedule]
    received = received_parent['result']['phases'][phase][schedule]
    if trace.action_sha256 != factorial['action_sha256'] or trace.action_sha256 != received['action_sha256']:
        raise ValueError('crossed Q action replay differs from frozen parents')
    return received


def _pilot(common, bank, fields, splits, positions, config):
    """Time every dense component using zeros only, before opening no new data."""
    trace = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    zero = np.zeros((128, len(positions), len(common)))
    timings, all_started = {}, time.perf_counter()
    started = time.perf_counter()
    shadows = {mode: adaptive_received(zero, common, trace.actions, mode=mode, gamma=config['gamma'])
               for mode in ('variance_only', 'full')}
    timings['two_shadows_seconds'] = time.perf_counter() - started
    started = time.perf_counter()
    fixed = adaptive_received(zero, common, trace.actions, mode='fixed', gamma=config['gamma'])
    timings['fixed_replay_seconds'] = time.perf_counter() - started
    started = time.perf_counter()
    histories = {cell: cross_q_history(shadows[diagonal]['q_history'], shadows[correlation]['q_history'])
                 for cell, (diagonal, correlation) in _CELL_SOURCES.items()}
    timings['cross_composition_seconds'] = time.perf_counter() - started
    replayed, replay_timings = {}, {}
    for cell, history in histories.items():
        started = time.perf_counter()
        replayed[cell] = replay_covariance_trajectory(zero, common, trace.actions, history)
        replay_timings[cell] = time.perf_counter() - started
    timings['trajectory_replay_seconds_by_cell'] = replay_timings
    started = time.perf_counter()
    # This is the retained old-coordinate fullbank baseline, converted later.
    fullbank = received_features(zero, [bank[name] for name in config['channels']], trace.actions)
    timings['fullbank_replay_seconds'] = time.perf_counter() - started
    # Keep fixed live so its replay is included in the measured operation.
    if fixed['base'].shape != zero[1:].shape:
        raise AssertionError('fixed pilot replay shape differs')
    # Time the same dense Q summaries, per-arm metrics, and all contrasts that
    # the native evaluator retains.  Zeros do not inspect source targets.
    unit_scales, names = np.ones(len(common)), config['channels']
    losses = {'fixed': fixed['base'] ** 2,
              **{cell: base ** 2 for cell, base in replayed.items()},
              'fullbank_mixture': fullbank['base'] ** 2}
    for mode in ('variance_only', 'full'):
        _diagnostic_summary(shadows[mode]['diagnostics'], config['day_block_steps'])
    _q_stats(fixed['q_history'], config['day_block_steps'])
    _diagnostic_summary(fixed['diagnostics'], config['day_block_steps'])
    for history in histories.values():
        _q_stats(history, config['day_block_steps'])
    _coreport_context(trace.actions)
    for loss in losses.values():
        _metrics(loss, trace, names, unit_scales, positions, config['day_block_steps'])
    for cell in _CELL_SOURCES:
        _contrast(losses['fixed'], losses[cell], trace.actions, trace.actions, names, config)
        _contrast(losses['fullbank_mixture'], losses[cell], trace.actions, trace.actions, names, config)
    for reference, candidate in (
            ('diagonal_variance__correlation_variance', 'diagonal_variance__correlation_full'),
            ('diagonal_full__correlation_variance', 'diagonal_full__correlation_full'),
            ('diagonal_variance__correlation_variance', 'diagonal_full__correlation_variance'),
            ('diagonal_variance__correlation_full', 'diagonal_full__correlation_full')):
        _contrast(losses[reference], losses[candidate], trace.actions, trace.actions, names, config)
    core_seconds = (timings['two_shadows_seconds'] + timings['fixed_replay_seconds']
                    + timings['cross_composition_seconds'] + sum(replay_timings.values())
                    + timings['fullbank_replay_seconds'])
    timings['postprocessing_seconds'] = max(0.0, time.perf_counter() - all_started - core_seconds)
    timings['charged_shadow_and_replay_seconds_by_cross_arm'] = {
        cell: timings['two_shadows_seconds'] + timings['cross_composition_seconds'] / len(_CELL_SOURCES)
        + replay_timings[cell] for cell in _CELL_SOURCES}
    measured = core_seconds + timings['postprocessing_seconds']
    projected = measured / 128 * 2 * sum(len(rows) for rows in splits[config['channels'][0]].values())
    return projected, timings


def run_q_trajectory_cross(fit_native, replication_native, empirical, bridge, portable_parent,
                           factorial_parent, received_parent, config, positions):
    """Run the fixed 2x2 diagonal/correlation causal attribution evaluator.

    Its exact API extends ``run_received_covariance`` by inserting
    ``received_parent`` immediately before ``config, positions``.  Both parent
    arguments are result envelopes with their payload under ``result``.
    """
    _require_design(config)
    names, gamma = config['channels'], config['gamma']
    models, splits, scales, bank = prepare_expert_bank(
        fit_native, replication_native, empirical, bridge, config)
    fits = {name: fit_portable(split_and_bin(fit_native[name], config['rows_per_bin'])[0], positions,
                               config['portable_grid']) for name in names}
    if fits != portable_parent['result']['fits']:
        raise ValueError('crossed Q frozen portable fit differs')
    means = np.array([fits[name]['mean'] for name in names])
    shared = np.array([fits[name]['scale'] for name in names])
    common = [instantiate_bank(fits[name], positions, 'common')[2] for name in names]
    fields = [models[name]['legacy'] for name in names]
    projected, pilot_timings = _pilot(common, bank, fields, splits, positions, config)
    if projected > config['maximum_projection_seconds']:
        return {'status': 'Q_TRAJECTORY_CROSS_PILOT_COST_EXCEEDED',
                'projected_seconds': projected, 'maximum_seconds': config['maximum_projection_seconds'],
                'pilot_timings_seconds': pilot_timings, 'native_evaluation_executed': False,
                'held_opened': False,
                'scope': 'model_only_zero_field_cost_pilot;no_new_quality_result'}

    phases, maximum = {}, [0.0]
    for phase in ('selection', 'replication'):
        z = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
        rows = {}
        for schedule, schedule_fields in {
                'coverage_legacy': fields,
                'ensemble_coverage': [model for channel in bank.values() for model in channel]}.items():
            trace = covariance_schedule(len(z), schedule_fields, count=3, policy='coverage_covariance')
            expected = _validate_action_parents(trace, phase, schedule, factorial_parent, received_parent)
            timings, all_started, started = {}, time.perf_counter(), time.perf_counter()
            shadows = {mode: adaptive_received(z, common, trace.actions, mode=mode, gamma=gamma)
                       for mode in ('variance_only', 'full')}
            timings['two_shadows_seconds'] = time.perf_counter() - started
            started = time.perf_counter()
            fixed = adaptive_received(z, common, trace.actions, mode='fixed', gamma=gamma)
            timings['fixed_replay_seconds'] = time.perf_counter() - started
            histories = {}
            started = time.perf_counter()
            for cell, (diagonal, correlation) in _CELL_SOURCES.items():
                histories[cell] = cross_q_history(shadows[diagonal]['q_history'], shadows[correlation]['q_history'])
            timings['cross_composition_seconds'] = time.perf_counter() - started
            bases, losses, replay_timings = {}, {}, {}
            for cell, history in histories.items():
                started = time.perf_counter()
                bases[cell] = replay_covariance_trajectory(z, common, trace.actions, history)
                losses[cell] = (bases[cell] - z[1:]) ** 2
                replay_timings[cell] = time.perf_counter() - started
            timings['trajectory_replay_seconds_by_cell'] = replay_timings
            for cell, shadow in (('diagonal_variance__correlation_variance', shadows['variance_only']),
                                 ('diagonal_full__correlation_full', shadows['full'])):
                np.testing.assert_allclose(bases[cell], shadow['base'], atol=1e-12, rtol=1e-11)
            losses['fixed'] = (fixed['base'] - z[1:]) ** 2
            arms = {'fixed': _metrics(losses['fixed'], trace, names, shared, positions,
                                      config['day_block_steps'], q_history=fixed['q_history'],
                                      diagnostics=_diagnostic_summary(
                                          fixed['diagnostics'], config['day_block_steps']))}
            _assert_parent_channels(arms['fixed'], expected['arms']['fixed'], maximum=maximum)
            for mode, cell in (('variance_only', 'diagonal_variance__correlation_variance'),
                               ('full', 'diagonal_full__correlation_full')):
                parent_row = _metrics(losses[cell], trace, names, shared, positions, config['day_block_steps'],
                                      q_history=histories[cell],
                                      diagnostics=_diagnostic_summary(
                                          shadows[mode]['diagnostics'], config['day_block_steps']))
                _assert_parent_channels(parent_row, expected['arms'][mode], maximum=maximum)
                arms[cell] = parent_row
            for cell, history in histories.items():
                if cell not in arms:
                    diagonal, correlation = _CELL_SOURCES[cell]
                    arms[cell] = _metrics(losses[cell], trace, names, shared, positions, config['day_block_steps'],
                                          q_history=history,
                                          diagnostics={'diagonal_shadow': diagonal, 'correlation_shadow': correlation})
            started = time.perf_counter()
            old_z = np.stack([splits[name][phase] for name in names], axis=-1)
            fullbank = received_features(old_z, [bank[name] for name in names], trace.actions)
            fullbank_loss = _fullbank_shared_loss(fullbank['base'], old_z,
                np.stack([scales[name] for name in names], axis=-1), shared)
            timings['fullbank_replay_seconds'] = time.perf_counter() - started
            arms['fullbank_mixture'] = _metrics(fullbank_loss, trace, names, shared, positions,
                                                config['day_block_steps'])
            _assert_parent_channels(arms['fullbank_mixture'], expected['arms']['fullbank_mixture'], maximum=maximum)
            losses['fullbank_mixture'] = fullbank_loss
            contrasts = {}
            for cell in _CELL_SOURCES:
                contrasts[cell + '_vs_fixed'] = _contrast(losses['fixed'], losses[cell], trace.actions,
                                                            trace.actions, names, config)
                contrasts[cell + '_vs_fullbank'] = _contrast(losses['fullbank_mixture'], losses[cell],
                                                               trace.actions, trace.actions, names, config)
            contrasts.update({
                'correlation_full_vs_variance__given_diagonal_variance': _contrast(
                    losses['diagonal_variance__correlation_variance'], losses['diagonal_variance__correlation_full'],
                    trace.actions, trace.actions, names, config),
                'correlation_full_vs_variance__given_diagonal_full': _contrast(
                    losses['diagonal_full__correlation_variance'], losses['diagonal_full__correlation_full'],
                    trace.actions, trace.actions, names, config),
                'diagonal_full_vs_variance__given_correlation_variance': _contrast(
                    losses['diagonal_variance__correlation_variance'], losses['diagonal_full__correlation_variance'],
                    trace.actions, trace.actions, names, config),
                'diagonal_full_vs_variance__given_correlation_full': _contrast(
                    losses['diagonal_variance__correlation_full'], losses['diagonal_full__correlation_full'],
                    trace.actions, trace.actions, names, config),
            })
            core_seconds = (timings['two_shadows_seconds'] + timings['fixed_replay_seconds']
                            + timings['cross_composition_seconds'] + sum(replay_timings.values())
                            + timings['fullbank_replay_seconds'])
            timings['postprocessing_seconds'] = max(0.0, time.perf_counter() - all_started - core_seconds)
            timings['charged_shadow_and_replay_seconds_by_cross_arm'] = {
                cell: timings['two_shadows_seconds'] + timings['cross_composition_seconds'] / len(_CELL_SOURCES)
                + replay_timings[cell] for cell in _CELL_SOURCES}
            rows[schedule] = {'arms': arms, 'contrasts': contrasts, 'action_sha256': trace.action_sha256,
                              'work': vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9),
                              'co_report_context': _coreport_context(trace.actions),
                              'timings_seconds': timings,
                              'causal_attribution': 'Q_history[t-1];two received-only shadows;not a new estimator'}
        phases[phase] = rows
    return {'status': 'Q_TRAJECTORY_CROSS_DEVELOPMENT_ATTRIBUTION_COMPLETE', 'phases': phases,
            'projected_seconds': projected, 'pilot_timings_seconds': pilot_timings,
            'parent_summary_max_absolute_error': maximum[0],
            'parent_replay_within_declared_tolerance': True,
            'uncrossed_trajectories_match_shadow_predictions': True,
            'held_opened': False, 'independent_reproduction': False, 'role_or_local_int8_claim': False,
            'scope': 'development_N13_dense_central_causal_attribution;not_deployable_local_int8_or_role_policy',
            'semantic_method_deviations': [
                'all Q states are received-only shadows and replay uses Q_history[t-1]',
                'crossed cells use covariance congruence only for causal attribution, not online fitting',
                'fullbank remains a fixed old-coordinate reference converted into common normalized coordinates',
            ]}


__all__ = ('cross_q_history', 'run_q_trajectory_cross')
