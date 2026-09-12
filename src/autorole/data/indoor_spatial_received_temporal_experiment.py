"""Matched received-only AR2 state versus frozen RW and fullbank controls."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_compact_q import compact_q
from autorole.data.indoor_spatial_grouped_causal_bridge import vector_work
from autorole.data.indoor_spatial_pair_observation import _prepare, _schedule_support, _trimmed_pair_schedule
from autorole.data.indoor_spatial_q_trajectory_cross import _metrics
from autorole.data.indoor_spatial_rank_replay import replay_rank_belief, replay_residual_belief
from autorole.data.indoor_spatial_received_covariance import adaptive_received
from autorole.data.indoor_spatial_received_covariance_experiment import _diagnostic_summary, _fullbank_shared_loss, _phase_values
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_shared_residual import received_features
from autorole.data.indoor_spatial_temporal_state import fit_temporal_parameters, replay_temporal_state


ARMS = ('fixed', 'fullbank_mixture', 'ar2_same_q', 'ar2_refit_q')
FULLQ_ARM = 'ar2_full_q'
ADAPTIVE_ARMS = ('ar2_variance_adapt', 'ar2_full_adapt')
OBSERVED_ARM = 'ar2_observed_residual_adapt'
GATED_ARM = 'ar2_support_gated_full_adapt'
COMPACT_Q_ARMS = ('ar2_diagonal_q', 'ar2_rank3_diagonal_q')
COMPACT_Q_RANK = 3
RANK_BELIEF_ARM = 'ar2_rank9_belief_q3'
RESIDUAL_BELIEF_ARMS = ('ar2_rank9_diagonal_residual', 'ar2_rank9_node_block_residual')
RESIDUAL_MODES = ('diagonal', 'node_block')
BELIEF_RANK = 9
SEEDS = (2026090801, 2026090802)
SCHEDULE = 'pair_balanced_13'


def _compact_rank(config):
    rank = config.get('compact_rank')
    if not isinstance(rank, int) or isinstance(rank, bool) or rank != COMPACT_Q_RANK:
        raise ValueError('temporal compact Q rank must be exactly 3')
    return rank


def _belief_rank(config):
    rank = config.get('belief_rank')
    if not isinstance(rank, int) or isinstance(rank, bool) or rank != BELIEF_RANK:
        raise ValueError('temporal rank belief rank must be exactly 9')
    return rank


def _residual_modes(config):
    modes = config.get('residual_modes')
    if modes != list(RESIDUAL_MODES):
        raise ValueError("residual modes must be exactly ['diagonal', 'node_block']")
    return modes


def require_design(config):
    fullq = config.get('temporal_fullq_attribution', False)
    if not isinstance(fullq, bool):
        raise ValueError('temporal_fullq_attribution must be boolean')
    adaptive = config.get('temporal_adaptation', False)
    if not isinstance(adaptive, bool) or (adaptive and not fullq):
        raise ValueError('temporal adaptation requires full-Q controls')
    compact = config.get('temporal_compact_q', False)
    if not isinstance(compact, bool):
        raise ValueError('temporal compact Q must be boolean')
    if compact:
        _compact_rank(config)
    if compact and (not fullq or adaptive or config.get('temporal_observed_residual', False)):
        raise ValueError('temporal compact Q requires full-Q controls and is incompatible with adaptation or observed residual')
    rank_belief = config.get('temporal_rank_belief', False)
    if not isinstance(rank_belief, bool):
        raise ValueError('temporal rank belief must be boolean')
    if rank_belief:
        if not compact:
            raise ValueError('temporal rank belief requires temporal compact Q')
        _belief_rank(config)
    residual_belief = config.get('temporal_residual_belief', False)
    if not isinstance(residual_belief, bool):
        raise ValueError('temporal residual belief must be boolean')
    if residual_belief:
        if not rank_belief:
            raise ValueError('temporal residual belief requires temporal rank belief')
        _belief_rank(config)
        _residual_modes(config)
    expected = {'models': list(_arms(config)), 'schedules': [SCHEDULE], 'roster_seeds': list(SEEDS),
                'reporter_copy': 'output_only', 'pilot_steps': 512, 'maximum_projection_seconds': 180,
                'campaigns': ['Sample00', 'Sample01'], 'channels': ['temperature_c', 'humidity_percent'],
                'held_opened': False, 'node_count': 13, 'cycle_steps': 26, 'reports_per_step': 3,
                'rows_per_bin': 30, 'gamma': 1 / 288, 'day_block_steps': 288,
                'block_days': [1, 3], 'bootstrap_samples': 2000, 'bootstrap_seed': 2026090704,
                'bytes_per_channel': 4, 'packet_overhead_bytes': 9,
                'portable_grid': {'length_ratios': [.5, 1., 2.], 'common_weights': [0., .5, .9],
                                  'nuggets': [.05, .2, .5, 1.]},
                'truncation': 'bootstrap_plus_whole26step_cycles_only_terminal_remainder'}
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('received temporal fixed source/method bounds differ')


def _arms(config):
    observed = config.get('temporal_observed_residual', False)
    if not isinstance(observed, bool) or (observed and not config.get('temporal_adaptation', False)):
        raise ValueError('observed residual requires temporal adaptation controls')
    compact = config.get('temporal_compact_q', False)
    if not isinstance(compact, bool):
        raise ValueError('temporal compact Q must be boolean')
    if compact:
        _compact_rank(config)
    if compact and (not config.get('temporal_fullq_attribution', False)
                    or config.get('temporal_adaptation', False) or observed):
        raise ValueError('invalid temporal compact Q controls')
    rank_belief = config.get('temporal_rank_belief', False)
    if not isinstance(rank_belief, bool):
        raise ValueError('temporal rank belief must be boolean')
    if rank_belief:
        if not compact:
            raise ValueError('temporal rank belief requires temporal compact Q')
        _belief_rank(config)
    residual_belief = config.get('temporal_residual_belief', False)
    if not isinstance(residual_belief, bool):
        raise ValueError('temporal residual belief must be boolean')
    if residual_belief:
        if not rank_belief:
            raise ValueError('temporal residual belief requires temporal rank belief')
        _residual_modes(config)
    return (ARMS + ((FULLQ_ARM,) if config.get('temporal_fullq_attribution', False) else ())
            + (ADAPTIVE_ARMS if config.get('temporal_adaptation', False) else ())
            + ((GATED_ARM, OBSERVED_ARM) if observed else ())
            + (COMPACT_Q_ARMS if compact else ())
            + ((RANK_BELIEF_ARM,) if rank_belief else ())
            + (RESIDUAL_BELIEF_ARMS if residual_belief else ()))


def _daily(loss, day_steps):
    return {'loss_sums_by_day_node_channel': [loss[start:start + day_steps].sum(axis=0).tolist()
                for start in range(0, len(loss), day_steps)],
            'step_counts_by_day': [min(day_steps, len(loss) - start) for start in range(0, len(loss), day_steps)],
            'day_origin': 'first_post_bootstrap_step', 'terminal_partial_day_retained': True}


def _evaluate(values, old_values, common, bank, scales, shared, names, positions, trace, fits, config,
              full_q_by_channel=None, *, selected_arms=None, return_losses=False):
    active_arms = tuple(_arms(config) if selected_arms is None else selected_arms)
    if (not active_arms or len(set(active_arms)) != len(active_arms)
            or any(arm not in _arms(config) for arm in active_arms)):
        raise ValueError('invalid explicit temporal evaluator arm subset')
    if (FULLQ_ARM in active_arms or any(arm in active_arms for arm in (*COMPACT_Q_ARMS, RANK_BELIEF_ARM,
                                                                        *RESIDUAL_BELIEF_ARMS))) and full_q_by_channel is None:
        raise ValueError('full-Q attribution requires saved residual_second_moment covariances')
    started, timings, losses = time.perf_counter(), {}, {}
    masked = np.where(trace.actions[:, :, None], values, np.nan)
    arm_rows = {}
    if 'fixed' in active_arms:
        stamp = time.perf_counter()
        fixed = adaptive_received(masked, common, trace.actions, mode='fixed', gamma=config['gamma'], reporter_copy='output_only')
        losses['fixed'] = (fixed['base'] - values[1:]) ** 2
        timings['fixed_seconds'] = time.perf_counter() - stamp
        arm_rows['fixed'] = _metrics(losses['fixed'], trace, names, shared, positions, config['day_block_steps'],
            q_history=fixed['q_history'], diagnostics=_diagnostic_summary(fixed['diagnostics'], config['day_block_steps']))
    if 'fullbank_mixture' in active_arms:
        stamp = time.perf_counter()
        # Legacy finite-only API gets placeholders, never hidden source values.
        bank_input = np.where(trace.actions[:, :, None], old_values, 0.)
        fullbank = received_features(bank_input, [bank[name] for name in names], trace.actions, reporter_copy='output_only')
        losses['fullbank_mixture'] = _fullbank_shared_loss(fullbank['base'], old_values,
            np.stack([scales[name] for name in names], axis=-1), shared)
        timings['fullbank_seconds'] = time.perf_counter() - stamp
        arm_rows['fullbank_mixture'] = _metrics(losses['fullbank_mixture'], trace, names, shared, positions, config['day_block_steps'])
    work, finals, compact_diagnostics = {}, {}, {}
    actions = np.asarray([np.flatnonzero(row) for row in trace.actions[1:]])
    for arm in (arm for arm in active_arms if arm not in ARMS[:2]):
        stamp, predictions = time.perf_counter(), []
        work[arm], finals[arm] = {}, {}
        for channel, name in enumerate(names):
            fit = fits[name]
            options = {}
            fit_arm = arm
            compact = None
            if arm in (*ADAPTIVE_ARMS, GATED_ARM, OBSERVED_ARM):
                fit_arm = 'ar2_refit_q'
                mode = ('observed_residual' if arm == OBSERVED_ARM else
                        'support_gated_full' if arm == GATED_ARM else
                        'variance_only' if arm == ADAPTIVE_ARMS[0] else 'full')
                options = {'adaptation': mode,
                           'gamma': config['gamma']}
            rank_belief = arm == RANK_BELIEF_ARM
            residual_mode = (RESIDUAL_MODES[RESIDUAL_BELIEF_ARMS.index(arm)]
                             if arm in RESIDUAL_BELIEF_ARMS else None)
            if arm == FULLQ_ARM:
                process_covariance = full_q_by_channel[name]
            elif arm in (*COMPACT_Q_ARMS, RANK_BELIEF_ARM, *RESIDUAL_BELIEF_ARMS):
                compact = compact_q(full_q_by_channel[name], 0 if arm == COMPACT_Q_ARMS[0] else COMPACT_Q_RANK)
                # The validated compact representation is intentionally materialized:
                # replay_temporal_state remains the existing dense reference filter.
                process_covariance = compact.reconstruction
            else:
                process_covariance = fit['process_covariances'][fit_arm]
            if rank_belief:
                # This arm intentionally shares the rank-3-plus-diagonal Q
                # reconstruction with ar2_rank3_diagonal_q.  Its only added
                # approximation is the rank-9 persistent posterior factor.
                compact = compact_q(full_q_by_channel[name], COMPACT_Q_RANK)
                process_covariance = compact.reconstruction
                result = replay_rank_belief(masked[:, :, channel], actions, fit['coefficients'],
                    process_covariance, fit['initial_covariance'], fit['measurement_variance'],
                    rank=BELIEF_RANK)
            elif residual_mode is not None:
                result = replay_residual_belief(masked[:, :, channel], actions, fit['coefficients'],
                    process_covariance, fit['initial_covariance'], fit['measurement_variance'],
                    rank=BELIEF_RANK, residual_mode=residual_mode)
            else:
                result = replay_temporal_state(masked[:, :, channel], actions, fit['coefficients'],
                    process_covariance, fit['initial_covariance'], fit['measurement_variance'], **options)
            np.testing.assert_array_equal(result['report_mask'], trace.actions[1:])
            predictions.append(result['base'])
            work[arm][name] = result['work']
            if rank_belief:
                # The adapter uses dense F and bootstrap P0 setup, but does
                # not retain or report a dense posterior covariance.
                work[arm][name].update({
                    'setup_dense_transition_scalars': int((3 * len(positions)) ** 2),
                    'setup_dense_initial_covariance_scalars': int((3 * len(positions)) ** 2),
                    'setup_dense_process_covariance_scalars': int(process_covariance.size),
                })
                discarded = np.asarray(result['discarded_trace'])
                finals[arm][name] = {'state': result['final_state'].tolist(),
                                     'factor': result['final_factor'].tolist()}
                compact_diagnostics.setdefault(arm, {})[name] = {
                    'process_representation': 'rank3_plus_diagonal_reconstruction',
                    'process_rank': COMPACT_Q_RANK,
                    'belief_rank': BELIEF_RANK,
                    'posterior_factor_scalars': int(result['final_factor'].size),
                    'posterior_mean_scalars': int(result['final_state'].size),
                    'discarded_trace_summary': {'steps': int(discarded.size),
                        'sum': float(discarded.sum()), 'mean': float(discarded.mean()),
                        'max': float(discarded.max())},
                    'discarded_trace_by_day': {
                        'sums': [float(discarded[start:start + config['day_block_steps']].sum())
                                 for start in range(0, len(discarded), config['day_block_steps'])],
                        'step_counts': [int(len(discarded[start:start + config['day_block_steps']]))
                                        for start in range(0, len(discarded), config['day_block_steps'])],
                        'day_origin': 'first_post_bootstrap_step',
                    },
                    'dense_posterior_covariance_materialized': False,
                }
            elif residual_mode is not None:
                work[arm][name].update({
                    'setup_dense_transition_scalars': int((3 * len(positions)) ** 2),
                    'setup_dense_initial_covariance_scalars': int((3 * len(positions)) ** 2),
                    'setup_dense_process_covariance_scalars': int(process_covariance.size),
                })
                residual_trace = np.asarray([item['residual_trace'] for item in result['projection_diagnostics']])
                finals[arm][name] = {'state': result['final_state'].tolist(),
                                     'covariance': result['final_covariance'].tolist()}
                compact_diagnostics.setdefault(arm, {})[name] = {
                    'process_representation': 'rank3_plus_diagonal_reconstruction',
                    'process_rank': COMPACT_Q_RANK, 'belief_rank': BELIEF_RANK,
                    'residual_mode': residual_mode,
                    'posterior_covariance_scalars': int(result['final_covariance'].size),
                    'posterior_mean_scalars': int(result['final_state'].size),
                    'residual_trace_by_day': {
                        'sums': [float(residual_trace[start:start + config['day_block_steps']].sum())
                                 for start in range(0, len(residual_trace), config['day_block_steps'])],
                        'step_counts': [int(len(residual_trace[start:start + config['day_block_steps']]))
                                        for start in range(0, len(residual_trace), config['day_block_steps'])],
                        'day_origin': 'first_post_bootstrap_step',
                    },
                    'dense_posterior_covariance_materialized': True,
                }
            else:
                finals[arm][name] = {'state': result['final_state'].tolist(), 'covariance': result['final_covariance'].tolist()}
            if compact is not None and not rank_belief and residual_mode is None:
                original_marginals = np.diag(full_q_by_channel[name])
                represented_marginals = np.diag(process_covariance)
                compact_diagnostics.setdefault(arm, {})[name] = {
                    'representation': 'lowrank_plus_diagonal',
                    'rank': int(compact.L.shape[1]),
                    'compact_scalar_storage': compact.storage_count,
                    'dense_q_scalar_storage': int(process_covariance.size),
                    'dense_state_covariance_scalar_storage': int(result['final_covariance'].size),
                    'marginal_max_abs_error': float(np.max(np.abs(represented_marginals - original_marginals))),
                    'factor': compact.L.tolist(),
                    'residual_diagonal': compact.D.tolist(),
                    'dense_filter_unchanged': True,
                }
            if arm in (*ADAPTIVE_ARMS, GATED_ARM, OBSERVED_ARM):
                finals[arm][name]['process_covariance'] = result['final_process_covariance'].tolist()
        losses[arm] = (np.stack(predictions, axis=-1) - values[1:]) ** 2
        timings[arm + '_seconds'] = time.perf_counter() - stamp
        arm_rows[arm] = _metrics(losses[arm], trace, names, shared, positions, config['day_block_steps'])
    comparisons = {f'{arm}_vs_{reference}': _contrast(losses[reference], losses[arm],
        trace.actions, trace.actions, names, config) for arm in ARMS[2:] for reference in ARMS[:2]
        if arm in losses and reference in losses}
    if 'ar2_same_q' in losses and 'ar2_refit_q' in losses:
        comparisons['ar2_refit_q_vs_ar2_same_q'] = _contrast(losses['ar2_same_q'], losses['ar2_refit_q'],
            trace.actions, trace.actions, names, config)
    if 'fixed' in losses and 'fullbank_mixture' in losses:
        comparisons['fixed_vs_fullbank'] = _contrast(losses['fullbank_mixture'], losses['fixed'],
            trace.actions, trace.actions, names, config)
    if FULLQ_ARM in active_arms:
        for reference in (a for a in ('fixed', 'fullbank_mixture', 'ar2_refit_q') if a in losses):
            comparisons[f'{FULLQ_ARM}_vs_{reference}'] = _contrast(losses[reference], losses[FULLQ_ARM],
                trace.actions, trace.actions, names, config)
    for arm in (arm for arm in COMPACT_Q_ARMS if arm in losses):
        for reference in (reference for reference in ('fullbank_mixture', 'ar2_refit_q', FULLQ_ARM)
                          if reference in losses):
            comparisons[f'{arm}_vs_{reference}'] = _contrast(losses[reference], losses[arm],
                trace.actions, trace.actions, names, config)
    if all(arm in losses for arm in COMPACT_Q_ARMS):
        comparisons[f'{COMPACT_Q_ARMS[1]}_vs_{COMPACT_Q_ARMS[0]}'] = _contrast(
            losses[COMPACT_Q_ARMS[0]], losses[COMPACT_Q_ARMS[1]],
            trace.actions, trace.actions, names, config)
    if RANK_BELIEF_ARM in losses:
        for reference in ('ar2_rank3_diagonal_q', 'fullbank_mixture', FULLQ_ARM, 'ar2_diagonal_q'):
            if reference in losses:
                comparisons[f'{RANK_BELIEF_ARM}_vs_{reference}'] = _contrast(
                    losses[reference], losses[RANK_BELIEF_ARM], trace.actions, trace.actions, names, config)
    for arm in (arm for arm in RESIDUAL_BELIEF_ARMS if arm in losses):
        for reference in (RANK_BELIEF_ARM, 'ar2_rank3_diagonal_q', 'fullbank_mixture', FULLQ_ARM):
            if reference in losses:
                comparisons[f'{arm}_vs_{reference}'] = _contrast(
                    losses[reference], losses[arm], trace.actions, trace.actions, names, config)
    if all(arm in losses for arm in RESIDUAL_BELIEF_ARMS):
        comparisons[f'{RESIDUAL_BELIEF_ARMS[1]}_vs_{RESIDUAL_BELIEF_ARMS[0]}'] = _contrast(
            losses[RESIDUAL_BELIEF_ARMS[0]], losses[RESIDUAL_BELIEF_ARMS[1]],
            trace.actions, trace.actions, names, config)
    if config.get('temporal_adaptation', False):
        for arm in (a for a in ADAPTIVE_ARMS if a in losses):
            for reference in (a for a in ('ar2_refit_q', 'ar2_full_q', 'fullbank_mixture') if a in losses):
                comparisons[f'{arm}_vs_{reference}'] = _contrast(losses[reference], losses[arm],
                    trace.actions, trace.actions, names, config)
        if all(arm in losses for arm in ADAPTIVE_ARMS):
            comparisons['ar2_full_adapt_vs_ar2_variance_adapt'] = _contrast(
                losses[ADAPTIVE_ARMS[0]], losses[ADAPTIVE_ARMS[1]], trace.actions, trace.actions, names, config)
    for arm in (a for a in (GATED_ARM, OBSERVED_ARM) if a in losses):
        references = ('ar2_refit_q', 'ar2_full_adapt', 'ar2_full_q', 'fullbank_mixture')
        if arm == OBSERVED_ARM:
            references += (GATED_ARM,)
        for reference in (a for a in references if a in losses):
            comparisons[f'{arm}_vs_{reference}'] = _contrast(
                losses[reference], losses[arm], trace.actions, trace.actions, names, config)
    timings['total_seconds'] = time.perf_counter() - started
    row = {'arms': arm_rows, 'contrasts': comparisons, 'action_sha256': trace.action_sha256,
            'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=4, overhead=9),
            'support': _schedule_support(trace.actions), 'temporal_matrix_work': work,
            'temporal_final_states': finals, 'daily_losses': {arm: _daily(loss, config['day_block_steps'])
                for arm, loss in losses.items()}, 'timings_seconds': timings}
    if compact_diagnostics:
        row['compact_q_diagnostics'] = compact_diagnostics
    return (row, losses) if return_losses else row


def _assert_parent_replay(row, parent):
    for field in ('action_sha256', 'work', 'support', 'truncation'):
        if row[field] != parent[field]:
            raise AssertionError('latent parent ' + field + ' replay changed')
    for arm in ARMS[:2]:
        if row['arms'][arm] != parent['arms'][arm]:
            raise AssertionError('latent parent ' + arm + ' numeric replay changed')
    if row['contrasts']['fixed_vs_fullbank'] != parent['contrasts']['fixed_vs_fullbank']:
        raise AssertionError('latent parent fixed/fullbank comparison changed')


def _assert_full_temporal_parent_replay(row, parent):
    for field in ('action_sha256', 'work', 'support', 'truncation'):
        if row[field] != parent[field]:
            raise AssertionError('temporal state parent ' + field + ' replay changed')
    for arm in parent['arms']:
        if row['arms'][arm] != parent['arms'][arm]:
            raise AssertionError('temporal state parent ' + arm + ' metrics changed')
        if row['daily_losses'][arm] != parent['daily_losses'][arm]:
            raise AssertionError('temporal state parent ' + arm + ' daily losses changed')
    for comparison, value in parent['contrasts'].items():
        if row['contrasts'].get(comparison) != value:
            raise AssertionError('temporal state parent ' + comparison + ' comparison changed')
    for field in ('temporal_matrix_work', 'temporal_final_states'):
        if {arm: row[field][arm] for arm in parent[field]} != parent[field]:
            raise AssertionError('temporal state parent ' + field + ' replay changed')
    if 'compact_q_diagnostics' in parent:
        retained = {arm: row.get('compact_q_diagnostics', {})[arm]
                    for arm in parent['compact_q_diagnostics']}
        if retained != parent['compact_q_diagnostics']:
            raise AssertionError('temporal state parent compact-Q diagnostics replay changed')


def _fullq_parent(temporal_state_parent, names, node_count):
    parent = (temporal_state_parent or {}).get('result', {})
    if parent.get('status') != 'RECEIVED_TEMPORAL_STATE_DEVELOPMENT_COMPLETE':
        raise ValueError('full-Q attribution requires complete received temporal state parent')
    saved_fits = parent.get('fits', {})
    try:
        q_by_channel = {name: np.asarray(saved_fits[name]['residual_second_moment'], dtype=np.float64)
                        for name in names}
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError('full-Q attribution requires saved residual_second_moment per channel') from exc
    if any(q.shape != (node_count, node_count) or not np.isfinite(q).all()
           for q in q_by_channel.values()):
        raise ValueError('full-Q attribution saved residual_second_moment shape is invalid')
    return parent, saved_fits, q_by_channel


def _compact_parent(compact_parent):
    parent = (compact_parent or {}).get('result', {})
    if parent.get('status') != 'TEMPORAL_FULLQ_ATTRIBUTION_DEVELOPMENT_COMPLETE':
        raise ValueError('temporal compact Q requires complete full-Q attribution parent')
    return parent


def _rank_parent(rank_parent):
    parent = (rank_parent or {}).get('result', {})
    if parent.get('status') != 'TEMPORAL_COMPACT_Q_DEVELOPMENT_COMPLETE':
        raise ValueError('temporal rank belief requires complete compact-Q parent')
    expected = set(ARMS + (FULLQ_ARM,) + COMPACT_Q_ARMS)
    if set(parent.get('rosters', {}).keys()) != {'seed_' + str(seed) for seed in SEEDS}:
        raise ValueError('temporal rank belief parent must retain both compact-Q rosters')
    for roster in parent['rosters'].values():
        for phase in ('selection', 'replication'):
            row = roster.get('phases', {}).get(phase, {})
            if set(row.get('arms', {})) != expected or set(row.get('daily_losses', {})) != expected:
                raise ValueError('temporal rank belief parent must retain all seven compact-Q controls')
    return parent


def _residual_parent(residual_parent):
    parent = (residual_parent or {}).get('result', {})
    if parent.get('status') != 'TEMPORAL_RANK_BELIEF_DEVELOPMENT_COMPLETE':
        raise ValueError('temporal residual belief requires complete rank-belief parent')
    expected = set(ARMS + (FULLQ_ARM,) + COMPACT_Q_ARMS + (RANK_BELIEF_ARM,))
    if set(parent.get('rosters', {})) != {'seed_' + str(seed) for seed in SEEDS}:
        raise ValueError('temporal residual belief parent must retain both rank-belief rosters')
    for roster in parent['rosters'].values():
        for phase in ('selection', 'replication'):
            row = roster.get('phases', {}).get(phase, {})
            if set(row.get('arms', {})) != expected or set(row.get('daily_losses', {})) != expected:
                raise ValueError('temporal residual belief parent must retain all eight rank-belief controls')
    return parent


def run_received_temporal_state(fit_native, replication_native, empirical, bridge, portable_parent,
        factorial_parent, received_parent, config, positions, *, latent_parent, temporal_pilot_parent,
        temporal_state_parent=None, adaptive_parent=None, compact_parent=None, rank_parent=None,
        residual_parent=None):
    require_design(config)
    status_prefix = ('TEMPORAL_RESIDUAL_BELIEF' if config.get('temporal_residual_belief', False) else
                     'TEMPORAL_RANK_BELIEF' if config.get('temporal_rank_belief', False) else
                     'TEMPORAL_COMPACT_Q' if config.get('temporal_compact_q', False) else
                     'TEMPORAL_ADAPTATION' if config.get('temporal_adaptation', False) else
                     'TEMPORAL_FULLQ_ATTRIBUTION' if config.get('temporal_fullq_attribution', False)
                     else 'RECEIVED_TEMPORAL_STATE')
    adaptation_parent_result = (adaptive_parent or {}).get('result', {})
    if config.get('temporal_adaptation', False) and adaptation_parent_result.get('status') != 'TEMPORAL_FULLQ_ATTRIBUTION_DEVELOPMENT_COMPLETE':
        raise ValueError('temporal adaptation requires complete full-Q attribution parent')
    residual_parent_result = (_residual_parent(residual_parent)
                              if config.get('temporal_residual_belief', False) else None)
    rank_parent_result = (_rank_parent(rank_parent)
                          if config.get('temporal_rank_belief', False)
                          and not config.get('temporal_residual_belief', False) else None)
    compact_parent_result = (_compact_parent(compact_parent)
                             if config.get('temporal_compact_q', False)
                             and not config.get('temporal_rank_belief', False) else None)
    if latent_parent.get('result', {}).get('status') != 'LATENT_REPORTER_FEEDBACK_DEVELOPMENT_COMPLETE':
        raise ValueError('received temporal requires complete latent parent')
    prior = temporal_pilot_parent.get('result', {})
    if (prior.get('status') != 'SHARED_TEMPORAL_PILOT_DEVELOPMENT_COMPLETE'
            or not all(prior.get('channels', {}).get(name, {}).get('decision_candidate') is True
                       for name in config['channels'])):
        raise ValueError('received temporal requires positive declared ideal-history pilot')
    fullq_parent, saved_fits, full_q_by_channel = (None, None, None)
    if config.get('temporal_fullq_attribution', False):
        fullq_parent, saved_fits, full_q_by_channel = _fullq_parent(
            temporal_state_parent, config['channels'], len(positions),
        )
    # Reuse the frozen parent's preparation rules, not its intervention matrix.
    prepared = _prepare(fit_native, replication_native, empirical, bridge, portable_parent,
                        factorial_parent, received_parent, latent_parent['config'], positions)
    names, splits, scales, bank, means, shared, common = prepared
    if config.get('temporal_compact_q', False):
        # Compact-Q is an attribution-only replay of the saved full-Q train fit:
        # coefficients, P0, R, and all fit-derived controls are never refit here.
        fits = saved_fits
    else:
        fits = {name: fit_temporal_parameters(
            (split_and_bin(fit_native[name], config['rows_per_bin'])[0] - means[channel]) / shared[channel],
            positions, common[channel], config['portable_grid']['nuggets']) for channel, name in enumerate(names)}
    if not all(fit['accepted'] for fit in fits.values()):
        return {'status': status_prefix + '_TRAIN_FIT_REJECTED', 'fits': fits,
                'held_opened': False, 'native_evaluation_executed': False}
    if fullq_parent is not None and not config.get('temporal_compact_q', False) and fits != saved_fits:
        raise AssertionError('full-Q attribution recomputed temporal fits differ from saved parent')
    requested = config['pilot_steps']
    zero = np.zeros((requested, len(positions), len(names)))
    stamp = time.perf_counter()
    for seed in SEEDS:
        roster = np.random.default_rng(seed).permutation(13)
        trace, truncation = _trimmed_pair_schedule(requested, SCHEDULE, roster=roster)
        retained = truncation['retained_steps']
        _evaluate(zero[:retained], zero[:retained], common, bank, scales, shared, names, positions,
                  trace, fits, config, full_q_by_channel)
    total_steps = sum(1 + 26 * ((len(splits[names[0]][phase]) - 1) // 26)
                      for phase in ('selection', 'replication'))
    projected = (time.perf_counter() - stamp) / retained * total_steps
    result = {'status': status_prefix + '_PILOT_COST_EXCEEDED', 'fits': fits,
              'pilot': {'requested_steps': requested, 'retained_steps': retained, 'sourcefree': True,
                        'roster_count': 2, 'all_arms_and_metrics_timed': True},
              'projected_seconds': projected, 'held_opened': False, 'native_evaluation_executed': False}
    if projected > config['maximum_projection_seconds']:
        return result
    rosters = {}
    for seed in SEEDS:
        roster = np.random.default_rng(seed).permutation(13)
        phases = {}
        for phase in ('selection', 'replication'):
            values = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
            old_values = np.stack([splits[name][phase] for name in names], axis=-1)
            trace, truncation = _trimmed_pair_schedule(len(values), SCHEDULE, roster=roster)
            retained = truncation['retained_steps']
            row = _evaluate(values[:retained], old_values[:retained], common, bank, scales, shared,
                            names, positions, trace, fits, config, full_q_by_channel)
            row['truncation'] = truncation
            old = latent_parent['result']['rosters']['seed_' + str(seed)]
            if old['label_to_physical_permutation'] != roster.tolist():
                raise AssertionError('latent parent roster changed')
            _assert_parent_replay(row, old['phases'][phase]['schedules'][SCHEDULE]['copy_conventions']['output_only'])
            if residual_parent_result is not None:
                _assert_full_temporal_parent_replay(
                    row, residual_parent_result['rosters']['seed_' + str(seed)]['phases'][phase],
                )
            elif rank_parent_result is not None:
                _assert_full_temporal_parent_replay(
                    row, rank_parent_result['rosters']['seed_' + str(seed)]['phases'][phase],
                )
            elif compact_parent_result is not None:
                _assert_full_temporal_parent_replay(
                    row, compact_parent_result['rosters']['seed_' + str(seed)]['phases'][phase],
                )
            elif fullq_parent is not None:
                _assert_full_temporal_parent_replay(
                    row, fullq_parent['rosters']['seed_' + str(seed)]['phases'][phase],
                )
            if config.get('temporal_adaptation', False):
                _assert_full_temporal_parent_replay(
                    row, adaptation_parent_result['rosters']['seed_' + str(seed)]['phases'][phase])
            phases[phase] = row
        rosters['seed_' + str(seed)] = {'seed': seed, 'label_to_physical_permutation': roster.tolist(), 'phases': phases}
    result.update(status=status_prefix + '_DEVELOPMENT_COMPLETE', rosters=rosters,
                  native_evaluation_executed=True, frozen_controls_replayed_exactly=True,
                  role_or_local_int8_claim=False, independent_reproduction=False)
    return result
