"""Frozen N=13 pair-observation schedule sensitivity for received-only Q updates.

The two schedules have equal reporting counts on complete cycles but different
same-step pair and age/gap support.  This is a dense central diagnostic of the
whole schedule package, not a claim that pair coverage alone causes an effect.
"""
from __future__ import annotations

import time

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks, split_and_bin
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_q_trajectory_cross import _metrics as _arm_metrics
from autorole.data.indoor_spatial_received_covariance import adaptive_received
from autorole.data.indoor_spatial_received_covariance_experiment import (
    _diagnostic_summary, _fullbank_shared_loss, _phase_values,
)
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import _trace, pair_design_schedule
from autorole.data.indoor_spatial_shared_residual import received_features
from autorole.data.indoor_spatial_grouped_causal_bridge import vector_work


_SCHEDULES = ('pair_balanced_13', 'adjacent_balanced_13')
_MODES = ('fixed', 'variance_only', 'full')
_ROSTER_SEEDS = (2026090801, 2026090802)


def _modes(config):
    structure = config.get('correlation_structure')
    if structure not in (None, 'exchangeable'):
        raise ValueError('unknown predeclared correlation structure')
    return (*_MODES, 'exchangeable') if structure else _MODES


def _require_design(config):
    schedules = (['pair_balanced_13'] if config.get('reporter_copies') ==
                 ['state_and_output', 'output_only'] else list(_SCHEDULES))
    if (config['gamma'] != 1 / 288 or config['modes'] != list(_modes(config))
            or config.get('schedules') != schedules or config.get('node_count') != 13
            or config.get('cycle_steps') != 26
            or config.get('truncation') != 'bootstrap_plus_whole26step_cycles_only_terminal_remainder'):
        raise ValueError('pair observation design differs from fixed source/method bounds')
    if config['maximum_projection_seconds'] > 180:
        raise ValueError('pair observation maximum cost exceeds approved 180 seconds')


def _roster_permutation(roster):
    permutation = np.asarray(roster)
    if (permutation.shape != (13,) or not np.issubdtype(permutation.dtype, np.integer)
            or not np.array_equal(np.sort(permutation), np.arange(13))):
        raise ValueError('roster must map every schedule label to one physical node')
    return permutation


def _trimmed_pair_schedule(steps, policy, *, roster=None):
    """Keep bootstrap plus complete 26-step steady cycles only."""
    retained = 1 + 26 * ((int(steps) - 1) // 26)
    if retained < 27:
        raise ValueError('pair observation phase has no whole steady cycle')
    base = pair_design_schedule(retained, policy=policy)
    permutation = np.arange(13) if roster is None else _roster_permutation(roster)
    if np.array_equal(permutation, np.arange(13)):
        trace = base
    else:
        actions = np.zeros_like(base.actions)
        # `permutation[label]` is the physical node receiving that label's trace.
        actions[:, permutation] = base.actions
        trace = _trace(actions, policy)
    steady, cycles = trace.actions[1:], (retained - 1) // 26
    if (trace.actions.shape[1] != 13 or not trace.actions[0].all()
            or not np.all(steady.sum(axis=1) == 3)
            or not np.array_equal(steady.sum(axis=0), np.full(13, 6 * cycles))):
        raise AssertionError('pair observation schedule cycle budget differs')
    return trace, {'source_steps': int(steps), 'retained_steps': retained,
                   'dropped_terminal_steps': int(steps) - retained, 'steady_cycles': cycles,
                   'reports_per_node_per_cycle': 6, 'reports_per_steady_step': 3,
                   'label_to_physical_permutation': permutation.tolist()}


def _min_median_max(values):
    return [int(np.min(values)), float(np.median(values)), int(np.max(values))]


def _schedule_support(actions):
    """Compact, outcome-free same-step pair and temporal support diagnostics."""
    steady = np.asarray(actions[1:], dtype=np.int64)
    if steady.ndim != 2 or steady.shape[1] != 13 or not len(steady) or len(steady) % 26:
        raise ValueError('pair support requires complete N13 cycles')
    pair_counts = steady.T @ steady
    upper = pair_counts[np.triu_indices(13, 1)]
    age, unreported_age, gaps = np.zeros(13, dtype=int), [], []
    for node in range(13):
        visits = np.flatnonzero(steady[:, node])
        gaps.extend(np.diff(visits).tolist())
        # Complete periodic cycles make the terminal-to-next-cycle gap observable.
        if len(visits) > 1:
            gaps.append(int(visits[0] + len(steady) - visits[-1]))
    for selected in steady.astype(bool):
        age += 1
        unreported_age.extend(age[~selected].tolist())
        age[selected] = 0
    lags = {}
    for lag in range(6):
        counts = steady[lag:].T @ steady[:len(steady) - lag]
        off_diagonal = counts[~np.eye(13, dtype=bool)]
        lags[str(lag)] = {'ordered_pairs_with_support': int((off_diagonal > 0).sum()),
                          'ordered_pair_count_min_median_max': _min_median_max(off_diagonal)}
    return {'same_step_unordered_pair_support': {'pairs_with_support': int((upper > 0).sum()),
             'zero_pairs': int((upper == 0).sum()), 'count_min_median_max': _min_median_max(upper)},
            'steady_node_report_counts': steady.sum(axis=0).astype(int).tolist(),
            'steady_reports_per_step_min_median_max': _min_median_max(steady.sum(axis=1)),
            'lagged_ordered_pair_support': lags,
            'actual_unreported_age_min_median_max': _min_median_max(np.asarray(unreported_age)),
            'actual_unreported_age_p95': float(np.quantile(unreported_age, .95)),
            'inter_report_gap_min_median_max': _min_median_max(np.asarray(gaps)),
            'context': 'schedule-only support; age/gaps differ, so this is not pure pair-coverage attribution'}


def _paired(reference, candidate, names, config):
    """Paired CIs on non-negative loss arrays, preserving both configured days."""
    if (reference.shape != candidate.shape or reference.ndim != 3
            or np.any(reference < 0) or np.any(candidate < 0)):
        raise ValueError('paired comparison requires aligned non-negative losses')
    def blocks(first, second):
        return {str(days): paired_blocks(first, second,
            block_steps=config['day_block_steps'] * days,
            samples=config['bootstrap_samples'], seed=config['bootstrap_seed'])
                for days in config['block_days']}
    return {'pooled': blocks(reference.mean(axis=-1), candidate.mean(axis=-1)),
            'channels': {name: blocks(reference[:, :, channel], candidate[:, :, channel])
                         for channel, name in enumerate(names)}}


def _adaptation_interaction(pair_losses, adjacent_losses, names, config):
    """Pair-minus-adjacent full-vs-variance gain without signed bootstrap inputs."""
    baseline = pair_losses['variance_only'] + adjacent_losses['full']
    candidate = pair_losses['full'] + adjacent_losses['variance_only']
    # baseline-candidate is (var-full)_pair - (var-full)_adjacent exactly.
    identity = ((baseline - candidate)
                - ((pair_losses['variance_only'] - pair_losses['full'])
                   - (adjacent_losses['variance_only'] - adjacent_losses['full'])))
    scale = max(1., float(np.max(np.abs(baseline))), float(np.max(np.abs(candidate))))
    if not np.allclose(identity, 0, atol=1e-12 * scale, rtol=1e-12):
        raise AssertionError('non-negative interaction algebra differs')
    return {'paired': _paired(baseline, candidate, names, config),
            'baseline': 'variance_only_pair_balanced + full_adjacent_balanced',
            'candidate': 'full_pair_balanced + variance_only_adjacent_balanced',
            'positive_effect': 'larger full-vs-variance improvement under pair-balanced schedule',
            'primary_effect': 'absolute MSE improvement; relative sum-loss denominator is descriptive only'}


def _evaluate_schedule(values, old_values, common, bank, scales, shared, names, positions, trace, config):
    """Run the frozen estimator bank once on one already-trimmed schedule."""
    started, timings, results, losses = time.perf_counter(), {}, {}, {}
    for mode in _modes(config):
        stamp = time.perf_counter()
        results[mode] = adaptive_received(values, common, trace.actions, mode=mode, gamma=config['gamma'],
                                         reporter_copy=config.get('reporter_copy', 'state_and_output'),
                                         innovation_diagnostics=config.get('innovation_diagnostics', False))
        timings[mode + '_seconds'] = time.perf_counter() - stamp
        losses[mode] = (results[mode]['base'] - values[1:]) ** 2
    stamp = time.perf_counter()
    fullbank = received_features(old_values, [bank[name] for name in names], trace.actions,
                                reporter_copy=config.get('reporter_copy', 'state_and_output'))
    losses['fullbank_mixture'] = _fullbank_shared_loss(fullbank['base'], old_values,
        np.stack([scales[name] for name in names], axis=-1), shared)
    timings['fullbank_seconds'] = time.perf_counter() - stamp
    arms = {}
    for mode in _modes(config):
        arms[mode] = _arm_metrics(losses[mode], trace, names, shared, positions,
            config['day_block_steps'], q_history=results[mode]['q_history'],
            diagnostics=_diagnostic_summary(results[mode]['diagnostics'], config['day_block_steps']))
    arms['fullbank_mixture'] = _arm_metrics(losses['fullbank_mixture'], trace, names, shared,
                                              positions, config['day_block_steps'])
    contrasts = {
        'variance_only_vs_fixed': _contrast(losses['fixed'], losses['variance_only'], trace.actions,
                                             trace.actions, names, config),
        'full_vs_fixed': _contrast(losses['fixed'], losses['full'], trace.actions,
                                   trace.actions, names, config),
        'full_vs_variance_only': _contrast(losses['variance_only'], losses['full'], trace.actions,
                                            trace.actions, names, config),
        **{mode + '_vs_fullbank': _contrast(losses['fullbank_mixture'], losses[mode], trace.actions,
                                             trace.actions, names, config) for mode in _modes(config)},
    }
    if config.get('correlation_structure'):
        contrasts.update({f'exchangeable_vs_{reference}': _contrast(
            losses[reference], losses['exchangeable'], trace.actions, trace.actions, names, config)
            for reference in _MODES})
    timings['metrics_and_contrasts_seconds'] = max(0., time.perf_counter() - started - sum(timings.values()))
    extra = ({'innovation_calibration': {mode: results[mode]['diagnostics']['innovation_calibration']
                                        for mode in _modes(config)}}
             if config.get('innovation_diagnostics') else {})
    return {'arms': arms, 'contrasts': contrasts, 'action_sha256': trace.action_sha256, **extra,
            'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=4, overhead=9),
            'support': _schedule_support(trace.actions), 'timings_seconds': timings}, losses


def _pilot(common, bank, splits, scales, shared, names, positions, config, *, rosters=(None,)):
    """A zero-field pilot covers every roster before any phase outcomes run."""
    requested_steps = 128
    zero = np.zeros((requested_steps, len(positions), len(names)))
    started, losses = time.perf_counter(), {}
    for roster_index, roster in enumerate(rosters):
        losses[roster_index] = {}
        traces = {}
        for schedule in _SCHEDULES:
            trace, truncation = _trimmed_pair_schedule(requested_steps, schedule, roster=roster)
            retained, traces[schedule] = truncation['retained_steps'], trace
            _, losses[roster_index][schedule] = _evaluate_schedule(
                zero[:retained], zero[:retained], common, bank, scales, shared, names, positions, trace, config)
        for mode in (*_modes(config), 'fullbank_mixture'):
            _contrast(losses[roster_index]['adjacent_balanced_13'][mode],
                      losses[roster_index]['pair_balanced_13'][mode],
                      traces['adjacent_balanced_13'].actions, traces['pair_balanced_13'].actions, names, config)
        _adaptation_interaction(losses[roster_index]['pair_balanced_13'],
                                losses[roster_index]['adjacent_balanced_13'], names, config)
    # The elapsed pilot already includes both schedules, so their factor cancels
    # when scaled to the two schedule runs in each retained phase.
    total_retained = sum(1 + 26 * ((len(splits[names[0]][phase]) - 1) // 26)
                         for phase in ('selection', 'replication'))
    projected = (time.perf_counter() - started) / retained * total_retained
    return projected, {'requested_steps': requested_steps, 'whole_cycle_retained_steps': retained,
                       'dropped_terminal_steps': requested_steps - retained,
                       'schedules_timed': list(_SCHEDULES), 'rosters_timed': len(rosters)}


def _prepare(fit_native, replication_native, empirical, bridge, portable_parent,
             factorial_parent, received_parent, config, positions):
    _require_design(config)
    if not all(isinstance(parent, dict) and 'result' in parent
               for parent in (factorial_parent, received_parent, portable_parent)):
        raise ValueError('pair observation requires frozen parent result envelopes')
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(
        fit_native, replication_native, empirical, bridge, config)
    fits = {name: fit_portable(split_and_bin(fit_native[name], config['rows_per_bin'])[0], positions,
                               config['portable_grid']) for name in names}
    if fits != portable_parent['result']['fits']:
        raise ValueError('pair observation frozen portable fit differs')
    means, shared = np.array([fits[name]['mean'] for name in names]), np.array([fits[name]['scale'] for name in names])
    common = [instantiate_bank(fits[name], positions, 'common')[2] for name in names]
    retained_initial_q = received_parent['result']['phases']['selection']['coverage_legacy']['arms']['fixed'][
        'adaptation']['initial_process_covariance']
    np.testing.assert_array_equal(np.stack([model.process_covariance for model in common], axis=-1),
                                  retained_initial_q)
    return names, splits, scales, bank, means, shared, common


def _result_matrix(fit_native, replication_native, names, splits, scales, bank, means, shared, common,
                   config, positions, *, roster=None):
    """Evaluate both frozen schedule panels with only the action labels remapped."""
    phases = {}
    for phase in ('selection', 'replication'):
        values = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
        old_values = np.stack([splits[name][phase] for name in names], axis=-1)
        rows, losses, traces = {}, {}, {}
        for schedule in _SCHEDULES:
            trace, truncation = _trimmed_pair_schedule(len(values), schedule, roster=roster)
            traces[schedule] = trace
            rows[schedule], losses[schedule] = _evaluate_schedule(
                values[:truncation['retained_steps']], old_values[:truncation['retained_steps']], common,
                bank, scales, shared, names, positions, trace, config)
            rows[schedule]['truncation'] = truncation
        cross = {mode + '_pair_balanced_vs_adjacent': _contrast(
            losses['adjacent_balanced_13'][mode], losses['pair_balanced_13'][mode],
            traces['adjacent_balanced_13'].actions, traces['pair_balanced_13'].actions, names, config)
                 for mode in (*_modes(config), 'fullbank_mixture')}
        phases[phase] = {'schedules': rows, 'cross_schedule_per_arm': cross,
                         'adaptation_difference_in_differences': _adaptation_interaction(
                             losses['pair_balanced_13'], losses['adjacent_balanced_13'], names, config)}
    return phases


def _pair_output(status, phases, projected, pilot):
    return {'status': status, 'phases': phases, 'projected_seconds': projected, 'pilot': pilot,
            'portable_fits_reproduced_exactly': True, 'common_initial_process_Q_reproduced_exactly': True,
            'held_opened': False, 'independent_reproduction': False, 'role_or_local_int8_claim': False,
            'scope': 'dense_central_N13_received_only_schedule_package_sensitivity;not_pair_coverage_causation',
            'semantic_method_deviations': ['fixed/variance_only/full use received-only Q updates at gamma=1/288',
                'terminal incomplete cycles are deterministically removed after bootstrap',
                'interaction uses algebraically equivalent non-negative loss sums for paired bootstrap']}


def run_pair_observation(fit_native, replication_native, empirical, bridge, portable_parent,
                         factorial_parent, received_parent, config, positions, *, roster=None):
    """Evaluate the predeclared pair schedule package; ``roster`` is label→node."""
    prepared = _prepare(fit_native, replication_native, empirical, bridge, portable_parent,
                        factorial_parent, received_parent, config, positions)
    names, splits, scales, bank, means, shared, common = prepared
    projected, pilot = _pilot(common, bank, splits, scales, shared, names, positions, config, rosters=(roster,))
    if projected > config['maximum_projection_seconds']:
        return {'status': 'PAIR_OBSERVATION_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
                'maximum_seconds': config['maximum_projection_seconds'], 'native_evaluation_executed': False,
                'pilot': pilot, 'held_opened': False,
                'scope': 'sourcefree_zero_field_128step_cost_pilot;no_quality_result'}
    phases = _result_matrix(fit_native, replication_native, names, splits, scales, bank, means, shared,
                            common, config, positions, roster=roster)
    return _pair_output('PAIR_OBSERVATION_DEVELOPMENT_SCHEDULE_PACKAGE_COMPLETE', phases, projected, pilot)


def run_pair_roster_validation(fit_native, replication_native, empirical, bridge, portable_parent,
                               factorial_parent, received_parent, config, positions, *, roster_parent=None):
    """Validate the full pair matrix under two predeclared label-to-node rosters."""
    if config.get('roster_seeds') != list(_ROSTER_SEEDS):
        raise ValueError('pair roster validation requires the two predeclared roster seeds')
    structured = config.get('correlation_structure') == 'exchangeable'
    if structured and (not isinstance(roster_parent, dict)
            or roster_parent.get('result', {}).get('status') != 'PAIR_ROSTER_VALIDATION_DEVELOPMENT_COMPLETE'):
        raise ValueError('structured correlation requires the frozen roster parent')
    prepared = _prepare(fit_native, replication_native, empirical, bridge, portable_parent,
                        factorial_parent, received_parent, config, positions)
    names, splits, scales, bank, means, shared, common = prepared
    rosters = [np.random.default_rng(seed).permutation(13) for seed in _ROSTER_SEEDS]
    projected, pilot = _pilot(common, bank, splits, scales, shared, names, positions, config, rosters=rosters)
    if projected > config['maximum_projection_seconds']:
        return {'status': 'PAIR_ROSTER_VALIDATION_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
                'maximum_seconds': config['maximum_projection_seconds'], 'pilot': pilot,
                'native_evaluation_executed': False, 'held_opened': False,
                'scope': 'combined_two_roster_sourcefree_pilot;no_quality_result'}
    matrices = {}
    for seed, roster in zip(_ROSTER_SEEDS, rosters, strict=True):
        matrices['seed_' + str(seed)] = {
            'seed': seed, 'label_to_physical_permutation': roster.tolist(),
            'phases': _result_matrix(fit_native, replication_native, names, splits, scales, bank, means,
                                      shared, common, config, positions, roster=roster)}
    if structured:
        # Old masks, metrics and contrasts must replay, not merely keep their names.
        for key, matrix in matrices.items():
            parent = roster_parent['result']['rosters'][key]
            assert matrix['label_to_physical_permutation'] == parent['label_to_physical_permutation']
            for phase, result_phase in matrix['phases'].items():
                for schedule, row in result_phase['schedules'].items():
                    old = parent['phases'][phase]['schedules'][schedule]
                    for field in ('action_sha256', 'work', 'support', 'truncation'):
                        assert row[field] == old[field], f'roster parent {field} changed'
                    for mode in (*_MODES, 'fullbank_mixture'):
                        assert row['arms'][mode] == old['arms'][mode], f'parent {mode} replay changed'
                    for contrast, expected in old['contrasts'].items():
                        assert row['contrasts'][contrast] == expected, f'parent {contrast} replay changed'
    result = _pair_output('PAIR_ROSTER_VALIDATION_DEVELOPMENT_COMPLETE', matrices, projected, pilot)
    result.update({'rosters': matrices, 'predeclared_roster_seeds': list(_ROSTER_SEEDS),
                   'selection_rule': 'report both predeclared rosters; no best-seed selection',
                   'roster_boundary': 'only action labels map to physical nodes; data/models/geometry unchanged'})
    result.pop('phases')
    if structured:
        result.update(status='STRUCTURED_CORRELATION_DEVELOPMENT_COMPLETE',
                      parent_roster_controls_reproduced_exactly=True,
                      correlation_structure='exchangeable',
                      method_boundary='exact nearest correlation in exchangeable family;not covariance MLE or full EM;arm-local marginals,not matched trajectories')
    return result


__all__ = ('run_pair_observation', 'run_pair_roster_validation')
