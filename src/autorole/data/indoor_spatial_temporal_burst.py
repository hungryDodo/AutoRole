"""Matched 104-step interleaved versus burst received-only AR2 adaptation.

This is a bounded development experiment.  It reuses the adaptation parent's
saved temporal fits and the latent parent's frozen preparation, changing only
the outcome-free report timing panel.
"""
from __future__ import annotations

import time
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks
from autorole.data.indoor_spatial_pair_observation import _prepare, _schedule_support
from autorole.data.indoor_spatial_received_covariance_experiment import _phase_values
from autorole.data.indoor_spatial_received_temporal_experiment import _evaluate
from autorole.data.indoor_spatial_schedule_controls import _trace, pair_design_schedule


SCHEDULES = ('pair_balanced_13', 'pair_burst4_13')
ARMS = ('fullbank_mixture', 'ar2_refit_q', 'ar2_full_q',
        'ar2_variance_adapt', 'ar2_full_adapt')
ROSTER_SEEDS = (2026090801, 2026090802)
_CYCLE_STEPS = 104


def require_design(config: Mapping[str, object]) -> None:
    """Reject a changed bounded panel before any native campaign is opened."""
    expected = {
        'models': list(ARMS), 'schedules': list(SCHEDULES), 'roster_seeds': list(ROSTER_SEEDS),
        'campaigns': ['Sample00', 'Sample01'], 'channels': ['temperature_c', 'humidity_percent'],
        'node_count': 13, 'reports_per_step': 3, 'rows_per_bin': 30, 'cycle_steps': _CYCLE_STEPS,
        'pilot_steps': 417, 'maximum_projection_seconds': 240, 'gamma': 1 / 288,
        'held_opened': False,
        'day_block_steps': 288, 'block_days': [1, 3], 'bootstrap_samples': 2000,
        'bootstrap_seed': 2026090704, 'bytes_per_channel': 4, 'packet_overhead_bytes': 9,
        'reporter_copy': 'output_only',
        'truncation': 'Both_schedules_use_same_bootstrap_plus_whole104step_prefix;24reports_pernode_and4_perpair_percycle.',
    }
    if config.get('temporal_fullq_attribution') is not True or config.get('temporal_adaptation') is not True:
        raise ValueError('temporal burst requires the inherited full-Q adaptation configuration')
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('temporal burst design differs from its predeclared bounds')
    if config.get('maximum_projection_seconds', 0) > 240:
        raise ValueError('temporal burst maximum cost exceeds approved bound')


def _roster(roster: np.ndarray | list[int]) -> np.ndarray:
    permutation = np.asarray(roster)
    if (permutation.shape != (13,) or not np.issubdtype(permutation.dtype, np.integer)
            or not np.array_equal(np.sort(permutation), np.arange(13))):
        raise ValueError('roster must map all 13 schedule labels to physical nodes')
    return permutation


def _trimmed_burst_schedule(steps: int, policy: str, *, roster=None):
    """Keep bootstrap plus whole matched 104-step cycles for either schedule."""
    if policy not in SCHEDULES:
        raise ValueError('unknown temporal burst schedule')
    retained = 1 + _CYCLE_STEPS * ((int(steps) - 1) // _CYCLE_STEPS)
    if retained < 1 + _CYCLE_STEPS:
        raise ValueError('temporal burst phase has no whole 104-step cycle')
    base = pair_design_schedule(retained, policy=policy)
    permutation = np.arange(13) if roster is None else _roster(roster)
    if np.array_equal(permutation, np.arange(13)):
        trace = base
    else:
        actions = np.zeros_like(base.actions)
        actions[:, permutation] = base.actions
        trace = _trace(actions, policy)
    steady = trace.actions[1:]
    cycles = (retained - 1) // _CYCLE_STEPS
    pair_counts = steady.astype(np.int64).T @ steady.astype(np.int64)
    upper = pair_counts[np.triu_indices(13, 1)]
    if (trace.actions.shape != (retained, 13) or not trace.actions[0].all()
            or not np.all(steady.sum(axis=1) == 3)
            or not np.array_equal(steady.sum(axis=0), np.full(13, 24 * cycles))
            or not np.array_equal(upper, np.full(len(upper), 4 * cycles))):
        raise AssertionError('temporal burst schedule budget or pair counts differ')
    return trace, {
        'source_steps': int(steps), 'retained_steps': retained,
        'dropped_terminal_steps': int(steps) - retained, 'steady_cycles': cycles,
        'cycle_steps': _CYCLE_STEPS, 'reports_per_node_per_cycle': 24,
        'reports_per_pair_per_cycle': 4, 'reports_per_steady_step': 3,
        'label_to_physical_permutation': permutation.tolist(),
    }


def _paired(reference: np.ndarray, candidate: np.ndarray, names, config) -> dict:
    """Absolute paired intervals only; interactions are not relative-MSE effects."""
    if (reference.shape != candidate.shape or reference.ndim != 3
            or not np.isfinite(reference).all() or not np.isfinite(candidate).all()
            or np.any(reference < 0) or np.any(candidate < 0)):
        raise ValueError('paired comparison requires aligned non-negative losses')

    def interval(first, second):
        output = {}
        for days in config['block_days']:
            row = paired_blocks(first, second, block_steps=config['day_block_steps'] * days,
                                samples=config['bootstrap_samples'], seed=config['bootstrap_seed'])
            row.pop('relative_mse_improvement_percent')
            output[str(days)] = row
        return output

    return {'pooled': interval(reference.mean(axis=-1), candidate.mean(axis=-1)),
            'channels': {name: interval(reference[:, :, channel], candidate[:, :, channel])
                         for channel, name in enumerate(names)}}


def _adaptation_interaction(interleaved_losses, burst_losses, names, config) -> dict:
    """Estimate (refit-Q-adapt)_burst minus (refit-Q-adapt)_interleaved in loss units."""
    fixed_i, adapt_i = interleaved_losses['ar2_refit_q'], interleaved_losses['ar2_full_adapt']
    fixed_b, adapt_b = burst_losses['ar2_refit_q'], burst_losses['ar2_full_adapt']
    # Non-negative baseline/candidate inputs preserve paired_blocks' loss contract.
    baseline, candidate = fixed_b + adapt_i, adapt_b + fixed_i
    identity = (baseline - candidate) - ((fixed_b - adapt_b) - (fixed_i - adapt_i))
    if not np.allclose(identity, 0., atol=1e-12 * max(1., float(np.max(np.abs(baseline))))):
        raise AssertionError('schedule-by-adaptation interaction algebra differs')
    return {
        'estimand': '(ar2_refit_q-ar2_full_adapt)_burst-(ar2_refit_q-ar2_full_adapt)_interleaved',
        'units': 'absolute squared-error improvement (positive means more adaptation gain under burst)',
        'paired': _paired(baseline, candidate, names, config),
        'bootstrap_construction': 'nonnegative fixedBurst+adaptInterleave versus adaptBurst+fixedInterleave',
        'relative_mse_interpretation': False,
    }


def _assert_interleaved_parent_daily_prefix(row, parent, *, loss_steps: int, config) -> None:
    """Replay only complete post-bootstrap daily blocks from the frozen parent.

    A 104-step schedule prefix usually ends within a day.  Comparing its final
    partial day would turn a prefix equality check into a changing-denominator
    comparison, so that terminal fragment remains retained for reported metrics
    but is not part of this exact-control assertion.
    """
    full_days = loss_steps // int(config['day_block_steps'])
    if not full_days:
        return
    try:
        parent_daily = parent['daily_losses']
        daily = row['daily_losses']
        for arm in ARMS:
            if (len(daily[arm]['step_counts_by_day']) < full_days
                    or len(parent_daily[arm]['step_counts_by_day']) < full_days):
                raise AssertionError('adaptation parent daily prefix is incomplete for ' + arm)
            if (daily[arm]['step_counts_by_day'][:full_days]
                    != parent_daily[arm]['step_counts_by_day'][:full_days]):
                raise AssertionError('adaptation parent daily block lengths changed for ' + arm)
            if (daily[arm]['loss_sums_by_day_node_channel'][:full_days]
                    != parent_daily[arm]['loss_sums_by_day_node_channel'][:full_days]):
                raise AssertionError('adaptation parent daily prefix changed for ' + arm)
    except (KeyError, TypeError) as exc:
        raise AssertionError('adaptation parent lacks frozen daily losses') from exc


def _schedule_rows(values, old_values, common, bank, scales, shared, names, positions, fits, config, roster):
    rows, losses, traces = {}, {}, {}
    for policy in SCHEDULES:
        trace, truncation = _trimmed_burst_schedule(len(values), policy, roster=roster)
        full_q = {name: np.asarray(fits[name]['residual_second_moment'], dtype=np.float64) for name in names}
        row, loss = _evaluate(values[:truncation['retained_steps']], old_values[:truncation['retained_steps']],
                              common, bank, scales, shared, names, positions, trace, fits, config, full_q,
                              selected_arms=ARMS, return_losses=True)
        row['truncation'] = truncation
        # The evaluator's schedule support is retained verbatim, plus the explicit
        # 104-cycle invariant used by this design.
        row['support'] = {**_schedule_support(trace.actions), 'matched_cycle': {
            'steps': _CYCLE_STEPS, 'reports_per_node': 24, 'reports_per_pair': 4},
            'four_consecutive_received_windows_by_node': np.lib.stride_tricks.sliding_window_view(
                trace.actions, 4, axis=0).all(axis=-1).sum(axis=0).tolist()}
        rows[policy], losses[policy], traces[policy] = row, loss, trace
    return rows, losses, traces


def _pilot(common, bank, splits, scales, shared, names, positions, fits, config, rosters):
    requested = int(config['pilot_steps'])
    zero = np.zeros((requested, len(positions), len(names)))
    started = time.perf_counter()
    for roster in rosters:
        _, losses, _ = _schedule_rows(zero, zero, common, bank, scales, shared, names, positions, fits, config, roster)
        for arm in ARMS:
            _paired(losses['pair_balanced_13'][arm], losses['pair_burst4_13'][arm], names, config)
        _adaptation_interaction(losses['pair_balanced_13'], losses['pair_burst4_13'], names, config)
    retained = 1 + _CYCLE_STEPS * ((requested - 1) // _CYCLE_STEPS)
    total = sum(1 + _CYCLE_STEPS * ((len(splits[names[0]][phase]) - 1) // _CYCLE_STEPS)
                for phase in ('selection', 'replication'))
    # Both two-schedule/two-roster factors were timed in the pilot and are needed
    # in the native panel, so they cancel in this matched projection.
    return (time.perf_counter() - started) / retained * total, {
        'requested_steps': requested, 'whole_cycle_retained_steps': retained,
        'dropped_terminal_steps': requested - retained, 'sourcefree': True,
        'arms_timed': list(ARMS), 'schedules_timed': list(SCHEDULES),
        'rosters_timed': len(rosters), 'metrics_timed': True,
    }


def run_temporal_burst(fit_native, replication_native, parents, config, positions, *, adaptation_parent):
    """Run the predeclared source-free-gated burst panel with frozen AR2 fits."""
    require_design(config)
    if not isinstance(parents, dict):
        raise ValueError('temporal burst requires parent mapping')
    adaptation = (adaptation_parent or {}).get('result', {})
    if adaptation.get('status') != 'TEMPORAL_ADAPTATION_DEVELOPMENT_COMPLETE':
        raise ValueError('temporal burst requires complete temporal adaptation parent')
    try:
        fits = adaptation['fits']
        if set(config['channels']) - set(fits):
            raise KeyError('channel fits')
        latent = parents['latent_parent']
    except (KeyError, TypeError) as exc:
        raise ValueError('temporal burst requires saved adaptation fits and latent parent') from exc
    prepared = _prepare(fit_native, replication_native, parents['parent'], parents['bridge'],
                        parents['portable_parent'], parents['factorial_parent'], parents['received_parent'],
                        latent['config'], positions)
    names, splits, scales, bank, means, shared, common = prepared
    rosters = [np.random.default_rng(seed).permutation(13) for seed in ROSTER_SEEDS]
    projected, pilot = _pilot(common, bank, splits, scales, shared, names, positions, fits, config, rosters)
    if projected > config['maximum_projection_seconds']:
        return {'status': 'TEMPORAL_BURST_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
                'maximum_seconds': config['maximum_projection_seconds'], 'pilot': pilot,
                'held_opened': False, 'native_evaluation_executed': False,
                'fits_reused_from_adaptation_parent': True}
    matrices = {}
    for seed, roster in zip(ROSTER_SEEDS, rosters, strict=True):
        phases = {}
        for phase in ('selection', 'replication'):
            values = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
            old_values = np.stack([splits[name][phase] for name in names], axis=-1)
            rows, losses, _ = _schedule_rows(values, old_values, common, bank, scales, shared, names,
                                               positions, fits, config, roster)
            parent_phase = adaptation.get('rosters', {}).get('seed_' + str(seed), {}).get('phases', {}).get(phase)
            _assert_interleaved_parent_daily_prefix(
                rows['pair_balanced_13'], parent_phase, loss_steps=len(losses['pair_balanced_13']['ar2_full_q']),
                config=config,
            )
            phases[phase] = {
                'schedules': rows,
                'cross_schedule_per_arm': {arm: _paired(losses[SCHEDULES[0]][arm], losses[SCHEDULES[1]][arm], names, config)
                                           for arm in ARMS},
                'schedule_by_adaptation_interaction': _adaptation_interaction(
                    losses[SCHEDULES[0]], losses[SCHEDULES[1]], names, config),
            }
        matrices['seed_' + str(seed)] = {'seed': seed, 'label_to_physical_permutation': roster.tolist(),
                                         'phases': phases}
    return {'status': 'TEMPORAL_BURST_DEVELOPMENT_COMPLETE', 'rosters': matrices,
            'pilot': pilot, 'projected_seconds': projected, 'held_opened': False,
            'native_evaluation_executed': True, 'fits_reused_from_adaptation_parent': True,
            'interleaved_full_day_prefix_replayed_exactly': True,
            'frozen_controls_replayed_exactly': False, 'independent_reproduction': False,
            'role_or_local_int8_claim': False,
            'scope': 'matched_N13_K3_104step_temporal-report-grouping development experiment'}


__all__ = ('ARMS', 'ROSTER_SEEDS', 'SCHEDULES', '_adaptation_interaction', '_assert_interleaved_parent_daily_prefix', '_paired',
           '_trimmed_burst_schedule', 'require_design', 'run_temporal_burst')
