"""Bounded burst replay for the observed-only AR2 residual statistic.

The new arm is deliberately evaluated beside, rather than in place of, the
five frozen temporal-burst controls.  Its residual is an observed statistic
(and includes model and measurement error), not a latent-noise estimate.
"""
from __future__ import annotations

import time
from typing import Mapping

import numpy as np

from autorole.data.indoor_spatial_pair_observation import _prepare, _schedule_support
from autorole.data.indoor_spatial_received_covariance_experiment import _phase_values
from autorole.data.indoor_spatial_received_temporal_experiment import _assert_full_temporal_parent_replay, _evaluate
from autorole.data.indoor_spatial_temporal_burst import ARMS as PARENT_ARMS, ROSTER_SEEDS, _paired, _trimmed_burst_schedule


ARM = 'ar2_observed_residual_adapt'
GATED_ARM = 'ar2_support_gated_full_adapt'
ARMS = (*PARENT_ARMS, GATED_ARM, ARM)
SCHEDULE = 'pair_burst4_13'


def require_design(config: Mapping[str, object]) -> None:
    """Fail closed if this single-statistic, bounded panel changes."""
    expected = {
        'models': list(ARMS), 'schedules': [SCHEDULE], 'roster_seeds': list(ROSTER_SEEDS),
        'campaigns': ['Sample00', 'Sample01'], 'channels': ['temperature_c', 'humidity_percent'],
        'node_count': 13, 'reports_per_step': 3, 'rows_per_bin': 30, 'cycle_steps': 104,
        'pilot_steps': 417, 'maximum_projection_seconds': 180, 'gamma': 1 / 288,
        'held_opened': False, 'day_block_steps': 288, 'block_days': [1, 3],
        'bootstrap_samples': 2000, 'bootstrap_seed': 2026090704,
        'bytes_per_channel': 4, 'packet_overhead_bytes': 9, 'reporter_copy': 'output_only',
    }
    if (config.get('temporal_fullq_attribution') is not True
            or config.get('temporal_adaptation') is not True
            or config.get('temporal_observed_residual') is not True):
        raise ValueError('observed residual requires inherited full-Q and temporal adaptation modes')
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('observed residual design differs from its predeclared bounds')
    if config.get('maximum_projection_seconds', 0) > 180:
        raise ValueError('observed residual maximum cost exceeds approved bound')


def _daily_blocks(baseline: Mapping, candidate: Mapping, *, days: int, samples: int, seed: int,
                  day_steps: int) -> dict:
    """Paired block bootstrap directly from retained daily sums and cell counts.

    Each sampled block carries its own denominator.  In particular, a terminal
    partial day remains a partial block rather than being silently promoted to
    a uniformly weighted day.
    """
    if days < 1 or samples < 1 or day_steps < 1:
        raise ValueError('daily block days, samples, and day steps must be positive')
    def unpack(row):
        sums = np.asarray(row['loss_sums_by_day_node_channel'], dtype=np.float64)
        raw_counts = np.asarray(row['step_counts_by_day'])
        counts = raw_counts.astype(np.int64, copy=False)
        if (sums.ndim != 3 or len(sums) != len(counts) or not len(counts)
                or not np.issubdtype(raw_counts.dtype, np.integer) or np.any(counts <= 0)
                or np.any(counts > day_steps) or (len(counts) > 1 and np.any(counts[:-1] != day_steps))
                or not np.isfinite(sums).all() or np.any(sums < 0)):
            raise ValueError('daily losses must have finite [day,node,channel] sums and positive counts')
        return sums, counts
    first, first_counts = unpack(baseline)
    second, second_counts = unpack(candidate)
    if first.shape != second.shape or not np.array_equal(first_counts, second_counts):
        raise AssertionError('cross-schedule daily loss support or step counts differ')
    if baseline.get('day_origin') != candidate.get('day_origin'):
        raise AssertionError('cross-schedule daily loss origins differ')
    starts = range(0, len(first_counts), days)
    block_baseline = np.asarray([first[start:start + days].sum() for start in starts])
    block_candidate = np.asarray([second[start:start + days].sum() for start in range(0, len(first_counts), days)])
    cells = first.shape[1] * first.shape[2]
    block_counts = np.asarray([first_counts[start:start + days].sum() * cells
                               for start in range(0, len(first_counts), days)], dtype=np.int64)
    differences = block_baseline - block_candidate
    draws = np.random.default_rng(seed).integers(len(block_counts), size=(samples, len(block_counts)))
    interval = np.quantile(differences[draws].sum(axis=1) / block_counts[draws].sum(axis=1), [.025, .975])
    baseline_mean = block_baseline.sum() / block_counts.sum()
    return {'absolute_mse_improvement': float(differences.sum() / block_counts.sum()),
            'relative_mse_improvement_percent': float(100 * differences.sum() / max(block_baseline.sum(), 1e-15)),
            'absolute_95_interval': interval.tolist(), 'block_steps': None,
            'block_days': int(days), 'block_counts': block_counts.tolist(),
            'block_difference_sums': differences.tolist(), 'bootstrap_samples': int(samples),
            'bootstrap_seed': int(seed), 'positive_blocks': int(np.count_nonzero(differences > 0)),
            'baseline_mse': float(baseline_mean), 'terminal_partial_day_retained': bool(first_counts[-1] != first_counts.max())}


def daily_paired_blocks(baseline: Mapping, candidate: Mapping, config: Mapping[str, object]) -> dict:
    return {str(days): _daily_blocks(baseline, candidate, days=int(days),
                                     samples=int(config['bootstrap_samples']), seed=int(config['bootstrap_seed']),
                                     day_steps=int(config['day_block_steps']))
            for days in config['block_days']}


def _parent_schedule(parent: Mapping, seed: int, phase: str, policy: str) -> Mapping:
    try:
        return parent['result']['rosters']['seed_' + str(seed)]['phases'][phase]['schedules'][policy]
    except (KeyError, TypeError) as exc:
        raise ValueError('observed residual requires complete frozen burst parent schedule') from exc


def _cross_schedule(interleaved_parent_row: Mapping, row: Mapping, names, config) -> dict:
    """Compare retained burst arms to frozen interleaved fullbank by daily sums."""
    parent_daily, current_daily = interleaved_parent_row['daily_losses'], row['daily_losses']
    return {arm: daily_paired_blocks(parent_daily['fullbank_mixture'], current_daily[arm], config)
            for arm in ('ar2_refit_q', 'ar2_full_adapt', GATED_ARM, ARM)}


def _pilot(common, bank, splits, scales, shared, names, positions, fits, config, rosters):
    requested = int(config['pilot_steps'])
    trace, cut = _trimmed_burst_schedule(requested, SCHEDULE, roster=rosters[0])
    zero = np.zeros((cut['retained_steps'], len(positions), len(names)))
    started = time.perf_counter()
    for roster in rosters:
        trace, _ = _trimmed_burst_schedule(requested, SCHEDULE, roster=roster)
        row, _ = _evaluate(zero, zero, common, bank, scales, shared, names, positions, trace, fits, config,
                           {name: np.asarray(fits[name]['residual_second_moment'], dtype=float) for name in names},
                           selected_arms=ARMS, return_losses=True)
        # Time all three daily, weighted cross-schedule statistics too.  Using
        # the same source-free row here affects only cost accounting.
        _cross_schedule(row, row, names, config)
    total = sum(1 + 104 * ((len(splits[names[0]][phase]) - 1) // 104)
                for phase in ('selection', 'replication'))
    return (time.perf_counter() - started) / cut['retained_steps'] * total, {
        'requested_steps': requested, 'whole_cycle_retained_steps': cut['retained_steps'],
        'dropped_terminal_steps': requested - cut['retained_steps'], 'sourcefree': True,
        'arms_timed': list(ARMS), 'schedules_timed': [SCHEDULE], 'rosters_timed': len(rosters),
        'metrics_timed': True,
    }


def run_observed_residual(fit_native, replication_native, parents, config, positions, *, burst_parent, adaptation_parent):
    require_design(config)
    burst = (burst_parent or {}).get('result', {})
    adaptation = (adaptation_parent or {}).get('result', {})
    if burst.get('status') != 'TEMPORAL_BURST_DEVELOPMENT_COMPLETE':
        raise ValueError('observed residual requires complete temporal burst parent')
    if adaptation.get('status') != 'TEMPORAL_ADAPTATION_DEVELOPMENT_COMPLETE':
        raise ValueError('observed residual requires complete temporal adaptation parent')
    try:
        fits, latent = adaptation['fits'], parents['latent_parent']
        if set(config['channels']) - set(fits):
            raise KeyError('fits')
    except (KeyError, TypeError) as exc:
        raise ValueError('observed residual requires saved adaptation fits and latent parent') from exc
    names, splits, scales, bank, means, shared, common = _prepare(
        fit_native, replication_native, parents['parent'], parents['bridge'], parents['portable_parent'],
        parents['factorial_parent'], parents['received_parent'], latent['config'], positions)
    rosters = [np.random.default_rng(seed).permutation(13) for seed in ROSTER_SEEDS]
    projected, pilot = _pilot(common, bank, splits, scales, shared, names, positions, fits, config, rosters)
    if projected > config['maximum_projection_seconds']:
        return {'status': 'OBSERVED_RESIDUAL_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
                'maximum_seconds': config['maximum_projection_seconds'], 'pilot': pilot, 'held_opened': False,
                'native_evaluation_executed': False, 'fits_reused_from_adaptation_parent': True}
    matrices = {}
    full_q = {name: np.asarray(fits[name]['residual_second_moment'], dtype=float) for name in names}
    for seed, roster in zip(ROSTER_SEEDS, rosters, strict=True):
        phases = {}
        for phase in ('selection', 'replication'):
            values = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
            old_values = np.stack([splits[name][phase] for name in names], axis=-1)
            trace, truncation = _trimmed_burst_schedule(len(values), SCHEDULE, roster=roster)
            row, losses = _evaluate(values[:truncation['retained_steps']], old_values[:truncation['retained_steps']],
                                    common, bank, scales, shared, names, positions, trace, fits, config, full_q,
                                    selected_arms=ARMS, return_losses=True)
            row['truncation'] = truncation
            row['support'] = {**_schedule_support(trace.actions), 'matched_cycle': {
                'steps': 104, 'reports_per_node': 24, 'reports_per_pair': 4},
                'four_consecutive_received_windows_by_node': np.lib.stride_tricks.sliding_window_view(
                    trace.actions, 4, axis=0).all(axis=-1).sum(axis=0).tolist()}
            frozen = _parent_schedule(burst_parent, seed, phase, SCHEDULE)
            interleaved = _parent_schedule(burst_parent, seed, phase, 'pair_balanced_13')
            _assert_full_temporal_parent_replay(row, frozen)
            for name in names:
                direct = row['temporal_matrix_work'][ARM][name]
                gated = row['temporal_matrix_work'][GATED_ARM][name]
                for field in ('observed_residual_support_nodes', 'observed_residual_support_steps',
                              'observed_residual_q_updates'):
                    if direct[field] != gated[field]:
                        raise AssertionError('statistic comparison changed supported update clock: ' + field)
            phases[phase] = {'schedule': row,
                'withinburst_observed_residual_contrasts': {key: value for key, value in row['contrasts'].items()
                    if ARM in key},
                'cross_schedule_vs_parent_interleaved_fullbank': _cross_schedule(interleaved, row, names, config)}
        matrices['seed_' + str(seed)] = {'seed': seed, 'label_to_physical_permutation': roster.tolist(), 'phases': phases}
    return {'status': 'OBSERVED_RESIDUAL_DEVELOPMENT_COMPLETE', 'rosters': matrices, 'pilot': pilot,
            'projected_seconds': projected, 'held_opened': False, 'native_evaluation_executed': True,
            'fits_reused_from_adaptation_parent': True, 'frozen_controls_replayed_exactly': True,
            'independent_reproduction': False, 'role_or_local_int8_claim': False,
            'scope': 'matched_N13_K3_burst_observed_residual_statistic_development_experiment'}


__all__ = ('ARM', 'ARMS', 'GATED_ARM', 'SCHEDULE', '_daily_blocks', 'daily_paired_blocks', 'require_design', 'run_observed_residual')
