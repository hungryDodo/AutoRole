"""Bounded reporter-copy sensitivity for the frozen N=13 structured matrix.

This development-only diagnostic changes only the decoder's reporter-copy
recurrence.  It replays the structured-correlation parent as the legacy arm
and evaluates the one predeclared alternative on identical data, models and
action masks.  It neither opens held sources nor selects a convention.
"""
from __future__ import annotations

import time

import numpy as np

from autorole.data.indoor_spatial_pair_observation import (
    _MODES, _ROSTER_SEEDS, _evaluate_schedule, _modes, _prepare,
    _trimmed_pair_schedule,
)
from autorole.data.indoor_spatial_received_covariance_experiment import _phase_values
from autorole.data.indoor_spatial_refresh_attribution import _contrast


_SCHEDULE = 'pair_balanced_13'
_COPIES = ('state_and_output', 'output_only')
_ARMS = (*_MODES, 'exchangeable', 'fullbank_mixture')


def _require_design(config):
    """Reject any expansion of the predeclared two-by-two bounded matrix."""
    if (config.get('gamma') != 1 / 288
            or config.get('modes') != list(_MODES + ('exchangeable',))
            or config.get('correlation_structure') != 'exchangeable'
            or config.get('schedules') != [_SCHEDULE]
            or config.get('reporter_copies') != list(_COPIES)
            or config.get('roster_seeds') != list(_ROSTER_SEEDS)):
        raise ValueError('latent reporter feedback design differs from fixed bounds')
    if config.get('maximum_projection_seconds', 181) > 180:
        raise ValueError('latent reporter feedback maximum cost exceeds approved 180 seconds')
    if config.get('innovation_diagnostics') and (config.get('pilot_steps') != 512
            or config.get('day_block_steps') != 288):
        raise ValueError('innovation diagnostic pilot and day bounds differ')


def _parent_result(structured_parent):
    if not isinstance(structured_parent, dict):
        raise ValueError('latent reporter feedback requires a structured parent envelope')
    result = structured_parent.get('result')
    if (not isinstance(result, dict)
            or result.get('status') != 'STRUCTURED_CORRELATION_DEVELOPMENT_COMPLETE'):
        raise ValueError('latent reporter feedback requires completed structured parent')
    if not all('seed_' + str(seed) in result.get('rosters', {}) for seed in _ROSTER_SEEDS):
        raise ValueError('structured parent roster matrix is incomplete')
    return result


def _copy_config(config, reporter_copy):
    """Keep the shared evaluator API while making the tested convention explicit."""
    return {**config, 'reporter_copy': reporter_copy}


def _pilot(common, bank, splits, scales, shared, names, positions, config, rosters):
    """Run every roster/copy cell on zeros before reading phase outcomes."""
    requested_steps = config.get('pilot_steps', 128)
    zero = np.zeros((requested_steps, len(positions), len(names)))
    started = time.perf_counter()
    retained = None
    for roster in rosters:
        trace, truncation = _trimmed_pair_schedule(requested_steps, _SCHEDULE, roster=roster)
        retained = truncation['retained_steps']
        losses = {}
        for reporter_copy in _COPIES:
            _, losses[reporter_copy] = _evaluate_schedule(
                zero[:retained], zero[:retained], common, bank, scales, shared, names, positions,
                trace, _copy_config(config, reporter_copy))
        # The pilot includes the same paired and common-unreported postprocessing
        # as the retained native matrix, still using only a zero field.
        _across_copy(losses, trace, names, config)
    total_retained = sum(1 + 26 * ((len(splits[names[0]][phase]) - 1) // 26)
                         for phase in ('selection', 'replication'))
    # The measured elapsed time includes both rosters and both copies; the same
    # four panels occur once for every retained native phase step.
    projected = (time.perf_counter() - started) / retained * total_retained
    return projected, {'requested_steps': requested_steps, 'whole_cycle_retained_steps': retained,
                       'dropped_terminal_steps': requested_steps - retained,
                       'schedules_timed': [_SCHEDULE], 'rosters_timed': len(rosters),
                       'reporter_copies_timed': list(_COPIES),
                       'sourcefree': True}


def _assert_legacy_replay(row, parent_row):
    """The new evaluator is invalid unless the retained legacy row is exact."""
    for field in ('action_sha256', 'work', 'support', 'truncation'):
        if row[field] != parent_row[field]:
            raise AssertionError('structured parent %s replay changed' % field)
    for arm in _ARMS:
        if row['arms'][arm] != parent_row['arms'][arm]:
            raise AssertionError('structured parent %s arm replay changed' % arm)
    if row['contrasts'] != parent_row['contrasts']:
        raise AssertionError('structured parent contrast replay changed')


def _across_copy(losses, trace, names, config):
    """Legacy minus output-only; positive improvement favors output-only."""
    output = {}
    for arm in _ARMS:
        reference, candidate = losses['state_and_output'][arm], losses['output_only'][arm]
        common = _contrast(reference, candidate, trace.actions, trace.actions, names, config)
        output[arm] = {'paired': {'pooled': common['pooled'], 'channels': common['channels']},
                       'common_unreported': common['common_unreported'],
                       'reference': 'state_and_output', 'candidate': 'output_only',
                       'positive_effect': 'lower loss for output_only than state_and_output'}
    return output


def _phase_matrix(fit_native, replication_native, names, splits, scales, bank, means, shared, common,
                  config, positions, roster, parent_phases):
    phases = {}
    for phase in ('selection', 'replication'):
        values = _phase_values(fit_native, replication_native, names, config, means, shared, phase)
        old_values = np.stack([splits[name][phase] for name in names], axis=-1)
        trace, truncation = _trimmed_pair_schedule(len(values), _SCHEDULE, roster=roster)
        rows, losses = {}, {}
        for reporter_copy in _COPIES:
            row, losses[reporter_copy] = _evaluate_schedule(
                values[:truncation['retained_steps']], old_values[:truncation['retained_steps']], common,
                bank, scales, shared, names, positions, trace, _copy_config(config, reporter_copy))
            row['truncation'] = truncation
            rows[reporter_copy] = row
        _assert_legacy_replay(rows['state_and_output'],
                              parent_phases[phase]['schedules'][_SCHEDULE])
        phases[phase] = {'schedules': {_SCHEDULE: {
            'copy_conventions': rows,
            'across_copy_per_arm': _across_copy(losses, trace, names, config),
            'action_sha256': trace.action_sha256, 'work': rows['state_and_output']['work'],
            'support': rows['state_and_output']['support'], 'truncation': truncation,
        }}}
    return phases


def run_latent_feedback(fit_native, replication_native, empirical, bridge, portable_parent,
                        factorial_parent, received_parent, config, positions, *, structured_parent,
                        latent_parent=None):
    """Evaluate the fixed reporter-copy matrix with an exact structured replay guard."""
    _require_design(config)
    parent = _parent_result(structured_parent)
    calibration = config.get('innovation_diagnostics', False)
    if calibration and (not isinstance(latent_parent, dict) or
            latent_parent.get('result', {}).get('status') != 'LATENT_REPORTER_FEEDBACK_DEVELOPMENT_COMPLETE'):
        raise ValueError('innovation calibration requires frozen latent feedback parent')
    prepared = _prepare(fit_native, replication_native, empirical, bridge, portable_parent,
                        factorial_parent, received_parent, config, positions)
    names, splits, scales, bank, means, shared, common = prepared
    rosters = [np.random.default_rng(seed).permutation(13) for seed in _ROSTER_SEEDS]
    projected, pilot = _pilot(common, bank, splits, scales, shared, names, positions, config, rosters)
    if projected > config['maximum_projection_seconds']:
        return {'status': 'LATENT_REPORTER_FEEDBACK_PILOT_COST_EXCEEDED',
                'projected_seconds': projected, 'maximum_seconds': config['maximum_projection_seconds'],
                'pilot': pilot, 'native_evaluation_executed': False, 'held_opened': False,
                'scope': 'sourcefree_zero_field_two_roster_two_copy_pilot;no_quality_result'}
    matrices = {}
    for seed, roster in zip(_ROSTER_SEEDS, rosters, strict=True):
        key = 'seed_' + str(seed)
        matrices[key] = {'seed': seed, 'label_to_physical_permutation': roster.tolist(),
                         'phases': _phase_matrix(
                             fit_native, replication_native, names, splits, scales, bank, means, shared,
                             common, config, positions, roster, parent['rosters'][key]['phases'])}
        if calibration:
            old = latent_parent['result']['rosters'][key]
            assert old['label_to_physical_permutation'] == roster.tolist(), 'latent parent roster changed'
            for phase, row in matrices[key]['phases'].items():
                current = row['schedules'][_SCHEDULE]
                previous = old['phases'][phase]['schedules'][_SCHEDULE]
                for copy in _COPIES:
                    _assert_legacy_replay(current['copy_conventions'][copy], previous['copy_conventions'][copy])
                assert current['across_copy_per_arm'] == previous['across_copy_per_arm'], 'latent copy contrasts changed'
    return {'status': ('RECEIVED_INNOVATION_CALIBRATION_DEVELOPMENT_COMPLETE' if calibration
                       else 'LATENT_REPORTER_FEEDBACK_DEVELOPMENT_COMPLETE'), 'rosters': matrices,
            **({'latent_parent_replayed_exactly': True, 'innovation_diagnostics': True} if calibration else {}),
            'predeclared_roster_seeds': list(_ROSTER_SEEDS), 'reporter_copies': list(_COPIES),
            'projected_seconds': projected, 'pilot': pilot, 'held_opened': False,
            'native_evaluation_executed': True, 'structured_parent_replayed_exactly': True,
            'selection_rule': 'report both predeclared copy conventions and rosters; no winner selection',
            'scope': 'dense_central_N13_received_only_reporter_copy_sensitivity;development_only',
            'method_boundary': 'output_only changes recurrence only; models, masks, schedules and fullbank stay fixed',
            'role_or_local_int8_claim': False, 'independent_reproduction': False}


__all__ = ('run_latent_feedback',)
