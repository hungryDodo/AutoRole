"""One bounded refresh intervention; periodic scheduling is a baseline, not novelty."""
from __future__ import annotations

import hashlib

import numpy as np

from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks, split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import (
    _summary, decode_errors, grouped_schedules, run_bridge, vector_work,
)
from autorole.data.indoor_spatial_patterns_reporting import ActionTrace, FieldModel, bin_field


def refresh_trace(steps: int, covariances: list[np.ndarray], *, anchor_count: int, anchors: tuple | None = None) -> tuple:
    if not covariances or not 1 <= anchor_count < len(covariances[0]) - 1:
        raise ValueError('refresh must leave unobserved nodes and one rotating reporting slot')
    if anchors is None:
        _, anchors = grouped_schedules(steps, covariances, count=anchor_count)
    if len(anchors) != anchor_count or len(set(anchors)) != anchor_count or any(n < 0 or n >= len(covariances[0]) for n in anchors):
        raise ValueError('invalid fixed anchor roster')
    remaining = [n for n in range(len(covariances[0])) if n not in anchors]
    actions = np.zeros((steps, len(covariances[0])), dtype=bool)
    actions[0] = True
    actions[:, list(anchors)] = True
    for step in range(1, steps):
        actions[step, remaining[(step - 1) % len(remaining)]] = True
    trace = ActionTrace('periodic_round_robin', actions, None, None, (),
                        hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest())
    return trace, anchors


def _paired(baseline, candidate, config) -> dict:
    return {str(days): paired_blocks(baseline, candidate,
        block_steps=config['day_block_steps'] * days,
        samples=config['bootstrap_samples'], seed=config['bootstrap_seed']) for days in config['block_days']}


def run_refresh(fit_native, replication_native, empirical, parent, config) -> dict:
    reproduced = run_bridge(fit_native, replication_native, empirical, config)
    if reproduced != parent['result']:
        raise ValueError('parent bridge numeric reproduction differs; diagnose before extension')
    names = config['channels']
    parent_selection = reproduced['phases']['selection']
    reference = min(((schedule, decoder) for schedule in parent_selection
                     for decoder in parent_selection[schedule]['channels'][names[0]]),
                    key=lambda arm: (np.mean([parent_selection[arm[0]]['channels'][name][arm[1]]['full_normalized_mse']
                                               for name in names]), arm))
    covariances = [np.asarray(empirical['channels'][name]['models']['empirical']['fit']['covariance']) for name in names]
    fields, splits, scales = {}, {}, {}
    for name in names:
        f = reproduced['fits'][name]
        fields[name] = FieldModel(*(np.asarray(f[key]) for key in (
            'normalized_train_mean', 'alpha', 'initial_covariance', 'process_covariance', 'measurement_variance')))
        scales[name] = np.asarray(f['train_scale'])
        _, selection, _ = split_and_bin(fit_native[name], config['rows_per_bin'])
        replication = bin_field(replication_native[name], config['rows_per_bin'])
        splits[name] = {phase: (values - f['train_mean']) / scales[name]
                       for phase, values in (('selection', selection), ('replication', replication))}
    phases, candidate_decoder = {}, None
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        trace, anchors = refresh_trace(steps, covariances, anchor_count=config['refresh_anchor_count'])
        references, _ = grouped_schedules(steps, covariances, count=config['reports_per_step'])
        baseline_trace = references[reference[0]]
        if not np.array_equal(trace.actions.sum(axis=1), baseline_trace.actions.sum(axis=1)):
            raise ValueError('refresh changed the physical-node budget')
        errors, reference_errors, summaries = {}, {}, {}
        for index, name in enumerate(names):
            values, model = splits[name][phase], fields[name]
            errors[name] = decode_errors(values, model, covariances[index], trace,
                                         block_steps=config['day_block_steps'])
            reference_errors[name] = decode_errors(values, model, covariances[index], baseline_trace,
                                                   block_steps=config['day_block_steps'])[reference[1]]
            summaries[name] = {decoder: _summary(loss, trace.actions, scales[name])
                               for decoder, loss in errors[name].items()}
            if _summary(reference_errors[name], baseline_trace.actions, scales[name]) != reproduced['phases'][phase][reference[0]]['channels'][name][reference[1]]:
                raise ValueError('reference loss replay differs from parent')
        if phase == 'selection':
            candidate_decoder = min(errors[names[0]], key=lambda d: (
                np.mean([summaries[n][d]['full_normalized_mse'] for n in names]), d))
        baseline = np.stack([reference_errors[n] for n in names], axis=-1)
        candidate = np.stack([errors[n][candidate_decoder] for n in names], axis=-1)
        common = ~trace.actions[1:] & ~baseline_trace.actions[1:]
        phases[phase] = {'channels': summaries, 'action_sha256': trace.action_sha256,
            'comparison_pooled': _paired(baseline.mean(axis=-1), candidate.mean(axis=-1), config),
            'comparison_by_channel': {name: _paired(baseline[:, :, i], candidate[:, :, i], config)
                                      for i, name in enumerate(names)},
            'common_unreported': {'cells': int(common.sum()),
                'reference_normalized_mse_by_channel': baseline[common].mean(axis=0).tolist(),
                'candidate_normalized_mse_by_channel': candidate[common].mean(axis=0).tolist()},
            'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=config['bytes_per_channel'],
                                overhead=config['packet_overhead_bytes']),
            'reference_work': reproduced['phases'][phase][reference[0]]['work']}
    signal = all(row['absolute_95_interval'][0] > 0 for phase in phases.values()
                 for row in phase['comparison_pooled'].values())
    both = all(row['absolute_95_interval'][0] > 0 for phase in phases.values()
               for channel in phase['comparison_by_channel'].values() for row in channel.values())
    return {'status': 'POOLED_REFRESH_DEVELOPMENT_SIGNAL' if signal else 'NO_ROBUST_POOLED_REFRESH_GAIN',
            'pooled_signal': signal, 'both_channels_improve': both, 'parent_reproduced_exactly': True,
            'independent_reproduction': False, 'anchors_zero_based': list(anchors),
            'selected_on_sample00': {'reference_schedule': reference[0], 'reference_decoder': reference[1],
                                     'refresh_decoder': candidate_decoder}, 'phases': phases,
            'held_opened': False, 'role_or_system_or_fresh_confirmation_claim': False}
