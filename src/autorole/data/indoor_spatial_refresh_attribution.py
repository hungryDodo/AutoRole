"""Challenge refresh against identity controls and stronger causal schedulers."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_bounded_refresh import _paired, refresh_trace, run_refresh
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, decode_errors, grouped_schedules, vector_work
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, bin_field
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule, identity_controls


def _contrast(reference, candidate, reference_mask, candidate_mask, names, config) -> dict:
    common = ~reference_mask[1:] & ~candidate_mask[1:]
    return {'pooled': _paired(reference.mean(axis=-1), candidate.mean(axis=-1), config),
            'channels': {name: _paired(reference[:, :, i], candidate[:, :, i], config) for i, name in enumerate(names)},
            'common_unreported': {'cells': int(common.sum()),
                'reference_mse_by_channel': reference[common].mean(axis=0).tolist(),
                'candidate_mse_by_channel': candidate[common].mean(axis=0).tolist()}}


def run_attribution(fit_native, replication_native, empirical, bridge, refresh, config) -> dict:
    if run_refresh(fit_native, replication_native, empirical, bridge, config) != refresh['result']:
        raise ValueError('refresh parent reproduction differs')
    names = config['channels']
    covariances = [np.asarray(empirical['channels'][n]['models']['empirical']['fit']['covariance']) for n in names]
    fields, scales, splits = [], {}, {}
    for name in names:
        fit = bridge['result']['fits'][name]
        fields.append(FieldModel(*(np.asarray(fit[key]) for key in (
            'normalized_train_mean', 'alpha', 'initial_covariance', 'process_covariance', 'measurement_variance'))))
        scales[name] = np.asarray(fit['train_scale'])
        _, selection, _ = split_and_bin(fit_native[name], config['rows_per_bin'])
        replication = bin_field(replication_native[name], config['rows_per_bin'])
        splits[name] = {phase: (values - fit['train_mean']) / scales[name]
                       for phase, values in (('selection', selection), ('replication', replication))}
    # A model-only cost pilot cannot inspect current targets or alter source boundaries.
    pilot = {}
    for policy in ('exact_covariance', 'age_error_index'):
        started = time.perf_counter()
        covariance_schedule(128, fields, count=3, policy=policy)
        pilot[policy] = time.perf_counter() - started
    total_steps = sum(len(view) for view in splits[names[0]].values())
    if sum(pilot.values()) * total_steps / 128 > config['maximum_scheduler_projection_seconds']:
        raise RuntimeError('model-only scheduler pilot exceeds declared cost; do not scale')
    phases, selected_reference = {}, None
    candidate_decoder = refresh['result']['selected_on_sample00']['refresh_decoder']
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        standard, old_static = grouped_schedules(steps, covariances, count=3)
        refresh_action, new_anchors = refresh_trace(steps, covariances, anchor_count=2)
        traces, identities = identity_controls(steps, covariances, old_static=old_static, new_anchors=new_anchors)
        traces.update({'old_static': standard['static'], 'refresh': refresh_action})
        timings = {}
        for policy in ('exact_covariance', 'age_error_index'):
            started = time.perf_counter()
            traces[policy] = covariance_schedule(steps, fields, count=3, policy=policy)
            timings[policy] = time.perf_counter() - started
        rows, losses = {}, {}
        for arm, trace in traces.items():
            channels, errors = {}, {}
            for index, name in enumerate(names):
                channel_errors = decode_errors(splits[name][phase], fields[index], covariances[index], trace,
                                                block_steps=config['day_block_steps'])
                channels[name] = {decoder: _summary(loss, trace.actions, scales[name])
                                  for decoder, loss in channel_errors.items()}
                for decoder, loss in channel_errors.items():
                    errors.setdefault(decoder, []).append(loss)
            losses[arm] = {decoder: np.stack(channel_errors, axis=-1) for decoder, channel_errors in errors.items()}
            rows[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=config['bytes_per_channel'],
                                    overhead=config['packet_overhead_bytes'])}
        if rows['refresh']['channels'] != refresh['result']['phases'][phase]['channels']:
            raise ValueError('refresh loss replay differs')
        if rows['old_static']['channels'] != bridge['result']['phases'][phase]['static']['channels']:
            raise ValueError('static loss replay differs')
        for row in rows.values():
            if row['work']['steady_reports'] != rows['refresh']['work']['steady_reports']:
                raise ValueError('analytic control changed packet budget')
        if phase == 'selection':
            selected_reference = min(((policy, decoder) for policy in ('exact_covariance', 'age_error_index')
                                       for decoder in losses[policy]), key=lambda arm: (
                float(losses[arm[0]][arm[1]].mean()), arm))
        contrasts = {'refresh_vs_best_analytic': _contrast(
            losses[selected_reference[0]][selected_reference[1]], losses['refresh'][candidate_decoder],
            traces[selected_reference[0]].actions, traces['refresh'].actions, names, config)}
        for decoder in losses['refresh']:
            contrasts['nested_refresh_vs_old_static__' + decoder] = _contrast(
                losses['old_static'][decoder], losses['nested_refresh'][decoder],
                traces['old_static'].actions, traces['nested_refresh'].actions, names, config)
            contrasts['refresh_vs_fixed_new_anchors__' + decoder] = _contrast(
                losses['fixed_new_anchors'][decoder], losses['refresh'][decoder],
                traces['fixed_new_anchors'].actions, traces['refresh'].actions, names, config)
        phases[phase] = {'arms': rows, 'contrasts': contrasts, 'scheduler_seconds': timings}
    robust = all(row['absolute_95_interval'][0] > 0 for phase in phases.values()
                  for row in phase['contrasts']['refresh_vs_best_analytic']['pooled'].values())
    return {'status': 'REFRESH_SURVIVES_ANALYTIC_CONTROLS' if robust else 'REFRESH_ADVANTAGE_NOT_ROBUST_TO_ANALYTIC_CONTROLS',
            'refresh_survives': robust, 'phases': phases, 'identity_rosters_zero_based': identities,
            'reference_selected_on_sample00': {'schedule': selected_reference[0], 'decoder': selected_reference[1]},
            'refresh_decoder_frozen_from_parent': candidate_decoder, 'model_only_pilot_seconds': pilot,
            'parents_reproduced_exactly': True, 'independent_reproduction': False, 'held_opened': False,
            'optimality_role_local_learner_or_measured_system_claim': False}
