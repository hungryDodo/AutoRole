"""Can paid received vectors identify the useful reconstruction expert?"""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_bounded_refresh import refresh_trace
from autorole.data.indoor_spatial_crossnode_dynamics import fit_crossnode_model, fit_random_walk_model
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_innovation_covariance import prepare_fields, risk_summary
from autorole.data.indoor_spatial_model_weights import model_weights, mix_predictions
from autorole.data.indoor_spatial_patterns_reporting import decode_action_trace
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule


EXPERTS = ('diagonal', 'var', 'rw')


def score_alignment(scores, expert_errors, mask, *, block_steps):
    """Offline target diagnostic only; its labels must never update weights."""
    rows = []
    for start in range(0, len(scores), block_steps):
        end = min(start + block_steps, len(scores))
        losses = expert_errors[start:end][mask[start:end]].mean(axis=0)
        density = scores[start:end].mean(axis=0)
        rows.append({'steps': end - start, 'mean_received_log_density': density.tolist(),
            'unreported_mse': losses.tolist(), 'likelihood_winner': int(np.argmax(density)),
            'unreported_error_winner': int(np.argmin(losses))})
    return {'blocks': rows, 'winner_agreement_fraction': float(np.mean([
        r['likelihood_winner'] == r['unreported_error_winner'] for r in rows])),
        'boundary': 'offline_block_targets_are_diagnostic_not_available_to_weighting'}


def weight_summary(weights, block_steps):
    return {'mean_weights': weights.mean(axis=0).tolist(),
        'mean_entropy_nats': float(np.mean(-np.sum(weights * np.log(np.maximum(weights, 1e-300)), axis=1))),
        'winner_change_rate': float(np.mean(np.argmax(weights[1:], axis=1) != np.argmax(weights[:-1], axis=1))),
        'mean_l1_change': float(np.abs(np.diff(weights, axis=0)).sum(axis=1).mean()),
        'block_mean_weights': [weights[s:s + block_steps].mean(axis=0).tolist() for s in range(0, len(weights), block_steps)]}


def run_identification(fit_native, replication_native, empirical, bridge, parents, config):
    names = config['channels']
    models, splits, scales, _, covariances = prepare_fields(fit_native, replication_native, empirical, bridge, config)
    bank, fit_rows = {}, {}
    for name in names:
        train = split_and_bin(fit_native[name], config['rows_per_bin'])[0]
        train = (train - bridge['result']['fits'][name]['train_mean']) / scales[name]
        base = models[name]['empirical']
        var, var_fit = fit_crossnode_model(train, base)
        rw, rw_fit = fit_random_walk_model(train, base)
        if var is None:
            raise ValueError('retained stable VAR expert failed training replay')
        bank[name] = dict(zip(EXPERTS, (base, var, rw)))
        fit_rows[name] = {'var': var_fit, 'rw': rw_fit}
    synthetic_trace = covariance_schedule(128, [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance')
    started = time.perf_counter()
    for channel in bank.values():
        for model in channel.values():
            decode_action_trace(np.zeros(synthetic_trace.actions.shape), model, synthetic_trace, 'full_received',
                                block_steps=32, retain_predictive_diagnostics=True)
    pilot_seconds = time.perf_counter() - started
    total_steps = sum(len(x) for x in splits[names[0]].values())
    if pilot_seconds * total_steps / 128 * 2 > config['maximum_filter_projection_seconds']:
        raise RuntimeError('filter bank pilot exceeds declared cost')
    selected_static, phases, selected_mode = {}, {}, None
    for phase in ('selection', 'replication'):
        steps = len(splits[names[0]][phase])
        traces = {'coverage_legacy': covariance_schedule(steps, [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance'),
                  'refresh': refresh_trace(steps, covariances, anchor_count=2)[0]}
        arms, schedule_losses = {}, {}
        for arm, trace in traces.items():
            channels, losses = {}, {key: [] for key in ('static', 'uniform', 'recursive', 'discounted')}
            selected_static.setdefault(arm, {})
            for name in names:
                expert_rows, predictions, scores, errors, timings = {}, [], [], [], {}
                for expert, model in bank[name].items():
                    started = time.perf_counter()
                    decoded = decode_action_trace(splits[name][phase], model, trace, 'full_received',
                        block_steps=config['day_block_steps'], retain_squared_error=True,
                        retain_posterior_variance=True, retain_predictive_diagnostics=True)
                    timings[expert] = time.perf_counter() - started
                    row = {'loss': _summary(decoded.squared_error, trace.actions, scales[name]),
                        'risk': risk_summary(decoded.squared_error, decoded.posterior_variance, trace.actions, model.measurement_variance)}
                    key = {'diagonal': 'empirical', 'var': 'var_joint', 'rw': 'rw_joint'}[expert]
                    retained = parents[expert]['result']['phases'][phase]['arms'][arm]
                    if trace.action_sha256 != retained['action_sha256'] or row != retained['channels'][name][key]:
                        raise ValueError('parent expert action/loss/risk replay differs')
                    expert_rows[expert] = row
                    predictions.append(decoded.predictions)
                    scores.append(decoded.received_log_density)
                    errors.append(decoded.squared_error)
                predictions, scores, errors = np.stack(predictions, axis=-1), np.stack(scores, axis=-1), np.stack(errors, axis=-1)
                if phase == 'selection':
                    selected_static[arm][name] = int(np.argmin(errors.mean(axis=(0, 1))))
                estimates = {'static': predictions[:, :, selected_static[arm][name]], 'uniform': predictions.mean(axis=-1)}
                summaries, weighting_times = {}, {}
                for mode, alpha in (('recursive', 1.0), ('discounted', .99)):
                    started = time.perf_counter()
                    weights = model_weights(scores, alpha=alpha, floor=.001 / len(EXPERTS))
                    estimates[mode] = mix_predictions(predictions, weights)
                    weighting_times[mode] = time.perf_counter() - started
                    summaries[mode] = weight_summary(weights, config['day_block_steps'])
                variant_rows = {}
                for variant, prediction in estimates.items():
                    # All experts know reporter cells exactly; preserve copying under float mixing.
                    prediction = prediction.copy()
                    prediction[trace.actions[1:]] = splits[name][phase][1:][trace.actions[1:]]
                    squared = (prediction - splits[name][phase][1:]) ** 2
                    losses[variant].append(squared)
                    variant_rows[variant] = _summary(squared, trace.actions, scales[name])
                channels[name] = {'experts': expert_rows, 'variants': variant_rows, 'weights': summaries,
                    'score_alignment': score_alignment(scores, errors, ~trace.actions[1:], block_steps=config['day_block_steps']),
                    'filter_seconds_with_diagnostics': timings, 'weighting_seconds': weighting_times}
            schedule_losses[arm] = {v: np.stack(x, axis=-1) for v, x in losses.items()}
            arms[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=config['bytes_per_channel'],
                                    overhead=config['packet_overhead_bytes'])}
        if phase == 'selection':
            selected_mode = min(('recursive', 'discounted'), key=lambda v: (float(schedule_losses['coverage_legacy'][v].mean()), v))
        for arm, row in arms.items():
            losses = schedule_losses[arm]
            row['contrasts'] = {mode + '_vs_' + reference: _contrast(losses[reference], losses[mode],
                traces[arm].actions, traces[arm].actions, names, config)
                for mode in ('recursive', 'discounted') for reference in ('static', 'uniform')}
        phases[phase] = {'arms': arms}
    success = all(p['arms']['coverage_legacy']['contrasts'][selected_mode + '_vs_' + ref]['pooled']['3']['absolute_95_interval'][0] > 0
                  for p in phases.values() for ref in ('static', 'uniform'))
    n = len(scales[names[0]])
    return {'status': 'RECEIVED_ONLY_MODEL_WEIGHTS_SURVIVE_CONTROLS' if success else 'RECEIVED_ONLY_MODEL_WEIGHTS_NOT_ROBUSTLY_SUPERIOR',
        'phases': phases, 'fits': fit_rows, 'expert_order': list(EXPERTS),
        'selected_static_on_sample00': selected_static, 'selected_weight_mode_on_sample00_coverage': selected_mode,
        'synthetic_bank_pilot_seconds': pilot_seconds, 'parents_reproduced_exactly': True,
        'compute_boundary': {'filters_per_channel_mixture': 3, 'filters_per_channel_static': 1,
            'filter_state_float64_bytes_lower_bound_mixture': len(names) * 3 * (n + n * n) * 8,
            'weight_float64_bytes': len(names) * 3 * 8,
            'not_measured_device_SRAM_or_p99': True, 'timings_include_diagnostics': True},
        'held_opened': False, 'independent_reproduction': False,
        'full_DMA_parameter_learning_IMM_or_role_local_model_claim': False}
