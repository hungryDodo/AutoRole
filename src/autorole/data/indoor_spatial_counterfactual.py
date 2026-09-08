"""One-step subset diagnostics along an immutable received-history anchor.

Counterfactual observations are explicitly supplied per subset. Only the external
evaluator has full target values. Hindsight subset choices are not causal teachers.
"""
from __future__ import annotations

from itertools import combinations
import time
import numpy as np

from autorole.data.indoor_spatial_grouped_causal_bridge import _summary
from autorole.data.indoor_spatial_local_access import local_scores, prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import _kalman_update
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule, posterior_reductions
from autorole.data.indoor_spatial_model_risk import predictive_affine_risk


def subset_predictions(mean, covariance, noise, subsets, observations):
    """Batched scalar-equivalent updates; no full-field target argument."""
    mean, covariance, noise, subsets, observations = map(np.asarray, (mean, covariance, noise, subsets, observations))
    if (mean.ndim != 1 or covariance.shape != (len(mean), len(mean)) or noise.shape != mean.shape
            or subsets.ndim != 2 or min(subsets.shape) < 1 or not np.issubdtype(subsets.dtype, np.integer)
            or observations.shape != subsets.shape or np.any(subsets < 0) or np.any(subsets >= len(mean))
            or np.any(np.diff(np.sort(subsets, axis=1), axis=1) == 0) or np.any(noise <= 0)
            or not all(np.isfinite(x).all() for x in (mean, covariance, noise, observations))
            or not np.allclose(covariance, covariance.T, atol=1e-12, rtol=0)):
        raise ValueError('invalid subset prediction inputs')
    innovation = covariance[subsets[:, :, None], subsets[:, None, :]].copy()
    diagonal = np.arange(subsets.shape[1])
    innovation[:, diagonal, diagonal] += noise[subsets]
    gain_t = np.linalg.solve(innovation, covariance[subsets])
    prediction = mean + np.einsum('bkn,bk->bn', gain_t, observations - mean[subsets])
    prediction[np.arange(len(subsets))[:, None], subsets] = observations
    return prediction


def anchor_history(values, banks, trace, *, stride):
    """Advance ONLY on anchor reports. Readonly probe copies cannot alter history."""
    x = np.asarray(values)
    if (x.ndim != 3 or x.shape[:2] != trace.actions.shape or x.shape[2] != len(banks)
            or stride < 1 or not np.isfinite(x).all()
            or not banks or len({len(b) for b in banks}) != 1
            or any(m.node_count != x.shape[1] for bank in banks for m in bank)):
        raise ValueError('invalid anchor history')
    channels, experts = len(banks), len(banks[0])
    state = [[x[0, :, c].copy() for _ in bank] for c, bank in enumerate(banks)]
    covariance = [[m.initial_covariance.copy() for m in bank] for bank in banks]
    predictions = np.empty((len(x) - 1, x.shape[1], channels, experts))
    last, last_step = x[0].copy(), np.zeros(x.shape[1], dtype=int)
    probes = []
    for step in range(1, len(x)):
        for c, bank in enumerate(banks):
            for e, model in enumerate(bank):
                state[c][e] = model.predict_mean(state[c][e])
                covariance[c][e] = model.predict_covariance(covariance[c][e], diagonal=False)
        if (step - 1) % stride == 0:
            probe = {'step': step, 'means': np.asarray(state).copy(), 'covariances': np.asarray(covariance).copy(),
                     'last_delivered': last.copy(), 'age': step - last_step}
            for value in probe.values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
            probes.append(probe)
        nodes = np.flatnonzero(trace.actions[step])
        for c, bank in enumerate(banks):
            for e, model in enumerate(bank):
                state[c][e], covariance[c][e] = _kalman_update(state[c][e], covariance[c][e], nodes,
                    x[step, nodes, c], model.measurement_variance[nodes])
                state[c][e][nodes] = x[step, nodes, c]
                predictions[step - 1, :, c, e] = state[c][e]
        last[nodes], last_step[nodes] = x[step, nodes], step
    predictions.setflags(write=False)
    return predictions, probes


def receiver_scores(current, means, covariances, noises):
    """Explicit receiver-state proxies, not exact task VoI or legal-local state."""
    channels, experts, nodes = means.shape
    mean = means.mean(axis=1).T
    discrepancy = np.sum((current - mean) ** 2, axis=-1)
    displacement = np.zeros(nodes)
    for c in range(channels):
        updates = np.zeros((nodes, nodes))
        for e in range(experts):
            p = covariances[c, e]
            gain = p / (np.diag(p) + noises[c, e])[None, :]
            updates += gain * (current[:, c] - means[c, e])[None, :] / experts
        # The evaluator copies each observed reporter exactly, including the mixture.
        updates[np.arange(nodes), np.arange(nodes)] = current[:, c] - mean[:, c]
        displacement += np.sum(updates ** 2, axis=0)
    return {'receiver_error': discrepancy, 'receiver_displacement': displacement}


def probe_predictions(current, probe, banks, subsets):
    return np.stack([np.stack([subset_predictions(probe['means'][c, e], probe['covariances'][c, e],
        model.measurement_variance, subsets, current[subsets, c]) for e, model in enumerate(bank)], axis=-1)
        for c, bank in enumerate(banks)], axis=-2)


def probe_risks(probe, noise, subsets):
    """Only the receiver's pre-receipt state enters the predictive choice."""
    return {key: np.stack([predictive_affine_risk(probe['means'][c], probe['covariances'][c],
        noise[c], subsets, include_disagreement=include) for c in range(len(noise))], axis=-1)
        for key, include in (('predictive_full', True), ('predictive_within', False))}


def run_counterfactual(fit_native, replication_native, empirical, bridge, parent, config, counterfactual_parent=None):
    names = config['channels']
    copy_control = config.get('copy_only_control', False)
    risk_control = config.get('predictive_risk_control', False)
    if risk_control and (copy_control or counterfactual_parent is None):
        raise ValueError('predictive risk requires original parent and unchanged full decoder')
    decoders = ('uniform', 'static', 'uniform_copy') if copy_control else ('uniform', 'static')
    if copy_control and counterfactual_parent is None:
        raise ValueError('copy-only control requires retained counterfactual parent')
    models, splits, scales, bank = prepare_expert_bank(fit_native, replication_native, empirical, bridge, config)
    banks = [bank[n] for n in names]
    fields = [models[n]['empirical'] for n in names]
    nodes, stride = fields[0].node_count, config['probe_stride']
    if config['day_block_steps'] % stride:
        raise ValueError('probe stride must partition native day bins')
    subsets = np.asarray(list(combinations(range(nodes), 3)))
    subset_ids = {tuple(s): i for i, s in enumerate(subsets)}
    noise = np.asarray([[m.measurement_variance for m in b] for b in banks])
    static = [parent['result']['selected_static_on_sample00']['coverage_legacy'][n] for n in names]
    synthetic_trace = covariance_schedule(128, [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance')
    started = time.perf_counter()
    _, synthetic = anchor_history(np.zeros((*synthetic_trace.actions.shape, len(names))), banks, synthetic_trace, stride=stride)
    for p in synthetic:
        probe_predictions(np.zeros((nodes, len(names))), p, banks, subsets)
        if risk_control:
            probe_risks(p, noise, subsets)
    pilot = time.perf_counter() - started
    if pilot * sum(len(x) for x in splits[names[0]].values()) / 128 > config['maximum_projection_seconds']:
        raise RuntimeError('counterfactual pilot exceeds declared cost')
    methods = ('coverage', 'local', 'receiver_error', 'receiver_displacement', 'nominal_covariance', 'hindsight')
    original_methods = methods
    if risk_control:
        methods += ('predictive_full', 'predictive_within')
    phases = {}
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        trace = covariance_schedule(len(x), [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance')
        anchor, probes = anchor_history(x, banks, trace, stride=stride)
        # Exact all-bin replay checks the new stream against the existing scalar decoder.
        for c, n in enumerate(names):
            for key, prediction in (('uniform', anchor[:, :, c].mean(axis=-1)), ('static', anchor[:, :, c, static[c]])):
                prediction = prediction.copy()
                prediction[trace.actions[1:]] = x[1:, :, c][trace.actions[1:]]
                loss = _summary((prediction - x[1:, :, c]) ** 2, trace.actions, scales[n])
                retained = parent['result']['phases'][phase]['arms']['coverage_legacy']
                if trace.action_sha256 != retained['action_sha256'] or loss != retained['channels'][n]['variants'][key]:
                    raise ValueError('anchor parent replay differs')
        rows, selected_losses, selected_masks = [], {}, {}
        for scope in ('all', 'reserved'):
            for decoder in decoders:
                for method in methods:
                    selected_losses[scope, decoder, method], selected_masks[scope, decoder, method] = [], []
        for p in probes:
            step = p['step']
            # Compute prior-only candidate risks before giving the evaluator current targets.
            risks = probe_risks(p, noise, subsets) if risk_control else {}
            estimates = probe_predictions(x[step], p, banks, subsets)
            uniform = estimates.mean(axis=-1)
            uniform[np.arange(len(subsets))[:, None], subsets] = x[step][subsets]
            fixed = np.stack([estimates[:, :, c, static[c]] for c in range(len(names))], axis=-1)
            predictions = {'uniform': uniform, 'static': fixed}
            if copy_control:
                copy = np.broadcast_to(p['means'].mean(axis=1).T, uniform.shape).copy()
                copy[np.arange(len(subsets))[:, None], subsets] = x[step][subsets]
                predictions['uniform_copy'] = copy
            baseline = subset_ids[tuple(np.flatnonzero(trace.actions[step]))]
            np.testing.assert_allclose(estimates[baseline], anchor[step - 1], rtol=1e-12, atol=1e-12)
            scores = {'local': local_scores(x[step], p['last_delivered'], p['age'], fields)}
            scores.update(receiver_scores(x[step], p['means'], p['covariances'], noise))
            reduction = posterior_reductions(list(p['covariances'].reshape(-1, nodes, nodes)), list(noise.reshape(-1, nodes)), subsets)
            out = {'step': step, 'scopes': {}}
            for scope in ('all', 'reserved'):
                reserved = (step - 1) % nodes
                eligible = np.arange(len(subsets)) if scope == 'all' else np.flatnonzero(np.any(subsets == reserved, axis=1))
                choices = {'coverage': baseline, 'nominal_covariance': int(eligible[np.argmax(reduction[eligible])])}
                choices.update({key: int(eligible[np.argmin(value[eligible].mean(axis=(1, 2)))])
                    for key, value in risks.items()})
                for method, score in scores.items():
                    order = np.lexsort((np.arange(nodes), -score))
                    chosen = order[:3] if scope == 'all' else np.r_[reserved, order[order != reserved][:2]]
                    choices[method] = subset_ids[tuple(sorted(chosen))]
                scope_rows = {}
                for decoder, prediction in predictions.items():
                    errors = (prediction - x[step]) ** 2
                    choice = dict(choices, hindsight=int(eligible[np.argmin(errors[eligible].mean(axis=(1, 2)))]))
                    if errors[choice['hindsight']].mean() > errors[baseline].mean() + 1e-12:
                        raise AssertionError('included baseline exceeds hindsight bound')
                    if decoder == 'uniform_copy' and not np.isclose(errors[choice['hindsight']].mean(),
                            errors[choice['receiver_error']].mean(), atol=1e-12, rtol=1e-12):
                        raise AssertionError('receiver-error ranking must attain copy-only optimum')
                    scope_rows[decoder] = {}
                    for method, index in choice.items():
                        mask = np.zeros(nodes, dtype=bool)
                        mask[subsets[index]] = True
                        selected_losses[scope, decoder, method].append(errors[index])
                        selected_masks[scope, decoder, method].append(mask)
                        scope_rows[decoder][method] = {'nodes': subsets[index].tolist(), 'mse_by_channel': errors[index].mean(axis=0).tolist()}
                out['scopes'][scope] = scope_rows
                if risk_control:
                    actual = (uniform - x[step]) ** 2
                    risk_rows = {}
                    for key, value in risks.items():
                        predicted_scores, actual_scores = value[eligible].mean(axis=(1, 2)), actual[eligible].mean(axis=(1, 2))
                        correlation = (float(np.corrcoef(predicted_scores, actual_scores)[0, 1])
                            if min(predicted_scores.std(), actual_scores.std()) > 0 else None)
                        risk_rows[key] = {'subset_risk_pearson': correlation,
                            'selected': {method: {'predicted_mse_by_channel': value[index].mean(axis=0).tolist(),
                                'actual_mse_by_channel': actual[index].mean(axis=0).tolist()}
                                for method, index in choices.items() if method in ('coverage', 'nominal_covariance', 'predictive_full', 'predictive_within')}}
                    out.setdefault('predictive_risk', {})[scope] = risk_rows
            if copy_control or risk_control:
                retained = counterfactual_parent['result']['phases'][phase]['probes'][len(rows)]
                if step != retained['step'] or any({m: out['scopes'][s][d][m] for m in original_methods} != retained['scopes'][s][d]
                        for s in ('all', 'reserved') for d in ('uniform', 'static')):
                    raise ValueError('original counterfactual probe replay differs')
            rows.append(out)
        analysis_config = dict(config, day_block_steps=config['day_block_steps'] // stride)
        scopes = {}
        for scope in ('all', 'reserved'):
            scopes[scope] = {}
            for decoder in decoders:
                errors = {m: np.asarray(selected_losses[scope, decoder, m]) for m in methods}
                masks = {m: np.vstack((np.ones(nodes, dtype=bool), selected_masks[scope, decoder, m])) for m in methods}
                scopes[scope][decoder] = {'contrasts': {m + '_vs_coverage': _contrast(errors['coverage'], errors[m], masks['coverage'], masks[m], names, analysis_config) for m in methods if m != 'coverage'},
                    'summaries': {m: {n: _summary(errors[m][:, :, c], masks[m], scales[n]) for c, n in enumerate(names)} for m in methods},
                    'mean_regret_to_hindsight': {m: float((errors[m] - errors['hindsight']).mean()) for m in methods},
                    'mean_subset_overlap_with_hindsight': {m: float(np.mean(np.sum(masks[m][1:] & masks['hindsight'][1:], axis=1))) for m in methods},
                    'mean_subset_overlap_with_local': {m: float(np.mean(np.sum(masks[m][1:] & masks['local'][1:], axis=1))) for m in methods}}
                if risk_control:
                    scopes[scope][decoder]['contrasts'].update({'predictive_full_vs_' + reference: _contrast(
                        errors[reference], errors['predictive_full'], masks[reference], masks['predictive_full'], names, analysis_config)
                        for reference in ('nominal_covariance', 'predictive_within')})
                    scopes[scope][decoder]['predictive_risk_audit'] = {key: {
                        'mean_subset_risk_pearson': float(np.mean([r['predictive_risk'][scope][key]['subset_risk_pearson']
                            for r in rows if r['predictive_risk'][scope][key]['subset_risk_pearson'] is not None]))
                            if any(r['predictive_risk'][scope][key]['subset_risk_pearson'] is not None for r in rows) else None,
                        'scope': 'risk_targets_uniform_decoder_only_not_static_calibration',
                        'at_selected_action': {method: {metric: np.mean([r['predictive_risk'][scope][key]['selected'][method][metric]
                            for r in rows], axis=0).tolist() for metric in ('predicted_mse_by_channel', 'actual_mse_by_channel')}
                            for method in ('coverage', 'nominal_covariance', 'predictive_full', 'predictive_within')}}
                        for key in ('predictive_full', 'predictive_within')}
            if copy_control:
                contrasts = {}
                for method in methods:
                    if method == 'hindsight':
                        continue  # Different hindsight selections are not a same-action ablation.
                    full_error, copy_error = [np.asarray(selected_losses[scope, d, method]) for d in ('uniform', 'uniform_copy')]
                    full_mask, copy_mask = [np.vstack((np.ones(nodes, dtype=bool), selected_masks[scope, d, method])) for d in ('uniform', 'uniform_copy')]
                    np.testing.assert_array_equal(full_mask, copy_mask)
                    contrasts[method + '_copy_vs_full_same_action'] = _contrast(full_error, copy_error, full_mask, copy_mask, names, analysis_config)
                full_base = np.asarray(selected_losses[scope, 'uniform', 'coverage'])
                full_mask = np.vstack((np.ones(nodes, dtype=bool), selected_masks[scope, 'uniform', 'coverage']))
                for method in ('local', 'receiver_error'):
                    copy_error = np.asarray(selected_losses[scope, 'uniform_copy', method])
                    copy_mask = np.vstack((np.ones(nodes, dtype=bool), selected_masks[scope, 'uniform_copy', method]))
                    contrasts[method + '_copy_vs_full_coverage'] = _contrast(full_base, copy_error, full_mask, copy_mask, names, analysis_config)
                scopes[scope]['propagation_contrasts'] = contrasts
        phases[phase] = {'probes': rows, 'probe_count': len(probes), 'scopes': scopes}
    opportunity = all(p['scopes']['reserved']['uniform']['contrasts']['hindsight_vs_coverage']['pooled']['3']['absolute_95_interval'][0] > 0 for p in phases.values())
    status = 'FIXED_HISTORY_SUBSET_OPPORTUNITY_REMAINS' if opportunity else 'NO_ROBUST_SAMPLED_FIXED_HISTORY_SUBSET_OPPORTUNITY'
    if copy_control:
        harmful = all(p['scopes']['reserved']['propagation_contrasts']['receiver_error_copy_vs_full_same_action']['pooled']['3']['absolute_95_interval'][0] > 0 for p in phases.values())
        status = 'CURRENT_CROSS_NODE_UPDATE_HARM_SUPPORTED' if harmful else 'CROSS_NODE_UPDATE_HARM_NOT_UNIFORM'
    if risk_control:
        robust = all(p['scopes']['reserved']['uniform']['contrasts']['predictive_full_vs_coverage']['pooled']['3']['absolute_95_interval'][0] > 0
            for p in phases.values())
        status = 'PREDICTIVE_TASK_RISK_PROBE_GAIN' if robust else 'PREDICTIVE_TASK_RISK_PROBE_GAIN_NOT_ROBUST'
    return {'status': status, 'copy_only_control': copy_control,
        'predictive_risk_control': risk_control,
        'original_probes_replayed_exactly': True if copy_control or risk_control else None,
        'phases': phases, 'pilot_seconds': pilot, 'parent_all_bin_replay_exact': True,
        'subset_count': len(subsets), 'reserved_subset_count': (nodes - 1) * (nodes - 2) // 2,
        'sampling': {'stride_native_bins': stride, 'first_steady_bin': 1, 'probes_per_complete_day': config['day_block_steps'] // stride},
        'information_boundary': 'receiver_proxies_require_extra_shared_belief_hindsight_sees_full_targets_and_is_not_a_causal_teacher_or_distillation_target',
        'scope_boundary': 'one_step_probes_on_fixed_coverage_history_not_closed_loop_or_horizon_optimality',
        'receiver_mean_float64_payload_plus_header_bytes_proxy': nodes * len(names) * 8 + 9,
        'receiver_displacement_requires_additional_gain_and_expert_mean_information': True,
        'cost_matched_deployment_or_role_claim': False, 'held_opened': False, 'independent_reproduction': False}
