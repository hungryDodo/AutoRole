"""Matched frozen-expert scheduling; nominal variance is not calibrated ensemble risk."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import decode_action_trace
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule


def matched_schedules(steps, models, bank, names):
    """No observed values enter selection; each schedule owns its covariance rollout."""
    legacy = [models[n]['legacy'] for n in names]
    ensemble = [m for n in names for m in bank[n]]
    traces, seconds = {}, {}
    for name, fields, policy in (
        ('coverage_legacy', legacy, 'coverage_covariance'),
        ('ensemble_exact', ensemble, 'exact_covariance'),
        ('ensemble_coverage', ensemble, 'coverage_covariance'),
    ):
        started = time.perf_counter()
        traces[name] = covariance_schedule(steps, fields, count=3, policy=policy)
        seconds[name] = time.perf_counter() - started
    return traces, seconds


def schedule_work(actions, config):
    work = vector_work(actions, channels=len(config['channels']),
        bytes_per_channel=config['bytes_per_channel'], overhead=config['packet_overhead_bytes'])
    steady = actions[1:]
    dwell = []
    for column in steady.T:
        changes = np.flatnonzero(np.diff(np.r_[False, column, False].astype(int)))
        dwell.extend((changes[1::2] - changes[::2]).tolist())
    work.update(per_node_report_counts=steady.sum(axis=0).tolist(),
        selected_run_mean_bins=float(np.mean(dwell)), selected_run_max_bins=int(max(dwell)),
        selected_runs_include_boundary_censored_runs=True,
        roster_changes=int(np.any(steady[1:] != steady[:-1], axis=1).sum()),
        membership_toggles=int(np.count_nonzero(steady[1:] != steady[:-1])),
        schedule_control_bytes=0,
        control_boundary='precomputable_model_only_synchronized_reliable_schedule;clock_setup_recovery_not_measured',
        switching_energy_and_latency_measured=False)
    return work


def run_ensemble_schedule(fit_native, replication_native, empirical, bridge, parent, config):
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, replication_native, empirical, bridge, config)
    pilot_traces, pilot = matched_schedules(128, models, bank, names)
    started = time.perf_counter()
    for name in names:
        for model in bank[name]:
            decode_action_trace(np.zeros(pilot_traces['coverage_legacy'].actions.shape), model,
                pilot_traces['coverage_legacy'], 'full_received', block_steps=32, retain_predictions=True)
    pilot_filter = time.perf_counter() - started
    total_steps = sum(len(x) for x in splits[names[0]].values())
    projection = (sum(pilot.values()) + 3 * pilot_filter) * total_steps / 128
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('model-only schedule/filter pilot exceeds declared cost')
    static = parent['result']['selected_static_on_sample00']['coverage_legacy']
    phases, selected = {}, None
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        traces, timings = matched_schedules(len(x), models, bank, names)
        arms, losses = {}, {}
        for arm, trace in traces.items():
            channels, errors = {}, {'uniform': [], 'static': []}
            for c, name in enumerate(names):
                started = time.perf_counter()
                predictions = np.stack([decode_action_trace(x[:, :, c], model, trace, 'full_received',
                    block_steps=config['day_block_steps'], retain_predictions=True).predictions for model in bank[name]], axis=-1)
                elapsed = time.perf_counter() - started
                variants = {}
                for key, pred in (('uniform', predictions.mean(axis=-1)), ('static', predictions[:, :, static[name]])):
                    pred = pred.copy()
                    pred[trace.actions[1:]] = x[1:, :, c][trace.actions[1:]]
                    squared = (pred - x[1:, :, c]) ** 2
                    variants[key] = _summary(squared, trace.actions, scales[name])
                    errors[key].append(squared)
                    if arm == 'coverage_legacy':
                        retained = parent['result']['phases'][phase]['arms'][arm]
                        if trace.action_sha256 != retained['action_sha256'] or variants[key] != retained['channels'][name]['variants'][key]:
                            raise ValueError('coverage parent action or mixture loss replay differs')
                channels[name] = {'variants': variants, 'bank_seconds': elapsed}
            losses[arm] = {key: np.stack(e, axis=-1) for key, e in errors.items()}
            arms[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'work': schedule_work(trace.actions, config), 'scheduler_seconds': timings[arm]}
        for arm in arms.values():
            if arm['work']['steady_reports'] != 3 * (len(x) - 1):
                raise ValueError('matched schedule changed report budget')
        if phase == 'selection':
            selected = min(('ensemble_exact', 'ensemble_coverage'),
                key=lambda arm: (float(losses[arm]['uniform'].mean()), arm))
        contrasts = {decoder + '_' + arm + '_vs_legacy': _contrast(
            losses['coverage_legacy'][decoder], losses[arm][decoder],
            traces['coverage_legacy'].actions, traces[arm].actions, names, config)
            for decoder in ('uniform', 'static') for arm in ('ensemble_exact', 'ensemble_coverage')}
        contrasts['uniform_coverage_vs_exact'] = _contrast(losses['ensemble_exact']['uniform'],
            losses['ensemble_coverage']['uniform'], traces['ensemble_exact'].actions,
            traces['ensemble_coverage'].actions, names, config)
        phases[phase] = {'arms': arms, 'contrasts': contrasts, 'selected_schedule_frozen_from_selection': selected}
    robust = all(p['contrasts']['uniform_' + selected + '_vs_legacy']['pooled']['3']['absolute_95_interval'][0] > 0
        for p in phases.values())
    return {'status': 'MATCHED_ENSEMBLE_SCHEDULE_TRANSFER_GAIN' if robust else 'MATCHED_ENSEMBLE_SCHEDULE_GAIN_NOT_ROBUST',
        'selected_on_sample00': selected, 'selected_schedule_robust': robust, 'phases': phases,
        'parent_coverage_reproduced_exactly': True, 'model_only_pilot_seconds': pilot,
        'six_filter_pilot_seconds': pilot_filter, 'projected_seconds': projection,
        'static_expert_indices_frozen_from_parent': static,
        'compute_boundary': {'legacy_scheduler_fields': 2, 'ensemble_scheduler_fields': 6,
            'uniform_decoder_fields': 6, 'static_decoder_fields': 2,
            'scheduler_precomputable': True, 'host_timings_not_nrf52840_cost': True},
        'risk_boundary': 'sum_of_expert_posterior_traces_not_calibrated_mixture_MSE;no_horizon_optimality',
        'information_boundary': 'train_fitted_models_and_own_covariance_history_only;decoder_receives_selected_values',
        'held_opened': False, 'independent_reproduction': False, 'role_or_shared_local_int8_claim': False}
