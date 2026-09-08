"""Whole-node local information diagnostic, not free distributed arbitration.

Each score uses only that node's current/past samples and last delivered value.
Top-K arbitration is centralized over float32 scores. Its star implementation
is explicitly charged, while decoder inputs remain the delivered vectors only.
"""
from __future__ import annotations

import hashlib
import math
import time
import numpy as np

from autorole.data.indoor_spatial_crossnode_dynamics import fit_crossnode_model, fit_random_walk_model
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_innovation_covariance import prepare_fields
from autorole.data.indoor_spatial_patterns_reporting import ActionTrace, decode_action_trace
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule


def local_scores(value, last_delivered, age, fields):
    """One score per node; no cross-node current value or receiver belief access."""
    value, last_delivered, age = map(np.asarray, (value, last_delivered, age))
    if (value.ndim != 2 or value.shape != last_delivered.shape or age.shape != (len(value),)
            or value.shape[1] != len(fields) or np.any(age < 0)
            or any(m.node_count != len(value) for m in fields)
            or not all(np.isfinite(x).all() for x in (value, last_delivered, age))):
        raise ValueError('invalid local score inputs')
    centers = np.stack([m.local_center(last_delivered[:, c], age) for c, m in enumerate(fields)], axis=-1)
    scores = np.sum((value - centers) ** 2, axis=-1)
    if np.any(scores > np.finfo(np.float32).max):
        raise ValueError('priority exceeds declared float32 representation')
    return scores.astype(np.float32)


def local_rank_trace(values, fields, *, count, lag, reserve_coverage=False):
    x = np.asarray(values)
    if (x.ndim != 3 or len(x) < 3 or x.shape[2] != len(fields)
            or not 1 <= count < x.shape[1] or lag not in (0, 1) or not np.isfinite(x).all()):
        raise ValueError('invalid local access source/budget')
    steps, nodes, _ = x.shape
    actions = np.zeros((steps, nodes), dtype=bool)
    actions[0] = True
    delivered, last_step = x[0].copy(), np.zeros(nodes, dtype=int)
    for step in range(1, steps):
        cut = step - lag
        scores = local_scores(x[cut], delivered, cut - last_step, fields)
        selected = np.lexsort((np.arange(nodes), -scores))[:count]
        if reserve_coverage:
            reserved = (step - 1) % nodes
            order = np.lexsort((np.arange(nodes), -scores))
            selected = np.r_[reserved, order[order != reserved][:count - 1]]
        actions[step, selected] = True
        # Reliable delivery assumed. Unselected raw samples never update the delivery state.
        delivered[selected] = x[step, selected]
        last_step[selected] = step
    selector = 'local_current_rank' if lag == 0 else 'local_lagged_rank'
    return ActionTrace(selector, actions, None, None, (),
        hashlib.sha256(np.packbits(actions, axis=None).tobytes()).hexdigest())


def access_work(actions, *, ranked, channels=2, bytes_per_channel=4, overhead=9):
    row = vector_work(actions, channels=channels, bytes_per_channel=bytes_per_channel, overhead=overhead)
    steps, nodes = len(actions) - 1, actions.shape[1]
    scores = steps * nodes if ranked else 0
    grants = steps if ranked else 0
    priority_bytes = scores * (4 + overhead)
    grant_bytes = grants * (math.ceil(nodes / 8) + overhead)
    row.update(steady_sensed_nodes=steps * nodes if ranked else row['steady_reports'])
    row['steady_channel_samples'] = row['steady_sensed_nodes'] * channels
    row.update(priority_frames=scores, priority_tx_bytes=priority_bytes,
        grant_frames=grants, grant_tx_bytes=grant_bytes, node_grant_rx_bytes=grant_bytes * nodes,
        total_tx_frame_bytes=row['steady_frame_bytes'] + priority_bytes + grant_bytes,
        total_rx_endpoint_bytes=row['steady_frame_bytes'] + priority_bytes + grant_bytes * nodes,
        full_reporting_tx_frame_bytes=steps * nodes * (channels * bytes_per_channel + overhead),
        receiver_prediction_feedback_bytes=0, priority_dtype='float32',
        information_boundary='local_current_or_lagged_own_history_scores_only' if ranked else 'pre_current_model_only_schedule',
        transport_boundary='ideal_reliable_star_proxy_not_measured_radio_latency_energy_or_finite_hop')
    row['star_tx_exceeds_full_reporting'] = row['total_tx_frame_bytes'] > row['full_reporting_tx_frame_bytes']
    return row


def prepare_expert_bank(fit_native, replication_native, empirical, bridge, config):
    names = config['channels']
    models, splits, scales, _, _ = prepare_fields(fit_native, replication_native, empirical, bridge, config)
    bank = {}
    for name in names:
        train = split_and_bin(fit_native[name], config['rows_per_bin'])[0]
        train = (train - bridge['result']['fits'][name]['train_mean']) / scales[name]
        base = models[name]['empirical']
        var = fit_crossnode_model(train, base)[0]
        if var is None:
            raise ValueError('retained stable VAR failed replay')
        bank[name] = (base, var, fit_random_walk_model(train, base)[0])
    return models, splits, scales, bank


def run_local_access(fit_native, replication_native, empirical, bridge, parent, config, unguarded_parent=None):
    names = config['channels']
    guard = config.get('coverage_guard', False)
    if guard and unguarded_parent is None:
        raise ValueError('coverage guard requires retained unguarded parent')
    models, splits, scales, bank = prepare_expert_bank(fit_native, replication_native, empirical, bridge, config)
    fields = [models[n]['empirical'] for n in names]
    pilot_trace = local_rank_trace(np.zeros((128, fields[0].node_count, len(names))), fields, count=3, lag=0)
    started = time.perf_counter()
    for name in names:
        for model in bank[name]:
            decode_action_trace(np.zeros(pilot_trace.actions.shape), model, pilot_trace,
                'full_received', block_steps=32, retain_predictions=True)
    pilot_seconds = time.perf_counter() - started
    total_steps = sum(len(x) for x in splits[names[0]].values())
    if pilot_seconds * total_steps / 128 * (5 if guard else 3) > config['maximum_filter_projection_seconds']:
        raise RuntimeError('filter bank exceeds declared cost pilot')
    static = parent['result']['selected_static_on_sample00']['coverage_legacy']
    phases = {}
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        traces = {'coverage': covariance_schedule(len(x), [models[n]['legacy'] for n in names], count=3, policy='coverage_covariance'),
            'current': local_rank_trace(x, fields, count=3, lag=0, reserve_coverage=guard),
            'lagged': local_rank_trace(x, fields, count=3, lag=1, reserve_coverage=guard)}
        if guard:
            traces.update(unguarded_current=local_rank_trace(x, fields, count=3, lag=0),
                          unguarded_lagged=local_rank_trace(x, fields, count=3, lag=1))
        arms, losses = {}, {}
        for arm, trace in traces.items():
            channels, arm_losses = {}, {'uniform': [], 'static': []}
            for c, name in enumerate(names):
                started = time.perf_counter()
                predictions = np.stack([decode_action_trace(x[:, :, c], m, trace, 'full_received',
                    block_steps=config['day_block_steps'], retain_predictions=True).predictions for m in bank[name]], axis=-1)
                elapsed = time.perf_counter() - started
                variants = {}
                for key, pred in (('uniform', predictions.mean(axis=-1)), ('static', predictions[:, :, static[name]])):
                    pred = pred.copy()
                    pred[trace.actions[1:]] = x[1:, :, c][trace.actions[1:]]
                    squared = (pred - x[1:, :, c]) ** 2
                    variants[key] = _summary(squared, trace.actions, scales[name])
                    arm_losses[key].append(squared)
                    if arm == 'coverage':
                        retained = parent['result']['phases'][phase]['arms']['coverage_legacy']
                        if trace.action_sha256 != retained['action_sha256'] or variants[key] != retained['channels'][name]['variants'][key]:
                            raise ValueError('coverage parent action or mixture loss replay differs')
                    elif arm.startswith('unguarded_'):
                        retained = unguarded_parent['result']['phases'][phase]['arms'][arm.removeprefix('unguarded_')]
                        if trace.action_sha256 != retained['action_sha256'] or variants[key] != retained['channels'][name]['variants'][key]:
                            raise ValueError('unguarded parent action or mixture loss replay differs')
                channels[name] = {'variants': variants, 'bank_seconds': elapsed}
            losses[arm] = {key: np.stack(e, axis=-1) for key, e in arm_losses.items()}
            arms[arm] = {'channels': channels, 'action_sha256': trace.action_sha256,
                'work': access_work(trace.actions, ranked=arm != 'coverage')}
        contrasts = {decoder + '_current_vs_' + reference: _contrast(losses[reference][decoder], losses['current'][decoder],
            traces[reference].actions, traces['current'].actions, names, config)
            for decoder in ('uniform', 'static') for reference in ('coverage', 'lagged')}
        if guard:
            contrasts.update({decoder + '_' + arm + '_vs_unguarded': _contrast(losses['unguarded_' + arm][decoder],
                losses[arm][decoder], traces['unguarded_' + arm].actions, traces[arm].actions, names, config)
                for decoder in ('uniform', 'static') for arm in ('current', 'lagged')})
        phases[phase] = {'arms': arms, 'contrasts': contrasts}
    information_value = all(p['contrasts']['uniform_current_vs_' + r]['pooled']['3']['absolute_95_interval'][0] > 0
        for p in phases.values() for r in ('coverage', 'lagged'))
    return {'status': 'CURRENT_LOCAL_INFORMATION_VALUE_WITH_COST_BLOCK' if information_value else 'CURRENT_LOCAL_INFORMATION_NOT_ROBUST_UNDER_STRONG_ENSEMBLE',
        'phases': phases, 'parent_coverage_reproduced_exactly': True, 'synthetic_bank_pilot_seconds': pilot_seconds,
        'coverage_guard': guard, 'unguarded_parent_reproduced_exactly': True if guard else None,
        'local_information_value': information_value,
        'star_access_cost_dominated_by_full_reporting': all(p['arms']['current']['work']['star_tx_exceeds_full_reporting'] for p in phases.values()),
        'static_expert_indices_frozen_from_parent': static,
        'decoder_boundary': 'received_only_approximation_ignores_informative_ranking_no_conditionalGaussian_optimality_claim',
        'cost_boundary': 'report_count_matched_information_diagnostic_not_total_work_matched_benefit',
        'held_opened': False, 'independent_reproduction': False, 'role_or_shared_local_int8_claim': False}
