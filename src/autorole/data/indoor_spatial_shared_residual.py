"""Shared masked-set residual learning over a frozen received-only filter bank.

This is a centralized decoder diagnostic, not a local actor or GRIN reproduction.
The no-current control removes content only from the learned residual branch:
all arms retain current observations in the same frozen baseline decoder.
"""
from __future__ import annotations

import time
import numpy as np
import torch
from torch import nn

from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, grouped_schedules, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import _kalman_update
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import _trace, covariance_schedule


def received_features(values, banks, actions, *, reporter_copy='state_and_output', allow_empty_reports=False):
    """Build causal features; optionally keep posterior means for recurrence.

    ``output_only`` copies actual reporter measurements into output, not latent
    state. Last-received features still represent actual receipts in both modes.
    """
    if reporter_copy not in ('state_and_output', 'output_only'):
        raise ValueError('reporter_copy must be state_and_output or output_only')
    if not isinstance(allow_empty_reports, (bool, np.bool_)):
        raise ValueError('allow_empty_reports must be bool')
    x, mask = np.asarray(values), np.asarray(actions)
    if (x.ndim != 3 or mask.shape != x.shape[:2] or mask.dtype != bool
            or len(x) < 3 or not mask[0].all()
            or (not allow_empty_reports and not mask[1:].any(axis=1).all())
            or not np.isfinite(x).all() or len(banks) != x.shape[2]
            or not banks or len({len(b) for b in banks}) != 1
            or any(m.node_count != x.shape[1] for b in banks for m in b)):
        raise ValueError('invalid received feature stream')
    channels, nodes = len(banks), x.shape[1]
    state = [[x[0, :, c].copy() for _ in b] for c, b in enumerate(banks)]
    covariance = [[m.initial_covariance.copy() for m in b] for b in banks]
    last, last_step = x[0].copy(), np.zeros(nodes, dtype=int)
    history, innovation, predictions = [], [], []
    for step in range(1, len(x)):
        for c, bank in enumerate(banks):
            for e, model in enumerate(bank):
                state[c][e] = model.predict_mean(state[c][e])
                covariance[c][e] = model.predict_covariance(covariance[c][e], diagonal=False)
        means = np.asarray(state)
        node = np.concatenate((means.transpose(2, 0, 1).reshape(nodes, -1), last,
            np.log1p(step - last_step)[:, None]), axis=-1)
        selected = np.flatnonzero(mask[step])
        delta = np.zeros((nodes, channels))
        delta[selected] = x[step, selected] - means.mean(axis=1).T[selected]
        history.append(node)
        innovation.append(delta)
        if selected.size:
            for c, bank in enumerate(banks):
                for e, model in enumerate(bank):
                    state[c][e], covariance[c][e] = _kalman_update(state[c][e], covariance[c][e], selected,
                        x[step, selected, c], model.measurement_variance[selected])
                    if reporter_copy == 'state_and_output':
                        state[c][e][selected] = x[step, selected, c]
        pred = np.asarray(state).mean(axis=1).T
        pred[selected] = x[step, selected]
        predictions.append(pred)
        last[selected], last_step[selected] = x[step, selected], step
    result = {'node': np.asarray(history, dtype=np.float32), 'innovation': np.asarray(innovation, dtype=np.float32),
        'base': np.asarray(predictions), 'mask': mask[1:].copy()}
    for value in result.values():
        value.setflags(write=False)
    return result


class SharedResidual(nn.Module):
    def __init__(self, node_features, channels, *, hidden=32, nonlinear=True, no_current=False, center_history=False, geometry_free=False):
        super().__init__()
        self.no_current = no_current
        self.center_history = center_history
        self.geometry_free = geometry_free
        if center_history and (node_features != 9 or channels != 2):
            raise ValueError('history centering requires the declared two-channel three-expert features')
        self.message = nn.Sequential(nn.Linear(node_features + channels + 3, hidden),
            nn.ReLU() if nonlinear else nn.Identity())
        self.readout = (nn.Sequential(nn.Linear(node_features + hidden, hidden), nn.ReLU(), nn.Linear(hidden, channels))
            if nonlinear else nn.Sequential(nn.Linear(node_features + hidden, channels)))
        nn.init.zeros_(self.readout[-1].weight)
        nn.init.zeros_(self.readout[-1].bias)

    def forward(self, node, innovation, mask, positions):
        batch, nodes, _ = node.shape
        if self.center_history:
            # Receiver has each node's last delivered value before current reports.
            # Center within this time step, never across a minibatch/time/source window.
            level = node[..., 6:8].mean(dim=1, keepdim=True)
            node = torch.cat((node[..., :3] - level[..., :1], node[..., 3:6] - level[..., 1:2],
                node[..., 6:8] - level, node[..., 8:]), dim=-1)
        # Physical relative positions, not a measured radio adjacency.
        relative = positions[None, :, :] - positions[:, None, :]
        geometry = torch.cat((relative, (relative ** 2).sum(dim=-1, keepdim=True)), dim=-1)
        if self.geometry_free:
            geometry = torch.zeros_like(geometry)
        content = torch.zeros_like(innovation) if self.no_current else innovation
        content = torch.where(mask[..., None], content, torch.zeros_like(content))
        sender = torch.cat((node, content), dim=-1)[:, None].expand(-1, nodes, -1, -1)
        pair = torch.cat((sender, geometry[None].expand(batch, -1, -1, -1)), dim=-1)
        messages = self.message(pair) * mask[:, None, :, None]
        pooled = messages.sum(dim=2) / mask.sum(dim=1).clamp_min(1)[:, None, None]
        correction = self.readout(torch.cat((node, pooled), dim=-1))
        return torch.where(mask[..., None], torch.zeros_like(correction), correction)


def fit_residual(features, targets, positions, config, *, seed, arm, updates=None):
    torch.manual_seed(seed)
    model = SharedResidual(features['node'].shape[-1], targets.shape[-1], hidden=config['hidden'],
        nonlinear=arm != 'linear', no_current=arm == 'no_current', center_history=config.get('history_centering', False),
        geometry_free=config.get('geometry_free', False))
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    arrays = {key: torch.tensor(features[key]) for key in ('node', 'innovation', 'mask')}
    response = torch.tensor(targets - features['base'], dtype=torch.float32)
    geometry = torch.tensor(positions, dtype=torch.float32)
    rng, curve = np.random.default_rng(seed), []
    started = time.perf_counter()
    for step in range(config['updates'] if updates is None else updates):
        rows = rng.integers(len(targets), size=config['batch_size'])
        pred = model(*(arrays[k][rows] for k in ('node', 'innovation', 'mask')), geometry)
        loss = ((pred - response[rows]) ** 2)[~arrays['mask'][rows]].mean()
        if not torch.isfinite(loss):
            raise ValueError('nonfinite training loss')
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 0 or (step + 1) % 20 == 0:
            curve.append({'update': step + 1, 'batch_unreported_mse': float(loss.detach())})
    return model.eval(), {'seconds': time.perf_counter() - started, 'curve': curve,
        'parameters': sum(p.numel() for p in model.parameters()),
        'weights': {k: v.detach().tolist() for k, v in model.state_dict().items()}}


def residual_predictions(model, features, positions, batch_size=256):
    output = []
    geometry = torch.tensor(positions, dtype=torch.float32)
    with torch.no_grad():
        for start in range(0, len(features['base']), batch_size):
            part = {k: torch.tensor(features[k][start:start + batch_size]) for k in ('node', 'innovation', 'mask')}
            output.append(model(*(part[k] for k in ('node', 'innovation', 'mask')), geometry).numpy())
    return features['base'] + np.concatenate(output)


def run_shared_residual(fit_native, replication_native, empirical, bridge, parent, config, positions, learned_parent=None):
    torch.set_num_threads(1)
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, replication_native, empirical, bridge, config)
    banks = [bank[n] for n in names]
    positions = np.asarray(positions)
    if positions.shape != (banks[0][0].node_count, 2) or not np.isfinite(positions).all():
        raise ValueError('invalid physical coordinates')
    coordinate_scale = float(np.ptp(positions, axis=0).max())
    if coordinate_scale <= 0:
        raise ValueError('degenerate geometry')
    positions = (positions - positions.mean(axis=0)) / coordinate_scale
    train = np.stack([(split_and_bin(fit_native[n], config['rows_per_bin'])[0]
        - bridge['result']['fits'][n]['train_mean']) / scales[n] for n in names], axis=-1)
    legacy_fields = [models[n]['legacy'] for n in names]
    pilot_trace = covariance_schedule(128, legacy_fields, count=3, policy='coverage_covariance')
    started = time.perf_counter()
    pilot_features = received_features(np.zeros((128, train.shape[1], len(names))), banks, pilot_trace.actions)
    feature_seconds = time.perf_counter() - started
    pilot_model, pilot = fit_residual(pilot_features, np.zeros_like(pilot_features['base']), positions, config,
        seed=config['seeds'][0], arm='nonlinear', updates=20)
    started = time.perf_counter()
    residual_predictions(pilot_model, pilot_features, positions)
    inference_seconds = time.perf_counter() - started
    total_steps = 3 * len(train) + 2 * sum(len(v) for v in splits[names[0]].values())
    projection = pilot['seconds'] * config['updates'] / 20 * 3 * len(config['seeds']) + feature_seconds * total_steps / 128
    projection += inference_seconds * (total_steps - 3 * len(train)) * 3 * len(config['seeds']) / 128
    if learned_parent is not None:
        projection += inference_seconds * (total_steps - 3 * len(train)) * 3 * len(config['seeds']) / 128
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('shared decoder pilot exceeds declared cost')
    traces = {'coverage': covariance_schedule(len(train), legacy_fields, count=3, policy='coverage_covariance'),
        'rotation': grouped_schedules(len(train), [m.initial_covariance for m in legacy_fields], count=3)[0]['rotating']}
    rng = np.random.default_rng(config['mask_seed'])
    random_actions = np.zeros(train.shape[:2], dtype=bool)
    random_actions[0] = True
    for row in random_actions[1:]:
        row[rng.choice(train.shape[1], 3, replace=False)] = True
    traces['random'] = _trace(random_actions, 'train_random_K3')
    views = [received_features(train, banks, t.actions) for t in traces.values()]
    fit_features = {k: np.concatenate([v[k] for v in views]) for k in views[0]}
    targets = np.concatenate([train[1:]] * len(views))
    fitted, fits = {}, {}
    for arm in ('linear', 'nonlinear', 'no_current'):
        fitted[arm], fits[arm] = [], []
        for seed in config['seeds']:
            model, record = fit_residual(fit_features, targets, positions, config, seed=seed, arm=arm)
            fitted[arm].append(model)
            fits[arm].append(dict(record, seed=seed))
    if learned_parent is not None:
        if ({k: t.action_sha256 for k, t in traces.items()} != learned_parent['result']['train_trace_hashes']
                or any([f['seed'] for f in rows] != config['seeds'] for rows in learned_parent['result']['fits'].values())):
            raise ValueError('matched representation training masks or seeds differ')
        np.testing.assert_array_equal(positions, learned_parent['result']['positions_normalized'])
    phases, selected = {}, None
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        schedules = {'coverage_legacy': covariance_schedule(len(x), legacy_fields, count=3, policy='coverage_covariance'),
            'ensemble_coverage': covariance_schedule(len(x), [m for b in banks for m in b], count=3, policy='coverage_covariance')}
        rows = {}
        for schedule, trace in schedules.items():
            features = received_features(x, banks, trace.actions)
            base_loss = (features['base'] - x[1:]) ** 2
            baseline = {n: _summary(base_loss[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)}
            retained = parent['result']['phases'][phase]['arms'][schedule]
            if trace.action_sha256 != retained['action_sha256'] or any(baseline[n] != retained['channels'][n]['variants']['uniform'] for n in names):
                raise ValueError('parent action or uniform decoder replay differs')
            arms, losses = {}, {}
            for arm, networks in fitted.items():
                started = time.perf_counter()
                per_seed = [(residual_predictions(model, features, positions) - x[1:]) ** 2 for model in networks]
                losses[arm] = np.mean(per_seed, axis=0)  # Expected seeded model error, NOT an ensemble prediction.
                arms[arm] = {'seconds': time.perf_counter() - started,
                    'per_seed_channels': [{n: _summary(e[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)} for e in per_seed],
                    'seed_mean_channels': {n: _summary(losses[arm][:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)}}
            if phase == 'selection' and schedule == 'coverage_legacy':
                selected = config.get('primary_arm') or min(('linear', 'nonlinear'), key=lambda a: (float(losses[a].mean()), a))
            contrasts = {a + '_vs_parent': _contrast(base_loss, e, trace.actions, trace.actions, names, config) for a, e in losses.items()}
            contrasts['nonlinear_vs_no_current'] = _contrast(losses['no_current'], losses['nonlinear'], trace.actions, trace.actions, names, config)
            if learned_parent is not None:
                for arm, saved in learned_parent['result']['fits'].items():
                    restored_losses = []
                    for index, fit in enumerate(saved):
                        model = SharedResidual(features['node'].shape[-1], len(names), hidden=config['hidden'],
                            nonlinear=arm != 'linear', no_current=arm == 'no_current')
                        model.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
                        error = (residual_predictions(model.eval(), features, positions) - x[1:]) ** 2
                        old = learned_parent['result']['phases'][phase][schedule]
                        if (old['action_sha256'] != trace.action_sha256 or any(
                                _summary(error[:, :, c], trace.actions, scales[n]) != old['arms'][arm]['per_seed_channels'][index][n]
                                for c, n in enumerate(names))):
                            raise ValueError('uncentered model restoration differs')
                        restored_losses.append(error)
                    contrasts[arm + '_vs_uncentered'] = _contrast(np.mean(restored_losses, axis=0), losses[arm],
                        trace.actions, trace.actions, names, config)
            rows[schedule] = {'baseline': baseline, 'arms': arms, 'contrasts': contrasts, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=len(names), bytes_per_channel=4, overhead=9)}
        phases[phase] = rows
    robust = all(p['coverage_legacy']['contrasts'][selected + '_vs_parent']['pooled']['3']['absolute_95_interval'][0] > 0 for p in phases.values())
    if learned_parent is not None:
        robust = robust and all(p['coverage_legacy']['contrasts'][selected + '_vs_uncentered']['pooled']['3']['absolute_95_interval'][0] > 0
            for p in phases.values())
    return {'status': 'SHARED_RESIDUAL_DECODER_GAIN' if robust else 'SHARED_RESIDUAL_DECODER_GAIN_NOT_ROBUST',
        'phases': phases, 'selected_on_sample00': selected, 'fits': fits, 'parent_reproduced_exactly': True,
        'train_trace_hashes': {k: t.action_sha256 for k, t in traces.items()}, 'train_steps_per_trace': len(train) - 1,
        'history_centering': config.get('history_centering', False),
        'primary_arm_rule': 'predeclared' if config.get('primary_arm') else 'sample00_selection',
        'uncentered_parent_restored_exactly': learned_parent is not None,
        'pilot': {'training_seconds': pilot['seconds'], 'feature_seconds': feature_seconds,
            'inference_seconds': inference_seconds, 'projected_seconds': projection},
        'positions_normalized': positions.tolist(), 'coordinate_scale_m': coordinate_scale,
        'torch_version': torch.__version__, 'device': 'cpu', 'numerical_threads': 1,
        'no_current_boundary': 'only_residual_message_content_removed;all_arms_keep_current_values_in_frozen_baseline',
        'graph_boundary': 'central_receiver_uses_all_K3reports;physical_relative_positions_not_measured_radio',
        'compute_boundary': 'six_frozen_filters_plus_residual_network;no_int8_or_system_efficiency_claim',
        'interval_boundary': 'paired_time_blocks_of_mean_seed_errors;not_seed_population_uncertainty',
        'held_opened': False, 'independent_reproduction': False, 'role_or_shared_local_int8_claim': False}


def residual_alignment(base, prediction, target, mask):
    """Signed task-gain decomposition on unreported cells, without fitting a scale."""
    residual, correction = (target - base)[~mask], (prediction - base)[~mask]
    alignment = (residual * correction).mean(axis=0)
    work = (correction ** 2).mean(axis=0)
    improvement = (residual ** 2 - (residual - correction) ** 2).mean(axis=0)
    np.testing.assert_allclose(improvement, 2 * alignment - work, atol=1e-12, rtol=1e-12)
    return {'target_correction_mean': residual.mean(axis=0).tolist(),
        'predicted_correction_mean': correction.mean(axis=0).tolist(),
        'target_correction_mse': (residual ** 2).mean(axis=0).tolist(),
        'correction_energy': work.tolist(), 'signed_alignment': alignment.tolist(),
        'unreported_mse_improvement': improvement.tolist()}


def audit_shared_residual(fit_native, replication_native, empirical, bridge, learned, config, positions):
    """Restore final weights; distinguish fit/generalization without more optimization."""
    torch.set_num_threads(1)
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, replication_native, empirical, bridge, config)
    banks = [bank[n] for n in names]
    positions = (positions - positions.mean(axis=0)) / learned['result']['coordinate_scale_m']
    np.testing.assert_array_equal(positions, learned['result']['positions_normalized'])
    train = np.stack([(split_and_bin(fit_native[n], config['rows_per_bin'])[0]
        - bridge['result']['fits'][n]['train_mean']) / scales[n] for n in names], axis=-1)
    fields = [models[n]['legacy'] for n in names]
    traces = {'coverage': covariance_schedule(len(train), fields, count=3, policy='coverage_covariance'),
        'rotation': grouped_schedules(len(train), [m.initial_covariance for m in fields], count=3)[0]['rotating']}
    rng = np.random.default_rng(config['mask_seed'])
    actions = np.zeros(train.shape[:2], dtype=bool)
    actions[0] = True
    for row in actions[1:]:
        row[rng.choice(train.shape[1], 3, replace=False)] = True
    traces['random'] = _trace(actions, 'train_random_K3')
    if {k: t.action_sha256 for k, t in traces.items()} != learned['result']['train_trace_hashes']:
        raise ValueError('training masks changed in audit')
    train_views = [received_features(train, banks, t.actions) for t in traces.values()]
    merged = {k: np.concatenate([v[k] for v in train_views]) for k in train_views[0]}
    train_node = merged['node'].reshape(-1, merged['node'].shape[-1])
    low, high = np.quantile(train_node, [.01, .99], axis=0)
    cases = {'train_all_masks': (merged, np.concatenate([train[1:]] * len(traces)), None)}
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        trace = covariance_schedule(len(x), fields, count=3, policy='coverage_covariance')
        cases[phase] = (received_features(x, banks, trace.actions), x[1:], trace.actions)
    output = {}
    for phase, (features, target, full_mask) in cases.items():
        node = features['node'].reshape(-1, train_node.shape[-1])
        rows = {}
        for arm, fits in learned['result']['fits'].items():
            rows[arm] = []
            for fit in fits:
                model = SharedResidual(train_node.shape[-1], len(names), hidden=config['hidden'],
                    nonlinear=arm != 'linear', no_current=arm == 'no_current', center_history=config.get('history_centering', False))
                model.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
                prediction = residual_predictions(model.eval(), features, positions)
                if phase != 'train_all_masks':
                    retained = learned['result']['phases'][phase]['coverage_legacy']['arms'][arm]['per_seed_channels'][len(rows[arm])]
                    if any(_summary((prediction[:, :, c] - target[:, :, c]) ** 2, full_mask, scales[n]) != retained[n]
                            for c, n in enumerate(names)):
                        raise ValueError('restored decoder predictions differ')
                row = residual_alignment(features['base'], prediction, target, features['mask'])
                row['seed'] = fit['seed']
                rows[arm].append(row)
        output[phase] = {'arms': rows, 'node_feature_mean': node.mean(axis=0).tolist(),
            'outside_train_1_99_fraction': ((node < low) | (node > high)).mean(axis=0).tolist()}
    return {'status': 'SHARED_RESIDUAL_RESTORATION_AND_ALIGNMENT_AUDIT_COMPLETE', 'phases': output,
        'feature_order': 'T_diag_VAR_RW;H_diag_VAR_RW;lastdelivered_T_H;log1p_age',
        'train_feature_1_99': [low.tolist(), high.tolist()],
        'restored_eval_exact': True, 'training_masks_exact': True, 'new_optimization_steps': 0,
        'scope': 'posthoc_diagnostic_not_selection_or_confirmation;no_scale_fit;convergence_not_proven',
        'held_opened': False, 'independent_reproduction': False}
