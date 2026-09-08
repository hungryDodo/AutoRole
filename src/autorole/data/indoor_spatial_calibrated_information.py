"""Fixed-model interventions on residual information, not on baseline filters."""
from __future__ import annotations

import time
import numpy as np
import torch

from autorole.data.indoor_spatial_grouped_causal_bridge import _summary
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_residual_regimes import partition_errors
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import SharedResidual, received_features, residual_predictions


def remap_innovations(innovation, mask):
    x, m = np.asarray(innovation), np.asarray(mask)
    if x.ndim != 3 or m.shape != x.shape[:2] or m.dtype != bool or not np.all(m.sum(axis=1) == 3):
        raise ValueError('intervention requires exactly three delivered vectors')
    selected = np.nonzero(m)[1].reshape(len(m), 3)
    rows = np.arange(len(m))[:, None]
    result = np.zeros_like(x)
    result[rows, selected] = x[rows, np.roll(selected, 1, axis=1)]
    return result


def run_information(fit_native, rep_native, empirical, bridge, centered, calibrated, config, positions):
    torch.set_num_threads(1)
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    banks, fields = [bank[n] for n in names], [models[n]['legacy'] for n in names]
    positions = (positions - positions.mean(axis=0)) / centered['result']['coordinate_scale_m']
    np.testing.assert_array_equal(positions, centered['result']['positions_normalized'])
    permutation = np.random.default_rng(config['coordinate_seed']).permutation(len(positions))
    fitted = {}
    for arm in ('nonlinear', 'no_current'):
        fitted[arm] = []
        for fit, gain in zip(centered['result']['fits'][arm], calibrated['result']['calibration_fits'][arm], strict=True):
            if fit['seed'] != gain['seed']:
                raise ValueError('calibration seed differs')
            model = SharedResidual(9, 2, hidden=config['hidden'], no_current=arm == 'no_current', center_history=True)
            model.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
            fitted[arm].append((model.eval(), np.array(gain['worst_excess'])))
    started = time.perf_counter()
    pilot_trace = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    pilot = received_features(np.zeros((128, len(positions), 2)), banks, pilot_trace.actions)
    residual_predictions(fitted['nonlinear'][0][0], pilot, positions)
    projection = (time.perf_counter() - started) / 128 * 2 * sum(len(v) for v in splits[names[0]].values()) * 10
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('information pilot exceeds declared cost')
    phases = {}
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        schedules = {}
        for schedule, schedule_fields in {'coverage_legacy': fields, 'ensemble_coverage': [m for b in banks for m in b]}.items():
            trace = covariance_schedule(len(x), schedule_fields, count=3, policy='coverage_covariance')
            f = received_features(x, banks, trace.actions)
            residual, base_loss = x[1:] - f['base'], (x[1:] - f['base']) ** 2
            old = calibrated['result']['phases'][phase][schedule]
            if trace.action_sha256 != old['action_sha256']:
                raise ValueError('information action replay differs')
            base_summary = {n: _summary(base_loss[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)}
            if base_summary != centered['result']['phases'][phase][schedule]['baseline']:
                raise ValueError('information baseline replay differs')
            variants = {'nonlinear': (f, positions, 'nonlinear'), 'no_current': (f, positions, 'no_current'),
                'wrong_coordinates': (f, positions[permutation], 'nonlinear'),
                'remapped_innovation': (dict(f, innovation=remap_innovations(f['innovation'], f['mask'])), positions, 'nonlinear')}
            losses, arms = {}, {}
            block_labels = np.broadcast_to((np.arange(len(residual)) // (3 * config['day_block_steps']))[:, None],
                (len(residual), len(names)))
            for variant, (features, geometry, arm) in variants.items():
                per_seed = []
                for index, (model, gain) in enumerate(fitted[arm]):
                    pred = residual_predictions(model, features, geometry)
                    error = (residual - (pred - f['base']) * gain) ** 2
                    if variant in ('nonlinear', 'no_current'):
                        expected = old['arms'][arm]['calibrated']['worst_excess']['per_seed_channels'][index]
                        if any(_summary(error[:, :, c], trace.actions, scales[n]) != expected[n] for c, n in enumerate(names)):
                            raise ValueError('calibrated model replay differs')
                    if np.any(error[f['mask']] != 0):
                        raise ValueError('intervention changed reporter copies')
                    per_seed.append(error)
                loss = losses[variant] = np.mean(per_seed, axis=0)
                arms[variant] = {'channels': {n: _summary(loss[:, :, c], trace.actions, scales[n]) for c, n in enumerate(names)},
                    'node_mse': loss.mean(axis=0).tolist(),
                    'blocks': partition_errors(base_loss, loss, block_labels, int(block_labels.max()) + 1)}
            contrasts = {v + '_vs_uniform': _contrast(base_loss, loss, trace.actions, trace.actions, names, config)
                for v, loss in losses.items()}
            for control in ('no_current', 'wrong_coordinates', 'remapped_innovation'):
                contrasts['nonlinear_vs_' + control] = _contrast(losses[control], losses['nonlinear'],
                    trace.actions, trace.actions, names, config)
            schedules[schedule] = {'arms': arms, 'contrasts': contrasts, 'action_sha256': trace.action_sha256,
                'baseline': base_summary}
        phases[phase] = schedules
    return {'status': 'CALIBRATED_INFORMATION_ATTRIBUTION_COMPLETE', 'phases': phases,
        'coordinate_permutation': permutation.tolist(), 'projected_seconds': projection,
        'parent_replay_exact': True, 'no_new_fits': True, 'held_opened': False,
        'independent_reproduction': False, 'role_or_local_int8_claim': False,
        'scope': 'development_residual_branch_only;baseline_keeps_original_geometry_and_current_reports;no_hidden_inputs',
        'remapping': 'one_step_cyclic_derangement_among_sorted_three_current_reporters;two_channels_kept_together'}
