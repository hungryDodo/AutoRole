"""Exhaustive evaluator-only regime attribution of saved centered decoders."""
from __future__ import annotations

import time
import numpy as np
import torch

from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import SharedResidual, received_features, residual_predictions


def change_cutoffs(train):
    change = np.sqrt(np.mean(np.diff(train, axis=0) ** 2, axis=1))
    return np.quantile(change, [.5, .9, .99], axis=0)


def change_labels(values, cutoffs):
    change = np.sqrt(np.mean(np.diff(values, axis=0) ** 2, axis=1))
    return (change[:, None, :] > cutoffs[None]).sum(axis=1)


def partition_errors(base_loss, model_loss, labels, count):
    if (base_loss.shape != model_loss.shape or base_loss.ndim != 3 or labels.shape != (len(base_loss), base_loss.shape[-1])
            or np.any(labels < 0) or np.any(labels >= count)):
        raise ValueError('invalid exhaustive partition')
    rows = []
    for group in range(count):
        included = labels == group
        n = included.sum(axis=0) * base_loss.shape[1]
        base = (base_loss * included[:, None, :]).sum(axis=(0, 1))
        model = (model_loss * included[:, None, :]).sum(axis=(0, 1))
        rows.append({'group': group, 'cell_count': n.tolist(), 'base_sse': base.tolist(), 'model_sse': model.tolist(),
            'absolute_mse_improvement': [float((a - b) / size) if size else None for a, b, size in zip(base, model, n)],
            'relative_improvement_percent': [float(100 * (a - b) / a) if a else None for a, b in zip(base, model)]})
    for key, loss in (('base_sse', base_loss), ('model_sse', model_loss)):
        np.testing.assert_allclose(np.sum([r[key] for r in rows], axis=0), loss.sum(axis=(0, 1)), atol=1e-9, rtol=1e-12)
    return rows


def run_residual_regimes(fit_native, rep_native, empirical, bridge, parent, config, positions, geometry_reference=None):
    torch.set_num_threads(1)
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    banks, fields = [bank[n] for n in names], [models[n]['legacy'] for n in names]
    positions = (positions - positions.mean(axis=0)) / parent['result']['coordinate_scale_m']
    np.testing.assert_array_equal(positions, parent['result']['positions_normalized'])
    train = np.stack([(split_and_bin(fit_native[n], config['rows_per_bin'])[0]
        - bridge['result']['fits'][n]['train_mean']) / scales[n] for n in names], axis=-1)
    cutoffs = change_cutoffs(train)
    started = time.perf_counter()
    pilot_trace = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    pilot = received_features(np.zeros((128, train.shape[1], 2)), banks, pilot_trace.actions)
    sample_model = SharedResidual(9, 2, hidden=config['hidden'], center_history=True, geometry_free=config.get('geometry_free', False))
    residual_predictions(sample_model, pilot, positions)
    projection = (time.perf_counter() - started) / 128 * 2 * sum(len(v) for v in splits[names[0]].values()) * 8
    if config.get('calibration_control'):
        projection *= 1.5  # Extra three train histories and four restored model passes.
    if geometry_reference is not None:
        projection *= 1.2  # Additional restored geometry-enabled reference passes.
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('regime audit pilot exceeds declared cost')
    calibration_fits = None
    if config.get('calibration_control'):
        from autorole.data.indoor_spatial_residual_calibration import fit_calibrations, evaluate_calibrations
        # All scalar fitting ends before either evaluation phase is visited.
        calibration_fits = fit_calibrations(train, banks, fields, parent, config, positions)
    phases = {}
    for phase in ('selection', 'replication'):
        x = np.stack([splits[n][phase] for n in names], axis=-1)
        strata = change_labels(x, cutoffs)
        rows = {}
        for schedule, schedule_fields in {'coverage_legacy': fields, 'ensemble_coverage': [m for b in banks for m in b]}.items():
            trace = covariance_schedule(len(x), schedule_fields, count=3, policy='coverage_covariance')
            f = received_features(x, banks, trace.actions)
            base_loss, residual = (f['base'] - x[1:]) ** 2, x[1:] - f['base']
            old = parent['result']['phases'][phase][schedule]
            if trace.action_sha256 != old['action_sha256'] or any(
                    _summary(base_loss[:, :, c], trace.actions, scales[n]) != old['baseline'][n] for c, n in enumerate(names)):
                raise ValueError('regime baseline replay differs')
            block_steps = config['day_block_steps'] * 3
            blocks = np.broadcast_to((np.arange(len(strata)) // block_steps)[:, None], strata.shape)
            arms, calibrated_losses = {}, {}
            for arm, fits in parent['result']['fits'].items():
                seed_losses, alignments, energies, corrections = [], [], [], []
                for index, fit in enumerate(fits):
                    model = SharedResidual(9, 2, hidden=config['hidden'], nonlinear=arm != 'linear',
                        no_current=arm == 'no_current', center_history=True, geometry_free=config.get('geometry_free', False))
                    model.load_state_dict({k: torch.tensor(v) for k, v in fit['weights'].items()})
                    pred = residual_predictions(model.eval(), f, positions)
                    error = (pred - x[1:]) ** 2
                    if any(_summary(error[:, :, c], trace.actions, scales[n]) != old['arms'][arm]['per_seed_channels'][index][n]
                           for c, n in enumerate(names)):
                        raise ValueError('regime model replay differs')
                    correction = pred - f['base']
                    seed_losses.append(error)
                    alignments.append(residual * correction)
                    energies.append(correction ** 2)
                    corrections.append(correction)
                loss, alignment, energy = map(lambda values: np.mean(values, axis=0), (seed_losses, alignments, energies))
                np.testing.assert_allclose(base_loss - loss, 2 * alignment - energy, atol=1e-12, rtol=1e-12)
                strata_rows = partition_errors(base_loss, loss, strata, 4)
                for record in strata_rows:
                    included = (strata == record['group'])[:, None, :]
                    record['alignment_sum'] = (alignment * included).sum(axis=(0, 1)).tolist()
                    record['correction_energy_sum'] = (energy * included).sum(axis=(0, 1)).tolist()
                    record['unreported_cell_count'] = (included & ~f['mask'][..., None]).sum(axis=(0, 1)).tolist()
                block_rows = partition_errors(base_loss, loss, blocks, int(blocks.max()) + 1)
                for record in block_rows:
                    a, b = record['group'] * block_steps, min((record['group'] + 1) * block_steps, len(strata))
                    record['first_steady_step'], record['last_steady_step'] = a + 1, b
                    record['alignment_sum'] = alignment[a:b].sum(axis=(0, 1)).tolist()
                    record['correction_energy_sum'] = energy[a:b].sum(axis=(0, 1)).tolist()
                arms[arm] = {'strata': strata_rows, 'blocks': block_rows,
                    'node_base_mse': base_loss.mean(axis=0).tolist(), 'node_model_mse': loss.mean(axis=0).tolist(),
                    'node_alignment': alignment.mean(axis=0).tolist(), 'node_correction_energy': energy.mean(axis=0).tolist(),
                    'all_base_sse': base_loss.sum(axis=(0, 1)).tolist(), 'all_model_sse': loss.sum(axis=(0, 1)).tolist()}
                if calibration_fits is not None and arm in calibration_fits:
                    arms[arm]['calibrated'] = evaluate_calibrations(base_loss, residual, corrections, loss,
                        calibration_fits[arm], trace, scales, config)
                    if geometry_reference is not None:
                        from autorole.data.indoor_spatial_geometry_free import geometry_contrasts
                        arms[arm]['geometry_contrasts'] = geometry_contrasts(f, x[1:], positions, trace,
                            arm, corrections, loss, calibration_fits[arm], geometry_reference, phase, schedule, scales, config)
                        calibrated_losses[arm] = np.mean([(residual - c * np.array(g['worst_excess'])) ** 2
                            for c, g in zip(corrections, calibration_fits[arm], strict=True)], axis=0)
            rows[schedule] = {'arms': arms, 'action_sha256': trace.action_sha256, 'steady_steps': len(strata),
                'node_unreported_steps': (~f['mask']).sum(axis=0).tolist()}
            if geometry_reference is not None:
                from autorole.data.indoor_spatial_refresh_attribution import _contrast
                rows[schedule]['calibrated_content_contrast'] = _contrast(calibrated_losses['no_current'],
                    calibrated_losses['nonlinear'], trace.actions, trace.actions, names, config)
        phases[phase] = rows
    output = {'status': 'JOINT_RESIDUAL_REGIME_ATTRIBUTION_COMPLETE', 'phases': phases,
        'train_change_cutoffs_q50_q90_q99': cutoffs.tolist(), 'channel_order': names,
        'projected_seconds': projection, 'parent_replay_exact': True, 'all_partitions_additive': True,
        'no_exclusions': True, 'new_residual_fits': 0, 'held_opened': False,
        'scope': 'posthoc_evaluator_only_change_strata;hidden_outcomes_are_not_policy_features;no_new_model_selection',
        'independent_reproduction': False, 'role_or_local_int8_claim': False}
    if calibration_fits is not None:
        output.update(status='TRAIN_ONLY_RESIDUAL_CALIBRATION_COMPLETE', calibration_fits=calibration_fits,
            training_masks_exact=True, calibration_before_evaluation=True,
            scope='development_train_only_scalar_controls;no_network_refit_or_online_hidden_outcome_feedback')
    return output
