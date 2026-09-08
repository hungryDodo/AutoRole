"""Frozen component attribution; no evaluation-selected mixture or new fit."""
from __future__ import annotations

import time
import numpy as np

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import FieldModel, bin_field
from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import received_features


def identity_transition(model):
    return LinearFieldModel(model.mean.copy(), np.eye(model.node_count),
        model.initial_covariance.copy(), model.process_covariance.copy(), model.measurement_variance.copy(), True)


def combine_components(predictions, values, actions):
    combined = np.stack(predictions, axis=-1).mean(axis=-1)
    combined[actions[1:]] = values[1:][actions[1:]]
    return combined


def affine_model(model, scale, offset):
    """Exact coordinate change z_new = scale * z_old + offset, not refitting."""
    scale, offset = np.asarray(scale), np.asarray(offset)
    if (scale.shape != model.mean.shape or offset.shape != model.mean.shape
            or np.any(scale <= 0) or not np.isfinite(scale).all() or not np.isfinite(offset).all()):
        raise ValueError('invalid affine field coordinate change')
    mean = model.mean * scale + offset
    p = model.initial_covariance * np.outer(scale, scale)
    q = model.process_covariance * np.outer(scale, scale)
    r = model.measurement_variance * scale ** 2
    if isinstance(model, FieldModel):
        return FieldModel(mean, model.alpha.copy(), p, q, r)
    a = scale[:, None] * model.transition / scale[None, :]
    return LinearFieldModel(mean, a, p, q, r, model.fixed_random_walk)


def run_components(fit_native, rep_native, empirical, bridge, parent, config, positions):
    names = config['channels']
    models, splits, scales, old = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    fits = {n: fit_portable(split_and_bin(fit_native[n], config['rows_per_bin'])[0], positions,
        config['portable_grid']) for n in names}
    if fits != parent['result']['fits']:
        raise ValueError('portable frozen fit replay differs')
    means = np.array([fits[n]['mean'] for n in names])
    shared = np.array([fits[n]['scale'] for n in names])
    legacy = np.stack([scales[n] for n in names], axis=-1)
    banks = {'fullbank': [old[n] for n in names]}
    banks.update({f: [instantiate_bank(fits[n], positions, f) for n in names] for f in ('common', 'matern')})
    arms = {f + '_' + label: [(b[c][i],) for c in range(len(names))]
        for f, b in banks.items() for i, label in enumerate(('diagonal', 'structured', 'rw'))}
    arms.update({f + '_identity_arQ': [(identity_transition(banks[f][c][1]),) for c in range(len(names))]
        for f in ('common', 'matern')})
    converted = [(affine_model(old[n][2], scales[n] / shared[c],
        (np.asarray(bridge['result']['fits'][n]['train_mean']) - means[c]) / shared[c]),)
        for c, n in enumerate(names)]
    fields = [models[n]['legacy'] for n in names]
    pilot = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    start = time.perf_counter()
    for b in [*arms.values(), converted]:
        received_features(np.zeros((128, len(positions), len(names))), b, pilot.actions)
    projection = (time.perf_counter() - start) / 128 * 2 * sum(len(x) for x in splits[names[0]].values())
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('component pilot exceeds cost bound')
    pairs = [('fullbank_mixture', 'fullbank_rw')]
    for f in ('common', 'matern'):
        pairs.extend([(f + '_mixture', f + '_rw'), (f + '_structured', f + '_identity_arQ'),
            (f + '_identity_arQ', f + '_rw'), ('fullbank_rw', f + '_rw'), ('fullbank_mixture', f + '_rw')])
    pairs.append(('common_rw', 'matern_rw'))
    phases, max_affine_error = {}, 0.
    for phase in ('selection', 'replication'):
        physical = np.stack([split_and_bin(fit_native[n], config['rows_per_bin'])[1] if phase == 'selection'
            else bin_field(rep_native[n], config['rows_per_bin']) for n in names], axis=-1)
        common_z = (physical - means) / shared
        old_z = np.stack([splits[n][phase] for n in names], axis=-1)
        rows = {}
        for schedule, sf in {'coverage_legacy': fields,
                'ensemble_coverage': [m for b in banks['fullbank'] for m in b]}.items():
            trace = covariance_schedule(len(physical), sf, count=3, policy='coverage_covariance')
            expected = parent['result']['phases'][phase][schedule]
            if trace.action_sha256 != expected['action_sha256']:
                raise ValueError('component reporting mask differs')
            predictions = {a: received_features(old_z if a.startswith('fullbank_') else common_z,
                b, trace.actions)['base'] for a, b in arms.items()}
            affine = received_features(common_z, converted, trace.actions)['base']
            # Compare centered physical coordinates to avoid unnecessarily large absolute offsets.
            expected_affine = predictions['fullbank_rw'] * legacy + np.stack([
                np.asarray(bridge['result']['fits'][n]['train_mean']) for n in names], axis=-1) - means
            delta = float(np.max(np.abs(affine * shared - expected_affine)))
            max_affine_error = max(max_affine_error, delta)
            if delta > 1e-9:
                raise ValueError('native affine coordinate equivalence failed')
            for f in banks:
                predictions[f + '_mixture'] = combine_components([predictions[f + '_' + label]
                    for label in ('diagonal', 'structured', 'rw')], old_z if f == 'fullbank' else common_z, trace.actions)
            summaries, losses = {}, {}
            for a, prediction in predictions.items():
                is_old = a.startswith('fullbank_')
                error = (prediction - (old_z if is_old else common_z)[1:]) ** 2
                physical_error = error * (legacy if is_old else shared) ** 2
                losses[a] = physical_error / shared ** 2
                summaries[a] = {'channels': {n: _summary(losses[a][:, :, c], trace.actions,
                        np.full(len(positions), shared[c])) for c, n in enumerate(names)},
                    'legacy_metric_channels': {n: _summary(error[:, :, c] if is_old
                        else physical_error[:, :, c] / scales[n] ** 2, trace.actions, scales[n]) for c, n in enumerate(names)},
                    'physical_node_mse': physical_error.mean(axis=0).tolist()}
                if a.endswith('_mixture') and summaries[a] != expected['arms'][a.removesuffix('_mixture')]:
                    raise ValueError('component reconstruction of retained mixture differs')
                if np.any(physical_error[trace.actions[1:]] != 0):
                    raise ValueError('component reporter copies differ')
            contrasts = {candidate + '_vs_' + reference: _contrast(losses[reference], losses[candidate],
                trace.actions, trace.actions, names, config) for reference, candidate in pairs}
            rows[schedule] = {'arms': summaries, 'contrasts': contrasts, 'action_sha256': trace.action_sha256,
                'work': vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9)}
        phases[phase] = rows
    return {'status': 'PORTABLE_COMPONENT_ATTRIBUTION_DEVELOPMENT_COMPLETE', 'phases': phases,
        'projected_seconds': projection, 'maximum_native_affine_physical_error': max_affine_error,
        'parent_replay_exact': True, 'fits_replayed_exact': True, 'held_opened': False,
        'independent_reproduction': False, 'role_or_local_int8_claim': False,
        'transition_boundary': 'structured_AR_vs_identity_arQ_holds_mean_P0_Q_R_fixed;RW_changes_only_Q_from_identity_arQ',
        'covariance_boundary': 'portable_RW_vs_old_RW_changes_P0_Q_R_together;not_yet_Q_only_attribution',
        'scope': 'development_N13;no_eval_selection_or_new_fit;fullbank_structured_is_VAR_not_shared_AR;central_dense_filter_not_local_int8'}
