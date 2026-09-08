"""All P0/Q/R swaps under identity dynamics and unchanged received information."""
from __future__ import annotations

from itertools import product
import time
import numpy as np

from autorole.data.indoor_spatial_crossnode_dynamics import LinearFieldModel
from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
from autorole.data.indoor_spatial_grouped_causal_bridge import _summary, vector_work
from autorole.data.indoor_spatial_local_access import prepare_expert_bank
from autorole.data.indoor_spatial_patterns_reporting import bin_field
from autorole.data.indoor_spatial_portable_bank import fit_portable, instantiate_bank
from autorole.data.indoor_spatial_portable_components import affine_model
from autorole.data.indoor_spatial_refresh_attribution import _contrast
from autorole.data.indoor_spatial_schedule_controls import covariance_schedule
from autorole.data.indoor_spatial_shared_residual import received_features


def covariance_swap(old, portable, bits):
    if (len(bits) != 3 or any(b not in '01' for b in bits) or old.node_count != portable.node_count
            or not old.fixed_random_walk or not portable.fixed_random_walk):
        raise ValueError('invalid fixed-identity covariance swap')
    p, q, r = [getattr((old, portable)[int(bit)], key).copy() for bit, key in zip(bits,
        ('initial_covariance', 'process_covariance', 'measurement_variance'))]
    return LinearFieldModel(np.zeros(old.node_count), np.eye(old.node_count), p, q, r, True)


def covariance_audit(model, scale):
    q = model.process_covariance
    diagonal = np.diag(q)
    corr = q / np.sqrt(np.outer(diagonal, diagonal))
    eigen = np.linalg.eigvalsh(corr)[::-1]
    off = corr[np.triu_indices(len(q), 1)]
    return {'physical_process_variance': (diagonal * scale ** 2).tolist(),
        'variance_max_min_ratio': float(diagonal.max() / diagonal.min()),
        'variance_coefficient_of_variation': float(diagonal.std() / diagonal.mean()),
        'correlation_eigenvalues': eigen.tolist(),
        'correlation_rank90': int(np.searchsorted(np.cumsum(eigen) / eigen.sum(), .9) + 1),
        'offdiagonal_correlation_min_median_max': [float(off.min()), float(np.median(off)), float(off.max())],
        'physical_measurement_variance': (model.measurement_variance * scale ** 2).tolist()}


def run_factorial(fit_native, rep_native, empirical, bridge, portable_parent, component_parent, config, positions):
    names = config['channels']
    models, splits, scales, bank = prepare_expert_bank(fit_native, rep_native, empirical, bridge, config)
    fits = {n: fit_portable(split_and_bin(fit_native[n], config['rows_per_bin'])[0], positions,
        config['portable_grid']) for n in names}
    if fits != portable_parent['result']['fits']:
        raise ValueError('covariance factorial frozen fit differs')
    means, shared = np.array([fits[n]['mean'] for n in names]), np.array([fits[n]['scale'] for n in names])
    legacy = np.stack([scales[n] for n in names], axis=-1)
    old = [affine_model(bank[n][2], scales[n] / shared[c],
        (np.asarray(bridge['result']['fits'][n]['train_mean']) - means[c]) / shared[c]) for c, n in enumerate(names)]
    portable = {f: [instantiate_bank(fits[n], positions, f)[2] for n in names] for f in ('common', 'matern')}
    bits = [''.join(b) for b in product('01', repeat=3)]
    cells = {f + '_' + b: [(covariance_swap(old[c], portable[f][c], b),) for c in range(len(names))]
        for f in portable for b in bits}
    fields = [models[n]['legacy'] for n in names]
    old_bank = [bank[n] for n in names]
    pilot = covariance_schedule(128, fields, count=3, policy='coverage_covariance')
    started = time.perf_counter()
    for b in [*cells.values(), old_bank]:
        received_features(np.zeros((128, len(positions), len(names))), b, pilot.actions)
    projection = (time.perf_counter() - started) / 128 * 2 * sum(len(v) for v in splits[names[0]].values())
    if projection > config['maximum_projection_seconds']:
        raise RuntimeError('covariance factorial pilot exceeds cost')
    phases, replay_max = {}, 0.
    for phase in ('selection', 'replication'):
        physical = np.stack([split_and_bin(fit_native[n], config['rows_per_bin'])[1] if phase == 'selection'
            else bin_field(rep_native[n], config['rows_per_bin']) for n in names], axis=-1)
        z = (physical - means) / shared
        old_z = np.stack([splits[n][phase] for n in names], axis=-1)
        rows = {}
        for schedule, sf in {'coverage_legacy': fields, 'ensemble_coverage': [m for b in old_bank for m in b]}.items():
            trace = covariance_schedule(len(z), sf, count=3, policy='coverage_covariance')
            expected = component_parent['result']['phases'][phase][schedule]
            if trace.action_sha256 != expected['action_sha256']:
                raise ValueError('factorial action replay differs')
            losses = {a: (received_features(z, b, trace.actions)['base'] - z[1:]) ** 2 for a, b in cells.items()}
            old_error = (received_features(old_z, old_bank, trace.actions)['base'] - old_z[1:]) ** 2
            losses['fullbank_mixture'] = old_error * legacy ** 2 / shared ** 2
            summaries = {}
            for a, loss in losses.items():
                channels = {n: _summary(loss[:, :, c], trace.actions, np.full(len(positions), shared[c]))
                    for c, n in enumerate(names)}
                if np.any(loss[trace.actions[1:]] != 0):
                    raise ValueError('factorial reporter copies differ')
                parent_arm = ('fullbank_mixture' if a == 'fullbank_mixture' else 'fullbank_rw' if a.endswith('_000')
                    else a.split('_')[0] + '_rw' if a.endswith('_111') else None)
                if parent_arm:
                    for n in names:
                        for key, value in channels[n].items():
                            reference = expected['arms'][parent_arm]['channels'][n][key]
                            delta = float(np.max(np.abs(np.asarray(value) - np.asarray(reference))))
                            replay_max = max(replay_max, delta)
                            np.testing.assert_allclose(value, reference, rtol=1e-11, atol=1e-12)
                cut = min(config['day_block_steps'], len(loss))
                summaries[a] = {'channels': channels,
                    'first_day': {'steps': cut, 'channel_mse': loss[:cut].mean(axis=(0, 1)).tolist()},
                    'later': {'steps': len(loss) - cut, 'channel_mse': loss[cut:].mean(axis=(0, 1)).tolist() if cut < len(loss) else None}}
            edges = {}
            for f in portable:
                for factor, i in zip(('P0', 'Q', 'R'), range(3)):
                    for b in bits:
                        if b[i] != '0':
                            continue
                        other = b[:i] + '1' + b[i + 1:]
                        ref, candidate = f + '_' + b, f + '_' + other
                        edges[f + '_' + factor + '_' + b + '_to_' + other] = _contrast(losses[ref], losses[candidate],
                            trace.actions, trace.actions, names, config)
            reference_contrasts = {f + '_portable_vs_fullbank': _contrast(losses['fullbank_mixture'], losses[f + '_111'],
                trace.actions, trace.actions, names, config) for f in portable}
            rows[schedule] = {'arms': summaries, 'factor_edges': edges, 'reference_contrasts': reference_contrasts,
                'action_sha256': trace.action_sha256, 'work': vector_work(trace.actions, channels=2, bytes_per_channel=4, overhead=9)}
        phases[phase] = rows
    audits = {f: {n: covariance_audit(b[c], shared[c]) for c, n in enumerate(names)}
        for f, b in {'old': old, **portable}.items()}
    return {'status': 'COVARIANCE_FACTORIAL_DEVELOPMENT_COMPLETE', 'phases': phases, 'train_covariance_audit': audits,
        'projected_seconds': projection, 'parent_summary_max_absolute_error': replay_max,
        'parent_replay_within_declared_tolerance': True, 'held_opened': False,
        'independent_reproduction': False, 'role_or_local_int8_claim': False,
        'factor_definition': 'bits_P0_Q_R;0_old_affine_transformed;1_portable;all_identity;all_edges_reported',
        'interaction_definition': 'each_factor_has_four_conditional_edges;compare_all_not_just_best_cell',
        'scope': 'development_N13_central_dense_decoder;hybrids_are_attribution_not_portable_candidates;no_fit_or_eval_selection'}
