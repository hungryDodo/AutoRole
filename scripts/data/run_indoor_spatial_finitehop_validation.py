#!/usr/bin/env python3
"""Opt-in complete consumed-phase paired finite-hop development validation."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from run_indoor_spatial_finitehop import load_config as load_v2
from run_indoor_spatial_received_covariance import ROOT, _load_bound_result, _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_spatial_finitehop_validation.yaml'
_PHASES = ('selection', 'replication')


def load_config():
    import yaml
    _, base, snapshots = load_v2(True)
    content = CONFIG.read_bytes()
    config = yaml.safe_load(content)
    expected = {
        'base_config': 'configs/tasks/indoor_spatial_compact_q.yaml',
        'parent_config': 'configs/tasks/indoor_spatial_finitehop_pilot_v2.yaml',
        'roster_seeds': [2026090801, 2026090802], 'horizons': [1, 2, 'global'],
        'phase_source_steps': {'selection': 5911, 'replication': 15563},
        'schedule': 'pair_balanced_13', 'sourcefree_steps': 105,
        'maximum_projection_seconds': 1800, 'day_block_steps': 288,
        'block_days': [1, 3], 'bootstrap_samples': 2000, 'bootstrap_seed': 2026091213,
        'no_role_claim': True,
    }
    if any(config.get(key) != value for key, value in expected.items()):
        raise ValueError('finitehop validation design changed')
    snapshots[CONFIG] = content
    return config, base, snapshots


def _paired(reference, candidate, names, config):
    """Use the established dependence-aware paired block routine, never unpaired draws."""
    from autorole.data.indoor_spatial_gaussian_calibration import paired_blocks
    import numpy as np
    if (reference.shape != candidate.shape or reference.ndim != 3 or np.any(reference < 0)
            or np.any(candidate < 0) or not np.isfinite(reference).all() or not np.isfinite(candidate).all()):
        raise ValueError('paired comparison requires aligned non-negative losses')
    def intervals(first, second):
        return {str(days): paired_blocks(first, second, block_steps=config['day_block_steps'] * days,
            samples=config['bootstrap_samples'], seed=config['bootstrap_seed']) for days in config['block_days']}
    return {'pooled': intervals(reference.mean(axis=-1), candidate.mean(axis=-1)),
            'channels': {name: intervals(reference[:, :, channel], candidate[:, :, channel])
                         for channel, name in enumerate(names)}}


def _failure_rows(reference, candidate, names):
    import numpy as np
    return [{'node': node + 1, 'channel': name,
             'reference_mse': float(reference[:, node, channel].mean()),
             'candidate_mse': float(candidate[:, node, channel].mean()),
             'absolute_mse_improvement': float((reference[:, node, channel] - candidate[:, node, channel]).mean()),
             'candidate_worse': bool(candidate[:, node, channel].mean() > reference[:, node, channel].mean())}
            for node in range(reference.shape[1]) for channel, name in enumerate(names)]


def _projected_seconds(elapsed, phase_source_steps, sourcefree_retained_steps):
    """Scale an all-roster pilot once: roster multiplicity cancels in the ratio."""
    if elapsed < 0 or sourcefree_retained_steps < 2:
        raise ValueError('invalid sourcefree timing')
    retained_steady = sum(26 * ((int(steps) - 1) // 26) for steps in phase_source_steps.values())
    if retained_steady <= 0:
        raise ValueError('invalid phase schedule length')
    return elapsed * retained_steady / (sourcefree_retained_steps - 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    config, base, snapshots = load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False}))
        return 0
    if any(os.environ.get(key) != '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('finitehop validation requires single numerical threads')
    if _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    output = _inside_output(ROOT / config['output_json'])
    if output.exists():
        raise FileExistsError(output)
    if _sha(ROOT / config['parent_result']) != config['parent_result_sha256']:
        raise ValueError('finitehop v2 parent hash mismatch')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_pair_observation import _prepare, _trimmed_pair_schedule
    from autorole.data.indoor_spatial_received_temporal_experiment import _daily, _evaluate, _fullq_parent
    from autorole.data.indoor_spatial_received_covariance_experiment import _phase_values, _fullbank_shared_loss
    from autorole.data.indoor_spatial_finitehop import replay_finitehop_teacher, replay_finitehop_bank, geometry_connected_radius
    parents, provenance = {}, {}
    provenance['finitehop_v2_parent'] = {'path': config['parent_result'],
        'sha256': config['parent_result_sha256'], 'config': config['parent_config']}
    for prefix in ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent',
                   'latent_parent', 'temporal_state_parent', 'compact_parent'):
        parents[prefix], provenance[prefix] = _load_bound_result(base, prefix)
    for seed in config['roster_seeds']:
        for phase in _PHASES:
            truncation = parents['compact_parent']['result']['rosters']['seed_' + str(seed)]['phases'][phase]['truncation']
            if truncation['source_steps'] != config['phase_source_steps'][phase]:
                raise ValueError('compact parent consumed phase length changed')
    started = time.perf_counter()
    fit, rep = (load_development_campaign(name) for name in ('Sample00', 'Sample01'))
    if not all(np.all(np.diff(campaign.local_timestamp_us) == 10_000_000) for campaign in (fit, rep)):
        raise ValueError('native cadence changed')
    if not np.array_equal(fit.positions_m, rep.positions_m):
        raise ValueError('native geometry changed')
    names, splits, scales, bank, means, shared, common = _prepare(
        {name: getattr(fit, name) for name in base['channels']}, {name: getattr(rep, name) for name in base['channels']},
        parents['parent'], parents['bridge'], parents['portable_parent'], parents['factorial_parent'],
        parents['received_parent'], parents['latent_parent']['config'], fit.positions_m)
    _, fits, q = _fullq_parent(parents['temporal_state_parent'], names, len(fit.positions_m))
    mesh, geometry = geometry_connected_radius(fit.positions_m)
    v2_result = json.loads((ROOT / config['parent_result']).read_text())['result']
    v2_geometry = v2_result['geometry']
    if geometry != v2_geometry:
        raise ValueError('v2 native-coordinate geometry changed')

    def evaluate(values, old, trace, expected_prefix=None):
        reference, ref_losses = _evaluate(values, old, common, bank, scales, shared, names, fit.positions_m,
            trace, fits, base, q, selected_arms=('fullbank_mixture', 'ar2_full_q'), return_losses=True)
        reference.pop('contrasts')
        actions, masked = np.asarray([np.flatnonzero(row) for row in trace.actions[1:]]), np.where(trace.actions[:, :, None], values, np.nan)
        arms, losses = {}, {}
        for horizon in config['horizons']:
            teachers = [replay_finitehop_teacher(masked[:, :, channel], actions, fits[name]['coefficients'],
                q[name], fits[name]['initial_covariance'], fits[name]['measurement_variance'], mesh=mesh, horizon=horizon)
                for channel, name in enumerate(names)]
            fullq = np.stack([row['base'] for row in teachers], axis=-1)
            losses['local_fullQ_' + str(horizon)] = (fullq - values[1:]) ** 2
            local_bank = replay_finitehop_bank(old, actions, [bank[name] for name in names], mesh=mesh, horizon=horizon)
            for row in teachers:
                np.testing.assert_array_equal(row['received_counts'], local_bank['received_counts'])
            losses['samecut_local_bank_' + str(horizon)] = _fullbank_shared_loss(local_bank['base'], old,
                np.stack([scales[name] for name in names], axis=-1), shared)
            if horizon == 'global':
                np.testing.assert_array_equal(losses['local_fullQ_global'], ref_losses['ar2_full_q'])
                np.testing.assert_array_equal(losses['samecut_local_bank_global'], ref_losses['fullbank_mixture'])
            if expected_prefix is not None:
                np.testing.assert_array_equal(losses['local_fullQ_' + str(horizon)][:858],
                    np.asarray(expected_prefix['horizons'][str(horizon)]['perstep_squared_errors']))
                np.testing.assert_array_equal(losses['samecut_local_bank_' + str(horizon)][:858],
                    np.asarray(expected_prefix['controls']['local_bank_' + str(horizon)]['perstep_squared_errors']))
            arms[str(horizon)] = {'local_fullQ': {'pooled_mse': float(losses['local_fullQ_' + str(horizon)].mean()),
                    'work': {name: row['work'] for name, row in zip(names, teachers)},
                    'received_counts': {name: row['received_counts'].tolist() for name, row in zip(names, teachers)}},
                'samecut_local_bank': {'pooled_mse': float(losses['samecut_local_bank_' + str(horizon)].mean()),
                    'work': local_bank['work'], 'received_counts': local_bank['received_counts'].tolist()}}
        comparisons = {str(h): {'paired': _paired(losses['samecut_local_bank_' + str(h)], losses['local_fullQ_' + str(h)], names, config),
            'per_node_channel_failures': _failure_rows(losses['samecut_local_bank_' + str(h)], losses['local_fullQ_' + str(h)], names)}
            for h in (1, 2)}
        return {'arms': arms, 'comparisons': comparisons, 'daily_losses': {key: _daily(value, config['day_block_steps']) for key, value in losses.items()},
                'reference': reference, 'reference_perstep_squared_errors': {key: value.tolist() for key, value in ref_losses.items()}}

    stamp = time.perf_counter()
    for seed in config['roster_seeds']:
        trace, cut = _trimmed_pair_schedule(config['sourcefree_steps'], config['schedule'], roster=np.random.default_rng(seed).permutation(13))
        zero = np.zeros((cut['retained_steps'], 13, len(names)))
        evaluate(zero, zero, trace)
    projected = _projected_seconds(time.perf_counter() - stamp, config['phase_source_steps'], cut['retained_steps'])
    print(json.dumps({'stage': 'sourcefree_cost', 'projected_seconds': projected,
                      'maximum_seconds': config['maximum_projection_seconds']}), flush=True)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': projected, 'native_evaluation_executed': False,
              'held_opened': False, 'geometry': geometry, 'cost_artifact': {'sourcefree_steps': config['sourcefree_steps'], 'all_arms_two_rosters_timed': True}, 'rosters': {}}
    if projected <= config['maximum_projection_seconds']:
        fit_native, rep_native = ({name: getattr(fit, name) for name in names}, {name: getattr(rep, name) for name in names})
        for seed in config['roster_seeds']:
            phases = {}
            for phase in _PHASES:
                print(json.dumps({'stage': 'native_phase', 'roster': seed, 'phase': phase}), flush=True)
                values = _phase_values(fit_native, rep_native, names, base, means, shared, phase)
                old = np.stack([splits[name][phase] for name in names], axis=-1)
                if len(values) != config['phase_source_steps'][phase] or len(old) != len(values):
                    raise ValueError('consumed phase length changed')
                trace, truncation = _trimmed_pair_schedule(len(values), config['schedule'], roster=np.random.default_rng(seed).permutation(13))
                phases[phase] = evaluate(values[:truncation['retained_steps']], old[:truncation['retained_steps']], trace,
                    v2_result['rosters'][str(seed)][phase])
                phases[phase]['truncation'] = truncation
            result['rosters'][str(seed)] = phases
        result.update(status='FINITEHOP_VALIDATION_DEVELOPMENT_COMPLETE', native_evaluation_executed=True,
                      exploratory_intervals=True, independent_reproduction=False)
    if any(path.read_bytes() != content for path, content in snapshots.items()):
        raise RuntimeError('config changed during run')
    payload = {'id': config['id'], 'schema': config['schema'], 'config': config, 'result': result,
        'elapsed_seconds': time.perf_counter() - started, 'created_at': datetime.now(timezone.utc).isoformat(),
        'provenance': {'commit': head, 'git_status': status, 'config': str(CONFIG.relative_to(ROOT)), 'config_sha256': _sha(CONFIG),
            'inherited_configs': {str(path.relative_to(ROOT)): hashlib.sha256(content).hexdigest() for path, content in snapshots.items() if path != CONFIG},
            'parents': provenance, 'command': sys.argv if argv is None else [sys.argv[0], *argv], 'numpy_version': np.__version__, 'numerical_threads': 1}}
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'status': result['status'], 'projected_seconds': projected}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
