#!/usr/bin/env python3
"""Opt-in prefix pilot of ideal finite-hop received information."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone

from run_indoor_spatial_compact_q import load_config as load_base
from run_indoor_spatial_received_covariance import ROOT, _load_bound_result, _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_spatial_finitehop_pilot.yaml'


def load_config():
    import yaml
    base, snapshots = load_base()
    content = CONFIG.read_bytes()
    config = yaml.safe_load(content)
    expected = {'base_config': 'configs/tasks/indoor_spatial_compact_q.yaml',
                'horizons': [0, 1, 2, 'global'], 'roster_seeds': [2026090801, 2026090802],
                'requested_steps': 865, 'sourcefree_steps': 105, 'maximum_projection_seconds': 180}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('finitehop pilot design changed')
    snapshots[CONFIG] = content
    return config, base, snapshots


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    config, base, snapshots = load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False}))
        return 0
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('finitehop requires single numerical threads')
    if _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    output = _inside_output(ROOT / config['output_json'])
    if output.exists():
        raise FileExistsError(output)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_pair_observation import _prepare, _trimmed_pair_schedule
    from autorole.data.indoor_spatial_received_temporal_experiment import _evaluate, _fullq_parent
    from autorole.data.indoor_spatial_received_covariance_experiment import _phase_values
    from autorole.data.indoor_spatial_finitehop import replay_finitehop_teacher, geometry_connected_radius
    parents, provenance = {}, {}
    for prefix in ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent',
                   'latent_parent', 'temporal_state_parent', 'compact_parent'):
        parents[prefix], provenance[prefix] = _load_bound_result(base, prefix)
    started = time.perf_counter()
    fit, rep = (load_development_campaign(x) for x in ('Sample00', 'Sample01'))
    for campaign in (fit, rep):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError('native cadence changed')
    np.testing.assert_array_equal(fit.positions_m, rep.positions_m)
    positions = fit.positions_m
    mesh, geometry = geometry_connected_radius(positions)
    fit_native = {name: getattr(fit, name) for name in base['channels']}
    rep_native = {name: getattr(rep, name) for name in base['channels']}
    names, splits, scales, bank, means, shared, common = _prepare(
        fit_native, rep_native, parents['parent'], parents['bridge'], parents['portable_parent'],
        parents['factorial_parent'], parents['received_parent'], parents['latent_parent']['config'], positions)
    _, fits, q = _fullq_parent(parents['temporal_state_parent'], names, len(positions))

    def evaluate(values, old, trace):
        reference, ref_loss = _evaluate(values, old, common, bank, scales, shared, names,
            positions, trace, fits, base, q, selected_arms=('fullbank_mixture', 'ar2_full_q'), return_losses=True)
        reference.pop('contrasts')  # Prefix cannot support the inherited 3-day interval claim.
        actions = np.asarray([np.flatnonzero(row) for row in trace.actions[1:]])
        masked = np.where(trace.actions[:, :, None], values, np.nan)
        results = {}
        for horizon in config['horizons']:
            predictions, work, received = [], {}, {}
            for channel, name in enumerate(names):
                f = fits[name]
                row = replay_finitehop_teacher(masked[:, :, channel], actions, f['coefficients'],
                    q[name], f['initial_covariance'], f['measurement_variance'], mesh=mesh, horizon=horizon)
                predictions.append(row['base'])
                work[name] = row['work']
                received[name] = row['received_counts'].tolist()
            losses = (np.stack(predictions, axis=-1) - values[1:]) ** 2
            if horizon == 'global':
                np.testing.assert_array_equal(losses, ref_loss['ar2_full_q'])
            results[str(horizon)] = {'perstep_squared_errors': losses.tolist(),
                'node_channel_mse': losses.mean(axis=0).tolist(), 'pooled_mse': float(losses.mean()),
                'absolute_gain_vs_bank': float(ref_loss['fullbank_mixture'].mean() - losses.mean()),
                'absolute_gain_vs_global': float(ref_loss['ar2_full_q'].mean() - losses.mean()),
                'received_counts': received, 'work': work}
        return {'horizons': results, 'reference': reference,
                'reference_perstep_squared_errors': {k: v.tolist() for k, v in ref_loss.items()}}

    stamp = time.perf_counter()
    for seed in config['roster_seeds']:
        trace, cut = _trimmed_pair_schedule(config['sourcefree_steps'], 'pair_balanced_13',
            roster=np.random.default_rng(seed).permutation(13))
        zero = np.zeros((cut['retained_steps'], 13, len(names)))
        evaluate(zero, zero, trace)
    _, native_cut = _trimmed_pair_schedule(config['requested_steps'], 'pair_balanced_13')
    projected = (time.perf_counter() - stamp) * 2 * (native_cut['retained_steps'] - 1) / (cut['retained_steps'] - 1)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': projected,
              'native_evaluation_executed': False, 'held_opened': False, 'geometry': geometry,
              'pilot_scope': config['statistics'], 'rosters': {}}
    if projected <= config['maximum_projection_seconds']:
        for seed in config['roster_seeds']:
            phases = {}
            for phase in ('selection', 'replication'):
                values = _phase_values(fit_native, rep_native, names, base, means, shared, phase)
                old = np.stack([splits[n][phase] for n in names], axis=-1)
                if min(len(values), len(old)) < config['requested_steps']:
                    raise ValueError('insufficient frozen prefix')
                trace, cut = _trimmed_pair_schedule(config['requested_steps'], 'pair_balanced_13',
                    roster=np.random.default_rng(seed).permutation(13))
                phases[phase] = evaluate(values[:cut['retained_steps']], old[:cut['retained_steps']], trace)
                phases[phase]['truncation'] = cut
            result['rosters'][str(seed)] = phases
        result.update(status='FINITEHOP_PREFIX_PILOT_COMPLETE', native_evaluation_executed=True)
    if any(p.read_bytes() != b for p, b in snapshots.items()):
        raise RuntimeError('config changed during run')
    payload = {'id': config['id'], 'schema': config['schema'], 'config': config, 'result': result,
        'elapsed_seconds': time.perf_counter() - started, 'created_at': datetime.now(timezone.utc).isoformat(),
        'provenance': {'commit': head, 'git_status': git_status,
            'config': str(CONFIG.relative_to(ROOT)), 'config_sha256': _sha(CONFIG),
            'inherited_configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p,b in snapshots.items() if p != CONFIG},
            'parents': provenance, 'command': sys.argv if argv is None else [sys.argv[0], *argv],
            'numpy_version': np.__version__, 'numerical_threads': 1}}
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'status': result['status'], 'projected_seconds': projected}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
