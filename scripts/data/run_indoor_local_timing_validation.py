#!/usr/bin/env python3
"""Complete consumed-phase timing validation; frozen weights and reused static losses."""
import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import time

from run_indoor_local_timing import ROOT, load_config as load_timing, schedules, evaluate_schedule
from run_indoor_local_student_validation import restore_models, projected_seconds
from run_indoor_spatial_finitehop_validation import _paired, _failure_rows
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_local_timing_validation.yaml'
NEW_ARMS = ('periodic_synchronous', 'periodic_staggered')


def load_config():
    import yaml
    content = CONFIG.read_bytes(); cfg = yaml.safe_load(content)
    expected = {'id': 'indoor_local_timing_validation_v1', 'sourcefree_steps': 105,
        'phase_source_steps': {'selection': 5911, 'replication': 15563},
        'maximum_projection_seconds': 600, 'day_block_steps': 288, 'block_days': [1, 3],
        'bootstrap_samples': 2000, 'bootstrap_seed': 2026091213,
        'timing_sha256': '718c693596021d8cfe63e7e90dfdcec44ffb3983a82f2e46af5a357e021d0b25',
        'static_sha256': '971265cb3fd84662deaf30c92d71daf2654aada66c9d6a6d81aa658c3e9e42ae'}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('timing validation design changed')
    tc, pc, base, snapshots = load_timing(); snapshots[CONFIG] = content
    return cfg, tc, pc, base, snapshots


def array_reference(arrays, key, value):
    import numpy as np
    if key in arrays or not key or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in key):
        raise ValueError('duplicate or unsafe array key')
    value = np.asarray(value)
    if value.dtype.kind not in 'bifu' or not np.isfinite(value).all():
        raise ValueError('finite numeric arrays required')
    arrays[key] = value.copy()
    return {'array_key': key, 'shape': list(value.shape), 'dtype': str(value.dtype)}


def pack_arm(arm, arrays, prefix):
    packed = {**arm, 'variants': {}}
    packed['sensing_actions'] = array_reference(arrays, prefix + '_actions', arm['sensing_actions'])
    for name, row in arm['variants'].items():
        packed['variants'][name] = {**row, 'perstep_squared_errors':
            array_reference(arrays, prefix + '_' + name, row['perstep_squared_errors'])}
    return packed


def verify_arrays(path, arrays):
    import numpy as np
    with np.load(path, allow_pickle=False) as saved:
        if len(saved.files) != len(set(saved.files)) or set(saved.files) != set(arrays):
            raise ValueError('array keys changed')
        for key, expected in arrays.items():
            actual = saved[key]
            if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                raise ValueError('array roundtrip differs: ' + key)


def assert_prefix(arm, pilot, steps=858):
    import numpy as np
    if set(arm['variants']) != set(pilot['variants']):
        raise ValueError('prefix variant set changed')
    for name, row in arm['variants'].items():
        if not np.array_equal(np.asarray(row['perstep_squared_errors'])[:steps], pilot['variants'][name]['perstep_squared_errors']):
            raise ValueError('timing prefix changed: ' + name)


def comparisons(arms, static, pc, cfg):
    import numpy as np
    def loss(arm, name):
        return np.asarray(arm['variants'][name]['perstep_squared_errors'])
    sync, stagger = (arms[n] for n in NEW_ARMS)
    rows = {}
    for seed in pc['model_seeds']:
        peer, nopeer = f'direct_h30_peer_seed{seed}', f'direct_h30_nopeer_seed{seed}'
        # Difference of benefits expressed as two nonnegative loss sums.
        # Its relative percentage has no meaningful baseline: remove it explicitly.
        interaction = _paired(loss(stagger, nopeer) + loss(sync, peer),
                              loss(stagger, peer) + loss(sync, nopeer), pc['channels'], cfg)
        for group in [interaction['pooled'], *interaction['channels'].values()]:
            for row in group.values():
                del row['relative_mse_improvement_percent']
        rows[str(seed)] = {'staggering_peer_interaction': interaction}
        for name, reference in [('static_pair', loss(static, peer)), ('synchronous', loss(sync, peer))]:
            candidate = loss(stagger, peer)
            rows[str(seed)]['staggered_vs_' + name] = {
                'paired': _paired(reference, candidate, pc['channels'], cfg),
                'per_node_channel_failures': _failure_rows(reference, candidate, pc['channels'])}
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true'); args = parser.parse_args(argv)
    cfg, tc, pc, base, snapshots = load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False})); return 0
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    output, npz = (_inside_output(ROOT / cfg[k]) for k in ('output_json', 'output_npz'))
    if output.exists() or npz.exists(): raise FileExistsError('output already exists')
    started = time.perf_counter()
    parents = {}
    for name, path, digest in [('timing', cfg['timing_result'], cfg['timing_sha256']),
                              ('static', cfg['static_result'], cfg['static_sha256']),
                              ('weights', tc['parent_result'], tc['parent_sha256'])]:
        if _sha(ROOT / path) != digest: raise ValueError('parent identity changed: ' + name)
        parents[name] = json.loads((ROOT / path).read_text())
    parent, pilot, old = parents['weights'], parents['timing'], parents['static']
    if parent['config'] != pc or pilot['config'] != tc:
        raise ValueError('parent configuration changed')
    if old['config']['parent_sha256'] != tc['parent_sha256'] or old['config']['phase_source_steps'] != cfg['phase_source_steps']:
        raise ValueError('static parent lineage changed')
    if _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    models = restore_models(parent)
    norm, geometry = (parent['result'][k] for k in ('normalization', 'geometry'))
    if any(p['result']['normalization'] != norm or p['result']['geometry'] != geometry for p in (pilot, old)):
        raise ValueError('normalization or geometry differs')
    mesh, _ = geometry_connected_radius(np.eye(13))
    values = np.random.default_rng(cfg['bootstrap_seed']).normal(size=(cfg['sourcefree_steps'], 13, 2))
    stamp = time.perf_counter()
    for seed in pc['roster_seeds']:
        actions = schedules(len(values), seed, pc, tc)
        arms = {n: evaluate_schedule(values, actions[n], mesh, models, tc, retain_arrays=True) for n in NEW_ARMS}
        comparisons(arms, arms[NEW_ARMS[0]], pc, cfg)  # Statistical overhead; no extra static inference.
        arrays = {}; packed = {n: pack_arm(a, arrays, n) for n, a in arms.items()}
        buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays); buffer.seek(0)
        verify_arrays(buffer, arrays); json.dumps(packed, allow_nan=False)
    estimate = projected_seconds(time.perf_counter() - stamp, cfg['phase_source_steps'], len(values))
    print(json.dumps({'stage': 'sourcefree_cost', 'projected_seconds': estimate}), flush=True)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': estimate,
              'training_executed': False, 'held_opened': False, 'rosters': {}}
    arrays = {}
    if estimate <= cfg['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        from autorole.data.indoor_spatial_patterns_reporting import bin_field
        fit, rep = (load_development_campaign(n) for n in ('Sample00', 'Sample01'))
        if not all(np.all(np.diff(c.local_timestamp_us) == 10_000_000) for c in (fit, rep)):
            raise ValueError('cadence changed')
        mesh, actual_geometry = geometry_connected_radius(fit.positions_m)
        if actual_geometry != geometry or not np.array_equal(fit.positions_m, rep.positions_m):
            raise ValueError('native geometry changed')
        phases = {'selection': np.stack([split_and_bin(getattr(fit, n), 30)[1] for n in pc['channels']], -1),
                  'replication': np.stack([bin_field(getattr(rep, n), 30) for n in pc['channels']], -1)}
        for seed in pc['roster_seeds']:
            result['rosters'][str(seed)] = {}
            for phase, raw in phases.items():
                if len(raw) != cfg['phase_source_steps'][phase]: raise ValueError('phase length changed')
                steps = 1 + 26 * ((len(raw) - 1) // 26)
                values = (raw[:steps] - norm['shared_channel_mean']) / norm['shared_channel_scale']
                actions = schedules(steps, seed, pc, tc)
                old_panel = old['result']['rosters'][str(seed)][phase]
                static = {'variants': {('ownhold' if n == 'hold_last_observation' else n): r
                    for n, r in old_panel['arms'].items()}}
                pilot_arms = pilot['result']['rosters'][str(seed)][phase]['arms']
                assert_prefix(static, pilot_arms['static_pair'])
                if not np.array_equal(actions['static_pair'][:859], pilot_arms['static_pair']['sensing_actions']):
                    raise ValueError('static schedule prefix changed')
                if any(np.asarray(r['perstep_squared_errors']).shape != (steps - 1, 13, 2) for r in static['variants'].values()):
                    raise ValueError('static loss shape changed')
                arms = {}
                for name in NEW_ARMS:
                    print(json.dumps({'stage': 'evaluate', 'roster': seed, 'phase': phase, 'arm': name, 'steps': steps}), flush=True)
                    arms[name] = evaluate_schedule(values, actions[name], mesh, models, tc, retain_arrays=True)
                    assert_prefix(arms[name], pilot_arms[name])
                    costs = arms[name]['costs']
                    if (costs['sense_count'] != old_panel['physical_sensing_count']
                            or costs['report_count'] != old_panel['physical_sensing_count']
                            or costs['receive_count'] != old_panel['peer_delivery_opportunity_count_all_observers']):
                        raise ValueError('retained static sensing/report/delivery costs differ')
                for key in ('sense_count', 'report_count', 'receive_count', 'tx_bytes', 'rx_bytes', 'listening_node_slots', 'policy_evaluations'):
                    if arms[NEW_ARMS[0]]['costs'][key] != arms[NEW_ARMS[1]]['costs'][key]:
                        raise ValueError('new schedule costs differ: ' + key)
                panel = {'comparisons': comparisons(arms, static, pc, cfg), 'prefix_exact': True,
                    'retained_steps': steps, 'static_reused': True, 'arms': {}}
                for name, arm in arms.items():
                    panel['arms'][name] = pack_arm(arm, arrays, f'r{seed}_{phase}_{name}')
                result['rosters'][str(seed)][phase] = panel
        result.update(status='LOCAL_TIMING_VALIDATION_COMPLETE', normalization=norm, geometry=geometry)
        npz.parent.mkdir(parents=True, exist_ok=True)
        with npz.open('xb') as stream: np.savez_compressed(stream, **arrays)
        verify_arrays(npz, arrays)
        result['array_artifact'] = {'path': cfg['output_npz'], 'sha256': _sha(npz), 'size_bytes': npz.stat().st_size, 'keys': len(arrays)}
    if any(p.read_bytes() != b for p, b in snapshots.items()): raise ValueError('config changed during run')
    _exclusive_json(output, {'schema': cfg['schema'], 'config': cfg, 'result': result,
        'elapsed_seconds': time.perf_counter() - started, 'provenance': {
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
            'configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p, b in snapshots.items()},
            'source_boundary_sha256': base['source_boundary_sha256'], 'numpy_version': np.__version__,
            'torch_version': torch.__version__, 'numerical_threads': 1, 'command': sys.argv}})
    print(json.dumps({'status': result['status'], 'output': str(output)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
