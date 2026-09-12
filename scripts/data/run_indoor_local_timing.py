#!/usr/bin/env python3
"""Frozen decoder timing controls with matched per-node cyclic sample gaps."""
import argparse
from dataclasses import asdict
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_local_student import ROOT, PEER_CONFIG, load_config as load_parent, _roster, _rollout, _losses, _hold_predictions
from run_indoor_local_student_validation import restore_models
from run_indoor_local_control import static_policies, audit_saved_result
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json

CONFIG = ROOT / 'configs/tasks/indoor_local_timing_pilot.yaml'


def load_config():
    import yaml
    content = CONFIG.read_bytes(); cfg = yaml.safe_load(content)
    expected = {'id': 'indoor_local_timing_pilot_v1', 'pilot_steps': 859,
        'sourcefree_steps': 105, 'credit_capacity': 123, 'periodic_offsets': [0, 4, 8, 13, 17, 21],
        'arms': ['static_pair', 'periodic_synchronous', 'periodic_staggered'],
        'maximum_projection_seconds': 600,
        'parent_sha256': 'a009118205cf6f8f634ad3d674422a844dce0c84562b4fdbf0a132e0faf5af6f',
        'diagnostic_sha256': 'a2dae6914a55eaf54ee9eb02086ce4943f23a699ac2c68fff84b8ce777f6e350'}
    if any(cfg.get(k) != v for k, v in expected.items()): raise ValueError('timing design changed')
    pc, pb, base, snapshots = load_parent(PEER_CONFIG)
    snapshots.update({CONFIG: content, PEER_CONFIG: pb})
    return cfg, pc, base, snapshots


def schedules(steps, seed, pc, cfg):
    import numpy as np
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    if steps < 27 or (steps - 1) % 26: raise ValueError('whole 26step blocks required')
    roster = _roster(seed)
    pair, _ = _trimmed_pair_schedule(steps, pc['schedule'], roster=roster)
    sync = np.zeros((steps, 13), bool); staggered = np.zeros_like(sync)
    sync[0] = staggered[0] = True
    offsets = np.asarray(cfg['periodic_offsets'])
    for label, node in enumerate(roster):
        sync[1:, node] = np.isin(np.arange(steps - 1) % 26, offsets)
        staggered[1:, node] = np.isin((np.arange(steps - 1) - 2 * label) % 26, offsets)
    return {'static_pair': pair.actions, 'periodic_synchronous': sync, 'periodic_staggered': staggered}


def evaluate_schedule(values, actions, mesh, models, cfg, *, retain_arrays=False):
    """Evaluate one schedule, allowing full-phase callers to reuse existing baselines."""
    import numpy as np
    from autorole.data.local_control_loop import run_local_control
    from autorole.data.local_observer_sequence import observer_snapshots
    out = run_local_control(values, static_policies(actions), mesh, credit_capacity=cfg['credit_capacity'])
    nopeer = [observer_snapshots(values, actions, np.zeros_like(actions), observer=n,
                                max_sources=12) for n in range(13)]

    def summarize(prediction):
        loss, summary = _losses(prediction, values, actions)
        if retain_arrays:
            summary['perstep_squared_errors'] = loss
        return summary

    hold, _ = _hold_predictions(nopeer, 2)
    variants = {'ownhold': summarize(hold)}
    for name, model in models.items():
        histories = nopeer if '_nopeer_' in name else out.snapshots
        variants[name] = summarize(_rollout(model, histories, 2))
    return {'variants': variants, 'costs': asdict(out.costs),
        'sensing_actions': actions.copy() if retain_arrays else actions.tolist(),
        'peak_reporters': int(actions[1:].sum(1).max())}


def evaluate(values, mesh, models, seed, pc, cfg):
    arms = {arm: evaluate_schedule(values, actions, mesh, models, cfg)
            for arm, actions in schedules(len(values), seed, pc, cfg).items()}
    for arm in cfg['arms'][1:]:
        for key in ('sense_count', 'report_count', 'receive_count', 'tx_bytes', 'rx_bytes', 'listening_node_slots', 'policy_evaluations'):
            if arms[arm]['costs'][key] != arms['static_pair']['costs'][key]:
                raise ValueError('timing cost mismatch: ' + key)
    comparisons = {}
    for seed in pc['model_seeds']:
        peer, nopeer = f'direct_h30_peer_seed{seed}', f'direct_h30_nopeer_seed{seed}'
        means = {arm: {name: row['full_field_mse'] for name, row in a['variants'].items()} for arm, a in arms.items()}
        benefits = {arm: m[nopeer] - m[peer] for arm, m in means.items()}
        comparisons[str(seed)] = {'peer_benefit_by_arm': benefits,
            'staggering_peer_interaction': benefits['periodic_staggered'] - benefits['periodic_synchronous'],
            'staggered_vs_pair_peer_gain_pct': 100 * (means['static_pair'][peer] - means['periodic_staggered'][peer]) / means['static_pair'][peer],
            'staggered_vs_sync_peer_gain_pct': 100 * (means['periodic_synchronous'][peer] - means['periodic_staggered'][peer]) / means['periodic_synchronous'][peer]}
    return {'arms': arms, 'comparisons': comparisons}


def projected_seconds(seconds, cfg):
    return 1.25 * seconds * 2 * cfg['pilot_steps'] / cfg['sourcefree_steps']


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    cfg, pc, base, snapshots = load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False})); return 0
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    started = time.perf_counter(); output = _inside_output(ROOT / cfg['output_json'])
    if output.exists(): raise FileExistsError(output)
    for path_key, hash_key in [('parent_result', 'parent_sha256'), ('diagnostic_parent', 'diagnostic_sha256')]:
        if _sha(ROOT / cfg[path_key]) != cfg[hash_key]: raise ValueError('parent changed')
    parent = json.loads((ROOT / cfg['parent_result']).read_text())
    if parent['config'] != pc or _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('parent config or source boundary changed')
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    models = restore_models(parent)
    mesh, _ = geometry_connected_radius(np.eye(13))
    values = np.random.default_rng(2026091213).normal(size=(cfg['sourcefree_steps'], 13, 2))
    stamp = time.perf_counter()
    probe = [evaluate(values, mesh, models, seed, pc, cfg) for seed in pc['roster_seeds']]
    json.dumps(probe, allow_nan=False)
    estimate = projected_seconds(time.perf_counter() - stamp, cfg)
    print(json.dumps({'stage': 'sourcefree_cost', 'projected_seconds': estimate}), flush=True)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': estimate,
              'rosters': {}, 'training_executed': False, 'held_opened': False}
    if estimate <= cfg['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        from autorole.data.indoor_spatial_patterns_reporting import bin_field
        fit, rep = (load_development_campaign(n) for n in ('Sample00', 'Sample01'))
        if not all(np.all(np.diff(c.local_timestamp_us) == 10_000_000) for c in (fit, rep)):
            raise ValueError('cadence changed')
        if not np.array_equal(fit.positions_m, rep.positions_m): raise ValueError('geometry changed')
        mesh, geometry = geometry_connected_radius(fit.positions_m)
        if geometry != parent['result']['geometry']: raise ValueError('parent geometry changed')
        norm = parent['result']['normalization']
        phases = {'selection': np.stack([split_and_bin(getattr(fit, n), 30)[1] for n in pc['channels']], -1),
                  'replication': np.stack([bin_field(getattr(rep, n), 30) for n in pc['channels']], -1)}
        for seed in pc['roster_seeds']:
            result['rosters'][str(seed)] = {}
            for phase, raw in phases.items():
                values = (raw[:cfg['pilot_steps']] - norm['shared_channel_mean']) / norm['shared_channel_scale']
                print(json.dumps({'stage': 'evaluate', 'roster': seed, 'phase': phase}), flush=True)
                panel = evaluate(values, mesh, models, seed, pc, cfg)
                for name, variant in panel['arms']['static_pair']['variants'].items():
                    oldname = 'hold_last_observation' if name == 'ownhold' else name
                    expected = parent['result']['rosters'][str(seed)][phase]['arms'][oldname]['perstep_squared_errors']
                    if not np.array_equal(variant['perstep_squared_errors'], expected):
                        raise ValueError('retained static baseline differs')
                panel['static_parent_exact'] = True
                result['rosters'][str(seed)][phase] = panel
        result.update(status='LOCAL_TIMING_PILOT_COMPLETE', geometry=geometry, normalization=norm)
        result['timing_audit'] = audit_saved_result(result)
    if any(p.read_bytes() != b for p, b in snapshots.items()): raise ValueError('config changed during run')
    _exclusive_json(output, {'schema': cfg['schema'], 'config': cfg, 'result': result,
        'elapsed_seconds': time.perf_counter() - started, 'provenance': {
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
            'config_sha256': _sha(CONFIG), 'parent_sha256': cfg['parent_sha256'],
            'diagnostic_sha256': cfg['diagnostic_sha256'], 'source_boundary_sha256': base['source_boundary_sha256'],
            'configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p, b in snapshots.items()},
            'numpy_version': np.__version__, 'torch_version': torch.__version__, 'command': sys.argv, 'numerical_threads': 1}})
    print(json.dumps({'status': result['status'], 'output': str(output)}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
