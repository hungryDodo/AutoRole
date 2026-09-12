#!/usr/bin/env python3
"""Evaluate frozen local peer/nopeer weights over complete consumed phases."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_local_student import (
    ROOT, PEER_CONFIG, load_config as load_parent_config, _histories,
    _hold_predictions, _rollout, _losses, _daily, _roster,
)
from run_indoor_spatial_received_covariance import _sha, _inside_output, _exclusive_json
from run_indoor_spatial_finitehop_validation import _paired, _failure_rows

CONFIG = ROOT / 'configs/tasks/indoor_local_student_validation.yaml'


def load_config():
    import yaml
    content = CONFIG.read_bytes()
    config = yaml.safe_load(content)
    expected = {'id': 'indoor_local_student_validation_v1',
        'parent_sha256': 'a009118205cf6f8f634ad3d674422a844dce0c84562b4fdbf0a132e0faf5af6f',
        'phase_source_steps': {'selection': 5911, 'replication': 15563},
        'sourcefree_steps': 105, 'maximum_projection_seconds': 600,
        'day_block_steps': 288, 'block_days': [1, 3],
        'bootstrap_samples': 2000, 'bootstrap_seed': 2026091213}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('frozen local validation design changed')
    parent_config, parent_bytes, base, snapshots = load_parent_config(PEER_CONFIG)
    snapshots.update({CONFIG: content, PEER_CONFIG: parent_bytes})
    return config, parent_config, base, snapshots


def restore_models(parent):
    import torch
    from autorole.data.local_set_decoder import LocalSetDecoder
    models = {}
    config = parent['config']
    for row in config['models']:
        for seed in config['model_seeds']:
            name = row['name'] + '_seed' + str(seed)
            model = LocalSetDecoder(2, 30, mode='direct', prediction_mode='hold_residual', zero_head=True)
            weights = {k: torch.tensor(v, dtype=torch.float32)
                       for k, v in parent['result']['training']['weights'][name].items()}
            if not all(torch.isfinite(v).all() for v in weights.values()):
                raise ValueError('nonfinite saved weights')
            model.load_state_dict(weights, strict=True)
            if model.parameter_count() != 2402:
                raise ValueError('model size changed')
            models[name] = model.eval()
    return models


def assert_prefix(arms, parent_arms, steps=858):
    import numpy as np
    if set(arms) != set(parent_arms):
        raise ValueError('arm set changed')
    for name in arms:
        actual = np.asarray(arms[name]['perstep_squared_errors'])[:steps]
        expected = np.asarray(parent_arms[name]['perstep_squared_errors'])
        if actual.shape != expected.shape or not np.array_equal(actual, expected):
            raise ValueError(f'frozen prefix differs: {name}')


def projected_seconds(probe_seconds, source_steps, probe_steps):
    # Probe contains BOTH rosters, ALL models, both history policies, intervals
    # and JSON serialization, so those multiplicities must not be applied twice.
    if probe_seconds < 0 or probe_steps < 2:
        raise ValueError('invalid cost probe')
    steady = sum(26 * ((n - 1) // 26) for n in source_steps.values())
    return 1.25 * probe_seconds * steady / (probe_steps - 1)


def evaluate(values, trace, mesh, models, parent_config, config):
    import numpy as np
    peer, sensing, delivery = _histories(values, trace, mesh)
    nopeer, no_sensing, no_delivery = _histories(values, trace, mesh, peer_messages=False)
    if not np.array_equal(sensing, no_sensing) or no_delivery.any():
        raise ValueError('nopeer sensing boundary changed')
    hold, known = _hold_predictions(nopeer, len(parent_config['channels']))
    hold_loss, summary = _losses(hold, values, trace.actions)
    losses = {'hold_last_observation': hold_loss}
    arms = {'hold_last_observation': {**summary, 'daily_node_channel_losses': _daily(hold_loss, config['day_block_steps']),
            'peer_delivery_count_all_observers': 0, 'known_count': int(known[1:].sum())}}
    consumed = int(sum(delivery[:, i, np.arange(13) != i].sum() for i in range(13)))
    for row in parent_config['models']:
        histories = peer if row['peer_messages'] else nopeer
        for seed in parent_config['model_seeds']:
            name = row['name'] + '_seed' + str(seed)
            stamp = time.perf_counter()
            loss, summary = _losses(_rollout(models[name], histories, 2), values, trace.actions)
            losses[name] = loss
            arms[name] = {**summary, 'daily_node_channel_losses': _daily(loss, config['day_block_steps']),
                'peer_delivery_count_all_observers': consumed if row['peer_messages'] else 0,
                'evaluation_wall_time_seconds': time.perf_counter() - stamp}
    comparisons = {}
    for seed in parent_config['model_seeds']:
        peer_loss = losses[f'direct_h30_peer_seed{seed}']
        comparisons[str(seed)] = {}
        for label, reference in [('nopeer', losses[f'direct_h30_nopeer_seed{seed}']), ('hold', hold_loss)]:
            comparisons[str(seed)][label] = {
                'paired': _paired(reference, peer_loss, parent_config['channels'], config),
                'per_node_channel_failures': _failure_rows(reference, peer_loss, parent_config['channels'])}
    return {'arms': arms, 'comparisons': comparisons,
            'physical_sensing_count': int(trace.actions.sum()),
            'peer_delivery_opportunity_count_all_observers': consumed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    config, pc, base, snapshots = load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False}))
        return 0
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    started = time.perf_counter()
    output = _inside_output(ROOT / config['output_json'])
    if output.exists():
        raise FileExistsError(output)
    path = ROOT / config['parent_result']
    if _sha(path) != config['parent_sha256']:
        raise ValueError('frozen parent changed')
    parent = json.loads(path.read_text())
    if parent['config'] != pc or parent['provenance']['config_sha256'] != _sha(PEER_CONFIG):
        raise ValueError('parent config binding changed')
    if _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    import torch
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    models = restore_models(parent)
    provenance = {'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
        'config_sha256': _sha(CONFIG), 'parent_sha256': config['parent_sha256'],
        'configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p, b in snapshots.items()},
        'source_boundary_sha256': base['source_boundary_sha256'], 'numpy_version': np.__version__,
        'torch_version': torch.__version__, 'numerical_threads': 1,
        'command': sys.argv if argv is None else [sys.argv[0], *argv]}
    mesh, _ = geometry_connected_radius(np.eye(13))
    values = np.random.default_rng(2026091213).normal(size=(config['sourcefree_steps'], 13, 2))
    stamp = time.perf_counter()
    probe = {}
    for seed in pc['roster_seeds']:
        trace, _ = _trimmed_pair_schedule(len(values), pc['schedule'], roster=_roster(seed))
        probe[str(seed)] = evaluate(values, trace, mesh, models, pc, config)
    json.dumps(probe, indent=2, sort_keys=True, allow_nan=False)
    estimate = projected_seconds(time.perf_counter() - stamp, config['phase_source_steps'], len(values))
    print(json.dumps({'stage': 'sourcefree_cost', 'projected_seconds': estimate}), flush=True)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': estimate,
              'training_executed': False, 'native_evaluation_executed': False, 'held_opened': False, 'rosters': {}}
    if estimate <= config['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        from autorole.data.indoor_spatial_patterns_reporting import bin_field
        fit, rep = (load_development_campaign(n) for n in ('Sample00', 'Sample01'))
        if not all(np.all(np.diff(c.local_timestamp_us) == 10_000_000) for c in (fit, rep)):
            raise ValueError('native cadence changed')
        if not np.array_equal(fit.positions_m, rep.positions_m):
            raise ValueError('phase geometry changed')
        mesh, geometry = geometry_connected_radius(fit.positions_m)
        if geometry != parent['result']['geometry']:
            raise ValueError('parent geometry changed')
        phases = {'selection': np.stack([split_and_bin(getattr(fit, n), 30)[1] for n in pc['channels']], -1),
                  'replication': np.stack([bin_field(getattr(rep, n), 30) for n in pc['channels']], -1)}
        norm = parent['result']['normalization']
        for seed in pc['roster_seeds']:
            result['rosters'][str(seed)] = {}
            for phase, raw in phases.items():
                if len(raw) != config['phase_source_steps'][phase]:
                    raise ValueError('complete phase length changed')
                trace, cut = _trimmed_pair_schedule(len(raw), pc['schedule'], roster=_roster(seed))
                values = (raw[:cut['retained_steps']] - norm['shared_channel_mean']) / norm['shared_channel_scale']
                print(json.dumps({'stage': 'evaluate', 'roster': seed, 'phase': phase, 'steps': len(values)}), flush=True)
                panel = evaluate(values, trace, mesh, models, pc, config)
                assert_prefix(panel['arms'], parent['result']['rosters'][str(seed)][phase]['arms'])
                result['rosters'][str(seed)][phase] = {**panel, 'truncation': cut, 'prefix_exact': True}
        result.update(status='FROZEN_LOCAL_STUDENT_VALIDATION_COMPLETE', native_evaluation_executed=True,
                      geometry=geometry, normalization=norm)
    if any(p.read_bytes() != b for p, b in snapshots.items()):
        raise ValueError('config changed during run')
    _exclusive_json(output, {'schema': config['schema'], 'config': config, 'result': result,
        'provenance': provenance, 'elapsed_seconds': time.perf_counter() - started})
    print(json.dumps({'output': str(output), 'status': result['status']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
