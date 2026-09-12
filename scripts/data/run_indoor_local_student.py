#!/usr/bin/env python3
"""Opt-in, bounded native local-student pilot with causal h1 receipts."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from run_indoor_spatial_compact_q import load_config as load_base
from run_indoor_spatial_received_covariance import _exclusive_json, _inside_output, _sha

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / 'configs/tasks/indoor_local_student_pilot.yaml'
RESIDUAL_CONFIG = ROOT / 'configs/tasks/indoor_local_student_residual_pilot.yaml'


def load_config(config_path=CONFIG):
    import yaml
    if config_path not in (CONFIG, RESIDUAL_CONFIG):
        raise ValueError('unregistered local student design')
    content = config_path.read_bytes()
    config = yaml.safe_load(content)
    expected = {'schema': 'autorole.indoor_local_student_pilot.v1', 'node_count': 13,
        'schedule': 'pair_balanced_13', 'roster_seeds': [2026090801, 2026090802],
        'model_seeds': [2026091217, 2026091218], 'horizon': 1, 'train_steps': 3459,
        'requested_steps': 865, 'retained_steps': 859, 'sourcefree_steps': 105,
        'updates': 200, 'cost_probe_updates': 2, 'burnin': 16, 'loss_steps': 16,
        'batch_size': 16, 'learning_rate': .001, 'maximum_projection_seconds': 600,
        'parent_result_sha256': 'b5e59d929d9f0ee8efc0d6e31390d53563d4745cbf13e4408404ac1660ca46c7'}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError('local student design changed')
    models = config.get('models')
    expected_models = [{'name': 'direct_h16', 'mode': 'direct', 'hidden_dim': 16},
                  {'name': 'direct_h30', 'mode': 'direct', 'hidden_dim': 30},
                  {'name': 'gru_h16', 'mode': 'gru', 'hidden_dim': 16}]
    if config_path == RESIDUAL_CONFIG:
        expected_models = [dict(name=f'{name}_{prediction}', mode=mode, hidden_dim=width,
                                prediction_mode=prediction, zero_head=True)
                           for name, mode, width in [('direct_h30', 'direct', 30), ('gru_h16', 'gru', 16)]
                           for prediction in ['absolute', 'hold_residual']]
        if config['id'] != 'indoor_local_student_residual_pilot_v1' or config['output_json'] != 'outputs/p1r_indoor/indoor_local_student_residual_pilot_v1.json':
            raise ValueError('residual output identity changed')
    if models != expected_models:
        raise ValueError('local student model roster changed')
    base, inherited = load_base()
    return config, content, base, inherited


def _roster(seed):
    import numpy as np
    return np.random.default_rng(seed).permutation(13)


def _schedule_masks(trace, mesh, *, horizon=1):
    """Return causal sensing/delivery masks; bootstrap deliberately has no peers."""
    import numpy as np
    from autorole.sim.received_reports import report_receive_mask
    actions = np.asarray(trace.actions, dtype=bool)
    scheduled = np.asarray([np.flatnonzero(row) for row in actions[1:]], dtype=int)
    deliveries = np.zeros((len(actions), actions.shape[1], actions.shape[1]), dtype=bool)
    for observer in range(actions.shape[1]):
        visible = report_receive_mask(mesh, scheduled, observer=observer, horizon=horizon)
        for step, origins in enumerate(scheduled):
            deliveries[step + 1, observer, origins] = visible[step]
    sensing = np.broadcast_to(actions[:, None, :], deliveries.shape).copy()
    # Bootstrap senses all native nodes, but is never a peer delivery.  Each
    # observer only exposes its own current value through the separate field.
    sensing[0] = True
    deliveries[0] = False
    return sensing, deliveries


def _histories(values, trace, mesh):
    from autorole.data.local_observer_sequence import observer_snapshots
    sensing, deliveries = _schedule_masks(trace, mesh)
    return [observer_snapshots(values, sensing[:, observer], deliveries[:, observer],
                               observer=observer, max_sources=values.shape[1] - 1)
            for observer in range(values.shape[1])], sensing, deliveries


def _hold_predictions(histories, channels):
    import numpy as np
    output = np.zeros((len(histories[0]), len(histories), channels))
    known = np.zeros((len(histories[0]), len(histories)), dtype=bool)
    for observer, rows in enumerate(histories):
        for step, row in enumerate(rows):
            if row.own_current_known:
                output[step, observer] = row.own_current_value; known[step, observer] = True
            elif row.own_prior_known:
                output[step, observer] = row.own_prior_value; known[step, observer] = True
    return output, known


def _rollout(model, histories, channels):
    import numpy as np
    import torch
    from autorole.data.local_set_decoder import snapshot_batch
    prediction = np.empty((len(histories[0]), len(histories), channels))
    state = None
    for step in range(len(histories[0])):
        batch = snapshot_batch([rows[step] for rows in histories], channels)
        with torch.no_grad():
            row, state = model(batch, state)
        prediction[step] = row.numpy()
    return prediction


def _losses(prediction, values, actions):
    import numpy as np
    if (prediction.shape != values.shape or values.ndim != 3 or len(values) < 2
            or np.asarray(actions).shape != values.shape[:2]
            or not np.isfinite(prediction).all() or not np.isfinite(values).all()):
        raise ValueError('finite aligned [time,node,channel] predictions and labels required')
    loss = (prediction[1:] - values[1:]) ** 2
    unreported = ~np.asarray(actions[1:], dtype=bool)
    return loss, {'full_field_mse': float(loss.mean()),
        'unreported_mse': float(loss[unreported].mean()),
        'per_node_channel_mse': loss.mean(axis=0).tolist(),
        'perstep_squared_errors': loss.tolist(), 'perstep_counts': {'full_field': int(loss.size),
        'unreported': int(unreported.sum() * loss.shape[-1])}}


def _daily(loss, day_steps):
    return [{'start_step': start + 1, 'steps': len(loss[start:start + day_steps]),
             'node_channel_mse': loss[start:start + day_steps].mean(axis=0).tolist(),
             'count': int(loss[start:start + day_steps].size)}
            for start in range(0, len(loss), day_steps)]


def _projected_seconds(train_setup_seconds, train_loop_seconds, evaluate_seconds, preprocess_seconds, config):
    """Scale the measured architecture sum by seeds and all four phase panels."""
    # Window fitting has fixed burn-in/loss length; only the number of updates,
    # not the available phase length, scales its optimizer loop.
    fits = len(config['models']) * len(config['model_seeds'])
    # The measured components are already summed across configured architectures;
    # repeat that architecture sum once for each of the two frozen model seeds.
    train = len(config['model_seeds']) * (train_setup_seconds + train_loop_seconds * (config['updates'] / config['cost_probe_updates']))
    evaluate = evaluate_seconds * len(config['model_seeds']) * 4 * ((config['retained_steps'] - 1) / (config['sourcefree_steps'] - 1))
    preprocess = preprocess_seconds * (len(config['roster_seeds']) * config['train_steps'] / config['sourcefree_steps'] +
        len(config['roster_seeds']) * 2 * config['retained_steps'] / config['sourcefree_steps'])
    return train + evaluate + preprocess, {'fit_equivalents': fits, 'evaluation_panels': fits * 4,
        'train_loop_multiplier_per_architecture_sum': len(config['model_seeds']) * (config['updates'] / config['cost_probe_updates']),
        'evaluation_multiplier': len(config['models']) * len(config['model_seeds']) * 4 * ((config['retained_steps'] - 1) / (config['sourcefree_steps'] - 1)),
        'preprocess_multiplier': len(config['roster_seeds']) * config['train_steps'] / config['sourcefree_steps'] + len(config['roster_seeds']) * 2 * config['retained_steps'] / config['sourcefree_steps']}


def _sourcefree_cost(config):
    """No campaign or frozen result access: a synthetic causal timing gate."""
    import numpy as np
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    from autorole.data.local_sequence_training import fit_local_windows
    steps, channels = config['sourcefree_steps'], len(config['channels'])
    # Equidistant simplex points make an all-to-all h1 graph: an upper bound
    # of K3 current receipts and persistent capacity N-1 for cost only.
    mesh, _ = geometry_connected_radius(np.eye(13))
    trace, _ = _trimmed_pair_schedule(steps, config['schedule'], roster=_roster(config['roster_seeds'][0]))
    values = np.zeros((steps, 13, channels))
    prep_stamp = time.perf_counter(); histories, _, _ = _histories(values, trace, mesh)
    preprocess_seconds = time.perf_counter() - prep_stamp
    combined = histories + histories
    labels = np.concatenate((values, values), axis=1)
    train_setup_seconds = train_loop_seconds = 0.
    fitted = {}
    for row in config['models']:
        stamp = time.perf_counter()
        model, tape = fit_local_windows(combined, labels, mode=row['mode'], hidden_dim=row['hidden_dim'], updates=config['cost_probe_updates'],
            burnin=config['burnin'], loss_steps=config['loss_steps'], batch_size=config['batch_size'], seed=config['model_seeds'][0], learning_rate=config['learning_rate'],
            **{key: row[key] for key in ('prediction_mode', 'zero_head') if key in row})
        train_setup_seconds += max(0., time.perf_counter() - stamp - tape['elapsed_seconds'])
        train_loop_seconds += tape['elapsed_seconds']; fitted[row['name']] = model
    stamp = time.perf_counter()
    for model in fitted.values(): _rollout(model, histories, channels)
    _hold_predictions(histories, channels)
    evaluate_seconds = time.perf_counter() - stamp
    return _projected_seconds(train_setup_seconds, train_loop_seconds, evaluate_seconds, preprocess_seconds, config), {
        'architecture_count': len(config['models']), 'train_setup_seconds_all_architectures': train_setup_seconds,
        'train_loop_seconds_all_architectures_for_probe_updates': train_loop_seconds, 'evaluate_seconds_all_architectures': evaluate_seconds,
        'preprocess_seconds': preprocess_seconds,
        'sourcefree_steps': steps, 'opens_source': False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    parser.add_argument('--config', type=Path, default=CONFIG)
    args = parser.parse_args(argv)
    config_path = args.config.resolve()
    config, content, base, snapshots = load_config(config_path)
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}))
        return 0
    if any(os.environ.get(key) != '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('local student requires single numerical threads')
    output = _inside_output(ROOT / config['output_json'])
    if output.exists(): raise FileExistsError(output)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True)
    started = time.perf_counter()
    sys.path.insert(0, str(ROOT / 'src'))
    (projected, factors), cost = _sourcefree_cost(config)
    print(json.dumps({'stage': 'sourcefree_cost', 'projected_seconds': projected, **factors}), flush=True)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': projected,
              'cost_artifact': {**cost, **factors}, 'native_evaluation_executed': False,
              'held_opened': False, 'rosters': {}}
    if projected > config['maximum_projection_seconds']:
        payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
                   'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
                   'provenance': {'commit': head, 'git_status': status, 'config_sha256': _sha(config_path),
                   'inherited_configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p, b in snapshots.items()}}}
        _exclusive_json(output, payload); print(json.dumps({'output': str(output), 'status': result['status']})); return 0
    if _sha(ROOT / config['parent_result']) != config['parent_result_sha256']:
        raise ValueError('parent raw hash mismatch')
    if _sha(ROOT / config['portable_parent_result']) != config['portable_parent_result_sha256']:
        raise ValueError('portable parent raw hash mismatch')
    if _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    import numpy as np
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_patterns_reporting import bin_field
    from autorole.data.local_sequence_training import fit_local_windows
    fit, replication = (load_development_campaign(name) for name in ('Sample00', 'Sample01'))
    if not all(np.all(np.diff(campaign.local_timestamp_us) == 10_000_000) for campaign in (fit, replication)):
        raise ValueError('native cadence changed')
    if not np.array_equal(fit.positions_m, replication.positions_m): raise ValueError('native geometry changed')
    mesh, geometry = geometry_connected_radius(fit.positions_m)
    train_native = np.stack([split_and_bin(getattr(fit, name), 30)[0] for name in config['channels']], axis=-1)
    if len(train_native) < config['train_steps']: raise ValueError('outer training phase shortened')
    train_native = train_native[:config['train_steps']]
    portable = json.loads((ROOT / config['portable_parent_result']).read_text())
    fits = portable.get('result', {}).get('fits', {})
    mean = np.asarray([fits[name]['mean'] for name in config['channels']], dtype=float)
    scale = np.asarray([fits[name]['scale'] for name in config['channels']], dtype=float)
    if np.any(~np.isfinite(scale)) or np.any(scale <= 1e-12): raise ValueError('portable shared scale degenerate')
    train = (train_native - mean) / scale
    train_histories = []
    for seed in config['roster_seeds']:
        trace, cut = _trimmed_pair_schedule(config['train_steps'], config['schedule'], roster=_roster(seed))
        if cut['retained_steps'] != config['train_steps']: raise ValueError('training must be whole cycles')
        train_histories.extend(_histories(train, trace, mesh)[0])
    labels = np.concatenate((train, train), axis=1)
    models, tapes = {}, {}
    for row in config['models']:
        for seed in config['model_seeds']:
            print(json.dumps({'stage': 'fit', 'model': row['name'], 'seed': seed}), flush=True)
            model, tape = fit_local_windows(train_histories, labels, mode=row['mode'], hidden_dim=row['hidden_dim'],
                updates=config['updates'], burnin=config['burnin'], loss_steps=config['loss_steps'], batch_size=config['batch_size'],
                seed=seed, learning_rate=config['learning_rate'],
                **{key: row[key] for key in ('prediction_mode', 'zero_head') if key in row})
            name = row['name'] + '_seed' + str(seed)
            models[name], tapes[name] = model, tape
    phases = {'selection': np.stack([split_and_bin(getattr(fit, n), 30)[1] for n in config['channels']], axis=-1),
              'replication': np.stack([bin_field(getattr(replication, n), 30) for n in config['channels']], axis=-1)}
    for seed in config['roster_seeds']:
        rows = {}
        for phase, raw in phases.items():
            print(json.dumps({'stage': 'evaluate', 'roster': seed, 'phase': phase}), flush=True)
            values = (raw - mean) / scale
            trace, cut = _trimmed_pair_schedule(config['requested_steps'], config['schedule'], roster=_roster(seed))
            if cut['retained_steps'] != config['retained_steps']: raise ValueError('prefix truncation changed')
            values = values[:config['retained_steps']]
            histories, sensing, delivery = _histories(values, trace, mesh)
            hold, known = _hold_predictions(histories, len(config['channels']))
            hold_loss, hold_summary = _losses(hold, values, trace.actions)
            arms = {'hold_last_observation': {**hold_summary, 'daily_node_channel_losses': _daily(hold_loss, config['day_block_steps']),
                     'unknown_zero_with_known_mask': True, 'known_count': int(known[1:].sum())}}
            for name, model in models.items():
                loss, summary = _losses(_rollout(model, histories, len(config['channels'])), values, trace.actions)
                arms[name] = {**summary, 'daily_node_channel_losses': _daily(loss, config['day_block_steps'])}
            peer_deliveries = sum(delivery[:, observer, np.arange(13) != observer].sum() for observer in range(13))
            rows[phase] = {'truncation': cut, 'arms': arms,
                'input_boundary': 'sample0_own_only_no_peer_bootstrap;learned_local_inputs_not_teacher_inputs',
                'physical_sensing_count': int(trace.actions.sum()), 'bootstrap_physical_sensing_count': 13,
                'peer_delivery_count_all_observers': int(peer_deliveries), 'own_delivery_is_separate_snapshot': True}
        result['rosters'][str(seed)] = rows
    weights = {name: {key: value.detach().cpu().tolist() for key, value in model.state_dict().items()}
               for name, model in models.items()}
    result.update(status='LOCAL_STUDENT_PILOT_DEVELOPMENT_COMPLETE', native_evaluation_executed=True,
                  geometry=geometry, normalization={'shared_channel_mean': mean.tolist(), 'shared_channel_scale': scale.tolist(),
                  'fit_boundary': 'frozen_portable_Sample00_outertrain_only'}, training={'tapes': tapes, 'weights': weights, 'model_parameters': {n: m.parameter_count() for n, m in models.items()},
                  'teacher_used': False, 'labels_not_features': True})
    if config_path.read_bytes() != content or any(path.read_bytes() != byte for path, byte in snapshots.items()): raise RuntimeError('config changed during run')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
        'created_at': datetime.now(timezone.utc).isoformat(), 'provenance': {'commit': head, 'git_status': status,
        'config_sha256': _sha(config_path), 'parent_result_sha256': config['parent_result_sha256'],
        'portable_parent_result_sha256': config['portable_parent_result_sha256'],
        'source_boundary_sha256': base['source_boundary_sha256'],
        'inherited_configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p, b in snapshots.items()},
        'command': sys.argv if argv is None else [sys.argv[0], *argv],
        'numpy_version': np.__version__, 'numerical_threads': 1}, 'elapsed_seconds': time.perf_counter() - started}
    _exclusive_json(output, payload); print(json.dumps({'output': str(output), 'status': result['status']})); return 0


if __name__ == '__main__':
    raise SystemExit(main())
