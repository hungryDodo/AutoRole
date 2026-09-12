#!/usr/bin/env python3
"""Bounded direct local sensing control under exact matched block quotas."""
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
from run_indoor_spatial_received_covariance import _sha, _exclusive_json, _inside_output

CONFIG = ROOT / 'configs/tasks/indoor_local_control_pilot.yaml'


def load_config():
    import yaml
    content = CONFIG.read_bytes()
    cfg = yaml.safe_load(content)
    expected = {'id': 'indoor_local_control_pilot_v1', 'train_steps': 3459,
        'inner_fit_steps': 2601, 'pilot_steps': 859, 'sourcefree_steps': 105,
        'sourcefree_fit_steps': 53, 'ridge_alpha': .001, 'age_threshold': 4.,
        'calibration_quantile': 20/26, 'credit_capacity': 123, 'credit_period': 13,
        'credit_refill': 3, 'block_steps': 26, 'quota': 6,
        'arms': ['static_pair', 'quota_age', 'quota_risk'], 'maximum_projection_seconds': 600,
        'parent_sha256': 'a009118205cf6f8f634ad3d674422a844dce0c84562b4fdbf0a132e0faf5af6f'}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('local control design changed')
    pc, pb, base, snapshots = load_parent(PEER_CONFIG)
    snapshots.update({CONFIG: content, PEER_CONFIG: pb})
    return cfg, pc, base, snapshots


def static_policies(actions, collector=None):
    from autorole.data.local_control_loop import LocalAction
    from autorole.data.local_risk import risk_features
    def make(node):
        def policy(view, sense_ok, report_ok):
            if collector is not None:
                collector[view.step, node] = risk_features(view)
            selected = bool(actions[view.step, node])
            return LocalAction(selected, selected, view.step > 0)
        return policy
    return [make(n) for n in range(actions.shape[1])]


def train_risk(values, mesh, pc, cfg, fit_steps):
    import numpy as np
    from autorole.data.local_control_loop import run_local_control
    from autorole.data.local_risk import fit_risk
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    if not 1 < fit_steps < len(values) or (len(values) - 1) % 26:
        raise ValueError('risk fit/calibration needs nonempty time segments and whole blocks')
    xs, ys = [], []
    for seed in pc['roster_seeds']:
        trace, _ = _trimmed_pair_schedule(len(values), pc['schedule'], roster=_roster(seed))
        features = np.zeros((*values.shape[:2], 5 + 3 * values.shape[-1]))
        result = run_local_control(values, static_policies(trace.actions, features), mesh,
                                   credit_capacity=cfg['credit_capacity'])
        # Labels are collected outside the policy, after its pre-sensing features.
        own_prior = np.asarray([[s.own_prior_value for s in rows] for rows in result.snapshots]).transpose(1, 0, 2)
        xs.append(features)
        ys.append(np.mean((values - own_prior) ** 2, axis=-1))
    fit_x = np.concatenate([x[1:fit_steps].reshape(-1, x.shape[-1]) for x in xs])
    fit_y = np.concatenate([y[1:fit_steps].ravel() for y in ys])
    cal_x = np.concatenate([x[fit_steps:].reshape(-1, x.shape[-1]) for x in xs])
    cal_y = np.concatenate([y[fit_steps:].ravel() for y in ys])
    model = fit_risk(fit_x, fit_y, alpha=cfg['ridge_alpha'])
    predicted = model.predict(cal_x)
    threshold = float(np.quantile(predicted, cfg['calibration_quantile']))
    return model, threshold, {'model': model.to_dict(), 'threshold': threshold,
        'fit_rows': len(fit_y), 'calibration_rows': len(cal_y), 'fit_steps': fit_steps,
        'fit_target_mean': float(fit_y.mean()), 'calibration_target_mean': float(cal_y.mean()),
        'calibration_predictions': predicted.tolist(), 'calibration_targets': cal_y.tolist(),
        'calibration_risk_mse': float(np.mean((predicted - cal_y)**2)),
        'calibration_constant_risk_mse': float(np.mean((fit_y.mean() - cal_y)**2))}


def evaluate(values, mesh, models, risk, threshold, seed, pc, cfg):
    import numpy as np
    from autorole.data.local_control_loop import run_local_control, QuotaSensingPolicy
    from autorole.data.local_risk import risk_features
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    trace, _ = _trimmed_pair_schedule(len(values), pc['schedule'], roster=_roster(seed))
    arms, costs, losses = {}, {}, {}
    for arm in cfg['arms']:
        if arm == 'static_pair':
            policies = static_policies(trace.actions)
        else:
            score = (lambda view: float(view.own_age)) if arm == 'quota_age' else (
                lambda view: float(risk.predict(risk_features(view))))
            cutoff = cfg['age_threshold'] if arm == 'quota_age' else threshold
            policies = [QuotaSensingPolicy(score, threshold=cutoff) for _ in range(values.shape[1])]
        stamp = time.perf_counter()
        result = run_local_control(values, policies, mesh, credit_capacity=cfg['credit_capacity'])
        control_time = time.perf_counter() - stamp
        if not np.all(result.sense[1:].reshape(-1, 26, values.shape[1]).sum(1) == 6):
            raise ValueError('quota differs')
        costs[arm] = asdict(result.costs)
        variants, arm_losses = {}, {}
        hold, _ = _hold_predictions(result.snapshots, values.shape[-1])
        for name, prediction in [('ownhold', hold)] + [
                (name, _rollout(model, result.snapshots, values.shape[-1])) for name, model in models.items()]:
            loss, summary = _losses(prediction, values, result.sense)
            variants[name], arm_losses[name] = summary, loss
        arms[arm] = {'variants': variants, 'costs': costs[arm], 'control_seconds': control_time,
            'score_calls': sum(getattr(p, 'score_calls', 0) for p in policies),
            'sensing_actions': result.sense.tolist(), 'receipt_counts_perstep': result.receipt_edges.sum((1, 2)).tolist(),
            'peak_reporters': int(result.report.sum(1)[1:].max()),
            'pernode_sensing': result.sense.sum(0).tolist()}
        losses[arm] = arm_losses
    for arm in cfg['arms'][1:]:
        for metric in ('sense_count', 'report_count', 'receive_count', 'tx_bytes', 'rx_bytes', 'listening_node_slots', 'policy_evaluations'):
            if costs[arm][metric] != costs['static_pair'][metric]:
                raise ValueError(f'nonmatched {metric}: {arm}')
    comparisons = {}
    for baseline in ('static_pair', 'quota_age'):
        comparisons[baseline] = {}
        for name in models:
            ref, cand = losses[baseline][name], losses['quota_risk'][name]
            comparisons[baseline][name] = {'absolute_gain': float(ref.mean() - cand.mean()),
                'relative_gain_pct': float(100 * (ref.mean() - cand.mean()) / ref.mean()),
                'channel_absolute_gains': (ref.mean((0, 1)) - cand.mean((0, 1))).tolist(),
                'node_channel_absolute_gains': (ref.mean(0) - cand.mean(0)).tolist()}
    return {'arms': arms, 'comparisons': comparisons}


def projected_seconds(fit_seconds, evaluation_seconds, cfg):
    return 1.25 * (fit_seconds * cfg['train_steps'] / cfg['sourcefree_steps']
        + evaluation_seconds * 2 * cfg['pilot_steps'] / cfg['sourcefree_steps'])


def audit_saved_result(result):
    """Post-hoc action/metric arithmetic only; no native source or new inference.

    Messages to already sensing receivers are redundant for *current* reconstruction
    with exact own-copy, not necessarily worthless for future recurrent controllers.
    """
    import numpy as np
    rows = []
    for roster, phases in result['rosters'].items():
        for phase, panel in phases.items():
            for arm, data in panel['arms'].items():
                actions = np.asarray(data['sensing_actions'], dtype=bool)
                a = actions[1:]
                to_unsensed = to_sensed = 0
                for u, v in result['geometry']['undirected_edges']:
                    to_unsensed += int((a[:, u] & ~a[:, v]).sum() + (a[:, v] & ~a[:, u]).sum())
                    to_sensed += 2 * int((a[:, u] & a[:, v]).sum())
                if to_unsensed + to_sensed != data['costs']['receive_count']:
                    raise ValueError('saved receive accounting differs')
                for variant in data['variants'].values():
                    loss = np.asarray(variant['perstep_squared_errors'])
                    if not np.isclose(loss.mean(), variant['full_field_mse'], rtol=0, atol=1e-14):
                        raise ValueError('saved fullfield mean differs')
                    if not np.isclose(loss[~a].mean(), variant['unreported_mse'], rtol=0, atol=1e-14):
                        raise ValueError('saved unreported mean differs')
                ages, held_ages = np.zeros(a.shape[1], int), []
                for sensed in a:
                    ages += 1
                    held_ages.extend(ages[~sensed].tolist())
                    ages[sensed] = 0
                rows.append({'roster': roster, 'phase': phase, 'arm': arm,
                    'receipts_to_unsensed': to_unsensed, 'receipts_to_sensed': to_sensed,
                    'zero_report_rounds': int((a.sum(1) == 0).sum()),
                    'unsensed_age_median_p90_max': np.quantile(held_ages, [.5, .9, 1]).tolist(),
                    'last6_block_report_fraction': float(a.reshape(-1, 26, a.shape[1])[:, -6:].sum() / a.sum())})
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    cfg, pc, base, snapshots = load_config()
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False})); return 0
    if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('single numerical threads required')
    started = time.perf_counter()
    output = _inside_output(ROOT / cfg['output_json'])
    if output.exists(): raise FileExistsError(output)
    if _sha(ROOT / cfg['parent_result']) != cfg['parent_sha256']:
        raise ValueError('parent hash changed')
    parent = json.loads((ROOT / cfg['parent_result']).read_text())
    if parent['config'] != pc or _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('parent or source boundary changed')
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    models = {k: v for k, v in restore_models(parent).items() if '_peer_seed' in k}
    mesh, _ = geometry_connected_radius(np.eye(13))
    fake = np.random.default_rng(2026091213).normal(size=(cfg['sourcefree_steps'], 13, 2))
    stamp = time.perf_counter()
    risk, threshold, _ = train_risk(fake, mesh, pc, cfg, cfg['sourcefree_fit_steps'])
    fit_seconds = time.perf_counter() - stamp
    stamp = time.perf_counter()
    probe = [evaluate(fake, mesh, models, risk, threshold, seed, pc, cfg) for seed in pc['roster_seeds']]
    json.dumps(probe, allow_nan=False)
    estimate = projected_seconds(fit_seconds, time.perf_counter() - stamp, cfg)
    print(json.dumps({'stage': 'sourcefree_cost', 'projected_seconds': estimate}), flush=True)
    result = {'status': 'SOURCEFREE_COST_EXCEEDED', 'projected_seconds': estimate, 'rosters': {}, 'held_opened': False}
    if estimate <= cfg['maximum_projection_seconds']:
        from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
        from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
        from autorole.data.indoor_spatial_patterns_reporting import bin_field
        fit, rep = (load_development_campaign(n) for n in ('Sample00', 'Sample01'))
        if not all(np.all(np.diff(c.local_timestamp_us) == 10_000_000) for c in (fit, rep)):
            raise ValueError('native cadence changed')
        if not np.array_equal(fit.positions_m, rep.positions_m): raise ValueError('geometry changed')
        mesh, geometry = geometry_connected_radius(fit.positions_m)
        if geometry != parent['result']['geometry']: raise ValueError('parent geometry changed')
        norm = parent['result']['normalization']
        normalize = lambda x: (x - norm['shared_channel_mean']) / norm['shared_channel_scale']
        train = np.stack([split_and_bin(getattr(fit, n), 30)[0] for n in pc['channels']], -1)[:cfg['train_steps']]
        risk, threshold, training = train_risk(normalize(train), mesh, pc, cfg, cfg['inner_fit_steps'])
        phases = {'selection': np.stack([split_and_bin(getattr(fit, n), 30)[1] for n in pc['channels']], -1),
                  'replication': np.stack([bin_field(getattr(rep, n), 30) for n in pc['channels']], -1)}
        for seed in pc['roster_seeds']:
            result['rosters'][str(seed)] = {}
            for phase, raw in phases.items():
                print(json.dumps({'stage': 'evaluate', 'roster': seed, 'phase': phase}), flush=True)
                panel = evaluate(normalize(raw[:cfg['pilot_steps']]), mesh, models, risk, threshold, seed, pc, cfg)
                for name in models:
                    actual = panel['arms']['static_pair']['variants'][name]['perstep_squared_errors']
                    expected = parent['result']['rosters'][str(seed)][phase]['arms'][name]['perstep_squared_errors']
                    if not np.array_equal(actual, expected): raise ValueError('retained static baseline differs')
                panel['static_parent_exact'] = True
                result['rosters'][str(seed)][phase] = panel
        result.update(status='LOCAL_CONTROL_PILOT_COMPLETE', training=training, geometry=geometry, normalization=norm)
    if any(p.read_bytes() != b for p, b in snapshots.items()): raise ValueError('config changed during run')
    _exclusive_json(output, {'schema': cfg['schema'], 'config': cfg, 'result': result,
        'elapsed_seconds': time.perf_counter() - started, 'provenance': {
            'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
            'git_status': subprocess.check_output(['git', 'status', '--short'], text=True),
            'config_sha256': _sha(CONFIG), 'parent_sha256': cfg['parent_sha256'],
            'source_boundary_sha256': base['source_boundary_sha256'],
            'configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest() for p, b in snapshots.items()},
            'command': sys.argv, 'numerical_threads': 1}})
    print(json.dumps({'output': str(output), 'status': result['status']}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
