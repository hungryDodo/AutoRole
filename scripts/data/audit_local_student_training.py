#!/usr/bin/env python3
"""Post-hoc same-window hold-risk diagnosis; no optimizer or evaluation run."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from run_indoor_local_student import (
    ROOT, CONFIG, _histories, _hold_predictions, _roster, load_config,
)
from run_indoor_spatial_received_covariance import _exclusive_json, _inside_output, _sha

PARENT = ROOT / 'outputs/p1r_indoor/indoor_local_student_pilot_v1.json'
PARENT_SHA = 'bf27a15d76114443534824f1574c916ef4f4fd28279b2a4289288aed44474b9e'
OUTPUT = ROOT / 'outputs/p1r_indoor/indoor_local_student_training_audit_v1.json'


def window_hold_risk(hold, labels, starts, observers, burnin, loss_steps):
    """Return update×channel MSE using precisely the trainer's loss positions."""
    hold, labels = np.asarray(hold), np.asarray(labels)
    starts, observers = np.asarray(starts), np.asarray(observers)
    if (hold.shape != labels.shape or labels.ndim != 3
            or starts.ndim != 2 or starts.shape != observers.shape
            or starts.dtype.kind not in 'iu' or observers.dtype.kind not in 'iu'
            or not np.isfinite(hold).all() or not np.isfinite(labels).all()
            or type(burnin) is not int or burnin < 0
            or type(loss_steps) is not int or loss_steps < 1
            or np.any(starts < 0) or np.any(starts + burnin + loss_steps > len(labels))
            or np.any(observers < 0) or np.any(observers >= labels.shape[1])):
        raise ValueError('invalid aligned training window inputs')
    rows = []
    for times, nodes in zip(starts, observers):
        losses = [(hold[times + offset, nodes] - labels[times + offset, nodes]) ** 2
                  for offset in range(burnin, burnin + loss_steps)]
        rows.append(np.mean(losses, axis=(0, 1)))
    return np.asarray(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False}))
        return 0
    output = _inside_output(OUTPUT)
    if output.exists():
        raise FileExistsError(output)
    started = time.perf_counter()
    if _sha(PARENT) != PARENT_SHA:
        raise ValueError('student parent changed')
    config, content, base, snapshots = load_config()
    parent = json.loads(PARENT.read_text())
    if parent['provenance']['config_sha256'] != hashlib.sha256(content).hexdigest():
        raise ValueError('student config changed')
    if _sha(ROOT / base['source_boundary']) != base['source_boundary_sha256']:
        raise ValueError('source boundary changed')
    sys.path.insert(0, str(ROOT / 'src'))
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    from autorole.data.indoor_spatial_gaussian_calibration import split_and_bin
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    campaign = load_development_campaign('Sample00')
    if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
        raise ValueError('native cadence changed')
    raw = np.stack([split_and_bin(getattr(campaign, n), 30)[0]
                    for n in config['channels']], axis=-1)[:config['train_steps']]
    normalization = parent['result']['normalization']
    values = (raw - normalization['shared_channel_mean']) / normalization['shared_channel_scale']
    mesh, _ = geometry_connected_radius(campaign.positions_m)
    histories = []
    for seed in config['roster_seeds']:
        trace, _ = _trimmed_pair_schedule(config['train_steps'], config['schedule'], roster=_roster(seed))
        histories.extend(_histories(values, trace, mesh)[0])
    hold, known = _hold_predictions(histories, len(config['channels']))
    # Match the trainer's float32 target and own-report precision, not float64 evaluation.
    hold = hold.astype(np.float32)
    labels = np.concatenate((values, values), axis=1).astype(np.float32)
    arms = {}
    for name, tape in parent['result']['training']['tapes'].items():
        risk = window_hold_risk(hold, labels, tape['window_starts'], tape['observer_indices'],
                                config['burnin'], config['loss_steps'])
        recorded = np.array([r['fullfield_training_mse'] for r in tape['curve']])
        arms[name] = {'hold_update_channel_mse': risk.tolist(),
            'recorded_model_update_pooled_mse': recorded.tolist(),
            'first20_hold_channel_mse': risk[:20].mean(0).tolist(),
            'last20_hold_channel_mse': risk[-20:].mean(0).tolist(),
            'last20_hold_pooled_mse': float(risk[-20:].mean()),
            'last20_model_pooled_mse': float(recorded[-20:].mean()),
            'last20_model_to_hold_risk_ratio': float(recorded[-20:].mean() / risk[-20:].mean())}
    ages = [r.own_prior_age for history in histories for r in history if r.own_prior_known]
    payload = {'schema': 'autorole.local_student_training_audit.v1',
        'scope': 'posthoc_train_only_no_optimizer_no_evaluation_no_new_fit',
        'parent': str(PARENT.relative_to(ROOT)), 'parent_sha256': PARENT_SHA,
        'config_sha256': _sha(CONFIG), 'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'command': sys.argv if argv is None else [sys.argv[0], *argv],
        'train_steps': len(values), 'channels': config['channels'], 'arms': arms,
        'own_prior_age_quantiles': np.quantile(ages, [0, .5, .9, 1]).tolist(),
        'label_channel_range': [labels.min(axis=(0, 1)).tolist(), labels.max(axis=(0, 1)).tolist()],
        'known_hold_cells': int(known.sum()), 'total_hold_cells': int(known.size),
        'limitations': 'Model losses are recorded pre-update pooled losses, not final-weight replay or channel-specific model losses. Hold comparison cannot isolate capacity from optimization or demonstrate absence of causal opportunity.',
        'elapsed_seconds': time.perf_counter() - started}
    if CONFIG.read_bytes() != content or any(p.read_bytes() != b for p, b in snapshots.items()):
        raise ValueError('config changed during audit')
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'elapsed_seconds': payload['elapsed_seconds'],
                      'last20_model_to_hold': {n: a['last20_model_to_hold_risk_ratio'] for n, a in arms.items()}}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
