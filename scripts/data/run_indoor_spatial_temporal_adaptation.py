#!/usr/bin/env python3
"""Opt-in received AR2 covariance adaptation; reuse the frozen seven-arm evaluator."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_spatial_received_covariance import (
    ROOT, TEMPORAL_FULLQ_CONFIG, _load_config, _load_bound_result, _sha, _inside_output, _exclusive_json,
)

CONFIG = ROOT / 'configs/tasks/indoor_spatial_temporal_adaptation.yaml'


def load_config():
    import yaml
    base, ancestor_path, ancestor_bytes, base_bytes = _load_config(TEMPORAL_FULLQ_CONFIG)
    content = CONFIG.read_bytes()
    overlay = yaml.safe_load(content)
    if overlay['base_config'] != str(TEMPORAL_FULLQ_CONFIG.relative_to(ROOT)):
        raise ValueError('temporal adaptation base changed')
    return {**base, **overlay}, {CONFIG: content, TEMPORAL_FULLQ_CONFIG: base_bytes, ancestor_path: ancestor_bytes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    from autorole.data.indoor_spatial_received_temporal_experiment import require_design, run_received_temporal_state
    config, snapshots = load_config()
    require_design(config)
    if config.get('temporal_adaptation') is not True or _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
        raise ValueError('temporal adaptation source or mode boundary changed')
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}))
        return 0
    if any(os.environ.get(key) != '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('temporal adaptation requires single numerical threads')
    output = _inside_output(ROOT / config['output_json'])
    parents, provenance = {}, {}
    for prefix in ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent',
                   'latent_parent', 'temporal_pilot_parent', 'temporal_state_parent', 'adaptive_parent'):
        parents[prefix], provenance[prefix] = _load_bound_result(config, prefix)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    fit, replication = (load_development_campaign(name) for name in ('Sample00', 'Sample01'))
    for campaign in (fit, replication):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError('binning requires recorded 10-second cadence')
    np.testing.assert_array_equal(fit.positions_m, replication.positions_m)
    result = run_received_temporal_state(
        {name: getattr(fit, name) for name in config['channels']},
        {name: getattr(replication, name) for name in config['channels']},
        parents['parent'], parents['bridge'], parents['portable_parent'], parents['factorial_parent'],
        parents['received_parent'], config, fit.positions_m,
        latent_parent=parents['latent_parent'], temporal_pilot_parent=parents['temporal_pilot_parent'],
        temporal_state_parent=parents['temporal_state_parent'], adaptive_parent=parents['adaptive_parent'])
    if any(path.read_bytes() != content for path, content in snapshots.items()):
        raise RuntimeError('temporal adaptation configuration changed during run')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': head, 'git_status_at_launch': status,
                   'config': str(CONFIG.relative_to(ROOT)), 'config_sha256': _sha(CONFIG),
                   'inherited_configs': {str(p.relative_to(ROOT)): hashlib.sha256(b).hexdigest()
                                         for p, b in snapshots.items() if p != CONFIG},
                   'parents': provenance, 'source': {'campaigns': ['Sample00', 'Sample01'],
                       'boundary': config['source_boundary'], 'boundary_sha256': _sha(ROOT / config['source_boundary'])},
                   'command': list(sys.argv if argv is None else [sys.argv[0], *argv]),
                   'numerical_threads': 1, 'numpy_version': np.__version__}}
    json.dumps(payload, allow_nan=False)
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'status': result['status'], 'elapsed_seconds': payload['elapsed_seconds']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
