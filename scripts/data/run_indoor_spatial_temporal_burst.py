#!/usr/bin/env python3
"""Matched temporal report grouping on consumed Indoor development campaigns."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_spatial_received_covariance import ROOT, _load_bound_result, _sha, _inside_output, _exclusive_json
from run_indoor_spatial_temporal_adaptation import load_config as load_parent_config

CONFIG = ROOT / 'configs/tasks/indoor_spatial_temporal_burst.yaml'


def load_config():
    import yaml
    ancestor, snapshots = load_parent_config()
    content = CONFIG.read_bytes()
    overlay = yaml.safe_load(content)
    return {**ancestor, **overlay}, ancestor, {**snapshots, CONFIG: content}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    from autorole.data.indoor_spatial_temporal_burst import require_design, run_temporal_burst
    config, ancestor, snapshots = load_config()
    require_design(config)
    if _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
        raise ValueError('burst source boundary identity changed')
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}))
        return 0
    if any(os.environ.get(key) != '1' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('burst requires single numerical threads')
    output = _inside_output(ROOT / config['output_json'])
    adaptation, bound = _load_bound_result(config, 'parent')
    parents, provenance = {}, {'adaptation': bound}
    for prefix in ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent', 'latent_parent'):
        # Resolve inherited parents against their own config, never the new
        # overlay's identically named `parent` (which is the adaptation result).
        parents[prefix], provenance[prefix] = _load_bound_result(ancestor, prefix)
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
    result = run_temporal_burst(
        {name: getattr(fit, name) for name in config['channels']},
        {name: getattr(replication, name) for name in config['channels']},
        parents, config, fit.positions_m, adaptation_parent=adaptation)
    if any(path.read_bytes() != content for path, content in snapshots.items()):
        raise RuntimeError('burst configuration changed during run')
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
