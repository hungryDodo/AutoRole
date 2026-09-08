#!/usr/bin/env python3
"""Run the bounded observed-residual burst replay on consumed Indoor data."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_spatial_received_covariance import ROOT, _exclusive_json, _inside_output, _load_bound_result, _sha
from run_indoor_spatial_temporal_burst import load_config as load_burst_config


CONFIG = ROOT / 'configs/tasks/indoor_spatial_observed_residual.yaml'


def load_config():
    """Load every ancestor before applying the observed-residual overlay."""
    import yaml
    burst, adaptation, snapshots = load_burst_config()
    content = CONFIG.read_bytes()
    overlay = yaml.safe_load(content)
    if overlay.get('base_config') != 'configs/tasks/indoor_spatial_temporal_burst.yaml':
        raise ValueError('observed residual base configuration changed')
    return {**burst, **overlay}, burst, adaptation, {**snapshots, CONFIG: content}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allow-source-check', action='store_true')
    args = parser.parse_args(argv)
    sys.path.insert(0, str(ROOT / 'src'))
    from autorole.data.indoor_spatial_observed_residual_experiment import require_design, run_observed_residual
    config, burst_config, adaptation_config, snapshots = load_config()
    require_design(config)
    if _sha(ROOT / config['source_boundary']) != config['source_boundary_sha256']:
        raise ValueError('observed residual source boundary identity changed')
    if not args.allow_source_check:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False, 'held_opened': False}))
        return 0
    if any(os.environ.get(name) != '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('observed residual requires single numerical threads')
    output = _inside_output(ROOT / config['output_json'])
    # `parent` in each overlay means a different ancestor.  Bind it using the
    # configuration that declared it, never the final overlay.
    burst_parent, burst_bound = _load_bound_result(config, 'parent')
    adaptation_parent, adaptation_bound = _load_bound_result(burst_config, 'parent')
    parents, provenance = {}, {'burst_parent': burst_bound, 'adaptation_parent': adaptation_bound}
    for prefix in ('parent', 'bridge', 'portable_parent', 'factorial_parent', 'received_parent', 'latent_parent'):
        parents[prefix], provenance[prefix] = _load_bound_result(adaptation_config, prefix)
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    git_status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    started = time.perf_counter()
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import load_development_campaign
    fit, replication = (load_development_campaign(name) for name in ('Sample00', 'Sample01'))
    for campaign in (fit, replication):
        if not np.all(np.diff(campaign.local_timestamp_us) == 10_000_000):
            raise ValueError('binning requires recorded 10-second cadence')
    np.testing.assert_array_equal(fit.positions_m, replication.positions_m)
    result = run_observed_residual(
        {name: getattr(fit, name) for name in config['channels']},
        {name: getattr(replication, name) for name in config['channels']},
        parents, config, fit.positions_m, burst_parent=burst_parent, adaptation_parent=adaptation_parent)
    if any(path.read_bytes() != content for path, content in snapshots.items()):
        raise RuntimeError('observed residual configuration changed during run')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': head, 'git_status_at_launch': git_status,
                   'config': str(CONFIG.relative_to(ROOT)), 'config_sha256': _sha(CONFIG),
                   'inherited_configs': {str(path.relative_to(ROOT)): hashlib.sha256(content).hexdigest()
                                         for path, content in snapshots.items() if path != CONFIG},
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
