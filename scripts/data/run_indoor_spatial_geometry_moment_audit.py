#!/usr/bin/env python3
"""Cross-fit spatial covariance rows using retained train moments, not raw campaigns."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

from run_indoor_spatial_received_covariance import ROOT, _exclusive_json, _inside_output, _load_bound_result

CONFIG = ROOT / 'configs/tasks/indoor_spatial_geometry_moment_audit.yaml'


def main(argv=None):
    import yaml
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true', help='analyze the retained training moment artifact')
    args = parser.parse_args(argv)
    content = CONFIG.read_bytes()
    config = yaml.safe_load(content)
    fixed = {'channels': ['temperature_c', 'humidity_percent'], 'node_count': 13, 'reports': 3,
             'location': 'LAB1', 'wrong_coordinate_seed': 2026090801, 'maximum_projection_seconds': 60,
             'models': ['common', 'matern', 'quadratic', 'matern_wrong_coordinates',
                        'quadratic_wrong_coordinates', 'full_moment_oracle', 'no_mixing']}
    if any(config.get(k) != v for k, v in fixed.items()):
        raise ValueError('geometry moment source/method bounds differ')
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_raw_sources': False, 'reads_parent': False, 'writes_output': False}))
        return 0
    if any(os.environ.get(name) != '1' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
        raise ValueError('geometry moment audit requires single numerical threads')
    output = _inside_output(ROOT / config['output_json'])
    parent, bound = _load_bound_result(config, 'parent')
    if parent['result']['status'] != config['parent_status']:
        raise ValueError('geometry moment requires complete fullQ parent')
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True)
    sys.path.insert(0, str(ROOT / 'src'))
    import numpy as np
    from autorole.data.indoor_spatial_patterns_loader import POSITIONS_M
    from autorole.data.indoor_spatial_geometry_moment_audit import run_geometry_moment_audit
    positions = POSITIONS_M['LAB1']
    started = time.perf_counter()
    synthetic_positions = np.column_stack((np.arange(13), np.arange(13) % 4)).astype(float)
    stamp = time.perf_counter()
    run_geometry_moment_audit(np.eye(13) + .3, synthetic_positions,
                             reports=3, wrong_coordinate_seed=config['wrong_coordinate_seed'])
    projected = 2 * (time.perf_counter() - stamp)
    result = {'status': 'GEOMETRY_MOMENT_AUDIT_PILOT_COST_EXCEEDED', 'projected_seconds': projected,
              'pilot_sourcefree': True, 'raw_sources_opened': False, 'held_opened': False, 'channels': {}}
    if projected <= config['maximum_projection_seconds']:
        for name in config['channels']:
            result['channels'][name] = run_geometry_moment_audit(
                parent['result']['fits'][name]['residual_second_moment'], positions,
                reports=3, wrong_coordinate_seed=config['wrong_coordinate_seed'])
        result['status'] = 'GEOMETRY_MOMENT_AUDIT_DEVELOPMENT_COMPLETE'
    if CONFIG.read_bytes() != content:
        raise RuntimeError('geometry moment config changed during execution')
    payload = {'schema': config['schema'], 'id': config['id'], 'config': config, 'result': result,
               'created_at': datetime.now(timezone.utc).isoformat(), 'elapsed_seconds': time.perf_counter() - started,
               'provenance': {'commit': head, 'git_status_at_launch': status, 'config': str(CONFIG.relative_to(ROOT)),
                              'config_sha256': hashlib.sha256(content).hexdigest(), 'parent': bound,
                              'command': list(sys.argv if argv is None else [sys.argv[0], *argv]),
                              'numerical_threads': 1, 'numpy_version': np.__version__,
                              'positions_m': positions.tolist(), 'raw_dataset_access': False}}
    json.dumps(payload, allow_nan=False)
    _exclusive_json(output, payload)
    print(json.dumps({'output': str(output), 'status': result['status'], 'elapsed_seconds': payload['elapsed_seconds']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
