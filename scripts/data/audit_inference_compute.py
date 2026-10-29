#!/usr/bin/env python3
"""Source-free, fixed-shape host compute opportunity; no task-quality scores."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import yaml
import audit_sensorscope_metadata as caps
from autorole.data.inference_compute import benchmark
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

CFG = 'configs/tasks/inference_compute_opportunity_v1.yaml'
BASE = ROOT / 'outputs/p1r_activity/inference_compute_opportunity_v1'
OWN = (CFG, 'scripts/data/audit_inference_compute.py', 'src/autorole/data/inference_compute.py',
       'src/autorole/data/dipco_signal.py', 'src/autorole/models/int8_linear.py',
       'src/autorole/utils/provenance.py', 'scripts/data/audit_sensorscope_metadata.py')
ARRAYS = ('features', 'basis', 'qinputs', 'accumulators', 'predictions', 'timings_ns')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('band_linear', 'cheap_rbf'), required=True)
    parser.add_argument('--workload', choices=('zero_pcm', 'lcg_pcm'), required=True)
    parser.add_argument('--run', choices=('primary', 'repeat'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    expected = BASE / args.run / args.profile / args.workload
    if args.output_dir.resolve() != expected.resolve():
        raise ValueError('output must match the frozen run/profile/workload path')
    caps.establish_resources()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    try:
        gate = caps.resource_gate()
        head, dirty = repository_state(ROOT)
        raw = committed_bytes(ROOT / CFG, ROOT, head)
        cfg = yaml.safe_load(raw)
        modules = {p: hashlib.sha256(committed_bytes(ROOT / p, ROOT, head)).hexdigest() for p in OWN}
        assert cfg['schema'] == 'autorole.inference-compute-opportunity.v1'
        assert cfg['measurement']['warmup_pipeline_calls'] == 2
        assert cfg['measurement']['measured_pipeline_calls'] == 9
        assert cfg['measurement']['empty_counter_probe_pairs'] == 64
        for path_key, hash_key in (('decision', 'decision_sha256'), ('cost_evidence', 'cost_evidence_sha256')):
            assert sha(ROOT / cfg['parent'][path_key]) == cfg['parent'][hash_key]
        result = benchmark(args.profile, args.workload, warmups=2, repetitions=9)
        assert result['timings_ns'].shape == (9, 4, 2)
        with (args.output_dir / 'arrays.npz').open('xb') as stream:
            np.savez_compressed(stream, **{key: result[key] for key in ARRAYS})
        scalar = {k: v for k, v in result.items() if k not in ARRAYS and k not in ('model', 'parameters')}
        report = {
            'schema': 'autorole.inference-compute-audit.v1', 'complete': True,
            'profile': args.profile, 'workload': args.workload, 'run': args.run,
            **scalar, 'measured_rows': 540, 'measured_pipeline_calls': 9,
            'warmups': 2, 'head_MACs_each_row': (96 if args.profile == 'band_linear' else 570),
            'scope': 'Warm-cache resident synthetic PCM to argmax, NumPy INT32 reference API including validation and timing boundaries. No acquisition/link/file IO/generation/training/quality or MCU/energy cost.',
            'provenance': {'commit': head, 'git_status': dirty.splitlines(), 'config': CFG,
                           'config_sha256': hashlib.sha256(raw).hexdigest(), 'module_sha256': modules,
                           'python': sys.version, 'numpy': np.__version__, 'platform': platform.platform(),
                           'command': sys.argv, 'numeric_threads': {k: os.environ[k] for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS')}},
            'resources': gate, 'elapsed_seconds': time.monotonic() - started,
            'input_bindings': [file_evidence(ROOT / cfg['parent'][p], purpose='existing_cost_or_route_evidence') for p in ('decision', 'cost_evidence')],
            'output_artifacts': [file_evidence(args.output_dir / 'arrays.npz', purpose='synthetic_outputs_and_raw_timings')],
        }
        assert len(json.dumps(report, allow_nan=False)) + sum(p.stat().st_size for p in args.output_dir.iterdir()) <= 8 << 20
        write_exclusive_json(args.output_dir / 'result.json', report)
        print(json.dumps({'complete': True, 'profile': args.profile, 'workload': args.workload, 'run': args.run,
                          'summary': result['summary']}))
    except Exception as error:
        write_exclusive_json(args.output_dir / 'failure.json', {'complete': False, 'error': type(error).__name__ + ': ' + str(error), 'partial_outputs_retained': True})
        raise


if __name__ == '__main__':
    main()
