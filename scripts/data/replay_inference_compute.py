#!/usr/bin/env python3
"""Independently rebuild synthetic rows and raw timing summaries, without data."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
import audit_sensorscope_metadata as caps
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence, write_exclusive_json

CFG = 'configs/tasks/inference_compute_opportunity_v1.yaml'
BASE = ROOT / 'outputs/p1r_activity/inference_compute_opportunity_v1'


def codes(index):
    return (((index * 1664525 + 1013904223) % 65536).astype(np.int64) - 32768).astype(np.int16)


def pcm_sha(workload, total=8640000):
    digest = hashlib.sha256()
    for start in range(0, total, 65536):
        stop = min(total, start + 65536)
        block = np.zeros(stop - start, np.int16) if workload == 'zero_pcm' else codes(np.arange(start, stop, dtype=np.uint64))
        digest.update(block.tobytes())
    return digest.hexdigest()


def outputs(profile, workload, windows=180):
    raw = []
    for t in range(windows):
        for node in range(3):
            indexes = ((t * 16000 + np.arange(16000, dtype=np.uint64)) * 3 + node)
            samples = np.zeros(16000) if workload == 'zero_pcm' else codes(indexes).astype(float)
            if profile == 'band_linear':
                spectrum = np.fft.rfft(samples)
                power = np.abs(spectrum.real) ** 2 + np.abs(spectrum.imag) ** 2
                raw.append([float(np.log1p(np.mean(power[80 + 235 * b:315 + 235 * b + (b == 31)]) / 16000)) for b in range(32)])
            else:
                raw.append([float(np.log1p(np.sqrt(np.dot(samples, samples) / 16000))),
                            float(np.count_nonzero(np.signbit(samples[:-1]) != np.signbit(samples[1:])) / 15999)])
    raw = np.asarray(raw)
    if profile == 'band_linear':
        basis = np.clip((raw - np.linspace(0, 20, 32)) / 10, -6, 6) / 6
    else:
        normalized = np.clip((raw - [7., .5]) / [3., .25], -6, 6) / 6
        centers = np.array([[j % 19 / 9 - 1, j // 19 / 4.5 - 1] for j in range(190)])
        basis = np.empty((len(raw), 190))
        for j, center in enumerate(centers):
            basis[:, j] = np.exp(-((normalized[:, 0] - center[0]) ** 2 + (normalized[:, 1] - center[1]) ** 2) / .5)
    q = np.rint(np.clip(basis, -1, 1) / (1 / 127)).astype(np.int8)
    d = q.shape[1]
    weights = (np.arange(d * 3).reshape(d, 3) % 11 - 5).astype(np.int64)
    acc = q.astype(np.int64) @ weights + [3, -2, 1]
    return {'features': raw, 'basis': basis, 'qinputs': q, 'accumulators': acc,
            'predictions': acc.argmax(axis=1).astype(np.int8)}


def stats(values):
    x = list(map(int, values)); median = statistics.median(x)
    return {'median': float(median), 'mad': float(statistics.median(abs(v - median) for v in x)),
            'min': min(x), 'max': max(x)}


def timing_summary(times, probes):
    cpu = [[int(x) for x in row[:, 0]] for row in times]
    wall = [[int(x) for x in row[:, 1]] for row in times]
    total = [sum(row) for row in cpu]; overhead = max(row[0] for row in probes)
    shares = [row[3] / full for row, full in zip(cpu, total)]
    lower = [max(row[3] - 2 * overhead, 0) / full for row, full in zip(cpu, total)]
    upper = [min(1., row[3] / max(full - 8 * overhead, 1)) for row, full in zip(cpu, total)]
    return {'cpu': [stats([row[i] for row in cpu]) for i in range(4)],
            'wall': [stats([row[i] for row in wall]) for i in range(4)],
            'total_cpu': stats(total), 'total_wall': stats([sum(row) for row in wall]),
            'head_CPU_shares': shares, 'median_head_CPU_share': float(statistics.median(shares)),
            'maximum_empty_counter_CPU_pair_ns': overhead,
            'head_CPU_share_sensitivity_lower': lower, 'head_CPU_share_sensitivity_upper': upper,
            'median_head_CPU_share_sensitivity_lower': float(statistics.median(lower)),
            'median_head_CPU_share_sensitivity_upper': float(statistics.median(upper)),
            'overhead_dominates_any_repetition': any(full <= 8 * overhead for full in total)}


def difference(a, b):
    if isinstance(a, dict):
        assert set(a) <= set(b)
        return max((difference(v, b[k]) for k, v in a.items()), default=0.)
    if isinstance(a, list):
        assert len(a) == len(b)
        return max((difference(x, y) for x, y in zip(a, b)), default=0.)
    return abs(float(a) - float(b))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', choices=('band_linear', 'cheap_rbf'), required=True)
    parser.add_argument('--workload', choices=('zero_pcm', 'lcg_pcm'), required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    caps.establish_resources(); gate = caps.resource_gate()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    head, dirty = repository_state(ROOT)
    own = {p: hashlib.sha256(committed_bytes(ROOT / p, ROOT, head)).hexdigest()
           for p in (CFG, 'scripts/data/replay_inference_compute.py', 'src/autorole/utils/provenance.py')}
    expected = outputs(args.profile, args.workload)
    digest = pcm_sha(args.workload)
    flags, differences, bindings = {}, {}, []
    for run in ('primary', 'repeat'):
        folder = BASE / run / args.profile / args.workload
        report = json.loads((folder / 'result.json').read_text())
        assert report['complete'] and report['raw_pcm_sha256'] == digest
        for artifact in report['output_artifacts']: verify_file_evidence(artifact)
        for path, sha in report['provenance']['module_sha256'].items():
            assert hashlib.sha256(subprocess.check_output(['git', 'show', f"{report['provenance']['commit']}:{path}"], cwd=ROOT)).hexdigest() == sha
        with np.load(folder / 'arrays.npz', allow_pickle=False) as archive:
            assert set(archive.files) == set(expected) | {'timings_ns'}
            for key, value in expected.items():
                actual = archive[key]
                differences[run + '_' + key] = float(np.max(np.abs(value.astype(float) - actual.astype(float))))
                flags[run + '_' + key] = bool(np.allclose(value, actual, atol=1e-12, rtol=1e-12)) if key in ('features', 'basis') else bool(np.array_equal(value, actual))
            timing = archive['timings_ns']
            assert timing.shape == (9, 4, 2) and (timing > 0).all()
            summary = timing_summary(timing, report['empty_counter_probes_ns'])
            differences[run + '_timing_summary'] = difference(summary, report['summary'])
            flags[run + '_timing_summary'] = differences[run + '_timing_summary'] <= 1e-15
        bindings.append(file_evidence(folder / 'result.json', purpose='host_measurement'))
    result = {'schema': 'autorole.inference-compute-replay.v1', 'complete': all(flags.values()),
              'profile': args.profile, 'workload': args.workload, 'proofs': flags, 'max_absolute_differences': differences,
              'raw_pcm_sha256': digest, 'provenance': {'commit': head, 'git_status': dirty.splitlines(), 'module_sha256': own},
              'input_bindings': bindings, 'resources': gate,
              'scope': 'Independent synthetic generation, windowwise features, basis, quantization, INT64 affine and summaries of stored raw timing samples. Repeated timing uses same measured harness, no independent source or hardware timing claim.'}
    write_exclusive_json(args.output_dir / 'result.json', result)
    print(json.dumps({'complete': result['complete'], 'profile': args.profile, 'workload': args.workload, 'proofs': flags}))
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
