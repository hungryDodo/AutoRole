"""Source-free timing of the existing batched NumPy frontend/reference head path."""
from __future__ import annotations
import hashlib
import time
import numpy as np
from autorole.data import dipco_signal
from autorole.models import int8_linear

SHAPE = (2880000, 3)
PROFILES = ('band_linear', 'cheap_rbf')
WORKLOADS = ('zero_pcm', 'lcg_pcm')
PHASES = ('frontend', 'normalization_basis', 'quantization', 'head_and_argmax')


def synthetic_pcm(name):
    if name == 'zero_pcm':
        return np.zeros(SHAPE, np.int16)
    if name != 'lcg_pcm':
        raise ValueError('unknown workload')
    # uint32 wrap and integer modulo65536 give the same specified low16 bits.
    i = np.arange(np.prod(SHAPE), dtype=np.uint32)
    values = (i * np.uint32(1664525) + np.uint32(1013904223)) & np.uint32(65535)
    return (values.astype(np.int32) - 32768).astype(np.int16).reshape(SHAPE)


def parameters(profile):
    if profile not in PROFILES:
        raise ValueError('unknown profile')
    d = 32 if profile == 'band_linear' else 190
    model = {'W': (np.arange(d * 3).reshape(d, 3) % 11 - 5).astype(np.int8),
             'bias': np.array([3, -2, 1], np.int32), 'input_scale': 1 / 127,
             'weight_scale': 1., 'dimension': d, 'n_classes': 3}
    p = {'mean': np.linspace(0, 20, 32) if d == 32 else np.array([7., .5]),
         'std': np.full(32, 10.) if d == 32 else np.array([3., .25]), 'model': model}
    if profile == 'cheap_rbf':
        j = np.arange(190)
        p.update(centers=np.column_stack((j % 19 / 9 - 1, j // 19 / 4.5 - 1)), width=.5)
    return p


def frontend(pcm, profile):
    if profile not in PROFILES or pcm.shape != SHAPE or pcm.dtype != np.int16:
        raise ValueError('profile or synthetic PCM schema mismatch')
    if profile == 'band_linear':
        return dipco_signal.shared_frontend_diagnostic(pcm)[0].reshape(-1, 32)
    x = pcm.astype(np.float64).reshape(dipco_signal.SECONDS, 16000, 3)
    rms = np.log1p(np.sqrt(np.mean(x * x, axis=1)))
    zcr = np.mean(np.signbit(x[:, :-1]) != np.signbit(x[:, 1:]), axis=1)
    return np.stack((rms, zcr), axis=2).reshape(-1, 2)


def encode(raw, p, profile):
    z = np.clip((raw - p['mean']) / p['std'], -6, 6) / 6
    if profile == 'band_linear':
        return z
    if profile != 'cheap_rbf':
        raise ValueError('unknown profile')
    return np.exp(-np.sum((z[:, None] - p['centers'][None]) ** 2, axis=2) / (2 * p['width'] ** 2))


def prepare(profile, workload):
    p = parameters(profile)
    return {'pcm': synthetic_pcm(workload), 'parameters': p, 'model': p['model']}


def stamp():
    return time.process_time_ns(), time.perf_counter_ns()


def run_once(prepared, profile, timed=False):
    marks = []
    if timed: marks.append(stamp())
    raw = frontend(prepared['pcm'], profile)
    if timed: marks.append(stamp())
    basis = encode(raw, prepared['parameters'], profile)
    if timed: marks.append(stamp())
    q = int8_linear.quantize_input(basis)
    if timed: marks.append(stamp())
    acc = int8_linear.accumulate(prepared['model'], q)
    pred = np.argmax(acc, axis=1).astype(np.int8)
    if timed: marks.append(stamp())
    out = {'features': raw, 'basis': basis, 'qinputs': q, 'accumulators': acc, 'predictions': pred}
    return (out, np.diff(np.asarray(marks, dtype=np.int64), axis=0)) if timed else out


def _stats(x):
    median = float(np.median(x))
    return {'median': median, 'mad': float(np.median(np.abs(x - median))),
            'min': int(np.min(x)), 'max': int(np.max(x))}


def summary(result):
    times = np.asarray(result['timings_ns'])
    probes = np.asarray(result['empty_counter_probes_ns'])
    if (times.ndim != 3 or times.shape[1:] != (4, 2) or len(times) == 0 or
            times.dtype.kind not in 'iu' or np.any(times <= 0) or
            probes.shape != (64, 2) or np.any(probes < 0)):
        raise ValueError('timing instrument failure')
    cpu, wall = times[:, :, 0], times[:, :, 1]
    total = cpu.sum(axis=1)
    shares = cpu[:, 3] / total
    overhead = int(probes[:, 0].max())
    lower = np.maximum(cpu[:, 3] - 2 * overhead, 0) / total
    adjusted = total - 8 * overhead
    upper = np.minimum(1., cpu[:, 3] / np.maximum(adjusted, 1))
    return {'phases': list(PHASES), 'duration_units': 'nanoseconds', 'share_units': 'dimensionless',
            'cpu': [_stats(cpu[:, i]) for i in range(4)],
            'wall': [_stats(wall[:, i]) for i in range(4)],
            'total_cpu': _stats(total), 'total_wall': _stats(wall.sum(axis=1)),
            'head_CPU_shares': shares.tolist(), 'median_head_CPU_share': float(np.median(shares)),
            'maximum_empty_counter_CPU_pair_ns': overhead,
            'head_CPU_share_sensitivity_lower': lower.tolist(),
            'head_CPU_share_sensitivity_upper': upper.tolist(),
            'median_head_CPU_share_sensitivity_lower': float(np.median(lower)),
            'median_head_CPU_share_sensitivity_upper': float(np.median(upper)),
            'overhead_dominates_any_repetition': bool(np.any(adjusted <= 0))}


def benchmark(profile, workload, warmups=2, repetitions=9):
    if warmups != 2 or repetitions != 9:
        raise ValueError('frozen repetition counts required')
    x = prepare(profile, workload)
    probes = []
    for _ in range(64):
        a, b = stamp(), stamp()
        probes.append([b[0] - a[0], b[1] - a[1]])
    for _ in range(warmups): run_once(x, profile)
    times = []
    for _ in range(repetitions):
        last, t = run_once(x, profile, timed=True)
        times.append(t)
    result = {**last, 'timings_ns': np.asarray(times),
              'raw_pcm_sha256': hashlib.sha256(x['pcm'].tobytes()).hexdigest(),
              'empty_counter_probes_ns': probes,
              'clock_info': {name: vars(time.get_clock_info(name)) for name in ('process_time', 'perf_counter')}}
    result['summary'] = summary(result)
    return result


def summarize_gate(results):
    if set(results) != {'primary', 'repeat'}:
        raise ValueError('both measurement runs required')
    summaries = {}
    for run in results:
        if set(results[run]) != set(PROFILES): raise ValueError('both profiles required')
        for profile in PROFILES:
            if set(results[run][profile]) != set(WORKLOADS): raise ValueError('both workloads required')
            for workload in WORKLOADS:
                r = results[run][profile][workload]
                summaries[run, profile, workload] = r['summary'] if 'summary' in r else r
    def gate(key):
        return any(all(summaries[r, p, w][key] >= .20 for r in results for w in WORKLOADS) for p in PROFILES)
    raw = gate('median_head_CPU_share')
    low = gate('median_head_CPU_share_sensitivity_lower')
    high = gate('median_head_CPU_share_sensitivity_upper')
    dominates = any(s['overhead_dominates_any_repetition'] for s in summaries.values())
    decision = 'inconclusive' if dominates else 'host_opportunity' if raw and low else 'no_host_opportunity' if not raw and not high else 'inconclusive'
    return {'raw_gate': bool(raw), 'sensitivity_lower_gate': bool(low),
            'sensitivity_upper_gate': bool(high), 'decision': decision}
