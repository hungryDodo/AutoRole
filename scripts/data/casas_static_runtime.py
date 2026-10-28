"""Generate, run, and independently verify fixed-pair CASAS C sender traces."""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import casas_pendingrecord_c as pending

ROOT = pending.ROOT
TEMPLATE = ROOT / 'src/autorole/data/casas_pendingrecord.c'
TEMPLATE_SHA256 = '683aa3ed65a490f9b22c1e2de4bfb886b3bc485fa91f828d940b4932e9218321'
N, W = 31, 30
OLD = b'{ uint8_t first = (uint8_t)((2u * (tick % NODES)) % NODES), second = (uint8_t)((2u * (tick % NODES) + 1u) % NODES), selected[2]; unsigned grant;'


def req(value, message):
    if not value:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def pair_ids(pair):
    req(isinstance(pair, (tuple, list)) and len(pair) == 2, 'static pair')
    left, right = pair
    req(all(isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)) for value in pair), 'pair integer')
    left, right = int(left), int(right)
    req(0 <= left < right < N, 'sorted pair IDs')
    return left, right


def generate_source(template: bytes, pair) -> bytes:
    """Replace exactly the frozen dynamic query declaration with one fixed pair."""
    left, right = pair_ids(pair)
    req(sha(template) == TEMPLATE_SHA256, 'frozen 614 template SHA256')
    req(template.count(OLD) == 1, 'one frozen query declaration')
    new = ('{ static const uint8_t STATIC_QUERY_NODES[2] = {%du,%du}; uint8_t first=STATIC_QUERY_NODES[0], second=STATIC_QUERY_NODES[1], selected[2]; unsigned grant;' % (left, right)).encode()
    before, after = template.split(OLD)
    source = before + new + after
    req(source.count(new) == 1 and source[:len(before)] == before and source[-len(after):] == after, 'single byte-range replacement')
    return source


def _input(on, off, offset):
    on, off = np.asarray(on), np.asarray(off)
    req(on.shape == off.shape and on.ndim == 2 and on.shape[1] == N and len(on) > 0, 'on/off shape')
    req(on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and np.all(on >= 0) and np.all(off >= 0) and np.all(on <= 65535) and np.all(off <= 65535), 'u16 counts')
    req(isinstance(offset, (int, np.integer)) and not isinstance(offset, (bool, np.bool_)) and 0 <= offset <= (2**32-1)-len(on), 'offset')
    return on.astype(np.uint16, copy=False), off.astype(np.uint16, copy=False), int(offset)


def execute(on, off, pair, offset, out):
    """Retain all generated-source/compiler/runtime evidence before success assertions."""
    on, off, offset = _input(on, off, offset); pair = pair_ids(pair); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    template = TEMPLATE.read_bytes()
    metadata = {'template_path': str(TEMPLATE.relative_to(ROOT)), 'template_sha256': sha(template),
                'static_pair': list(pair), 'compiler_flags': ['-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-DPENDING_RULE=0', '-DSOURCE_TICK_OFFSET=%du' % offset]}
    (out / 'compiler.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
    source = generate_source(template, pair); generated = out / 'generated.c'; generated.write_bytes(source)
    interleaved = np.empty((len(on), N, 2), '<u2'); interleaved[:, :, 0], interleaved[:, :, 1] = on, off
    payload = interleaved.tobytes(); (out / 'stdin.u16le.gz').write_bytes(gzip.compress(payload, mtime=0))
    with tempfile.TemporaryDirectory() as temporary:
        exe = Path(temporary) / 'staticpair'
        command = ['gcc', *metadata['compiler_flags'], str(generated), '-o', str(exe)]
        build = subprocess.run(command, capture_output=True, timeout=8)
        (out / 'compiler.stderr.gz').write_bytes(gzip.compress(build.stderr, mtime=0))
        metadata.update(command=command, compiler_returncode=build.returncode,
                        compiler_version=subprocess.run(['gcc', '--version'], capture_output=True, timeout=8).stdout.decode(),
                        compiler_stderr_sha256=sha(build.stderr), stdin_sha256=sha(payload))
        (out / 'compiler.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
        req(build.returncode == 0, 'C compilation failed: ' + build.stderr.decode(errors='replace'))
        metadata['executable_sha256'] = sha(exe.read_bytes())
        layout_run = subprocess.run([str(exe), '--layout'], capture_output=True, timeout=8)
        base = json.loads(layout_run.stdout); layout = {**base, 'base_private_payload_bytes': base.get('charged_payload_bytes'),
            'base_private_host_bytes': base.get('charged_host_bytes'), 'immutable_pair_descriptor_bytes': 2,
            'charged_payload_bytes': base.get('charged_payload_bytes', 0) + 2,
            'charged_host_bytes': base.get('charged_host_bytes', 0) + 2}
        (out / 'layout.json').write_text(json.dumps(layout, sort_keys=True, indent=2) + '\n')
        req(layout_run.returncode == 0 and base.get('charged_payload_bytes') == 143 and base.get('charged_host_bytes') == 144 and layout['charged_host_bytes'] <= 247, 'static C layout')
        run = subprocess.run([str(exe)], input=payload, capture_output=True, timeout=8)
        (out / 'stdout.records.gz').write_bytes(gzip.compress(run.stdout, mtime=0)); (out / 'runtime.stderr.gz').write_bytes(gzip.compress(run.stderr, mtime=0))
        metadata.update(executable_sha256=metadata['executable_sha256'], runtime_returncode=run.returncode, stdout_sha256=sha(run.stdout), runtime_stderr_sha256=sha(run.stderr))
        (out / 'compiler.json').write_text(json.dumps(metadata, sort_keys=True, indent=2) + '\n')
        req(run.returncode == 0, 'C runtime failed: ' + run.stderr.decode(errors='replace'))
    return run.stdout, layout, metadata


def _history(on, off):
    ticks = len(on); clock = np.arange(ticks)[:, None]; sums, ages = [], []
    for value in (on, off):
        prefix = np.vstack((np.zeros((1, N), np.uint64), np.cumsum(value, axis=0, dtype=np.uint64)))
        sums.append((prefix[np.arange(ticks) + 1] - prefix[np.maximum(0, np.arange(ticks) + 1-W)]).astype(np.uint32))
        ages.append(np.minimum(clock - np.maximum.accumulate(np.where(value > 0, clock, -W), axis=0), W).astype(np.uint8))
    return sums, ages


def verify(on, off, offset, pair, records):
    """Independent fixed-pair timestamp-set, prefix-sum, and final-ring oracle."""
    on, off, offset = _input(on, off, offset); left, right = pair_ids(pair); jobs, expired, final, next_tick = pending.parse(records)
    ticks = len(on); req(len(jobs) == 2*ticks and next_tick == offset+ticks, 'all static query jobs and next clock')
    sums, ages = _history(on, off); pending_sets = [set() for _ in range(N)]; delivered = []; expiry_index = job_index = 0
    for tick in range(ticks):
        old = tick-W
        if old >= 0:
            for node in range(N):
                if old in pending_sets[node]:
                    want = (node, offset+old, int(on[old, node]), int(off[old, node]), offset+tick)
                    req(expiry_index < len(expired) and expired[expiry_index] == want, 'unselected expiry')
                    expiry_index += 1; pending_sets[node].remove(old)
        for node in range(N):
            if on[tick, node] or off[tick, node]: pending_sets[node].add(tick)
        for node in (left, right):
            blob = b''
            if tick in pending_sets[node]:
                blob = pending.ring.raw(node, offset+tick, int(on[tick, node]), int(off[tick, node]))
                pending_sets[node].remove(tick); delivered.append(blob)
            expected = (node, offset+tick, int(on[tick, node]), int(off[tick, node]), int(ages[0][tick, node]), int(ages[1][tick, node]), int(sums[0][tick, node]), int(sums[1][tick, node]), 0, blob, 1 if blob else 0, 0, 0)
            req(jobs[job_index] == expected, 'static packet, H30 state, or work counter'); job_index += 1
    req(job_index == len(jobs) and expiry_index == len(expired), 'record exhaustion')
    start = max(0, ticks-W); state = []
    for node in range(N):
        ron, rof = [0]*W, [0]*W
        for tick in range(start, ticks): ron[tick % W], rof[tick % W] = int(on[tick, node]), int(off[tick, node])
        state.append({'on': int(on[-1, node]), 'off': int(off[-1, node]), 'ron': ron, 'rof': rof, 'so': int(sums[0][-1, node]), 'sf': int(sums[1][-1, node]), 'ao': int(ages[0][-1, node]), 'af': int(ages[1][-1, node]), 'idx': ticks % W, 'pending': sum(1 << (source % W) for source in pending_sets[node])})
    req(final == pending.ring.final_bytes(state), 'all 31 final states')
    remaining = sorted((node, offset+source, int(on[source, node]), int(off[source, node])) for node in range(N) for source in pending_sets[node])
    return jobs, {'all_C_jobs_exact': True, 'jobs': len(jobs), 'reports': len(delivered), 'expiries': len(expired), 'remaining_records': len(remaining), 'remaining_records_sha256': sha(json.dumps(remaining, separators=(',', ':')).encode()), 'canonical_delivery_sha256': sha(b''.join(delivered)), 'actual_slot_tests': len(delivered), 'actual_content_checks': 0, 'preferred_selections': 0, 'all_31_final_states_and_next_clock_exact': True}
