"""C sender execution and a source-set oracle for the content-priority probe."""
from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import run_casas_queue_ring as ring

ROOT = ring.ROOT
CFILE = ROOT/'src/autorole/data/casas_pendingrecord.c'
POLICIES = ('lifo', 'newest_on', 'newest_off')
N, W = 31, 30


def req(ok, message):
    if not ok:
        raise ValueError(message)


def sha(value):
    return hashlib.sha256(value).hexdigest()


def parse(records):
    """Strip scratch work diagnostics, then reuse the frozen typed-record parser."""
    clean = bytearray()
    work = []
    p = 0
    while p < len(records):
        kind = records[p]
        if kind == 0:
            req(p+25 <= len(records), 'job header truncated')
            size = records[p+24]
            req(size in (0, 6, 9) and p+28+size <= len(records), 'job payload truncated')
            end = p+25+size
            clean.extend(records[p:end])
            row = tuple(records[end:end+3])
            req(row[0] <= 30 and row[1] <= 30 and row[2] <= 1, 'scratch work range')
            work.append(row)
            p = end+3
        elif kind == 1:
            req(p+14 <= len(records), 'expiry truncated')
            clean.extend(records[p:p+14])
            p += 14
        elif kind == 2:
            req(p+1+N*139+4 == len(records), 'terminal record length')
            clean.extend(records[p:])
            p = len(records)
        else:
            raise ValueError('record type')
    jobs, expired, final, next_tick = ring.parse(bytes(clean))
    req(len(jobs) == len(work), 'scratch job count')
    return [(*job, *cost) for job, cost in zip(jobs, work)], expired, final, next_tick


def execute(on, off, policy, offset, out):
    req(policy in POLICIES, 'sender policy')
    interleaved = np.empty((len(on), N, 2), '<u2')
    interleaved[:, :, 0], interleaved[:, :, 1] = on, off
    payload = interleaved.tobytes()
    (out/'stdin.u16le.gz').write_bytes(gzip.compress(payload, mtime=0))
    with tempfile.TemporaryDirectory() as temporary:
        exe = Path(temporary)/'pendingrecord'
        command = ['gcc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', str(CFILE), '-o', str(exe),
                   '-DPENDING_RULE='+str(POLICIES.index(policy)), '-DSOURCE_TICK_OFFSET='+str(offset)+'u']
        build = subprocess.run(command, capture_output=True, timeout=8)
        (out/'compiler.stderr.gz').write_bytes(gzip.compress(build.stderr, mtime=0))
        metadata = {'command': command, 'returncode': build.returncode,
                    'version': subprocess.run(['gcc', '--version'], capture_output=True, timeout=8).stdout.decode(),
                    'stdin_sha256': sha(payload), 'compiler_stderr_sha256': sha(build.stderr)}
        (out/'compiler.json').write_text(json.dumps(metadata, sort_keys=True, indent=2)+'\n')
        req(build.returncode == 0, 'C compilation failed: '+build.stderr.decode(errors='replace'))
        metadata['executable_sha256'] = sha(exe.read_bytes())
        result = subprocess.run([str(exe), '--layout'], capture_output=True, timeout=8)
        req(result.returncode == 0, 'C layout execution')
        layout = json.loads(result.stdout)
        req(layout['node_payload_bytes'] == 139 and layout['charged_payload_bytes'] == 143 and
            layout['charged_host_bytes'] <= 247, 'complete C private state allowance')
        run = subprocess.run([str(exe)], input=payload, capture_output=True, timeout=8)
        (out/'stdout.records.gz').write_bytes(gzip.compress(run.stdout, mtime=0))
        (out/'runtime.stderr.gz').write_bytes(gzip.compress(run.stderr, mtime=0))
        metadata.update(stdout_sha256=sha(run.stdout), runtime_returncode=run.returncode)
        (out/'compiler.json').write_text(json.dumps(metadata, sort_keys=True, indent=2)+'\n')
        req(run.returncode == 0, 'C runtime failed: '+run.stderr.decode(errors='replace'))
    return run.stdout, layout, metadata


def verify(on, off, offset, policy, records):
    """Independent timestamp sets, cumulative sums and last-hit histories."""
    jobs, expired, final, next_tick = parse(records)
    ticks = len(on)
    req(len(jobs) == 2*ticks and next_tick == offset+ticks, 'all public job clocks')
    sums, ages = [], []
    clock = np.arange(ticks)[:, None]
    for values in (on, off):
        cumulative = np.cumsum(values, axis=0, dtype=np.uint64)
        sums.append((cumulative-np.vstack((np.zeros((min(W, ticks), N), np.uint64), cumulative[:-W]))[:ticks]).astype(np.uint32))
        ages.append(np.minimum(clock-np.maximum.accumulate(np.where(values > 0, clock, -W), axis=0), W).astype(np.uint8))
    pending = [set() for _ in range(N)]
    job_index = expiry_index = slot_tests = content_checks = preferred = peak = 0
    delivered = []
    for t in range(ticks):
        old = t-W
        if old >= 0:
            for n in range(N):
                if old in pending[n]:
                    want = (n, offset+old, int(on[old, n]), int(off[old, n]), offset+t)
                    req(expiry_index < len(expired) and expired[expiry_index] == want, 'source-set expiry')
                    expiry_index += 1
                    pending[n].remove(old)
        for n in range(N):
            if on[t, n] or off[t, n]:
                pending[n].add(t)
            peak = max(peak, len(pending[n]))
        for n in sorted((2*((offset+t) % N) % N, (2*((offset+t) % N)+1) % N)):
            choices = pending[n]
            work = (0, 0, 0)
            blob = b''
            if choices:
                source = max(choices)
                if policy == 'lifo':
                    work = (t-source+1, 0, 0)
                else:
                    values = on if policy == 'newest_on' else off
                    candidates = [s for s in choices if values[s, n] > 0]
                    if candidates:
                        source = max(candidates)
                        work = (t-source+1, sum(s >= source for s in choices), 1)
                    else:
                        work = (W, len(choices), 0)
                blob = ring.raw(n, offset+source, int(on[source, n]), int(off[source, n]))
                choices.remove(source)
                delivered.append((t, n, offset+source, blob))
            got = jobs[job_index]
            job_index += 1
            bits = sum(1 << (s % W) for s in choices)
            expected = (n, offset+t, int(on[t, n]), int(off[t, n]), int(ages[0][t, n]),
                        int(ages[1][t, n]), int(sums[0][t, n]), int(sums[1][t, n]), bits, blob, *work)
            req(got == expected, 'source-set packet, selected state or actual work mismatch')
            slot_tests += work[0]
            content_checks += work[1]
            preferred += work[2]
    req(job_index == len(jobs) and expiry_index == len(expired), 'record exhaustion')
    state = []
    start = max(0, ticks-W)
    for n in range(N):
        ron, rof = [0]*W, [0]*W
        for t in range(start, ticks):
            ron[t % W], rof[t % W] = int(on[t, n]), int(off[t, n])
        state.append({'on': int(on[-1, n]), 'off': int(off[-1, n]), 'ron': ron, 'rof': rof,
                      'so': int(sums[0][-1, n]), 'sf': int(sums[1][-1, n]),
                      'ao': int(ages[0][-1, n]), 'af': int(ages[1][-1, n]), 'idx': ticks % W,
                      'pending': sum(1 << (s % W) for s in pending[n])})
    req(final == ring.final_bytes(state), 'all 31 final C rings, sums, ages, indices and pending masks')
    remaining = sorted((n, offset+s, int(on[s, n]), int(off[s, n])) for n in range(N) for s in pending[n])
    return jobs, {'all_C_jobs_exact': True, 'jobs': len(jobs), 'reports': len(delivered),
                  'expiries': len(expired), 'queue_peak': peak, 'remaining_records': len(remaining),
                  'remaining_records_sha256': sha(json.dumps(remaining, separators=(',', ':')).encode()),
                  'canonical_delivery_sha256': sha(b''.join(x[3] for x in delivered)),
                  'actual_slot_tests': slot_tests, 'actual_content_checks': content_checks,
                  'preferred_selections': preferred, 'all_31_final_states_and_next_clock_exact': True}
