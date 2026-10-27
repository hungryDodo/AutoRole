#!/usr/bin/env python3
"""Retain one serial, resource-bounded CASAS test or experimental command."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'scripts/data'))
import audit_sensorscope_metadata as resources


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('name'); p.add_argument('command', nargs=argparse.REMAINDER); args = p.parse_args()
    if not args.name.replace('_', '').replace('-', '').isalnum(): raise ValueError('safe stage name required')
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command: raise ValueError('command required')
    out = ROOT/'outputs/p1r_activity/casas_local_history_v1/executions'/args.name
    out.mkdir(parents=True, exist_ok=False)
    report = {'command': command, 'cwd': str(ROOT), 'complete': False,
        'launcher_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
    paths = ['configs/tasks/casas_local_history_v1.yaml', 'scripts/data/run_casas_local_history.py',
             'scripts/data/casas_local_c_parity.py', 'scripts/evidence/run_casas_stage.py',
             'src/autorole/models/convex_activity.py', 'src/autorole/models/int8_linear.py',
             'src/autorole/models/int8_head.c', 'src/autorole/models/casas_node.c',
             'src/autorole/data/casas_context.py', 'src/autorole/data/casas_direct.py']
    paths += [str(f.relative_to(ROOT)) for f in sorted((ROOT/'tests').glob('test_casas*.py'))]
    paths += ['tests/test_multiclass_models.py', 'tests/test_convex_activity.py', 'tests/test_int8_linear.py']
    snapshot = {p: (ROOT/p).read_text() for p in paths if (ROOT/p).is_file()}
    with (out/'sources.json.gz').open('xb') as f: f.write(gzip.compress(json.dumps(snapshot, sort_keys=True).encode(), mtime=0))
    started = time.monotonic()
    try:
        resources.establish_resources(); report['prelaunch'] = resources.resource_gate()
        with (out/'stdout.log').open('xb') as stdout, (out/'stderr.log').open('xb') as stderr:
            result = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, timeout=25)
        report.update(returncode=result.returncode, complete=result.returncode == 0)
    except Exception as error: report['terminal_error'] = type(error).__name__+': '+str(error)
    report.update(elapsed_seconds=time.monotonic()-started, child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    report['artifacts'] = [{'path': str(f), 'size_bytes': f.stat().st_size, 'sha256': hashlib.sha256(f.read_bytes()).hexdigest()} for f in sorted(out.iterdir())]
    if sum(f.stat().st_size for f in out.iterdir()) > 8<<20: report.update(complete=False, terminal_error='OutputBudgetExceeded')
    with (out/'result.json').open('x') as f: json.dump(report, f, sort_keys=True, indent=2); f.write('\n')
    print(json.dumps(report, sort_keys=True))
    return 0 if report['complete'] else 1


if __name__ == '__main__': raise SystemExit(main())
