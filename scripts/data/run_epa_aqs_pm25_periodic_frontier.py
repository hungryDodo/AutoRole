#!/usr/bin/env python3
"""One serial, desktop-bounded periodic quality/cost probe; no new model fitting."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_epa_aqs_pm25_task_loss_factorial as guard
from audit_epa_aqs_pm25_native_windows import _desktop_ready
from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs, json_value
from autorole.data.epa_aqs_pm25_periodic_frontier import (
    assemble_frontier, calibrate_budget, calibrate_frontier_plan, evaluate_frontier_field,
)
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_periodic_cost_frontier.yaml'
CONFIG_SHA = '115b49bd0c569511d371565bdb6309401e5b2159d0c286cb824506087c454538'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 100, 1024 ** 3


def config():
    raw = CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError('frozen frontier design changed')
    design = yaml.safe_load(raw)
    parent = design['parent']
    if hashlib.sha256((ROOT / parent['config']).read_bytes()).hexdigest() != parent['config_sha256']:
        raise ValueError('parent design changed')
    return design


def parent_result(design):
    payload = (ROOT / design['parent']['artifact']).read_bytes()
    if hashlib.sha256(payload).hexdigest() != design['parent']['sha256']:
        raise ValueError('parent result changed')
    return json.loads(payload)


def save_trace(path, trace):
    """Lossless process transport in a private temporary directory, not a data release."""
    metadata = {'deployment': trace.deployment, 'year': trace.year, 'node_ids': trace.node_ids,
                'timestamps_gmt': [stamp.isoformat() for stamp in trace.timestamps_gmt],
                'audit': trace.audit}
    with path.open('xb') as stream:
        np.savez(stream, metadata=json.dumps(metadata), values=trace.values,
                 observed=trace.observed, qualifiers=trace.qualifiers, coordinates=trace.coordinates_lat_lon)


def load_trace(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'metadata', 'values', 'observed', 'qualifiers', 'coordinates'}:
            raise ValueError('temporary trace schema changed')
        meta = json.loads(str(data['metadata']))
        return EPAAQSFieldTrace(meta['deployment'], meta['year'],
            tuple(datetime.fromisoformat(stamp) for stamp in meta['timestamps_gmt']),
            tuple(meta['node_ids']), _readonly(data['coordinates']), _readonly(data['values']),
            _readonly(data['observed']), _readonly(data['qualifiers']), meta['audit'])


def benchmark():
    from dataclasses import asdict
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    # No static-subset search or annual model fitting: the same frozen-prior API is exercised.
    data = _synthetic_annual(2022)
    calibration = _synthetic_annual(2021)
    start = 5832  # Longest calibration suffix in the native parent matrix.
    calibration = replace(calibration, timestamps_gmt=calibration.timestamps_gmt[start:],
        values=_readonly(calibration.values[start:]), observed=_readonly(calibration.observed[start:]),
        qualifiers=_readonly(calibration.qualifiers[start:]))
    model = GaussianWindowModel(np.full(11, 14.), np.eye(11) * 32, .95)
    plan = {'model': asdict(model), 'offset': 0, 'fit_id': 'synthetic',
            'calibration': {str(k): calibrate_budget(calibration, model, k) for k in (1, 2, 4)}}
    result = evaluate_frontier_field(data, plan, field='synthetic', reference=None)
    return {'source_free': True, 'hours': 8760, 'nodes': 11, 'calibration_hours': len(calibration.values),
            'rows': len(result['rows']), 'comparisons': len(result['comparisons']),
            'attempts': [row['attempts'] for row in result['rows']],
            'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}


def stage_work(stage, key, directory, data_root):
    design = config()
    if stage == 'benchmark':
        return benchmark()
    parent = parent_result(design)
    if stage == 'extract':
        from autorole.data.epa_aqs_pm25_development import load_boundary, load_development_fields
        if key not in ('2021', '2022', '2023'):
            raise ValueError('held or unknown extraction year')
        traces = load_development_fields(load_boundary(), root=data_root, years=(int(key),))
        _desktop_ready()
        retained = []
        for (deployment, year), trace in traces.items():
            identity = f'{deployment}_{year}'
            if identity not in parent['source_provenance']:
                continue
            if trace.audit['archive_sha256'] != parent['source_provenance'][identity]['archive_sha256']:
                raise ValueError('source archive differs from parent')
            save_trace(directory / f'{identity}.npz', trace)
            retained.append(identity)
        return {'trace_ids': retained}
    if stage == 'calibrate':
        old = parent['fits'][key]
        return json_value(calibrate_frontier_plan(load_trace(directory / f'{key}.npz'), old))
    if stage == 'evaluate':
        spec = next(spec for spec in field_specs() if spec['id'] == key)
        trace = load_trace(directory / f'{spec["evaluation_deployment"]}_{spec["evaluation_year"]}.npz')
        fit_id = f'{spec["fit_deployment"]}_{spec["fit_year"]}'
        plan = json.loads((directory / f'calibrate_{fit_id}.json').read_text())
        details = parent['fields'][key]
        if (len(trace.values) != 8760 or trace.node_ids != tuple(details['node_ids'])
                or not np.array_equal(trace.coordinates_lat_lon, details['coordinates_lat_lon'])):
            raise ValueError('evaluation trace identity changed')
        reference = next(row for row in parent['rows'] if row['field'] == key and row['policy'] == 'public_periodic')
        return evaluate_frontier_field(trace, plan, field=key, reference=reference)
    raise ValueError('unknown frontier stage')


def worker_limits():
    resource.setrlimit(resource.RLIMIT_AS, (BYTES, BYTES))
    inherited = resource.getrlimit(resource.RLIMIT_CPU)[1]
    cpu = STAGE_SECONDS if inherited == resource.RLIM_INFINITY else min(STAGE_SECONDS, inherited)
    # A late stage may inherit a tighter remaining-total-budget limit; never raise it.
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
    signal.alarm(cpu)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('benchmark', 'extract', 'calibrate', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    design = config()
    if args.worker_stage:
        worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('frontier worker requires one numerical thread')
        _desktop_ready()
        result = stage_work(args.worker_stage, args.key, Path(args.temporary), args.data_root)
        result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        guard._exclusive(Path(args.worker_result), json_value(result))
        return 0
    if not args.actual:
        print(json.dumps({'opens_native': False, 'writes_output': False, 'budgets': [1, 2, 4],
                          'stage_seconds': STAGE_SECONDS, 'total_seconds': TOTAL_SECONDS, 'memory_bytes': BYTES}))
        return 0
    launch = guard._state()
    if launch['tracked_diff']:
        raise RuntimeError('commit frozen implementation before frontier run')
    output = guard._output_path(design)
    parent = parent_result(design)
    _desktop_ready()
    costs, plans, fields = [], {}, {}
    active_stage = None
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-periodic-frontier-') as temporary:
            directory = Path(temporary)
            def run(stage, key=''):
                nonlocal active_stage
                active_stage = {'stage': stage, 'key': key}
                _desktop_ready()
                remaining = TOTAL_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError('total frontier pilot cost exhausted')
                result_path = directory / f'{stage}_{key}.json'
                seconds = min(STAGE_SECONDS, remaining)
                elapsed, peak = guard._run(['nice', '-n', '19', 'ionice', '-c', '3', sys.executable,
                    str(Path(__file__).resolve()), '--worker-stage', stage, '--key', key,
                    '--temporary', str(directory), '--data-root', args.data_root,
                    '--worker-result', str(result_path)], seconds, BYTES)
                result = json.loads(result_path.read_text())
                peak = max(peak, result.pop('worker_peak_rss_bytes'))
                costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
                print(json.dumps(costs[-1]), flush=True)
                return result
            gate = run('benchmark')
            if (gate['decision'] != 'SOURCE_FREE_RESOURCE_GATE_ONLY' or gate['rows'] != 3
                    or gate['comparisons'] != 2 or gate['attempts'] != [8760, 17520, 35040]):
                raise ValueError('full annual production resource gate failed')
            for year in (2021, 2022, 2023):
                run('extract', str(year))
            for identity in parent['fits']:
                plans[identity] = run('calibrate', identity)
            for spec in field_specs():
                fields[spec['id']] = run('evaluate', spec['id'])
        result = assemble_frontier(fields, plans)
        total = time.monotonic() - started
        if total > TOTAL_SECONDS:
            raise TimeoutError('total frontier pilot cost exhausted before publication')
        if guard._state() != launch:
            raise RuntimeError('repository changed during frontier run')
        config()
        result.update({'id': design['id'], 'parent': design['parent'], 'source_free_gate': gate,
            'provenance': {'commit': launch['commit'], 'config_sha256': CONFIG_SHA, 'stages': costs,
                'wall_time_seconds': total, 'stage_cap_seconds': STAGE_SECONDS,
                'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES,
                'workers': 1, 'numerical_threads': 1}})
        guard._exclusive(output, result)
        print(json.dumps({'output': str(output), 'decision': result['decision'], 'seconds': total}))
    except Exception as error:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{stamp}.json')})
        guard._exclusive(failure, {'status': 'FAILED_FRONTIER_EXECUTION_NOT_SCIENTIFIC_NEGATIVE',
            'commit': launch['commit'], 'config_sha256': CONFIG_SHA, 'error_type': type(error).__name__,
            'error': str(error), 'failed_stage': active_stage, 'elapsed_seconds': time.monotonic() - started,
            'stage_cap_seconds': STAGE_SECONDS, 'total_cap_seconds': TOTAL_SECONDS,
            'address_space_cap_bytes': BYTES, 'completed_stages': costs,
            'partial_fits': plans, 'partial_fields': fields})
        raise
    return 0


if __name__ == '__main__':
    main()
