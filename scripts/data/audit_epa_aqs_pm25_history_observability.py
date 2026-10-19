#!/usr/bin/env python3
"""Bounded cost and native fixed-origin certificate audit, not a new controller."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).resolve().parent)]
import run_epa_aqs_pm25_estimator_control as runner
import run_epa_aqs_pm25_periodic_frontier as frontier
import run_epa_aqs_pm25_task_loss_factorial as guard
from audit_epa_aqs_pm25_native_windows import _desktop_ready
from autorole.data.epa_aqs_pm25_partial_history import rolling_truth
from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs, json_value
from autorole.data.epa_aqs_pm25_partial_history_metrics import paired_episode_comparison
from autorole.data.epa_aqs_pm25_history_observability import budget_bounds, evaluate_certificate_policy

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_history_observability.yaml'
CONFIG_SHA = '834edecf2c5612b1c53ba32f4db7c09f1726d2b1a640797c85d6f79ec8e2d424'
PARENT_SHA = 'd910573024ce889ba72b165c73f9afb0e62b64069d1e1ed5873ebb372156016a'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 90, 1024**3
MATRIX = (('fit_static', 4), ('public_periodic', 2), ('public_periodic', 4))


def _config():
    raw = CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError('frozen history observability design changed')
    design = yaml.safe_load(raw)
    if (design['schema'] != 'autorole.epa_history_observability.v1'
            or design['parent']['sha256'] != PARENT_SHA
            or hashlib.sha256((ROOT/design['parent']['config']).read_bytes()).hexdigest()
               != design['parent']['config_sha256']):
        raise ValueError('history observability parent identity changed')
    return design


def _parent(design):
    raw = (ROOT/design['parent']['artifact']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != PARENT_SHA:
        raise ValueError('native parent artifact changed')
    return json.loads(raw)


def _rows(trace, subset, offset, *, field):
    rows = []
    for policy, budget in MATRIX:
        row = evaluate_certificate_policy(trace, budget=budget, policy=policy,
            static_nodes=tuple(subset) if policy == 'fit_static' else None, offset=offset)
        row.update({'field': field, 'budget': budget,
                    'policy': f'{policy}_certificate_K{budget}'})
        if row['attempts'] != budget*len(trace.values) or row['false_alarm_hours'] != 0:
            raise ValueError('certificate cost or false-positive integrity failure')
        rows.append(row)
    return rows


def _benchmark():
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    data = _synthetic_annual(2022)
    rows = _rows(data, (0, 1, 2, 3), 0, field='source_free')
    return {'source_free': True, 'hours': 8760, 'nodes': 11, 'rows': len(rows),
            'attempts': [r['attempts'] for r in rows], 'false_certificates': 0,
            'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}


def _stage(stage, key, directory, data_root):
    design = _config()
    if stage == 'benchmark':
        return _benchmark()
    if stage == 'extract':
        if key not in ('2022', '2023'):
            raise ValueError('held or unneeded source year')
        return frontier.stage_work('extract', key, directory, data_root)
    if stage != 'evaluate' or key not in {s['id'] for s in field_specs()}:
        raise ValueError('unknown certificate field or stage')
    parent = _parent(design)
    spec = next(s for s in field_specs() if s['id'] == key)
    trace = frontier.load_trace(directory/f'{spec["evaluation_deployment"]}_{spec["evaluation_year"]}.npz')
    details = parent['fields'][key]
    if (trace.deployment != spec['evaluation_deployment'] or trace.year != spec['evaluation_year']
            or len(trace.values) != 8760 or trace.node_ids != tuple(details['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, details['coordinates_lat_lon'])):
        raise ValueError('native fixed-origin identity changed')
    truth = rolling_truth(trace)
    if (not np.array_equal(truth.field_event, details['field_event'])
            or not np.array_equal(truth.field_valid, details['field_valid'])):
        raise ValueError('frozen global event or validity changed')
    plan = parent['fits'][f'{spec["fit_deployment"]}_{spec["fit_year"]}']
    subset = plan['selection']['static_nodes']
    if len(subset) != 4 or len(set(subset)) != 4 or any(not 0 <= n < len(trace.node_ids) for n in subset):
        raise ValueError('frozen static K4 subset changed')
    rows = _rows(trace, subset, details['offset'], field=key)
    references = {p: next(r for r in parent['rows'] if r['field'] == key and r['policy'] == p)
                  for p in ('fit_static', 'public_periodic')}
    for row, policy in ((rows[0], 'fit_static'), (rows[2], 'public_periodic')):
        if (row['attempted_node_bitmasks'] != references[policy]['attempted_node_bitmasks']
                or row['successes'] != references[policy]['successes']):
            raise ValueError('native certificate changed matched parent acquisition')
    contrasts = [paired_episode_comparison(rows[0], r, field=key, base_seed=2026101902)
                 for r in references.values()]
    return {'field': key, 'node_ids': trace.node_ids, 'coordinates_lat_lon': trace.coordinates_lat_lon,
            'fixed_static_nodes': subset, 'rows': rows, 'contrasts': contrasts,
            'parent_task_and_K4_acquisitions_reproduced': True,
            'preserves_periodic_K4_detection_count': rows[0]['episodes']['detected_within6h']
                >= references['public_periodic']['episodes']['detected_within6h']}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('benchmark', 'extract', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    design = _config()
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker temporary/result paths required')
        runner._worker_limits()
        if any(os.environ.get(k) != '1' for k in guard.THREADS):
            raise RuntimeError('one numerical thread required')
        _desktop_ready()
        value = _stage(args.worker_stage, args.key, Path(args.temporary), args.data_root)
        value['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
        guard._exclusive(Path(args.worker_result), json_value(value))
        return 0
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_native': False, 'opens_parent': False,
                          'writes_output': False, 'rows': 12, 'stage_seconds': 25, 'total_seconds': 90}))
        return 0
    if runner._numerical_dirty():
        raise RuntimeError('commit numerical implementation before native audit')
    if any(os.environ.get(k) != '1' for k in guard.THREADS):
        raise RuntimeError('one numerical thread required')
    _desktop_ready()
    launch, started = guard._state(), time.monotonic()
    output = guard._output_path(design)
    costs, fields, active = [], {}, None
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-history-observability-') as temporary:
            directory = Path(temporary)
            def run(stage, key=''):
                nonlocal active
                active = {'stage': stage, 'key': key}
                _desktop_ready()
                remaining = TOTAL_SECONDS-(time.monotonic()-started)
                if remaining <= 0:
                    raise TimeoutError('history audit total budget exhausted')
                target = directory/f'{stage}_{key}.json'
                command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable,
                    str(Path(__file__).resolve()), '--worker-stage', stage, '--key', key,
                    '--temporary', str(directory), '--data-root', args.data_root, '--worker-result', str(target)]
                elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
                result = json.loads(target.read_text())
                peak = max(peak, result.pop('worker_peak_rss_bytes'))
                costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
                print(json.dumps(costs[-1]), flush=True)
                return result
            gate = run('benchmark')
            if gate != {'source_free': True, 'hours': 8760, 'nodes': 11, 'rows': 3,
                        'attempts': [35040, 17520, 35040], 'false_certificates': 0,
                        'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}:
                raise ValueError('source-free certificate gate failed before native loading')
            for year in ('2022', '2023'):
                run('extract', year)
            for spec in field_specs():
                fields[spec['id']] = run('evaluate', spec['id'])
        if (len(fields) != 4 or sum(len(f['rows']) for f in fields.values()) != 12
                or sum(len(f['contrasts']) for f in fields.values()) != 8):
            raise ValueError('complete certificate matrix required')
        if guard._state() != launch or time.monotonic()-started > TOTAL_SECONDS:
            raise RuntimeError('repository changed or history audit exceeded budget')
        _config()
        result = {'id': design['id'], 'parent': design['parent'], 'fields': fields,
            'cost_bounds': [budget_bounds(n, k) for n in (7, 8, 11) for k in (2, 4)],
            'source_free_gate': gate, 'decision': ('FIXED_ORIGIN_CERTIFICATE_PRESERVES_COUNTS_ONLY'
                if all(f['preserves_periodic_K4_detection_count'] for f in fields.values()) else
                'FIXED_ORIGIN_CERTIFICATES_DO_NOT_REPLACE_FULLFIELD_MONITORING'),
            'boundaries': {'consumed_development': True, 'new_fitting': False, 'held_values_opened': False,
                'role_gain': False, 'measured_energy': False, 'radio_measured': False,
                'ideal_truthful_delivery_only': True, 'nonalarm_is_observed_negative': False,
                'sensor_origin_handover': False, 'compute_handover_tested': False,
                'eligibility_18_is_exact_truth': False, 'fresh_confirmation': False},
            'provenance': {'commit': launch['commit'], 'config_sha256': CONFIG_SHA,
                'command': [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
                'launch_state': launch, 'wall_time_seconds': time.monotonic()-started, 'stages': costs,
                'workers': 1, 'numerical_threads': 1, 'stage_cap_seconds': 25,
                'total_cap_seconds': 90, 'address_space_cap_bytes': BYTES}}
        guard._exclusive(output, json_value(result))
    except Exception as error:
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{time.time_ns()}.json')})
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE',
            'commit': launch['commit'], 'config_sha256': CONFIG_SHA, 'failed_stage': active,
            'error': str(error), 'error_type': type(error).__name__, 'partial_fields': fields,
            'stages': costs, 'wall_time_seconds': time.monotonic()-started})
        raise
    print(json.dumps({'output': str(output), 'decision': result['decision']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
