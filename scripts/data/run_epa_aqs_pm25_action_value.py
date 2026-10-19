#!/usr/bin/env python3
"""Bounded hindsight action-value screen over frozen EPA training prefixes."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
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
import run_epa_aqs_pm25_estimator_control as estimator
import run_epa_aqs_pm25_periodic_frontier as frontier
import run_epa_aqs_pm25_task_loss_factorial as guard
from audit_epa_aqs_pm25_native_windows import _desktop_ready
from autorole.data.epa_aqs_pm25_estimator_control import calibration_slice

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_action_value.yaml'
CONFIG_SHA = '63564ef004964906f5fe52c42455c6074512cede8b74e24ced5cca3168ae804a'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 120, 1024 ** 3
YEARS, BUDGETS = ('2021', '2022'), (2, 4)


def _config():
    raw = CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError('frozen action-value design changed')
    design = yaml.safe_load(raw)
    if (design.get('schema') != 'autorole.epa_action_value.v1'
            or not {'fit_ids', 'budgets', 'source_years', 'excluded'} <= set(design.get('scope', {}))):
        raise ValueError('frozen action-value design scope changed')
    parent = design['parent']
    if hashlib.sha256((ROOT / parent['config']).read_bytes()).hexdigest() != parent['config_sha256']:
        raise ValueError('frozen action-value parent config changed')
    return design


def _parent(design):
    raw = (ROOT / design['parent']['artifact']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != design['parent']['sha256']:
        raise ValueError('frozen action-value parent changed')
    return json.loads(raw)


def _parts(key, fits):
    values = key.split(':')
    if len(values) != 2 or values[0] not in fits or values[1] not in {'2', '4'}:
        raise ValueError('worker key outside frozen action-value matrix')
    return values[0], int(values[1])


def _compact_fit(entry, budget):
    calibration = entry['control_calibrations'][str(budget)]
    return {key: entry[key] for key in ('model', 'node_ids', 'coordinates_lat_lon', 'offset',
            'fit_id', 'training_hours', 'calibration_hours', 'calibration_start_month')} | {
        'full_weight': calibration['static_fit']['full_weight'],
        'threshold': calibration['arms']['static_mixture']['threshold']}


def _synthetic_trace():
    from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
    from autorole.data.epa_aqs_pm25_paid_history import _readonly
    rng, hours, nodes = np.random.default_rng(2026101901), 5832, 11
    covariance = (.8 * np.ones((nodes, nodes)) + .2 * np.eye(nodes)) * 32
    values = rng.multivariate_normal(np.full(nodes, 14.), covariance, size=hours)
    observed = np.ones((hours, nodes), dtype=bool)
    start = datetime(2021, 1, 1, tzinfo=timezone.utc)
    return EPAAQSFieldTrace('synthetic', 2021,
        tuple(start + timedelta(hours=h) for h in range(hours)),
        tuple(f'synthetic-{i}' for i in range(nodes)),
        _readonly(np.column_stack((np.arange(nodes) * .01, np.arange(nodes) * .02))),
        _readonly(values), _readonly(observed), _readonly(np.full(values.shape, '', dtype='<U1')),
        {'source_free': True})


def _gate():
    from autorole.data.epa_aqs_pm25_action_value import sample_action_values
    from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
    result = sample_action_values(_synthetic_trace(), GaussianWindowModel(np.full(11, 14.),
        (.8 * np.ones((11, 11)) + .2 * np.eye(11)) * 32, .95), budget=4,
        full_weight=.5, threshold=15., count=48)
    arms = result.get('arms', {})
    if (len(result.get('decision_hours', ())) != 48 or set(arms) != {
            'public_periodic', 'variance', 'threshold_brier'}
            or any(len(arms[name].get('attempted', ())) != 48
                   or set(arms[name].get('future_attempt_counts', ())) != {24 * 4}
                   or not np.isfinite(np.asarray(arms[name].get('scores'), dtype=float)).all()
                   or not np.isfinite(np.asarray(arms[name].get('means'), dtype=float)).all()
                   for name in arms)
            ):
        raise ValueError('source-free action-value gate failed')
    return {'source_free': True, 'hours': 5832, 'nodes': 11, 'budget': 4,
            'decisions': 48, 'arms': 3, 'attempts_per_branch': 24 * 4,
            'attempts_per_arm': 24 * 4 * 48,
            'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}


def _stage(stage, key, directory, data_root):
    design = _config()
    if stage == 'gate':
        if key:
            raise ValueError('source-free gate takes no key')
        return _gate()
    if stage == 'extract':
        if key not in YEARS:
            raise ValueError('held or unknown extraction year')
        return frontier.stage_work('extract', key, directory, data_root)
    if stage != 'evaluate':
        raise ValueError('unknown action-value worker stage')
    fit_id, budget = _parts(key, set(design['scope']['fit_ids']))
    if fit_id not in set(design['scope']['fit_ids']) or budget not in BUDGETS:
        raise ValueError('fit or budget outside action-value scope')
    compact = json.loads((directory / 'compact.json').read_text())
    plan = compact[fit_id][str(budget)]
    trace = frontier.load_trace(directory / f'{fit_id}.npz')
    if (len(trace.values) != 8760 or f'{trace.deployment}_{trace.year}' != fit_id
            or trace.node_ids != tuple(plan['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, plan['coordinates_lat_lon'])):
        raise ValueError('fit trace identity changed')
    # Reuse this validator for the frozen calendar cut, then prevent suffix leakage.
    calibration_slice(trace, plan)
    prefix = replace(trace, timestamps_gmt=trace.timestamps_gmt[:plan['training_hours']],
        values=trace.values[:plan['training_hours']], observed=trace.observed[:plan['training_hours']],
        qualifiers=trace.qualifiers[:plan['training_hours']])
    from autorole.data.epa_aqs_pm25_action_value import sample_action_values
    from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
    return sample_action_values(prefix, GaussianWindowModel(**plan['model']), budget=budget,
        full_weight=plan['full_weight'], threshold=plan['threshold'], count=48)


def _run_stage(stage, key, directory, data_root, started, costs):
    _desktop_ready()
    remaining = TOTAL_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('action-value campaign budget exhausted')
    result_path = directory / f'{stage}_{key.replace(":", "_") or "gate"}.json'
    command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable, str(Path(__file__).resolve()),
        '--worker-stage', stage, '--key', key, '--temporary', str(directory), '--data-root', data_root,
        '--worker-result', str(result_path)]
    elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
    result = json.loads(result_path.read_text())
    peak = max(peak, int(result.pop('worker_peak_rss_bytes')))
    costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
    print(json.dumps(costs[-1]), flush=True)
    return result


def _gate_valid(gate):
    return (gate.get('source_free') is True and gate.get('hours') == 5832 and gate.get('nodes') == 11
            and gate.get('budget') == 4 and gate.get('decisions') == 48 and gate.get('arms') == 3
            and gate.get('attempts_per_branch') == 24 * 4
            and gate.get('attempts_per_arm') == 24 * 4 * 48
            and gate.get('decision') == 'SOURCE_FREE_RESOURCE_GATE_ONLY')


def _cells_valid(cells):
    expected = {f'{fit}:K{budget}' for fit in _config()['scope']['fit_ids'] for budget in BUDGETS}
    if set(cells) != expected:
        return False
    for key, cell in cells.items():
        arms = cell.get('arms', {})
        if (len(cell.get('decision_hours', ())) != 48 or set(arms) != {
                'public_periodic', 'variance', 'threshold_brier'}
                or len(cell.get('event', ())) != 48 or len(cell.get('valid', ())) != 48):
            return False
        budget = int(key.rsplit('K', 1)[1])
        if any(len(arms[name].get('pareto_win', ())) != 48
               or set(arms[name].get('future_attempt_counts', ())) != {24 * budget} for name in arms):
            return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('gate', 'extract', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    design = _config()
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker temporary and result paths are required')
        frontier.worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('action-value worker requires one numerical thread')
        _desktop_ready()
        result = _stage(args.worker_stage, args.key, Path(args.temporary), args.data_root)
        result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        from autorole.data.epa_aqs_pm25_partial_history_evaluator import json_value
        guard._exclusive(Path(args.worker_result), json_value(result))
        return 0
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_source': False, 'opens_parent_results': False,
            'writes_output': False, 'decisions': 48, 'cells': 6, 'stage_seconds': STAGE_SECONDS,
            'total_seconds': TOTAL_SECONDS, 'memory_bytes': BYTES}))
        return 0
    if estimator._numerical_dirty():
        raise RuntimeError('commit numerical implementation/config/script changes before a timed run')
    launch, output, costs, cells, active = guard._state(), guard._output_path(design), [], {}, None
    started = time.monotonic()
    try:
        _desktop_ready()
        with tempfile.TemporaryDirectory(prefix='autorole-action-value-') as temporary:
            directory = Path(temporary)
            def run(stage, key=''):
                nonlocal active
                active = {'stage': stage, 'key': key}
                return _run_stage(stage, key, directory, args.data_root, started, costs)
            gate = run('gate')
            if not _gate_valid(gate):
                raise ValueError('source-free action-value gate failed before native extraction')
            # The large parent is verified and opened once; children only receive this private minimum.
            parent = _parent(design)
            compact = {fit: {str(k): _compact_fit(parent['fits'][fit], k) for k in BUDGETS}
                       for fit in design['scope']['fit_ids']}
            from autorole.data.epa_aqs_pm25_partial_history_evaluator import json_value
            guard._exclusive(directory / 'compact.json', json_value(compact))
            for year in YEARS:
                run('extract', year)
            for fit_id in design['scope']['fit_ids']:
                for budget in BUDGETS:
                    cells[f'{fit_id}:K{budget}'] = run('evaluate', f'{fit_id}:{budget}')
        if not _cells_valid(cells):
            raise ValueError('incomplete action-value cell matrix')
        improved = {name: sum(bool(a) or bool(b) for a, b in zip(
            cell['arms']['variance']['pareto_win'], cell['arms']['threshold_brier']['pareto_win']))
            for name, cell in cells.items()}
        passing = sum(value >= 2 for value in improved.values()) >= 2
        if time.monotonic() - started > TOTAL_SECONDS:
            raise TimeoutError('action-value pilot cost exhausted before publication')
        if guard._state() != launch:
            raise RuntimeError('repository changed during action-value run')
        _config()
        result = {'schema': design['schema'], 'id': design['id'], 'parent': design['parent'],
            'source_free_gate': gate, 'cells': cells, 'frozen_parameters': compact,
            'decision': ('CONTINUE_FROZEN_LEGAL_VALUE_PREDICTION' if passing else 'DIAGNOSE_ACTION_FAMILY_OR_SATURATION'),
            'decision_windows_with_any_nonbaseline_pareto': improved,
            'scope_warnings': ['training_hindsight_not_causal_policy', 'not_local_execution', 'not_energy_measurement'],
            'provenance': {'commit': launch['commit'], 'launch_state': launch,
                'config_sha256': CONFIG_SHA, 'stages': costs,
                'wall_time_seconds': time.monotonic() - started, 'stage_cap_seconds': STAGE_SECONDS,
                'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES,
                'workers': 1, 'numerical_threads': 1}}
        guard._exclusive(output, result)
        print(json.dumps({'output': str(output), 'decision': result['decision']}))
    except Exception as error:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{stamp}.json')})
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE', 'launch': launch,
            'config_sha256': CONFIG_SHA, 'error_type': type(error).__name__, 'error': str(error),
            'failed_stage': active, 'elapsed_seconds': time.monotonic() - started, 'completed_stages': costs,
            'partial_cells': cells, 'stage_cap_seconds': STAGE_SECONDS, 'total_cap_seconds': TOTAL_SECONDS,
            'address_space_cap_bytes': BYTES})
        raise
    return 0


if __name__ == '__main__':
    main()
