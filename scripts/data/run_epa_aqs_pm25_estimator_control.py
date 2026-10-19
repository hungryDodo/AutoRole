#!/usr/bin/env python3
"""Bounded estimator controls over the frozen periodic frontier."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).resolve().parent)]
import run_epa_aqs_pm25_task_loss_factorial as guard
import run_epa_aqs_pm25_periodic_frontier as frontier
from audit_epa_aqs_pm25_native_windows import _desktop_ready

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_estimator_readout_control.yaml'
CONFIG_SHA = '2587e36b874bcc4e3dfa8da496324065843205430f62911d1ff012b7a5aa80f3'
PEER_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_peer_covariance_control.yaml'
PEER_CONFIG_SHA = '1773f1fc068cb366e794017e9b57742db985b87d4fdcda16cc75633ae57fcc9d'
PEER_PARENT = {
    'artifact': 'outputs/p1r_epa_aqs/epa_aqs_pm25_estimator_readout_control_v1.json',
    'sha256': '509f65c1eea1ee59d6218c7d6a17bc3eaef021e47eae6fb91b10344f46d5012a',
    'config': 'configs/tasks/epa_aqs_pm25_estimator_readout_control.yaml',
    'config_sha256': CONFIG_SHA,
}
PREQUENTIAL_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_prequential_control.yaml'
PREQUENTIAL_CONFIG_SHA = '4b867a48ddc2e60b67bc71dee0b1fc02833e6a0c674af092b9fbfd8e72d9ddce'
PREQUENTIAL_PARENT = {
    'artifact': 'outputs/p1r_epa_aqs/epa_aqs_pm25_peer_covariance_control_v1.json',
    'sha256': '2f268d3b518478ff213a6b0ba22b198cf57cd2424a9a59a0e23690682da1ac0a',
    'config': 'configs/tasks/epa_aqs_pm25_peer_covariance_control.yaml',
    'config_sha256': PEER_CONFIG_SHA,
}
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 180, 1024 ** 3
BUDGETS, YEARS = (2, 4), ('2021', '2022', '2023')
_worker_limits = frontier.worker_limits


def _config(peer_covariance=False, prequential=False):
    if peer_covariance and prequential:
        raise ValueError('select exactly one control design')
    config, expected_sha = ((PEER_CONFIG, PEER_CONFIG_SHA) if peer_covariance
                            else (CONFIG, CONFIG_SHA))
    if prequential:
        config, expected_sha = PREQUENTIAL_CONFIG, PREQUENTIAL_CONFIG_SHA
    raw = config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha:
        raise ValueError('frozen estimator-control design changed')
    design = yaml.safe_load(raw)
    parent = design['parent']
    if peer_covariance and (design.get('schema') != 'autorole.epa_peer_covariance_control.v1'
                            or parent != PEER_PARENT):
        raise ValueError('frozen peer-covariance design parent changed')
    if prequential and (design.get('schema') != 'autorole.epa_prequential_control.v1'
                        or parent != PREQUENTIAL_PARENT):
        raise ValueError('frozen prequential design parent changed')
    if hashlib.sha256((ROOT / parent['config']).read_bytes()).hexdigest() != parent['config_sha256']:
        raise ValueError('frozen frontier config changed')
    return design


def _parent(design):
    data = (ROOT / design['parent']['artifact']).read_bytes()
    if hashlib.sha256(data).hexdigest() != design['parent']['sha256']:
        raise ValueError('frozen frontier artifact changed')
    return json.loads(data)


def _parts(key, allowed):
    values = key.split(':')
    if len(values) != 2 or values[0] not in allowed or values[1] not in {'2', '4'}:
        raise ValueError('worker key outside frozen estimator-control matrix')
    return values[0], int(values[1])


def _control(peer_covariance):
    if peer_covariance:
        from autorole.data import epa_aqs_pm25_peer_covariance_control as control
    else:
        from autorole.data import epa_aqs_pm25_estimator_control as control
    return control


def _active_control(peer_covariance, prequential):
    if prequential:
        from autorole.data import epa_aqs_pm25_prequential_control as control
        return control
    return _control(peer_covariance)


def _prequential_plan(entry):
    return {**entry['frozen_parent'], 'frozen_parent': entry['frozen_parent'],
            'endpoint_calibration_reference': entry['control_calibrations']}


def _peer_plan(entry, *, control_calibrations=None):
    frozen = entry['frozen_parent']
    return {**frozen, 'frozen_parent': frozen,
            'control_calibrations': (entry['control_calibrations'] if control_calibrations is None
                                     else control_calibrations),
            'mean_calibration_reference': {
                key: value['arms']['gaussian_mean']
                for key, value in entry['control_calibrations'].items()}}


def _benchmark(budget, peer_covariance=False):
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    from autorole.data.epa_aqs_pm25_periodic_frontier import calibrate_budget
    from autorole.data.epa_aqs_pm25_partial_history import replay_window_policy, rolling_truth
    from autorole.data.epa_aqs_pm25_partial_history_metrics import metric_row
    from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

    data, calibration = _synthetic_annual(2022), _synthetic_annual(2021)
    calibration = replace(calibration, timestamps_gmt=calibration.timestamps_gmt[5832:],
        values=calibration.values[5832:], observed=calibration.observed[5832:],
        qualifiers=calibration.qualifiers[5832:])
    covariance = (32 * np.fromfunction(lambda i, j: .6 ** np.abs(i-j), (11, 11))
                  + np.eye(11) * 1e-6 if peer_covariance else np.eye(11) * 32)
    model = GaussianWindowModel(np.full(11, 14.), covariance, .95)
    plan = {'model': asdict(model), 'offset': 0, 'fit_id': 'synthetic',
            'calibration': {str(budget): calibrate_budget(calibration, model, budget)}}
    original = replay_window_policy(data.values, model, policy='public_periodic', budget=budget)
    row = metric_row(data, rolling_truth(data), original,
        threshold=plan['calibration'][str(budget)]['threshold'],
        months=tuple(t.strftime('%Y-%m') for t in data.timestamps_gmt),
        policy=f'public_periodic_K{budget}')
    row.update({'field': 'synthetic', 'fit_id': 'synthetic', 'budget': budget,
                'budget_matched': budget == 4})
    reference = {'rows': [row]}
    if peer_covariance:
        from autorole.data import epa_aqs_pm25_estimator_control as e0
        e0_calibration = e0.calibrate_control(calibration, plan, budget)
        e0_result = e0.evaluate_control(data, plan, e0_calibration, budget,
                                        field='synthetic', reference=reference)
        peer_plan = {**plan, 'frozen_parent': plan,
                     'mean_calibration_reference': {
                         str(budget): e0_calibration['arms']['gaussian_mean']}}
        result = _control(True).evaluate_control(
            data, peer_plan, _control(True).calibrate_control(calibration, peer_plan, budget), budget,
            field='synthetic', reference={'rows': e0_result['rows']})
    else:
        control = _control(False)
        result = control.evaluate_control(data, plan, control.calibrate_control(calibration, plan, budget), budget,
                                          field='synthetic', reference=reference)
    if (len(result['rows']) != len(_control(peer_covariance).ARMS)
            or {row['arm'] for row in result['rows']} != set(_control(peer_covariance).ARMS)
            or {row['attempts'] for row in result['rows']} != {8760 * budget}):
        raise ValueError('annual production control gate failed')
    return {'source_free': True, 'budget': budget, 'hours': 8760, 'nodes': 11,
            'calibration_hours': 2928, 'arms': len(result['rows']),
            'attempts': 8760 * budget, 'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}


def _benchmark_prequential(budget):
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    from autorole.data import epa_aqs_pm25_peer_covariance_control as peer
    from autorole.data import epa_aqs_pm25_prequential_control as control
    from autorole.data.epa_aqs_pm25_history_estimators import point_metric_row
    from autorole.data.epa_aqs_pm25_partial_history import rolling_truth
    from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
    training, data = _synthetic_annual(2021), _synthetic_annual(2022)
    model = GaussianWindowModel(np.full(11, 14.),
        32 * np.fromfunction(lambda i, j: .6 ** np.abs(i-j), (11, 11)) + np.eye(11) * 1e-6, .95)
    plan = {'model': asdict(model), 'offset': 0, 'fit_id': 'philadelphia_2021',
            'node_ids': training.node_ids, 'coordinates_lat_lon': training.coordinates_lat_lon,
            'training_hours': 5832, 'calibration_hours': 2928, 'calibration_start_month': 9}
    suffix = control.calibration_slice(training, plan)
    plan['endpoint_calibration_reference'] = {str(budget): {'arms': {
        arm: peer._summary(run, rolling_truth(suffix))
        for arm, run in peer._runs(suffix, plan, budget).items()}}}
    truth = rolling_truth(data)
    reference = {'rows': []}
    for arm, run in peer._runs(data, plan, budget).items():
        row = point_metric_row(data, truth, run,
            threshold=plan['endpoint_calibration_reference'][str(budget)]['arms'][arm]['threshold'],
            months=tuple(t.strftime('%Y-%m') for t in data.timestamps_gmt), policy=f'{arm}_K{budget}')
        row.update({'field': 'synthetic', 'fit_id': plan['fit_id'], 'budget': budget,
                    'budget_matched': budget == 4, 'arm': arm})
        reference['rows'].append(row)
    result = control.evaluate_control(data, plan, control.calibrate_control(training, plan, budget),
                                      budget, field='synthetic', reference=reference)
    if (len(result['rows']) != 5 or not result['parent_reproduced']
            or {row['arm'] for row in result['rows']} != set(control.ARMS)
            or {row['attempts'] for row in result['rows']} != {8760 * budget}):
        raise ValueError('annual prequential production gate failed')
    return {'source_free': True, 'budget': budget, 'hours': 8760, 'nodes': 11,
            'calibration_hours': 2928, 'arms': 5, 'attempts': 8760 * budget,
            'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}


def _stage(stage, key, directory, data_root, peer_covariance=False, prequential=False):
    design = _config(peer_covariance, prequential)
    if stage == 'benchmark':
        if key not in {'2', '4'}:
            raise ValueError('benchmark budget outside frozen estimator control')
        return (_benchmark_prequential(int(key)) if prequential
                else _benchmark(int(key), peer_covariance))
    parent = _parent(design)
    if stage == 'extract':
        if key not in YEARS:
            raise ValueError('held or unknown extraction year')
        # The parent runner owns archive-ID verification and lossless temporary transport.
        return frontier.stage_work('extract', key, directory, data_root)
    if stage == 'calibrate':
        fit_id, budget = _parts(key, set(parent['fits']))
        trace = frontier.load_trace(directory / f'{fit_id}.npz')
        plan = _peer_plan(parent['fits'][fit_id]) if peer_covariance else parent['fits'][fit_id]
        if prequential:
            return _active_control(False, True).calibrate_control(
                trace, _prequential_plan(parent['fits'][fit_id]), budget)
        control = _active_control(peer_covariance, False)
        return control.calibrate_control(control.calibration_slice(trace, plan), plan, budget)
    if stage == 'evaluate':
        from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
        field, budget = _parts(key, {spec['id'] for spec in field_specs()})
        spec = next(item for item in field_specs() if item['id'] == field)
        trace = frontier.load_trace(directory / f'{spec["evaluation_deployment"]}_{spec["evaluation_year"]}.npz')
        fit_id = f'{spec["fit_deployment"]}_{spec["fit_year"]}'
        details = parent['fields'][field]
        plan = _peer_plan(parent['fits'][fit_id]) if peer_covariance else parent['fits'][fit_id]
        if prequential:
            plan = _prequential_plan(parent['fits'][fit_id])
        if (trace.deployment != spec['evaluation_deployment']
                or trace.year != spec['evaluation_year'] or len(trace.values) != 8760
                or trace.node_ids != tuple(plan['node_ids'])
                or not np.array_equal(trace.coordinates_lat_lon, plan['coordinates_lat_lon'])):
            raise ValueError('evaluation trace identity changed')
        calibration = json.loads((directory / f'calibrate_{fit_id}_{budget}.json').read_text())
        return _active_control(peer_covariance, prequential).evaluate_control(
            trace, plan, calibration, budget, field=field, reference=details)
    raise ValueError('unknown estimator-control worker stage')


def _numerical_dirty():
    tracked = subprocess.check_output(['git', 'diff', '--name-only', 'HEAD', '--',
                                       'src', 'scripts/data', 'configs'], cwd=ROOT, text=True)
    untracked = subprocess.check_output(['git', 'ls-files', '--others', '--exclude-standard', '--',
                                         'src', 'scripts/data', 'configs'], cwd=ROOT, text=True)
    return bool(tracked.strip() or untracked.strip())


def _run_stage(stage, key, directory, data_root, started, costs, peer_covariance=False, prequential=False):
    _desktop_ready()
    remaining = TOTAL_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('estimator-control campaign budget exhausted')
    result_path = directory / f'{stage}_{key.replace(":", "_")}.json'
    command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable,
        str(Path(__file__).resolve()), '--worker-stage', stage, '--key', key,
        '--temporary', str(directory), '--data-root', data_root, '--worker-result', str(result_path)]
    if peer_covariance:
        command.append('--peer-covariance')
    if prequential:
        command.append('--prequential')
    elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
    result = json.loads(result_path.read_text())
    peak = max(peak, int(result.pop('worker_peak_rss_bytes')))
    costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
    print(json.dumps(costs[-1]), flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--actual', action='store_true')
    mode.add_argument('--benchmark', action='store_true')
    control_mode = parser.add_mutually_exclusive_group()
    control_mode.add_argument('--peer-covariance', action='store_true',
                        help='run the frozen full-versus-diagonal covariance control')
    control_mode.add_argument('--prequential', action='store_true',
                        help='run the frozen paid predictive-feedback surrogate control')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('benchmark', 'extract', 'calibrate', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker temporary and result paths are required')
        _worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('estimator-control worker requires one numerical thread')
        _desktop_ready()
        result = _stage(args.worker_stage, args.key, Path(args.temporary), args.data_root,
                        args.peer_covariance, args.prequential)
        result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        guard._exclusive(Path(args.worker_result), result)
        return 0
    design = _config(args.peer_covariance, args.prequential)
    design_sha = (PREQUENTIAL_CONFIG_SHA if args.prequential else
                  PEER_CONFIG_SHA if args.peer_covariance else CONFIG_SHA)
    if not args.actual and not args.benchmark:
        print(json.dumps({'ready': True, 'opens_source': False, 'opens_parent_results': False,
                          'writes_output': False, 'budgets': list(BUDGETS), 'stage_seconds': STAGE_SECONDS,
                          'peer_covariance': args.peer_covariance,
                          'prequential': args.prequential,
                          'total_seconds': TOTAL_SECONDS, 'memory_bytes': BYTES}))
        return 0
    if _numerical_dirty():
        raise RuntimeError('commit numerical implementation/config/script changes before a timed run')
    launch, output = guard._state(), guard._output_path(design) if args.actual else None
    _desktop_ready()
    costs, fields, calibrations, active = [], {}, {}, None
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-estimator-control-') as temporary:
            directory = Path(temporary)
            def run(stage, key):
                nonlocal active
                active = {'stage': stage, 'key': key}
                return _run_stage(stage, key, directory, args.data_root, started, costs,
                                  args.peer_covariance, args.prequential)
            gates = []
            for budget in BUDGETS:
                gate = run('benchmark', str(budget))
                if not (gate['decision'] == 'SOURCE_FREE_RESOURCE_GATE_ONLY'
                        and gate['source_free'] is True and gate['budget'] == budget
                        and gate['hours'] == 8760 and gate['calibration_hours'] == 2928
                        and gate['nodes'] == 11
                        and gate['arms'] == (5 if args.prequential else 2 if args.peer_covariance else 4)
                        and gate['attempts'] == budget * 8760):
                    raise ValueError('source-free gates failed before native extraction')
                gates.append(gate)
            if args.benchmark:
                if guard._state() != launch:
                    raise RuntimeError('repository changed during source-free benchmark')
                print(json.dumps({'gates': gates, 'stages': costs, 'commit': launch['commit']}))
                return 0
            for year in YEARS: run('extract', year)
            parent = _parent(design)
            for fit_id in parent['fits']:
                calibrations[fit_id] = {}
                for k in BUDGETS:
                    calibrations[fit_id][str(k)] = run('calibrate', f'{fit_id}:{k}')
            assemble_controls = _active_control(args.peer_covariance, args.prequential).assemble_controls
            from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
            for spec in field_specs():
                field = spec['id']
                fields[field] = []
                for k in BUDGETS:
                    fields[field].append(run('evaluate', f'{field}:{k}'))
        if args.prequential:
            plans = {fit: {**_prequential_plan(entry), 'control_calibrations': calibrations[fit]}
                     for fit, entry in parent['fits'].items()}
        elif args.peer_covariance:
            plans = {}
            for fit, entry in parent['fits'].items():
                normalized = _peer_plan(entry, control_calibrations=calibrations[fit])
                plans[fit] = {key: normalized[key] for key in (
                    'frozen_parent', 'mean_calibration_reference', 'control_calibrations')}
        else:
            plans = {fit: {'frozen_parent': parent['fits'][fit],
                           'control_calibrations': values} for fit, values in calibrations.items()}
        result = assemble_controls(fields, plans)
        if time.monotonic() - started > TOTAL_SECONDS or guard._state() != launch:
            raise RuntimeError('repository changed or campaign budget exhausted before publication')
        _config(args.peer_covariance, args.prequential)
        result.update({'id': design['id'], 'parent': design['parent'], 'source_free_gates': gates,
                       'provenance': {'commit': launch['commit'], 'config_sha256':
                                      design_sha,
                                      'wall_time_seconds': time.monotonic() - started,
                                      'command': [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
                                      'python': sys.version, 'numpy': np.__version__,
                                      'launch_state': launch, 'stages': costs, 'workers': 1,
                                      'numerical_threads': 1, 'stage_cap_seconds': STAGE_SECONDS,
                                      'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES}})
        if guard._output_path(design) != output:
            raise ValueError('output path changed during estimator-control run')
        guard._exclusive(output, result)
    except Exception as error:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        failed = {**design, 'output_json': design['output_json'].replace('.json', f'.failed.{stamp}.json')}
        guard._exclusive(guard._output_path(failed), {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE',
            'commit': launch['commit'], 'config_sha256':
            design_sha, 'error_type': type(error).__name__,
            'elapsed_seconds': time.monotonic() - started,
            'error': str(error), 'failed_stage': active, 'completed_stages': costs,
            'partial_fields': fields, 'partial_calibrations': calibrations})
        raise
    print(json.dumps({'output': str(output), 'decision': result['decision']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
