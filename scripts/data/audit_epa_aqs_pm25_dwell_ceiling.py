#!/usr/bin/env python3
"""Bounded exact per-window D24 hindsight opportunity, never a policy."""
from __future__ import annotations

import argparse
from dataclasses import replace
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
from autorole.data.epa_aqs_pm25_action_value import (
    _json_model, chronological_blocks, exact_dwell_ceiling, exact_fixed_control_probe, sample_action_values,
)
from autorole.data.epa_aqs_pm25_estimator_control import calibration_slice
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_dwell_ceiling.yaml'
CONFIG_SHA = 'd854d6fb16d09980e56e42b061a9be85caee8bbc2d9768c2c486a5497ac36aed'
FIXED_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_dwell_fixed_control.yaml'
FIXED_CONFIG_SHA = '88b1c00d4ac4c7de8acca6083a667070eaa40e93bae857ab054724b61ccfb54c'
CEILING_SHA = 'a31d837f6960136d347cbeb54d0817a312e1b4d6075815ce9659d9a255a48543'
PARENT_SHA = '20e933ebcf596b21171138bdfcc6c59ca490c8790abcaef2fb0945f6e9dcbb6b'
PARENT_CONFIG_SHA = '8dafd90d2ce981f6a6f95dbe96cfe697b1655a1cb47109427856472b6d61d0d9'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 120, 1024 ** 3
KEYS = ('chicago_2022:2', 'chicago_2022:4')


def _config(fixed_control=False):
    raw = (FIXED_CONFIG if fixed_control else CONFIG).read_bytes()
    if hashlib.sha256(raw).hexdigest() != (FIXED_CONFIG_SHA if fixed_control else CONFIG_SHA):
        raise ValueError('frozen dwell ceiling design changed')
    design = yaml.safe_load(raw)
    parent = design['parent']
    if (design['schema'] != ('autorole.epa_dwell_fixed_control.v1' if fixed_control else 'autorole.epa_dwell_ceiling.v1')
            or parent['sha256'] != PARENT_SHA or parent['config_sha256'] != PARENT_CONFIG_SHA
            or hashlib.sha256((ROOT / parent['config']).read_bytes()).hexdigest() != PARENT_CONFIG_SHA
            or design['scope']['fit_ids'] != ['chicago_2022']
            or design['scope']['source_years'] != [2022] or design['scope']['budgets'] != [2, 4]):
        raise ValueError('frozen parent or scope changed')
    if fixed_control and (design['ceiling']['sha256'] != CEILING_SHA
            or design['ceiling']['config_sha256'] != CONFIG_SHA
            or hashlib.sha256((ROOT / design['ceiling']['config']).read_bytes()).hexdigest() != CONFIG_SHA):
        raise ValueError('frozen cached ceiling identity changed')
    return design


def _fixed_gate():
    """Source-free protocol stress only; its constructed threshold is not research evidence."""
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    from autorole.data.epa_aqs_pm25_paid_history import _readonly
    annual = _synthetic_annual(2022)
    values = np.full((120, 3), 10.)
    values[:48, 0], values[48:96], values[::7, 0] = 100., 25., np.nan
    trace = replace(annual, timestamps_gmt=annual.timestamps_gmt[:120], node_ids=annual.node_ids[:3],
        coordinates_lat_lon=annual.coordinates_lat_lon[:3], values=_readonly(values),
        observed=_readonly(np.isfinite(values)), qualifiers=annual.qualifiers[:120, :3])
    model = GaussianWindowModel(np.full(3, 14.), 32 * (.8 * np.ones((3, 3)) + .2 * np.eye(3)), .4)
    reference = sample_action_values(trace, model, budget=1, full_weight=.5, threshold=-100., count=4, hold_hours=24)
    positive = np.asarray(reference['event']) & np.asarray(reference['valid'])
    threshold = float(np.asarray(reference['arms']['public_periodic']['scores'])[positive].min())
    reference = sample_action_values(trace, model, budget=1, full_weight=.5, threshold=threshold, count=4, hold_hours=24)
    reference['reference_parameters'] = {'model': _json_model(model), 'full_weight': .5, 'threshold': threshold}
    kwargs = dict(budget=1, full_weight=.5, threshold=threshold, reference=reference, count=4)
    cached = exact_dwell_ceiling(trace, model, **kwargs)
    result = exact_fixed_control_probe(trace, model, ceiling=cached, **kwargs)
    json.dumps({'reference': reference, 'ceiling': cached, 'fixed': result}, allow_nan=False)
    if cached['pruned_windows'] != 2 or result['candidate_count'] != 2:
        raise ValueError('source-free fixed-control path failed')


def _gate(fixed_control=False):
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    annual = _synthetic_annual(2022)
    trace = replace(annual, timestamps_gmt=annual.timestamps_gmt[:1458], node_ids=annual.node_ids[:8],
        coordinates_lat_lon=annual.coordinates_lat_lon[:8], values=annual.values[:1458, :8],
        observed=annual.observed[:1458, :8], qualifiers=annual.qualifiers[:1458, :8])
    model = GaussianWindowModel(np.full(8, 14.), 32 * (.8 * np.ones((8, 8)) + .2 * np.eye(8)), .95)
    reference = sample_action_values(trace, model, budget=4, full_weight=.5, threshold=15.,
                                     count=4, hold_hours=24)
    reference['reference_parameters'] = {
        'model': _json_model(model), 'full_weight': .5, 'threshold': 15.}
    result = exact_dwell_ceiling(trace, model, budget=4, full_weight=.5, threshold=15.,
                                 reference=reference, count=4, force_enumeration=True)
    json.dumps({'reference': reference, 'result': result}, allow_nan=False)
    if (result['enumerated_windows'] != 4 or result['pruned_windows'] != 0
            or result['subsets_per_enumerated_window'] != 70
            or any(w['evaluated_subsets'] != 70 for w in result['windows'])):
        raise ValueError('source-free exhaustive ceiling gate failed')
    if fixed_control:
        _fixed_gate()
    return {'source_free': True, 'hours': 1458, 'nodes': 8, 'budget': 4,
            **({'fixed_control_path_checked': True} if fixed_control else {}),
            'enumerated_windows': 4, 'subsets_per_window': 70, 'strict_json': True}


def _stage(stage, key, directory, data_root, reference_sha='', fixed_control=False):
    _config(fixed_control)
    if stage == 'gate':
        if key or reference_sha:
            raise ValueError('gate takes no key or reference')
        return _gate(fixed_control)
    if stage == 'extract':
        if key != '2022' or reference_sha:
            raise ValueError('source year outside frozen scope')
        return frontier.stage_work('extract', key, directory, data_root)
    if stage != 'evaluate' or key not in KEYS:
        raise ValueError('worker stage or cell outside frozen scope')
    raw = (directory / 'reference.json').read_bytes()
    if not reference_sha or hashlib.sha256(raw).hexdigest() != reference_sha:
        raise ValueError('private reference transport changed')
    reference = json.loads(raw)
    budget = int(key.rsplit(':', 1)[1])
    plan = reference['frozen_parameters']['chicago_2022'][str(budget)]
    cell = reference['cells'][f'chicago_2022:K{budget}']
    params = cell['chronological']['parameters']
    trace = frontier.load_trace(directory / 'chicago_2022.npz')
    if (len(trace.values) != 8760 or trace.deployment != 'chicago' or trace.year != 2022
            or trace.node_ids != tuple(plan['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, plan['coordinates_lat_lon'])
            or plan['training_hours'] != 5832 or cell.get('status') != 'complete'
            or params['raw_cut_indices'] != [0, 2916, 4374, 5832]
            or params['flags'].get('cold_probe') is not True):
        raise ValueError('frozen Chicago identity or cold cuts changed')
    calibration_slice(trace, plan)
    prefix = replace(trace, timestamps_gmt=trace.timestamps_gmt[:5832], values=trace.values[:5832],
                     observed=trace.observed[:5832], qualifiers=trace.qualifiers[:5832])
    probe = chronological_blocks(prefix)[2]
    if fixed_control:
        return exact_fixed_control_probe(probe, GaussianWindowModel(**params['model']), budget=budget,
            full_weight=params['full_weight'], threshold=params['threshold'], reference=cell,
            ceiling=reference['ceiling']['cells'][key], count=48)
    return exact_dwell_ceiling(probe, GaussianWindowModel(**params['model']), budget=budget,
        full_weight=params['full_weight'], threshold=params['threshold'], reference=cell, count=48)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--fixed-control', action='store_true', help='Test exact constant-subset aggregate dominance')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('gate', 'extract', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    parser.add_argument('--reference-sha', default='', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    design = _config(args.fixed_control)
    config_sha = FIXED_CONFIG_SHA if args.fixed_control else CONFIG_SHA
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker temporary and result paths required')
        estimator._worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('one numerical thread required')
        _desktop_ready()
        result = _stage(args.worker_stage, args.key, Path(args.temporary), args.data_root,
                        args.reference_sha, args.fixed_control)
        result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        guard._exclusive(Path(args.worker_result), result)
        return 0
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_source': False, 'opens_parent': False,
                          'writes_output': False, 'cells': 2, 'decisions_per_cell': 48,
                          'stage_seconds': STAGE_SECONDS, 'total_seconds': TOTAL_SECONDS}))
        return 0
    if estimator._numerical_dirty():
        raise RuntimeError('commit numerical changes before native audit')
    if any(os.environ.get(name) != '1' for name in guard.THREADS):
        raise RuntimeError('one numerical thread required')
    _desktop_ready()
    launch, output, started = guard._state(), guard._output_path(design), time.monotonic()
    costs, cells, active = [], {}, None
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-dwell-ceiling-') as temporary:
            directory = Path(temporary)
            def run(stage, key='', reference_sha=''):
                nonlocal active
                active = {'stage': stage, 'key': key}
                _desktop_ready()
                remaining = TOTAL_SECONDS - (time.monotonic() - started)
                if remaining <= 0:
                    raise TimeoutError('dwell ceiling total budget exhausted')
                target = directory / f'{stage}_{key.replace(":", "_") or "gate"}.json'
                command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable,
                    str(Path(__file__).resolve()), '--worker-stage', stage, '--key', key,
                    '--temporary', str(directory), '--data-root', args.data_root,
                    '--worker-result', str(target), '--reference-sha', reference_sha]
                if args.fixed_control:
                    command.append('--fixed-control')
                elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
                value = json.loads(target.read_text())
                peak = max(peak, int(value.pop('worker_peak_rss_bytes')))
                costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
                return value
            gate = run('gate')
            if gate != {'source_free': True, 'hours': 1458, 'nodes': 8, 'budget': 4,
                        **({'fixed_control_path_checked': True} if args.fixed_control else {}),
                        'enumerated_windows': 4, 'subsets_per_window': 70, 'strict_json': True}:
                raise ValueError('source-free gate failed before parent or native loading')
            projected = time.monotonic() - started + 3 * STAGE_SECONDS + 5
            if projected > TOTAL_SECONDS:
                raise TimeoutError('projected campaign exceeds frozen total budget')
            raw = (ROOT / design['parent']['artifact']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != PARENT_SHA:
                raise ValueError('frozen parent artifact changed')
            parent = json.loads(raw)
            reference = {'frozen_parameters': parent['frozen_parameters'],
                         'cells': {f'chicago_2022:K{k}': parent['cells'][f'chicago_2022:K{k}'] for k in (2, 4)}}
            if args.fixed_control:
                cached = (ROOT / design['ceiling']['artifact']).read_bytes()
                if hashlib.sha256(cached).hexdigest() != CEILING_SHA:
                    raise ValueError('cached ceiling artifact changed')
                reference['ceiling'] = json.loads(cached)
                if reference['ceiling']['parent'] != design['parent']:
                    raise ValueError('cached ceiling points to a different D24 parent')
            guard._exclusive(directory / 'reference.json', reference)
            reference_sha = hashlib.sha256((directory / 'reference.json').read_bytes()).hexdigest()
            run('extract', '2022')
            for key in KEYS:
                cells[key] = run('evaluate', key, reference_sha)
        if set(cells) != set(KEYS):
            raise ValueError('incomplete ceiling matrix')
        for key, cell in cells.items():
            if args.fixed_control:
                complete = [s for s in cell['subsets'] if s['status'] == 'complete']
                if (len(cell['subsets']) != (28 if key.endswith(':2') else 70)
                        or cell['candidate_count'] != len(complete) or len(complete) > 4
                        or any(len(s['windows']) != 48 for s in complete)
                        or any(s['status'] not in {'complete', 'lower_bound_pruned'} for s in cell['subsets'])):
                    raise ValueError('incomplete fixed-control matrix')
            elif len(cell['windows']) != 48 or cell['enumerated_windows'] + cell['pruned_windows'] != 48:
                raise ValueError('incomplete ceiling matrix')
        if guard._state() != launch or time.monotonic() - started > TOTAL_SECONDS:
            raise RuntimeError('repository changed or campaign exceeded budget')
        _config(args.fixed_control)
        result = {'schema': design['schema'], 'id': design['id'], 'parent': design['parent'],
            'source_free_gate': gate, 'projected_worst_case_seconds': projected, 'cells': cells,
            'decision': ('EXACT_CONSTANT_SUBSET_AGGREGATE_EXISTENCE_ONLY' if args.fixed_control else
                         'EXACT_PER_WINDOW_HINDSIGHT_OPPORTUNITY_ONLY'),
            'scope_warnings': ['illegal_hindsight_not_teacher_or_training_target',
                'not_global_policy_optimality_or_full_fixed_subset_frontier',
                'periodic_calibrated_branch_not_recalibrated_hold_policy', 'consumed_not_fresh_confirmation'],
            **({'ceiling': design['ceiling']} if args.fixed_control else {}),
            'provenance': {'commit': launch['commit'], 'launch_state': launch, 'config_sha256': config_sha,
                'command': [sys.executable, str(Path(__file__).resolve()),
                            *(argv if argv is not None else sys.argv[1:])],
                'stages': costs, 'wall_time_seconds': time.monotonic() - started,
                'stage_cap_seconds': STAGE_SECONDS, 'total_cap_seconds': TOTAL_SECONDS,
                'address_space_cap_bytes': BYTES, 'workers': 1, 'numerical_threads': 1}}
        guard._exclusive(output, result)
    except Exception as error:
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{time.time_ns()}.json')})
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE',
            'launch': launch, 'config_sha256': config_sha, 'failed_stage': active,
            'error_type': type(error).__name__, 'error': str(error), 'partial_cells': cells,
            'stages': costs, 'wall_time_seconds': time.monotonic() - started,
            'stage_cap_seconds': STAGE_SECONDS, 'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES})
        raise
    print(json.dumps({'output': str(output), 'decision': result['decision']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
