#!/usr/bin/env python3
"""Bounded fit-selected static versus continuous paid-history control comparison."""
from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
from itertools import combinations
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
from autorole.data.epa_aqs_pm25_action_value import chronological_blocks
from autorole.data.epa_aqs_pm25_continuous_control import (
    evaluate_continuous, evaluate_static, preprobe_tied_subsets, select_static,
)
from autorole.data.epa_aqs_pm25_estimator_control import calibration_slice
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_continuous_control.yaml'
CONFIG_SHA = '8d54ab3f25c103eab8352a60783602cd7659f144e6f50f7408832535bbeb680d'
PARENT_SHA = '20e933ebcf596b21171138bdfcc6c59ca490c8790abcaef2fb0945f6e9dcbb6b'
PARENT_CONFIG_SHA = '8dafd90d2ce981f6a6f95dbe96cfe697b1655a1cb47109427856472b6d61d0d9'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 120, 1024 ** 3
KEYS = ('2', '4')
RESULT_SHA = '3145e4fdb3738be67e8dd01a4668232095d713cd73a6a4726990d99f32d2a8cb'
TIED_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_tied_static.yaml'
TIED_CONFIG_SHA = 'a53515b976e25443b990c1e188ab08aa5071be9bbbd4108fcd82af0063e607c4'


def _tied_config():
    base = _config()
    raw = TIED_CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != TIED_CONFIG_SHA:
        raise ValueError('frozen tied-static design changed')
    design = yaml.safe_load(raw)
    if (design['schema'] != 'autorole.epa_tied_static.v1'
            or design['parent'] != base['parent']
            or design['selection_parent']['sha256'] != RESULT_SHA
            or design['selection_parent']['config_sha256'] != CONFIG_SHA):
        raise ValueError('tied-static parent changed')
    return design


def _members_check(rows, expected, budget):
    if [r['subset'] for r in rows] != expected:
        raise ValueError('incomplete or reordered tied members')
    for member in rows:
        mask = sum(1 << node for node in member['subset'])
        if mask.bit_count() != budget:
            raise ValueError('invalid tied static subset')
        for phase in ('calibration', 'probe'):
            row = member[phase]
            if (row['attempts'] != 1458 * budget or len(row['scores']) != 1458
                    or row['attempted_node_bitmasks'] != [mask] * 1458
                    or row['positive_valid'] + row['negative_valid'] + row['invalid'] != 1458):
                raise ValueError('tied static costs or coverage changed')
        if member['calibration']['threshold'] != member['probe']['threshold']:
            raise ValueError('tied static probe threshold changed')
    json.dumps(rows, allow_nan=False)


def _tied_stage(stage, key, directory, data_root, reference_sha):
    _tied_config()
    if stage == 'gate-tied':
        if key or reference_sha:
            raise ValueError('tied gate takes no native reference')
        (_, calibration, probe), model = _synthetic_blocks()
        subsets = [list(s) for s in list(combinations(range(8), 4))[:4]]
        rows = [evaluate_static(calibration, probe, model, budget=4, full_weight=.5, subset=s)
                for s in subsets]
        _members_check(rows, subsets, 4)
        return {'members': rows}
    if stage == 'extract':
        return _stage(stage, key, directory, data_root, reference_sha)
    parts = key.split('_')
    if (stage != 'tied-evaluate' or len(parts) != 2 or parts[0] not in KEYS
            or parts[1] not in ('0', '1', '2', '3') or (parts[0] == '2' and parts[1] != '0')):
        raise ValueError('tied worker outside frozen scope')
    budget, group = map(int, parts)
    (_, calibration, probe), model, reference = _native_blocks(directory, str(budget), reference_sha)
    subsets = reference['tied_subsets'][4 * group:4 * group + 4]
    if len(reference['tied_subsets']) != (4 if budget == 2 else 16) or len(subsets) != 4:
        raise ValueError('tied reference membership changed')
    rows = [evaluate_static(calibration, probe, model, budget=budget,
             full_weight=reference['full_weight'], subset=s, offset=-6) for s in subsets]
    _members_check(rows, subsets, budget)
    return {'members': rows}


def _run_stage(args, directory, started, costs, stage, key='', reference_sha=''):
    _desktop_ready()
    remaining = TOTAL_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('continuous comparison total budget exhausted')
    target = directory / f'{stage}{"_" + key if key else ""}.json'
    command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable, str(Path(__file__).resolve()),
        '--worker-stage', stage, '--key', key, '--temporary', str(directory),
        '--data-root', args.data_root, '--worker-result', str(target), '--reference-sha', reference_sha]
    if args.tied_static:
        command.append('--tied-static')
    elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
    value = json.loads(target.read_text())
    peak = max(peak, int(value.pop('worker_peak_rss_bytes')))
    costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
    return value


def _tied_campaign(args, design, launch, output, started):
    costs, cells, membership, active = [], {}, {}, None
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-tied-static-') as temporary:
            directory = Path(temporary)
            def run(stage, key='', reference_sha=''):
                nonlocal active
                active = {'stage': stage, 'key': key}
                return _run_stage(args, directory, started, costs, stage, key, reference_sha)
            gate = run('gate-tied')
            _members_check(gate['members'], [list(s) for s in list(combinations(range(8), 4))[:4]], 4)
            projected = time.monotonic() - started + 5 * costs[0]['wall_time_seconds'] + 30
            if projected > TOTAL_SECONDS:
                raise TimeoutError('projected tied campaign exceeds frozen budget')
            def parent_bytes(binding):
                raw = (ROOT / binding['artifact']).read_bytes()
                if hashlib.sha256(raw).hexdigest() != binding['sha256']:
                    raise ValueError('frozen tied parent artifact changed')
                return json.loads(raw)
            reference = _parameters(parent_bytes(design['parent']))
            selected = parent_bytes(design['selection_parent'])
            for key in KEYS:
                membership[key] = preprobe_tied_subsets(selected['selections'][key])
                if len(membership[key]) != design['design']['expected_members'][key]:
                    raise ValueError('unexpected preprobe tie count')
                reference[key]['tied_subsets'] = membership[key]
            guard._exclusive(directory / 'reference.json', reference)
            reference_sha = hashlib.sha256((directory / 'reference.json').read_bytes()).hexdigest()
            run('extract', '2022')
            for key in KEYS:
                cells[key] = {'members': []}
                for group in range(len(membership[key]) // 4):
                    rows = run('tied-evaluate', f'{key}_{group}', reference_sha)['members']
                    _members_check(rows, membership[key][4 * group:4 * group + 4], int(key))
                    cells[key]['members'].extend(rows)
                _members_check(cells[key]['members'], membership[key], int(key))
                original = next(r for r in cells[key]['members']
                                if r['subset'] == selected['selections'][key]['selected_subset'])
                if any(original[p] != selected['cells'][key][p]['fit_static'] for p in ('calibration', 'probe')):
                    raise ValueError('original selected static member fails exact parity')
                cells[key]['original_member_parity'] = True
        if set(cells) != set(KEYS) or guard._state() != launch or time.monotonic() - started > TOTAL_SECONDS:
            raise RuntimeError('tied matrix incomplete or repository changed or campaign exceeded budget')
        _tied_config()
        result = {'schema': design['schema'], 'id': design['id'], 'parent': design['parent'],
            'selection_parent': design['selection_parent'], 'membership': membership, 'cells': cells,
            'decision': 'COMPLETE_PREPROBE_TIEDSET_SENSITIVITY_NOT_POLICY_SELECTION',
            'projected_seconds': projected, 'source_free_gate': {'nodes': 8, 'budget': 4, 'members': 4,
                'calibration_hours': 1458, 'probe_hours': 1458, 'strict_json': True},
            'provenance': {'commit': launch['commit'], 'launch_state': launch, 'config_sha256': TIED_CONFIG_SHA,
                'command': [sys.executable, str(Path(__file__).resolve()), *args.command], 'stages': costs,
                'wall_time_seconds': time.monotonic() - started, 'stage_cap_seconds': STAGE_SECONDS,
                'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES, 'workers': 1, 'numerical_threads': 1}}
        guard._exclusive(output, result)
    except Exception as error:
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{time.time_ns()}.json')})
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE', 'launch': launch,
            'config_sha256': TIED_CONFIG_SHA, 'failed_stage': active, 'error_type': type(error).__name__,
            'error': str(error), 'partial_cells': cells, 'membership': membership, 'stages': costs,
            'wall_time_seconds': time.monotonic() - started, 'stage_cap_seconds': STAGE_SECONDS,
            'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES})
        raise
    print(json.dumps({'output': str(output), 'decision': result['decision']}))
    return 0


def _audit_saved(result):
    """Post-hoc operating-point diagnostic; never refit a threshold or select a winner."""
    if set(result['cells']) != set(KEYS):
        raise ValueError('saved audit requires both frozen cells')
    crossings, ties = [], []
    for key in KEYS:
        cell, selection = result['cells'][key], result['selections'][key]
        _selection_check(selection, int(key))
        _comparison_check(cell, int(key))
        rank = lambda r: (r['validation_fn'], r['validation_fp'], r['fit_fn'], r['fit_fp'])
        best = min(map(rank, selection['candidates']))
        tied = [r['subset'] for r in selection['candidates'] if rank(r) == best]
        if selection['selected_subset'] != min(tied):
            raise ValueError('saved selector violates its frozen tie-break')
        ties.append({'budget': int(key), 'best_rank': list(best), 'tied_subsets': tied,
                     'selected_subset': selection['selected_subset']})
        for phase in ('calibration', 'probe'):
            rows = cell[phase]
            base = rows['public_periodic']
            valid = np.arange(1458) >= 24
            event = np.zeros(1458, dtype=bool)
            bounds = [(r['start'], r['stop_exclusive']) for r in base['episodes']['rows']]
            for left, right in bounds:
                if not 24 <= left < right <= 1458 or event[left:right].any():
                    raise ValueError('saved event bounds invalid or overlap')
                event[left:right] = True
            for policy, row in rows.items():
                if (row['invalid'] != 24 or int(event.sum()) != row['positive_valid']
                        or int((valid & ~event).sum()) != row['negative_valid']
                        or [(r['start'], r['stop_exclusive']) for r in row['episodes']['rows']] != bounds):
                    raise ValueError('cannot reconstruct common saved truth with invalid gaps')
                own = np.asarray(row['scores']) >= row['threshold']
                if (int(np.sum(valid & event & ~own)), int(np.sum(valid & ~event & own))) != (row['fn'], row['fp']):
                    raise ValueError('saved own-threshold counts fail independent recount')
                masks = np.asarray(row['attempted_node_bitmasks'], dtype=int)
                paid = ((masks[:, None] >> np.arange(8)) & 1).astype(bool)
                acquired = np.asarray(row['acquired'], dtype=float)
                if (acquired.shape != (1458, 8) or np.any(np.isfinite(acquired) & ~paid)
                        or int(np.isfinite(acquired).sum()) != row['successes']):
                    raise ValueError('saved acquisition accounting changed')
                for threshold_policy, operating in rows.items():
                    alarm = np.asarray(row['scores']) >= operating['threshold']
                    crossings.append({'budget': int(key), 'phase': phase, 'score_policy': policy,
                        'threshold_policy': threshold_policy, 'threshold': operating['threshold'],
                        'fn': int(np.sum(valid & event & ~alarm)), 'fp': int(np.sum(valid & ~event & alarm)),
                        'positive_valid': int(event.sum()), 'negative_valid': int((valid & ~event).sum())})
    return {'schema': 'autorole.epa_continuous_score_audit.v1',
            'interpretation': 'posthoc_mechanism_diagnostic_not_a_selected_policy_or_new_confirmation',
            'native_replay': False, 'threshold_refit': False, 'crossings': crossings, 'static_ties': ties}


def _config():
    raw = CONFIG.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIG_SHA:
        raise ValueError('frozen continuous control design changed')
    design = yaml.safe_load(raw)
    scope, parent = design['scope'], design['parent']
    if (design['schema'] != 'autorole.epa_continuous_control.v1'
            or scope != {'deployment': 'chicago', 'source_year': 2022, 'budgets': [2, 4],
                         'nodes': 8, 'raw_cut_indices': [0, 2916, 4374, 5832],
                         'excluded': [2023, 2024, 'detroit', 'unsupported_origins', 'original_calibration_suffix']}
            or parent['sha256'] != PARENT_SHA or parent['config_sha256'] != PARENT_CONFIG_SHA
            or hashlib.sha256((ROOT / parent['config']).read_bytes()).hexdigest() != PARENT_CONFIG_SHA):
        raise ValueError('continuous control parent or scope changed')
    return design


def _synthetic_blocks():
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    annual = _synthetic_annual(2022)
    trace = replace(annual, timestamps_gmt=annual.timestamps_gmt[:5832], node_ids=annual.node_ids[:8],
        coordinates_lat_lon=_readonly(annual.coordinates_lat_lon[:8]),
        values=_readonly(annual.values[:5832, :8]), observed=_readonly(annual.observed[:5832, :8]),
        qualifiers=_readonly(annual.qualifiers[:5832, :8]))
    model = GaussianWindowModel(np.full(8, 14.), 32 * (.8 * np.ones((8, 8)) + .2 * np.eye(8)), .95)
    return chronological_blocks(trace)[:3], model


def _selection_check(selection, budget):
    from itertools import combinations
    canonical = [list(s) for s in combinations(range(8), budget)]
    if ([row['subset'] for row in selection['candidates']] != canonical
            or selection['selected_subset'] not in canonical
            or len(selection['fit_grid']) != 256 or len(selection['validation_grid']) != 256
            or any(len(r['fit_scores']) != 256 or len(r['validation_scores']) != 256
                   for r in selection['candidates'])):
        raise ValueError('incomplete canonical continuous selection')
    json.dumps(selection, allow_nan=False)


def _comparison_check(result, budget):
    expected = {'fit_static', 'public_periodic', 'variance', 'threshold_brier'}
    for phase in ('calibration', 'probe'):
        rows = result[phase]
        if set(rows) != expected:
            raise ValueError('incomplete continuous policy matrix')
        support = {(r['positive_valid'], r['negative_valid'], r['invalid'], r['evaluable_onsets'])
                   for r in rows.values()}
        if len(support) != 1 or any(r['attempts'] != 1458 * budget
                or len(r['scores']) != 1458 or len(r['attempted_node_bitmasks']) != 1458
                or any(int(mask).bit_count() != budget for mask in r['attempted_node_bitmasks'])
                for r in rows.values()):
            raise ValueError('continuous support or charged costs changed')
    if any(result['calibration'][p]['threshold'] != result['probe'][p]['threshold'] for p in expected):
        raise ValueError('probe changed calibration threshold')
    json.dumps(result, allow_nan=False)


def _parameters(parent):
    """Never transport probe scores/actions/labels or reuse the old alarm threshold."""
    result = {}
    for key in KEYS:
        cell = parent['cells'][f'chicago_2022:K{key}']
        params = cell['chronological']['parameters']
        if (cell['status'] != 'complete' or params['raw_cut_indices'] != [0, 2916, 4374, 5832]
                or params['fit_hours'] != 2916 or params['calibration_hours'] != 1458
                or params['probe_hours'] != 1458 or params['flags'] != {'cold_probe': True, 'warmup_hours': 24}):
            raise ValueError('parent chronological parameter boundary changed')
        result[key] = {'plan': parent['frozen_parameters']['chicago_2022'][key],
                       'model': params['model'], 'full_weight': params['full_weight']}
    return result


def _native_blocks(directory, key, reference_sha):
    raw = (directory / 'reference.json').read_bytes()
    if not reference_sha or hashlib.sha256(raw).hexdigest() != reference_sha:
        raise ValueError('private parameter transport changed')
    reference = json.loads(raw)[key]
    plan = reference['plan']
    trace = frontier.load_trace(directory / 'chicago_2022.npz')
    if (len(trace.values) != 8760 or trace.values.shape[1] != 8 or trace.year != 2022
            or trace.deployment != 'chicago' or trace.node_ids != tuple(plan['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, plan['coordinates_lat_lon'])
            or plan['fit_id'] != 'chicago_2022' or plan['training_hours'] != 5832
            or plan['offset'] != -6):
        raise ValueError('frozen native Chicago identity changed')
    calibration_slice(trace, plan)
    prefix = replace(trace, timestamps_gmt=trace.timestamps_gmt[:5832], values=trace.values[:5832],
                     observed=trace.observed[:5832], qualifiers=trace.qualifiers[:5832])
    return chronological_blocks(prefix)[:3], GaussianWindowModel(**reference['model']), reference


def _stage(stage, key, directory, data_root, reference_sha=''):
    _config()
    if stage.startswith('gate-'):
        if key or reference_sha:
            raise ValueError('source-free gate takes no native key or reference')
        (fit, calibration, probe), model = _synthetic_blocks()
        if stage == 'gate-select':
            result = select_static(fit, calibration, model, budget=4, full_weight=.5)
            _selection_check(result, 4)
        elif stage == 'gate-rollout':
            selection = json.loads((directory / 'gate-select.json').read_text())
            _selection_check(selection, 4)
            result = evaluate_continuous(calibration, probe, model, budget=4,
                                         full_weight=.5, selection=selection)
            _comparison_check(result, 4)
        else:
            raise ValueError('unknown gate')
        return result
    if stage == 'extract':
        if key != '2022' or reference_sha:
            raise ValueError('source year outside frozen scope')
        return frontier.stage_work('extract', key, directory, data_root)
    if key not in KEYS or stage not in ('select', 'evaluate'):
        raise ValueError('worker stage or budget outside frozen scope')
    (fit, calibration, probe), model, reference = _native_blocks(directory, key, reference_sha)
    budget, weight = int(key), reference['full_weight']
    if stage == 'select':
        selection = select_static(fit, calibration, model, budget=budget, full_weight=weight)
        _selection_check(selection, budget)
        return selection
    selection = json.loads((directory / f'select_{key}.json').read_text())
    _selection_check(selection, budget)
    result = evaluate_continuous(calibration, probe, model, budget=budget,
                                full_weight=weight, selection=selection, offset=-6)
    _comparison_check(result, budget)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--actual', action='store_true')
    mode.add_argument('--audit-saved', action='store_true', help='Cross saved scores/thresholds without replay or fitting')
    parser.add_argument('--tied-static', action='store_true', help='Evaluate every preprobe static rank tie, not select on probe')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('gate-select', 'gate-rollout', 'gate-tied', 'extract', 'select', 'evaluate', 'tied-evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    parser.add_argument('--reference-sha', default='', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.command = list(argv if argv is not None else sys.argv[1:])
    if args.tied_static and args.audit_saved:
        parser.error('saved score audit and tied static are distinct modes')
    design = _tied_config() if args.tied_static else _config()
    if args.audit_saved:
        if args.worker_stage:
            parser.error('saved audit cannot run a worker stage')
        raw = (ROOT / design['output_json']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != RESULT_SHA:
            raise ValueError('saved continuous result identity changed')
        value = _audit_saved(json.loads(raw))
        value['parent'] = {'path': design['output_json'], 'sha256': RESULT_SHA}
        target = guard._output_path({'output_json': design['output_json'].replace('.json', '.score_audit.json')})
        guard._exclusive(target, value)
        print(json.dumps({'output': str(target), 'crossings': len(value['crossings']),
                          'static_ties': [len(t['tied_subsets']) for t in value['static_ties']]}))
        return 0
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker temporary and result paths required')
        estimator._worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('one numerical thread required')
        _desktop_ready()
        stage = _tied_stage if args.tied_static else _stage
        value = stage(args.worker_stage, args.key, Path(args.temporary), args.data_root, args.reference_sha)
        value['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        guard._exclusive(Path(args.worker_result), value)
        return 0
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_source': False, 'opens_parent': False, 'writes_output': False,
                          'cells': 2, 'stage_seconds': STAGE_SECONDS, 'total_seconds': TOTAL_SECONDS}))
        return 0
    if estimator._numerical_dirty():
        raise RuntimeError('commit numerical changes before native comparison')
    if any(os.environ.get(name) != '1' for name in guard.THREADS):
        raise RuntimeError('one numerical thread required')
    _desktop_ready()
    launch, output, started = guard._state(), guard._output_path(design), time.monotonic()
    if args.tied_static:
        return _tied_campaign(args, design, launch, output, started)
    costs, cells, selections, active = [], {}, {}, None
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-continuous-') as temporary:
            directory = Path(temporary)
            def run(stage, key='', reference_sha=''):
                nonlocal active
                active = {'stage': stage, 'key': key}
                return _run_stage(args, directory, started, costs, stage, key, reference_sha)
            gate_select = run('gate-select')
            _selection_check(gate_select, 4)
            gate_rollout = run('gate-rollout')
            _comparison_check(gate_rollout, 4)
            projected = time.monotonic() - started + 2 * sum(c['wall_time_seconds'] for c in costs) + 30
            if projected > TOTAL_SECONDS:
                raise TimeoutError('projected campaign exceeds frozen total budget')
            raw = (ROOT / design['parent']['artifact']).read_bytes()
            if hashlib.sha256(raw).hexdigest() != PARENT_SHA:
                raise ValueError('frozen parent artifact changed')
            guard._exclusive(directory / 'reference.json', _parameters(json.loads(raw)))
            reference_sha = hashlib.sha256((directory / 'reference.json').read_bytes()).hexdigest()
            run('extract', '2022')
            for key in KEYS:
                selections[key] = run('select', key, reference_sha)
                _selection_check(selections[key], int(key))
                cells[key] = run('evaluate', key, reference_sha)
                _comparison_check(cells[key], int(key))
        if set(cells) != set(KEYS) or guard._state() != launch or time.monotonic() - started > TOTAL_SECONDS:
            raise RuntimeError('incomplete comparison or repository changed or campaign exceeded budget')
        _config()
        result = {'schema': design['schema'], 'id': design['id'], 'parent': design['parent'],
            'source_free_gate': {'nodes': 8, 'budget': 4, 'canonical_subsets': 70, 'grid_count': 256,
                                 'hours_calibration': 1458, 'hours_probe': 1458, 'strict_json': True},
            'projected_seconds': projected, 'selections': selections, 'cells': cells,
            'decision': {k: cell['decision'] for k, cell in cells.items()},
            'scope_warnings': ['consumed_not_fresh_confirmation', 'grid_selected_not_full_static_optimality',
                'joint_validation_selection_and_calibration_is_optimistic', 'not_local_role_or_measured_energy',
                'fixed_train_model_may_mismatch_available_cell_rolling_truth'],
            'provenance': {'commit': launch['commit'], 'launch_state': launch, 'config_sha256': CONFIG_SHA,
                'command': [sys.executable, str(Path(__file__).resolve()), *(argv if argv is not None else sys.argv[1:])],
                'stages': costs, 'wall_time_seconds': time.monotonic() - started, 'stage_cap_seconds': STAGE_SECONDS,
                'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES, 'workers': 1, 'numerical_threads': 1}}
        guard._exclusive(output, result)
    except Exception as error:
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{time.time_ns()}.json')})
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE', 'launch': launch,
            'config_sha256': CONFIG_SHA, 'failed_stage': active, 'error_type': type(error).__name__, 'error': str(error),
            'partial_cells': cells, 'partial_selections': selections, 'stages': costs,
            'wall_time_seconds': time.monotonic() - started, 'stage_cap_seconds': STAGE_SECONDS,
            'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES})
        raise
    print(json.dumps({'output': str(output), 'decision': result['decision']}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
