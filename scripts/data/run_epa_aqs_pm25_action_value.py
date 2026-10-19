#!/usr/bin/env python3
"""Bounded hindsight action-value screen over frozen EPA training prefixes."""
from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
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
CHRONOLOGICAL_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_chronological_action_value.yaml'
CHRONOLOGICAL_CONFIG_SHA = 'e2d075249100607bb2a88dd9a7d9ec8e393333644dad9aa62abc1e3a1f3a6a8f'
DWELL_CONFIG = ROOT / 'configs/tasks/epa_aqs_pm25_chronological_dwell_value.yaml'
DWELL_CONFIG_SHA = '8dafd90d2ce981f6a6f95dbe96cfe697b1655a1cb47109427856472b6d61d0d9'
STAGE_SECONDS, TOTAL_SECONDS, BYTES = 25, 120, 1024 ** 3
BUDGETS = (2, 4)
PREFIX_HOURS = {'philadelphia_2021': 7296, 'chicago_2022': 5832, 'minneapolis_2022': 8016}


def _config(chronological=False, dwell=False):
    if dwell and not chronological:
        raise ValueError('dwell mode requires chronological mode')
    config = DWELL_CONFIG if dwell else (CHRONOLOGICAL_CONFIG if chronological else CONFIG)
    digest = DWELL_CONFIG_SHA if dwell else (CHRONOLOGICAL_CONFIG_SHA if chronological else CONFIG_SHA)
    raw = config.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('frozen action-value design changed')
    design = yaml.safe_load(raw)
    schema = ('autorole.epa_chronological_dwell_value.v1' if dwell
              else ('autorole.epa_chronological_action_value.v1' if chronological
                    else 'autorole.epa_action_value.v1'))
    if (design.get('schema') != schema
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


def _chronological_compact_fit(entry, budget):
    """Retain only annual identity and the original frozen calendar prefix."""
    return {key: entry[key] for key in ('node_ids', 'coordinates_lat_lon', 'offset', 'fit_id',
            'training_hours', 'calibration_hours', 'calibration_start_month')}


def _synthetic_trace():
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    annual = _synthetic_annual(2021)
    return replace(annual, timestamps_gmt=annual.timestamps_gmt[:5832], values=annual.values[:5832],
                   observed=annual.observed[:5832], qualifiers=annual.qualifiers[:5832])


def _synthetic_chronological_trace():
    from run_epa_aqs_pm25_partial_history import _synthetic_annual
    annual = _synthetic_annual(2021)
    return replace(annual, timestamps_gmt=annual.timestamps_gmt[:8016], values=annual.values[:8016],
                   observed=annual.observed[:8016], qualifiers=annual.qualifiers[:8016])


def _gate(chronological=False, dwell=False):
    if dwell and not chronological:
        raise ValueError('dwell mode requires chronological mode')
    from autorole.data.epa_aqs_pm25_action_value import sample_action_values
    from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
    if chronological:
        from autorole.data.epa_aqs_pm25_action_value import fit_chronological_control
        fitted, probe = fit_chronological_control(_synthetic_chronological_trace(), budget=4)
        kwargs = {'budget': 4, 'full_weight': fitted['full_weight'], 'threshold': fitted['threshold'], 'count': 48}
        if dwell:
            kwargs['hold_hours'] = 24
        result = sample_action_values(probe, GaussianWindowModel(**fitted['model']), **kwargs)
    else:
        result = sample_action_values(_synthetic_trace(), GaussianWindowModel(np.full(11, 14.),
            (.8 * np.ones((11, 11)) + .2 * np.eye(11)) * 32, .95), budget=4,
            full_weight=.5, threshold=15., count=48)
    arms = result.get('arms', {})
    expected_arms = {'public_periodic', 'variance', 'threshold_brier'}
    if dwell:
        expected_arms.add('compiled_periodic_hold')
    if (len(result.get('decision_hours', ())) != 48 or set(arms) != expected_arms
            or any(len(arms[name].get('attempted', ())) != 48
                   or set(arms[name].get('future_attempt_counts', ())) != {24 * 4}
                   or not np.isfinite(np.asarray(arms[name].get('scores'), dtype=float)).all()
                   or not np.isfinite(np.asarray(arms[name].get('means'), dtype=float)).all()
                   for name in arms)
            ):
        raise ValueError('source-free action-value gate failed')
    # Exercise the exact strict JSON wire boundary before any native extraction.
    json.dumps(result, allow_nan=False)
    gate = {'source_free': True, 'hours': 8016 if chronological else 5832, 'nodes': 11, 'budget': 4,
            'decisions': 48, 'arms': 4 if dwell else 3, 'attempts_per_branch': 24 * 4,
            'attempts_per_arm': 24 * 4 * 48,
            'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY'}
    if chronological:
        gate['chronological'] = {'raw_cut_indices': fitted['raw_cut_indices'],
                                 'valid_class_support': fitted['valid_class_support'],
                                 'parameters': fitted}
        json.dumps(gate, allow_nan=False)
    if dwell:
        gate['hold_hours'] = 24
        json.dumps(gate, allow_nan=False)
    return gate


def _stage(stage, key, directory, data_root, chronological=False, dwell=False):
    design = _config(chronological, dwell)
    if stage == 'gate':
        if key:
            raise ValueError('source-free gate takes no key')
        return _gate(chronological, dwell)
    if stage == 'extract':
        if key not in {str(year) for year in design['scope']['source_years']}:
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
    # Reuse this validator for the frozen original calendar prefix before any fit.
    calibration_slice(trace, plan)
    prefix = replace(trace, timestamps_gmt=trace.timestamps_gmt[:plan['training_hours']],
        values=trace.values[:plan['training_hours']], observed=trace.observed[:plan['training_hours']],
        qualifiers=trace.qualifiers[:plan['training_hours']])
    from autorole.data.epa_aqs_pm25_action_value import sample_action_values
    from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
    if chronological:
        from autorole.data.epa_aqs_pm25_action_value import fit_chronological_control
        fitted, probe = fit_chronological_control(prefix, budget=budget)
        kwargs = {'budget': budget, 'full_weight': fitted['full_weight'],
                  'threshold': fitted['threshold'], 'count': 48}
        if dwell:
            kwargs['hold_hours'] = 24
        result = sample_action_values(probe, GaussianWindowModel(**fitted['model']), **kwargs)
        result['status'] = 'complete'
        result['chronological'] = {'raw_cut_indices': fitted['raw_cut_indices'],
                                   'valid_class_support': fitted['valid_class_support'],
                                   'parameters': fitted}
        if dwell:
            result['dwell'] = {'hold_hours': 24}
        return result
    return sample_action_values(prefix, GaussianWindowModel(**plan['model']), budget=budget,
        full_weight=plan['full_weight'], threshold=plan['threshold'], count=48)


def _run_stage(stage, key, directory, data_root, started, costs, chronological=False, dwell=False):
    _desktop_ready()
    remaining = TOTAL_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        raise TimeoutError('action-value campaign budget exhausted')
    result_path = directory / f'{stage}_{key.replace(":", "_") or "gate"}.json'
    command = ['nice', '-n', '19', 'ionice', '-c', '3', sys.executable, str(Path(__file__).resolve()),
        '--worker-stage', stage, '--key', key, '--temporary', str(directory), '--data-root', data_root,
        '--worker-result', str(result_path)]
    if chronological:
        command.append('--chronological')
    if dwell:
        command.append('--dwell')
    elapsed, peak = guard._run(command, min(STAGE_SECONDS, remaining), BYTES)
    result = json.loads(result_path.read_text())
    peak = max(peak, int(result.pop('worker_peak_rss_bytes')))
    costs.append({'stage': stage, 'key': key, 'wall_time_seconds': elapsed, 'peak_rss_bytes': peak})
    print(json.dumps(costs[-1]), flush=True)
    return result


def _gate_valid(gate, chronological=False, dwell=False):
    valid = (gate.get('source_free') is True and gate.get('hours') == (8016 if chronological else 5832)
            and gate.get('nodes') == 11
            and gate.get('budget') == 4 and gate.get('decisions') == 48 and gate.get('arms') == (4 if dwell else 3)
            and gate.get('attempts_per_branch') == 24 * 4
            and gate.get('attempts_per_arm') == 24 * 4 * 48
            and gate.get('decision') == 'SOURCE_FREE_RESOURCE_GATE_ONLY')
    if chronological:
        chrono = gate.get('chronological', {})
        valid = (valid and chrono.get('raw_cut_indices') == [0, 4008, 6012, 8016]
                 and set(chrono.get('valid_class_support', ())) >= {
                     'fit_node_cells_after_warmup', 'calibration_positive_hours',
                     'calibration_negative_hours'}
                 and set(chrono.get('parameters', ())) >= {
                     'model', 'full_weight', 'threshold', 'fit_hours', 'calibration_hours', 'probe_hours'})
    if dwell:
        valid = valid and gate.get('hold_hours') == 24
    return valid


def _cells_valid(cells, chronological=False, dwell=False):
    design = _config(chronological, dwell)
    expected = {f'{fit}:K{budget}' for fit in design['scope']['fit_ids'] for budget in design['scope']['budgets']}
    if set(cells) != expected:
        return False
    for key, cell in cells.items():
        if chronological and cell.get('status') == 'unsupported':
            if not isinstance(cell.get('support'), dict) or not cell.get('reason'):
                return False
            continue
        if chronological and cell.get('status') != 'complete':
            return False
        arms = cell.get('arms', {})
        expected_arms = {'public_periodic', 'variance', 'threshold_brier'}
        if dwell:
            expected_arms.add('compiled_periodic_hold')
        if (len(cell.get('decision_hours', ())) != 48 or set(arms) != expected_arms
                or len(cell.get('event', ())) != 48 or len(cell.get('valid', ())) != 48):
            return False
        budget = int(key.rsplit('K', 1)[1])
        if any(len(arms[name].get('pareto_win', ())) != 48
               or set(arms[name].get('future_attempt_counts', ())) != {24 * budget} for name in arms):
            return False
        if dwell and (cell.get('hold_hours') != 24 or cell.get('dwell', {}).get('hold_hours') != 24
                      or any(len(arms[name].get('pareto_win_vs_compiled', ())) != 48
                             or len(arms[name].get('pareto_win_both_controls', ())) != 48
                             or any(key not in arms[name].get('summary', {}) for key in (
                                 'pareto_wins_vs_compiled', 'pareto_wins_both_controls'))
                             for name in arms)):
            return False
        if chronological:
            chrono = cell.get('chronological', {})
            parameters = chrono.get('parameters', {})
            length = PREFIX_HOURS[key.rsplit(':K', 1)[0]]
            cuts = [0, length // 2, 3 * length // 4, length]
            if (chrono.get('raw_cut_indices') != cuts
                    or [parameters.get(name) for name in ('fit_hours', 'calibration_hours', 'probe_hours')]
                    != [right - left for left, right in zip(cuts, cuts[1:])]
                    or not isinstance(parameters.get('model'), dict) or not parameters['model']
                    or parameters.get('flags', {}).get('cold_probe') is not True):
                return False
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--chronological', action='store_true',
                        help='fit on the original prefix first half and probe its final quarter')
    parser.add_argument('--dwell', action='store_true',
                        help='hold each frozen current action for the full 24-hour branch')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-stage', choices=('gate', 'extract', 'evaluate'), help=argparse.SUPPRESS)
    parser.add_argument('--key', default='', help=argparse.SUPPRESS)
    parser.add_argument('--temporary', help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.dwell and not args.chronological:
        parser.error('--dwell requires --chronological')
    design = _config(args.chronological, args.dwell)
    if args.worker_stage:
        if not args.temporary or not args.worker_result:
            parser.error('worker temporary and result paths are required')
        frontier.worker_limits()
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('action-value worker requires one numerical thread')
        _desktop_ready()
        try:
            result = _stage(args.worker_stage, args.key, Path(args.temporary), args.data_root,
                            args.chronological, args.dwell)
        except Exception as error:
            from autorole.data.epa_aqs_pm25_action_value import InsufficientChronologicalSupport
            if not args.chronological or not isinstance(error, InsufficientChronologicalSupport):
                raise
            result = {'status': 'unsupported', 'reason': str(error), 'support': error.support}
        result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        from autorole.data.epa_aqs_pm25_partial_history_evaluator import json_value
        guard._exclusive(Path(args.worker_result), json_value(result))
        return 0
    if not args.actual:
        dry = {'ready': True, 'opens_source': False, 'opens_parent_results': False,
            'writes_output': False, 'decisions': 48,
            'cells': len(design['scope']['fit_ids']) * len(design['scope']['budgets']), 'stage_seconds': STAGE_SECONDS,
            'total_seconds': TOTAL_SECONDS, 'memory_bytes': BYTES}
        if args.dwell:
            dry['hold_hours'] = 24
        print(json.dumps(dry))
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
                return _run_stage(stage, key, directory, args.data_root, started, costs,
                                  args.chronological, args.dwell)
            gate = run('gate')
            if not _gate_valid(gate, args.chronological, args.dwell):
                raise ValueError('source-free action-value gate failed before native extraction')
            # The large parent is verified and opened once; children only receive this private minimum.
            parent = _parent(design)
            compact_fit = _chronological_compact_fit if args.chronological else _compact_fit
            compact = {fit: {str(k): compact_fit(parent['fits'][fit], k) for k in design['scope']['budgets']}
                       for fit in design['scope']['fit_ids']}
            from autorole.data.epa_aqs_pm25_partial_history_evaluator import json_value
            guard._exclusive(directory / 'compact.json', json_value(compact))
            for year in design['scope']['source_years']:
                run('extract', str(year))
            for fit_id in design['scope']['fit_ids']:
                for budget in design['scope']['budgets']:
                    key = f'{fit_id}:K{budget}'
                    cells[key] = run('evaluate', f'{fit_id}:{budget}')
        if not _cells_valid(cells, args.chronological, args.dwell):
            raise ValueError('incomplete action-value cell matrix')
        if args.dwell:
            improved = {name: (sum(bool(a) or bool(b) for a, b in zip(
                cell['arms']['variance']['pareto_win_both_controls'],
                cell['arms']['threshold_brier']['pareto_win_both_controls']))
                if cell.get('status', 'complete') == 'complete' else None)
                        for name, cell in cells.items()}
        else:
            improved = {name: (sum(bool(a) or bool(b) for a, b in zip(
                cell['arms']['variance']['pareto_win'], cell['arms']['threshold_brier']['pareto_win']))
                if cell.get('status', 'complete') == 'complete' else None)
                        for name, cell in cells.items()}
        complete = sum(value is not None for value in improved.values())
        passing = (all(value is not None and value >= 2 for value in improved.values()) if args.dwell
                   else complete >= 2 and sum(value >= 2 for value in improved.values() if value is not None) >= 2)
        if time.monotonic() - started > TOTAL_SECONDS:
            raise TimeoutError('action-value pilot cost exhausted before publication')
        if guard._state() != launch:
            raise RuntimeError('repository changed during action-value run')
        _config(args.chronological, args.dwell)
        result = {'schema': design['schema'], 'id': design['id'], 'parent': design['parent'],
            'source_free_gate': gate, 'cells': cells, 'frozen_parameters': compact,
            'decision': ('INSUFFICIENT_CHRONOLOGICAL_SUPPORT' if args.chronological and complete < 2
                         else ('CONTINUE_FROZEN_LEGAL_VALUE_PREDICTION' if passing
                               else 'DIAGNOSE_ACTION_FAMILY_OR_SATURATION')),
            'decision_windows_with_any_nonbaseline_pareto': improved,
            'scope_warnings': ['training_hindsight_not_causal_policy', 'not_local_execution', 'not_energy_measurement'],
            'provenance': {'commit': launch['commit'], 'launch_state': launch,
                'config_sha256': (DWELL_CONFIG_SHA if args.dwell else
                                  (CHRONOLOGICAL_CONFIG_SHA if args.chronological else CONFIG_SHA)), 'stages': costs,
                'wall_time_seconds': time.monotonic() - started, 'stage_cap_seconds': STAGE_SECONDS,
                'total_cap_seconds': TOTAL_SECONDS, 'address_space_cap_bytes': BYTES,
                'workers': 1, 'numerical_threads': 1}}
        if args.dwell:
            result['hold_hours'] = 24
            result['paired_reference'] = design['paired_reference']
            result['decision_control_set'] = ['public_periodic', 'compiled_periodic_hold']
            result['scope_warnings'].append('periodic_calibrated_branch_not_recalibrated_hold_policy')
        guard._exclusive(output, result)
        print(json.dumps({'output': str(output), 'decision': result['decision']}))
    except Exception as error:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        failure = guard._output_path({'output_json': design['output_json'].replace('.json', f'.failed.{stamp}.json')})
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE', 'launch': launch,
            'config_sha256': (DWELL_CONFIG_SHA if args.dwell else
                              (CHRONOLOGICAL_CONFIG_SHA if args.chronological else CONFIG_SHA)),
            'error_type': type(error).__name__, 'error': str(error),
            'failed_stage': active, 'elapsed_seconds': time.monotonic() - started, 'completed_stages': costs,
            'partial_cells': cells, 'stage_cap_seconds': STAGE_SECONDS, 'total_cap_seconds': TOTAL_SECONDS,
            'address_space_cap_bytes': BYTES})
        raise
    return 0


if __name__ == '__main__':
    main()
