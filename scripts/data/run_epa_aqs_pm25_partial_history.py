#!/usr/bin/env python3
"""One guarded EPA paid-history pilot, after a same-commit annual synthetic gate."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_epa_aqs_pm25_task_loss_factorial as guard

CONFIG_SHA256 = '23ff7656e18f7cfe3d6e2a7f95835c7c765b751c4a9db0d79b4718d420d8f714'
LIMITS = {'benchmark': (120, 1024 ** 3), 'actual': (360, 1024 ** 3), 'support': (60, 1024 ** 3)}


def _config():
    from autorole.data import epa_aqs_pm25_partial_history_evaluator as evaluator
    if hashlib.sha256(evaluator.CONFIG.read_bytes()).hexdigest() != CONFIG_SHA256:
        raise ValueError('paid-history design differs from frozen config')
    return evaluator.load_config()


def _synthetic_annual(year):
    from datetime import timedelta
    import numpy as np
    from autorole.data.epa_aqs_pm25_development import EPAAQSFieldTrace
    from autorole.data.epa_aqs_pm25_paid_history import _readonly
    rng = np.random.default_rng(2026092204 + year)
    hours, nodes = 8760, 11
    time = np.arange(hours)
    values = 14 + 8 * np.sin(2 * np.pi * (time[:, None] - np.arange(nodes)) / 72)
    values += rng.normal(0, .2, values.shape)
    values[rng.random(values.shape) < .02] = np.nan
    start = datetime(year, 1, 1, tzinfo=timezone.utc)
    return EPAAQSFieldTrace('philadelphia', year,
        tuple(start + timedelta(hours=int(hour)) for hour in time),
        tuple(f'synthetic-{node}' for node in range(nodes)),
        _readonly(np.column_stack([np.arange(nodes) * .01, np.arange(nodes) * .02])),
        _readonly(values), _readonly(np.isfinite(values)),
        _readonly(np.full(values.shape, '', dtype='<U1')), {'source_free': True})


def _benchmark():
    from autorole.data.epa_aqs_pm25_partial_history import fit_annual_window_plan
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import evaluate_window_field
    plan = fit_annual_window_plan(_synthetic_annual(2021), offset=0)
    rows, comparisons, checks, details = evaluate_window_field(
        _synthetic_annual(2022), plan, field='synthetic_annual_11node')
    if len(rows) != 6 or len(comparisons) != 4 or details['hours'] != 8760:
        raise ValueError('annual resource gate did not execute full per-field production path')
    return {'source_free': True, 'synthetic_fit_hours': 8760, 'synthetic_evaluation_hours': 8760,
            'nodes': 11, 'fit_plans': 1, 'selection_candidates': len(plan['selection']['candidates']),
            'policy_rows': len(rows), 'comparisons': len(comparisons),
            'oracle_rows': len(details['sampled_oracle']['rows']), 'mechanism_checks': checks,
            'decision': 'SOURCE_FREE_RESOURCE_GATE_ONLY', 'experiment_executed': False}


def _actual(data_root):
    from autorole.data.epa_aqs_pm25_development import load_boundary, load_development_fields, assert_held_unopened
    from autorole.data import epa_aqs_pm25_partial_history_evaluator as evaluator
    # Existing loader checks local ZIP identities, native units, rosters and held boundary;
    # it neither downloads data nor regenerates input archives.
    boundary = load_boundary()
    assert_held_unopened(data_root)
    available = load_development_fields(boundary, root=data_root)
    needed = {(spec[f'{kind}_deployment'], spec[f'{kind}_year'])
              for spec in evaluator.field_specs() for kind in ('fit', 'evaluation')}
    traces = {key: available[key] for key in needed}
    prepared = evaluator.prepare_window_fields(traces)
    result = evaluator.evaluate_window_matrix(prepared)
    assert_held_unopened(data_root)
    result['source_provenance'] = {f'{key[0]}_{key[1]}': evaluator.json_value(trace.audit)
                                    for key, trace in traces.items()}
    return result


def _training_support(data_root):
    """Availability-only diagnosis: no model, labels, or evaluation-year metrics."""
    import numpy as np
    from autorole.data.epa_aqs_pm25_development import load_boundary, load_development_fields
    from autorole.data.epa_aqs_pm25_partial_history import _local_times
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    available = load_development_fields(load_boundary(), root=data_root, years=(2021, 2022))
    needed = sorted({(row['fit_deployment'], row['fit_year']) for row in field_specs()})
    offsets = {'philadelphia': -5, 'chicago': -6, 'minneapolis': -6}
    fields = {}
    for key in needed:
        trace = available[key]
        times = _local_times(trace, offsets[key[0]])
        month = np.array([time.month for time in times])
        rows = []
        for index, node in enumerate(trace.node_ids):
            seen = np.flatnonzero(trace.observed[:, index])
            rows.append({'node': node, 'annual_observed': len(seen),
                'Jan_Aug_observed': int(trace.observed[month <= 8, index].sum()),
                'Sep_Dec_observed': int(trace.observed[month >= 9, index].sum()),
                'first_observed': times[int(seen[0])].isoformat() if len(seen) else None,
                'last_observed': times[int(seen[-1])].isoformat() if len(seen) else None,
                'monthly_observed': {str(m): int(trace.observed[month == m, index].sum()) for m in range(1, 13)}})
        cuts = []
        for m in range(9, 13):
            known = trace.observed[month < m]
            common = known.astype(int).T @ known.astype(int)
            pairs = (known[:-1] & known[1:]).sum(axis=0)
            cuts.append({'calibration_start_month': m, 'minimum_node_observed': int(known.sum(axis=0).min()),
                'minimum_pair_common': int(common.min()), 'minimum_node_consecutive_pairs': int(pairs.min()),
                'calibration_calendar_hours': int((month >= m).sum()),
                'fit_support_pass': bool(known.sum(axis=0).min() >= 48 and common.min() >= 24 and pairs.min() >= 24)})
        fields[f'{key[0]}_{key[1]}'] = {'archive_sha256': trace.audit['archive_sha256'],
                                      'nodes': rows, 'availability_only_calendar_cuts': cuts}
    return {'scope': 'FIT_YEAR_AVAILABILITY_ONLY_NOT_MODEL_PERFORMANCE', 'fields': fields,
            'held_values_opened': False, 'models_fitted': False, 'evaluation_metrics_computed': False}


def _worker(mode, data_root, result_path):
    seconds, memory = LIMITS[mode]
    resource.setrlimit(resource.RLIMIT_AS, (memory, memory))
    resource.setrlimit(resource.RLIMIT_CPU, (seconds, seconds))
    signal.alarm(seconds)
    if any(os.environ.get(name) != '1' for name in guard.THREADS):
        raise RuntimeError('paid-history worker requires one numerical thread')
    _config()
    result = (_benchmark() if mode == 'benchmark' else
              _training_support(data_root) if mode == 'support' else _actual(data_root))
    result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    guard._exclusive(Path(result_path), result)


def _bounded_worker(mode, data_root):
    seconds, memory = LIMITS[mode]
    with tempfile.TemporaryDirectory(prefix='autorole-paid-history-') as temporary:
        path = Path(temporary) / 'result.json'
        elapsed, peak = guard._run(['ionice', '-c', '3', sys.executable, str(Path(__file__).resolve()),
            '--worker', mode, '--data-root', str(data_root), '--worker-result', str(path)], seconds, memory)
        result = json.loads(path.read_text())
        peak = max(peak, int(result.pop('worker_peak_rss_bytes')))
        if peak > memory:
            raise MemoryError('paid-history worker exceeded memory limit')
        return result, {'wall_time_seconds': elapsed, 'peak_rss_bytes': peak,
                        'address_space_cap_bytes': memory, 'wall_cap_seconds': seconds,
                        'numerical_threads': 1, 'workers': 1}


def _gate_valid(result):
    return (result.get('source_free') is True and result.get('nodes') == 11
            and result.get('synthetic_fit_hours') == result.get('synthetic_evaluation_hours') == 8760
            and result.get('policy_rows') == 6 and result.get('comparisons') == 4
            and result.get('oracle_rows') == 96
            and result.get('experiment_executed') is False
            and all(result.get('mechanism_checks', {}).get(key) is True for key in (
                'hidden_value_and_missingness_prefix_invariance', 'future_value_action_prefix_invariance',
                'observation_conditioned_action_difference')))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--actual', action='store_true')
    mode.add_argument('--benchmark', action='store_true')
    mode.add_argument('--support-audit', action='store_true')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker', choices=tuple(LIMITS), help=argparse.SUPPRESS)
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        if not args.worker_result:
            parser.error('worker result is required')
        _worker(args.worker, args.data_root, args.worker_result)
        return 0
    for name in guard.THREADS:
        os.environ[name] = '1'
    config = _config()
    if not args.actual and not args.benchmark and not args.support_audit:
        print(json.dumps({'ready': True, 'opens_source': False, 'writes_output': False,
                          'rows': 24, 'comparisons': 16, 'limits': LIMITS}))
        return 0
    launch = guard._state()
    if launch['tracked_diff']:
        raise RuntimeError('commit tracked implementation changes before a timed run')
    if args.support_audit:
        support_config = {**config, 'output_json': 'outputs/p1r_epa_aqs/epa_aqs_pm25_partial_history_fit_support_audit_v1.json'}
        output = guard._output_path(support_config)
        guard._machine_ready()
        result, cost = _bounded_worker('support', args.data_root)
        if guard._state() != launch:
            raise RuntimeError('repository changed during availability audit')
        result['provenance'] = {**cost, 'commit': launch['commit'], 'config_sha256': CONFIG_SHA256}
        guard._exclusive(output, result)
        print(json.dumps({'output': str(output), 'resources': cost}))
        return 0
    output = guard._output_path(config) if args.actual else None
    guard._machine_ready()
    benchmark, benchmark_cost, cost, result, phase = None, None, None, None, 'benchmark'
    try:
        benchmark, benchmark_cost = _bounded_worker('benchmark', args.data_root)
        if not _gate_valid(benchmark):
            raise RuntimeError('annual production gate failed its semantic or scope checks')
        if args.benchmark:
            if guard._state() != launch:
                raise RuntimeError('repository changed during benchmark')
            print(json.dumps({**benchmark, 'resources': benchmark_cost, 'commit': launch['commit']}))
            return 0
        guard._machine_ready()
        phase = 'actual'
        result, cost = _bounded_worker('actual', args.data_root)
        if guard._state() != launch:
            raise RuntimeError('repository changed during paid-history run')
        _config()
        result['provenance'] = {**cost, 'commit': launch['commit'], 'config_sha256': CONFIG_SHA256,
                                'tracked_worktree_clean': True, 'launch_status': launch['status'],
                                'source_free_benchmark': benchmark, 'benchmark_resources': benchmark_cost}
        if guard._output_path(config) != output:
            raise ValueError('output identity changed during execution')
        guard._exclusive(output, result)
        print(json.dumps({'output': str(output), 'decision': result['decision'], 'resources': cost}))
        return 0
    except Exception as error:
        # Failed attempts remain inspectable, without occupying/overwriting final result.
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        failure_config = {**config, 'output_json': config['output_json'].replace('.json', f'.failed.{stamp}.json')}
        failure = guard._output_path(failure_config)
        guard._exclusive(failure, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE',
            'phase': phase, 'error_type': type(error).__name__, 'error': str(error),
            'commit': launch['commit'], 'config_sha256': CONFIG_SHA256,
            'native_worker_started': phase == 'actual', 'benchmark': benchmark,
            'benchmark_resources_if_available': benchmark_cost,
            'computed_result_if_available': result, 'resources_if_available': cost})
        print(json.dumps({'failure_artifact': str(failure), 'phase': phase}), file=sys.stderr)
        raise


if __name__ == '__main__':
    raise SystemExit(main())
