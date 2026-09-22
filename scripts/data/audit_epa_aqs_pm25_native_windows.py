#!/usr/bin/env python3
"""Bounded post-hoc utility attribution on 32 fixed, previously consumed windows."""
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

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_epa_aqs_pm25_task_loss_factorial as guard
from audit_epa_aqs_pm25_partial_history_result import PARENT, PARENT_SHA
from run_epa_aqs_pm25_partial_history import CONFIG_SHA256, _config
from autorole.data.epa_aqs_pm25_paid_history import PaidView
from autorole.data.epa_aqs_pm25_partial_history import fixed_grid, posterior_scores
from autorole.data.epa_aqs_pm25_window_gaussian import (
    GaussianWindowModel, WindowPosterior, condition_current, posterior_window,
    select_information, threshold_brier_gain,
)

OUTPUT = 'outputs/p1r_epa_aqs/epa_aqs_pm25_native_window_attribution_v1.json'
SECONDS, BYTES = 25, 1024 ** 3


def paid_view(raw, attempted, hour):
    """Reconstruct the original past-only cut, including paid failed acquisitions."""
    if (raw.shape != attempted.shape or raw.ndim != 2 or attempted.dtype != np.bool_
            or not isinstance(hour, int) or not 24 <= hour < len(raw)):
        raise ValueError('invalid paid history shape or decision hour')
    values = np.where(attempted[hour - 24:hour], raw[hour - 24:hour], np.nan)
    return PaidView(np.arange(hour - 24, hour), values, attempted[hour - 24:hour].copy(),
                    int(attempted[:hour].sum()),
                    int((attempted[:hour] & np.isfinite(raw[:hour])).sum()))


def utility_review(model, prior):
    """Reproduce the frozen greedy rule; reordering is diagnostic, never a successor."""
    n = len(model.mean)
    cross = prior.covariance[:n, n:]
    current = prior.covariance[n:, n:] + np.diag(model.measurement_nugget)
    variance = np.diag(prior.covariance)[:n]
    selected, steps = [], []
    for _ in range(4):
        utilities = {}
        for node in range(n):
            if node in selected:
                continue
            subset = selected + [node]
            columns = cross[:, subset]
            reduction = np.sum(columns * np.linalg.solve(current[np.ix_(subset, subset)], columns.T).T, axis=1)
            utilities[node] = float(threshold_brier_gain(prior.mean[:n], variance, reduction).sum())
        best, best_value = -1, -np.inf
        for node, utility in utilities.items():
            if utility > best_value + 1e-12:
                best, best_value = node, utility
        maximum, minimum = max(utilities.values()), min(utilities.values())
        steps.append({'selected': best, 'utilities': utilities, 'maximum': maximum,
                      'utility_range': maximum - minimum, 'selected_gap': maximum - best_value,
                      'all_candidates_within_absolute_tie_tolerance': maximum - minimum <= 1e-12})
        selected.append(best)
    expected = list(select_information(model, prior, budget=4, objective='threshold_brier'))
    if sorted(selected) != expected:
        raise ValueError('diagnostic utility loop differs from frozen production selection')
    # Exact array permutation isolates selector order; do not introduce a new posterior fit.
    reverse = np.arange(n - 1, -1, -1)
    joint = np.r_[reverse, reverse + n]
    reordered = GaussianWindowModel(model.mean[reverse], model.spatial_covariance[np.ix_(reverse, reverse)],
                                   model.rho, model.window, model.nugget_fraction)
    reordered_prior = WindowPosterior(prior.mean[joint], prior.covariance[np.ix_(joint, joint)])
    choice = select_information(reordered, reordered_prior, budget=4, objective='threshold_brier')
    physical = sorted(int(reverse[node]) for node in choice)
    return {'risk_selected_given_history': expected, 'reverse_order_physical_selection': physical,
            'risk_order_sensitive': physical != expected, 'greedy_steps': steps}


def inspect_window(model, raw, saved, hour):
    n = len(model.mean)
    bits = saved['attempted_node_bitmasks']
    if (len(bits) != len(raw) or len(saved['field_scores']) != len(raw)
            or any(type(b) is not int or not 0 <= b < 1 << n or b.bit_count() != 4 for b in bits)):
        raise ValueError('invalid saved action budget or clock')
    attempted = (np.asarray(bits)[:, None] & (1 << np.arange(n))) != 0
    view = paid_view(raw, attempted, hour)
    prior = posterior_window(model, view, before_next=True)
    result = utility_review(model, prior)
    selected = tuple(int(node) for node in np.flatnonzero(attempted[hour]))
    if saved['policy'] == 'threshold_brier':
        expected = result['risk_selected_given_history']
    elif saved['policy'] == 'public_periodic':
        expected = sorted((4 * hour + j) % n for j in range(4))
    else:
        raise ValueError('only the two predeclared history policies are admitted')
    if list(selected) != expected:
        raise ValueError('reconstructed action differs from saved action')
    posterior = condition_current(model, prior, selected, raw[hour, list(selected)])
    score = float(np.sort(posterior_scores(posterior))[-2])
    error = abs(score - saved['field_scores'][hour])
    if not np.isfinite(error) or error > 1e-10:
        raise ValueError('reconstructed score differs from saved score')
    # Native outcomes are used ONLY below, for post-acquisition residual diagnostics.
    truth_window = raw[hour - 23:hour + 1]
    counts = np.isfinite(truth_window).sum(axis=0)
    means = np.divide(np.nansum(truth_window, axis=0), counts,
                      out=np.full(n, np.nan), where=counts > 0)
    sd = np.sqrt(np.diag(posterior.covariance)[:n])
    nodes = []
    for node in range(n):
        valid = counts[node] >= 18
        residual = float(means[node] - posterior.mean[node]) if valid else None
        nodes.append({'node_index': node, 'paid_past24h_samples': int(view.known_counts[node]),
            'raw_target_window_samples': int(counts[node]), 'complete_raw_window': bool(counts[node] == 24),
            'posterior_mean_ug_m3': float(posterior.mean[node]), 'posterior_SD_ug_m3': float(sd[node]),
            'residual_ug_m3': residual, 'residual_over_SD': residual / float(sd[node]) if valid else None})
    return {**result, 'hour': hour, 'observed_policy': saved['policy'], 'saved_selected': selected,
            'saved_action_reproduced': True, 'saved_score_absolute_error': error, 'nodes': nodes}


def _desktop_ready():
    guard._machine_ready()
    pressure = Path('/proc/pressure/memory').read_text().splitlines()[0].split()
    if float(next(item.split('=')[1] for item in pressure if item.startswith('avg10='))) > .1:
        raise RuntimeError('desktop memory pressure returned; defer native diagnostic')


def _native(root):
    from autorole.data.epa_aqs_pm25_development import load_boundary, load_development_fields, assert_held_unopened
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs, json_value
    _config()
    payload = PARENT.read_bytes()
    if hashlib.sha256(payload).hexdigest() != PARENT_SHA:
        raise ValueError('v2 parent artifact changed')
    parent = json.loads(payload)
    _desktop_ready()
    traces = load_development_fields(load_boundary(), root=root, years=(2022, 2023))
    _desktop_ready()
    rows = []
    endpoints = [int(h) + 1 for h in fixed_grid(8760)[::12]]
    for spec in field_specs():
        trace = traces[spec['evaluation_deployment'], spec['evaluation_year']]
        field = spec['id']
        metadata = parent['fields'][field]
        source_key = f'{trace.deployment}_{trace.year}'
        if (trace.node_ids != tuple(metadata['node_ids']) or len(trace.values) != metadata['hours']
                or not np.array_equal(trace.coordinates_lat_lon, metadata['coordinates_lat_lon'])
                or trace.audit['archive_sha256'] != parent['source_provenance'][source_key]['archive_sha256']):
            raise ValueError('native trace identity differs from the frozen parent')
        for policy in ('threshold_brier', 'public_periodic'):
            saved = next(row for row in parent['rows'] if row['field'] == field and row['policy'] == policy)
            model = GaussianWindowModel(**parent['fits'][saved['fit_id']]['model'])
            for hour in endpoints:
                _desktop_ready()
                rows.append({'field': field, **inspect_window(model, trace.values, saved, hour)})
    assert_held_unopened(root)
    return json_value({'schema': 'autorole.epa_native_window_attribution.v1', 'rows': rows,
        'endpoints': endpoints, 'parent_sha256': PARENT_SHA,
        'source_archives': {str(key[1]): trace.audit['archive_sha256'] for key, trace in traces.items()},
        'decision': 'FIXED_WINDOW_ATTRIBUTION_COMPLETE_NOT_POLICY_PERFORMANCE',
        'boundaries': {'posthoc': True, 'held_values_opened': False, 'models_fitted': False,
            'closed_loop_native_replay': False, 'native_tie_frequency_population_estimate': False,
            'joint_field_probability': False, 'new_policy_performance_claim': False},
        'interpretation': 'Only32 fixed decision times with64 paid-history views. Order sensitivity '
            'isolates an index effect at those views, not its trajectory loss. Complete raw windows '
            'support descriptive residual/SD checks; incomplete-window truth differs from the latent target.'})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    parser.add_argument('--data-root', default='/home/dodo/projects/datasets/epa_aqs_pm25')
    parser.add_argument('--worker-result', help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker_result:
        resource.setrlimit(resource.RLIMIT_AS, (BYTES, BYTES))
        resource.setrlimit(resource.RLIMIT_CPU, (SECONDS, SECONDS))
        signal.alarm(SECONDS)
        if any(os.environ.get(name) != '1' for name in guard.THREADS):
            raise RuntimeError('native attribution requires one numerical thread')
        result = _native(args.data_root)
        result['worker_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
        guard._exclusive(Path(args.worker_result), result)
        return 0
    if not args.actual:
        print(json.dumps({'opens_native': False, 'writes_output': False, 'decision_windows': 32,
                          'history_views': 64, 'seconds_cap': SECONDS, 'memory_cap_bytes': BYTES}))
        return 0
    launch = guard._state()
    if launch['tracked_diff']:
        raise RuntimeError('commit implementation before native attribution')
    output = guard._output_path({'output_json': OUTPUT})
    _desktop_ready()
    try:
        with tempfile.TemporaryDirectory(prefix='autorole-native-window-') as temporary:
            result_path = Path(temporary) / 'result.json'
            elapsed, peak = guard._run(['nice', '-n', '19', 'ionice', '-c', '3', sys.executable,
                str(Path(__file__).resolve()), '--data-root', args.data_root,
                '--worker-result', str(result_path)], SECONDS, BYTES)
            result = json.loads(result_path.read_text())
        peak = max(peak, int(result.pop('worker_peak_rss_bytes')))
        if guard._state() != launch:
            raise RuntimeError('repository changed during native attribution')
        result['provenance'] = {'commit': launch['commit'], 'config_sha256': CONFIG_SHA256,
            'wall_time_seconds': elapsed, 'peak_rss_bytes': peak, 'wall_cap_seconds': SECONDS,
            'address_space_cap_bytes': BYTES, 'numerical_threads': 1, 'workers': 1}
        guard._exclusive(output, result)
        print(json.dumps({'output': str(output), 'rows': len(result['rows']), 'resources': result['provenance']}))
    except Exception as error:
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        failure = guard._output_path({'output_json': OUTPUT.replace('.json', f'.failed.{stamp}.json')})
        guard._exclusive(failure, {'status': 'FAILED_DIAGNOSTIC_NOT_SCIENTIFIC_NEGATIVE',
            'commit': launch['commit'], 'error_type': type(error).__name__, 'error': str(error),
            'wall_cap_seconds': SECONDS, 'address_space_cap_bytes': BYTES})
        raise
    return 0


if __name__ == '__main__':
    main()
