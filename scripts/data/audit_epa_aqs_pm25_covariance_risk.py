#!/usr/bin/env python3
"""Post-hoc, source-free Gaussian covariance-risk sanity audit for E1."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'src'), str(Path(__file__).resolve().parent)]
import run_epa_aqs_pm25_estimator_control as runner
import run_epa_aqs_pm25_task_loss_factorial as guard
from audit_epa_aqs_pm25_native_windows import _desktop_ready
from autorole.data.epa_aqs_pm25_partial_history import replay_window_policy
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

E1 = ROOT / 'outputs/p1r_epa_aqs/epa_aqs_pm25_peer_covariance_control_v1.json'
E1_SHA = '2f268d3b518478ff213a6b0ba22b198cf57cd2424a9a59a0e23690682da1ac0a'
E1_SIZE = 10887848
PEER_CONFIG_SHA = '1773f1fc068cb366e794017e9b57742db985b87d4fdcda16cc75633ae57fcc9d'
OUTPUT = 'outputs/p1r_epa_aqs/epa_aqs_pm25_covariance_risk_sanity_v1.json'
SECONDS, BYTES = 25, 1024 ** 3
BUDGETS = (2, 4)


def _check_covariance(covariance):
    covariance = np.asarray(covariance, dtype=float)
    scale = max(1., float(np.max(np.abs(covariance))))
    if (covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.T, rtol=0, atol=1e-8 * scale)
            or np.linalg.eigvalsh(covariance).min() < -1e-8 * scale):
        raise ValueError('invalid covariance or PSD tolerance failure')
    return covariance


def _phase_count(nodes, budget):
    if not isinstance(nodes, int) or nodes < 2 or budget not in BUDGETS or budget > nodes:
        raise ValueError('invalid public periodic phase family')
    return nodes // int(np.gcd(nodes, budget))


def _mask(hours, nodes, budget, phase):
    if not isinstance(hours, int) or hours < 1 or not isinstance(phase, int) or not 0 <= phase < _phase_count(nodes, budget):
        raise ValueError('invalid public periodic paid mask')
    mask = np.zeros((hours, nodes), dtype=bool)
    for hour in range(hours):
        mask[hour, [((budget * (hour + phase) + j) % nodes) for j in range(budget)]] = True
    return mask


def _weights(model_covariance, true_covariance, rho, nugget, paid):
    model_covariance, true_covariance = _check_covariance(model_covariance), _check_covariance(true_covariance)
    if paid.ndim != 2 or paid.dtype != np.bool_:
        raise ValueError('risk audit requires a boolean paid mask')
    nodes, window = true_covariance.shape[0], paid.shape[0]
    if paid.shape != (window, nodes) or window < 1:
        raise ValueError('risk audit requires a nonempty paid mask')
    times, origins = np.nonzero(paid)
    if not len(times):
        raise ValueError('public periodic view cannot be empty')
    temporal = rho ** np.abs(np.arange(window)[:, None] - np.arange(window)[None, :])
    rolling = temporal.mean(axis=0)
    q = temporal.mean() * true_covariance
    s_true = true_covariance[np.ix_(origins, origins)] * temporal[np.ix_(times, times)]
    s_model = model_covariance[np.ix_(origins, origins)] * temporal[np.ix_(times, times)]
    s_true += np.diag(np.diag(true_covariance)[origins] * nugget)
    s_model += np.diag(np.diag(model_covariance)[origins] * nugget)
    b_true = true_covariance[:, origins] * rolling[times]
    b_model = model_covariance[:, origins] * rolling[times]
    return np.linalg.solve(s_model, b_model.T).T, q, s_true, b_true


def risk_row(full, diagonal, budget, phase, truth_world):
    if (truth_world not in ('full_covariance', 'diagonal_covariance')
            or not np.array_equal(full.mean, diagonal.mean)
            or (full.rho, full.window, full.nugget_fraction)
               != (diagonal.rho, diagonal.window, diagonal.nugget_fraction)
            or not np.array_equal(diagonal.spatial_covariance,
                                  np.diag(np.diag(full.spatial_covariance)))):
        raise ValueError('risk worlds require matched priors and a diagonal-only ablation')
    true = full.spatial_covariance if truth_world == 'full_covariance' else diagonal.spatial_covariance
    paid = _mask(full.window, len(full.mean), budget, phase)
    values = {}
    for name, model in (('full_covariance', full), ('diagonal_covariance', diagonal)):
        weight, q, s_true, b_true = _weights(model.spatial_covariance, true, model.rho,
                                              model.nugget_fraction, paid)
        risk = np.diag(q - weight @ b_true.T - b_true @ weight.T + weight @ s_true @ weight.T)
        if not np.isfinite(risk).all() or np.min(risk) < -1e-8 * max(1., float(np.max(np.abs(q)))):
            raise ValueError('nonfinite or negative expected Gaussian risk')
        values[name] = (weight, risk, q, s_true)
    correct = truth_world
    wrong = 'diagonal_covariance' if correct == 'full_covariance' else 'full_covariance'
    gap = np.diag((values[wrong][0] - values[correct][0]) @ values[correct][3]
                  @ (values[wrong][0] - values[correct][0]).T)
    observed = values[wrong][1] - values[correct][1]
    tolerance = 1e-8 * max(1., float(np.max(np.abs(values[correct][2]))))
    if np.min(observed) < -tolerance or not np.allclose(observed, gap, rtol=0, atol=tolerance):
        raise ValueError('Gaussian covariance risk dominance identity failed')
    return {'budget': budget, 'phase': phase, 'truth_world': truth_world,
            'full_covariance_mean_node_risk': float(values['full_covariance'][1].mean()),
            'diagonal_covariance_mean_node_risk': float(values['diagonal_covariance'][1].mean()),
            'wrong_minus_correct_mean_risk': float(observed.mean()),
            'weight_identity_mean_gap': float(gap.mean()), 'dominance_pass': True}


def _parity(model, budget, phase):
    period = _phase_count(len(model.mean), budget)
    hours = model.window + period - 1
    tape = model.mean + np.sin(np.arange(hours)[:, None] + np.arange(len(model.mean))[None, :])
    run = replay_window_policy(tape, model, policy='public_periodic', budget=budget)
    endpoint = model.window - 1 + phase
    paid = _mask(model.window, len(model.mean), budget, phase)
    if not np.array_equal(paid, run.attempted[phase:endpoint + 1]):
        raise ValueError('phase mask is not an actual public-schedule time shift')
    weight, _, _, _ = _weights(model.spatial_covariance, model.spatial_covariance, model.rho,
                               model.nugget_fraction, paid)
    values = tape[phase:endpoint + 1][paid]
    expected = model.mean + weight @ (values - model.mean[np.nonzero(paid)[1]])
    error = float(np.max(np.abs(run.means[endpoint] - expected)))
    if not np.isfinite(error) or error > 1e-10:
        raise ValueError('production posterior-window mean parity failed')
    return error


def audit(fits):
    rows, aggregates, max_parity = [], [], 0.
    if (len(fits) != 3 or sorted(len(entry.get('frozen_parent', {}).get('model', {}).get('mean', ()))
                                for entry in fits.values()) != [7, 8, 11]):
        raise ValueError('E1 risk audit requires frozen N7/N8/N11 fits')
    for fit_id, entry in sorted(fits.items()):
        parent = entry['frozen_parent']
        full = GaussianWindowModel(**parent['model'])
        if full.window != 24:
            raise ValueError('frozen E1 model window changed')
        diagonal = GaussianWindowModel(full.mean, np.diag(np.diag(full.spatial_covariance)),
                                       full.rho, full.window, full.nugget_fraction)
        for budget in BUDGETS:
            phase_count = _phase_count(len(full.mean), budget)
            for phase in range(phase_count):
                for model in (full, diagonal):
                    max_parity = max(max_parity, _parity(model, budget, phase))
                for world in ('full_covariance', 'diagonal_covariance'):
                    rows.append({'fit_id': fit_id, **risk_row(full, diagonal, budget, phase, world)})
            for world in ('full_covariance', 'diagonal_covariance'):
                subset = [row for row in rows if row['fit_id'] == fit_id and row['budget'] == budget
                          and row['truth_world'] == world]
                aggregates.append({'fit_id': fit_id, 'budget': budget, 'truth_world': world,
                    'phases': phase_count, 'mean_wrong_minus_correct_risk': float(np.mean(
                        [row['wrong_minus_correct_mean_risk'] for row in subset])),
                    'full_covariance_mean_node_risk': float(np.mean(
                        [row['full_covariance_mean_node_risk'] for row in subset])),
                    'diagonal_covariance_mean_node_risk': float(np.mean(
                        [row['diagonal_covariance_mean_node_risk'] for row in subset])),
                    'all_dominance_pass': all(row['dominance_pass'] for row in subset)})
    if len(rows) != 84 or len(aggregates) != 12:
        raise ValueError('E1 risk audit requires 84 phase/world rows and 12 aggregates')
    return {'rows': rows, 'aggregates': aggregates, 'max_parity_error': max_parity,
            'identity_pass_count': sum(row['dominance_pass'] for row in rows),
            'dominance_pass_count': sum(row['dominance_pass'] for row in rows)}


def _parent():
    runner._config(True)
    raw = E1.read_bytes()
    if len(raw) != E1_SIZE or hashlib.sha256(raw).hexdigest() != E1_SHA:
        raise ValueError('frozen E1 artifact hash or size changed')
    value = json.loads(raw)
    if value.get('provenance', {}).get('config_sha256') != PEER_CONFIG_SHA:
        raise ValueError('frozen E1 peer config reference changed')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--actual', action='store_true')
    args = parser.parse_args(argv)
    if not args.actual:
        print(json.dumps({'ready': True, 'opens_raw_dataset': False, 'opens_E1': False,
                          'writes_output': False, 'posthoc_analysis': True}))
        return 0
    if runner._numerical_dirty():
        raise RuntimeError('commit numerical implementation/config/script changes before timed audit')
    if any(os.environ.get(name) != '1' for name in guard.THREADS):
        raise RuntimeError('audit requires one numerical thread')
    _desktop_ready()
    runner._worker_limits()
    started, launch = time.monotonic(), guard._state()
    output = guard._output_path({'output_json': OUTPUT})
    try:
        result = audit(_parent()['fits'])
        elapsed = time.monotonic() - started
        if elapsed > SECONDS or guard._state() != launch:
            raise RuntimeError('audit exceeded budget or repository changed during snapshot')
    except Exception as error:
        failed = guard._output_path({'output_json': OUTPUT.replace('.json', f'.failed.{time.time_ns()}.json')})
        guard._exclusive(failed, {'status': 'FAILED_EXECUTION_NOT_SCIENTIFIC_NEGATIVE',
            'commit': launch['commit'], 'elapsed_seconds': time.monotonic() - started,
            'error_type': type(error).__name__, 'error': str(error), 'source_hash': E1_SHA})
        raise
    result.update({'id': 'epa_aqs_pm25_covariance_risk_sanity_v1', 'posthoc_analysis': True,
        'source_free_algebra': True, 'source_path': str(E1.relative_to(ROOT)),
        'source_hash': E1_SHA, 'source_size_bytes': E1_SIZE,
        'provenance': {'commit': launch['commit'], 'command': [sys.executable, str(Path(__file__).resolve()),
                       *(argv if argv is not None else sys.argv[1:])], 'launch_state': launch,
                       'elapsed_seconds': elapsed, 'peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                       'workers': 1, 'numerical_threads': 1, 'wall_seconds_cap': SECONDS,
                       'address_space_cap_bytes': BYTES},
        'boundaries': {'native_covariance_shift_proven': False, 'role_gain': False,
                       'measured_energy': False, 'distributed_deployment': False,
                       'fresh_confirmation': False, 'Gaussian_world_is_algebraic_assumption_only': True}})
    guard._exclusive(output, result)
    print(json.dumps({'output': str(output), 'identity_pass_count': result['identity_pass_count'],
                      'dominance_pass_count': result['dominance_pass_count'], 'elapsed_seconds': elapsed}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
