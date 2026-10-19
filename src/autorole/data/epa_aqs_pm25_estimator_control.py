"""Four readouts/decoders on identical paid histories, with no fitting or selection."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_partial_history import (
    _local_times, fit_alarm_threshold, replay_window_policy, rolling_truth,
)
from autorole.data.epa_aqs_pm25_partial_history_metrics import metric_row, paired_episode_comparison
from autorole.data.epa_aqs_pm25_history_estimators import (
    history_point_replay, point_readout, point_metric_row,
)
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

ARMS = ('gaussian_probability', 'gaussian_mean', 'causal_hold', 'bracketed_linear')
BUDGETS = (2, 4)


def calibration_slice(trace, plan):
    split = plan['training_hours']
    local = _local_times(trace, plan['offset'])
    if (f'{trace.deployment}_{trace.year}' != plan['fit_id'] or len(local) != 8760
            or trace.node_ids != tuple(plan['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, plan['coordinates_lat_lon'])
            or not 0 < split < len(local) or len(local)-split != plan['calibration_hours']
            or local[split].month != plan['calibration_start_month']
            or (local[split].day, local[split].hour) != (1, 0)):
        raise ValueError('frozen calibration identity changed')
    return replace(trace, timestamps_gmt=trace.timestamps_gmt[split:],
        values=_readonly(trace.values[split:]), observed=_readonly(trace.observed[split:]),
        qualifiers=_readonly(trace.qualifiers[split:]))


def _replays(trace, plan, budget):
    if budget not in BUDGETS or isinstance(budget, bool):
        raise ValueError('budget outside frozen estimator control')
    model = GaussianWindowModel(**plan['model'])
    if model.window != 24:
        raise ValueError('estimator control requires the same24hour window')
    probability = replay_window_policy(trace.values, model, policy='public_periodic', budget=budget)
    runs = {'gaussian_probability': probability, 'gaussian_mean': point_readout(probability)}
    for arm, method in (('causal_hold', 'hold'), ('bracketed_linear', 'linear')):
        runs[arm] = history_point_replay(probability.acquired, probability.attempted,
                                       model.mean, method=method, window=model.window)
    return runs


def calibrate_control(trace, plan, budget):
    truth = rolling_truth(trace)
    negative = truth.field_valid & ~truth.field_event
    calibrations = {}
    for arm, run in _replays(trace, plan, budget).items():
        threshold = fit_alarm_threshold(run.field_scores, truth.field_event, truth.field_valid,
            score_kind='probability' if arm == ARMS[0] else 'ranking')
        summary = {'threshold': threshold, 'negative_hours': int(negative.sum()),
            'false_alarm_hours': int((negative & (run.field_scores >= threshold)).sum()),
            'sensing_attempts': run.total_attempts, 'successful_sensing': run.total_successes,
            'field_scores': run.field_scores.tolist()}
        if arm == ARMS[0] and summary != plan['calibration'][str(budget)]:
            raise ValueError('probability parent calibration was not exactly reproduced')
        calibrations[arm] = summary
    return {'budget': budget, 'arms': calibrations, 'parent_reproduced': True}


def evaluate_control(trace, plan, calibration, budget, *, field, reference):
    if calibration['budget'] != budget or set(calibration['arms']) != set(ARMS):
        raise ValueError('calibration arm or budget mismatch')
    truth = rolling_truth(trace)
    months = tuple(t.strftime('%Y-%m') for t in _local_times(trace, plan['offset']))
    rows = []
    runs = _replays(trace, plan, budget)
    original = runs[ARMS[0]]
    for arm, run in runs.items():
        if (run.total_attempts != budget*len(trace.values)
                or not np.array_equal(run.attempted, original.attempted)
                or not np.array_equal(run.acquired, original.acquired, equal_nan=True)):
            raise ValueError('decoder changed acquisition or missing attempt costs')
        metric = metric_row if arm == ARMS[0] else point_metric_row
        row = metric(trace, truth, run, threshold=calibration['arms'][arm]['threshold'],
                     months=months, policy=f'public_periodic_K{budget}')
        row.update({'field': field, 'fit_id': plan['fit_id'],
                    'budget_matched': budget == 4, 'budget': budget})
        if arm == ARMS[0] and reference is not None:
            old = next(r for r in reference['rows'] if r['budget'] == budget)
            if row != old:
                raise ValueError('probability parent evaluation was not exactly reproduced')
        row.update({'arm': arm, 'policy': f'{arm}_K{budget}'})
        rows.append(row)
    return {'budget': budget, 'field': field, 'rows': rows,
            'parent_reproduced': reference is not None}


def _contrast(candidate, control, *, field):
    result = paired_episode_comparison(candidate, control, field=field, base_seed=2026101901)
    result['strict_superiority_pass'] = result.pop('pass')
    result['observed_primary_preservation'] = bool(result['status'] == 'SUPPORTED_COMPARISON'
        and candidate['episodes']['detected_within6h'] >= control['episodes']['detected_within6h']
        and result['nonworse_false_alarm'])
    result['statistical_noninferiority_claim'] = False
    a = candidate['node_error']['all_valid_nodes']['MSE_ug_m3_squared']
    b = control['node_error']['all_valid_nodes']['MSE_ug_m3_squared']
    result['absolute_MSE_change_ug_m3_squared'] = a-b if a is not None and b is not None else None
    result['relative_MSE_change'] = a/b-1 if a is not None and b is not None and b > 0 else None
    result['equal_attempt_budget'] = candidate['attempts'] == control['attempts']
    return result


def compare_controls(rows, *, field):
    by_key = {(r['arm'], r['budget']): r for r in rows}
    if len(rows) != 8 or set(by_key) != {(arm, k) for arm in ARMS for k in BUDGETS}:
        raise ValueError('complete unique fourarm twobudget matrix required')
    compare = lambda arm, k, other, j: _contrast(by_key[arm, k], by_key[other, j], field=field)
    return {'same_budget': [compare(arm, k, ARMS[0], k) for k in BUDGETS for arm in ARMS[1:]],
        'shared_readout': [compare(arm, k, 'gaussian_mean', k) for k in BUDGETS for arm in ARMS[2:]],
        'rate_frontier': [compare(arm, 2, other, 4) for arm in ARMS for other in ARMS]}


def assemble_controls(fields, plans):
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    if set(fields) != {spec['id'] for spec in field_specs()}:
        raise ValueError('missing or extra estimator field')
    if not all(piece['parent_reproduced'] for pieces in fields.values() for piece in pieces):
        raise ValueError('native estimator control requires exact parent reproduction')
    combined = {}
    for field, pieces in fields.items():
        rows = [row for piece in pieces for row in piece['rows']]
        combined[field] = {'rows': rows, **compare_controls(rows, field=field)}
    passing = [arm for arm in ARMS if all(all(
        row['observed_primary_preservation'] for row in item['rate_frontier']
        if row['candidate'] == f'{arm}_K2') for item in combined.values())]
    return {'fields': combined, 'fits': plans, 'observed_preserving_K2_arms': passing,
        'decision': ('SIMPLE_DECODER_PRESERVES_OBSERVED_TASK_AT_HALF_RATE' if passing else
                     'NO_COMMON_SIMPLE_DECODER_PRESERVES_ALL_STRONG_K4_TASK_CONTROLS'),
        'boundaries': {'consumed_development': True, 'fresh_confirmation': False,
            'role_or_adaptive_gain': False, 'measured_energy': False,
            'distributed_deployment': False, 'communication_cost_measured': False,
            'point_posterior_uncertainty': False, 'held_values_opened': False,
            'observed_preservation_is_statistical_noninferiority': False}}
