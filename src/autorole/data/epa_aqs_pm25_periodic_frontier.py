"""Fixed-rate quality/cost controls with frozen priors and rate-specific calibration."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_partial_history import (
    _local_times, fit_alarm_threshold, replay_window_policy, rolling_truth,
)
from autorole.data.epa_aqs_pm25_partial_history_metrics import metric_row, paired_episode_comparison
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

BUDGETS = (1, 2, 4)


def calibrate_budget(trace, model, budget):
    if budget not in BUDGETS:
        raise ValueError('budget outside frozen frontier')
    truth = rolling_truth(trace)
    run = replay_window_policy(trace.values, model, policy='public_periodic', budget=budget)
    threshold = fit_alarm_threshold(run.field_scores, truth.field_event, truth.field_valid)
    negative = truth.field_valid & ~truth.field_event
    return {'threshold': threshold, 'negative_hours': int(negative.sum()),
            'false_alarm_hours': int((negative & (run.field_scores >= threshold)).sum()),
            'sensing_attempts': run.total_attempts, 'successful_sensing': run.total_successes,
            'field_scores': run.field_scores.tolist()}


def calibrate_frontier_plan(trace, parent):
    local = _local_times(trace, parent['offset'])
    split = parent['training_hours']
    if (trace.year != parent['fit_year'] or trace.deployment != parent['deployment']
            or trace.node_ids != tuple(parent['node_ids'])
            or not np.array_equal(trace.coordinates_lat_lon, parent['coordinates_lat_lon'])
            or len(local) != 8760 or not 0 < split < len(local)
            or len(local) - split != parent['calibration_hours']
            or local[split].month != parent['calibration_start_month']
            or (local[split].day, local[split].hour) != (1, 0)):
        raise ValueError('frozen fit/calibration identity changed')
    calibration = replace(trace, timestamps_gmt=trace.timestamps_gmt[split:],
        values=_readonly(trace.values[split:]), observed=_readonly(trace.observed[split:]),
        qualifiers=_readonly(trace.qualifiers[split:]))
    model = GaussianWindowModel(**parent['model'])
    plans = {str(k): calibrate_budget(calibration, model, k) for k in BUDGETS}
    expected = parent['calibration']['public_periodic']
    if (plans['4']['threshold'] != parent['thresholds']['public_periodic']
            or any(plans['4'][key] != value for key, value in expected.items())):
        raise ValueError('K4 parent calibration was not exactly reproduced')
    return {'model': parent['model'], 'offset': parent['offset'],
            'fit_id': f'{trace.deployment}_{trace.year}', 'node_ids': trace.node_ids,
            'coordinates_lat_lon': trace.coordinates_lat_lon.tolist(),
            'calibration': plans, 'calibration_start_month': parent['calibration_start_month'],
            'training_hours': split, 'calibration_hours': len(calibration.values),
            'K4_calibration_parent_reproduced': True}


def preservation_comparison(candidate, reference, *, field):
    if candidate['episodes']['known_onsets'] != reference['episodes']['known_onsets']:
        raise ValueError('paired episode denominator changed')
    result = paired_episode_comparison(candidate, reference, field=field, base_seed=2026092205)
    result['inherited_strict_superiority_pass'] = result.pop('pass')
    result['observed_primary_preservation'] = bool(
        result['status'] == 'SUPPORTED_COMPARISON'
        and candidate['episodes']['detected_within6h'] >= reference['episodes']['detected_within6h']
        and result['nonworse_false_alarm'])
    result['statistical_noninferiority_claim'] = False
    result['reconstruction_quality_preservation_claim'] = False
    return result


def evaluate_frontier_field(trace, plan, *, field, reference):
    model = GaussianWindowModel(**plan['model'])
    months = tuple(stamp.strftime('%Y-%m') for stamp in _local_times(trace, plan['offset']))
    truth = rolling_truth(trace)
    rows = []
    for budget in BUDGETS:
        run = replay_window_policy(trace.values, model, policy='public_periodic', budget=budget)
        if run.total_attempts != budget * len(trace.values):
            raise ValueError('frontier sensing budget mismatch')
        row = metric_row(trace, truth, run, threshold=plan['calibration'][str(budget)]['threshold'],
                         months=months, policy='public_periodic')
        row.update({'field': field, 'fit_id': plan['fit_id'], 'budget_matched': budget == 4})
        if budget == 4 and reference is not None and row != reference:
            raise ValueError('K4 parent evaluation was not exactly reproduced')
        row.update({'budget': budget, 'policy': f'public_periodic_K{budget}'})
        rows.append(row)
    comparisons = [preservation_comparison(row, rows[-1], field=field) for row in rows[:-1]]
    return {'field': field, 'rows': rows, 'comparisons': comparisons,
            'K4_parent_reproduced': reference is not None,
            'equal_budget_superiority_claim': False}


def assemble_frontier(fields, plans):
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    if set(fields) != {spec['id'] for spec in field_specs()}:
        raise ValueError('missing or extra frontier field')
    if not all(field['K4_parent_reproduced'] for field in fields.values()):
        raise ValueError('native frontier requires K4 reproduction in every field')
    passing = [budget for budget in BUDGETS[:-1] if all(
        next(row for row in field['comparisons'] if row['candidate'] == f'public_periodic_K{budget}')
        ['observed_primary_preservation'] for field in fields.values())]
    return {'fits': plans, 'fields': fields, 'observed_preserving_budgets': passing,
            'decision': ('LOWER_PERIODIC_RATE_PRESERVES_OBSERVED_PRIMARY_TASK' if passing else
                         'LOWER_PERIODIC_RATES_SHOW_QUALITY_COST_TRADEOFF'),
            'boundaries': {'consumed_development': True, 'statistical_noninferiority': False,
                          'role_or_adaptive_gain': False, 'measured_energy': False,
                          'reconstruction_preservation_from_detection_counts': False,
                          'held_values_opened': False}}
