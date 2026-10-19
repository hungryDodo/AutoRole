"""Two-arm covariance ablation on the frozen Gaussian-mean control path.

The diagonal arm removes only cross-node covariance.  It retains the fitted
mean, marginal variances, temporal correlation, numerical nugget, calendar
window, public actions, and all paid observations of the full-covariance arm.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from autorole.data.epa_aqs_pm25_estimator_control import _contrast, calibration_slice
from autorole.data.epa_aqs_pm25_history_estimators import point_metric_row, point_readout
from autorole.data.epa_aqs_pm25_partial_history import _local_times, fit_alarm_threshold, replay_window_policy, rolling_truth
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

ARMS = ('full_covariance', 'diagonal_covariance')
BUDGETS = (2, 4)


def _models(plan):
    full = GaussianWindowModel(**plan['model'])
    if full.window != 24:
        raise ValueError('peer covariance control requires the same24hour window')
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    return {'full_covariance': full, 'diagonal_covariance': diagonal}


def _runs(trace, plan, budget):
    if budget not in BUDGETS or isinstance(budget, bool):
        raise ValueError('budget outside frozen peer covariance control')
    runs = {arm: point_readout(replay_window_policy(
        trace.values, model, policy='public_periodic', budget=budget))
        for arm, model in _models(plan).items()}
    full = runs['full_covariance']
    diagonal = runs['diagonal_covariance']
    if (full.total_attempts != budget * len(trace.values)
            or full.total_attempts != diagonal.total_attempts
            or full.total_successes != diagonal.total_successes
            or not np.array_equal(full.attempted, diagonal.attempted)
            or not np.array_equal(full.acquired, diagonal.acquired, equal_nan=True)):
        raise ValueError('covariance ablation changed paid acquisition history')
    return runs


def _summary(run, truth):
    threshold = fit_alarm_threshold(run.field_scores, truth.field_event, truth.field_valid,
                                    score_kind='ranking')
    negative = truth.field_valid & ~truth.field_event
    return {'threshold': threshold, 'negative_hours': int(negative.sum()),
            'false_alarm_hours': int((negative & (run.field_scores >= threshold)).sum()),
            'sensing_attempts': run.total_attempts, 'successful_sensing': run.total_successes,
            'field_scores': run.field_scores.tolist()}


def calibrate_control(trace, plan, budget):
    """Recalibrate both point-score arms and exactly reproduce E0 full means."""
    truth = rolling_truth(trace)
    calibrations = {arm: _summary(run, truth) for arm, run in _runs(trace, plan, budget).items()}
    try:
        expected = plan['mean_calibration_reference'][str(budget)]
    except KeyError as error:
        raise ValueError('missing frozen Gaussian-mean calibration reference') from error
    if calibrations['full_covariance'] != expected:
        raise ValueError('full covariance Gaussian-mean calibration was not exactly reproduced')
    return {'budget': budget, 'arms': calibrations, 'parent_reproduced': True}


def _reference_row(reference, budget):
    if reference is None:
        return None
    matches = [row for row in reference.get('rows', ())
               if row.get('arm') == 'gaussian_mean' and row.get('budget') == budget]
    if len(matches) != 1:
        raise ValueError('native full reference requires one Gaussian-mean row per budget')
    return matches[0]


def evaluate_control(trace, plan, calibration, budget, *, field, reference):
    if (calibration.get('budget') != budget or set(calibration.get('arms', ())) != set(ARMS)
            or not calibration.get('parent_reproduced')):
        raise ValueError('calibration arm or budget mismatch')
    truth = rolling_truth(trace)
    months = tuple(stamp.strftime('%Y-%m') for stamp in _local_times(trace, plan['offset']))
    rows = []
    for arm, run in _runs(trace, plan, budget).items():
        row = point_metric_row(trace, truth, run, threshold=calibration['arms'][arm]['threshold'],
                               months=months, policy='gaussian_mean_K%d' % budget)
        row.update({'field': field, 'fit_id': plan['fit_id'], 'budget_matched': budget == 4,
                    'budget': budget, 'arm': 'gaussian_mean'})
        expected = _reference_row(reference, budget) if arm == 'full_covariance' else None
        if expected is not None and row != expected:
            raise ValueError('full covariance Gaussian-mean evaluation was not exactly reproduced')
        row.update({'arm': arm, 'policy': '%s_K%d' % (arm, budget)})
        rows.append(row)
    return {'budget': budget, 'field': field, 'rows': rows,
            'parent_reproduced': reference is not None}


def _mse(row):
    value = row.get('node_error', {}).get('all_valid_nodes', {}).get('MSE_ug_m3_squared')
    if value is None or not np.isfinite(value):
        raise ValueError('all covariance-control rows require finite full-valid-node MSE')
    return float(value)


def assemble_controls(fields, plans):
    """Retain all paired field/budget rows; MSE deltas are descriptive only."""
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    required_fields = {spec['id'] for spec in field_specs()}
    if set(fields) != required_fields:
        raise ValueError('missing or extra peer covariance field')
    if not plans or not all('frozen_parent' in plan and 'mean_calibration_reference' in plan
                            for plan in plans.values()):
        raise ValueError('missing frozen parent covariance-control plans')
    expected = {(arm, budget) for arm in ARMS for budget in BUDGETS}
    combined, contrasts = {}, []
    for field, pieces in fields.items():
        if not all(piece.get('parent_reproduced') for piece in pieces):
            raise ValueError('native covariance control requires exact parent reproduction')
        rows = [row for piece in pieces for row in piece.get('rows', ())]
        by_key = {(row.get('arm'), row.get('budget')): row for row in rows}
        if len(rows) != 4 or set(by_key) != expected:
            raise ValueError('complete unique twoarm twobudget matrix required')
        for row in rows:
            _mse(row)
        field_contrasts = [_contrast(by_key['full_covariance', budget],
                                     by_key['diagonal_covariance', budget], field=field)
                           for budget in BUDGETS]
        combined[field] = {'rows': rows, 'contrasts': field_contrasts}
        contrasts.extend(field_contrasts)
    if len(contrasts) != 8:
        raise ValueError('complete eight-pair covariance contrast matrix required')
    lower = sum(result['absolute_MSE_change_ug_m3_squared'] < 0 for result in contrasts)
    strict = sum(result['strict_superiority_pass'] for result in contrasts)
    preserved = sum(result['observed_primary_preservation'] for result in contrasts)
    decision = ('OBSERVED_CROSSNODE_RECONSTRUCTION_BENEFIT' if lower == 8 else
                'NO_OBSERVED_CROSSNODE_RECONSTRUCTION_BENEFIT' if lower == 0 else
                'MIXED_CROSSNODE_RECONSTRUCTION_VALUE')
    return {'fields': combined, 'fits': plans, 'lower_full_MSE_count_of8': lower,
            'strict_superiority_count_of8': strict,
            'observed_task_preservation_count_of8': preserved, 'decision': decision,
            'boundaries': {'consumed_development': True, 'fresh_confirmation': False,
                'role_gain': False, 'measured_energy': False,
                'communication_cost_measured': False,
                'distributed_deployment': False, 'radio_graph_intervention': False,
                'held_values_opened': False, 'MSE_statistical_inference': False,
                'point_posterior_uncertainty': False}}
