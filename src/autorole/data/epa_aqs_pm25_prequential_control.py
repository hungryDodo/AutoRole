"""Paid-feedback mixtures; raw prediction loss is a surrogate, not rolling truth."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from autorole.data.epa_aqs_pm25_estimator_control import calibration_slice, _contrast
from autorole.data.epa_aqs_pm25_history_estimators import point_metric_row
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_partial_history import _local_times, rolling_truth
from autorole.data.epa_aqs_pm25_peer_covariance_control import _summary
from autorole.data.epa_aqs_pm25_prequential import replay_pair, mix_replay, fit_static_weight
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

ARMS = ('full_covariance', 'diagonal_covariance', 'static_mixture',
        'no_feedback_half', 'paid_feedback')
BUDGETS = (2, 4)


def _pair(trace, plan, budget):
    if budget not in BUDGETS or isinstance(budget, bool):
        raise ValueError('budget outside frozen prequential matrix')
    return replay_pair(trace.values, GaussianWindowModel(**plan['model']), budget=budget)


def _runs(pair, weight):
    return {**pair.runs, 'static_mixture': mix_replay(pair, weight),
            'no_feedback_half': mix_replay(pair, .5),
            'paid_feedback': mix_replay(pair, pair.weights)}


def fit_training_weight(trace, plan, budget):
    """Original prefix only; explicitly in-sample, not held-out validation."""
    calibration_slice(trace, plan)  # Check original annual fit identity and cut.
    cut = plan['training_hours']
    training = replace(trace, timestamps_gmt=trace.timestamps_gmt[:cut],
        values=_readonly(trace.values[:cut]), observed=_readonly(trace.observed[:cut]),
        qualifiers=_readonly(trace.qualifiers[:cut]))
    pair, truth = _pair(training, plan, budget), rolling_truth(training)
    weight = fit_static_weight(pair, truth.severity * 15., truth.node_valid)
    return {'full_weight': weight, 'training_hours': cut,
            'valid_rolling_cells': int(truth.node_valid.sum()),
            'fitting': 'in_sample_original_training_prefix_only',
            'zero_denominator_fallback': .5}


def _calibrate(trace, plan, budget, static):
    truth = rolling_truth(trace)
    pair = _pair(trace, plan, budget)
    summaries = {arm: _summary(run, truth)
                 for arm, run in _runs(pair, static['full_weight']).items()}
    expected = plan['endpoint_calibration_reference'][str(budget)]['arms']
    if any(summaries[arm] != expected[arm] for arm in ARMS[:2]):
        raise ValueError('both E1 endpoint calibrations must reproduce exactly')
    return {'budget': budget, 'arms': summaries, 'static_fit': static,
            'parent_reproduced': True}


def calibrate_control(trace, plan, budget):
    static = fit_training_weight(trace, plan, budget)
    return _calibrate(calibration_slice(trace, plan), plan, budget, static)


def _nullable(array):
    return np.where(np.isfinite(array), array, None).tolist()


def feedback_diagnostics(pair, truth):
    """Preserve paid observations/predictions for audit; hidden truth is analysis only."""
    full, diagonal = (pair.runs[arm] for arm in ARMS[:2])
    selected = np.asarray([np.flatnonzero(row) for row in full.attempted])
    clock = np.arange(len(selected))[:, None]
    valid = truth.node_valid
    full_error = (full.means - truth.severity * 15.) ** 2
    diagonal_error = (diagonal.means - truth.severity * 15.) ** 2
    counts = valid.sum(axis=1)
    advantage = np.divide(np.nansum(np.where(valid, diagonal_error-full_error, np.nan), axis=1),
                          counts, out=np.full(len(counts), np.nan), where=counts > 0)
    def correlation(weights, values):
        keep = np.isfinite(values)
        if keep.sum() < 2 or np.std(weights[keep]) == 0 or np.std(values[keep]) == 0:
            return None
        return float(np.corrcoef(weights[keep], values[keep])[0, 1])
    return {'full_weight_before_acquisition': pair.weights.tolist(),
            'selected_nodes': selected.tolist(),
            'paid_observations': _nullable(full.acquired[clock, selected]),
            'preacquisition_current_predictions': {
                arm: pair.predictions[arm][clock, selected].tolist() for arm in ARMS[:2]},
            'successful_feedback_per_hour': pair.feedback_successes.tolist(),
            'normalized_squared_loss_per_hour_full_diagonal': pair.feedback_losses.tolist(),
            'final_feedback_counts_per_node': pair.counts[-1].tolist(),
            'final_cumulative_losses_full_diagonal': pair.cumulative_losses[-1].tolist(),
            'mean_full_weight': float(pair.weights.mean()),
            'min_full_weight': float(pair.weights.min()),
            'max_full_weight': float(pair.weights.max()),
            'posthoc_samehour_weight_rolling_benefit_correlation': correlation(pair.weights, advantage),
            'posthoc_next_hour_weight_rolling_benefit_correlation': correlation(pair.weights[:-1], advantage[1:]),
            'posthoc_feedback_weight_update_next_hour_benefit_correlation': correlation(np.diff(pair.weights), advantage[1:]),
            'posthoc_boundary': 'hidden_rolling_truth_for_descriptive_analysis_only_not_gate_input_or_fitting'}


def evaluate_control(trace, plan, calibration, budget, *, field, reference):
    if (calibration.get('budget') != budget or set(calibration.get('arms', ())) != set(ARMS)
            or not calibration.get('parent_reproduced')):
        raise ValueError('prequential calibration matrix mismatch')
    months = tuple(t.strftime('%Y-%m') for t in _local_times(trace, plan['offset']))
    truth, pair = rolling_truth(trace), _pair(trace, plan, budget)
    rows = []
    for arm, run in _runs(pair, calibration['static_fit']['full_weight']).items():
        row = point_metric_row(trace, truth, run, threshold=calibration['arms'][arm]['threshold'],
                               months=months, policy=f'{arm}_K{budget}')
        row.update({'field': field, 'fit_id': plan['fit_id'], 'budget_matched': budget == 4,
                    'budget': budget, 'arm': arm})
        if arm in ARMS[:2] and reference is not None:
            expected = [r for r in reference['rows'] if r['arm'] == arm and r['budget'] == budget]
            if len(expected) != 1 or row != expected[0]:
                raise ValueError('both E1 endpoint evaluation rows must reproduce exactly')
        rows.append(row)
    return {'budget': budget, 'field': field, 'rows': rows,
            'feedback': feedback_diagnostics(pair, truth), 'parent_reproduced': reference is not None}


def assemble_controls(fields, plans):
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    if set(fields) != {spec['id'] for spec in field_specs()} or not plans:
        raise ValueError('complete prequential fields and fitted plans required')
    combined, contrasts, strict_cells = {}, [], []
    for field, pieces in fields.items():
        if not all(piece.get('parent_reproduced') for piece in pieces):
            raise ValueError('prequential endpoint reproduction required')
        rows = [row for piece in pieces for row in piece['rows']]
        by_key = {(r['arm'], r['budget']): r for r in rows}
        if len(rows) != 10 or set(by_key) != {(arm, k) for arm in ARMS for k in BUDGETS}:
            raise ValueError('complete unique fivearm twobudget matrix required')
        comparisons = []
        for budget in BUDGETS:
            group = []
            for control in ARMS[:-1]:
                a, b = by_key['paid_feedback', budget], by_key[control, budget]
                if a['attempts'] != b['attempts'] or a['successes'] != b['successes']:
                    raise ValueError('feedback changed acquisition costs')
                group.append(_contrast(a, b, field=field))
            comparisons.extend(group)
            if all(r['strict_superiority_pass'] for r in group):
                strict_cells.append({'field': field, 'budget': budget})
        combined[field] = {'rows': rows, 'contrasts': comparisons,
                           'feedback': {str(p['budget']): p['feedback'] for p in pieces}}
        contrasts.extend(comparisons)
    if len(contrasts) != 32:
        raise ValueError('all32 prequential contrasts required')
    return {'fields': combined, 'fits': plans, 'strict_allcontrol_cells': strict_cells,
            'strict_superiority_count_of32': sum(r['strict_superiority_pass'] for r in contrasts),
            'decision': ('PAID_FEEDBACK_SURROGATE_HAS_EXPLORATORY_TASK_SIGNAL' if strict_cells else
                         'NO_STRICT_PAID_FEEDBACK_TASK_SIGNAL_BEYOND_ALL_CONTROLS'),
            'boundaries': {'consumed_development': True, 'fresh_confirmation': False,
                'raw_prediction_loss_is_surrogate': True, 'gate_uses_rolling_truth': False,
                'static_weight_in_sample_fit': True, 'feedback_memory_exceeds_W24': True,
                'role_gain': False, 'measured_energy': False, 'distributed_deployment': False,
                'communication_cost_measured': False, 'held_values_opened': False,
                'MSE_statistical_inference': False}}
