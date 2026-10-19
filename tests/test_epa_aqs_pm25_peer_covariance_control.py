"""Source-free tests for the matched cross-node covariance ablation."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from test_epa_aqs_pm25_periodic_frontier import trace
from autorole.data.epa_aqs_pm25_history_estimators import point_metric_row, point_readout
from autorole.data.epa_aqs_pm25_partial_history import _local_times, fit_alarm_threshold, replay_window_policy, rolling_truth
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_peer_covariance_control import (
    ARMS, BUDGETS, _runs, assemble_controls, calibrate_control, calibration_slice, evaluate_control,
)


def fixture():
    data = trace(hours=384)
    covariance = np.full((6, 6), 8.) + np.eye(6) * 16.
    model = GaussianWindowModel(np.full(6, 14.), covariance, .95)
    plan = {'model': asdict(model), 'offset': 0, 'fit_id': 'philadelphia_2021'}
    references = {'rows': []}
    for budget in BUDGETS:
        run = point_readout(replay_window_policy(data.values, model, policy='public_periodic', budget=budget))
        truth = rolling_truth(data)
        threshold = fit_alarm_threshold(run.field_scores, truth.field_event, truth.field_valid,
                                        score_kind='ranking')
        summary = {'threshold': threshold, 'negative_hours': int((truth.field_valid & ~truth.field_event).sum()),
                   'false_alarm_hours': int(((truth.field_valid & ~truth.field_event) & (run.field_scores >= threshold)).sum()),
                   'sensing_attempts': run.total_attempts, 'successful_sensing': run.total_successes,
                   'field_scores': run.field_scores.tolist()}
        plan.setdefault('mean_calibration_reference', {})[str(budget)] = summary
        row = point_metric_row(data, truth, run, threshold=threshold,
            months=tuple(t.strftime('%Y-%m') for t in _local_times(data, 0)), policy=f'gaussian_mean_K{budget}')
        row.update({'field': 'synthetic', 'fit_id': plan['fit_id'], 'budget_matched': budget == 4,
                    'budget': budget, 'arm': 'gaussian_mean'})
        references['rows'].append(row)
    return data, plan, references


def test_two_arm_field_rows_match_actions_and_diagonal_blocks_peer_covariance():
    data, plan, reference = fixture()
    rows = [row for budget in BUDGETS for row in evaluate_control(
        data, plan, calibrate_control(data, plan, budget), budget, field='synthetic', reference=reference)['rows']]
    assert len(rows) == 4 and {(r['arm'], r['budget']) for r in rows} == {
        (arm, budget) for arm in ARMS for budget in BUDGETS}
    for budget in BUDGETS:
        full, diagonal = [r for r in rows if r['budget'] == budget]
        assert full['attempted_node_bitmasks'] == diagonal['attempted_node_bitmasks']
        assert full['successes'] == diagonal['successes']
        for row in (full, diagonal):
            assert row['uncertainty_estimated'] is False
            assert 'node_exceedance_Brier' not in row['node_error']['all_valid_nodes']
        full_run, diagonal_run = _runs(data, plan, budget).values()
        assert np.array_equal(full_run.attempted, diagonal_run.attempted)
        assert np.array_equal(full_run.acquired, diagonal_run.acquired, equal_nan=True)
        assert np.isnan(full_run.acquired).any()
    full = GaussianWindowModel(**plan['model'])
    diagonal = replace(full, spatial_covariance=np.diag(np.diag(full.spatial_covariance)))
    np.testing.assert_array_equal(np.diag(full.spatial_covariance), np.diag(diagonal.spatial_covariance))
    assert not np.any(diagonal.spatial_covariance - np.diag(np.diag(diagonal.spatial_covariance)))


def test_exact_full_parent_calibration_and_reference_fail_closed():
    data, plan, reference = fixture()
    calibration = calibrate_control(data, plan, 2)
    reference['rows'][0]['field_scores'][40] += .01
    with pytest.raises(ValueError, match='evaluation'):
        evaluate_control(data, plan, calibration, 2, field='synthetic', reference=reference)
    plan['mean_calibration_reference']['2']['threshold'] += .01
    with pytest.raises(ValueError, match='calibration'):
        calibrate_control(data, plan, 2)
    with pytest.raises(ValueError, match='budget'):
        calibrate_control(data, plan, 3)
    with pytest.raises(ValueError, match='budget'):
        calibrate_control(data, plan, True)
    short_window = {**plan, 'model': {**plan['model'], 'window': 12}}
    with pytest.raises(ValueError, match='24hour'):
        calibrate_control(data, short_window, 2)


def test_paid_history_blocks_unselected_and_future_values():
    data, plan, reference = fixture()
    original = evaluate_control(data, plan, calibrate_control(data, plan, 2), 2,
                                field='synthetic', reference=reference)
    bits = np.asarray(original['rows'][0]['attempted_node_bitmasks'])
    paid = (bits[:, None] & (1 << np.arange(data.values.shape[1]))) != 0
    poisoned = data.values.copy()
    poisoned[~paid] = 1e6
    future = data.values.copy()
    future[200:] += 1e6
    calibration = calibrate_control(data, plan, 2)
    for values, length in ((poisoned, len(data.values)), (future, 200)):
        altered_trace = replace(data, values=_readonly(values), observed=_readonly(np.isfinite(values)))
        altered = evaluate_control(altered_trace, plan, calibration, 2,
            field='synthetic', reference=None)
        for before, after in zip(original['rows'], altered['rows']):
            assert before['field_scores'][:length] == after['field_scores'][:length]
            assert before['attempted_node_bitmasks'] == after['attempted_node_bitmasks']


def _row(field, arm, budget, mse, hits=(2, 2, 2)):
    return {'field': field, 'arm': arm, 'budget': budget, 'policy': f'{arm}_K{budget}',
            'attempts': 8760 * budget, 'false_alarm_fraction': .01,
            'node_error': {'all_valid_nodes': {'MSE_ug_m3_squared': mse}},
            'episodes': {'known_onsets': 6, 'detected_within6h': sum(hits), 'monthly': {
                f'2023-{month:02d}': {'episodes': 2, 'detected_by': {'6': hit}}
                for month, hit in enumerate(hits, 1)}}}


def _assembly_inputs(full_mse=.5, diagonal_mse=1.):
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    fields = {}
    for spec in field_specs():
        rows = []
        for budget in BUDGETS:
            rows.extend([_row(spec['id'], 'full_covariance', budget, full_mse),
                         _row(spec['id'], 'diagonal_covariance', budget, diagonal_mse)])
        fields[spec['id']] = [{'rows': rows, 'parent_reproduced': True}]
    plans = {'fit': {'frozen_parent': {'any': 'parent'},
                     'mean_calibration_reference': {'2': {}, '4': {}}}}
    return fields, plans


def test_assembly_requires_complete_sixteen_row_matrix_and_retains_eight_contrasts():
    fields, plans = _assembly_inputs()
    result = assemble_controls(fields, plans)
    assert result['lower_full_MSE_count_of8'] == 8
    assert result['decision'] == 'OBSERVED_CROSSNODE_RECONSTRUCTION_BENEFIT'
    assert sum(len(value['contrasts']) for value in result['fields'].values()) == 8
    assert sum(len(piece['rows']) for pieces in fields.values() for piece in pieces) == 16
    first = next(iter(fields))
    fields[first][0]['rows'].pop()
    with pytest.raises(ValueError, match='complete'):
        assemble_controls(fields, plans)


def test_assembly_retains_zero_and_mixed_mse_outcomes_and_rejects_missing_evidence():
    no_benefit, plans = _assembly_inputs(1., .5)
    assert assemble_controls(no_benefit, plans)['decision'] == 'NO_OBSERVED_CROSSNODE_RECONSTRUCTION_BENEFIT'
    mixed, plans = _assembly_inputs()
    first_field = next(iter(mixed))
    mixed[first_field][0]['rows'][0]['node_error']['all_valid_nodes']['MSE_ug_m3_squared'] = 2.
    outcome = assemble_controls(mixed, plans)
    assert outcome['decision'] == 'MIXED_CROSSNODE_RECONSTRUCTION_VALUE'
    assert outcome['lower_full_MSE_count_of8'] == 7
    missing, plans = _assembly_inputs()
    missing[first_field][0]['rows'][0]['node_error']['all_valid_nodes']['MSE_ug_m3_squared'] = None
    with pytest.raises(ValueError, match='finite'):
        assemble_controls(missing, plans)
    unproven, plans = _assembly_inputs()
    unproven[first_field][0]['parent_reproduced'] = False
    with pytest.raises(ValueError, match='parent reproduction'):
        assemble_controls(unproven, plans)


def test_reexported_calibration_slice_keeps_frozen_suffix_identity():
    data = trace(year=2021, hours=8760)
    plan = {'fit_id': 'philadelphia_2021', 'offset': 0, 'training_hours': 8016,
            'calibration_hours': 744, 'calibration_start_month': 12, 'node_ids': data.node_ids,
            'coordinates_lat_lon': data.coordinates_lat_lon.tolist()}
    suffix = calibration_slice(data, plan)
    assert len(suffix.values) == 744
    with pytest.raises(ValueError, match='identity'):
        calibration_slice(data, {**plan, 'training_hours': 8015})
