"""Matched decoder/readout matrix, without native source access."""
from dataclasses import asdict, replace

import numpy as np
import pytest

from test_epa_aqs_pm25_periodic_frontier import trace
from autorole.data.epa_aqs_pm25_periodic_frontier import calibrate_budget, evaluate_frontier_field
from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_estimator_control import (
    ARMS, calibrate_control, evaluate_control, compare_controls, calibration_slice, assemble_controls,
)


def fixture():
    data = trace(hours=384)
    model = GaussianWindowModel(np.full(6, 14.), np.eye(6)*16, .95)
    plan = {'model': asdict(model), 'offset': 0, 'fit_id': 'philadelphia_2021',
            'calibration': {str(k): calibrate_budget(data, model, k) for k in (1, 2, 4)}}
    reference = evaluate_frontier_field(data, plan, field='synthetic', reference=None)
    return data, plan, reference


def test_complete_probability_reference_and_exact_shared_actions():
    data, plan, reference = fixture()
    for budget in (2, 4):
        calibration = calibrate_control(data, plan, budget)
        result = evaluate_control(data, plan, calibration, budget, field='synthetic',
                                  reference=reference)
        assert result['parent_reproduced']
        assert [r['arm'] for r in result['rows']] == list(ARMS)
        assert {r['attempts'] for r in result['rows']} == {budget*len(data.values)}
        assert len({tuple(r['attempted_node_bitmasks']) for r in result['rows']}) == 1
        assert len({r['successes'] for r in result['rows']}) == 1
        probability, mean, hold, linear = result['rows']
        for name in probability['node_error']:
            assert probability['node_error'][name]['MSE_ug_m3_squared'] == mean['node_error'][name]['MSE_ug_m3_squared']
        for row in (mean, hold, linear):
            assert row['uncertainty_estimated'] is False
            assert 'node_exceedance_Brier' not in row['node_error']['all_valid_nodes']


def test_reference_score_corruption_and_calibration_corruption_fail_closed():
    data, plan, reference = fixture()
    calibration = calibrate_control(data, plan, 2)
    next(r for r in reference['rows'] if r['budget'] == 2)['field_scores'][40] += .01
    with pytest.raises(ValueError, match='parent evaluation'):
        evaluate_control(data, plan, calibration, 2, field='synthetic', reference=reference)
    plan['calibration']['2']['threshold'] += .01
    with pytest.raises(ValueError, match='parent calibration'):
        calibrate_control(data, plan, 2)


def test_reconstruction_never_opens_unpaid_or_future_values():
    data, plan, reference = fixture()
    calibration = calibrate_control(data, plan, 2)
    original = evaluate_control(data, plan, calibration, 2, field='synthetic', reference=reference)
    bits = np.asarray(original['rows'][0]['attempted_node_bitmasks'])
    paid = (bits[:, None] & (1 << np.arange(data.values.shape[1]))) != 0
    poisoned = data.values.copy()
    poisoned[~paid] = 1e6
    future = data.values.copy()
    future[200:] += 1e6
    for values, length in ((poisoned, len(data.values)), (future, 200)):
        altered = evaluate_control(replace(data, values=_readonly(values),
            observed=_readonly(np.isfinite(values))), plan, calibration, 2,
            field='synthetic', reference=None)
        for a, b in zip(original['rows'], altered['rows']):
            assert a['field_scores'][:length] == b['field_scores'][:length]
            assert a['attempted_node_bitmasks'] == b['attempted_node_bitmasks']


def test_matrix_has_all_contrasts_not_a_best_outcome_selected_decoder():
    data, plan, reference = fixture()
    rows = [r for k in (2, 4) for r in evaluate_control(data, plan,
            calibrate_control(data, plan, k), k, field='synthetic', reference=reference)['rows']]
    result = compare_controls(rows, field='synthetic')
    assert len(result['same_budget']) == 6
    assert len(result['shared_readout']) == 4
    assert len(result['rate_frontier']) == 16
    assert all(not r['statistical_noninferiority_claim'] for r in result['rate_frontier'])
    with pytest.raises(ValueError, match='complete'):
        compare_controls(rows[:-1], field='synthetic')
    with pytest.raises(ValueError, match='complete'):
        compare_controls(rows[:-1]+[rows[0]], field='synthetic')


def test_frozen_fit_suffix_does_not_read_training_values_or_shift_calendar_identity():
    data = trace(year=2021, hours=8760)
    plan = {'fit_id': 'philadelphia_2021', 'offset': 0, 'training_hours': 8016,
            'calibration_hours': 744, 'calibration_start_month': 12,
            'node_ids': data.node_ids, 'coordinates_lat_lon': data.coordinates_lat_lon.tolist()}
    suffix = calibration_slice(data, plan)
    assert len(suffix.values) == 744 and suffix.timestamps_gmt[0].month == 12
    assert not suffix.values.flags.writeable
    poisoned = data.values.copy()
    poisoned[:8016] = np.where(np.isfinite(poisoned[:8016]), 1e9, np.nan)
    other = calibration_slice(replace(data, values=_readonly(poisoned)), plan)
    np.testing.assert_array_equal(other.values, suffix.values)
    for mutation in ({'fit_id': 'chicago_2021'}, {'calibration_start_month': 11},
                     {'training_hours': 8015}, {'node_ids': data.node_ids[::-1]}):
        with pytest.raises(ValueError, match='calibration identity'):
            calibration_slice(data, {**plan, **mutation})


def decision_summaries(case):
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    fields = {}
    for i, spec in enumerate(field_specs()):
        field, pieces = spec['id'], []
        winner = 'bracketed_linear' if case == 'split_winners' and i >= 2 else 'causal_hold'
        for budget in (2, 4):
            rows = []
            for arm in ARMS:
                hits = [2, 2, 1] if budget == 4 else ([2, 2, 2] if arm == winner else [1, 1, 1])
                fpr = .02 if budget == 4 else .01
                if i == 0 and budget == 2 and arm == winner:
                    if case == 'one_worse_FPR': fpr = .021
                    if case == 'one_worse_detection': hits = [2, 1, 1]
                if case == 'insufficient_support': hits = hits[:2]
                months = {f'2023-{j+1:02d}': {'episodes': 2, 'detected_by': {'6': h}}
                          for j, h in enumerate(hits)}
                rows.append({'field': field, 'arm': arm, 'budget': budget,
                    'policy': f'{arm}_K{budget}', 'attempts': budget*8760,
                    'false_alarm_fraction': fpr, 'node_error': {'all_valid_nodes': {'MSE_ug_m3_squared': .1}},
                    'episodes': {'known_onsets': 2*len(hits), 'detected_within6h': sum(hits), 'monthly': months}})
            pieces.append({'rows': rows, 'parent_reproduced': True})
        fields[field] = pieces
    return fields


@pytest.mark.parametrize('case', ['common_winner', 'split_winners', 'one_worse_FPR',
                                  'one_worse_detection', 'insufficient_support'])
def test_preservation_requires_one_common_arm_all_strong_controls_and_supported_fields(case):
    result = assemble_controls(decision_summaries(case), {})
    expected = ['causal_hold'] if case == 'common_winner' else []
    assert result['observed_preserving_K2_arms'] == expected
    assert ('HALF_RATE' in result['decision']) == bool(expected)
    assert not result['boundaries']['observed_preservation_is_statistical_noninferiority']
