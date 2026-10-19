"""Matched endpoint, calibration and decision checks; source-free only."""
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from test_epa_aqs_pm25_peer_covariance_control import fixture, _row
from autorole.data import epa_aqs_pm25_peer_covariance_control as peer
from autorole.data import epa_aqs_pm25_prequential_control as control


def setup_case():
    data, plan, old_reference = fixture()
    calibrations = {str(k): peer.calibrate_control(data, plan, k) for k in control.BUDGETS}
    reference = {'rows': [row for k in control.BUDGETS for row in peer.evaluate_control(
        data, plan, calibrations[str(k)], k, field='synthetic', reference=old_reference)['rows']]}
    plan['endpoint_calibration_reference'] = calibrations
    return data, plan, reference


def test_all_five_arms_keep_both_exact_endpoints_and_costs():
    data, plan, reference = setup_case()
    for budget in control.BUDGETS:
        calibration = control._calibrate(data, plan, budget, {'full_weight': .3})
        result = control.evaluate_control(data, plan, calibration, budget,
                                          field='synthetic', reference=reference)
        assert result['parent_reproduced']
        assert [r['arm'] for r in result['rows']] == list(control.ARMS)
        assert {r['attempts'] for r in result['rows']} == {budget * len(data.values)}
        assert len({r['successes'] for r in result['rows']}) == 1
        assert result['feedback']['full_weight_before_acquisition'][0] == .5
        assert len(result['feedback']['preacquisition_current_predictions']['full_covariance']) == len(data.values)
        for arm in control.ARMS[:2]:
            assert next(r for r in result['rows'] if r['arm'] == arm) == next(
                r for r in reference['rows'] if r['arm'] == arm and r['budget'] == budget)


def test_changed_endpoint_scores_or_calibration_fail_closed():
    data, plan, reference = setup_case()
    calibration = control._calibrate(data, plan, 2, {'full_weight': .5})
    reference['rows'][1]['field_scores'][40] += .01
    with pytest.raises(ValueError, match='evaluation'):
        control.evaluate_control(data, plan, calibration, 2, field='synthetic', reference=reference)
    plan['endpoint_calibration_reference']['2']['arms']['diagonal_covariance']['threshold'] += .01
    with pytest.raises(ValueError, match='calibrations'):
        control._calibrate(data, plan, 2, {'full_weight': .5})
    with pytest.raises(ValueError, match='budget'):
        control._pair(data, plan, True)


def test_training_fit_cannot_reach_evaluation_or_calibration_truth(monkeypatch):
    data, plan, _ = setup_case()
    plan['training_hours'] = 192
    monkeypatch.setattr(control, 'calibration_slice', lambda *args: None)
    seen = []
    original = control.rolling_truth
    def training_only(trace):
        seen.append(len(trace.values))
        assert len(trace.values) == 192
        return original(trace)
    monkeypatch.setattr(control, 'rolling_truth', training_only)
    fit = control.fit_training_weight(data, plan, 2)
    assert seen == [192] and 0 <= fit['full_weight'] <= 1
    assert fit['fitting'] == 'in_sample_original_training_prefix_only'


def test_public_annual_split_keeps_suffix_out_of_static_fit_and_rejects_corruption(monkeypatch):
    from test_epa_aqs_pm25_periodic_frontier import trace
    from autorole.data.epa_aqs_pm25_paid_history import _readonly
    data = trace(year=2021, hours=8760)
    plan = {'fit_id': 'philadelphia_2021', 'offset': 0, 'training_hours': 5832,
            'calibration_hours': 2928, 'calibration_start_month': 9,
            'node_ids': data.node_ids, 'coordinates_lat_lon': data.coordinates_lat_lon.tolist()}
    # Isolate the actual annual boundary plumbing from separately tested Gaussian algebra.
    monkeypatch.setattr(control, '_pair', lambda trace, *_: trace.values)
    monkeypatch.setattr(control, 'fit_static_weight', lambda values, target, valid:
                        float(1/(1+np.nanmean(values))))
    def suffix_summary(suffix, plan, budget, static):
        assert len(suffix.values) == 2928
        assert (suffix.timestamps_gmt[0].month, suffix.timestamps_gmt[0].day) == (9, 1)
        return {'static_fit': static, 'suffix_mean': float(np.nanmean(suffix.values))}
    monkeypatch.setattr(control, '_calibrate', suffix_summary)
    original = control.calibrate_control(data, plan, 2)
    changed = data.values.copy()
    changed[5832:] += 10
    suffix_change = control.calibrate_control(replace(data, values=_readonly(changed)), plan, 2)
    assert suffix_change['static_fit'] == original['static_fit']
    assert suffix_change['suffix_mean'] != original['suffix_mean']
    changed = data.values.copy()
    changed[:5832] += 10
    prefix_change = control.calibrate_control(replace(data, values=_readonly(changed)), plan, 2)
    assert prefix_change['static_fit']['full_weight'] != original['static_fit']['full_weight']
    assert prefix_change['suffix_mean'] == original['suffix_mean']
    with pytest.raises(ValueError, match='identity'):
        control.calibrate_control(data, {**plan, 'training_hours': 5831}, 2)
    with pytest.raises(ValueError, match='identity'):
        control.calibrate_control(data, {**plan, 'node_ids': ('bad',)}, 2)


def inputs(hits=(0, 0, 0), feedback_hits=(2, 2, 2)):
    from autorole.data.epa_aqs_pm25_partial_history_evaluator import field_specs
    fields = {}
    for spec in field_specs():
        pieces = []
        for k in control.BUDGETS:
            rows = []
            for arm in control.ARMS:
                row = _row(spec['id'], arm, k, .5, feedback_hits if arm == 'paid_feedback' else hits)
                row['successes'] = row['attempts']-3
                rows.append(row)
            pieces.append({'rows': rows, 'budget': k, 'parent_reproduced': True, 'feedback': {}})
        fields[spec['id']] = pieces
    return fields, {'fit': {'frozen_parent': {}}}


def test_assembly_keeps_all40_rows32contrasts_positive_and_negative():
    fields, plans = inputs()
    positive = control.assemble_controls(fields, plans)
    assert len(positive['strict_allcontrol_cells']) == 8
    assert positive['strict_superiority_count_of32'] == 32
    assert sum(len(f['rows']) for f in positive['fields'].values()) == 40
    fields, plans = inputs(hits=(2, 2, 2))
    negative = control.assemble_controls(fields, plans)
    assert negative['strict_allcontrol_cells'] == []
    assert negative['decision'] == 'NO_STRICT_PAID_FEEDBACK_TASK_SIGNAL_BEYOND_ALL_CONTROLS'
    assert negative['boundaries']['gate_uses_rolling_truth'] is False


def test_missing_duplicate_or_cost_mismatch_cannot_pass():
    fields, plans = inputs()
    field = next(iter(fields))
    for mutation, message in [
        (lambda f: f.pop(field), 'fields'),
        (lambda f: f[field][0]['rows'].pop(), 'fivearm'),
        (lambda f: f[field][0].update(parent_reproduced=False), 'reproduction'),
        (lambda f: f[field][0]['rows'][-1].update(successes=1), 'costs'),
    ]:
        changed = deepcopy(fields)
        mutation(changed)
        with pytest.raises(ValueError, match=message):
            control.assemble_controls(changed, plans)
