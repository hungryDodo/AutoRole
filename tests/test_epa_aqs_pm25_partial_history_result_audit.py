"""The result audit detects corrupt traces without reopening any native source."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_window_gaussian import GaussianWindowModel

path = Path(__file__).resolve().parents[1] / 'scripts/data/audit_epa_aqs_pm25_partial_history_result.py'
spec = importlib.util.spec_from_file_location('partial_history_result_audit', path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def sample():
    field = {'node_ids': list(range(6)), 'hours': 6,
             'field_event': [False, True, True, False, True, True], 'field_valid': [True] * 6}
    row = {'field': 'synthetic', 'policy': 'threshold_brier', 'budget_matched': True,
           'attempted_node_bitmasks': [15] * 3 + [60] * 3,
           'attempts_per_node': [3, 3, 6, 6, 3, 3], 'attempts': 24,
           'field_scores': [0., .8, .2, 0., .2, .9], 'threshold': .5,
           'negative_hours': 2, 'false_alarm_hours': 0, 'false_alarm_fraction': 0., 'event_AP': 1.,
           'node_error': {'all_valid_nodes': {'MSE_ug_m3_squared': .1},
                          'native_complete': {'node_exceedance_Brier': .01}},
           'episodes': {'known_onsets': 2, 'detected_within6h': 2, 'rows': [
               {'start': 1, 'stop_exclusive': 3, 'known_onset': True, 'delay_hours': 0,
                'detected_by': {'6': True}},
               {'start': 4, 'stop_exclusive': 6, 'known_onset': True, 'delay_hours': 1,
                'detected_by': {'6': True}}]}}
    return row, field


def test_recounts_actions_alarm_and_episode_decisions():
    row, field = sample()
    report = audit.trace_summary(row, field)
    assert report['first_four_action_fraction'] == .5
    assert report['first_four_attempt_share'] == .75
    assert report['detected_within6h'] == report['known_onsets'] == 2


@pytest.mark.parametrize('corruption', ['budget', 'node_counts', 'alarm', 'episode', 'score'])
def test_rejects_tampered_saved_evidence(corruption):
    row, field = sample()
    if corruption == 'budget':
        row['attempted_node_bitmasks'][0] = 7
    elif corruption == 'node_counts':
        row['attempts_per_node'][0] += 1
    elif corruption == 'alarm':
        row['field_scores'][0] = .9
    elif corruption == 'episode':
        row['episodes']['rows'][1]['delay_hours'] = 0
    else:
        row['field_scores'][0] = float('nan')
    with pytest.raises(ValueError):
        audit.trace_summary(row, field)


def test_probe_separates_low_risk_index_fallback_from_threshold_information():
    model = GaussianWindowModel(np.full(6, 10.), np.eye(6), .9)
    far = audit.synthetic_probe(model, 10.)
    near = audit.synthetic_probe(model, 15.)
    assert far['all_information_value_below_tie_tolerance_in_this_probe']
    assert far['selected'] == [0, 1, 2, 3]
    assert not near['all_information_value_below_tie_tolerance_in_this_probe']
    assert near['largest_singleton_Brier_gain'] > 1e-12


def test_audit_discloses_synthetic_and_self_review_boundaries():
    row, field = sample()
    result = audit.audit_result({'rows': [row], 'fields': {'synthetic': field},
                                 'fits': {}, 'comparisons': []})
    assert result['boundaries']['posthoc']
    assert not result['boundaries']['native_replay_or_fit']
    assert not result['boundaries']['synthetic_probes_are_native_rootcause_attribution']
    assert not result['boundaries']['independent_reviewer']
