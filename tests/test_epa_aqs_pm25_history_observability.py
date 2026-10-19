"""Source-free certificate boundaries for the native-history audit."""
from dataclasses import replace
from datetime import timedelta

import numpy as np
import pytest

from autorole.data.epa_aqs_pm25_history_observability import (
    budget_bounds, evaluate_certificate_policy, paid_certificates,
)
from autorole.data.epa_aqs_pm25_paid_history import _readonly
from autorole.data.epa_aqs_pm25_partial_history import rolling_truth
from tests.test_epa_aqs_pm25_periodic_frontier import trace


@pytest.mark.parametrize('nodes,budget,eligible,complete,audit', [
    (7, 2, 2, 2, 0), (7, 4, 5, 4, 48), (8, 2, 2, 2, 0),
    (8, 4, 5, 4, 48), (11, 2, 2, 2, 0), (11, 4, 5, 4, 48),
])
def test_slot_bounds_are_labelled_necessary_and_do_not_promote_18_to_truth(
        nodes, budget, eligible, complete, audit):
    result = budget_bounds(nodes, budget)
    assert result['eligible_origin_upper_bound_necessary'] == eligible
    assert result['exact_complete_origin_upper_bound_necessary'] == complete
    assert result['audit_slots_after_two_fully_attempted_origins'] == audit
    assert result['eligible_origin_upper_bound_not_sufficient']
    assert result['minimum18_does_not_identify_mean']
    assert result['exact_all_nodes_window_attempts'] == nodes * 24


def test_certificate_cold_prefix_missingness_and_complete_attempt_coverage():
    acquired = np.ones((25, 2))
    attempted = np.ones((25, 2), dtype=bool)
    acquired[:7, 0] = np.nan
    result = paid_certificates(acquired, attempted)
    assert not result.complete_attempt_window[22].any()
    assert result.complete_attempt_window[23].all()
    assert not result.known_valid_origin[23, 0]  # 17 successful paid values
    assert result.known_valid_origin[24, 0]
    assert all(not array.flags.writeable for array in (
        result.success_count, result.complete_attempt_window, result.positive_certificate))
    cold = paid_certificates(np.ones((24, 2)), np.ones((24, 2), dtype=bool))
    assert cold.success_count[17].tolist() == [18, 18]
    assert not cold.complete_attempt_window[17].any()


def test_eighteen_paid_values_do_not_identify_twentyfour_hour_native_mean():
    attempted = np.zeros((24, 1), dtype=bool)
    attempted[:18] = True
    paid = np.full((24, 1), np.nan)
    paid[:18] = 14.
    first = paid_certificates(paid, attempted, minimum_nodes=1)
    second = paid_certificates(paid.copy(), attempted, minimum_nodes=1)
    np.testing.assert_array_equal(first.known_positive_origin, second.known_positive_origin)
    raw_low = np.full((24, 1), 14.)
    raw_high = np.r_[np.full((18, 1), 14.), np.full((6, 1), 30.)]
    assert raw_low.mean() < 15 < raw_high.mean()


def test_exact_local_positive_implies_global_positive_but_not_negative_with_unobserved_origins():
    acquired = np.full((24, 7), np.nan)
    attempted = np.zeros((24, 7), dtype=bool)
    attempted[:, :4] = True
    acquired[:, :2] = 20.
    acquired[:, 2:4] = 1.
    result = paid_certificates(acquired, attempted)
    assert result.positive_certificate[-1]
    assert not result.not_event_certificate[-1]  # three entirely unobserved origins remain


def test_evaluator_cost_matches_direct_masks_and_rejects_bad_native_clock():
    data = trace(hours=48)
    periodic = evaluate_certificate_policy(data, budget=2, policy='public_periodic', offset=0)
    static = evaluate_certificate_policy(data, budget=4, policy='fit_static',
                                         static_nodes=(0, 1, 2, 3), offset=0)
    assert periodic['attempts'] == 2 * len(data.values)
    assert static['attempts'] == 4 * len(data.values)
    mask = np.zeros(data.values.shape, dtype=bool)
    mask[np.arange(len(mask))[:, None],
         (2 * np.arange(len(mask))[:, None] + np.arange(2)) % data.values.shape[1]] = True
    assert periodic['successes'] == int(np.isfinite(data.values[mask]).sum())
    direct_complete = np.zeros(len(data.values), dtype=int)
    for hour in range(len(data.values)):
        direct_complete[hour] = (mask[max(0, hour - 23):hour + 1].sum(axis=0) == 24).sum()
    assert periodic['complete_origin_counts'] == direct_complete.tolist()
    assert periodic['field_score_kind'] == 'positive_certificate_not_probability'
    assert not periodic['nonalarm_is_observed_negative']
    assert periodic['false_alarm_hours'] == 0
    assert rolling_truth(data).field_event.shape == np.asarray(periodic['alarm_hours']).shape
    broken = replace(data, timestamps_gmt=data.timestamps_gmt[:24] + tuple(
        stamp + timedelta(hours=1) for stamp in data.timestamps_gmt[24:]))
    with pytest.raises(ValueError, match='consecutive'):
        evaluate_certificate_policy(broken, budget=2, policy='public_periodic', offset=0)


def test_periodic_actor_result_is_invariant_to_unacquired_source_values():
    data = trace(hours=48)
    original = evaluate_certificate_policy(data, budget=2, policy='public_periodic', offset=0)
    values = data.values.copy()
    mask = np.zeros(values.shape, dtype=bool)
    mask[np.arange(len(values))[:, None], (2 * np.arange(len(values))[:, None] + np.arange(2)) % values.shape[1]] = True
    values[~mask] = 999.
    poisoned = replace(data, values=_readonly(values), observed=_readonly(np.isfinite(values)))
    changed = evaluate_certificate_policy(poisoned, budget=2, policy='public_periodic', offset=0)
    assert original['attempted_node_bitmasks'] == changed['attempted_node_bitmasks']
    assert original['alarm_hours'] == changed['alarm_hours']


def test_paid_certificates_match_native_who_ties_and_all_missing_counts():
    data = trace(hours=24)
    values = np.full(data.values.shape, 15.)
    tied = replace(data, values=_readonly(values), observed=_readonly(np.isfinite(values)))
    certificates = paid_certificates(tied.values, np.ones(tied.values.shape, dtype=bool))
    truth = rolling_truth(tied)
    assert certificates.known_positive_origin[-1, :2].all()
    assert certificates.positive_certificate[-1] == truth.field_event[-1]
    missing = paid_certificates(np.full((24, 2), np.nan), np.ones((24, 2), dtype=bool))
    assert missing.success_count[-1].tolist() == [0, 0]
    assert missing.attempted_count[-1].tolist() == [24, 24]
