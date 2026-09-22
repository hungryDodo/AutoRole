"""Artifact arithmetic distinguishes observed history from free latent values."""
import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "scripts/data/audit_epa_aqs_pm25_event_timing.py"
spec = importlib.util.spec_from_file_location("event_timing_audit", path)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_deadline_and_window_budget_arithmetic():
    result = {"fits": {"field": {"node_ids": list(range(11))}}, "rows": [{
        "field": "field", "phase": 0, "selector": "fit_static_responder_pair",
        "decoder": "inherited_second_largest_severity", "episodes": {"durations_hours": [1, 1, 2, 4]},
    }]}
    profile = {"fields": {"field": {"who_24h_spatial_exceedance": {
        "independent_episodes": 21, "duration_hours_p50_p90_max": [19, 54, 94],
    }}}}
    report = audit.timing_audit(result, profile, window=24, minimum_observed=18, attempts=4, sentinels=2)
    row = report["rows"][0]
    assert row["AR95_single_hour_episode_fraction"] == .5
    assert row["ideal_new_acquisition_at_delay2_episode_overlap_fraction"] == .25
    assert row["ideal_new_acquisition_at_delay2_remaining_event_hour_fraction"] == .25
    assert row["attempt_capacity_per_window"] == 96
    assert row["all_node_minimum_history_demand_per_window"] == 198
    assert row["valid_window_count_upper_bound_without_anchors"] == 5
    assert row["valid_window_count_upper_bound_with_continuous_anchors"] == 4
    assert not row["eligible_cold_window_by_deadline"]["6"]
    assert row["cold_start_earliest_recipe_eligible_hour"] == 18
    assert row["cold_start_complete_history_hour_with_hourly_samples"] == 24
    assert report["interpretation"]["partial_history_probabilistic_estimation_is_not_ruled_out"]
    assert report["interpretation"]["recipe_eligibility_does_not_make_a_partial_window_equal_to_full_raw_truth"]


def test_invalid_history_requirement_rejected():
    with pytest.raises(ValueError):
        audit.timing_audit({}, {}, window=24, minimum_observed=25, attempts=4, sentinels=2)
