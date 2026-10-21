from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from room_climate_test_support import _measurement as _shared_measurement

from autorole.data.room_climate import RoomClimateMeasurement
from autorole.data.room_climate_reporting import (
    ReportingPolicy,
    fit_reporting_dynamics,
    load_reporting_config,
    rollout_reporting_policy,
)
from autorole.data.room_climate_reporting_evaluation import (
    run_reporting_matrix,
    split_measurements,
)
from autorole.data.room_climate_reporting_models import (
    fit_grouped_ridge_logistic,
    fit_grouped_ridge_value,
)


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/tasks/room_climate_native_reporting_matrix.yaml"


def _measurement(location: str, measurement_id: int, rows: int = 96) -> RoomClimateMeasurement:
    return _shared_measurement(location, measurement_id, rows)


def _roster(rows: int = 96) -> tuple[RoomClimateMeasurement, ...]:
    return tuple(
        [_measurement("A", value, rows) for value in range(1, 61)]
        + [_measurement("B", value, rows) for value in range(1, 45)]
    )


def test_config_freezes_native_schedule_and_held_location() -> None:
    config = load_reporting_config(CONFIG)
    assert config["causal_semantics"]["source_schedule"] == (
        "immutable_one_native_sensor_arrival_per_row"
    )
    assert config["source"]["held_location_C_opened"] is False
    assert config["split"]["held_evaluation"]["opened"] is False
    assert config["budget"]["maximum_report_fraction_per_node"] == 0.25


def test_split_is_complete_disjoint_and_never_mentions_C_values() -> None:
    parts = split_measurements(_roster(32))
    assert {key: len(value) for key, value in parts.items()} == {
        "model_fit": 30,
        "mechanism_select": 10,
        "validation": 20,
        "development_transfer": 44,
    }
    identities = [
        (item.location, item.measurement_id)
        for values in parts.values()
        for item in values
    ]
    assert len(identities) == len(set(identities)) == 104
    assert all(location in {"A", "B"} for location, _ in identities)


def test_periodic_budget_and_future_prefix_are_causal() -> None:
    config = load_reporting_config(CONFIG)
    fit = tuple(_measurement("A", value) for value in range(1, 4))
    dynamics = fit_reporting_dynamics(fit, minimum_variance=1.0e-4)
    item = _measurement("A", 41)
    policy = ReportingPolicy("periodic_per_node", phase=0)
    trace, _ = rollout_reporting_policy(item, policy, dynamics, config)
    changed = np.array(item.climate, copy=True)
    changed[50:] += 100.0
    modified, _ = rollout_reporting_policy(
        item, policy, dynamics, config, climate_override=changed
    )
    assert trace.report_count <= len(trace.labels) // 4
    assert trace.payload_bytes == 4 * trace.report_count
    assert np.array_equal(trace.reports[:50], modified.reports[:50])
    assert np.array_equal(trace.sink_features[:50], modified.sink_features[:50])


def test_reporting_models_are_deterministic_and_group_balanced() -> None:
    features = np.asarray(
        [[-2.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [2.0, 0.0]] * 3
    )
    labels = np.asarray([0, 0, 1, 1] * 3, dtype=np.int8)
    groups = np.repeat(np.arange(3), 4)
    first = fit_grouped_ridge_logistic(
        features, labels, groups, ridge=0.1, maximum_iterations=30, tolerance=1e-7
    )
    second = fit_grouped_ridge_logistic(
        features, labels, groups, ridge=0.1, maximum_iterations=30, tolerance=1e-7
    )
    assert np.array_equal(first.coefficients, second.coefficients)
    assert first.predict(features, (1e-6, 0.999999))[0] < 0.5
    assert first.predict(features, (1e-6, 0.999999))[-1] > 0.5
    value = fit_grouped_ridge_value(
        features, features[:, 0], groups, ridge=0.1
    )
    assert np.corrcoef(value.predict(features), features[:, 0])[0, 1] > 0.99


def test_reset_page_discards_prior_measurement_state() -> None:
    config = load_reporting_config(CONFIG)
    fit = tuple(_measurement("A", value) for value in range(1, 4))
    dynamics = fit_reporting_dynamics(fit, minimum_variance=1.0e-4)
    item = _measurement("A", 41)
    reset = ReportingPolicy("reset_fast_page_innovation", threshold=0.2)
    first, carry = rollout_reporting_policy(item, reset, dynamics, config)
    second, _ = rollout_reporting_policy(item, reset, dynamics, config, page_carry=carry)
    assert np.array_equal(first.selector_scores, second.selector_scores)
    unreset = ReportingPolicy("unreset_page_state_ablation", threshold=0.2)
    third, carry = rollout_reporting_policy(item, unreset, dynamics, config)
    fourth, _ = rollout_reporting_policy(item, unreset, dynamics, config, page_carry=carry)
    assert not np.array_equal(third.selector_scores, fourth.selector_scores)


def test_parallel_matrix_runs_all_mechanism_families_on_one_roster() -> None:
    result = run_reporting_matrix(_roster(), load_reporting_config(CONFIG))
    assert result["case_counts"] == {
        "model_fit": 30,
        "mechanism_select": 10,
        "validation": 20,
        "development_transfer": 44,
    }
    expected = {
        "fit_best_priority_node",
        "periodic_per_node",
        "reset_fast_page_innovation",
        "state_space_information_gain",
        "direct_fit_value_reporter",
        "all_report_task_signal",
        "no_report_prevalence",
        "unreset_page_state_ablation",
        "outcome_aware_myopic_oracle",
    }
    for split in ("mechanism_select", "validation", "development_transfer"):
        assert set(result["matched_decoder_results"][split]) == expected
        rows = {row["rows"] for row in result["matched_decoder_results"][split].values()}
        assert len(rows) == 1
    assert result["held_location_C_opened"] is False
    assert result["boundaries"]["development_pilot_not_confirmatory_evidence"] is True


def test_replacing_only_future_labels_cannot_change_earlier_oracle_actions() -> None:
    config = load_reporting_config(CONFIG)
    fit = tuple(_measurement("A", value) for value in range(1, 4))
    dynamics = fit_reporting_dynamics(fit, minimum_variance=1.0e-4)
    item = _measurement("A", 41)
    all_trace, _ = rollout_reporting_policy(
        item, ReportingPolicy("all_report"), dynamics, config
    )
    groups = np.zeros(len(item.event_id), dtype=np.int64)
    groups[len(groups) // 2 :] = 1
    decoder = fit_grouped_ridge_logistic(
        all_trace.sink_features,
        all_trace.labels,
        groups,
        ridge=0.1,
        maximum_iterations=30,
        tolerance=1e-7,
    )
    oracle = ReportingPolicy("outcome_aware_myopic_oracle")
    original, _ = rollout_reporting_policy(
        item, oracle, dynamics, config, oracle_decoder=decoder
    )
    labels = np.array(item.occupancy_count, copy=True)
    labels[50:] = 1 - labels[50:]
    changed = replace(item, occupancy_count=labels)
    modified, _ = rollout_reporting_policy(
        changed, oracle, dynamics, config, oracle_decoder=decoder
    )
    assert np.array_equal(original.reports[:50], modified.reports[:50])
