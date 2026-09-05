from __future__ import annotations

import numpy as np
import pytest

from autorole.data.indoor_spatial_patterns_context_transfer import ContextModel
from autorole.data.indoor_spatial_patterns_reporting import FieldModel
from autorole.data.uk_air_london_pm25_context import decode_trace
from autorole.data.uk_air_london_pm25_context import build_event_trace
from autorole.data.uk_air_london_pm25_event_value import (
    FitSensingBudget,
    build_fit_sensing_schedule,
    build_report_all_sensed,
    compare_event_value,
    daily_station_metrics,
)


def _field(nodes: int = 4) -> FieldModel:
    covariance = np.full((nodes, nodes), 0.4, dtype=np.float64)
    np.fill_diagonal(covariance, 1.0)
    return FieldModel(
        np.zeros(nodes), np.full(nodes, 0.8), covariance.copy(), covariance.copy(),
        np.full(nodes, 0.01),
    )


def _budget(steps: int = 95, nodes: int = 4) -> FitSensingBudget:
    return FitSensingBudget(143, steps, nodes, "a" * 64)


@pytest.mark.parametrize(
    "policy",
    ["scheduled_fit_sensing_periodic", "scheduled_fit_sensing_covariance"],
)
def test_fit_sensing_schedule_spends_exact_integer_budget(policy: str) -> None:
    observed = np.ones((96, 4), dtype=np.bool_)
    trace = build_fit_sensing_schedule(observed, _field(), _budget(), policy=policy)
    assert int(trace.sensing_requested[1:].sum()) == 143
    assert np.array_equal(trace.sensing_requested, trace.reports)
    assert set(trace.sensing_requested[1:].sum(axis=1)) == {1, 2}


def test_periodic_schedule_is_current_value_and_availability_independent() -> None:
    observed = np.ones((96, 4), dtype=np.bool_)
    changed = observed.copy()
    changed[20, 2] = False
    left = build_fit_sensing_schedule(
        observed, _field(), _budget(), policy="scheduled_fit_sensing_periodic"
    )
    right = build_fit_sensing_schedule(
        changed, _field(), _budget(), policy="scheduled_fit_sensing_periodic"
    )
    assert np.array_equal(left.sensing_requested, right.sensing_requested)
    assert not right.reports[20, 2]


def test_report_all_sensed_is_a_causal_information_superset_without_more_sensing() -> None:
    observed = np.ones((96, 4), dtype=np.bool_)
    values = np.zeros((96, 4), dtype=np.float64)
    sparse = build_event_trace(
        values, observed, tuple(range(96)), _field(), 1,
        policy="portable_local_state",
        model=ContextModel(
            "portable_local_state", (-30.0,) + (0.0,) * 6, (0.0,) * 6,
            (1.0,) * 6, 100, 0.5, 0.5, 0.25, "f" * 64,
        ),
        cutoff=0.5,
    )
    dense = build_report_all_sensed(sparse, observed)
    assert np.array_equal(dense.sensing_requested, sparse.sensing_requested)
    assert np.all(dense.reports >= sparse.reports)
    assert np.array_equal(dense.reports, dense.sensing_requested)


def test_covariance_schedule_only_uses_prior_delivery_for_future_actions() -> None:
    observed = np.ones((96, 4), dtype=np.bool_)
    changed = observed.copy()
    changed[20, :] = False
    left = build_fit_sensing_schedule(
        observed, _field(), _budget(), policy="scheduled_fit_sensing_covariance"
    )
    right = build_fit_sensing_schedule(
        changed, _field(), _budget(), policy="scheduled_fit_sensing_covariance"
    )
    assert np.array_equal(left.sensing_requested[:21], right.sensing_requested[:21])


@pytest.mark.parametrize("metric", ["pre", "post"])
@pytest.mark.parametrize("loss", ["mse", "mae"])
def test_event_value_comparison_has_fixed_denominators_and_health_regimes(
    metric: str, loss: str
) -> None:
    rng = np.random.default_rng(19)
    common = rng.normal(size=(96, 1))
    values = 15 + common + rng.normal(scale=0.2, size=(96, 4))
    observed = np.ones(values.shape, dtype=np.bool_)
    reference_trace = build_fit_sensing_schedule(
        observed, _field(), _budget(), policy="scheduled_fit_sensing_periodic"
    )
    candidate_trace = build_fit_sensing_schedule(
        observed, _field(), _budget(), policy="scheduled_fit_sensing_covariance"
    )
    reference = decode_trace(values, observed, _field(), reference_trace, decoder="full")
    candidate = decode_trace(values, observed, _field(), candidate_trace, decoder="full")
    row = compare_event_value(
        candidate, reference, values, observed, metric=metric, loss=loss,
        block_steps=24, bootstrap_samples=200, bootstrap_seed=4,
    )
    assert row["blocks"] == 4
    assert row["at_or_above_threshold"]["blocks"] > 0
    assert row["below_threshold"]["blocks"] > 0
    assert row["nodes"] == 4
    assert len(row["paired_block_bootstrap_95"]) == 2


def test_event_value_rejects_non_daily_health_blocks() -> None:
    values = np.ones((96, 4)) * 15
    observed = np.ones(values.shape, dtype=np.bool_)
    trace = build_fit_sensing_schedule(
        observed, _field(), _budget(), policy="scheduled_fit_sensing_periodic"
    )
    decoded = decode_trace(values, observed, _field(), trace, decoder="full")
    with pytest.raises(ValueError, match="exact daily"):
        compare_event_value(
            decoded, decoded, values, observed, metric="post", loss="mse",
            block_steps=12, bootstrap_samples=100, bootstrap_seed=1,
        )


def test_daily_station_metrics_use_predictions_on_source_observed_hours() -> None:
    rng = np.random.default_rng(24)
    values = 15 + rng.normal(scale=3, size=(625, 4))
    observed = np.ones(values.shape, dtype=np.bool_)
    observed[100:110, 2] = False
    trace = build_fit_sensing_schedule(
        observed,
        _field(),
        FitSensingBudget(936, 624, 4, "e" * 64),
        policy="scheduled_fit_sensing_periodic",
    )
    decoded = decode_trace(values, observed, _field(), trace, decoder="full")
    row = daily_station_metrics(decoded, values, observed, metric="post")
    assert row["targets"] >= 100
    assert row["true_high_targets"] > 0
    assert row["false_negative"] + row["true_positive"] == row["true_high_targets"]
    assert 0 <= row["recall"] <= 1
