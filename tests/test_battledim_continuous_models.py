from __future__ import annotations

import numpy as np

from autorole.data.battledim_continuous_models import (
    fit_continuous_feature_models,
    score_correlated_hotelling,
    score_local_tail,
    score_pairwise_mre,
    selection_diagnostics,
    selector_indices,
)


def _pressure(steps: int = 48, nodes: int = 6) -> np.ndarray:
    time = np.arange(steps, dtype=np.float64)
    common = 40.0 + 0.2 * np.sin(2.0 * np.pi * time / 4.0) + 0.01 * time
    return np.stack(
        [common + node * 0.7 + 0.01 * np.cos(time * (node + 1)) for node in range(nodes)],
        axis=1,
    )


def _models(pressure: np.ndarray):
    return fit_continuous_feature_models(
        pressure,
        season_steps=4,
        clean_stop_step=12,
        fit_stop_step=24,
        local_tail_history_steps=8,
        alpha=0.1,
        minimum_scale=0.001,
        covariance_shrinkage=0.2,
    )


def test_feature_fit_and_validation_prefix_ignore_future_rows() -> None:
    pressure = _pressure()
    baseline = _models(pressure)
    poisoned = pressure.copy()
    poisoned[24:, 4] += 1000.0
    changed = _models(poisoned)

    np.testing.assert_array_equal(
        baseline.local_tail_scores[:24], changed.local_tail_scores[:24]
    )
    np.testing.assert_array_equal(baseline.pairwise_intercept, changed.pairwise_intercept)
    np.testing.assert_array_equal(baseline.pairwise_slope, changed.pairwise_slope)
    assert not np.array_equal(
        baseline.local_tail_scores[25:, 4], changed.local_tail_scores[25:, 4]
    )


def test_selectors_are_exact_k_and_dynamic_uses_stable_node_ties() -> None:
    scores = np.zeros((7, 6), dtype=np.float64)
    scores[3, 5] = 2.0
    static = selector_indices(
        scores,
        kind="fit_detection_static_k4",
        reports_per_step=2,
        static_subset=(1, 4),
    )
    rotating = selector_indices(
        scores,
        kind="deterministic_round_robin_k4",
        reports_per_step=2,
        static_subset=(1, 4),
    )
    dynamic = selector_indices(
        scores,
        kind="causal_current_local_tail_top4",
        reports_per_step=2,
        static_subset=(1, 4),
    )

    assert np.array_equal(static, np.tile([1, 4], (7, 1)))
    assert np.array_equal(rotating[0], [0, 1])
    assert np.array_equal(rotating[1], [2, 3])
    assert np.array_equal(dynamic[0], [0, 1])
    assert np.array_equal(dynamic[3], [0, 5])


def test_selected_statistics_do_not_read_an_unselected_current_sensor() -> None:
    pressure = _pressure()
    baseline_models = _models(pressure)
    selected = np.tile([0, 1, 2, 3], (len(pressure), 1))
    baseline_pairwise = score_pairwise_mre(pressure, selected, baseline_models)
    baseline_hotelling = score_correlated_hotelling(baseline_models, selected)

    poisoned = pressure.copy()
    poisoned[30:, 5] += 500.0
    poisoned_models = _models(poisoned)
    changed_pairwise = score_pairwise_mre(poisoned, selected, poisoned_models)
    changed_hotelling = score_correlated_hotelling(poisoned_models, selected)

    np.testing.assert_array_equal(baseline_pairwise[0], changed_pairwise[0])
    np.testing.assert_array_equal(baseline_pairwise[1], changed_pairwise[1])
    np.testing.assert_array_equal(baseline_hotelling[0], changed_hotelling[0])
    np.testing.assert_array_equal(baseline_hotelling[1], changed_hotelling[1])


def test_pairwise_mre_location_rule_identifies_dropped_predictor() -> None:
    pressure = _pressure(steps=40, nodes=5)
    models = _models(pressure)
    selected = np.tile(np.arange(5), (len(pressure), 1))
    changed = pressure.copy()
    changed[-1, 3] -= 5.0

    statistic, location = score_pairwise_mre(changed, selected, models)

    assert location[-1] == 3
    assert statistic[-1] > np.quantile(statistic[:-1], 0.99)


def test_local_tail_score_and_selection_diagnostics_are_explicit() -> None:
    scores = np.asarray(
        [[1.0, 2.0, 0.0], [4.0, 3.0, 0.0], [5.0, 1.0, 0.0]], dtype=np.float64
    )
    selected = np.asarray([[0, 1], [0, 1], [0, 2]], dtype=np.int16)

    statistic, location = score_local_tail(scores, selected)
    diagnostics = selection_diagnostics(selected)

    np.testing.assert_array_equal(statistic, [2.0, 4.0, 5.0])
    np.testing.assert_array_equal(location, [1, 0, 0])
    assert diagnostics == {
        "selection_change_steps": 1,
        "selection_change_rate": 0.5,
        "mean_selection_dwell_steps": 1.5,
        "minimum_selection_dwell_steps": 1,
        "unique_selected_subsets": 2,
    }
