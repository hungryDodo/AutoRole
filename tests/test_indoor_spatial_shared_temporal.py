from __future__ import annotations

import numpy as np
import pytest

from autorole.data.indoor_spatial_shared_temporal import (
    fit_increment_ar_models,
    forecast_from_last3,
    run_shared_temporal_pilot,
)


def _ar2_values(length: int, coefficients: tuple[float, float], nodes: int = 2) -> np.ndarray:
    increments = np.zeros((length - 1, nodes))
    increments[0] = np.arange(1, nodes + 1)
    increments[1] = np.arange(2, nodes + 2)
    for index in range(2, len(increments)):
        increments[index] = coefficients[0] * increments[index - 1] + coefficients[1] * increments[index - 2]
    return np.vstack((np.zeros(nodes), np.cumsum(increments, axis=0)))


def test_shared_ar2_recovers_noise_free_closed_form_coefficients_on_same_support() -> None:
    values = _ar2_values(32, (0.6, -0.2), nodes=3)
    fit = fit_increment_ar_models(values)
    np.testing.assert_allclose(fit["shared_ar2"]["coefficients"], [0.6, -0.2], atol=1e-12)
    np.testing.assert_allclose(fit["node_ar2"]["coefficients"], [[0.6, -0.2]] * 3, atol=1e-12)
    assert fit["support"] == {"increment_target": "d[2:]", "features": ["d[1:-1]", "d[:-2]"],
                              "rows_per_node": 29, "pooled_rows": 87}


def test_forecast_is_scalar_loop_recursion_and_cannot_read_future_values() -> None:
    values = _ar2_values(30, (0.5, 0.25), nodes=1)
    coeff = np.array([0.5, 0.25])
    actual = forecast_from_last3(values[5:8], coeff, 5)[:, 0]
    previous, older, level = values[7, 0] - values[6, 0], values[6, 0] - values[5, 0], values[7, 0]
    expected = []
    for _ in range(5):
        next_increment = .5 * previous + .25 * older
        level += next_increment
        expected.append(level)
        older, previous = previous, next_increment
    np.testing.assert_allclose(actual, expected)
    poisoned = values.copy()
    poisoned[8:] += 1e6
    np.testing.assert_allclose(forecast_from_last3(poisoned[5:8], coeff, 5), actual[:, None])


def test_pilot_uses_identical_targets_and_origins_for_every_model() -> None:
    train = _ar2_values(40, (0.4, 0.2), nodes=2)
    evaluation = _ar2_values(27, (0.4, 0.2), nodes=2)
    result = run_shared_temporal_pilot(train, evaluation, horizons=(1, 2, 4), primary_horizons=(2, 4), day_steps=7)
    assert result["origin_indices"] == list(range(2, 23))
    assert all(np.asarray(row["squared_errors"]).shape == (21, 2, 3) for row in result["models"].values())
    assert result["models"]["shared_ar2"]["per_day"]["includes_terminal_tail"] is True
    assert result["decision_candidate"] is True


def test_per_day_target_sums_and_counts_include_the_terminal_partial_day_exactly() -> None:
    train = _ar2_values(40, (0.4, 0.2), nodes=1)
    evaluation = _ar2_values(15, (0.4, 0.2), nodes=1)
    evaluation[9, 0] += 1.0
    result = run_shared_temporal_pilot(train, evaluation, horizons=(1, 3), primary_horizons=(1, 3), day_steps=5)
    errors = np.asarray(result["models"]["rw"]["squared_errors"])
    per_day = result["models"]["rw"]["per_day"]
    expected_sums = np.zeros((3, 2, 1))
    expected_counts = np.zeros((3, 2), dtype=int)
    for origin_index, origin in enumerate(result["origin_indices"]):
        for horizon_index, horizon in enumerate((1, 3)):
            day = (origin + horizon) // 5
            expected_sums[day, horizon_index] += errors[origin_index, :, horizon_index]
            expected_counts[day, horizon_index] += 1
    np.testing.assert_allclose(per_day["squared_error_sums"], expected_sums)
    np.testing.assert_array_equal(per_day["origin_counts"], expected_counts)
    assert per_day["origin_counts"][-1] == [3, 5]


def test_shared_fit_and_forecast_are_node_permutation_equivariant_and_scale_shift_safe() -> None:
    train = _ar2_values(40, (0.45, -0.1), nodes=3)
    evaluation = _ar2_values(27, (0.45, -0.1), nodes=3)
    evaluation[8:, 1] += np.linspace(0.0, 0.3, len(evaluation) - 8)
    base = run_shared_temporal_pilot(train, evaluation)
    permuted = run_shared_temporal_pilot(train[:, [2, 0, 1]], evaluation[:, [2, 0, 1]])
    scaled_shifted = run_shared_temporal_pilot(3 * train + 11, 3 * evaluation + 11)
    np.testing.assert_allclose(permuted["fits"]["shared_ar2"]["coefficients"], base["fits"]["shared_ar2"]["coefficients"])
    np.testing.assert_allclose(np.asarray(permuted["models"]["shared_ar2"]["squared_errors"]),
                               np.asarray(base["models"]["shared_ar2"]["squared_errors"])[:, [2, 0, 1]], atol=1e-12)
    assert scaled_shifted["models"]["shared_ar2"]["normalized_primary_average_horizons_mse"] == pytest.approx(
        base["models"]["shared_ar2"]["normalized_primary_average_horizons_mse"])


def test_noisy_nonzero_errors_have_physical_scale_squared_and_normalized_invariance() -> None:
    train = _ar2_values(40, (0.45, -0.1), nodes=2)
    evaluation = _ar2_values(27, (0.45, -0.1), nodes=2)
    evaluation[8:, 0] += np.linspace(0.0, 0.3, len(evaluation) - 8)
    base = run_shared_temporal_pilot(train, evaluation)
    scaled = run_shared_temporal_pilot(4 * train + 7, 4 * evaluation + 7)
    base_mse = base["models"]["shared_ar2"]["physical_primary_average_horizons_mse"]
    assert base_mse > 0.0
    assert scaled["models"]["shared_ar2"]["physical_primary_average_horizons_mse"] == pytest.approx(16 * base_mse)
    assert scaled["models"]["shared_ar2"]["normalized_primary_average_horizons_mse"] == pytest.approx(
        base["models"]["shared_ar2"]["normalized_primary_average_horizons_mse"])


def test_unstable_coefficients_are_reported_not_clipped() -> None:
    values = _ar2_values(32, (1.2, 0.1), nodes=1)
    fit = fit_increment_ar_models(values)
    assert fit["shared_ar2"]["coefficients"][0] == pytest.approx(1.2)
    assert fit["shared_ar2"]["root_diagnostics"]["stable"] is False
    assert fit["shared_ar2"]["root_diagnostics"]["spectral_radius"] > 1.0


@pytest.mark.parametrize("train,evaluation", [
    (np.ones((12, 1)), np.ones((12, 1))),
    (np.ones((11, 1)), np.ones((12, 1))),
    (np.full((12, 1), np.nan), np.ones((12, 1))),
])
def test_invalid_and_zero_scale_inputs_fail(train: np.ndarray, evaluation: np.ndarray) -> None:
    with pytest.raises(ValueError):
        run_shared_temporal_pilot(train, evaluation)


def test_bool_and_duplicate_horizon_inputs_are_rejected() -> None:
    values = _ar2_values(20, (0.4, 0.2), nodes=1)
    with pytest.raises(ValueError):
        run_shared_temporal_pilot(values, values, horizons=(1, True))
    with pytest.raises(ValueError):
        run_shared_temporal_pilot(values, values, primary_horizons=(2, 2))
    with pytest.raises(ValueError):
        run_shared_temporal_pilot(values, values, day_steps=True)
