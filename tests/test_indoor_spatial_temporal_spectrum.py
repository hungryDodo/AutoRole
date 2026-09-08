from __future__ import annotations

import json

import numpy as np
import pytest

from autorole.data.indoor_spatial_temporal_spectrum import temporal_spectrum_audit


def _tone_field(*, days: int = 3, tail: int = 0, scale: float = 1.0) -> tuple[np.ndarray, float]:
    period_seconds, block_seconds, tone_period = 60.0, 3600.0, 900.0
    time = np.arange(days * int(block_seconds / period_seconds) + tail) * period_seconds
    nuisance = 0.2 * scale * np.sin(2 * np.pi * time / 1200.0)
    first = scale * np.sin(2 * np.pi * time / tone_period) + nuisance
    second = 2 * scale * np.sin(2 * np.pi * (time - 120.0) / tone_period) + nuisance
    return np.column_stack((first, second)), tone_period


def test_weighted_parseval_and_tone_peaks_are_exact_on_fft_grid() -> None:
    values, tone_period = _tone_field()
    result = temporal_spectrum_audit(values, period_seconds=60, block_seconds=3600)
    frequency = 1.0 / tone_period
    index = np.flatnonzero(np.isclose(result["frequencies_hz"], frequency))[0]
    df = result["frequencies_hz"][1] - result["frequencies_hz"][0]
    window = np.hanning(60)
    centered = values.reshape(3, 60, 2) - values.reshape(3, 60, 2).mean(axis=1, keepdims=True)
    expected_energy = np.square(centered * window[None, :, None]).sum(axis=1).mean(axis=0) / np.square(window).sum()

    np.testing.assert_allclose(np.asarray(result["mean_psd_input_squared_per_hz"]).sum(axis=0) * df, expected_energy)
    assert result["selected_frequency_hz"] == pytest.approx(frequency)
    assert [row["mean_psd_peak_period_seconds"] for row in result["node_mean_psd_peaks"]] == pytest.approx([tone_period, tone_period])
    np.testing.assert_allclose(np.asarray(result["coherence_magnitude_squared"], dtype=float), 1.0)
    np.testing.assert_allclose(
        np.diag(np.asarray(result["selected_cross_spectral_real_input_squared_per_hz"])),
        np.asarray(result["mean_psd_input_squared_per_hz"])[index],
    )
    assert result["phase_radians"][0][1] == pytest.approx(2 * np.pi * 120 / tone_period, abs=0.05)
    assert np.asarray(result["mean_psd_input_squared_per_hz"])[index, 1] > np.asarray(result["mean_psd_input_squared_per_hz"])[index, 0]


def test_node_permutation_and_scale_preserve_selection_and_units() -> None:
    values, _ = _tone_field(scale=1.0)
    base = temporal_spectrum_audit(values, period_seconds=60, block_seconds=3600)
    permuted = temporal_spectrum_audit(values[:, ::-1], period_seconds=60, block_seconds=3600)
    scaled = temporal_spectrum_audit(3 * values, period_seconds=60, block_seconds=3600)

    assert permuted["selected_frequency_hz"] == pytest.approx(base["selected_frequency_hz"])
    np.testing.assert_allclose(np.asarray(permuted["mean_psd_input_squared_per_hz"]), np.asarray(base["mean_psd_input_squared_per_hz"])[:, ::-1])
    np.testing.assert_allclose(np.asarray(scaled["mean_psd_input_squared_per_hz"]), 9 * np.asarray(base["mean_psd_input_squared_per_hz"]))
    reversed_nodes = np.ix_([1, 0], [1, 0])
    np.testing.assert_allclose(np.asarray(permuted["selected_cross_spectral_real_input_squared_per_hz"]), np.asarray(base["selected_cross_spectral_real_input_squared_per_hz"])[reversed_nodes])
    np.testing.assert_allclose(np.asarray(permuted["selected_cross_spectral_imag_input_squared_per_hz"]), np.asarray(base["selected_cross_spectral_imag_input_squared_per_hz"])[reversed_nodes])
    np.testing.assert_allclose(np.asarray(temporal_spectrum_audit(values * [1, -1], period_seconds=60, block_seconds=3600)["mean_psd_input_squared_per_hz"]), np.asarray(base["mean_psd_input_squared_per_hz"]))


def test_terminal_tail_and_constant_node_are_retained_without_infinities() -> None:
    values, _ = _tone_field(tail=7)
    values[:, 1] = 4.0
    result = temporal_spectrum_audit(values, period_seconds=60, block_seconds=3600)

    assert result["terminal_tail_dropped_rows"] == 7
    assert len(result["day_node_peaks"]) == 6
    assert result["node_mean_psd_peaks"][1]["mean_psd_peak_frequency_hz"] is None
    assert result["day_node_peaks"][1]["band_fraction_of_total_non_dc_power"] is None
    assert result["coherence_magnitude_squared"][1][0] is None
    assert result["top_eigenvalue_trace_fraction"] == pytest.approx(1.0)

    constant = temporal_spectrum_audit(np.ones((127, 2)), period_seconds=60, block_seconds=3600)
    assert constant["selected_frequency_hz"] is None
    assert constant["coherence_magnitude_squared"] is None
    assert constant["top_eigenvalue_trace_fraction"] is None
    assert all(row["peak_frequency_hz"] is None for row in constant["day_node_peaks"])
    assert json.dumps(constant, allow_nan=False)


def test_yaml_bounds_and_varying_daily_phase_have_finite_nontrivial_coherence() -> None:
    values, _ = _tone_field()
    yaml_bounds = temporal_spectrum_audit(values, period_seconds=60, block_seconds=3600, period_range_seconds=[600, 7200])
    assert yaml_bounds["period_range_seconds"] == [600.0, 7200.0]

    sample = np.arange(60) * 60.0
    first = np.tile(np.sin(2 * np.pi * sample / 900.0), 3)
    second = np.concatenate([np.sin(2 * np.pi * sample / 900.0 + phase) for phase in (0, 2 * np.pi / 3, 4 * np.pi / 3)])
    result = temporal_spectrum_audit(np.column_stack((first, second)), period_seconds=60, block_seconds=3600)
    assert 0.0 <= result["coherence_magnitude_squared"][0][1] < 0.01
    assert json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "values,period,block,bounds",
    [
        (np.ones((120, 2)), 0, 3600, (600, 7200)),
        (np.ones((120, 2)), 60, 3599, (600, 7200)),
        (np.ones((4, 2)), 60, 120, (600, 7200)),
        (np.ones((120, 2)), 60, 3600, (7200, 600)),
        (np.ones((120, 2)), 60, 3600, (10, 20)),
        (np.ones((119, 2)), 60, 3600, (600, 7200)),
        (np.array([[1.0, np.nan]] * 120), 60, 3600, (600, 7200)),
        (np.tile([1e308, -1e308], (120, 1)), 60, 3600, (600, 7200)),
    ],
)
def test_invalid_temporal_spectrum_inputs_raise(values: np.ndarray, period: float, block: float, bounds: tuple[float, float]) -> None:
    with pytest.raises(ValueError):
        temporal_spectrum_audit(values, period_seconds=period, block_seconds=block, period_range_seconds=bounds)
