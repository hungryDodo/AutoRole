"""Train-only descriptive temporal spectrum summaries for observed indoor nodes."""

from __future__ import annotations

import json

import numpy as np


def _peak_row(frequencies: np.ndarray, power: np.ndarray, band: np.ndarray) -> tuple[float | None, float | None, float | None]:
    candidate = power[band]
    if not np.any(candidate > 0.0):
        return None, None, None
    index = band[int(np.argmax(candidate))]
    frequency = float(frequencies[index])
    return frequency, 1.0 / frequency, float(power[index])


def temporal_spectrum_audit(
    values: np.ndarray,
    period_seconds: float,
    block_seconds: float = 86400,
    period_range_seconds: tuple[float, float] = (600, 7200),
) -> dict:
    """Summarize complete, disjoint day spectra without fitting or forecasting."""
    source = np.asarray(values, dtype=float)
    if source.ndim != 2 or source.shape[1] < 1 or not np.isfinite(source).all():
        raise ValueError("values must be a finite [time, node] array")
    if (not np.isfinite(period_seconds) or not np.isfinite(block_seconds)
            or period_seconds <= 0 or block_seconds <= 0):
        raise ValueError("period and block seconds must be positive and finite")
    if not isinstance(period_range_seconds, (list, tuple)) or len(period_range_seconds) != 2:
        raise ValueError("period range must contain two finite bounds")
    try:
        minimum_period, maximum_period = map(float, period_range_seconds)
    except (TypeError, ValueError) as exc:
        raise ValueError("period range must contain two finite bounds") from exc
    if not np.isfinite((minimum_period, maximum_period)).all():
        raise ValueError("period range must contain two finite bounds")
    if minimum_period <= 0 or maximum_period <= minimum_period:
        raise ValueError("period range must be positive and ordered")
    steps_float = block_seconds / period_seconds
    steps = int(round(steps_float))
    if steps < 3 or not np.isclose(steps_float, steps, rtol=0, atol=1e-9):
        raise ValueError("block_seconds must be an integral number of samples")
    days, tail = divmod(len(source), steps)
    if days < 2:
        raise ValueError("at least two complete disjoint blocks are required")

    frequencies = np.fft.rfftfreq(steps, d=period_seconds)
    band = np.flatnonzero((frequencies >= 1.0 / maximum_period) & (frequencies <= 1.0 / minimum_period))
    band = band[frequencies[band] > 0.0]
    if not len(band):
        raise ValueError("period range has no usable Fourier frequency for this block")

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            complete = source[: days * steps].reshape(days, steps, source.shape[1])
            centered = complete - complete.mean(axis=1, keepdims=True)
            window = np.hanning(steps)
            scale = period_seconds / float(np.square(window).sum())
            coefficients = np.fft.rfft(centered * window[None, :, None], axis=1)
            power = scale * np.square(np.abs(coefficients))
            if steps % 2 == 0:
                power[:, 1:-1] *= 2.0
            else:
                power[:, 1:] *= 2.0
            mean_power = power.mean(axis=0)
    except FloatingPointError as exc:
        raise ValueError("spectrum calculation overflowed") from exc
    if not np.isfinite(coefficients).all() or not np.isfinite(power).all() or not np.isfinite(mean_power).all():
        raise ValueError("spectrum calculation overflowed")
    non_dc = np.arange(1, len(frequencies))

    day_peaks = []
    for day in range(days):
        for node in range(source.shape[1]):
            frequency, period, peak_power = _peak_row(frequencies, power[day, :, node], band)
            total = float(power[day, non_dc, node].sum())
            band_fraction = None if total <= 0.0 else float(power[day, band, node].sum() / total)
            day_peaks.append({"day": day, "node": node, "peak_frequency_hz": frequency,
                              "peak_period_seconds": period, "peak_power_input_squared_per_hz": peak_power,
                              "band_fraction_of_total_non_dc_power": band_fraction})
    node_peaks = []
    normalized = []
    for node in range(source.shape[1]):
        frequency, period, peak_power = _peak_row(frequencies, mean_power[:, node], band)
        total = float(mean_power[non_dc, node].sum())
        band_fraction = None if total <= 0.0 else float(mean_power[band, node].sum() / total)
        node_peaks.append({"node": node, "mean_psd_peak_frequency_hz": frequency,
                           "mean_psd_peak_period_seconds": period,
                           "mean_psd_peak_power_input_squared_per_hz": peak_power,
                           "band_fraction_of_total_non_dc_power": band_fraction})
        if total > 0.0:
            normalized.append(mean_power[:, node] / total)
    pooled = np.mean(normalized, axis=0) if normalized else np.zeros(len(frequencies))
    selected_frequency, _, _ = _peak_row(frequencies, pooled, band)
    selected_index = None if selected_frequency is None else int(np.flatnonzero(frequencies == selected_frequency)[0])

    cross_real = cross_imag = coherence = phase = eigfraction = None
    if selected_index is not None:
        cross_scale = scale * (1.0 if selected_index == 0 or (steps % 2 == 0 and selected_index == steps // 2) else 2.0)
        cross = cross_scale * np.mean(
            coefficients[:, selected_index, :, None] * coefficients[:, selected_index, None, :].conj(), axis=0
        )
        diagonal = np.real(np.diag(cross))
        denominator = diagonal[:, None] * diagonal[None, :]
        coherent = denominator > 0.0
        coherence_values = np.full(cross.shape, None, dtype=object)
        coherence_values[coherent] = np.clip(np.square(np.abs(cross[coherent])) / denominator[coherent], 0.0, 1.0)
        phase_values = np.full(cross.shape, None, dtype=object)
        nonzero_cross = np.abs(cross) > 0.0
        phase_values[nonzero_cross] = np.angle(cross[nonzero_cross])
        trace = float(diagonal.sum())
        eigfraction = None if trace <= 0.0 else float(np.linalg.eigvalsh(cross).max() / trace)
        cross_real, cross_imag = cross.real.tolist(), cross.imag.tolist()
        coherence, phase = coherence_values.tolist(), phase_values.tolist()

    result = {
        "period_seconds": float(period_seconds), "block_seconds": float(block_seconds), "block_steps": steps,
        "input_rows": len(source), "complete_blocks": days, "terminal_tail_dropped_rows": tail,
        "period_range_seconds": [minimum_period, maximum_period], "frequencies_hz": frequencies.tolist(),
        "mean_psd_input_squared_per_hz": mean_power.tolist(), "day_node_peaks": day_peaks,
        "node_mean_psd_peaks": node_peaks, "pooled_normalized_mean_psd": pooled.tolist(),
        "selected_frequency_hz": selected_frequency,
        "frequency_selection": "train_only_pooled_normalized_node_mean_psd_within_predefined_period_range",
        "selected_cross_spectral_real_input_squared_per_hz": cross_real,
        "selected_cross_spectral_imag_input_squared_per_hz": cross_imag,
        "coherence_magnitude_squared": coherence, "phase_radians": phase,
        "top_eigenvalue_trace_fraction": eigfraction,
        "claims": {"train_only_descriptive": True, "significance_tested": False, "causal_claim": False,
                   "frequency_fit_or_forecast": False},
    }
    json.dumps(result, allow_nan=False)
    return result
