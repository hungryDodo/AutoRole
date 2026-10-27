"""Bounded GCC-PHAT delay instrument; it does not establish clock alignment."""
from __future__ import annotations

import numpy as np


def _invalid(reason, sample_rate, nfft, floor):
    return {"valid": False, "reason": reason, "delay_samples": None, "delay_ms": None,
            "peak_abs": None, "peak_signed": None, "sidelobe_median": None, "sidelobe_mad": None,
            "robust_psr": None, "peak_to_secondary_ratio": None, "heuristic_reliable": False,
            "cross_power_floor": floor, "sample_rate_hz": sample_rate, "nfft": nfft}


def gcc_phat(left, right, *, sample_rate=16000, nfft=32768, lo_hz=300., hi_hz=3400.,
             max_delay_ms=250., guard_ms=1., floor_relative=1e-12, mad_floor=1e-12,
             psr_min=8., peak_ratio_min=1.5):
    """Estimate integer delay; positive values mean the right input arrives later.

    The implementation uses ``conj(X_left) * X_right``; its inverse transform
    is sampled at ``lag`` so the public convention is positive-for-right-late.
    Reliability is only a sidelobe heuristic, not a confidence or clock claim.
    """
    left, right = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    if (left.ndim != 1 or right.ndim != 1 or len(left) != len(right) or len(left) < 32
            or not np.isfinite(left).all() or not np.isfinite(right).all()):
        raise ValueError("left and right must be equal finite one-dimensional arrays of length at least 32")
    if (not isinstance(nfft, int) or nfft < 2 * len(left) - 1 or not np.isfinite(sample_rate) or sample_rate <= 0
            or not np.isfinite(lo_hz) or not np.isfinite(hi_hz) or not 0 <= lo_hz < hi_hz <= sample_rate / 2
            or any(not np.isfinite(value) or value <= 0 for value in
                   (max_delay_ms, guard_ms, floor_relative, mad_floor, psr_min, peak_ratio_min))):
        raise ValueError("invalid GCC-PHAT options")
    lag_limit = int(round(max_delay_ms * sample_rate / 1000.0))
    if lag_limit < 0 or 2 * lag_limit + 1 >= nfft:
        raise ValueError("max delay search does not fit nfft")
    left = (left.copy() - left.mean()) * np.hanning(len(left))
    right = (right.copy() - right.mean()) * np.hanning(len(right))
    frequency = np.fft.rfftfreq(nfft, 1.0 / sample_rate)
    band = (frequency >= lo_hz) & (frequency <= hi_hz)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        cross = np.conj(np.fft.rfft(left, nfft)) * np.fft.rfft(right, nfft)
    magnitude = np.abs(cross[band])
    maximum = float(magnitude.max()) if len(magnitude) else 0.0
    if not np.isfinite(maximum):
        return _invalid("nonfinite_cross_power", sample_rate, nfft, None)
    floor = max(floor_relative * maximum, np.finfo(np.float64).tiny)
    if maximum == 0.0:
        return _invalid("degenerate_zero_cross_power", sample_rate, nfft, floor)
    weighted = np.zeros_like(cross)
    weighted[band] = cross[band] / np.maximum(np.abs(cross[band]), floor)
    correlation = np.fft.irfft(weighted, nfft)
    lags = np.arange(-lag_limit, lag_limit + 1, dtype=np.int64)
    values = correlation[lags % nfft]
    absolute = np.abs(values)
    highest = absolute.max()
    choices = lags[np.flatnonzero(absolute == highest)]
    lag = int(sorted(choices.tolist(), key=lambda value: (abs(value), value))[0])
    chosen = int(np.flatnonzero(lags == lag)[0])
    peak = float(values[chosen]); peak_abs = float(absolute[chosen])
    guard = int(round(guard_ms * sample_rate / 1000.0))
    sidelobes = absolute[np.abs(lags - lag) > guard]
    if not len(sidelobes):
        return {**_invalid("ambiguous_missing_sidelobes", sample_rate, nfft, floor), "valid": True,
                "delay_samples": lag, "delay_ms": 1000.0 * lag / sample_rate, "peak_abs": peak_abs, "peak_signed": peak}
    median = float(np.median(sidelobes)); mad = float(np.median(np.abs(sidelobes - median)))
    secondary = float(sidelobes.max())
    psr = float((peak_abs - median) / (1.4826 * mad + mad_floor))
    ratio = float(peak_abs / (secondary + mad_floor))
    reliable = bool(psr >= psr_min and ratio >= peak_ratio_min and mad > mad_floor and secondary > mad_floor)
    return {"valid": True, "reason": "ok" if reliable else "ambiguous_sidelobes", "delay_samples": lag,
            "delay_ms": 1000.0 * lag / sample_rate, "peak_abs": peak_abs, "peak_signed": peak,
            "sidelobe_median": median, "sidelobe_mad": mad, "robust_psr": psr,
            "peak_to_secondary_ratio": ratio, "heuristic_reliable": reliable, "cross_power_floor": floor,
            "sample_rate_hz": sample_rate, "nfft": nfft}


__all__ = ["gcc_phat"]
