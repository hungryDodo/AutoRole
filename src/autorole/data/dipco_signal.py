"""Pure NumPy descriptive checks for three synchronized-looking PCM channels.

These functions do not establish measured clock synchronization or alignment.
"""
from __future__ import annotations

from itertools import combinations
from math import ceil, log2

import numpy as np

SAMPLE_RATE = 16_000
SECONDS = 180
CHANNELS = 3
SAMPLES = SAMPLE_RATE * SECONDS
ENVELOPE_SAMPLES = 160


def _samples(samples: np.ndarray) -> np.ndarray:
    x = np.asarray(samples)
    if x.shape != (SAMPLES, CHANNELS) or x.dtype != np.int16:
        raise ValueError(f"expected int16 PCM shape ({SAMPLES}, {CHANNELS})")
    return x


def _pearson(left: np.ndarray, right: np.ndarray) -> dict[str, float | bool | None]:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if len(a) < 2 or np.all(a == a[0]) or np.all(b == b[0]):
        return {"valid": False, "score": None}
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.sqrt(np.dot(a, a) * np.dot(b, b)))
    if denominator == 0.0:
        return {"valid": False, "score": None}
    return {"valid": True, "score": float(np.clip(np.dot(a, b) / denominator, -1.0, 1.0))}


def _lagged_pearson(left: np.ndarray, right: np.ndarray, max_lag: int = 100) -> dict[str, object]:
    """Positive lag compares left[lag:] with right[:-lag], in 10 ms bins."""
    candidates = []
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            result = _pearson(left[:lag], right[-lag:])
        elif lag > 0:
            result = _pearson(left[lag:], right[:-lag])
        else:
            result = _pearson(left, right)
        if result["valid"]:
            candidates.append((float(result["score"]), lag))
    if not candidates:
        return {"valid": False, "score": None, "lag_10ms_bins": None}
    score, lag = min(candidates, key=lambda item: (-item[0], abs(item[1]), item[1]))
    return {"valid": True, "score": score, "lag_10ms_bins": lag}


def _envelope(pcm: np.ndarray) -> np.ndarray:
    square = pcm.astype(np.float64).reshape(-1, ENVELOPE_SAMPLES, CHANNELS)
    return np.sqrt(np.mean(square * square, axis=1))


def _pair_stats(envelopes: np.ndarray) -> dict[str, dict[str, object]]:
    result = {}
    for left, right in combinations(range(CHANNELS), 2):
        name = f"ch{left}_ch{right}"
        zero = _pearson(envelopes[:, left], envelopes[:, right])
        result[name] = {
            "zero_lag": zero,
            "best_lag": _lagged_pearson(envelopes[:, left], envelopes[:, right]),
        }
    return result


def shared_frontend_diagnostic(samples: np.ndarray) -> tuple[np.ndarray, dict[str, object]]:
    """Return 180x3x32 per-channel 1-second causal/non-overlap bandpower features."""
    pcm = _samples(samples).astype(np.float64).reshape(SECONDS, SAMPLE_RATE, CHANNELS)
    spectrum = np.fft.rfft(pcm, axis=1)
    power = (spectrum.real * spectrum.real + spectrum.imag * spectrum.imag) / SAMPLE_RATE
    frequencies = np.fft.rfftfreq(SAMPLE_RATE, 1.0 / SAMPLE_RATE)
    edges = np.linspace(80.0, 7600.0, 33)
    features = np.empty((SECONDS, CHANNELS, 32), dtype=np.float64)
    for band in range(32):
        lower, upper = edges[band], edges[band + 1]
        included = (frequencies >= lower) & (frequencies < upper if band < 31 else frequencies <= upper)
        features[:, :, band] = np.log1p(power[:, included, :].mean(axis=1))
    metadata = {
        "shape": [SECONDS, CHANNELS, 32], "dtype": str(features.dtype), "scaler": "none",
        "window_seconds": 1, "window_semantics": "causal_nonoverlap_emitted_at_window_close",
        "frequency_bands": 32, "frequency_hz": [80.0, 7600.0],
        "node_local_per_feature": True, "other_channels_per_feature": False,
        "cost": {"fft_transforms": SECONDS * CHANNELS, "fft_length": SAMPLE_RATE,
                 "approx_scalar_fft_ops": SECONDS * CHANNELS * 5 * SAMPLE_RATE * ceil(log2(SAMPLE_RATE))},
    }
    return features, metadata


def audit_mono_pcm16(samples: np.ndarray) -> dict[str, object]:
    """Descriptively audit exactly three 180 s mono PCM16 vectors in column order."""
    pcm = _samples(samples)
    per_channel = []
    for channel in range(CHANNELS):
        x = pcm[:, channel]
        per_channel.append({"channel": channel, "minimum": int(x.min()), "maximum": int(x.max()),
                            "zero_fraction": float(np.mean(x == 0)),
                            "rail_fraction": float(np.mean((x == np.iinfo(np.int16).min) | (x == np.iinfo(np.int16).max))),
                            "rms": float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))})
    duplicates = {f"ch{left}_ch{right}": bool(np.array_equal(pcm[:, left], pcm[:, right]))
                  for left, right in combinations(range(CHANNELS), 2)}
    envelope_rms = _envelope(pcm)
    envelope_log1p = np.log1p(envelope_rms)
    blocks = envelope_log1p.reshape(3, 6000, CHANNELS)
    frontend, frontend_metadata = shared_frontend_diagnostic(pcm)
    return {
        "scope": "descriptive consistency only; not a measured clock or alignment pass",
        "pcm": {"dtype": str(pcm.dtype), "shape": list(pcm.shape), "sample_rate_hz": SAMPLE_RATE,
                "channels": per_channel, "exact_duplicate_flags": duplicates},
        "envelope": {"bin_samples": ENVELOPE_SAMPLES, "bin_milliseconds": 10,
                     "rms": envelope_rms, "log1p": envelope_log1p,
                     "pair_statistics_input": "log1p_RMS",
                     "all_180s_pair_stats": _pair_stats(envelope_log1p),
                     "blocks_60s_pair_stats": [_pair_stats(block) for block in blocks],
                     "block_boundaries_seconds": [[0, 60], [60, 120], [120, 180]]},
        "shared_frontend": {"features": frontend, **frontend_metadata},
    }


__all__ = ["audit_mono_pcm16", "shared_frontend_diagnostic"]
