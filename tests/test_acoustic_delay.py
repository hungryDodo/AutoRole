import numpy as np
import pytest

from autorole.data.acoustic_delay import gcc_phat


def _delayed_pair(delay, gain=1.):
    rng = np.random.default_rng(91)
    source = rng.normal(size=50_000)
    start = 10_000
    left = source[start:start + 8192].copy()
    right = gain * source[start - delay:start - delay + 8192]
    return left, right


@pytest.mark.parametrize("delay,gain", [(0, .25), (80, 1.), (-80, -2.), (800, 1.), (-800, 1.), (3200, 1.), (-3200, 1.)])
def test_gcc_phat_sign_gain_and_input_immutability(delay, gain):
    left, right = _delayed_pair(delay, gain)
    original, right_original = left.copy(), right.copy()
    result = gcc_phat(left, right, max_delay_ms=250.)
    assert result["delay_samples"] == delay
    assert np.array_equal(left, original) and np.array_equal(right, right_original)


def test_zero_and_constant_channels_are_ambiguous_not_exceptional():
    for value in (np.zeros(64), np.ones(64)):
        result = gcc_phat(value, value)
        assert not result["valid"] and not result["heuristic_reliable"]
        assert result["delay_samples"] is None


def test_guard_statistics_and_invalid_options_are_finite_or_rejected():
    left, right = _delayed_pair(80)
    result = gcc_phat(left, right, guard_ms=1.)
    assert all(np.isfinite(result[key]) for key in ("peak_abs", "peak_signed", "sidelobe_median", "sidelobe_mad", "robust_psr", "peak_to_secondary_ratio"))
    with pytest.raises(ValueError):
        gcc_phat(left, right, nfft=64)
    with pytest.raises(ValueError):
        gcc_phat(np.array([np.nan] * 32), np.zeros(32))


def test_identical_full_band_is_ambiguous_and_missing_sidelobes_is_explicit():
    left, _ = _delayed_pair(0)
    identical = gcc_phat(left, left, lo_hz=0., hi_hz=8000.)
    assert not identical["heuristic_reliable"]
    assert np.isfinite(identical["robust_psr"]) and np.isfinite(identical["peak_to_secondary_ratio"])
    missing = gcc_phat(left, left, max_delay_ms=1e-5)
    assert missing["valid"] and not missing["heuristic_reliable"]
    assert missing["sidelobe_median"] is None and missing["robust_psr"] is None
