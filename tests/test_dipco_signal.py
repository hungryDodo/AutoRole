import numpy as np
import pytest

from autorole.data.dipco_signal import SAMPLES, audit_mono_pcm16, shared_frontend_diagnostic


def test_known_envelope_shift_reports_lag_and_tie_rule():
    bins = np.arange(SAMPLES // 160, dtype=np.int16)
    envelope = np.repeat((bins % 100) + 1, 160)
    shifted = np.concatenate((np.zeros(1600, dtype=np.int16), envelope[:-1600]))
    result = audit_mono_pcm16(np.column_stack((envelope, shifted, envelope)))
    pair = result["envelope"]["all_180s_pair_stats"]["ch0_ch1"]["best_lag"]
    assert pair["valid"] is True
    assert pair["lag_10ms_bins"] == -10
    assert result["envelope"]["all_180s_pair_stats"]["ch0_ch2"]["best_lag"]["lag_10ms_bins"] == 0


def test_silence_is_explicitly_degenerate_not_nan():
    result = audit_mono_pcm16(np.zeros((SAMPLES, 3), dtype=np.int16))
    pair = result["envelope"]["all_180s_pair_stats"]["ch0_ch1"]
    assert pair["zero_lag"] == {"valid": False, "score": None}
    assert pair["best_lag"] == {"valid": False, "score": None, "lag_10ms_bins": None}


def test_pcm_counters_and_exact_duplicate_flags():
    pcm = np.zeros((SAMPLES, 3), dtype=np.int16)
    pcm[:4, 0] = np.array([-32768, 32767, 7, -7], dtype=np.int16)
    pcm[:, 1] = pcm[:, 0]
    result = audit_mono_pcm16(pcm)
    first = result["pcm"]["channels"][0]
    assert first["minimum"] == -32768 and first["maximum"] == 32767
    assert first["rail_fraction"] == pytest.approx(2 / SAMPLES)
    assert first["zero_fraction"] == pytest.approx((SAMPLES - 4) / SAMPLES)
    assert result["pcm"]["exact_duplicate_flags"] == {"ch0_ch1": True, "ch0_ch2": False, "ch1_ch2": False}


def test_frontend_is_channel_local_and_nonoverlap_future_safe():
    pcm = np.zeros((SAMPLES, 3), dtype=np.int16)
    one_second = np.arange(16000)
    tone = np.rint(1000 * np.sin(2 * np.pi * 600 * one_second / 16000)).astype(np.int16)
    pcm[:16000, 0] = tone
    baseline, metadata = shared_frontend_diagnostic(pcm)
    altered = pcm.copy()
    altered[16000:, 0] = np.resize(tone * 2, SAMPLES - 16000)
    later, _ = shared_frontend_diagnostic(altered)
    assert baseline.shape == (180, 3, 32)
    assert metadata["scaler"] == "none" and metadata["other_channels_per_feature"] is False
    assert np.array_equal(baseline[0, 0], later[0, 0])
    assert np.array_equal(baseline[:, 1], later[:, 1])
    assert np.max(later[1:, 0] - baseline[1:, 0]) > 1.0
