import hashlib
import json
import struct

import numpy as np
import pytest

from autorole.data import locata_activity_features as locata


def _reader(path, report_path):
    return locata.VerifiedLocataWave(
        path, report_path, expected_verification_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest())


def _fixture(tmp_path, monkeypatch, *, fmt=3, truncate=False, duplicate=False):
    frames = locata.HISTORY + 3
    channels = 2
    align = channels * 8
    samples = np.arange(frames * channels, dtype="<f8").reshape(frames, channels) / 10000
    fmt_chunk = b"fmt " + struct.pack("<IHHIIHH", 16, fmt, channels, locata.RATE,
                                      locata.RATE * align, align, 64)
    extra = b"JUNK" + struct.pack("<I", 3) + b"abc\0"
    if duplicate:
        extra += fmt_chunk
    offset = 12 + len(fmt_chunk) + len(extra) + 8
    data = samples.tobytes()
    payload = b"WAVE" + fmt_chunk + extra + b"data" + struct.pack("<I", len(data)) + data
    wave = b"RIFF" + struct.pack("<I", len(payload)) + payload
    if truncate:
        wave = wave[:-1]
    path = tmp_path / "source.wav"
    path.write_bytes(wave)
    monkeypatch.setattr(locata, "CHANNELS", channels)
    monkeypatch.setattr(locata, "BLOCK_ALIGN", align)
    monkeypatch.setattr(locata, "BYTE_RATE", locata.RATE * align)
    monkeypatch.setattr(locata, "DATA_OFFSET", offset)
    monkeypatch.setattr(locata, "DATA_BYTES", len(data))
    monkeypatch.setattr(locata, "FRAMES", frames)
    monkeypatch.setattr(locata, "EXPANDED", len(wave))
    monkeypatch.setattr(locata, "COMPRESSED", 123)
    report = {"complete": True, "whole_member_crc_verified": True, "crc32": locata.CRC,
              "expanded_bytes": len(wave), "compressed_bytes": 123, "wave_path": str(path),
              "sha256": hashlib.sha256(wave).hexdigest()}
    report_path = tmp_path / "verify.json"
    report_path.write_text(json.dumps(report))
    return path, report_path, report, samples


def test_frontend_causal_and_controls():
    x = np.zeros(locata.HISTORY + 100)
    baseline = locata.features_at_cut(x, locata.HISTORY - 1)
    x[locata.HISTORY:] = np.nan
    np.testing.assert_array_equal(locata.features_at_cut(x, locata.HISTORY - 1), baseline)
    assert baseline.shape == (724,) and baseline.dtype == np.float32
    assert np.isfinite(baseline).all()
    constant = locata.activity_features(np.ones(locata.HISTORY))
    np.testing.assert_allclose(constant[:4], [0, 0, 0, 0])
    sine = np.sin(2 * np.pi * 1000 * np.arange(locata.HISTORY) / locata.RATE)
    result = locata.activity_features(sine)
    assert np.isfinite(result).all() and not np.array_equal(result[4:], baseline[4:])
    with pytest.raises(ValueError):
        locata.features_at_cut(x, locata.HISTORY - 2)
    with pytest.raises(ValueError):
        locata.activity_features(np.full(locata.HISTORY, np.nan))
    with pytest.raises(ValueError):
        locata.activity_features(np.ones(locata.HISTORY, dtype=complex))
    with pytest.raises(ValueError):
        locata.activity_features(np.full(locata.HISTORY, 1e308))
    for cut in (-1, True):
        with pytest.raises(ValueError):
            locata.features_at_cut(x, cut)


def test_frame_alignment_and_mel_filters():
    weights = locata._mel_filters()
    np.testing.assert_allclose(weights.sum(axis=1), 1)
    assert np.all(weights >= 0)
    sine = np.sin(2 * np.pi * 1000 * np.arange(locata.HISTORY) / locata.RATE)
    bands = locata.activity_features(sine)[4:].reshape(18, 40)
    dominant = np.argmax(bands, axis=1)
    assert np.all(dominant == dominant[0])
    frequencies = np.fft.rfftfreq(2048, 1 / locata.RATE)
    assert 850 < frequencies[np.argmax(weights[dominant[0]])] < 1150
    pulse = np.zeros(locata.HISTORY)
    pulse[239] = 1
    zero = locata.activity_features(np.zeros(locata.HISTORY))[4:]
    np.testing.assert_array_equal(locata.activity_features(pulse)[4:], zero)
    pulse[9300] = 1
    changed = locata.activity_features(pulse)[4:].reshape(18, 40)
    np.testing.assert_array_equal(changed[:-1].ravel(), zero.reshape(18, 40)[:-1].ravel())
    assert np.any(changed[-1] != zero.reshape(18, 40)[-1])


def test_verified_reader_matches_direct_slices(tmp_path, monkeypatch):
    path, report, _, samples = _fixture(tmp_path, monkeypatch)
    with _reader(path, report) as reader:
        with pytest.raises(ValueError):
            reader.__enter__()
        for cut in (locata.HISTORY - 1, locata.HISTORY + 2):
            block = reader.history(cut, [1, 0])
            np.testing.assert_array_equal(block, samples[cut - locata.HISTORY + 1:cut + 1, [1, 0]])
            np.testing.assert_array_equal(locata.activity_features(block[:, 0]),
                                          locata.features_at_cut(samples[:, 1], cut))
        with pytest.raises(ValueError):
            reader.history(locata.HISTORY - 2, [0])
        for channels in ([-1], [2], [True], [0, 0]):
            with pytest.raises(ValueError):
                reader.history(locata.HISTORY - 1, channels)
        with pytest.raises(ValueError):
            reader.history(True, [0])
    with pytest.raises(ValueError):
        reader.history(locata.HISTORY - 1, [0])


@pytest.mark.parametrize("field,value", [("complete", False), ("whole_member_crc_verified", False),
    ("crc32", "00000000"), ("expanded_bytes", 1), ("compressed_bytes", 1),
    ("sha256", "0" * 64), ("wave_path", "/wrong")])
def test_integrity_gate_rejects_before_header_or_samples(tmp_path, monkeypatch, field, value):
    path, report_path, report, _ = _fixture(tmp_path, monkeypatch)
    report[field] = value
    report_path.write_text(json.dumps(report))
    monkeypatch.setattr(locata.VerifiedLocataWave, "_validate_header", lambda fd: pytest.fail("decoded before gate"))
    with pytest.raises(ValueError):
        with _reader(path, report_path):
            pytest.fail("gate accepted bad report")


def test_symlinks_and_changed_size_rejected(tmp_path, monkeypatch):
    path, report_path, report, _ = _fixture(tmp_path, monkeypatch)
    link = tmp_path / "link.wav"
    link.symlink_to(path)
    report["wave_path"] = str(link)
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError):
        with _reader(link, report_path):
            pass
    report["wave_path"] = str(path)
    report_path.write_text(json.dumps(report))
    path.write_bytes(b"short")
    with pytest.raises(ValueError):
        with _reader(path, report_path):
            pass


@pytest.mark.parametrize("kwargs", [{"fmt": 1}, {"truncate": True}, {"duplicate": True}])
def test_invalid_riff_rejected(tmp_path, monkeypatch, kwargs):
    path, report, _, _ = _fixture(tmp_path, monkeypatch, **kwargs)
    with pytest.raises(ValueError):
        with _reader(path, report):
            pass


def test_nonfinite_samples_rejected_only_when_read(tmp_path, monkeypatch):
    path, report_path, report, samples = _fixture(tmp_path, monkeypatch)
    samples[0, 0] = np.nan
    raw = bytearray(path.read_bytes())
    raw[locata.DATA_OFFSET:] = samples.tobytes()
    path.write_bytes(raw)
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    report_path.write_text(json.dumps(report))
    with _reader(path, report_path) as reader:
        with pytest.raises(ValueError):
            reader.history(locata.HISTORY - 1, [0])


def test_report_pin_and_duplicate_keys(tmp_path, monkeypatch):
    path, report_path, _, _ = _fixture(tmp_path, monkeypatch)
    pin = hashlib.sha256(report_path.read_bytes()).hexdigest()
    report_path.write_bytes(report_path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="report SHA-256"):
        with locata.VerifiedLocataWave(path, report_path, expected_verification_sha256=pin):
            pass
    report_path.write_text('{"complete": true, "complete": true}')
    with pytest.raises(ValueError, match="duplicate"):
        with _reader(path, report_path):
            pass
