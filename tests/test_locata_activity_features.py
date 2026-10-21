import hashlib
import importlib.util
import io
import json
import struct
import zipfile
import base64
import binascii
from pathlib import Path

import numpy as np
import pytest

from autorole.data import locata_activity_features as locata


def _reader(path, report_path):
    return locata.VerifiedLocataWave(
        path, report_path, expected_verification_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest())


def _fixture(tmp_path, monkeypatch, *, fmt=3, truncate=False, duplicate=False, frames=None):
    frames = frames or locata.HISTORY + 3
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


def _qualifier():
    path = Path(__file__).resolve().parents[1] / "scripts/data/check_locata_activity.py"
    spec = importlib.util.spec_from_file_location("check_locata_activity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_recording2_reader_uses_per_instance_member(tmp_path, monkeypatch):
    from dataclasses import replace
    from autorole.data import locata_audio_source as source

    path, report_path, report, samples = _fixture(tmp_path, monkeypatch)
    member = replace(source.recording2_member(), expanded=locata.EXPANDED, compressed=123, crc=int(locata.CRC, 16))
    monkeypatch.setattr(source, 'recording2_member', lambda: member)
    report.update(source_recording='dev/task4/recording2/dicit', member='dev/task4/recording2/dicit/audio_array_dicit.wav', prefix_artifact_sha256=member.header_sha,
                  declared_payload_offset=member.payload, declared_compressed_bytes=member.compressed,
                  declared_expanded_bytes=member.expanded, declared_crc32=f'{member.crc:08x}', declared_prefix_bytes=member.prefix)
    report_path.write_text(json.dumps(report))
    def reader():
        return locata.VerifiedLocataWave(path, report_path, expected_verification_sha256=hashlib.sha256(report_path.read_bytes()).hexdigest(), recording=2)
    for invalid in (True, 2.0, '2', 3):
        with pytest.raises(ValueError, match='recording'):
            locata.VerifiedLocataWave(path, report_path, expected_verification_sha256='a'*64, recording=invalid)
    with reader() as r2, _reader(path, report_path) as r1:
        np.testing.assert_array_equal(r2.history(locata.HISTORY-1, [1, 0]), samples[:locata.HISTORY, [1, 0]])
        np.testing.assert_array_equal(r1.history(locata.HISTORY-1, [0]), r2.history(locata.HISTORY-1, [0]))
        with pytest.raises(ValueError): r2.history(r2.frames, [0])
    report['prefix_artifact_sha256'] = '0' * 64; report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='identity'):
        with reader(): pass
    report['prefix_artifact_sha256'] = member.header_sha; report['source_recording'] = 'dev/task4/recording1/dicit'; report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='identity'):
        with reader(): pass


def test_recording2_metadata_integrity_and_clock(monkeypatch):
    import zlib
    from autorole.data import locata_audio_source as source

    q = _qualifier(); frames = 4
    header = {'complete': True, 'wave_header': {'frames': 3006464, 'sample_rate_hz': 48000, 'channels': 15, 'data_offset': 192}}
    monkeypatch.setattr(q, '_pinned_json', lambda *args: header)
    clock = b'year month day hour minute second\n' + b''.join(f'2017 8 19 15 4 {10+i/48000:.14f}\n'.encode() for i in range(frames))
    required = b'year month day hour minute second valid_flag\n2017 8 19 15 4 9.999 1\n2017 8 19 15 4 10 1\n2017 8 19 15 4 10 1\n'
    bodies = [b'VAD\n0\n1\n0\n1\n', b'VAD\n0\n0\n1\n1\n', required, clock]
    def members():
        result = []
        for name, body in zip(q.R2_NAMES, bodies):
            encoder = zlib.compressobj(wbits=-15); compressed = encoder.compress(body) + encoder.flush()
            result.append({'name': name, 'compressed': compressed, 'compressed_bytes': len(compressed), 'expanded_bytes': len(body), 'crc32': f'{binascii.crc32(body):08x}', 'directory_sha256': q.DIRECTORY_SHA, 'reports': []})
        return result
    items = members(); monkeypatch.setattr(source, 'retained_recording2_metadata', lambda _: items)
    flags = {'selection_labels_accessed': False, 'selection_labels_parsed': False}; result = q.qualify_recording2_metadata('unused', flags, frames=frames)
    assert flags['selection_labels_accessed'] and flags['selection_labels_parsed'] and result['target_counts'] == [1, 2, 1]
    assert result['required_time']['duplicate_adjacent_rows'] == 1 and result['required_time']['valid_before_sample_start'] == 1
    items[3]['crc32'] = '00000000'; flags = {'selection_labels_accessed': False, 'selection_labels_parsed': False}
    original_parse = q.parse_vad; calls = []
    monkeypatch.setattr(q, 'parse_vad', lambda *args: calls.append(args) or original_parse(*args))
    with pytest.raises(ValueError, match='CRC'): q.qualify_recording2_metadata('unused', flags, frames=frames)
    assert flags['selection_labels_accessed'] and not flags['selection_labels_parsed'] and not calls
    item = members()[0]; item['compressed'] += b'x'; item['compressed_bytes'] += 1
    with pytest.raises(ValueError): q._inflate_member(item)
    item = members()[0]; item['compressed'] = item['compressed'][:-1]; item['compressed_bytes'] -= 1
    with pytest.raises(ValueError): q._inflate_member(item)
    bodies[3] = clock.replace(b'10.00004166666667', b'10.00006250000000')
    items[:] = members()
    with pytest.raises(ValueError, match='clock'): q.qualify_recording2_metadata('unused', {}, frames=frames)
    bodies[3] = clock; bodies[0] = b'WRONG\n0\n1\n0\n1\n'; items[:] = members()
    with pytest.raises(ValueError, match='VAD header'): q.qualify_recording2_metadata('unused', {}, frames=frames)
    bodies[0] = b'VAD\n0\n1\n'; items[:] = members()
    with pytest.raises(ValueError, match='sample count'): q.qualify_recording2_metadata('unused', {}, frames=frames)
    items[:] = members(); items[0]['name'] = q.R2_PREFIX + 'VAD_dicit_talker1.txt'
    with pytest.raises(ValueError, match='member set'): q.qualify_recording2_metadata('unused', {}, frames=frames)


def test_recording2_clock_terminal_row_and_malformed_suffix():
    q = _qualifier()
    body = b'year month day hour minute second\n2017 8 19 15 4 10\n2017 8 19 15 4 10.00002083333333'
    values, _, _ = q._clock_values(body)
    assert values.tolist()[1] - values.tolist()[0] == 20833
    with pytest.raises((ValueError, DeprecationWarning)):
        q._clock_values(body + b'junk')


def test_recording2_metadata_cli_exclusive_and_failure(tmp_path, monkeypatch, capsys):
    q = _qualifier()
    assert q.main([]) == 0 and 'dry_run' in capsys.readouterr().out
    with pytest.raises(SystemExit): q.main(['--actual', '--qualify-recording2-metadata'])
    output = tmp_path / 'result.json'
    def fail(_directory, _result): raise ValueError('synthetic integrity failure')
    monkeypatch.setattr(q, 'qualify_recording2_metadata', fail)
    args = ['--qualify-recording2-metadata', '--metadata-dir', str(tmp_path), '--output-json', str(output)]
    assert q.main(args) == 1
    saved = json.loads(output.read_text())
    assert not saved['complete'] and not saved['selection_labels_accessed'] and not saved['selection_labels_parsed'] and 'synthetic integrity failure' in saved['terminal_error']
    before = output.read_bytes(); assert q.main(args) == 1 and output.read_bytes() == before
    output2 = tmp_path / 'success.json'
    def success(_directory, result):
        result['selection_labels_accessed'] = True
        return {'complete': True, 'selected_members': [{'name': 'synthetic'}]}
    monkeypatch.setattr(q, 'qualify_recording2_metadata', success)
    assert q.main(['--qualify-recording2-metadata', '--metadata-dir', str(tmp_path), '--output-json', str(output2)]) == 0
    saved = json.loads(output2.read_text()); assert saved['complete'] and saved['selection_labels_accessed'] and saved['selected_members'] == [{'name': 'synthetic'}]


def test_recording2_labels_bind_all_members_before_parsing(monkeypatch):
    import zlib
    from autorole.data import locata_audio_source as source
    q = _qualifier(); members = []; saved = []
    for name in q.R2_NAMES:
        body = b'VAD\n0\n1\n'; enc = zlib.compressobj(wbits=-15); compressed = enc.compress(body) + enc.flush()
        item = {'name': name, 'compressed': compressed, 'compressed_bytes': len(compressed), 'expanded_bytes': len(body), 'crc32': f'{binascii.crc32(body):08x}', 'directory_sha256': q.DIRECTORY_SHA, 'reports': [{'path': name, 'sha256': 'a'*64}]}
        members.append(item)
        saved.append({k: item[k] for k in ('name', 'compressed_bytes', 'expanded_bytes', 'crc32', 'directory_sha256', 'reports')} | {'compressed_sha256': q._sha(compressed), 'expanded_sha256': q._sha(body)})
    qualification = {'complete': True, 'selection_labels_parsed': True, 'frames': 3006464, 'vad_source_ids': [2, 5], 'recording2_header_sha256': q.R2_HEADER_SHA, 'selected_members': saved}
    monkeypatch.setattr(q, '_pinned_json', lambda *args: qualification)
    monkeypatch.setattr(source, 'retained_recording2_metadata', lambda _: members)
    calls = []
    monkeypatch.setattr(q, 'parse_vad', lambda body, frames: calls.append((body, frames)) or np.array([0, 1], dtype=np.uint8))
    assert len(q.load_recording2_labels('unused')) == 2 and [c[1] for c in calls] == [3006464, 3006464]
    calls.clear(); members[3]['crc32'] = '00000000'
    with pytest.raises(ValueError, match='identity'): q.load_recording2_labels('unused')
    assert not calls
    members[3]['crc32'] = saved[3]['crc32']; members[0]['compressed'] += b'x'
    with pytest.raises(ValueError, match='identity'): q.load_recording2_labels('unused')
    assert not calls


def test_recording2_pcm_cli_reserves_failure_report(tmp_path, monkeypatch):
    q = _qualifier(); out = tmp_path / 'result.json'; npz = tmp_path / 'features.npz'
    def fail(*args, **kwargs): raise ValueError('synthetic verification failure')
    monkeypatch.setattr(q, 'qualify', fail)
    args = ['--qualify-recording2-pcm', '--metadata-dir', str(tmp_path), '--wave', 'missing.wav', '--verification-report', 'missing.json', '--verification-sha256', 'a'*64, '--output-npz', str(npz), '--output-json', str(out)]
    assert q.main(args) == 1 and not npz.exists()
    result = json.loads(out.read_text())
    assert not result['complete'] and result['selection_labels_accessed'] and 'synthetic verification failure' in result['terminal_error']
    with pytest.raises(SystemExit): q.main(['--actual', '--qualify-recording2-pcm'])


def test_iter_blocks_bounded_and_identity(tmp_path, monkeypatch):
    path, report, _, samples = _fixture(tmp_path, monkeypatch)
    with _reader(path, report) as reader:
        blocks = list(reader.iter_blocks(1000))
        assert max(map(len, blocks)) <= 1000
        np.testing.assert_array_equal(np.concatenate(blocks), samples)
        with pytest.raises(ValueError):
            list(reader.iter_blocks(4097))
        with path.open("ab") as out:
            out.write(b"x")
        with pytest.raises(ValueError):
            next(reader.iter_blocks())


def test_iter_blocks_reject_nonfinite(tmp_path, monkeypatch):
    path, report_path, report, samples = _fixture(tmp_path, monkeypatch)
    samples[-1, 1] = np.inf
    raw = bytearray(path.read_bytes())
    raw[locata.DATA_OFFSET:] = samples.tobytes()
    path.write_bytes(raw)
    report["sha256"] = hashlib.sha256(raw).hexdigest()
    report_path.write_text(json.dumps(report))
    with _reader(path, report_path) as reader:
        with pytest.raises(ValueError):
            list(reader.iter_blocks())


def test_vad_and_cached_archive_strictness():
    qualifier = _qualifier()
    np.testing.assert_array_equal(qualifier.parse_vad(b"VAD\n0 1\n1 0\n", 4), [0, 1, 1, 0])
    for bad in (b"BAD\n0 1", b"VAD\n0 1.0", b"VAD\n0 2", b"VAD\n0"):
        with pytest.raises(ValueError):
            qualifier.parse_vad(bad, 2)
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("vad.txt", b"VAD\n0 1\n")
    raw = stream.getvalue()
    attempt = {"start": 0, "end": len(raw) - 1, "bytes": len(raw), "status": 206,
               "body_base64": base64.b64encode(raw).decode(), "body_sha256": hashlib.sha256(raw).hexdigest(),
               "headers": {"Content-Range": f"bytes 0-{len(raw)-1}/{len(raw)}"}}
    directory = {"archive_bytes": len(raw), "attempts": [attempt]}
    with qualifier.cached_archive(directory, []) as archive:
        assert archive.read("vad.txt") == b"VAD\n0 1\n"
    attempt["body_sha256"] = "0" * 64
    with pytest.raises(ValueError):
        qualifier.cached_archive(directory, [])


def test_dry_run_and_qualification(tmp_path, monkeypatch, capsys):
    qualifier = _qualifier()
    monkeypatch.setattr(qualifier, "qualify", lambda *args: pytest.fail("dry run accessed source"))
    assert qualifier.main([]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry_run"


def test_retained_label_replay_checks_member_integrity(tmp_path, monkeypatch):
    qualifier = _qualifier()
    monkeypatch.setattr(locata, "FRAMES", 4)
    bodies = [b"VAD\n0 1 1 0\n", b"VAD\n1 1 0 0\n"]
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, body in zip(qualifier.NAMES, bodies):
            archive.writestr(name, body)
    raw = stream.getvalue()
    attempt = {"start": 0, "end": len(raw) - 1, "bytes": len(raw), "status": 206,
               "body_base64": base64.b64encode(raw).decode(), "body_sha256": hashlib.sha256(raw).hexdigest(),
               "headers": {"Content-Range": f"bytes 0-{len(raw)-1}/{len(raw)}"}}
    directory_raw = json.dumps({"complete": True, "archive_bytes": len(raw), "attempts": [attempt]}).encode()
    directory_path = tmp_path / "directory.json"
    directory_path.write_bytes(directory_raw)
    directory_sha = hashlib.sha256(directory_raw).hexdigest()
    members = [{"name": name, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
                "crc32": f"{binascii.crc32(body) & 0xffffffff:08x}", "crc_verified": True}
               for name, body in zip(qualifier.NAMES, bodies)]
    activity_path = tmp_path / "activity.json"
    def pin_activity():
        raw = json.dumps({"complete": True, "parent_sha256": directory_sha,
                          "members": members, "new_attempts": []}).encode()
        activity_path.write_bytes(raw)
        monkeypatch.setattr(qualifier, "ACTIVITY_SHA", hashlib.sha256(raw).hexdigest())
    monkeypatch.setattr(qualifier, "ACTIVITY", activity_path)
    monkeypatch.setattr(qualifier, "DIRECTORY", directory_path)
    monkeypatch.setattr(qualifier, "DIRECTORY_SHA", directory_sha)
    pin_activity()
    labels = qualifier.load_labels()
    np.testing.assert_array_equal(labels[0], [0, 1, 1, 0])
    members[0]["sha256"] = "0" * 64
    pin_activity()
    with pytest.raises(ValueError, match="member integrity"):
        qualifier.load_labels()


def test_synthetic_qualification(tmp_path, monkeypatch):
    qualifier = _qualifier()
    path, report, _, samples = _fixture(tmp_path, monkeypatch, frames=16000)
    labels = [np.zeros(16000, dtype=np.uint8), np.ones(16000, dtype=np.uint8)]
    monkeypatch.setattr(qualifier, "load_labels", lambda: labels)
    pin = hashlib.sha256(report.read_bytes()).hexdigest()
    arrays, result = qualifier.qualify(path, report, pin)
    assert arrays["features"].shape == (5, 2, 724)
    assert result["endpoint_count"] == 5
    assert result["endpoint_target_counts"] == [0, 5, 0]
    np.testing.assert_allclose(result["channel_rms"], np.sqrt(np.mean(samples ** 2, axis=0)))
    assert result["channel_abs_gt_one_count"] == (np.abs(samples) > 1).sum(axis=0).tolist()


def test_cli_failure_report_and_existing_output_guard(tmp_path, monkeypatch):
    qualifier = _qualifier()
    report = tmp_path / "result.json"
    npz = tmp_path / "features.npz"
    args = ["--actual", "--wave", "missing.wav", "--verification-report", "missing.json",
            "--verification-sha256", "0" * 64, "--output-json", str(report), "--output-npz", str(npz)]
    def fail(*args):
        raise ValueError("synthetic source failure")
    monkeypatch.setattr(qualifier, "qualify", fail)
    assert qualifier.main(args) == 1
    result = json.loads(report.read_text())
    assert result["complete"] is False and "synthetic source failure" in result["terminal_error"]
    assert "provenance" in result and "elapsed_seconds" in result and not npz.exists()
    original = report.read_bytes()
    monkeypatch.setattr(qualifier, "qualify", lambda *args: pytest.fail("existing output opened source"))
    assert qualifier.main(args) == 1
    assert report.read_bytes() == original and not npz.exists()


def test_cli_synthetic_success_binds_npz(tmp_path, monkeypatch):
    qualifier = _qualifier()
    path, verification, _, _ = _fixture(tmp_path, monkeypatch, frames=16000)
    monkeypatch.setattr(qualifier, "load_labels", lambda: [np.zeros(16000, dtype=np.uint8)] * 2)
    report = tmp_path / "result.json"
    npz = tmp_path / "features.npz"
    args = ["--actual", "--wave", str(path), "--verification-report", str(verification),
            "--verification-sha256", hashlib.sha256(verification.read_bytes()).hexdigest(),
            "--output-json", str(report), "--output-npz", str(npz)]
    assert qualifier.main(args) == 0
    result = json.loads(report.read_text())
    assert result["complete"] and result["pcm_samples_decoded"] and result["features_computed"]
    assert not result["model_training"] and not result["eval_data_opened"]
    assert result["npz_artifact"] == {"path": str(npz), "size_bytes": npz.stat().st_size,
                                      "sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}
    with np.load(npz) as arrays:
        assert arrays["features"].shape == (5, 2, 724)
