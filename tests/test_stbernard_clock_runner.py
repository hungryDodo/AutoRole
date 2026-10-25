"""Source-free retrieval, resumption and privacy regressions."""
import json
from pathlib import Path
import random
import struct
import subprocess
import sys
import zlib

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'data'))
import check_stbernard_clock as runner


class Response:
    status = 206
    def __init__(self, body, start, end):
        self.body = body
        self.headers = {'Content-Length': str(len(body)), 'Content-Range': f'bytes {start}-{end}/{runner.archive.ARCHIVE_BYTES}'}
    def getcode(self): return self.status
    def read(self, n=-1): return self.body[:n] if n >= 0 else self.body
    def __enter__(self): return self
    def __exit__(self, *_): return False


@pytest.fixture
def source(tmp_path, monkeypatch):
    subprocess.run(['git', 'init', '-q', str(tmp_path)], check=True)
    (tmp_path / '.gitignore').write_text('outputs/\n')
    monkeypatch.setattr(runner, 'ROOT', tmp_path)
    monkeypatch.setattr(runner.deployment, 'ROOT', tmp_path)
    monkeypatch.setattr(runner, 'FRAG', 128)
    monkeypatch.setattr(runner, 'PREFIX', 128)
    monkeypatch.setattr(runner.archive, 'establish_resources', lambda: None)
    monkeypatch.setattr(runner.archive, 'resource_gate', lambda: {})
    rng = random.Random(81)
    weather = bytes([255]) + bytes(rng.choice(b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ') for _ in range(1100))
    raw = b'2 2007 9 1 0 0 0 1188604800 ' + weather + b' a b c d e f g h\n'
    decoder = zlib.compressobj(wbits=-15)
    packed = decoder.compress(raw) + decoder.flush()
    name = b'stbernard-meteo-2.txt'
    e = dict(name=name.decode(), flags=0, method=8, crc32=zlib.crc32(raw) & 0xffffffff,
             compressed_size=len(packed), uncompressed_size=len(raw), local_offset=0)
    header = struct.pack('<4s5H3L2H', b'PK\x03\x04', 20, 0, 8, 0, 0, e['crc32'], len(packed), len(raw), len(name), 0) + name
    base = 100
    blob = header + packed
    monkeypatch.setattr(runner, 'entry', lambda *_: (e, base, base + len(blob)))
    cfg = dict(schema='clock-test', cache_root='outputs/cache')
    prov = dict(commit='head', config_sha256='config', module_sha256={'code': 'hash'}, git_status=[])
    calls = []
    def opener(request, timeout):
        start, end = map(int, request.get_header('Range').split('=')[1].split('-'))
        assert base <= start <= end < base + len(blob)
        calls.append((start, end))
        return Response(blob[start-base:end-base+1], start, end)
    folder = tmp_path / cfg['cache_root'] / 'station_2'
    def fetch(index, suffix=''):
        return runner.batch(cfg, dict(prov, git_status=['changed status']), folder / f'batch_{index}{suffix}', 2, index, opener)
    return cfg, prov, folder, fetch, calls, raw, e, header


def complete(source):
    cfg, prov, folder, fetch, calls, raw, e, header = source
    result = fetch(0)
    assert result['complete'], result.get('terminal_error')
    for index in range(1, result['expected_batch_count']):
        following = fetch(index)
        assert following['complete'], following.get('terminal_error')
    return result['expected_batch_count']


def test_actual_batch_fetch_resume_and_crc_precede_eight_column_parse(source):
    cfg, prov, folder, fetch, calls, raw, e, header = source
    count = complete(source)
    assert count >= 4 and all(len(json.loads((folder / f'batch_{i}/result.json').read_text())['requests']) <= 2 for i in range(count))
    result = runner.finalize(cfg, prov, folder / 'finalize', 2)
    assert result['complete'] and result['all_metadata_rows_valid'] and result['station_members_decompressed']
    assert result['parsed_columns_1based'] == list(range(1, 9)) and not result['sequence_number_present']
    assert (folder / 'finalize/station.raw.bin').read_bytes() == raw
    assert len(result['dependencies']) > count
    with pytest.raises(ValueError): runner.finalize(cfg, prov, folder / 'finalize', 2)


def test_tampered_prefix_or_missing_prior_prevents_any_continuation_request(source):
    cfg, prov, folder, fetch, calls, raw, e, header = source
    assert fetch(0)['complete']
    prefix = folder / 'batch_0/01_local_prefix.bin'
    changed = bytearray(prefix.read_bytes()); changed[26] ^= 1; prefix.write_bytes(changed)
    calls.clear()
    failure = fetch(1)
    assert not failure['complete'] and not calls and (folder / 'batch_1/result.json').exists()
    failure = runner.batch(cfg, prov, folder / 'batch_2', 2, 2, lambda *_: pytest.fail('unexpected network'))
    assert not failure['complete']


def test_consistent_retained_hash_change_still_fails_crc_before_parser(source, monkeypatch):
    cfg, prov, folder, fetch, calls, raw, e, header = source
    count = complete(source)
    directory = folder / f'batch_{count-1}'
    path = directory / 'result.json'
    report = json.loads(path.read_text())
    request = report['requests'][-1]
    stem = directory / f"{len(report['requests']):02d}_{request['label']}"
    data = Path(str(stem) + '.bin')
    damaged = bytearray(data.read_bytes()); damaged[len(damaged) // 2] ^= 64; data.write_bytes(damaged)
    request['sha256'] = runner.sha(damaged)
    Path(str(stem) + '.http.json').write_text(json.dumps({k: v for k, v in request.items() if k != 'label'}))
    path.write_text(json.dumps(report))
    monkeypatch.setattr(runner, 'audit_clock_bytes', lambda *_args, **_kw: pytest.fail('parser ran before CRC'))
    result = runner.finalize(cfg, prov, folder / 'finalize', 2)
    assert not result['complete'] and not (folder / 'finalize/station.raw.bin').exists()


def test_premature_finalize_parent_fence_and_late_completion(source, monkeypatch):
    cfg, prov, folder, fetch, calls, raw, e, header = source
    assert fetch(0)['complete']
    result = runner.finalize(cfg, prov, folder / 'finalize', 2)
    assert not result['complete'] and 'prior' in result['terminal_error']
    prefix = (folder / 'batch_0/01_local_prefix.bin').read_bytes()
    with pytest.raises(ValueError, match='parent fence'):
        runner.plan(e, 100, 100 + len(header), prefix)
    late = folder / 'late'; late.mkdir()
    monkeypatch.setattr(runner.time, 'monotonic', lambda: 26)
    assert not runner.finish(late, dict(complete=True), 0)['complete']


def test_native_largest_member_needs_four_batches():
    e = dict(name='stbernard-meteo-3.txt', flags=0, method=8, crc32=0,
             compressed_size=716756, uncompressed_size=2802759, local_offset=0)
    name = e['name'].encode()
    header = struct.pack('<4s5H3L2H', b'PK\x03\x04', 20, 0, 8, 0, 0, 0, e['compressed_size'], e['uncompressed_size'], len(name), 0) + name
    prefix = header + bytes(runner.PREFIX - len(header))
    groups, payload, end, _ = runner.plan(e, 100, 100 + len(header) + e['compressed_size'], prefix)
    assert len(groups) == 4 and end - payload == 716756 and all(len(group) <= 2 for group in groups)


def test_declared_raw_cap_is_checked_before_retrieval(monkeypatch):
    e = dict(name='stbernard-meteo-2.txt', flags=0, method=8, compressed_size=500000,
             uncompressed_size=runner.RAW_CAP + 1, local_offset=0, crc32=0)
    monkeypatch.setattr(runner.deployment, 'cached_definition_catalog', lambda _: ([e], 100, {'offset': 600000}, {}))
    with pytest.raises(ValueError, match='declared size cap'):
        runner.entry({}, 2)


def test_actual_raw_cap_is_checked_before_retention_or_parser(source, monkeypatch):
    cfg, prov, folder, fetch, calls, raw, e, header = source
    complete(source)
    monkeypatch.setattr(runner, 'RAW_CAP', len(raw) - 1)
    monkeypatch.setattr(runner, 'audit_clock_bytes', lambda *_args, **_kw: pytest.fail('over-cap parser'))
    result = runner.finalize(cfg, prov, folder / 'finalize', 2)
    assert not result['complete'] and not (folder / 'finalize/station.raw.bin').exists()
