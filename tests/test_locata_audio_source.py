import hashlib
import base64
import importlib.util
import json
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import zlib
from dataclasses import replace

import pytest

from autorole.data import locata_audio_source as source


def test_partial_response_acceptance_is_strict():
    headers = {'Content-Range': 'bytes 10-19/100', 'Content-Length': '10'}
    assert source.accept_response(206, headers, 28, 0, 10, 19, 100, 3) == 'transport_partial'
    assert source.accept_response(206, headers, 0, 0, 10, 19, 100, 10) == 'complete'
    for status, hdr, rc, tls, length in [(200, headers, 0, 0, 10), (206, {}, 28, 0, 3), (206, dict(headers, **{'Content-Encoding':'gzip'}), 28, 0, 3), (206, headers, 28, 1, 3), (206, headers, 0, 0, 3), (206, headers, 28, 0, 10)]:
        with pytest.raises(ValueError): source.accept_response(status, hdr, rc, tls, 10, 19, 100, length)


def test_stream_verify_and_integrity_failures(tmp_path):
    plain = b'hello world' * 12000
    compressor = zlib.compressobj(wbits=-15)
    compressed = compressor.compress(plain) + compressor.flush()
    path = tmp_path / 'part'; path.write_bytes(compressed)
    out = tmp_path / 'wav.partial'
    result = source.verify_deflate(path, out, len(compressed), len(plain), zlib.crc32(plain))
    assert result['sha256'] == hashlib.sha256(plain).hexdigest() and out.read_bytes() == plain
    assert result['compressed_sha256'] == hashlib.sha256(compressed).hexdigest() and result['compressed_bytes'] == len(compressed) and result['whole_member_crc_verified']
    for compressed_data, rawsize, crc in [(compressed[:-1], len(plain), zlib.crc32(plain)), (compressed+b'extra', len(plain), zlib.crc32(plain)), (compressed, len(plain), 0), (compressed, len(plain)-1, zlib.crc32(plain)), (b'bad', len(plain), 0)]:
        path.write_bytes(compressed_data)
        with pytest.raises(ValueError): source.verify_deflate(path, tmp_path / f'bad{rawsize}{crc}{len(compressed_data)}', len(compressed_data), rawsize, crc)


def test_private_cache_rejects_symlink_and_hardlink(tmp_path):
    target = tmp_path / 'target'; target.write_bytes(b'x')
    link = tmp_path / 'link'; link.symlink_to(target)
    with pytest.raises((OSError, ValueError)): source.open_private(link, create=False)
    hard = tmp_path / 'hard'; hard.hardlink_to(target)
    with pytest.raises(ValueError): source.open_private(hard, create=False)


def test_resume_partial_rejected_response_and_foreign_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(source, 'retained_prefix', lambda: b'abc')
    monkeypatch.setattr(source, 'PREFIX', 3)
    monkeypatch.setattr(source, 'COMPRESSED', 20)
    monkeypatch.setattr(source, 'PAYLOAD', 100)
    monkeypatch.setattr(source, 'ARCHIVE_SIZE', 1000)
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    calls = []
    def request(cmd, **kwargs):
        calls.append(cmd)
        start, end = map(int, cmd[cmd.index('--range')+1].split('-'))
        body = b'xy' if len(calls) == 1 else b'zzzz'
        status = 206 if len(calls) == 1 else 200
        Path(cmd[cmd.index('--output')+1]).write_bytes(body)
        Path(cmd[cmd.index('--dump-header')+1]).write_text(f'HTTP/1.1 {status} response\r\nContent-Range: bytes {start}-{end}/1000\r\nContent-Length: {end-start+1}\r\n\r\n')
        return SimpleNamespace(returncode=28 if len(calls) == 1 else 0, stdout=json.dumps({'ssl_verify_result':0}).encode(), stderr=b'')
    monkeypatch.setattr(source.subprocess, 'run', request)
    first = source.acquire(tmp_path, tmp_path/'r1.json', limit=4)
    assert first['complete'] and first['outcome'] == 'transport_partial' and first['cache_after'] == 5
    assert not first['range_complete'] and not first['cache_payload_complete'] and not first['whole_member_crc_verified'] and not first['pcm_samples_decoded']
    expected = {'expected_cache_bytes':first['cache_after'], 'expected_cache_sha256':first['cache_after_sha256']}
    second = source.acquire(tmp_path, tmp_path/'r2.json', resume=True, limit=4, **expected)
    assert not second['complete'] and (tmp_path/source.RELATIVE/source.PART).read_bytes() == b'abcxy'
    assert Path(second['rejected_body_path']).read_bytes() == b'zzzz'
    assert calls[1][calls[1].index('--range')+1] == '105-108'
    (tmp_path/source.RELATIVE/source.PART).write_bytes(b'abcyz')
    third = source.acquire(tmp_path, tmp_path/'r3.json', resume=True, limit=4, **expected)
    assert not third['complete'] and len(calls) == 2


def test_bounded_inflate_with_highly_compressible_input(tmp_path, monkeypatch):
    plain = b'a' * (20 * 1024 * 1024)
    c = zlib.compressobj(wbits=-15); data = c.compress(plain) + c.flush()
    part = tmp_path/'part'; part.write_bytes(data)
    actual = zlib.decompressobj; observed = []
    class Guard:
        def __init__(self): self.inner = actual(-15)
        def decompress(self, chunk, limit):
            out = self.inner.decompress(chunk, limit); observed.append(len(out)); return out
        def __getattr__(self, name): return getattr(self.inner, name)
    monkeypatch.setattr(source.zlib, 'decompressobj', lambda *_: Guard())
    monkeypatch.setattr(source, 'BUFFER', 4096)
    result = source.verify_deflate(part, tmp_path/'out', len(data), len(plain), zlib.crc32(plain))
    assert len(observed) > 1 and max(observed) <= 4096 and result['expanded_bytes'] == len(plain)


def test_headers_lock_and_foreign_final(tmp_path, monkeypatch):
    headers = b'HTTP/1.1 200 Connection established\r\nContent-Range: stale\r\n\r\nHTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 206 Partial Content\r\nContent-Range: bytes 1-2/3\r\nContent-Length: 2\r\n\r\n'
    assert source._headers(headers) == (206, {'Content-Range':'bytes 1-2/3', 'Content-Length':'2'})
    with pytest.raises(ValueError): source._headers(headers + b'Content-Length: 2\r\n')
    path = tmp_path/'locked'; path.write_bytes(b'x'); fd = source.open_private(path, create=False)
    try:
        with pytest.raises(BlockingIOError): source.open_private(path, create=False)
    finally:
        import os
        os.close(fd)
    directory = tmp_path/source.RELATIVE; directory.mkdir(parents=True)
    final = directory/source.WAVE; final.write_bytes(b'owned by someone else')
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    monkeypatch.setattr(source, 'retained_prefix', lambda: b'abc')
    result = source.verify_cache(tmp_path, tmp_path/'verify.json')
    assert not result['complete'] and final.read_bytes() == b'owned by someone else'


def test_explicit_nonexistent_root_is_rejected(tmp_path):
    with pytest.raises(ValueError): source.cache_root(tmp_path/'missing')


def _r2_local(**changes):
    fields = dict(signature=0x04034b50, version=20, flags=0, method=8, clock=0, date=0,
                  crc=source.R2_CRC, compressed=source.R2_COMPRESSED, expanded=source.R2_EXPANDED,
                  name=len(source.R2_NAME), extra=4)
    fields.update(changes)
    return struct.pack('<IHHHHHIIIHH', *fields.values())


def _r2_wave():
    data = b'\0' * 12000
    fmt = b'fmt ' + struct.pack('<IHHIIHH', 16, 3, 15, 48000, 5760000, 120, 64)
    junk = b'JUNK' + struct.pack('<I', 3) + b'abc\0'
    payload = b'WAVE' + fmt + junk + b'data' + struct.pack('<I', len(data)) + data
    return b'RIFF' + struct.pack('<I', len(payload)) + payload


def test_r2_local_header_strictness():
    result = source.inspect_local_header(_r2_local())
    assert result['payload_offset'] == source.R2_OFFSET + 30 + len(source.R2_NAME) + 4
    for changes in ({'crc': 0}, {'compressed': 1}, {'expanded': 1}, {'flags': 8}, {'method': 0}, {'name': 2}):
        with pytest.raises(ValueError): source.inspect_local_header(_r2_local(**changes))


def test_r2_wave_header_never_inflates_pcm(monkeypatch):
    wave = _r2_wave()
    monkeypatch.setattr(source, 'R2_EXPANDED', len(wave))
    c = zlib.compressobj(wbits=-15); compressed = c.compress(wave) + c.flush()
    real = zlib.decompressobj; observed = []
    class Guard:
        def __init__(self): self.inner = real(-15)
        def decompress(self, chunk, maximum):
            out = self.inner.decompress(chunk, maximum); observed.append(len(out)); return out
        def __getattr__(self, name): return getattr(self.inner, name)
    monkeypatch.setattr(source.zlib, 'decompressobj', lambda *_: Guard())
    result = source.inspect_wave_prefix(compressed)
    assert result['data_offset'] == 56 and result['data_bytes'] == 12000 and result['frames'] == 100
    assert sum(observed) == result['data_offset']
    with pytest.raises(ValueError): source.inspect_wave_prefix(compressed[:2])


def test_r2_probe_two_stages_and_wrong_name(tmp_path, monkeypatch):
    wave = _r2_wave(); monkeypatch.setattr(source, 'R2_EXPANDED', len(wave))
    directory = tmp_path/'directory'; directory.write_bytes(b'directory')
    monkeypatch.setattr(source, 'R2_DIRECTORY', directory)
    monkeypatch.setattr(source, 'R2_DIRECTORY_SHA', hashlib.sha256(b'directory').hexdigest())
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    c = zlib.compressobj(wbits=-15); compressed = c.compress(wave) + c.flush()
    local = _r2_local()
    suffix = source.R2_NAME + b'extr' + compressed
    suffix += bytes(65536-len(suffix))
    calls = []
    def request(cmd, **kwargs):
        calls.append(cmd)
        start, end = map(int, cmd[cmd.index('--range')+1].split('-'))
        body = local if len(calls) == 1 else suffix
        Path(cmd[cmd.index('--output')+1]).write_bytes(body)
        Path(cmd[cmd.index('--dump-header')+1]).write_text(f'HTTP/1.1 206 OK\r\nContent-Range: bytes {start}-{end}/{source.ARCHIVE_SIZE}\r\nContent-Length: {end-start+1}\r\n\r\n')
        return SimpleNamespace(returncode=0, stdout=json.dumps({'ssl_verify_result':0}).encode(), stderr=b'')
    monkeypatch.setattr(source.subprocess, 'run', request)
    first_path = tmp_path/'first.json'
    first = source.probe_recording2_header(first_path)
    assert first['complete'] and first['body_bytes'] == 30 and len(calls) == 1
    pin = hashlib.sha256(first_path.read_bytes()).hexdigest()
    second = source.probe_recording2_header(tmp_path/'second.json', prior_report=first_path, prior_sha256=pin)
    assert second['complete'] and second['wave_header']['frames'] == 100 and len(calls) == 2
    assert not second['pcm_samples_decoded'] and not second['whole_member_crc_verified']
    assert calls[1][calls[1].index('--range')+1] == f'{source.R2_OFFSET+30}-{source.R2_OFFSET+65565}'
    suffix = b'X' + suffix[1:]
    third = source.probe_recording2_header(tmp_path/'third.json', prior_report=first_path, prior_sha256=pin)
    assert not third['complete'] and 'filename' in third['terminal_error']
    assert Path(third['rejected_body_path']).read_bytes() == suffix
    source.probe_recording2_header(tmp_path/'wrongpin.json', prior_report=first_path, prior_sha256='0'*64)
    assert len(calls) == 3
    with pytest.raises(FileExistsError): source.probe_recording2_header(first_path)
    assert len(calls) == 3


@pytest.mark.parametrize('status,rc,tls,size', [(200,0,0,30), (206,28,0,5), (206,0,1,30)])
def test_r2_probe_rejects_http_partial_and_tls(tmp_path, monkeypatch, status, rc, tls, size):
    directory = tmp_path/'directory'; directory.write_bytes(b'directory')
    monkeypatch.setattr(source, 'R2_DIRECTORY', directory)
    monkeypatch.setattr(source, 'R2_DIRECTORY_SHA', hashlib.sha256(b'directory').hexdigest())
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    def request(cmd, **kwargs):
        start, end = map(int, cmd[cmd.index('--range')+1].split('-'))
        Path(cmd[cmd.index('--output')+1]).write_bytes(_r2_local()[:size])
        Path(cmd[cmd.index('--dump-header')+1]).write_text(f'HTTP/1.1 {status} response\r\nContent-Range: bytes {start}-{end}/{source.ARCHIVE_SIZE}\r\nContent-Length: {end-start+1}\r\n\r\n')
        return SimpleNamespace(returncode=rc, stdout=json.dumps({'ssl_verify_result':tls}).encode(), stderr=b'')
    monkeypatch.setattr(source.subprocess, 'run', request)
    result = source.probe_recording2_header(tmp_path/'result.json')
    assert not result['complete'] and result['body_bytes'] == size


def test_cli_default_is_source_free(tmp_path, monkeypatch, capsys):
    path = Path(__file__).resolve().parents[1] / 'scripts/data/fetch_locata_audio.py'
    spec = importlib.util.spec_from_file_location('locata_fetch_test', path)
    cli = importlib.util.module_from_spec(spec); spec.loader.exec_module(cli)
    monkeypatch.setattr(sys, 'argv', [str(path)])
    monkeypatch.setattr(source, 'cache_root', lambda value=None: tmp_path)
    monkeypatch.setattr(source, 'probe_recording2_header', lambda *a, **k: pytest.fail('dry run requested source'))
    monkeypatch.setattr(source, 'acquire', lambda *a, **k: pytest.fail('dry run requested source'))
    assert cli.main() == 0
    assert json.loads(capsys.readouterr().out)['mode'] == 'dry_run'
    monkeypatch.setattr(sys, 'argv', [str(path), '--recording2'])
    monkeypatch.setattr(source, 'retained_recording2_prefix', lambda *a: pytest.fail('dry run opened header'))
    assert cli.main() == 0
    assert 'recording2/dicit' in json.loads(capsys.readouterr().out)['cache_directory']


def _metadata_fixture(tmp_path, monkeypatch):
    directory = tmp_path/'directory'; directory.write_bytes(b'directory')
    monkeypatch.setattr(source, 'R2_DIRECTORY', directory)
    monkeypatch.setattr(source, 'R2_DIRECTORY_SHA', hashlib.sha256(b'directory').hexdigest())
    monkeypatch.setattr(source, 'MAX_GET', 16)
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    members = tuple((f'm{i}', 1000+i*100, 20, 60, 0x12340000+i) for i in range(4))
    monkeypatch.setattr(source, 'R2_METADATA', members)
    blocks = {}
    for name, offset, compressed, expanded, crc in members:
        header = struct.pack('<IHHHHHIIIHH', 0x04034b50, 20, 0, 8, 0, 0, crc, compressed, expanded, len(name), 2)
        blocks[offset] = header + name.encode() + b'xx' + bytes([crc & 255])*compressed
    reports = tmp_path/'reports'; reports.mkdir()
    calls = []
    def request(cmd, **kwargs):
        start, end = map(int, cmd[cmd.index('--range')+1].split('-'))
        calls.append((start,end))
        offset = next(k for k, v in blocks.items() if k <= start and end < k + len(v))
        body = blocks[offset][start-offset:end-offset+1]
        Path(cmd[cmd.index('--output')+1]).write_bytes(body)
        Path(cmd[cmd.index('--dump-header')+1]).write_text(f'HTTP/1.1 206 OK\r\nContent-Range: bytes {start}-{end}/{source.ARCHIVE_SIZE}\r\nContent-Length: {len(body)}\r\n\r\n')
        return SimpleNamespace(returncode=0, stdout=json.dumps({'ssl_verify_result':0}).encode(), stderr=b'')
    monkeypatch.setattr(source.subprocess, 'run', request)
    monkeypatch.setattr(source.zlib, 'decompressobj', lambda *args: pytest.fail('metadata was decompressed'))
    return reports, blocks, calls


def test_metadata_replay_multirange_without_duplicates_or_decompression(tmp_path, monkeypatch):
    reports, _, calls = _metadata_fixture(tmp_path, monkeypatch)
    for i in range(12):
        result = source.collect_recording2_metadata(reports/f'request_{i:03d}.json')
        assert result['complete']
        assert result['all_selected_metadata_received'] == (i == 11)
    assert len(calls) == len(set(calls)) == 12
    for i in range(4):
        offset = source.R2_METADATA[i][1]
        assert calls[3*i:3*i+3] == [(offset,offset+29), (offset+30,offset+45), (offset+46,offset+53)]
    members = source.retained_recording2_metadata(reports)
    assert [row['name'] for row in members] == [row[0] for row in source.R2_METADATA]
    assert [len(row['compressed']) for row in members] == [20]*4
    result = source.collect_recording2_metadata(reports/'request_012.json')
    assert not result['complete'] and 'already collected' in result['terminal_error'] and len(calls) == 12


@pytest.mark.parametrize('fault', ['tamper', 'hole', 'foreign', 'wrong_header', 'wrong_name'])
def test_metadata_replay_rejects_invalid_state_without_new_request(tmp_path, monkeypatch, fault):
    reports, blocks, calls = _metadata_fixture(tmp_path, monkeypatch)
    if fault == 'wrong_header':
        offset = source.R2_METADATA[0][1]; blocks[offset] = b'X' + blocks[offset][1:]
        result = source.collect_recording2_metadata(reports/'request_000.json')
        assert not result['complete'] and len(calls) == 1
        return
    first = source.collect_recording2_metadata(reports/'request_000.json')
    assert first['complete']
    if fault == 'tamper':
        path = reports/'request_000.json'; row = json.loads(path.read_text()); row['body_sha256'] = '0'*64; path.write_text(json.dumps(row))
    elif fault == 'hole':
        (reports/'request_000.json').rename(reports/'request_001.json')
    elif fault == 'foreign':
        (reports/'unrelated').write_text('keep')
    else:
        offset = source.R2_METADATA[0][1]; block = blocks[offset]; blocks[offset] = block[:30] + b'X' + block[31:]
    result = source.collect_recording2_metadata(reports/'request_001.json' if fault != 'hole' else reports/'request_002.json')
    assert not result['complete']
    assert len(calls) == (2 if fault == 'wrong_name' else 1)
    with pytest.raises(ValueError): source.retained_recording2_metadata(reports)


@pytest.mark.parametrize('status,rc,tls,size', [(200,0,0,30), (206,28,0,5), (206,0,1,30)])
def test_metadata_rejects_unaccepted_response_and_stops(tmp_path, monkeypatch, status, rc, tls, size):
    reports, _, calls = _metadata_fixture(tmp_path, monkeypatch)
    def request(cmd, **kwargs):
        calls.append(cmd)
        start, end = map(int, cmd[cmd.index('--range')+1].split('-'))
        Path(cmd[cmd.index('--output')+1]).write_bytes(b'x'*size)
        Path(cmd[cmd.index('--dump-header')+1]).write_text(f'HTTP/1.1 {status} response\r\nContent-Range: bytes {start}-{end}/{source.ARCHIVE_SIZE}\r\nContent-Length: {end-start+1}\r\n\r\n')
        return SimpleNamespace(returncode=rc, stdout=json.dumps({'ssl_verify_result':tls}).encode(), stderr=b'')
    monkeypatch.setattr(source.subprocess, 'run', request)
    failed = source.collect_recording2_metadata(reports/'request_000.json')
    assert not failed['complete'] and failed['body_bytes'] == size
    again = source.collect_recording2_metadata(reports/'request_001.json')
    assert not again['complete'] and len(calls) == 1
    with pytest.raises(FileExistsError): source.collect_recording2_metadata(reports/'request_000.json')


def test_recording2_stream_resume_verify_and_foreign_file(tmp_path, monkeypatch):
    plain = b'synthetic wave' * 1000
    compressor = zlib.compressobj(wbits=-15); compressed = compressor.compress(plain) + compressor.flush()
    member = source.WaveMember(2, 1000, len(compressed), len(plain), zlib.crc32(plain), 3,
                               Path('locata/dev/task4/recording2/dicit'), 'synthetic')
    monkeypatch.setattr(source, 'recording2_member', lambda: member)
    monkeypatch.setattr(source, 'retained_recording2_prefix', lambda selected: compressed[:3] if selected == member else pytest.fail('wrong member'))
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    calls = []
    def request(cmd, **kwargs):
        start, end = map(int, cmd[cmd.index('--range')+1].split('-'))
        calls.append((start, end))
        body = compressed[start-member.payload:end-member.payload+1]
        Path(cmd[cmd.index('--output')+1]).write_bytes(body)
        Path(cmd[cmd.index('--dump-header')+1]).write_text(f'HTTP/1.1 206 OK\r\nContent-Range: bytes {start}-{end}/{source.ARCHIVE_SIZE}\r\nContent-Length: {len(body)}\r\n\r\n')
        return SimpleNamespace(returncode=0, stdout=json.dumps({'ssl_verify_result':0}).encode(), stderr=b'')
    monkeypatch.setattr(source.subprocess, 'run', request)
    first = source.acquire(tmp_path, tmp_path/'first.json', limit=4, member=member)
    assert first['complete'] and calls[0] == (1003, 1006)
    bad = source.acquire(tmp_path, tmp_path/'bad.json', resume=True, limit=4, member=member,
                         expected_cache_bytes=first['cache_after'], expected_cache_sha256='0'*64)
    assert not bad['complete'] and len(calls) == 1
    current = first
    while not current['cache_payload_complete']:
        current = source.acquire(tmp_path, tmp_path/f'part{len(calls)}.json', resume=True, limit=4, member=member,
                                 expected_cache_bytes=current['cache_after'], expected_cache_sha256=current['cache_after_sha256'])
        assert current['complete']
    directory = tmp_path/member.relative
    result = source.verify_cache(tmp_path, tmp_path/'verify.json', member=member)
    assert result['complete'] and result['whole_member_crc_verified']
    identity = {'source_recording': 'dev/task4/recording2/dicit',
                'member': 'dev/task4/recording2/dicit/audio_array_dicit.wav',
                'prefix_artifact_sha256': 'synthetic', 'declared_payload_offset': 1000,
                'declared_compressed_bytes': len(compressed), 'declared_expanded_bytes': len(plain),
                'declared_crc32': f'{zlib.crc32(plain):08x}', 'declared_prefix_bytes': 3}
    assert all(first[key] == value and result[key] == value for key, value in identity.items())
    assert (directory/source.WAVE).read_bytes() == plain
    again = source.verify_cache(tmp_path, tmp_path/'again.json', member=member)
    assert not again['complete'] and (directory/source.WAVE).read_bytes() == plain
    assert not (tmp_path/source.RELATIVE/source.WAVE).exists()


def test_invalid_explicit_member_rejected_before_io(tmp_path, monkeypatch):
    original = source.recording1_member()
    invalid = [replace(original, relative=Path('../escape')),
               replace(original, relative=Path('/absolute')),
               replace(original, payload=original.payload + 1),
               replace(original, recording=99)]
    monkeypatch.setattr(source, 'retained_prefix', lambda: pytest.fail('unexpected prefix access'))
    monkeypatch.setattr(source.subprocess, 'run', lambda *a, **k: pytest.fail('unexpected network'))
    for member in invalid:
        for action in (source.acquire, source.verify_cache):
            with pytest.raises(ValueError, match='unrecognized wave member'):
                action(tmp_path, tmp_path/'report.json', member=member)
    assert list(tmp_path.iterdir()) == []


def test_recording2_prefix_pinned_schema_and_identity(tmp_path, monkeypatch):
    directory = tmp_path/'directory'; directory.write_bytes(b'directory')
    monkeypatch.setattr(source, 'R2_DIRECTORY', directory)
    monkeypatch.setattr(source, 'R2_DIRECTORY_SHA', hashlib.sha256(b'directory').hexdigest())
    local = _r2_local(extra=28)
    base = {'complete': True, 'member': source.R2_NAME.decode(), 'directory_sha256': source.R2_DIRECTORY_SHA,
            'local_header_offset': source.R2_OFFSET, 'compressed_bytes': source.R2_COMPRESSED,
            'expanded_bytes': source.R2_EXPANDED, 'declared_crc32': f'{source.R2_CRC:08x}',
            'status': 206, 'returncode': 0, 'metrics': {'ssl_verify_result': 0}}
    def row(probe, start, body):
        end = start + len(body) - 1
        return {**base, 'probe': probe, 'start': start, 'end': end, 'body_bytes': len(body),
                'body_base64': base64.b64encode(body).decode(), 'body_sha256': hashlib.sha256(body).hexdigest(),
                'headers': {'Content-Range': f'bytes {start}-{end}/{source.ARCHIVE_SIZE}', 'Content-Length': str(len(body))}}
    first_path = tmp_path/'first.json'; first = row('recording2_local_header', source.R2_OFFSET, local)
    first_path.write_text(json.dumps(first)); first_sha = hashlib.sha256(first_path.read_bytes()).hexdigest()
    monkeypatch.setattr(source, 'R2_LOCAL_HEADER', first_path); monkeypatch.setattr(source, 'R2_LOCAL_HEADER_SHA', first_sha)
    expected = {'data_offset': 192, 'data_bytes': 360775680, 'frames': 3006464, 'channels': 15,
                'sample_rate_hz': 48000, 'format': 3, 'bits_per_sample': 64,
                'block_align': 120, 'byte_rate': 5760000, 'decoded_header_bytes': 192}
    monkeypatch.setattr(source, 'inspect_wave_prefix', lambda compressed: expected)
    body = source.R2_NAME + bytes(28) + b'x'*65460
    second = row('recording2_wave_header', source.R2_OFFSET+30, body)
    second.update(prior_header_sha256=first_sha, local_header=source.inspect_local_header(local), wave_header=expected)
    second_path = tmp_path/'second.json'; second_path.write_text(json.dumps(second))
    monkeypatch.setattr(source, 'R2_WAVE_HEADER', second_path)
    monkeypatch.setattr(source, 'R2_WAVE_HEADER_SHA', hashlib.sha256(second_path.read_bytes()).hexdigest())
    member = source.recording2_member()
    assert source.retained_recording2_prefix(member) == b'x'*65460
    with pytest.raises(ValueError): source.retained_recording2_prefix(source.recording1_member())
    second['member'] = 'recording1'; second_path.write_text(json.dumps(second))
    with pytest.raises(ValueError, match='SHA'): source.retained_recording2_prefix(member)
    monkeypatch.setattr(source, 'R2_WAVE_HEADER_SHA', hashlib.sha256(second_path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='report mismatch'): source.retained_recording2_prefix(source.recording2_member())


def test_recording2_crc_failure_and_symlink_cache(tmp_path, monkeypatch):
    plain = b'fixture' * 100
    compressor = zlib.compressobj(wbits=-15); compressed = compressor.compress(plain) + compressor.flush()
    member = source.WaveMember(2, 1000, len(compressed), len(plain), 0, 3, Path('locata/dev/task4/recording2/dicit'), 'synthetic')
    monkeypatch.setattr(source, 'recording2_member', lambda: member)
    monkeypatch.setattr(source, 'retained_recording2_prefix', lambda selected: compressed[:3])
    monkeypatch.setattr(source, '_resources', lambda *args: {})
    monkeypatch.setattr(source, '_provenance', lambda: {})
    directory = tmp_path/member.relative; directory.mkdir(parents=True)
    part = directory/source.PART; part.write_bytes(compressed)
    result = source.verify_cache(tmp_path, tmp_path/'crc.json', member=member)
    assert not result['complete'] and not (directory/source.WAVE).exists()
    assert (directory/(source.WAVE+'.verify.part')).exists()
    part.unlink()
    foreign = tmp_path/'foreign'; foreign.write_bytes(compressed)
    part.symlink_to(foreign)
    result = source.acquire(tmp_path, tmp_path/'link.json', resume=True, member=member,
                            expected_cache_bytes=len(compressed), expected_cache_sha256=hashlib.sha256(compressed).hexdigest())
    assert not result['complete'] and foreign.read_bytes() == compressed
