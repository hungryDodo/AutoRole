import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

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
