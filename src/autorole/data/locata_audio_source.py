"""Bounded, resumable acquisition of one frozen LOCATA ZIP member."""
from __future__ import annotations

import base64
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import stat
import struct
import subprocess
import tempfile
import time
import zlib
from dataclasses import dataclass

from autorole.data.paths import resolve_data_root

ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / 'outputs/p1r_spatial/locata_wav_header_v1/chunk_1.json'
HEADER_SHA = '0ad81a6170745afe7dcc40bcf2ccdf971374315e2cb5e46df198bfc6dae8e546'
URL = 'https://zenodo.org/api/records/3630471/files/dev.zip/content'
ARCHIVE_SIZE = 6207354195
PAYLOAD = 3229292665
COMPRESSED = 328132476
EXPANDED = 344054472
CRC = 0x613d42c5
PREFIX = 65460
MAX_GET = 2*1024*1024
BUFFER = 65536
RELATIVE = Path('locata/dev/task4/recording1/dicit')
PART = 'audio_array_dicit.wav.deflate.part'
WAVE = 'audio_array_dicit.wav'


@dataclass(frozen=True)
class WaveMember:
    recording: int
    payload: int
    compressed: int
    expanded: int
    crc: int
    prefix: int
    relative: Path
    header_sha: str


def recording1_member():
    return WaveMember(1, PAYLOAD, COMPRESSED, EXPANDED, CRC, PREFIX, RELATIVE, HEADER_SHA)


def recording2_member():
    return WaveMember(2, 3912648383, 344312956, 360775872, 0x4e30412c, 65460,
                      Path('locata/dev/task4/recording2/dicit'), R2_WAVE_HEADER_SHA)


def _selected_member(member):
    if member is None:
        return recording1_member()
    if not isinstance(member, WaveMember) or member not in (recording1_member(), recording2_member()):
        raise ValueError('unrecognized wave member specification')
    return member


def _member_identity(member):
    name = str(member.relative.relative_to('locata'))
    return {'source_recording': name, 'member': name + '/' + WAVE,
            'prefix_artifact_sha256': member.header_sha, 'declared_payload_offset': member.payload,
            'declared_compressed_bytes': member.compressed, 'declared_expanded_bytes': member.expanded,
            'declared_crc32': f'{member.crc:08x}', 'declared_prefix_bytes': member.prefix}


def _sha(raw): return hashlib.sha256(raw).hexdigest()


def _provenance():
    return {'head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'status_porcelain':subprocess.check_output(['git','status','--porcelain=v1','--untracked-files=all'],cwd=ROOT,text=True),
            'instrument_sha256':_sha(Path(__file__).read_bytes())}


def _retain_rejected(report, bodypath):
    rejected = report.with_name(report.name+'.rejected.bin')
    digest = hashlib.sha256()
    fd = os.open(rejected, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,'O_NOFOLLOW',0), 0o600)
    with os.fdopen(fd,'wb') as out, bodypath.open('rb') as source:
        while chunk := source.read(BUFFER): out.write(chunk); digest.update(chunk)
        out.flush(); os.fsync(out.fileno())
    return str(rejected), digest.hexdigest()


def retained_prefix():
    raw = HEADER.read_bytes()
    if _sha(raw) != HEADER_SHA: raise ValueError('retained header artifact SHA mismatch')
    row = json.loads(raw); body = base64.b64decode(row['body_base64'], validate=True)
    if not row['complete'] or row['status'] != 206 or row['body_bytes'] != 65536 or len(body) != 65536 or _sha(body) != row['body_sha256']:
        raise ValueError('retained prefix identity mismatch')
    if row['headers'].get('Content-Range') != f'bytes 3229292589-3229358124/{ARCHIVE_SIZE}': raise ValueError('retained range mismatch')
    return body[76:]


def open_private(path, *, create):
    flags = os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_CLOEXEC', 0)
    if create: flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or st.st_uid != os.getuid(): raise ValueError('cache is not a private regular file')
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fd
    except BaseException:
        os.close(fd); raise


def _directory(root, member=None):
    member = recording1_member() if member is None else member
    root = Path(root)
    if not root.is_dir() or root.is_symlink() or root.resolve() != root.absolute(): raise ValueError('unsafe dataset root')
    current = root
    for name in member.relative.parts:
        current = current / name
        try: current.mkdir(mode=0o700)
        except FileExistsError: pass
        if current.is_symlink() or not current.is_dir() or current.resolve() != current.absolute(): raise ValueError('unsafe cache directory')
    return current


def accept_response(status, headers, rc, tls, start, end, total, length):
    if status != 206 or headers.get('Content-Range') != f'bytes {start}-{end}/{total}': raise ValueError('invalid response status or range')
    if headers.get('Content-Length') != str(end-start+1) or headers.get('Content-Encoding', 'identity').lower() != 'identity': raise ValueError('invalid response length or encoding')
    if tls != 0: raise ValueError('TLS verification failed or unavailable')
    if rc == 0 and length == end-start+1: return 'complete'
    if rc == 28 and 0 < length < end-start+1: return 'transport_partial'
    raise ValueError('response is not a full range or timeout partial')


def _headers(raw):
    status = None; fields = {}
    for line in raw.decode('iso-8859-1').splitlines():
        if line.startswith('HTTP/'):
            status = int(line.split()[1]); fields = {}
        elif ':' in line and status is not None:
            key, value = line.split(':', 1)
            canonical = {'content-range':'Content-Range', 'content-length':'Content-Length', 'content-encoding':'Content-Encoding', 'etag':'ETag'}.get(key.lower())
            if canonical:
                if canonical in fields: raise ValueError('duplicate response header')
                fields[canonical] = value.strip()
    return status, fields


def _resources(directory, needed):
    if shutil.disk_usage(directory).free < needed: raise ValueError('insufficient free disk')
    info = Path('/proc/meminfo').read_text().splitlines()
    avail = int(next(x.split()[1] for x in info if x.startswith('MemAvailable:')))
    pressure = float(Path('/proc/pressure/memory').read_text().splitlines()[0].split()[1].split('=')[1])
    if avail < 3145728 or pressure > .1: raise ValueError('memory resource gate failed')
    return {'available_kib':avail, 'psi_avg10_percent':pressure, 'free_disk_bytes':shutil.disk_usage(directory).free}


def acquire(root, report, *, resume=False, limit=MAX_GET, expected_cache_bytes=None, expected_cache_sha256=None, member=None):
    member = _selected_member(member)
    if not 1 <= limit <= MAX_GET: raise ValueError('range limit exceeds 2 MiB')
    if resume != (expected_cache_bytes is not None and expected_cache_sha256 is not None): raise ValueError('resume requires expected cache size and SHA-256')
    if not resume and (expected_cache_bytes is not None or expected_cache_sha256 is not None): raise ValueError('cache expectations require resume')
    prefix = retained_prefix() if member.recording == 1 else retained_recording2_prefix(member)
    if len(prefix) != member.prefix: raise ValueError('prefix size mismatch')
    report = Path(report)
    report_fd = os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    started = time.monotonic(); result = {'complete':False, 'range_complete':False, 'cache_payload_complete':False, 'whole_member_crc_verified':False, 'pcm_samples_decoded':False, 'source_url':URL, **_member_identity(member)}
    part_fd = None
    try:
        result['provenance'] = _provenance()
        directory = _directory(root, member); result['resource_gate'] = _resources(directory, limit + 2*BUFFER)
        part = directory / PART
        if part.exists() or part.is_symlink():
            if not resume: raise ValueError('existing cache requires --resume')
            part_fd = open_private(part, create=False)
        else:
            if resume: raise ValueError('resume requires an existing cache')
            part_fd = open_private(part, create=True)
            view = memoryview(prefix)
            while view:
                written = os.write(part_fd, view)
                if written <= 0: raise OSError('short prefix write')
                view = view[written:]
            os.fsync(part_fd)
        size = os.fstat(part_fd).st_size
        if not member.prefix <= size <= member.compressed or os.pread(part_fd, member.prefix, 0) != prefix: raise ValueError('cache prefix or length mismatch')
        if resume and (size != expected_cache_bytes or _file_sha(part_fd) != expected_cache_sha256): raise ValueError('cache size or SHA-256 does not match prior report')
        if size == member.compressed: raise ValueError('cache already complete; use --verify')
        start = member.payload+size; end = min(start+limit-1, member.payload+member.compressed-1)
        cmd = ['curl','--disable','--silent','--show-error','--proto','=https','--max-redirs','0','--connect-timeout','8','--max-time','18','--max-filesize',str(end-start+1),'--header','Accept-Encoding: identity','--range',f'{start}-{end}','--write-out','%{json}',URL]
        result.update(command=cmd, cache_path=str(part), cache_before=size, start=start, end=end)
        with tempfile.TemporaryDirectory(prefix='locata-audio-') as tmp:
            bodypath = Path(tmp)/'body'; hdrpath = Path(tmp)/'headers'
            actual = cmd[:-3]+['--dump-header',str(hdrpath),'--output',str(bodypath)]+cmd[-3:]
            result['command'] = actual
            try:
                proc = subprocess.run(actual, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=23, check=False)
                rc = proc.returncode; stderr = proc.stderr.decode('utf-8','replace')[:4096]
                try: metrics = json.loads(proc.stdout)
                except (ValueError, UnicodeDecodeError): metrics = {}
            except subprocess.TimeoutExpired as exc:
                rc = None; stderr = str(exc); metrics = {}
            except OSError as exc:
                rc = None; stderr = str(exc); metrics = {}
            if bodypath.exists() and bodypath.stat().st_size > end-start+1:
                result['body_bytes'] = bodypath.stat().st_size
                result['rejected_body_path'], result['body_sha256'] = _retain_rejected(report, bodypath)
                raise ValueError('body exceeds cap')
            body = bodypath.read_bytes() if bodypath.exists() else b''
            result.update(returncode=rc, stderr=stderr, body_bytes=len(body), body_sha256=_sha(body), metrics={k:metrics[k] for k in ('http_code','ssl_verify_result','time_total','time_starttransfer','size_download') if k in metrics})
            try:
                if len(body) > end-start+1: raise ValueError('body exceeds cap')
                if hdrpath.exists() and hdrpath.stat().st_size > BUFFER: raise ValueError('response headers exceed cap')
                status, headers = _headers(hdrpath.read_bytes() if hdrpath.exists() else b'')
                result.update(status=status, headers=headers)
                decision = accept_response(status, headers, rc, metrics.get('ssl_verify_result'), start, end, ARCHIVE_SIZE, len(body))
                if os.fstat(part_fd).st_size != size: raise ValueError('cache changed during request')
                os.lseek(part_fd, size, os.SEEK_SET)
                try:
                    view = memoryview(body)
                    while view:
                        written = os.write(part_fd, view)
                        if written <= 0: raise OSError('short cache append')
                        view = view[written:]
                    os.fsync(part_fd)
                except BaseException:
                    os.ftruncate(part_fd, size); os.fsync(part_fd); raise
                after = os.fstat(part_fd).st_size
                result.update(complete=True, outcome=decision, range_complete=decision == 'complete', cache_payload_complete=after == member.compressed,
                              whole_member_crc_verified=False, pcm_samples_decoded=False, cache_after=after, cache_after_sha256=_file_sha(part_fd))
            except Exception as exc:
                if body:
                    result['rejected_body_path'], _ = _retain_rejected(report, bodypath)
                raise exc
    except Exception as exc: result['terminal_error'] = type(exc).__name__ + ': ' + str(exc)[:500]
    finally:
        if part_fd is not None: os.close(part_fd)
        result['elapsed_seconds'] = time.monotonic()-started; result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(report_fd,'w') as stream: json.dump(result,stream,indent=2,sort_keys=True,allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return result


def _file_sha(fd):
    digest = hashlib.sha256(); offset = 0
    while chunk := os.pread(fd, BUFFER, offset): digest.update(chunk); offset += len(chunk)
    return digest.hexdigest()


def verify_deflate(path, partial, compressed_size, expanded_size, expected_crc, *, expected_prefix=None):
    source_fd = open_private(path, create=False)
    try:
        if os.fstat(source_fd).st_size != compressed_size: raise ValueError('compressed length mismatch')
        if expected_prefix is not None and os.pread(source_fd, len(expected_prefix), 0) != expected_prefix: raise ValueError('cache prefix mismatch')
        target_fd = os.open(partial, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,'O_NOFOLLOW',0), 0o600)
        decoder = zlib.decompressobj(-15); digest = hashlib.sha256(); compressed_digest = hashlib.sha256(); crc = 0; total = 0
        with os.fdopen(target_fd,'wb') as target, os.fdopen(os.dup(source_fd),'rb') as source:
            while chunk := source.read(BUFFER):
                compressed_digest.update(chunk)
                pending = chunk
                while pending:
                    try: output = decoder.decompress(pending, BUFFER)
                    except zlib.error as exc: raise ValueError('invalid raw deflate') from exc
                    pending = decoder.unconsumed_tail
                    total += len(output)
                    if total > expanded_size: raise ValueError('expanded size exceeds limit')
                    target.write(output); digest.update(output); crc = zlib.crc32(output, crc)
                    if decoder.unused_data: raise ValueError('trailing compressed bytes')
            if not decoder.eof or total != expanded_size or crc & 0xffffffff != expected_crc: raise ValueError('incomplete stream, size or CRC mismatch')
            target.flush(); os.fsync(target.fileno())
        return {'compressed_bytes':compressed_size, 'compressed_sha256':compressed_digest.hexdigest(), 'expanded_bytes':total, 'crc32':f'{crc & 0xffffffff:08x}', 'sha256':digest.hexdigest(), 'max_buffer_bytes':BUFFER, 'whole_member_crc_verified':True, 'pcm_samples_decoded':False}
    finally: os.close(source_fd)


def verify_cache(root, report, *, member=None):
    member = _selected_member(member)
    report_fd = os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,'O_NOFOLLOW',0), 0o600)
    started = time.monotonic(); result = {'complete':False, 'scope':'Whole member validation only; no PCM sample decoding.', **_member_identity(member)}
    try:
        result['provenance'] = _provenance()
        directory = _directory(root, member); result['resource_gate'] = _resources(directory, member.expanded + BUFFER)
        prefix = retained_prefix() if member.recording == 1 else retained_recording2_prefix(member); part = directory/PART
        final = directory/WAVE; partial = directory/(WAVE+'.verify.part')
        if final.exists() or final.is_symlink(): raise FileExistsError('final WAV already exists')
        result.update(verify_deflate(part, partial, member.compressed, member.expanded, member.crc, expected_prefix=prefix))
        os.link(partial, final, follow_symlinks=False); partial.unlink()
        result.update(complete=True, wave_path=str(final), compressed_path=str(part))
    except Exception as exc: result['terminal_error'] = type(exc).__name__ + ': ' + str(exc)[:500]
    finally:
        result['elapsed_seconds'] = time.monotonic()-started; result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(report_fd,'w') as stream: json.dump(result,stream,sort_keys=True,indent=2,allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return result


def cache_root(path=None):
    if path is not None and not Path(path).exists(): raise ValueError('explicit dataset root does not exist')
    return resolve_data_root(path)


R2_DIRECTORY = ROOT / 'outputs/p1r_spatial/locata_zip_metadata_v1.json'
R2_DIRECTORY_SHA = '2446ce868d5df9a0c0bfc8947001a48c0eaf8476f163badb2509e375619880ff'
R2_OFFSET = 3912648277
R2_NAME = b'dev/task4/recording2/dicit/audio_array_dicit.wav'
R2_COMPRESSED = 344312956
R2_EXPANDED = 360775872
R2_CRC = 0x4e30412c
R2_LOCAL_HEADER = ROOT / 'outputs/p1r_spatial/locata_recording2_header_v1/chunk_0.json'
R2_LOCAL_HEADER_SHA = 'e689054ff24c46d79836c1c7c67860ef36028527fc3632ce40fab9a7e207bc18'
R2_WAVE_HEADER = ROOT / 'outputs/p1r_spatial/locata_recording2_header_v1/chunk_1.json'
R2_WAVE_HEADER_SHA = 'a6bd07f09a4500b036f6e24916a4eceb320c03b7efd89a1856b44ae15134b5ef'


def inspect_local_header(raw):
    """Validate the frozen recording-two member, not an arbitrary ZIP entry."""
    if len(raw) != 30: raise ValueError('local header must be exactly 30 bytes')
    signature, _, flags, method, _, _, crc, compressed, expanded, name_length, extra_length = struct.unpack('<IHHHHHIIIHH', raw)
    if (signature != 0x04034b50 or flags != 0 or method != 8 or crc != R2_CRC
            or compressed != R2_COMPRESSED or expanded != R2_EXPANDED or name_length != len(R2_NAME)
            or name_length + extra_length >= 65536):
        raise ValueError('recording2 ZIP local header mismatch')
    return {'name_length': name_length, 'extra_length': extra_length,
            'payload_offset': R2_OFFSET + 30 + name_length + extra_length}


def inspect_wave_prefix(compressed):
    """Inflate only the exact bytes needed to reach the data chunk header."""
    decoder = zlib.decompressobj(-15)
    pending = compressed
    count = 0
    def read(size):
        nonlocal pending, count
        if size < 0 or count + size > 65536: raise ValueError('decoded header exceeds cap')
        output = bytearray()
        while len(output) < size:
            before = len(pending)
            chunk = decoder.decompress(pending, size - len(output))
            pending = decoder.unconsumed_tail
            output.extend(chunk)
            if not chunk and len(pending) == before: raise ValueError('incomplete compressed WAV header')
        count += size
        return bytes(output)
    magic, riff_size, kind = struct.unpack('<4sI4s', read(12))
    if magic != b'RIFF' or kind != b'WAVE' or riff_size + 8 != R2_EXPANDED: raise ValueError('invalid RIFF header')
    fmt = False
    while count + 8 <= min(R2_EXPANDED, 65536):
        tag, size = struct.unpack('<4sI', read(8))
        if count + size + (size & 1) > R2_EXPANDED: raise ValueError('invalid RIFF chunk length')
        if tag == b'data':
            if not fmt or size == 0 or size % 120: raise ValueError('invalid WAV data chunk')
            return {'data_offset': count, 'data_bytes': size, 'frames': size // 120,
                    'channels': 15, 'sample_rate_hz': 48000, 'format': 3, 'bits_per_sample': 64,
                    'block_align': 120, 'byte_rate': 5760000, 'decoded_header_bytes': count}
        if tag == b'fmt ':
            if fmt or size < 16: raise ValueError('invalid or duplicate fmt')
            if struct.unpack('<HHIIHH', read(16)) != (3, 15, 48000, 5760000, 120, 64): raise ValueError('unexpected WAV format')
            fmt = True
            read(size - 16 + (size & 1))
        else:
            read(size + (size & 1))
    raise ValueError('missing WAV data chunk')


def _prior_r2_header(path, expected_sha):
    if not isinstance(expected_sha, str) or len(expected_sha) != 64 or any(c not in '0123456789abcdef' for c in expected_sha): raise ValueError('invalid prior report SHA')
    fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0))
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode) or os.fstat(fd).st_size > BUFFER: raise ValueError('invalid prior report')
        raw = os.read(fd, BUFFER + 1)
    finally: os.close(fd)
    if _sha(raw) != expected_sha: raise ValueError('prior report SHA mismatch')
    prior = json.loads(raw)
    body = base64.b64decode(prior['body_base64'], validate=True)
    if (prior.get('complete') is not True or prior.get('probe') != 'recording2_local_header'
            or prior.get('member') != R2_NAME.decode('ascii')
            or prior.get('local_header_offset') != R2_OFFSET or prior.get('compressed_bytes') != R2_COMPRESSED
            or prior.get('expanded_bytes') != R2_EXPANDED or prior.get('declared_crc32') != f'{R2_CRC:08x}'
            or prior.get('directory_sha256') != R2_DIRECTORY_SHA or prior.get('start') != R2_OFFSET
            or prior.get('end') != R2_OFFSET + 29 or prior.get('body_bytes') != 30
            or prior.get('body_sha256') != _sha(body) or prior.get('status') != 206
            or prior.get('returncode') != 0 or prior.get('metrics', {}).get('ssl_verify_result') != 0
            or prior.get('headers', {}).get('Content-Range') != f'bytes {R2_OFFSET}-{R2_OFFSET + 29}/{ARCHIVE_SIZE}'
            or prior.get('headers', {}).get('Content-Length') != '30'
            or prior.get('headers', {}).get('Content-Encoding', 'identity').lower() != 'identity'):
        raise ValueError('prior report identity mismatch')
    return inspect_local_header(body)


def retained_recording2_prefix(member):
    if member != recording2_member(): raise ValueError('recording2 member identity mismatch')
    if _sha(R2_DIRECTORY.read_bytes()) != R2_DIRECTORY_SHA: raise ValueError('directory artifact SHA mismatch')
    local = _prior_r2_header(R2_LOCAL_HEADER, R2_LOCAL_HEADER_SHA)
    raw = R2_WAVE_HEADER.read_bytes()
    if _sha(raw) != R2_WAVE_HEADER_SHA: raise ValueError('recording2 wave header SHA mismatch')
    row = json.loads(raw)
    body = base64.b64decode(row['body_base64'], validate=True)
    start = R2_OFFSET + 30; end = start + 65535
    if (row.get('complete') is not True or row.get('probe') != 'recording2_wave_header'
            or row.get('member') != R2_NAME.decode('ascii') or row.get('directory_sha256') != R2_DIRECTORY_SHA
            or row.get('local_header_offset') != R2_OFFSET or row.get('compressed_bytes') != member.compressed
            or row.get('expanded_bytes') != member.expanded or row.get('declared_crc32') != f'{member.crc:08x}'
            or row.get('prior_header_sha256') != R2_LOCAL_HEADER_SHA or row.get('start') != start or row.get('end') != end
            or row.get('body_bytes') != 65536 or len(body) != 65536 or row.get('body_sha256') != _sha(body)
            or row.get('status') != 206 or row.get('returncode') != 0 or row.get('metrics', {}).get('ssl_verify_result') != 0
            or row.get('headers', {}).get('Content-Range') != f'bytes {start}-{end}/{ARCHIVE_SIZE}'
            or row.get('headers', {}).get('Content-Length') != '65536'
            or row.get('headers', {}).get('Content-Encoding', 'identity').lower() != 'identity'
            or row.get('local_header') != local or local['payload_offset'] != member.payload):
        raise ValueError('recording2 wave header report mismatch')
    prefix_offset = local['name_length'] + local['extra_length']
    if body[:local['name_length']] != R2_NAME or prefix_offset != 76: raise ValueError('recording2 member name or prefix mismatch')
    wave = inspect_wave_prefix(body[prefix_offset:])
    expected = {'data_offset': 192, 'data_bytes': 360775680, 'frames': 3006464,
                'channels': 15, 'sample_rate_hz': 48000, 'format': 3, 'bits_per_sample': 64,
                'block_align': 120, 'byte_rate': 5760000, 'decoded_header_bytes': 192}
    if wave != expected or row.get('wave_header') != expected: raise ValueError('recording2 WAV declaration mismatch')
    return body[prefix_offset:]


def _strict_range_request(report, result, start, length):
    end = start + length - 1
    cmd = ['curl','--disable','--silent','--show-error','--proto','=https','--max-redirs','0','--connect-timeout','8','--max-time','18','--max-filesize',str(length),'--header','Accept-Encoding: identity','--range',f'{start}-{end}','--write-out','%{json}',URL]
    with tempfile.TemporaryDirectory(prefix='locata-range-') as tmp:
        bodypath = Path(tmp)/'body'; hdrpath = Path(tmp)/'headers'
        actual = cmd[:-3]+['--dump-header',str(hdrpath),'--output',str(bodypath)]+cmd[-3:]
        result['command'] = actual
        try:
            proc = subprocess.run(actual, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=23, check=False)
            rc = proc.returncode; stderr = proc.stderr.decode('utf-8','replace')[:4096]
            try: metrics = json.loads(proc.stdout)
            except (ValueError, UnicodeDecodeError): metrics = {}
        except (subprocess.TimeoutExpired, OSError) as exc:
            rc = None; stderr = str(exc)[:4096]; metrics = {}
        size = bodypath.stat().st_size if bodypath.exists() else 0
        if size > length:
            result['body_bytes'] = size
            result['rejected_body_path'], result['body_sha256'] = _retain_rejected(report, bodypath)
            raise ValueError('body exceeds requested range')
        body = bodypath.read_bytes() if size else b''
        result.update(returncode=rc, stderr=stderr, body_bytes=len(body), body_base64=base64.b64encode(body).decode(), body_sha256=_sha(body),
                      metrics={key: metrics[key] for key in ('http_code', 'ssl_verify_result', 'time_total', 'time_starttransfer', 'size_download') if key in metrics})
        try:
            if hdrpath.exists() and hdrpath.stat().st_size > BUFFER: raise ValueError('response headers exceed cap')
            status, headers = _headers(hdrpath.read_bytes() if hdrpath.exists() else b'')
            result.update(status=status, headers=headers)
            if rc != 0 or len(body) != length or accept_response(status, headers, rc, metrics.get('ssl_verify_result'), start, end, ARCHIVE_SIZE, len(body)) != 'complete': raise ValueError('range response is not complete')
            return body
        except Exception:
            if body: result['rejected_body_path'], _ = _retain_rejected(report, bodypath)
            raise


def probe_recording2_header(report, *, prior_report=None, prior_sha256=None):
    if (prior_report is None) != (prior_sha256 is None): raise ValueError('prior report and SHA must be paired')
    report = Path(report)
    fd = os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    started = time.monotonic()
    result = {'complete': False, 'probe': 'recording2_wave_header' if prior_report else 'recording2_local_header',
              'directory_sha256': R2_DIRECTORY_SHA, 'whole_member_crc_verified': False,
              'member': R2_NAME.decode('ascii'), 'local_header_offset': R2_OFFSET,
              'compressed_bytes': R2_COMPRESSED, 'expanded_bytes': R2_EXPANDED, 'declared_crc32': f'{R2_CRC:08x}',
              'pcm_samples_decoded': False, 'model_training': False, 'eval_data_opened': False,
              'body_bytes': 0, 'body_base64': '', 'body_sha256': _sha(b'')}
    try:
        result['provenance'] = _provenance()
        if _sha(R2_DIRECTORY.read_bytes()) != R2_DIRECTORY_SHA: raise ValueError('directory artifact SHA mismatch')
        local = _prior_r2_header(prior_report, prior_sha256) if prior_report else None
        if prior_report: result.update(prior_header_report=str(prior_report), prior_header_sha256=prior_sha256)
        start = R2_OFFSET + (30 if local else 0)
        length = 65536 if local else 30
        end = start + length - 1
        result.update(start=start, end=end, resource_gate=_resources(report.parent, length + 2*BUFFER))
        body = _strict_range_request(report, result, start, length)
        try:
            if local:
                prefix = local['name_length'] + local['extra_length']
                if body[:local['name_length']] != R2_NAME: raise ValueError('ZIP member filename mismatch')
                result.update(local_header=local, wave_header=inspect_wave_prefix(body[prefix:]))
            else:
                result['local_header'] = inspect_local_header(body)
            result['complete'] = True
        except Exception:
            rejected = report.with_name(report.name+'.rejected.bin')
            out = os.open(rejected, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,'O_NOFOLLOW',0), 0o600)
            with os.fdopen(out, 'wb') as stream: stream.write(body); stream.flush(); os.fsync(stream.fileno())
            result['rejected_body_path'] = str(rejected)
            raise
    except Exception as exc: result['terminal_error'] = type(exc).__name__ + ': ' + str(exc)[:500]
    finally:
        result['elapsed_seconds'] = time.monotonic()-started; result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(fd, 'w') as stream: json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return result


R2_METADATA = (
    ('dev/task4/recording2/dicit/VAD_dicit_talker2.txt', 3882039310, 8863, 9019397, 0x519d917d),
    ('dev/task4/recording2/dicit/VAD_dicit_talker5.txt', 3881228689, 8871, 9019397, 0xa037a4db),
    ('dev/task4/recording2/dicit/required_time.txt', 4256961339, 20940, 185700, 0x28acd036),
    ('dev/task4/recording2/dicit/audio_array_timestamps_dicit.txt', 3882854205, 8210208, 92373649, 0x42a0b30b),
)
R2_METADATA_REQUESTS = 14
R2_METADATA_BYTES = 9 * 1024 * 1024


def _metadata_local(raw, member):
    if len(raw) != 30: raise ValueError('invalid metadata local header length')
    signature, _, flags, method, _, _, crc, compressed, expanded, name_len, extra_len = struct.unpack('<IHHHHHIIIHH', raw)
    name, offset, expected_compressed, expected_expanded, expected_crc = member
    if (signature != 0x04034b50 or flags != 0 or method != 8 or crc != expected_crc
            or compressed != expected_compressed or expanded != expected_expanded
            or name_len != len(name.encode('ascii')) or name_len + extra_len > 65535):
        raise ValueError('metadata local header mismatch')
    return name_len + extra_len


def _metadata_replay(directory, *, reserved=None):
    directory = Path(directory)
    if directory.is_symlink() or not directory.is_dir() or directory.resolve() != directory.absolute(): raise ValueError('unsafe metadata report directory')
    names = sorted(p.name for p in directory.iterdir() if p.name != reserved)
    if names != [f'request_{i:03d}.json' for i in range(len(names))] or len(names) > R2_METADATA_REQUESTS:
        raise ValueError('unexpected, missing, or noncontiguous metadata reports')
    completed = []; member_index = 0; prefix_size = None; suffix = bytearray(); total = 0; receipts = []
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result: raise ValueError('duplicate metadata report key')
            result[key] = value
        return result
    for index, name in enumerate(names):
        if member_index >= len(R2_METADATA): raise ValueError('reports continue after completion')
        member = R2_METADATA[member_index]
        path = directory/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size > max(BUFFER, 3*MAX_GET): raise ValueError('invalid metadata report file')
        report_raw = path.read_bytes()
        row = json.loads(report_raw, object_pairs_hook=unique)
        start = member[1] if prefix_size is None else member[1] + 30 + len(suffix)
        length = 30 if prefix_size is None else min(MAX_GET, prefix_size + member[2] - len(suffix))
        body = base64.b64decode(row['body_base64'], validate=True)
        if (row.get('complete') is not True or row.get('probe') != 'recording2_metadata_range'
                or row.get('directory_sha256') != R2_DIRECTORY_SHA or row.get('member') != member[0]
                or row.get('start') != start or row.get('end') != start+length-1
                or row.get('body_bytes') != length or len(body) != length or row.get('body_sha256') != _sha(body)
                or row.get('status') != 206 or row.get('returncode') != 0
                or row.get('metrics', {}).get('ssl_verify_result') != 0):
            raise ValueError('invalid metadata report or range identity')
        accept_response(row['status'], row['headers'], row['returncode'], 0, start, start+length-1, ARCHIVE_SIZE, len(body))
        total += length
        if total > R2_METADATA_BYTES: raise ValueError('metadata body budget exceeded')
        receipts.append({'path': str(path.absolute()), 'sha256': _sha(report_raw)})
        if prefix_size is None:
            prefix_size = _metadata_local(body, member)
        else:
            suffix.extend(body)
            name_bytes = member[0].encode('ascii')
            if suffix[:min(len(suffix), len(name_bytes))] != name_bytes[:min(len(suffix), len(name_bytes))]: raise ValueError('metadata filename mismatch')
            if len(suffix) == prefix_size + member[2]:
                completed.append({'name': member[0], 'compressed': bytes(suffix[prefix_size:]),
                                  'compressed_bytes': member[2], 'expanded_bytes': member[3],
                                  'crc32': f'{member[4]:08x}', 'directory_sha256': R2_DIRECTORY_SHA,
                                  'reports': receipts})
                member_index += 1; prefix_size = None; suffix = bytearray(); receipts = []
        if row.get('all_selected_metadata_received') is not (member_index == len(R2_METADATA)):
            raise ValueError('metadata completion flag mismatch')
    return completed, member_index, prefix_size, suffix, total, len(names)


def retained_recording2_metadata(directory):
    """Return four covered compressed members; this does not decompress or verify CRC."""
    if _sha(R2_DIRECTORY.read_bytes()) != R2_DIRECTORY_SHA: raise ValueError('directory artifact SHA mismatch')
    completed, index, _, _, _, _ = _metadata_replay(directory)
    if index != len(R2_METADATA): raise ValueError('metadata collection is incomplete')
    return completed


def collect_recording2_metadata(report):
    """Reserve one report and collect exactly the next deterministic archive range."""
    report = Path(report)
    if not report.name.startswith('request_') or len(report.name) != 16 or not report.name[8:11].isdigit() or report.name[11:] != '.json':
        raise ValueError('report must be named request_NNN.json')
    if report.parent.is_symlink() or not report.parent.is_dir() or report.parent.resolve() != report.parent.absolute():
        raise ValueError('unsafe metadata report directory')
    fd = os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    start_time = time.monotonic()
    result = {'complete': False, 'probe': 'recording2_metadata_range', 'directory_sha256': R2_DIRECTORY_SHA,
              'whole_member_crc_verified': False, 'metadata_decoded': False, 'pcm_samples_decoded': False,
              'model_training': False, 'eval_data_opened': False, 'body_bytes': 0,
              'body_base64': '', 'body_sha256': _sha(b'')}
    try:
        result['provenance'] = _provenance()
        if _sha(R2_DIRECTORY.read_bytes()) != R2_DIRECTORY_SHA: raise ValueError('directory artifact SHA mismatch')
        completed, index, prefix_size, suffix, total, count = _metadata_replay(report.parent, reserved=report.name)
        if report.name != f'request_{count:03d}.json': raise ValueError('report is not the next sequence number')
        if index == len(R2_METADATA): raise ValueError('all metadata already collected')
        if count >= R2_METADATA_REQUESTS: raise ValueError('metadata request budget exhausted')
        member = R2_METADATA[index]
        start = member[1] if prefix_size is None else member[1] + 30 + len(suffix)
        length = 30 if prefix_size is None else min(MAX_GET, prefix_size + member[2] - len(suffix))
        if length <= 0 or total + length > R2_METADATA_BYTES: raise ValueError('metadata range or body budget exhausted')
        result.update(member=member[0], local_header_offset=member[1], compressed_bytes=member[2],
                      expanded_bytes=member[3], declared_crc32=f'{member[4]:08x}', start=start, end=start+length-1,
                      resource_gate=_resources(report.parent, length + 2*BUFFER))
        body = _strict_range_request(report, result, start, length)
        if prefix_size is None:
            _metadata_local(body, member)
        else:
            suffix.extend(body)
            name_bytes = member[0].encode('ascii')
            if suffix[:min(len(suffix), len(name_bytes))] != name_bytes[:min(len(suffix), len(name_bytes))]: raise ValueError('metadata filename mismatch')
        result['all_selected_metadata_received'] = (index == len(R2_METADATA)-1 and prefix_size is not None
                                                    and len(suffix) == prefix_size + member[2])
        result['complete'] = True
    except Exception as exc: result['terminal_error'] = type(exc).__name__ + ': ' + str(exc)[:500]
    finally:
        result['elapsed_seconds'] = time.monotonic()-start_time; result['peak_rss_kib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        with os.fdopen(fd, 'w') as stream: json.dump(result, stream, sort_keys=True, indent=2, allow_nan=False); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    return result
