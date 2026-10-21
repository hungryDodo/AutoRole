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
import subprocess
import tempfile
import time
import zlib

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


def _directory(root):
    root = Path(root)
    if not root.is_dir() or root.is_symlink() or root.resolve() != root.absolute(): raise ValueError('unsafe dataset root')
    current = root
    for name in RELATIVE.parts:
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


def acquire(root, report, *, resume=False, limit=MAX_GET, expected_cache_bytes=None, expected_cache_sha256=None):
    if not 1 <= limit <= MAX_GET: raise ValueError('range limit exceeds 2 MiB')
    if resume != (expected_cache_bytes is not None and expected_cache_sha256 is not None): raise ValueError('resume requires expected cache size and SHA-256')
    if not resume and (expected_cache_bytes is not None or expected_cache_sha256 is not None): raise ValueError('cache expectations require resume')
    prefix = retained_prefix()
    if len(prefix) != PREFIX: raise ValueError('prefix size mismatch')
    report = Path(report)
    report_fd = os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    started = time.monotonic(); result = {'complete':False, 'range_complete':False, 'cache_payload_complete':False, 'whole_member_crc_verified':False, 'pcm_samples_decoded':False, 'source_url':URL, 'prefix_artifact_sha256':HEADER_SHA}
    part_fd = None
    try:
        result['provenance'] = _provenance()
        directory = _directory(root); result['resource_gate'] = _resources(directory, limit + 2*BUFFER)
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
        if not PREFIX <= size <= COMPRESSED or os.pread(part_fd, PREFIX, 0) != prefix: raise ValueError('cache prefix or length mismatch')
        if resume and (size != expected_cache_bytes or _file_sha(part_fd) != expected_cache_sha256): raise ValueError('cache size or SHA-256 does not match prior report')
        if size == COMPRESSED: raise ValueError('cache already complete; use --verify')
        start = PAYLOAD+size; end = min(start+limit-1, PAYLOAD+COMPRESSED-1)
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
                result.update(complete=True, outcome=decision, range_complete=decision == 'complete', cache_payload_complete=after == COMPRESSED,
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


def verify_cache(root, report):
    report_fd = os.open(report, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os,'O_NOFOLLOW',0), 0o600)
    started = time.monotonic(); result = {'complete':False, 'scope':'Whole member validation only; no PCM sample decoding.'}
    try:
        result['provenance'] = _provenance()
        directory = _directory(root); result['resource_gate'] = _resources(directory, EXPANDED + BUFFER)
        prefix = retained_prefix(); part = directory/PART
        final = directory/WAVE; partial = directory/(WAVE+'.verify.part')
        if final.exists() or final.is_symlink(): raise FileExistsError('final WAV already exists')
        result.update(verify_deflate(part, partial, COMPRESSED, EXPANDED, CRC, expected_prefix=prefix))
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
