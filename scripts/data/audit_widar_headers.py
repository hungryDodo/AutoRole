#!/usr/bin/env python3
"""Bounded author-share ZIP/header qualification; no numeric CSI decoding."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import time
import urllib.error
import urllib.parse
import urllib.request

from autorole.data import widar_headers as codec
from autorole.utils.provenance import file_evidence, repository_state, write_exclusive_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/p1r_activity/widar_raw_headers_v1'
HOST = 'https://cloud.tsinghua.edu.cn'
TOKEN = '2760bb9557ca4d09a74d'
ARCHIVE_PATH = '/CSI/20181109.zip'
NAMES = {r: f'user1-1-1-1-1-{r}.dat' for r in ('r1', 'r2')}


def load(path):
    return json.loads(path.read_text())


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def fetch(label, url, *, cap=524288, method='GET', span=None, archive=None,
          redirect=False, opener=None, max_requests=15, total_cap=6291456,
          redirect_suffix='/20181109.zip'):
    """One immutable attempt, rejecting range/identity failures before reading."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != 'https' or parsed.hostname != 'cloud.tsinghua.edu.cn' or parsed.username:
        raise ValueError('source host boundary')
    previous = list((BASE / 'http').glob('*/result.json'))
    if len(previous) + 1 > max_requests:
        raise ValueError('network request cap')
    used = sum(load(p).get('body_bytes', 0) for p in previous)
    expected = span[1] - span[0] + 1 if span else cap
    if expected < 0 or expected > cap or used + expected > total_cap:
        raise ValueError('response byte cap before request')
    headers = {'Accept-Encoding': 'identity', 'User-Agent': 'AutoRole-Bounded-Header-Qualification/1.0'}
    if span:
        start, end = span
        if not archive or not 0 <= start <= end < archive['size_bytes']:
            raise ValueError('range bounds before request')
        headers['Range'] = f'bytes={start}-{end}'
        headers['If-Range'] = archive['identity_value']
    out = BASE / 'http' / label
    out.mkdir(parents=True, exist_ok=False)
    info = dict(url=url, method=method, request_headers=headers, complete=False, body_bytes=0)
    body, started = b'', time.monotonic()
    try:
        open_ = opener or urllib.request.build_opener(NoRedirect()).open
        with open_(urllib.request.Request(url, headers=headers, method=method), timeout=8) as response:
            h = {k.lower(): v for k, v in response.headers.items()}
            info.update(status=response.status, headers={k: v for k, v in h.items() if k in (
                'content-length', 'content-range', 'content-encoding', 'content-type', 'etag', 'last-modified', 'date')})
            if h.get('content-encoding', 'identity') not in ('', 'identity'):
                raise ValueError('encoded response before body')
            if span:
                if response.status != 206 or h.get('content-range') != f'bytes {span[0]}-{span[1]}/{archive["size_bytes"]}':
                    raise ValueError('range identity before body')
                if h.get(archive['identity_header']) != archive['identity_value']:
                    raise ValueError('archive identity changed before body')
                if h.get('content-length') is not None and int(h['content-length']) != expected:
                    raise ValueError('range length before body')
                body = response.read(expected)
                if len(body) != expected:
                    raise ValueError('short range body')
            elif method != 'HEAD':
                if response.status != 200 or int(h.get('content-length', '0')) > cap:
                    raise ValueError('metadata status or length before body')
                body = response.read(cap)
                if len(body) == cap:
                    raise ValueError('metadata potentially truncated at cap')
            elif response.status != 200:
                raise ValueError('archive HEAD status')
            info['complete'] = True
    except urllib.error.HTTPError as error:
        location = error.headers.get('Location')
        info.update(status=error.code, redirect_location=location)
        if redirect and error.code == 302 and location:
            target = urllib.parse.urlsplit(location)
            if target.scheme == 'https' and target.hostname == 'cloud.tsinghua.edu.cn' and target.path.endswith(redirect_suffix):
                info['complete'] = True
        if not info['complete']:
            info['error'] = str(error) + '; error body unread'
    except Exception as error:
        info['error'] = type(error).__name__ + ': ' + str(error)
    info.update(body_bytes=len(body), elapsed_seconds=time.monotonic() - started)
    if body:
        (out / 'body').write_bytes(body)
        info['body'] = file_evidence(out / 'body', purpose='bounded_HTTP_response')
    write_exclusive_json(out / 'result.json', info)
    if not info['complete']:
        raise RuntimeError(f'{label}: {info.get("error", "failed")}')
    return info, body


def metadata():
    url = HOST + f'/api/v2.1/share-links/{TOKEN}/dirents/?thumbnail_size=48&path=%2FCSI%2F'
    _, body = fetch('CSI_category', url)
    rows = json.loads(body)['dirent_list']
    matches = [r for r in rows if not r['is_dir'] and r.get('file_path') == ARCHIVE_PATH]
    if len(matches) != 1 or matches[0].get('file_name') != '20181109.zip':
        raise ValueError('exact documented archive absent or duplicated; no fallback')
    return dict(selected=matches[0], category_entries=len(rows), exposure='Package names only; no nested member contents')


def archive_identity():
    selected = load(BASE / 'metadata/result.json')['selected']
    url = HOST + f'/d/{TOKEN}/files/?p=' + urllib.parse.quote(ARCHIVE_PATH, safe='') + '&dl=1'
    info, _ = fetch('archive_link', url, redirect=True)
    target = info.get('redirect_location')
    if not target:
        raise ValueError('archive link did not yield expected same-host redirect')
    info, _ = fetch('archive_HEAD', target, method='HEAD')
    h = info['headers']
    size = int(h.get('content-length', '0'))
    if size <= 0 or size != selected['size']:
        raise ValueError('archive size differs from category metadata')
    identity = 'etag' if h.get('etag') and not h['etag'].startswith('W/') else 'last-modified'
    if not h.get(identity):
        raise ValueError('no stable archive response identity')
    return dict(url=target, size_bytes=size, identity_header=identity, identity_value=h[identity])


def tail_directory():
    archive = load(BASE / 'archive/result.json')
    total = archive['size_bytes']
    start = max(0, total - 131072)
    _, raw = fetch('archive_tail', archive['url'], cap=131072, span=(start, total - 1), archive=archive)
    locator = codec.find_eocd(raw, start, total)
    if locator['zip64']:
        offset = locator['zip64_record_offset']
        if start <= offset and offset + 56 <= total:
            record = raw[offset - start:]
        else:
            _, record = fetch('zip64_record', archive['url'], cap=1024,
                              span=(offset, min(offset + 1023, total - 1)), archive=archive)
        locator = codec.resolve_zip64(record, offset, locator)
    return dict(locator=locator, archive_size_bytes=total)


def catalog():
    archive = load(BASE / 'archive/result.json')
    locator = load(BASE / 'tail/result.json')['locator']
    _, raw = fetch('central_directory', archive['url'], cap=4194304,
                   span=(locator['offset'], locator['offset'] + locator['size'] - 1), archive=archive)
    rows = codec.parse_directory(raw, locator, archive['size_bytes'])
    selected = {}
    for rx, basename in NAMES.items():
        matches = [r for r in rows if PurePosixPath(r['name']).name == basename]
        if len(matches) != 1:
            raise ValueError(f'{rx} exact basename absent or duplicated; no selection fallback')
        entry = dict(matches[0])
        entry['next_local_offset'] = min([r['local_offset'] for r in rows if r['local_offset'] > entry['local_offset']] + [locator['offset']])
        selected[rx] = entry
    return dict(selected=selected, entries=len(rows), locator=locator,
                exposure='Retained central directory contains other member names/labelcodes; only two selected members may be read',
                global_overlap_claim='Preliminary minimum-span rejection only, not full archive overlap validation')


def member(rx):
    archive = load(BASE / 'archive/result.json')
    entry = load(BASE / 'catalog/result.json')['selected'][rx]
    offset = entry['local_offset']
    _, fixed = fetch(rx + '_local_fixed', archive['url'], cap=30, span=(offset, offset + 29), archive=archive)
    length = codec.local_header_length(fixed)
    _, extra = fetch(rx + '_local_name_extra', archive['url'], cap=8192,
                     span=(offset + 30, offset + length - 1), archive=archive)
    header = fixed + extra
    validated = codec.validate_local(header, entry)
    data_start = codec.selected_payload_start(entry, validated, entry['next_local_offset'])
    count = min(entry['compressed_size'], 524288)
    if not count:
        raise ValueError('selected member empty; no fallback')
    _, compressed = fetch(rx + '_opaque_prefix', archive['url'], cap=524288,
                          span=(data_start, data_start + count - 1), archive=archive)
    prefix, report = codec.decompress_prefix(compressed, entry['method'], 131072)
    if len(prefix) > entry['uncompressed_size']:
        raise ValueError('decoded prefix exceeds declared member size')
    frames = codec.parse_frames(prefix)
    out = BASE / 'members' / rx
    (out / 'local_header.bin').write_bytes(header)
    (out / 'prefix.bin').write_bytes(prefix)
    if frames['complete_records'] != 64 or not any(r['code'] == 187 for r in frames['records']):
        raise ValueError('first64 total records do not establish BFee header compatibility')
    return dict(member=entry, actual_header_bytes=validated, data_start=data_start,
                selected_compressed_span_bound_checked=True, decompression=report, frames=frames,
                prefix=file_evidence(out / 'prefix.bin', purpose='opaque_decompressed_prefix'),
                CSI_samples_decoded=False, full_member_CRC_or_descriptor_verified=False)


def review():
    members = {rx: load(BASE / f'members/{rx}/result.json') for rx in NAMES}
    stats = {}
    for rx, result in members.items():
        rows = [r for r in result['frames']['records'] if r['code'] == 187]
        stats[rx] = dict(BFee_headers=len(rows), timestamp_first=rows[0]['timestamp_low'],
                        timestamp_last=rows[-1]['timestamp_low'], counter_first=rows[0]['bfee_count'],
                        counter_last=rows[-1]['bfee_count'],
                        timestamp_mod32_deltas=[(b['timestamp_low'] - a['timestamp_low']) % 2**32 for a, b in zip(rows, rows[1:])],
                        counter_mod16_deltas=[(b['bfee_count'] - a['bfee_count']) % 2**16 for a, b in zip(rows, rows[1:])])
    return dict(classification='ACTUAL_TWO_MEMBER_FORMAT_QUALIFICATION_NOT_TASKQUALITY',
                member_stats=stats, header_probe_compatible=True, native_clock_synchronization_verified=False,
                integer_time_units='Encoded raw ticks, units unknown; counters not proven common transmitter packet IDs',
                CSI_samples_decoded=False, native_benchmark_admitted=False, publication_goal_ACTIVE=True,
                limitations='No full member CRC/descriptor, shared clock, online frontend, quality, int8, density or resource frontier demonstrated',
                next_action='Separate one-record-per-receiver CSI semantics decode after header replay; do not wait for complete population labels; rawclock alignment still unqualified')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['metadata', 'archive', 'tail', 'catalog', 'r1', 'r2', 'review'])
    stage = parser.parse_args().stage
    target = BASE / ('members/' + stage if stage in NAMES else stage)
    target.mkdir(parents=True, exist_ok=False)
    head, status = repository_state(ROOT)
    result = dict(schema='autorole.widar-raw-header-audit.v1', complete=False, stage=stage,
                  provenance=dict(commit=head, git_status=status.splitlines()))
    configuration = file_evidence(ROOT / 'configs/tasks/widar_raw_headers_v1.yaml', purpose='frozen_probe_config')
    result.update(config='configs/tasks/widar_raw_headers_v1.yaml', config_sha256=configuration['sha256'],
                  input_bindings=[configuration, file_evidence(Path(__file__), purpose='primary_auditor_source'),
                                  file_evidence(ROOT / 'src/autorole/data/widar_headers.py', purpose='ZIP_and_header_codec')])
    started = time.monotonic()
    try:
        function = {'metadata': metadata, 'archive': archive_identity, 'tail': tail_directory,
                    'catalog': catalog, 'review': review}.get(stage)
        result.update(function() if function else member(stage), complete=True)
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
    result['elapsed_seconds'] = time.monotonic() - started
    write_exclusive_json(target / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'provenance'}))
    raise SystemExit(0 if result['complete'] else 1)


if __name__ == '__main__':
    main()
