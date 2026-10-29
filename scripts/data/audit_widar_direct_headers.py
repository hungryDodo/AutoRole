#!/usr/bin/env python3
"""Same-unit adapter for the author's unpacked 20181109 directory."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time
import urllib.parse

import audit_widar_headers as common
from autorole.data.widar_headers import parse_frames
from autorole.utils.provenance import file_evidence, repository_state, write_exclusive_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/p1r_activity/widar_direct_headers_v2'
common.BASE = BASE  # serial CLI only; reuse the frozen range/identity implementation
GROUP = '/CSI/20181109/'


def fetch(label, url, **kwargs):
    attempts = list((BASE / 'http').glob('*/result.json'))
    if len(attempts) >= 10:
        raise ValueError('direct campaign ten-request cap')
    used = sum(common.load(p).get('body_bytes', 0) for p in attempts)
    span = kwargs.get('span')
    reserve = span[1] - span[0] + 1 if span else (0 if kwargs.get('method') == 'HEAD' else kwargs.get('cap', 524288))
    if used + reserve > 1179648:
        raise ValueError('direct campaign response body cap')
    return common.fetch(label, url, **kwargs)


def directory(path, label):
    url = common.HOST + f'/api/v2.1/share-links/{common.TOKEN}/dirents/?thumbnail_size=48&path=' + urllib.parse.quote(path, safe='')
    _, raw = fetch(label, url)
    return json.loads(raw)['dirent_list']


def metadata():
    rows = directory(GROUP, 'same_date_group')
    direct = [r for r in rows if not r['is_dir'] and r.get('file_name') in common.NAMES.values()]
    if not direct:
        users = [r for r in rows if r['is_dir'] and r.get('folder_name') == 'user1' and r.get('folder_path') == GROUP + 'user1/']
        if len(users) != 1:
            raise ValueError('documented user1 directory absent or ambiguous; no fallback')
        # The explicit user1 folder plus frozen exact names gives two unique
        # paths. Public redirects and HEAD qualify their existence and size.
        rows = [dict(is_dir=False, file_name=name, file_path=users[0]['folder_path'] + name,
                     size=None, exact_path_verified_by_HEAD_only=True) for name in common.NAMES.values()]
    selected = {}
    for rx, name in common.NAMES.items():
        matches = [r for r in rows if not r['is_dir'] and r.get('file_name') == name]
        if len(matches) != 1 or not matches[0].get('file_path', '').startswith(GROUP) or (matches[0]['size'] is not None and matches[0]['size'] <= 0):
            raise ValueError('same exact member absent, duplicate or empty; no fallback')
        selected[rx] = matches[0]
    return dict(selected=selected, exposed_member_metadata=True,
                exposure='Group/user1 directory names and labelcodes exposed; no other member contents read')


def identity(rx):
    selected = common.load(BASE / 'metadata/result.json')['selected'][rx]
    url = common.HOST + f'/d/{common.TOKEN}/files/?p=' + urllib.parse.quote(selected['file_path'], safe='') + '&dl=1'
    # Shared transport only accepts archive-name redirects by default; ask it not
    # to follow any redirect, then validate the retained exact same-file Location.
    public_open = common.urllib.request.build_opener(common.NoRedirect()).open
    def redirect_only(request, timeout):
        response = public_open(request, timeout=timeout)
        response.close()
        raise ValueError('expected public redirect; successful download body unread')
    try:
        info, _ = fetch(rx + '_link', url, redirect=False, opener=redirect_only)
    except RuntimeError:
        info = common.load(BASE / f'http/{rx}_link/result.json')
    target = info.get('redirect_location', '')
    parsed = urllib.parse.urlsplit(target)
    if info.get('status') != 302 or parsed.scheme != 'https' or parsed.hostname != 'cloud.tsinghua.edu.cn' or not parsed.path.endswith('/' + common.NAMES[rx]):
        raise ValueError('same-member public redirect mismatch')
    info, _ = fetch(rx + '_HEAD', target, method='HEAD')
    headers = info['headers']
    size = int(headers.get('content-length', '0'))
    if size <= 0 or (selected['size'] is not None and size != selected['size']):
        raise ValueError('direct file size differs from directory metadata')
    key = 'etag' if headers.get('etag') and not headers['etag'].startswith('W/') else 'last-modified'
    if not headers.get(key):
        raise ValueError('no stable direct-file identity')
    return dict(url=target, size_bytes=size, identity_header=key, identity_value=headers[key],
                member_path=selected['file_path'], basename=common.NAMES[rx])


def member(rx):
    source = common.load(BASE / f'identity_{rx}/result.json')
    count = min(source['size_bytes'], 65536)
    _, raw = fetch(rx + '_raw_prefix', source['url'], cap=65536, span=(0, count - 1), archive=source)
    out = BASE / 'members' / rx
    (out / 'prefix.bin').write_bytes(raw)
    frames = parse_frames(raw)
    if frames['complete_records'] != 64 or not any(r['code'] == 187 for r in frames['records']):
        raise ValueError('fixed prefix does not establish first64 BFee-compatible records')
    return dict(member_path=source['member_path'], size_bytes=source['size_bytes'], frames=frames,
                prefix=file_evidence(out / 'prefix.bin', purpose='opaque_raw_file_prefix'),
                CSI_samples_decoded=False, full_member_CRC_or_digest_verified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['metadata', 'identity_r1', 'identity_r2', 'r1', 'r2', 'review'])
    stage = parser.parse_args().stage
    out = BASE / ('members/' + stage if stage in common.NAMES else stage)
    out.mkdir(parents=True, exist_ok=False)
    commit, dirty = repository_state(ROOT)
    config = file_evidence(ROOT / 'configs/tasks/widar_direct_headers_v2.yaml', purpose='prospective_same_unit_adapter')
    result = dict(schema='autorole.widar-direct-header-audit.v2', stage=stage, complete=False,
                  config='configs/tasks/widar_direct_headers_v2.yaml', config_sha256=config['sha256'],
                  input_bindings=[config, file_evidence(Path(__file__), purpose='adapter_source'),
                                  file_evidence(ROOT / 'scripts/data/audit_widar_headers.py', purpose='frozen_HTTP_and_review_reuse'),
                                  file_evidence(ROOT / 'src/autorole/data/widar_headers.py', purpose='frozen_header_codec')],
                  provenance=dict(commit=commit, git_status=dirty.splitlines()))
    started = time.monotonic()
    try:
        if stage == 'metadata':
            value = metadata()
        elif stage.startswith('identity_'):
            value = identity(stage[-2:])
        elif stage == 'review':
            value = common.review()
        else:
            value = member(stage)
        result.update(value, complete=True)
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
    result['elapsed_seconds'] = time.monotonic() - started
    write_exclusive_json(out / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_bindings', 'provenance')}))
    raise SystemExit(0 if result['complete'] else 1)


if __name__ == '__main__':
    main()
