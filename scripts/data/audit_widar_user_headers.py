#!/usr/bin/env python3
"""Current per-user ZIP adapter, preserving the original exact trial selection."""
import argparse
import json
from pathlib import Path
import time
import urllib.parse

import audit_widar_headers as common
from autorole.utils.provenance import file_evidence, repository_state, write_exclusive_json

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'outputs/p1r_activity/widar_user_archive_headers_v3'
common.BASE = BASE
ARCHIVE = '/CSI/20181109/user1.zip'


def metadata():
    source = ROOT / 'outputs/p1r_activity/widar_direct_headers_v2/http/same_date_group/body'
    rows = common.load(source)['dirent_list']
    selected = [r for r in rows if not r['is_dir'] and r.get('file_path') == ARCHIVE]
    if len(selected) != 1 or selected[0]['size'] != 6026627307:
        raise ValueError('same exact user1 archive metadata mismatch')
    return dict(selected=selected[0], reused_metadata=file_evidence(source, purpose='observed_author_user1_package_row'))


def archive():
    selected = common.load(BASE / 'metadata/result.json')['selected']
    link = common.HOST + f'/d/{common.TOKEN}/files/?p=' + urllib.parse.quote(ARCHIVE, safe='') + '&dl=1'
    public_open = common.urllib.request.build_opener(common.NoRedirect()).open
    def redirect_only(request, timeout):
        response = public_open(request, timeout=timeout)
        response.close()
        raise ValueError('expected exact archive redirect; successful body unread')
    try:
        info, _ = common.fetch('user1_archive_link', link, opener=redirect_only)
    except RuntimeError:
        info = common.load(BASE / 'http/user1_archive_link/result.json')
    target = info.get('redirect_location', '')
    parsed = urllib.parse.urlsplit(target)
    if info.get('status') != 302 or parsed.scheme != 'https' or parsed.hostname != 'cloud.tsinghua.edu.cn' or not parsed.path.endswith('/user1.zip'):
        raise ValueError('same exact user1 archive redirect mismatch')
    info, _ = common.fetch('user1_archive_HEAD', target, method='HEAD')
    headers = info['headers']
    if int(headers.get('content-length', '0')) != selected['size']:
        raise ValueError('archive HEAD size mismatch')
    key = 'etag' if headers.get('etag') and not headers['etag'].startswith('W/') else 'last-modified'
    if not headers.get(key):
        raise ValueError('archive response identity unavailable')
    return dict(url=target, size_bytes=selected['size'], identity_header=key, identity_value=headers[key],
                expected_redirect_accepted=True, source_path=ARCHIVE)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['metadata', 'archive', 'tail', 'catalog', 'r1', 'r2', 'review'])
    stage = parser.parse_args().stage
    out = BASE / ('members/' + stage if stage in common.NAMES else stage)
    out.mkdir(parents=True, exist_ok=False)
    commit, dirty = repository_state(ROOT)
    config = file_evidence(ROOT / 'configs/tasks/widar_user_archive_headers_v3.yaml', purpose='prospective_same_unit_archive_adapter')
    result = dict(schema='autorole.widar-user-header-audit.v3', complete=False, stage=stage,
                  config='configs/tasks/widar_user_archive_headers_v3.yaml', config_sha256=config['sha256'],
                  input_bindings=[config, file_evidence(Path(__file__), purpose='source_address_adapter'),
                                  file_evidence(ROOT / 'scripts/data/audit_widar_headers.py', purpose='frozen_primary_audit'),
                                  file_evidence(ROOT / 'src/autorole/data/widar_headers.py', purpose='frozen_header_codec')],
                  provenance=dict(commit=commit, git_status=dirty.splitlines()))
    started = time.monotonic()
    try:
        functions = dict(metadata=metadata, archive=archive, tail=common.tail_directory,
                         catalog=common.catalog, review=common.review)
        result.update(functions[stage]() if stage in functions else common.member(stage), complete=True)
    except Exception as error:
        result['error'] = type(error).__name__ + ': ' + str(error)
    result['elapsed_seconds'] = time.monotonic() - started
    write_exclusive_json(out / 'result.json', result)
    print(json.dumps({k: v for k, v in result.items() if k not in ('input_bindings', 'provenance')}))
    raise SystemExit(0 if result['complete'] else 1)


if __name__ == '__main__':
    main()
