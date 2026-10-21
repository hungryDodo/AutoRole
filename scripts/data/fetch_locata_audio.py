#!/usr/bin/env python3
"""Dry-run by default; acquire one selected-member range or verify its cache."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))
from autorole.data import locata_audio_source as source


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--actual', action='store_true')
    mode.add_argument('--verify', action='store_true')
    mode.add_argument('--probe-recording2-header', action='store_true')
    mode.add_argument('--recording2-metadata', action='store_true')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--expected-cache-bytes', type=int)
    parser.add_argument('--expected-cache-sha256')
    parser.add_argument('--data-root')
    parser.add_argument('--recording2', action='store_true')
    parser.add_argument('--report', type=Path)
    parser.add_argument('--prior-header-report', type=Path)
    parser.add_argument('--prior-header-sha256')
    args = parser.parse_args()
    if args.resume and not args.actual: parser.error('--resume requires --actual')
    if args.resume != (args.expected_cache_bytes is not None and args.expected_cache_sha256 is not None): parser.error('--resume requires both expected cache size and SHA-256')
    if not args.resume and (args.expected_cache_bytes is not None or args.expected_cache_sha256 is not None): parser.error('cache expectations require --resume')
    if bool(args.prior_header_report) != bool(args.prior_header_sha256): parser.error('prior header report and SHA must be paired')
    if args.prior_header_report and not args.probe_recording2_header: parser.error('prior header arguments require probe mode')
    if args.recording2 and (args.probe_recording2_header or args.recording2_metadata): parser.error('--recording2 applies to acquisition and verification only')
    if args.recording2_metadata:
        if args.report is None: parser.error('metadata mode requires --report')
        if args.data_root is not None: parser.error('metadata mode does not use a data root')
        result = source.collect_recording2_metadata(args.report)
        print(json.dumps({key: result[key] for key in ('complete', 'member', 'start', 'end', 'body_bytes', 'all_selected_metadata_received', 'terminal_error') if key in result}, sort_keys=True))
        return 0 if result['complete'] else 1
    if args.probe_recording2_header:
        if args.report is None: parser.error('probe mode requires --report')
        if args.data_root is not None: parser.error('probe mode does not use a data root')
        result = source.probe_recording2_header(args.report, prior_report=args.prior_header_report, prior_sha256=args.prior_header_sha256)
        print(json.dumps({key: value for key, value in result.items() if key != 'body_base64'}, sort_keys=True))
        return 0 if result['complete'] else 1
    root = source.cache_root(args.data_root)
    member = source.recording2_member() if args.recording2 else source.recording1_member()
    if not args.actual and not args.verify:
        print(json.dumps({'mode':'dry_run', 'cache_directory':str(root/member.relative), 'compressed_bytes':member.compressed, 'maximum_request_bytes':source.MAX_GET}))
        return 0
    if args.report is None: parser.error('--actual and --verify require --report')
    result = source.acquire(root, args.report, resume=args.resume, expected_cache_bytes=args.expected_cache_bytes, expected_cache_sha256=args.expected_cache_sha256, member=member) if args.actual else source.verify_cache(root, args.report, member=member)
    print(json.dumps(result, sort_keys=True))
    return 0 if result['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
