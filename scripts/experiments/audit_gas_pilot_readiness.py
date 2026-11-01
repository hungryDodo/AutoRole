#!/usr/bin/env python3
"""Audit a prospective cost domain and retained evidence without opening data.

Exit 2 means the audit succeeded and the pilot is not ready; --audit-only
returns 0 for that same audited state. Neither mode executes the experiment.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'src'))
from autorole.models.gas_cost_domain import (
    assess_cost_readiness, audit_cost_domain_source, validate_cost_domain,
)

DOMAIN = 'configs/tasks/gas_deployment_cost_domain_v1.yaml'
PARENT = 'outputs/p1r_spatial/gas_raw_payload_preflight_v1/result.json'
TERMINAL = 'outputs/p1r_spatial/gas_full_archive_terminal_replay_v1/result.json'


def _evidence(path):
    body = path.read_bytes()
    return dict(path=str(path.relative_to(ROOT)), sha256=hashlib.sha256(body).hexdigest(), size_bytes=len(body))


def _indexed_json(relative):
    path = ROOT/relative
    evidence = _evidence(path)
    matches = []
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open() as stream:
        for line in stream:
            if relative not in line: continue
            row = json.loads(line)
            if row.get('raw_result') == relative: matches.append(row)
    if len(matches) != 1 or matches[0].get('raw_result_sha256') != evidence['sha256']:
        raise ValueError(f'indexed evidence identity differs: {relative}')
    return json.loads(path.read_text()), evidence


def audit_readiness():
    domain = validate_cost_domain(yaml.safe_load((ROOT/DOMAIN).read_text()))
    protocol = ROOT/domain['scientific_protocol']
    expected = subprocess.check_output(['git','show',domain['scientific_commit']+':'+domain['scientific_protocol']], cwd=ROOT)
    if protocol.read_bytes() != expected: raise ValueError('frozen scientific protocol changed')
    parent, parent_evidence = _indexed_json(PARENT)
    terminal, terminal_evidence = _indexed_json(TERMINAL)
    source_audit = audit_cost_domain_source(domain, ROOT)
    reports = []; report_evidence = []
    for item in parent['qualified_reports']:
        path = ROOT/item['path']
        if _evidence(path) != item: raise ValueError('retained generated cost report changed')
        reports.append(json.loads(gzip.decompress(path.read_bytes()))['report'])
        report_evidence.append(item)
    # Archive files are only stat'ed. Even a changed/larger file does not
    # authorize reading its catalogue or claiming it complete in this audit.
    partials = []
    for item in terminal['verified_partials']:
        path = Path(item['path'])
        size = path.stat().st_size if path.is_file() else None
        partials.append(dict(path=str(path), recorded_bytes=item['size_bytes'], observed_bytes=size,
                             unchanged_size=size == item['size_bytes']))
    terminal_verified = all(p['unchanged_size'] for p in partials)
    archive = dict(terminal_result_verified=terminal_verified,
                   transfer_complete=terminal.get('transfer_complete') is True,
                   complete_catalogue=bool(terminal.get('transfer_complete') is True and terminal['verified_partials']
                                           and all(p.get('complete_ZIP_catalogue') is True for p in terminal['verified_partials'])),
                   no_further_attempt_authorized=terminal.get('no_further_attempt_authorized') is True,
                   metadata_only=True, partials=partials)
    assessment = assess_cost_readiness(domain, reports, source_audit, archive)
    if len(reports) != 30: raise ValueError('expected all thirty retained generated reports')
    missing = sorted({name for report in reports for name in report['coverage']['missing_required_components']})
    return dict(schema='autorole.gas-cost-domain-readiness.v1', complete=True,
                assessment=assessment, code_inventory_available=source_audit['source_catalogue_available'],
                domain_definition=_evidence(ROOT/DOMAIN), scientific_protocol=_evidence(protocol),
                parent_evidence=parent_evidence, archive_terminal_evidence=terminal_evidence,
                code_source_audit=source_audit, archive_availability=archive,
                validated_cost_reports=report_evidence, current_missing_cost_axes=missing,
                scientific_task_result=False, publication_ready=False,
                source_HTTP_requests=0, native_values=0, model_fits=0, archive_member_bodies_opened=0,
                confirmation_decoded=False, gate_or_threshold_changes=False,
                scope='Definition and current-state audit only; source_catalogue_available inside the source audit means code anchors, not a UCI data catalogue. No report is upgraded and no native experiment is executed.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New JSON audit artifact (never overwritten).')
    parser.add_argument('--audit-only', action='store_true', help='Return success for a completed audit while retaining pilot readiness false.')
    args = parser.parse_args(argv)
    try:
        result = audit_readiness()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as stream: json.dump(result, stream, sort_keys=True, indent=2); stream.write('\n')
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f'readiness audit failed: {error}', file=sys.stderr)
        return 1
    print(json.dumps(dict(audit_complete=True, scientific_pilot_ready=result['assessment']['scientific_pilot_ready'],
                          reports=result['assessment']['reports_validated'], blockers=result['assessment']['blockers'])))
    return 0 if args.audit_only or result['assessment']['scientific_pilot_ready'] else 2


if __name__ == '__main__': raise SystemExit(main())
