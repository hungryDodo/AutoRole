#!/usr/bin/env python3
"""Complete 618 replay aggregation with corrected component-name authentication.

The original verifier and its successful component reports remain byte unchanged.
Only the final aggregator's fold parser is replaced; arithmetic is the frozen
independent summary implementation, and this adapter is separately versioned.
"""
from __future__ import annotations

import hashlib
import json
import re
import resource
import time
from pathlib import Path

import replay_casas_teacher_exposure as frozen
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json


def component_fold(name):
    match=re.search(r'_f([01])(?:_|$)',name)
    frozen.req(match is not None,'component fold tag')
    return int(match.group(1))


def component_proof(name,bindings):
    # Original checks are kept; only the ambiguous split('_f',1) is corrected.
    frozen.producer(name.removeprefix('replay_'),bindings)
    path=frozen.BASE/name/'result.json';value=json.loads(path.read_text())
    frozen.req(value.get('complete') is True and value['stage']==name,'replay identity')
    schema=('autorole.casas.teacher-exposure-independent-replay.v1' if name.startswith('replay_evaluate_')
            else 'autorole.casas.teacher-exposure-learning-replay.v1')
    frozen.req(value['schema']==schema and value['fold']==component_fold(name),'replay schema/fold')
    day=re.search(r'_d([0-9]+)(?:_|$)',name)
    if day: frozen.req(value['day']==int(day.group(1)),'replay day')
    if not name.startswith('replay_roster_'): frozen.req(value['arm']==name.rsplit('_',1)[1],'replay arm')
    if name.startswith('replay_teacher_'): frozen.req(value['success'] and value['gap_upper_bound']<=1e-6,'teacher certificate')
    if name.startswith('replay_fit_'): frozen.req(value['normal_equation_relative_residual']<=1e-8,'utility certificate')
    frozen.req(value['provenance']['config_sha256']==frozen.sha(frozen.CONFIG) and value['elapsed_seconds']<=25 and
               value['resources']['address_space_limit_bytes']<=1<<30,'replay provenance/resources')
    commit=value['provenance']['commit'];modules=value['provenance']['module_sha256']
    expected={p:hashlib.sha256(committed_bytes(frozen.ROOT/p,frozen.ROOT,commit)).hexdigest() for p in modules}
    frozen.req(modules==expected,'committed component bytes')
    for item in (*value['artifacts'],*value['input_bindings']):
        p=frozen.verify_file_evidence(item);frozen.req(p.resolve().is_relative_to(frozen.ROOT),'binding escapes root')
    frozen.req(path.stat().st_size+sum(v['size_bytes'] for v in value['artifacts'])<=8<<20,'component output cap')
    bindings.append(file_evidence(path,purpose='complete component proof with unambiguous fold tag'))
    return value


def main():
    frozen.resources.establish_resources();gate=frozen.resources.resource_gate()
    cfg,_=frozen.run.cfgload();head,dirty=repository_state(frozen.ROOT)
    own=Path(__file__).relative_to(frozen.ROOT).as_posix();modules=(own,*frozen.MODULES)
    hashes={p:hashlib.sha256(committed_bytes(frozen.ROOT/p,frozen.ROOT,head)).hexdigest() for p in modules}
    out=frozen.BASE/'replay_summarize_v2';frozen.req(not out.exists(),'append-only final summary');out.mkdir()
    bindings=[file_evidence(frozen.ROOT/p,purpose='committed summary adapter or frozen verifier') for p in modules]
    report={'schema':'autorole.casas.teacher-exposure-independent-replay.v1','stage':out.name,'complete':False,
            'resources':gate,'provenance':{'commit':head,'git_status':dirty.splitlines(),'config_sha256':frozen.sha(frozen.CONFIG),'module_sha256':hashes},
            'input_bindings':bindings,'adapter_scope':'unambiguous fold-tag parsing; frozen verifier, models, trajectories and metric arithmetic unchanged'}
    started=time.monotonic();original=frozen.replay_prior
    try:
        frozen.replay_prior=component_proof
        report.update(frozen.summary(cfg,out,bindings),complete=True)
    except Exception as error: report['terminal_error']=type(error).__name__+': '+str(error)
    finally: frozen.replay_prior=original
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    frozen.req(len(json.dumps(frozen.plain(report)))<=8<<20,'summary output cap')
    write_exclusive_json(out/'result.json',frozen.plain(report))
    print(json.dumps({k:report.get(k) for k in ('stage','complete','terminal_error','primary_protocol_improvement_gate')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
