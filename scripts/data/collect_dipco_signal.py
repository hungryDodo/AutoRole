#!/usr/bin/env python3
"""Frozen FIT-only DiPCo PCM prefix collection and gross-consistency audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time
import urllib.request

import numpy as np
import yaml
import inspect_dipco_headers as headers
from autorole.data.bounded_http import hf_range_to_file
from autorole.data.dipco_signal import SAMPLES, audit_mono_pcm16
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

ROOT=headers.ROOT
CONFIG=ROOT/'configs/tasks/dipco_signal_prefix_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dipco_signal_prefix_v1'
MODULES=(*headers.MODULES,'src/autorole/data/bounded_http.py','src/autorole/data/dipco_signal.py','scripts/data/collect_dipco_signal.py')
NODES=('U01','U02','U03')


def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.dipco.signal-prefix.v1' or cfg['status']!='frozen_fit_waveform_prefix_and_descriptive_timing_no_labels_or_models':
        raise ValueError('frozen signal scope required')
    source=cfg['source'];bindings=[]
    for key in ('parent_header_config','parent_header_crosscheck'):
        p=ROOT/source[key]
        if headers.metadata.sha(p.read_bytes())!=source[key+'_sha256']:raise ValueError('frozen header parent identity')
        bindings.append(file_evidence(p,purpose='frozen_header_parent'))
    proof=json.loads((ROOT/source['parent_header_crosscheck']).read_bytes())
    if not proof['complete'] or source['nodes']!=list(NODES) or source['session']!='S02' or source['channel']!='CH1':
        raise ValueError('fixed source roster/parent proof')
    access=cfg['access']
    if (access['first_byte_inclusive'],access['last_byte_inclusive'],access['samples_per_node'],access['body_bytes_per_node'])!=(44,5760043,SAMPLES,5760000):
        raise ValueError('fixed first180second range')
    if access['maximum_HTTP_requests_per_node']!=3 or source['mirror_commit']!='e2b29d3d0d88692c744feb15e290f7316b68014e':raise ValueError('source access identity')
    for node in NODES:
        _,entry,_,source_bindings=headers.load(node)
        path=headers.BASE/node/'result.json';report=json.loads(path.read_bytes())
        if headers.metadata.sha(path.read_bytes())!=proof['stages'][node]['result_sha256'] or not report['complete']:
            raise ValueError('header report binding')
        if report['provenance']['commit']!=source['parent_header_commit'] or report['entry']!=entry:
            raise ValueError('frozen header version')
        for artifact in report['artifacts']:
            p=Path(artifact['path'])
            if p.stat().st_size!=artifact['size_bytes'] or headers.metadata.sha(p.read_bytes())!=artifact['sha256']:raise ValueError('header artifact changed')
        bindings.append(file_evidence(path,purpose='verified_source_header'))
    bindings.extend(source_bindings)
    prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':headers.metadata.sha(raw),
          'module_sha256':{p:headers.metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'argv':sys.argv,
          'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__}
    return cfg,prov,bindings


def timing_gate(diagnostic):
    """A frozen gross contradiction screen, never a clock accuracy certificate."""
    channels=diagnostic['pcm']['channels'];blocks=diagnostic['envelope']['blocks_60s_pair_stats']
    amplitude=all(x['rms']>1 and x['rail_fraction']<.01 for x in channels)
    distinct=not any(diagnostic['pcm']['exact_duplicate_flags'].values());pairs={}
    for name in ('ch0_ch1','ch0_ch2','ch1_ch2'):
        informative=[block[name]['best_lag'] for block in blocks if block[name]['best_lag']['valid'] and block[name]['best_lag']['score']>=.5]
        pairs[name]={'informative_blocks':len(informative),'sufficient_informative_blocks':len(informative)>=2,
                     'no_informative_gross_lag_contradiction':all(abs(x['lag_10ms_bins'])<=20 for x in informative)}
    eligible=amplitude and distinct and all(v['sufficient_informative_blocks'] and v['no_informative_gross_lag_contradiction'] for v in pairs.values())
    return {'amplitude_eligible':amplitude,'distinct_channels':distinct,'pairs':pairs,
            'coarse_source_consistency_eligible':eligible,'measured_sample_alignment_proven':False}


def source_url(cfg,node):
    return f"https://huggingface.co/datasets/huckiyang/DiPCo/resolve/{cfg['source']['mirror_commit']}/audio/dev/S02_{node}.CH1.wav?download=true"


def collect(cfg,prov,bindings,node,out,report):
    _,entry,_,_=headers.load(node);url=source_url(cfg,node)
    request=hf_range_to_file(urllib.request.build_opener(headers.NoRedirect()).open,url,44,5760043,entry['size_bytes'],out/'pcm.bin')
    report['request']=request;headers.metadata.archive.exclusive(out/'request.json',(json.dumps(request,sort_keys=True,indent=2)+'\n').encode())
    report.update(complete=request['complete'],waveform_samples_numerically_decoded=False,entry=entry)
    report['source_exposure']['original_Dev_S02_PCM_bytes_acquired']=request['size_bytes']>0
    if not request['complete']:raise ValueError('bounded transfer failed; partial body retained; no automatic retry')


def audit(cfg,prov,bindings,out,report):
    paths=[];stable=lambda p:{k:v for k,v in p.items() if k not in ('argv','git_status')}
    for node in NODES:
        folder=BASE/node;parent=folder/'result.json';record=json.loads(parent.read_bytes());body=folder/'pcm.bin'
        if (not record['complete'] or stable(record['provenance'])!=stable(prov) or record['stage']!=node
            or record['entry']['path']!=f'audio/dev/S02_{node}.CH1.wav'):raise ValueError('all three cached stages must share source/config/module provenance and node identity')
        for binding in record['artifacts']:
            p=Path(binding['path'])
            if p.is_symlink() or p.resolve().parent!=folder.resolve() or p.stat().st_size!=binding['size_bytes'] or headers.metadata.sha(p.read_bytes())!=binding['sha256']:
                raise ValueError('cached stage artifact changed')
        request=record['request']
        if (request!=json.loads((folder/'request.json').read_bytes()) or request['url']!=source_url(cfg,node) or not request['complete'] or request['status']!=206
            or request['range']!='bytes=44-5760043' or request['content_range']!='bytes 44-5760043/57618044'
            or request['content_length']!='5760000' or request['size_bytes']!=5760000
            or body.stat().st_size!=5760000 or headers.metadata.sha(body.read_bytes())!=request['sha256']):
            raise ValueError('complete exact-range body identity')
        paths.append(body)
        bindings.extend([file_evidence(parent,purpose='source_PCM_stage'),file_evidence(body,purpose='fixed_fit_PCM')])
    # Authenticate the entire three-node set before interpreting any PCM value.
    report['source_exposure']['original_Dev_S02_PCM_bytes_acquired']=True
    channels=[];report['decoded_nodes']=[]
    for node,path in zip(NODES,paths):
        channels.append(np.fromfile(path,dtype='<i2'));report['decoded_nodes'].append(node)
        report['waveform_samples_numerically_decoded']=True
    diagnostic=audit_mono_pcm16(np.column_stack(channels));gate=timing_gate(diagnostic)
    envelope=diagnostic['envelope'];frontend=diagnostic['shared_frontend']
    np.savez_compressed(out/'diagnostic.npz',rms_envelope=envelope.pop('rms'),log1p_envelope=envelope.pop('log1p'),features=frontend.pop('features'))
    report.update(complete=True,diagnostic=diagnostic,gate=gate,input_bindings=bindings,waveform_samples_numerically_decoded=True,
                  source_samples_decoded=3*SAMPLES,source_PCM_bytes=3*5760000,
                  scope='Same fixed FIT prefix; signal diagnostics and frontend only. Not an independent clock measurement, task performance, deployment cost or confirmation.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=(*NODES,'audit'));args=p.parse_args()
    cfg,prov,bindings=load();out=headers.metadata.output_guard(BASE/args.stage);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.signal-prefix-result.v1','stage':args.stage,'complete':False,'provenance':prov,'input_bindings':bindings,
            'source_exposure':{'original_Dev_S02_PCM_bytes_acquired':False,'fine_annotations_opened':False,
                               'internal_held_selection_S09_S10_values_opened':False,'other_original_Dev_S04_S05_values_opened':False,
                               'original_Eval_values_opened':False},'classification_or_policy_scores_computed':False}
    try:
        headers.metadata.archive.establish_resources();report['resources']=headers.metadata.archive.resource_gate()
        if args.stage in NODES:collect(cfg,prov,bindings,args.stage,out,report)
        else:audit(cfg,prov,bindings,out,report)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='fixed_fit_PCM_or_diagnostic') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    encoded=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(encoded)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('stage output cap')
    headers.metadata.archive.exclusive(out/'result.json',encoded)
    print(json.dumps({k:report.get(k) for k in ('stage','complete','gate','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
