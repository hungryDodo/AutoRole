#!/usr/bin/env python3
"""Fit-only PIR count preparation; no developer/held data or policy scoring."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import subprocess
import sys
import time
import math

import numpy as np
import yaml
import collect_casas_clock as clock
from autorole.data.casas_activity import PIR_IDS,prepare_fit
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=clock.ROOT
CONFIG=ROOT/'configs/tasks/casas_activity_fit_prepare_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/casas_activity_fit_prepare_v1'
ARRAYS=('on_counts','off_counts','raw_counts','target_ids','scored_mask')
MODULES=(*clock.MODULES,'src/autorole/data/casas_activity.py','scripts/data/prepare_casas_activity.py')


def bound(binding):
    return json.loads(clock.blob(binding['path'],binding['sha256'],cap=8<<20))


def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.casas.activity-fit-prepare.v1' or cfg['status']!='frozen_fit_only_no_development_values_or_labels':
        raise ValueError('unfrozen fit-only protocol')
    parent=bound(cfg['source']['clock']);proof=bound(cfg['source']['independent_clock']);exposure=bound(cfg['source']['exposure_note'])
    if not parent['complete'] or not parent['whole_member_CRC_verified'] or not proof['complete'] or not exposure['complete']:
        raise ValueError('source authentication/proof/exposure incomplete')
    if parent['provenance']['commit']!=cfg['source']['parent_clock_commit'] or parent['provenance']['config_sha256']!=cfg['source']['parent_clock_config_sha256'] or parent['raw_sha256']!=cfg['source']['raw_member_sha256']:
        raise ValueError('frozen parent identity')
    if cfg['source']['fit_dates']!=parent['clock']['selected']['fit_dates'] or len(cfg['source']['fit_dates'])!=14 or cfg['source']['PIR_ids']!='M001_through_M031_exact':
        raise ValueError('exact fit date/PIR boundary')
    if cfg['task']['bin_seconds']!=10 or cfg['task']['bins_per_day']!=8640 or cfg['task']['maximum_classes']!=32:
        raise ValueError('fixed task frame/class boundary')
    # The recorded parent is an immutable launch, not the current reader.
    # Verify its source blobs even if a helper has since been retired.
    for path,sha in parent['provenance']['module_sha256'].items():
        blob=subprocess.check_output(['git','show',f"{cfg['source']['parent_clock_commit']}:{path}"],cwd=ROOT)
        if clock.metadata.sha(blob)!=sha:
            raise ValueError('parent source version changed')
    oldraw=committed_bytes(clock.CONFIG,ROOT,cfg['source']['parent_clock_commit'])
    if clock.metadata.sha(oldraw)!=cfg['source']['parent_clock_config_sha256']:raise ValueError('parent config bytes')
    provenance={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':clock.metadata.sha(raw),
                'module_sha256':{path:clock.metadata.sha(committed_bytes(ROOT/path,ROOT,head)) for path in MODULES},'argv':sys.argv,
                'runtime':{'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__}}
    return cfg,provenance,parent,yaml.safe_load(oldraw)


def authenticated_raw(parent,oldcfg):
    prov=parent['provenance'];start,header=clock.header_cache(oldcfg,prov);entry=oldcfg['source']['member']
    part_count=math.ceil(entry['compressed_size']/clock.PART);parts=[];bindings=[header]
    for batch in range(math.ceil(part_count/2)):
        report,folder=clock.successful(f'batch_{batch}',prov)
        for part in range(2*batch,min(2*batch+2,part_count)):
            begin=start+part*clock.PART;end=min(begin+clock.PART,start+entry['compressed_size'])-1
            parts.append(clock.retained_range(report,folder,f'part_{part}',begin,end,clock.PART))
        bindings.append(file_evidence(folder/'result.json',purpose='authenticated_source_parts'))
    compressed=b''.join(parts)
    if clock.metadata.sha(compressed)!=parent['compressed_sha256']:raise ValueError('complete compressed SHA')
    raw=clock.decode_member(compressed,entry)
    if clock.metadata.sha(raw)!=parent['raw_sha256']:raise ValueError('raw member SHA before activity fields')
    return raw,bindings


def main():
    cfg,provenance,parent,oldcfg=load();out=BASE/'fit';out=clock.metadata.output_guard(out);out.mkdir(parents=True,exist_ok=False)
    start=time.monotonic();report={'schema':'autorole.casas.activity-fit-prepared.v1','complete':False,'provenance':provenance,
        'development_values_or_fine_annotation_suffixes_opened':False,'source_GETs':False,'policy_scores_computed':False,
        'scope':'Provided-annotation onset class at fixed10second interval close; observation wait up to10source seconds plus compute; not continuous activity, onset detection or physical ground truth.'}
    try:
        clock.metadata.archive.establish_resources();report['resources']=clock.metadata.archive.resource_gate()
        raw,bindings=authenticated_raw(parent,oldcfg)
        data=prepare_fit(raw,cfg['source']['fit_dates'],bin_seconds=cfg['task']['bin_seconds'])
        if not np.array_equal(data['raw_counts'],data['on_counts']+data['off_counts']) and data['unsupported_PIR_messages']==0:
            raise ValueError('PIR count conservation')
        np.savez_compressed(out/'fit.npz',**{name:data[name] for name in ARRAYS},
                            vocabulary=np.array(data['vocabulary'],dtype='<U64'),PIR_ids=np.array(PIR_IDS),dates=np.array(cfg['source']['fit_dates']))
        summary={k:v for k,v in data.items() if k not in ARRAYS}
        report.update(complete=True,workload=summary,fit_dates=cfg['source']['fit_dates'],PIR_ids=list(PIR_IDS),
                      input_bindings=[cfg['source']['clock'],cfg['source']['independent_clock'],cfg['source']['exposure_note'],*bindings],
                      teacher_preparation_scope='All31 FIT PIR records and fixed-interval report/query counts disclosed; no true labels are legal online observations.')
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='fit_only_activity') for p in out.iterdir() if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    encoded=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(encoded)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('stage output cap')
    clock.metadata.archive.exclusive(out/'result.json',encoded)
    print(json.dumps({'complete':report['complete'],'workload_eligible':report.get('workload',{}).get('workload_eligible'),'error':report.get('terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
