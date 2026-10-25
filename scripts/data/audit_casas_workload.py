#!/usr/bin/env python3
"""FIT-only raw-event workload, without models or new source interpretation."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import yaml
import inspect_casas_source as metadata
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

ROOT=metadata.ROOT
CONFIG=ROOT/'configs/tasks/casas_activity_workload_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/casas_activity_workload_v1'
MODULES=('scripts/data/audit_casas_workload.py',*metadata.SOURCES)


def distribution(values, caps=(1,2,4)):
    """Exact integer histogram and nearest-rank quantiles, including zeros."""
    x=np.asarray(values)
    if x.ndim!=1 or not len(x) or x.dtype.kind not in 'iu' or np.any(x<0):
        raise ValueError('nonempty nonnegative integer vector required')
    ordered=np.sort(x);hist=np.bincount(x.astype(np.int64))
    return {'ticks':int(len(x)),'total':int(x.sum()),'mean':float(x.mean()),
            'histogram':{str(i):int(n) for i,n in enumerate(hist) if n},
            'quantile_method':'nearest_rank_ceil_p_times_n',
            **{name:int(ordered[max(0,int(np.ceil(p*len(x)))-1)]) for name,p in (('median',.5),('p95',.95),('p99',.99),('max',1.))},
            'report_caps':{str(k):{'overflow_ticks':int((x>k).sum()),'overflow_fraction':float((x>k).mean()),
                                  'excess_reports':int(np.maximum(x.astype(np.int64)-k,0).sum())} for k in caps}}


def summarize(on,off,mask,classes):
    if (on.shape!=off.shape or on.ndim!=2 or on.shape[1]!=31 or mask.shape!=(len(on),)
        or mask.dtype.kind!='b' or on.dtype.kind not in 'iu' or off.dtype.kind not in 'iu'
        or np.any(on<0) or np.any(off<0) or classes<2):raise ValueError('PIR array schema')
    counts=on.astype(np.int64)+off.astype(np.int64);active=(counts>0).sum(axis=1);on_active=(on>0).sum(axis=1)
    within=bool(np.max(on)<=65535 and np.max(off)<=65535)
    return {'populations':{name:{'raw_event_push_nodes':distribution(active[selected]),
                                'ON_event_nodes_descriptive_only':distribution(on_active[selected])}
                           for name,selected in (('all_ticks',slice(None)),('private_scored_ticks',mask))},
            'PIR_record_events':int(counts.sum()),'all_node_counter_prechecks':int(counts.size),
            'maximum_ON_count':int(on.max()),'maximum_OFF_count':int(off.max()),
            'observed_uint16_counter_pair_lossless':within,
            'fixed_uint16_counter_pair_range_future_data_not_guaranteed':True,
            'logical_payload':{'unit':'bytes_excluding_framing_security_control_liveness_and_retransmission',
                               'raw_counter_pair_with_node_id':5,'int8_class_scores_with_node_id':int(classes+1),
                               'raw_event_push_total':int(active.sum()*5) if within else None,
                               'two_nodes_per_tick_raw_total':int(len(on)*2*5) if within else None,
                               'two_nodes_per_tick_score_total':int(len(on)*2*(classes+1))},
            'quality_or_physical_cost_computed':False}


def main():
    head,dirty=repository_state(ROOT);cfgraw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(cfgraw)
    if cfg['schema']!='autorole.casas.activity-workload.v1' or cfg['status']!='frozen_fit_only_descriptive_cost_feasibility':
        raise ValueError('frozen workload scope required')
    out=metadata.output_guard(BASE/'audit');out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    result={'schema':'autorole.casas.activity-workload-result.v1','complete':False,
            'provenance':{'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),
                          'config_sha256':metadata.sha(cfgraw),'module_sha256':{p:metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},
                          'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__},
            'DEV_values_labels_or_other_source_opened':False,'source_GETs':False,'model_scores_computed':False}
    try:
        metadata.archive.establish_resources();result['resources']=metadata.archive.resource_gate()
        source=cfg['source'];inputs=[]
        for key in ('result','arrays'):
            p=ROOT/source[f'{key}_path'];body=p.read_bytes()
            if len(body)>8<<20 or metadata.sha(body)!=source[f'{key}_sha256']:raise ValueError('FIT input identity')
            inputs.append(file_evidence(p,purpose='frozen_fit_only_input'))
        prepared=json.loads((ROOT/source['result_path']).read_text())
        if not prepared['complete'] or not prepared['workload']['workload_eligible']:raise ValueError('ineligible prepared FIT')
        with np.load(ROOT/source['arrays_path'],allow_pickle=False) as data:
            if data['raw_counts'].shape!=(120960,31) or not np.array_equal(data['raw_counts'],data['on_counts']+data['off_counts']):raise ValueError('conservation/shape')
            summary=summarize(data['on_counts'],data['off_counts'],data['scored_mask'],len(data['vocabulary']))
        result.update(complete=True,workload=summary,input_bindings=inputs,interpretation=cfg['interpretation'])
    except Exception as error:result['terminal_error']=f'{type(error).__name__}: {error}'
    result.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25)
    if result['elapsed_seconds']>25:result.update(complete=False,terminal_error='StageBudgetExceeded')
    encoded=(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(encoded)>8<<20:raise ValueError('output budget')
    metadata.archive.exclusive(out/'result.json',encoded)
    print(json.dumps({k:result.get(k) for k in ('complete','workload','terminal_error')}))
    return 0 if result['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
