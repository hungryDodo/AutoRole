#!/usr/bin/env python3
"""FIT-only current-count and own-history wire feasibility; no target labels."""
from __future__ import annotations
import hashlib,json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import yaml
import audit_dipco_acoustic_proxy as sources
import audit_casas_workload as workload
from autorole.data.casas_wire import build_history,encode_raw,decode_raw,encode_history,decode_history
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=sources.ROOT
CONFIG=ROOT/'configs/tasks/casas_compact_wire_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/casas_compact_wire_v1'
MODULES=tuple(dict.fromkeys((*sources.MODULES,*workload.MODULES,'scripts/data/audit_casas_compact_wire.py','src/autorole/data/casas_wire.py')))

def req(ok,message):
    if not ok:raise ValueError(message)

def cyclic(tick):
    return tuple(sorted(((2*tick)%31,(2*tick+1)%31)))

def polling(ticks):
    mask=np.zeros((ticks,31),bool);row=np.arange(ticks)
    mask[row,(2*row)%31]=True;mask[row,(2*row+1)%31]=True
    return mask

def read_counters(path,shape=(120960,31),classes=11):
    with np.load(path,allow_pickle=False) as z:
        req({'on_counts','off_counts','raw_counts','scored_mask','vocabulary'}<=set(z.files),'FIT array schema')
        on=z['on_counts'].copy();off=z['off_counts'].copy();raw=z['raw_counts'].copy()
        scored=z['scored_mask'].copy();vocab=len(z['vocabulary'])
    req(on.shape==off.shape==raw.shape==shape and scored.shape==(shape[0],) and vocab==classes,'FIT array dimensions')
    req(on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and raw.dtype.kind in 'iu' and scored.dtype==bool,'FIT integer counts and private bool mask')
    req(np.all(on>=0) and np.all(off>=0) and np.all(raw>=0) and np.all(on<=65535) and np.all(off<=65535),'counter range')
    req(np.array_equal(raw.astype(np.uint64),on.astype(np.uint64)+off.astype(np.uint64)),'counter conservation')
    return on,off,raw,scored,vocab

def packet_stream(on,off,history,coordinates,is_history=False):
    pieces=[];offsets=[0];lengths=[];previous=-1
    for t,n in coordinates:
        t,n=int(t),int(n);req(0<=t<len(on) and 0<=n<31 and 31*t+n>previous,'ordered unique coordinates');previous=31*t+n
        values=(n,t,int(on[t,n]),int(off[t,n]))
        if is_history:
            values+=tuple(int(history[k][t,n]) for k in ('age_on','age_off','rolling_on','rolling_off'))
            packet=encode_history(*values);req(decode_history(packet)==values,'history packet decode')
        else:
            packet=encode_raw(*values);req(decode_raw(packet)==values,'raw packet decode')
        pieces.append(packet);offsets.append(offsets[-1]+len(packet));lengths.append(len(packet))
    return np.frombuffer(b''.join(pieces),np.uint8),np.asarray(offsets,np.uint32),np.asarray(lengths,np.uint8)

def reconstruct(on,off,stream,offsets,coordinates):
    got_on=np.zeros_like(on);got_off=np.zeros_like(off)
    req(len(offsets)==len(coordinates)+1 and offsets[0]==0 and offsets[-1]==len(stream),'stream offsets')
    for i,(t,n) in enumerate(coordinates):
        node,tick,a,b=decode_raw(bytes(stream[offsets[i]:offsets[i+1]]))
        req((node,tick)==(int(n),int(t)),'push packet coordinates');got_on[t,n]=a;got_off[t,n]=b
    return got_on,got_off

def synthetic_witness():
    on=np.zeros((2,31),np.uint16);off=on.copy();on[0,2]=1;other=np.zeros_like(on)
    h=build_history(on,off);z=build_history(other,off);coords=np.argwhere(polling(2))
    a=packet_stream(on,off,h,coords)[0];b=packet_stream(other,off,z,coords)[0]
    fulla=packet_stream(on,off,h,np.argwhere(on+off>0))[0]
    fullb=packet_stream(other,off,z,np.argwhere(other+off>0))[0]
    req(np.array_equal(a,b) and not np.array_equal(fulla,fullb),'conditional K2 witness paid streams')
    req(h['rolling_on'][1,2]==1 and z['rolling_on'][1,2]==0 and h['age_on'][1,2]==1 and z['age_on'][1,2]==30,'conditional witness distinct history')
    return {'paid_K2_raw_equal':True,'full_raw_push_different':True,'selected_tick':1,'selected_node':2,'hidden_event_tick':0,'local_age_on':[1,30],'local_rolling_on':[1,0],'scope':'synthetic representation gap only; no task prediction or training admission'}

def metric(values,caps,unit):
    result=workload.distribution(np.asarray(values,dtype=np.int64),caps)
    result['caps']=result.pop('report_caps');result['unit']=unit
    return result

def population_metrics(selected,raw_lengths,history_lengths,scored):
    count=selected.sum(1);raw=(selected*raw_lengths).sum(1);hist=(selected*history_lengths).sum(1)
    out={}
    for name,rows in (('all_ticks',slice(None)),('private_scored_ticks',scored)):
        out[name]={'reports':metric(count[rows],(1,2,4),'reports_per_tick'),
                   'raw_TX':metric(raw[rows],(6,12,24),'application_packet_bytes_per_tick'),
                   'history_TX':metric(hist[rows],(6,12,24),'application_packet_bytes_per_tick'),
                   'hypothetical_hard_TX':metric((6*count)[rows],(6,12,24),'application_packet_bytes_per_tick'),
                   'hypothetical_scores_TX':metric((16*count)[rows],(6,12,24),'application_packet_bytes_per_tick')}
    return out

def audit_arrays(on,off,raw,scored,vocab):
    old=workload.summarize(on,off,scored,vocab)
    h=build_history(on,off);push_mask=raw>0;poll_mask=polling(len(on))
    raw_lengths=np.where((on>=32)|(off>=32),9,6).astype(np.uint8)
    history_lengths=np.where((on>=32)|(off>=32)|(h['rolling_on']>=1024)|(h['rolling_off']>=1024),16,10).astype(np.uint8)
    arrays={**h,'cyclic_mask':poll_mask,'raw_lengths_all_cells':raw_lengths,'history_lengths_all_cells':history_lengths}
    streams={};costs={}
    for name,selected in (('push',push_mask),('poll',poll_mask)):
        coords=np.argwhere(selected);arrays[name+'_coordinates']=coords
        for kind,flag,length_grid in (('raw',False,raw_lengths),('history',True,history_lengths)):
            blob,offsets,lengths=packet_stream(on,off,h,coords,flag)
            req(np.array_equal(lengths,length_grid[selected]),'encoded and predicted lengths')
            key=name+'_'+kind;arrays[key+'_packets']=blob;arrays[key+'_offsets']=offsets;arrays[key+'_lengths']=lengths
            streams[key]={'reports':len(coords),'TX_bytes':len(blob),'RX_bytes':len(blob),'sha256':hashlib.sha256(blob.tobytes()).hexdigest(),
                          'length_distribution':metric(lengths,(6,12,24),'bytes_per_report')}
            costs[key]={'codec_encode_calls':len(coords),'codec_decode_calls':len(coords),'TX_bytes':len(blob),'RX_bytes':len(blob),
                        'all_counter_prechecks':int(on.size),'PIR_record_events':old['PIR_record_events'],
                        'edge_extra_history_updates':int(on.size) if flag else 0,
                        'edge_extra_history_scalar_proxy':20*int(on.size) if flag else 0,
                        'edge_array_payload_bytes':4185 if flag else 124}
    ron,rof=reconstruct(on,off,arrays['push_raw_packets'],arrays['push_raw_offsets'],arrays['push_coordinates'])
    req(np.array_equal(ron,on) and np.array_equal(rof,off),'full push reconstructed raw counts exact')
    rebuilt=build_history(ron,rof);req(all(np.array_equal(rebuilt[k],h[k]) for k in h),'full push six histories exact')
    costs['push_raw'].update(receiver_history_updates=int(on.size),receiver_history_scalar_proxy=20*int(on.size),receiver_history_array_payload_bytes=4185)
    for key in ('push_history','poll_raw','poll_history'):
        costs[key]['receiver_history_scope']='wire decoding only; downstream cache/readout not defined; no complete Pareto dominance claim'
    lower=build_history(on*poll_mask,off*poll_mask)
    arrays['observed_rolling_on_lower_bound']=lower['rolling_on'];arrays['observed_rolling_off_lower_bound']=lower['rolling_off']
    gap=(h['rolling_on']>lower['rolling_on'])|(h['rolling_off']>lower['rolling_off'])
    omission={'omitted_nonzero_node_ticks':int((push_mask&~poll_mask).sum()),'selected_reports_with_omitted_nonzero_history':int((gap&poll_mask).sum()),
              'scope':'offline auditor only; unselected values remain unobserved; lower bounds are not zero-filled observations'}
    populations={name:population_metrics(m,raw_lengths,history_lengths,scored) for name,m in (('event_push',push_mask),('cyclic_K2',poll_mask))}
    info={'parent_workload_reproduced':old,'classes':vocab,'node_ticks':int(on.size),'stream_summaries':streams,'populations':populations,'costs':costs,
          'full_push_raw_reconstruction_exact':True,'full_push_six_history_arrays_exact':True,'conditional_poll_witness':synthetic_witness(),
          'poll_omission':omission,'current_count_payload_opportunity':bool(np.any(raw_lengths>6)),
          'opportunity_scope':'payload per matched report only, all observed cells; hypothetical hard6B; not total-cost dominance',
          'history_packet_gap':'chosen encoding size only; no task value or training admission','classifiers_or_actors_admitted':False,
          'cost_scope':'logical counterfactual single encode/decode per report; extra audit verification calls excluded; no physical inference timing or complete Pareto comparison'}
    return info,arrays

def _verify_npz(cfg):
    item=cfg['source']['fit_arrays'];path=ROOT/item['path']
    req(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and hashlib.sha256(path.read_bytes()).hexdigest()==item['sha256'],'FIT NPZ binding')
    return path

def authenticate_legacy_reports(inputs):
    """Validate old flat and grouped CASAS edges without changing retained reports."""
    bound={};seen=set();reports={}
    def leaves(value):
        if isinstance(value,list):
            for item in value:yield from leaves(item)
        elif isinstance(value,dict):
            if 'path' in value and 'sha256' in value:yield value
            else:
                req(bool(value) and set(value)<={'report','artifacts'},'legacy binding group schema')
                for child in value.values():yield from leaves(child)
        else:raise ValueError('legacy binding schema')
    def bind(item):
        original=Path(item['path']);original=original if original.is_absolute() else ROOT/original
        path=original.resolve();req(path.is_file() and not original.is_symlink() and path.is_relative_to(ROOT),'safe cached evidence')
        size=path.stat().st_size;digest=hashlib.sha256(path.read_bytes()).hexdigest()
        req(digest==item['sha256'] and ('size_bytes' not in item or size==item['size_bytes']),'cached evidence SHA and stated size')
        if str(path) in bound:req(bound[str(path)]['sha256']==digest,'consistent source identity')
        else:bound[str(path)]=file_evidence(path,purpose='authenticated legacy CASAS edge')
        return path
    def walk(path):
        if path in seen:return
        seen.add(path);report=json.loads(path.read_text())
        for edge in leaves(report.get('input_bindings',[])+report.get('artifacts',[])):
            child=bind(edge)
            if child.name=='result.json' and ROOT/'outputs' in child.parents:walk(child)
    for name,item in inputs.items():
        path=bind(item);report=json.loads(path.read_text());req(report.get('complete') is True,'complete parent')
        walk(path);provenance=report.get('provenance',{})
        if 'module_sha256' in provenance:
            commit=provenance['commit'];req(len(commit)==40,'full parent commit')
            if 'config' in provenance:
                payload=subprocess.check_output(['git','show',f"{commit}:{provenance['config']}"],cwd=ROOT)
                req(hashlib.sha256(payload).hexdigest()==provenance['config_sha256'],'parent config pin')
            for module,digest in provenance['module_sha256'].items():
                payload=subprocess.check_output(['git','show',f'{commit}:{module}'],cwd=ROOT)
                req(hashlib.sha256(payload).hexdigest()==digest,'parent module pin')
        reports[name]=report
    return reports,list(bound.values())

def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    req(cfg['schema']=='autorole.casas.compact-wire.v1' and cfg['status']=='frozen_fit_only_compact_raw_and_local_history_feasibility','frozen scope')
    req(cfg['source']['expected_shape']==[120960,31] and cfg['source']['classes']==11 and cfg['history']['window_ticks']==30 and cfg['analysis']['report_caps_per_tick']==[1,2,4] and cfg['analysis']['wire_budgets_bytes_per_tick']==[6,12,24],'frozen design')
    req(cfg['costs']['history_scalar_proxy_per_node_tick']==20 and cfg['costs']['total31node_history_array_payload_bytes']==4185,'declared proxy and payload')
    parents,bindings=authenticate_legacy_reports(cfg['source']['reports']);path=_verify_npz(cfg);bindings.append(file_evidence(path,purpose='FIT counters and evaluator mask'))
    req(parents['fit']['workload']['workload_eligible'] and parents['workload_replay']['production_workload_comparison']['all_fields_match'],'eligible reproduced source')
    prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__,
          'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}
    return cfg,parents,bindings,prov,path

def main():
    cfg,parents,bindings,prov,path=load();out=sources.headers.metadata.output_guard(BASE/'audit');out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'schema':'autorole.casas.compact-wire-result.v1','complete':False,'provenance':prov,'input_bindings':bindings,
            'target_ids_or_DEV_numeric_arrays_loaded':False,'classifiers_or_actors_trained':False,'neural_quality_scores_or_physical_claims':False,'source_GETs_or_physical_operations':False}
    try:
        sources.headers.metadata.archive.establish_resources();report['resources']=sources.headers.metadata.archive.resource_gate()
        on,off,raw,scored,vocab=read_counters(path)
        info,arrays=audit_arrays(on,off,raw,scored,vocab)
        req(info['parent_workload_reproduced']==parents['workload']['workload'],'all historical workload fields reproduce')
        np.savez_compressed(out/'wire_private.npz',**arrays);report.update(complete=True,**info)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,
                  artifacts=[file_evidence(p,purpose='full compressed wire and history evidence') for p in sorted(out.iterdir()) if p.is_file()])
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    req(len(body)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'stage output cap')
    sources.headers.metadata.archive.exclusive(out/'result.json',body)
    print(json.dumps({'complete':report['complete'],'terminal_error':report.get('terminal_error'),'elapsed_seconds':report['elapsed_seconds']}))
    return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
