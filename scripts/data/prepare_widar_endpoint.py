#!/usr/bin/env python3
"""Prospective fixed endpoint: exact ranges, full CRC, bounded CSI prefix only."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import yaml
import prepare_widar_perception as source
import replay_widar_endpoint as proof
from autorole.data import widar_headers as zipcodec
from autorole.data.widar_frontend import (inflate_member,parse_stream,windows_through,
    cheap_window,heavy_window,prefix_invariance)
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/p1r_activity/widar_endpoint_v1'
CONFIG=ROOT/'configs/tasks/widar_endpoint_v1.yaml'
source.http.BASE=BASE
load=source.load;sha=source.sha;require=source.require;binding=source.binding

def config():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    require(cfg['schema']=='autorole.widar-endpoint.v1','endpoint schema')
    for field in ('retained_archive','retained_catalog','filename_definition'):
        require(sha(ROOT/cfg['source'][field])==cfg['source'][field+'_sha256'],'source metadata '+field)
    require(sha(ROOT/cfg['source']['retained_directory'])==cfg['source']['directory_sha256'],'directory SHA')
    require(sha(ROOT/cfg['parent']['result'])==cfg['parent']['sha256'],'parent SHA')
    require(sha(ROOT/cfg['frontend']['frozen_operator'])==cfg['frontend']['operator_sha256'],'operator SHA')
    return cfg

def catalog(cfg):
    # Reuse the original authenticated directory selector, without its old split.
    selector={**cfg,'split':{'FIT_repetitions':[]}}
    result=source.catalog(selector)
    for m in result['members']:m['split']='CHALLENGE'
    return result

def endpoint_arrays(stream,deadline):
    ends=windows_through(stream,deadline)
    jobs=[heavy_window(stream,int(t)) for t in ends]
    arrays=dict(canonical_i8=stream.canonical_i8,headers=stream.headers,elapsed_us=stream.elapsed_us,
        offsets=stream.offsets,window_ends_us=ends,
        cheap_i32=np.asarray([cheap_window(stream,int(t)) for t in ends],np.int32),
        heavy_i8=np.asarray([j['heavy_i8'] for j in jobs],np.int8),
        power15=np.asarray([j['power15'] for j in jobs],np.float64),
        grid_indices=np.asarray([j['grid_indices'] for j in jobs],np.int32),
        grid_valid=np.asarray([j['grid_valid'] for j in jobs],np.uint8))
    return arrays,jobs

def job_cost(jobs):
    counts={};seen=set();duplicates=0
    for job in jobs:
        for k,v in job['counts'].items():
            if k!='FFT_length':counts[k]=counts.get(k,0)+v
        indices=job['packet_indices'].tolist()
        duplicates+=int(indices[0] in seen);seen.update(indices)
    return dict(heavy_jobs=len(jobs),heavy_counts=counts,seed_redecode_calls=duplicates,
                max_raw_records_perjob=max(len(j['packet_indices']) for j in jobs))

def member_arrays(cfg,row,compressed,bindings,out):
    entry=row['entry'];digest=hashlib.sha256(compressed).hexdigest()
    raw=inflate_member(compressed,entry,digest,max_bytes=cfg['frontend']['explicit_member_cap_bytes'])
    stream=parse_stream(raw,max_bytes=cfg['frontend']['explicit_member_cap_bytes'],cutoff_us=cfg['frontend']['deadline_us'])
    arrays,jobs=endpoint_arrays(stream,cfg['frontend']['deadline_us'])
    require(len(jobs)==10,'all ten windows or fail whole challenge')
    causal=prefix_invariance(stream,arrays['window_ends_us'],jobs)
    independent=proof.prove_member(compressed,entry,arrays,jobs,cfg['frontend']['deadline_us'])
    # Execute only the four selected jobs afresh; earlier heavy values are absent.
    suffix=[heavy_window(stream,int(t)) for t in arrays['window_ends_us'][-4:]]
    for actual,expected in zip(suffix,jobs[-4:]):
        for k in ('heavy_i8','power15','grid_indices','grid_valid','packet_indices'):
            require(np.array_equal(actual[k],expected[k]),'static job dependency parity '+k)
    static=np.zeros_like(arrays['heavy_i8']);static[-4:]=np.asarray([j['heavy_i8'] for j in suffix])
    arrays['static_heavy_i8']=static
    out.mkdir(parents=True,exist_ok=False)
    (out/'member.bin').write_bytes(raw);np.savez_compressed(out/'arrays.npz',**arrays)
    counts=stream.canonical_i8.astype(np.int64);energy=(counts*counts).sum(axis=(1,2,3))
    initial=int(np.count_nonzero(stream.elapsed_us==0));assigned=int(arrays['cheap_i32'][:,0].sum())
    require(initial+assigned==len(counts),'all prefix records charged')
    work=dict(observed_logged_records=len(counts),logged_prefix_bytes=len(stream.raw),initial_record_count=initial,
        cheap_numeric_header_field_reads=6*len(counts),cheap_window_assigned_records=assigned,
        zero_energy_prefix_packets=int((energy==0).sum()),positive_energy_prefix_packets=int((energy>0).sum()),
        audit_prefix_scalar_components=int(counts.size),legacy=job_cost(jobs),static_endpoint=job_cost(suffix),
        cheap_endpoint=dict(heavy_jobs=0,head_calls=1),legacy_head_calls=7,static_head_calls=1,
        named_cheap_state_bytes_without_container_alignment=361,reference_payload_bytes=20,
        history_payload_bytes=dict(cheap=208,full=272),fixed_Hann_and_frequency_index_table_bytes=920,
        selected_rawbuffer_capacity_bytes=110080,opaque_seed_bytes=215,
        named_working_array_bytes=jobs[0]['named_working_array_bytes'],
        audit_retained_array_nbytes=sum(a.nbytes for a in arrays.values()),
        reference_operations_not_machine_instructions=True,physical_energy_radio_latency_RAM_UNKNOWN=True)
    result={k:v for k,v in row.items() if k!='entry'}
    result.update(complete=True,entry=entry,compressed_sha256=digest,full_DEFLATE_EOF_size_CRC=True,
        records=len(counts),windows=10,local_nominal_last_retained_us=int(stream.elapsed_us[-1]),
        numeric_CSI_after_endpoint_decoded=False,coverage_exact_endpoint=stream.coverage_exact_endpoint,
        coverage_first_later_header=stream.coverage_first_later_header,
        arrays=binding(out/'arrays.npz','bounded prefix arrays'),raw=binding(out/'member.bin','CRC checked full member'),
        source_bindings=bindings,independent=independent,prefix_invariance=causal,
        static_job_dependency_parity=True,work=work)
    write_exclusive_json(out/'result.json',result);return result

def pair(cfg,g,d,out):
    cohort=load(BASE/'cohort/result.json')
    require(cohort['complete'] and cohort['config']['sha256']==sha(CONFIG)
            and cohort['members']==catalog(cfg)['members'],'frozen selector before request')
    selected=[m for m in cohort['members'] if (m['gesture'],m['repetition'])==(g,d)]
    require(len(selected)==2 and [m['receiver'] for m in selected]==[1,2],'exact pair roster')
    a,b=[m['entry'] for m in selected];require(a['next_local_offset']==b['local_offset'],'adjacent pair')
    archive=load(BASE/'archive/result.json');old=load(ROOT/cfg['source']['retained_archive'])
    link=load(BASE/'http/archive_link/result.json');head=load(BASE/'http/archive_HEAD/result.json')
    require(archive['complete'] and archive['config']['sha256']==sha(CONFIG)
        and archive['source_path']==cfg['source']['archive_path']
        and archive['url']==link['redirect_location']==head['url'] and link['complete'] and head['complete']
        and archive['size_bytes']==old['size_bytes'] and archive['identity_header']==old['identity_header']
        and archive['identity_value']==old['identity_value']==head['headers'][old['identity_header']],'same archive identity')
    start=a['local_offset'];end=b['next_local_offset']-1
    require(end-start+1<=cfg['resources']['maximum_pair_range_bytes'],'bounded pair range')
    label=f'g{g:02d}_d{d:02d}_pair'
    _,body=source.request(cfg,label,archive['url'],cap=cfg['resources']['maximum_pair_range_bytes'],span=(start,end),archive=archive)
    bindings=[binding(BASE/f'http/{label}/body','exact pair range'),binding(BASE/f'http/{label}/result.json','HTTP identity')]
    members=[]
    for row in selected:
        entry=row['entry'];local=entry['local_offset']-start
        length=zipcodec.local_header_length(body[local:local+30]);size=zipcodec.validate_local(body[local:local+length],entry)
        payload=zipcodec.selected_payload_start(entry,size,entry['next_local_offset'])
        blob=body[payload-start:payload-start+entry['compressed_size']]
        members.append(member_arrays(cfg,row,blob,bindings,out/f"r{row['receiver']}"))
    return dict(members=members,source_bindings=bindings,new_requests=1)

def collect(cfg):
    expected=catalog(cfg)['members'];members=[];bindings=[]
    for g in cfg['source']['gestures']:
        for d in cfg['source']['repetitions']:
            p=BASE/f'pairs/g{g:02d}_d{d:02d}/result.json';r=load(p)
            require(r['complete'] and r['config']['sha256']==sha(CONFIG),'complete exact pair')
            members.extend(r['members']);bindings.append(binding(p,'fixed pair complete'))
    require(len(members)==48,'all48members')
    for m,e in zip(members,expected):
        require(all(m[k]==v for k,v in e.items()),'exact member identity label offset split')
        require(m['complete'] and m['full_DEFLATE_EOF_size_CRC'] and m['static_job_dependency_parity'],'member admission')
        a=m['arrays'];require(sha(a['path'])==a['sha256'] and Path(a['path']).stat().st_size==a['size_bytes'],'array SHA')
    return dict(members=members,input_bindings=bindings,whole_trials=24,node_trials=48,
        no_model_fit=True,no_native_commonclock_or_population_confirmation=True)

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('catalog','archive','pair','collect'))
    ap.add_argument('gesture',type=int,nargs='?');ap.add_argument('repetition',type=int,nargs='?');a=ap.parse_args();cfg=config()
    name=f'pairs/g{a.gesture:02d}_d{a.repetition:02d}' if a.stage=='pair' else {'catalog':'cohort','collect':'prepare'}.get(a.stage,a.stage)
    out=BASE/name;out.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT)
    result=dict(schema='autorole.widar-endpoint-prepare.v1',complete=False,stage=a.stage,
        config=binding(CONFIG,'frozen prospective challenge'),provenance=dict(commit=head,git_status=dirty.splitlines()))
    try:
        payload=pair(cfg,a.gesture,a.repetition,out) if a.stage=='pair' else {'catalog':catalog,'archive':source.archive,'collect':collect}[a.stage](cfg)
        result.update(payload,complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())+len(json.dumps(result))<=8<<20,'stage cap')
    write_exclusive_json(out/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('complete','stage','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
