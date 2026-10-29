#!/usr/bin/env python3
"""Fixed 24-trial cohort: bounded pair ranges, CRC and two causal frontend paths."""
from __future__ import annotations
import argparse,hashlib,json,urllib.parse
from pathlib import Path
import numpy as np
import yaml
import audit_widar_headers as http
import replay_widar_frontend as proof
from autorole.data import widar_headers as zipcodec
from autorole.data.widar_frontend import all_windows,inflate_member,parse_stream,prefix_invariance
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/widar_perception_pilot_v1'
CONFIG=ROOT/'configs/tasks/widar_perception_pilot_v1.yaml';http.BASE=BASE
PARENT=ROOT/'outputs/p1r_activity/widar_user_archive_headers_v3'
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,message):
 if not ok:raise ValueError(message)
def binding(p,purpose):return file_evidence(Path(p),purpose=purpose)
def config():
 head,_=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
 require(cfg['schema']=='autorole.widar-perception-pilot.v1','config schema')
 require(sha(ROOT/cfg['source']['retained_directory'])==cfg['source']['directory_sha256'],'directory SHA before metadata parse')
 for field in ('retained_archive','retained_catalog','filename_definition'):
  require(sha(ROOT/cfg['source'][field])==cfg['source'][field+'_sha256'],'pinned source metadata '+field)
 require(sha(ROOT/cfg['parent']['result'])==cfg['parent']['sha256'],'parent report SHA')
 require(sha(ROOT/cfg['frontend']['frozen_operator'])==cfg['frontend']['operator_sha256'],'feature operator design unchanged')
 return cfg
def request(cfg,label,url,**kwargs):
 return http.fetch(label,url,max_requests=cfg['resources']['maximum_network_requests'],
 total_cap=cfg['resources']['maximum_network_body_bytes'],**kwargs)
def catalog(cfg):
 old=load(PARENT/'catalog/result.json');archive=load(PARENT/'archive/result.json')
 rows=zipcodec.parse_directory((ROOT/cfg['source']['retained_directory']).read_bytes(),old['locator'],archive['size_bytes'])
 byname={r['name']:r for r in rows};offsets=sorted(r['local_offset'] for r in rows)+[old['locator']['offset']]
 nextoff={a:b for a,b in zip(offsets,offsets[1:])};members=[]
 for g in cfg['source']['gestures']:
  for d in cfg['source']['repetitions']:
   for rx in cfg['source']['receivers']:
    name=cfg['source']['names'].format(gesture=g,repetition=d,receiver=rx)
    require(name in byname,'fixed member absent '+name);entry=dict(byname[name]);entry['next_local_offset']=nextoff[entry['local_offset']]
    require(entry['flags']==0 and entry['method']==8 and 0<entry['uncompressed_size']<=cfg['resources']['maximum_expanded_member_bytes'],'bounded unencrypted member')
    members.append(dict(gesture=g,repetition=d,receiver=rx,trial_id=f'g{g:02d}_d{d:02d}',
      split='FIT' if d in cfg['split']['FIT_repetitions'] else 'DEV',entry=entry))
 require(len(members)==48,'48 fixed members')
 return dict(members=members,metadata_only=True,compressed_bytes=sum(m['entry']['compressed_size'] for m in members),
  uncompressed_bytes=sum(m['entry']['uncompressed_size'] for m in members),source_binding=binding(ROOT/cfg['source']['retained_directory'],'retained ZIP directory'))
def archive(cfg):
 old=load(ROOT/cfg['source']['retained_archive']);path=cfg['source']['archive_path']
 url=http.HOST+f'/d/{http.TOKEN}/files/?p='+urllib.parse.quote(path,safe='')+'&dl=1'
 info,_=request(cfg,'archive_link',url,redirect=True,redirect_suffix='/user1.zip')
 target=info.get('redirect_location','');p=urllib.parse.urlsplit(target)
 require(info.get('status')==302 and p.scheme=='https' and p.hostname=='cloud.tsinghua.edu.cn' and p.path.endswith('/user1.zip'),'exact same archive redirect')
 info,_=request(cfg,'archive_HEAD',target,method='HEAD')
 require(int(info['headers'].get('content-length',0))==old['size_bytes']==cfg['source']['archive_size_bytes'],'same archive size')
 require(info['headers'].get(old['identity_header'])==old['identity_value'],'same archive response identity')
 return dict(url=target,size_bytes=old['size_bytes'],identity_header=old['identity_header'],identity_value=old['identity_value'],source_path=path)
def member_arrays(cfg,row,compressed,source_bindings,out):
 entry=row['entry'];digest=hashlib.sha256(compressed).hexdigest();cap=cfg['frontend']['explicit_member_cap_bytes']
 raw=inflate_member(compressed,entry,digest,max_bytes=cap);stream=parse_stream(raw,max_bytes=cap)
 arrays,jobs=all_windows(stream);require(len(jobs)>=4,'member lacks four closed windows; fail whole cohort, never drop')
 causal=prefix_invariance(stream,arrays['window_ends_us'],jobs)
 independently_inflated=proof.inflate(compressed,entry,max_bytes=cap);require(independently_inflated==raw,'independent full CRC bytes')
 canonical,headers,times=proof.decode(independently_inflated);other=proof.frontend(canonical,headers,times)
 own=dict(canonical_i8=canonical,headers=headers,elapsed_us=times,window_ends_us=other[0],cheap_i32=other[1],heavy_i8=other[2],power15=other[3],grid_indices=other[4],grid_valid=other[5])
 flags={};maxdiff=float(np.max(np.abs(arrays['power15']-own['power15'])))
 for key,value in own.items():
  require(value.shape==arrays[key].shape and value.dtype==arrays[key].dtype,'array shape/dtype '+key)
  require(maxdiff<=1e-10 if key=='power15' else np.array_equal(value,arrays[key]),'independent array '+key);flags[key]=True
 counts={};seen=set();duplicates=0
 for job in jobs:
  for key,value in job['counts'].items():
   if key!='FFT_length':counts[key]=counts.get(key,0)+value
  indices=job['packet_indices'].tolist();duplicates+=int(indices[0] in seen);seen.update(indices)
 independent=other[6]
 require(independent['heavy_jobs']==len(jobs) and independent['heavy_packet_decode_calls']==counts['packet_decode_calls']
  and independent['seed_duplicate_decode_calls']==duplicates and independent['direct_DFT60x128_calls']==counts['FFT_transforms'],'independent work counters')
 out.mkdir(parents=True,exist_ok=False);(out/'member.bin').write_bytes(raw);np.savez_compressed(out/'arrays.npz',**arrays)
 fullend=int(arrays['window_ends_us'][-1]);initial=int(np.count_nonzero(stream.elapsed_us==0));tail=int(np.count_nonzero(stream.elapsed_us>fullend))
 assigned=int(arrays['cheap_i32'][:,0].sum());require(initial+tail+assigned==len(headers),'all initial/current/tail records charged')
 result={k:v for k,v in row.items() if k!='entry'}
 result.update(complete=True,entry=entry,compressed_sha256=digest,full_DEFLATE_EOF_size_CRC=True,records=len(headers),windows=len(jobs),
  local_nominal_elapsed_us=int(times[-1]),arrays=binding(out/'arrays.npz','causal member arrays'),raw=binding(out/'member.bin','CRC checked expanded member'),
  source_bindings=source_bindings,independent_array_flags=flags,max_float_power_absdiff=maxdiff,independent_cost_flags_PASS=4,
  prefix_invariance=causal,work=dict(observed_logged_records=len(headers),logged_bytes=len(raw),initial_record_count=initial,
  terminal_partialwindow_records=tail,cheap_window_assigned_records=assigned,cheap_numeric_header_field_reads=6*len(headers),
  fullfile_audit_scalar_components=int(canonical.size),heavy_jobs=len(jobs),heavy_counts=counts,seed_redecode_calls=duplicates,
  max_raw_records_perjob=max(len(j['packet_indices']) for j in jobs),named_cheap_state_bytes_without_container_alignment=361,
  fixed_Hann_and_frequency_index_table_bytes=920,selected_rawbuffer_capacity_bytes=110080,
  named_working_array_bytes=jobs[0]['named_working_array_bytes'],audit_retained_array_nbytes=sum(a.nbytes for a in arrays.values()),
  arithmetic_counts_are_reference_formulas_not_machine_instructions=True))
 write_exclusive_json(out/'result.json',result);return result
def pair(cfg,g,d,out):
 cohort=load(BASE/'cohort/result.json')
 require(cohort['complete'] and cohort['config']['sha256']==sha(CONFIG)
  and cohort['members']==catalog(cfg)['members'],'exact frozen selector and pinned directory before payload request')
 selected=[m for m in cohort['members'] if m['gesture']==g and m['repetition']==d]
 require(len(selected)==2 and [m['receiver'] for m in selected]==[1,2],'exact pair roster')
 source=[];compressed={}
 if (g,d)==(1,1):
  for row in selected:
   rx=f"r{row['receiver']}";path=PARENT/f'http/{rx}_opaque_prefix/body';header=PARENT/f'members/{rx}/local_header.bin'
   zipcodec.validate_local(header.read_bytes(),row['entry']);compressed[row['receiver']]=path.read_bytes()
   source.append(binding(path,'already retained compressed member'));source.append(binding(header,'already verified local header'))
 else:
  a,b=[m['entry'] for m in selected];require(a['next_local_offset']==b['local_offset'],'adjacent exact r1r2 pair')
  start=a['local_offset'];end=b['next_local_offset']-1;archive=load(BASE/'archive/result.json')
  old=load(ROOT/cfg['source']['retained_archive']);link=load(BASE/'http/archive_link/result.json');head=load(BASE/'http/archive_HEAD/result.json')
  require(archive['complete'] and archive['config']['sha256']==sha(CONFIG) and archive['source_path']==cfg['source']['archive_path']
   and archive['url']==link['redirect_location']==head['url'] and link['complete'] and head['complete']
   and archive['size_bytes']==old['size_bytes'] and archive['identity_header']==old['identity_header']
   and archive['identity_value']==old['identity_value']==head['headers'][old['identity_header']],'bound current archive metadata')
  require(end-start+1<=cfg['resources']['maximum_pair_range_bytes'],'pair response cap')
  label=f'g{g:02d}_d{d:02d}_pair';_,body=request(cfg,label,archive['url'],cap=cfg['resources']['maximum_pair_range_bytes'],span=(start,end),archive=archive)
  source=[binding(BASE/f'http/{label}/body','fixed pair range'),binding(BASE/f'http/{label}/result.json','HTTP identity')]
  for row in selected:
   entry=row['entry'];local=entry['local_offset']-start;length=zipcodec.local_header_length(body[local:local+30])
   size=zipcodec.validate_local(body[local:local+length],entry);payload=zipcodec.selected_payload_start(entry,size,entry['next_local_offset'])
   compressed[row['receiver']]=body[payload-start:payload-start+entry['compressed_size']]
 members=[member_arrays(cfg,row,compressed[row['receiver']],source,out/f"r{row['receiver']}") for row in selected]
 return dict(members=members,source_bindings=source,new_requests=0 if (g,d)==(1,1) else 1)
def collect(cfg):
 cohort=load(BASE/'cohort/result.json')['members'];require(cohort==catalog(cfg)['members'],'exact frozen cohort before collection')
 members=[];bindings=[]
 for g in cfg['source']['gestures']:
  for d in cfg['source']['repetitions']:
   path=BASE/f'pairs/g{g:02d}_d{d:02d}/result.json';r=load(path);require(r['complete'] and r['config']['sha256']==sha(CONFIG),'every fixed pair complete and same config')
   members.extend(r['members']);bindings.append(binding(path,'complete fixed pair'))
 require([(m['gesture'],m['repetition'],m['receiver']) for m in members]==[(m['gesture'],m['repetition'],m['receiver']) for m in cohort],'complete fixed cohort order')
 for m,expected in zip(members,cohort):
  require(all(m[k]==v for k,v in expected.items()),'exact entry name offset split and label before training manifest')
 for m in members:
  require(m['full_DEFLATE_EOF_size_CRC'] and all(m['independent_array_flags'].values()) and m['windows']>=4,'member admission')
  a=m['arrays'];p=Path(a['path']);require(p.stat().st_size==a['size_bytes'] and sha(p)==a['sha256'],'member array hash')
 return dict(members=members,input_bindings=bindings,whole_trials=24,DEV_whole_trials=12,DEV_node_trials=24,
  no_model_fit=True,no_native_commonclock_or_population_confirmation=True)
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=['catalog','archive','pair','collect']);ap.add_argument('gesture',type=int,nargs='?');ap.add_argument('repetition',type=int,nargs='?');a=ap.parse_args();cfg=config()
 name=f'pairs/g{a.gesture:02d}_d{a.repetition:02d}' if a.stage=='pair' else {'catalog':'cohort','collect':'prepare'}.get(a.stage,a.stage)
 out=BASE/name;out.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT)
 result=dict(schema='autorole.widar-perception-prepare.v1',complete=False,stage=a.stage,config=binding(CONFIG,'committed prospective design'),
  provenance=dict(commit=head,git_status=dirty.splitlines()))
 try:
  payload=pair(cfg,a.gesture,a.repetition,out) if a.stage=='pair' else {'catalog':catalog,'archive':archive,'collect':collect}[a.stage](cfg)
  result.update(payload,complete=True)
 except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
 require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())+len(json.dumps(result))<=8<<20,'derived stage cap')
 write_exclusive_json(out/'result.json',result);print(json.dumps({k:result.get(k) for k in ('complete','stage','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
