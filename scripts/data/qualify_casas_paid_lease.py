#!/usr/bin/env python3
"""Synthetic-only qualification of paid lease scheduling against frozen C sender state."""
from __future__ import annotations
import argparse, gzip, hashlib, json, resource, subprocess, tempfile, time
from pathlib import Path
import numpy as np
import casas_pendingrecord_c as cwire
import run_casas_pendingrecord as previous
from autorole.data.casas_paid_lease import LeaseNetwork
from autorole.data.casas_wire import decode_raw
from autorole.data.casas_context import receiver_features
from autorole.utils.provenance import repository_state
import replay_casas_local_observations as projection

ROOT=cwire.ROOT; CFILE=ROOT/'src/autorole/data/casas_pendingrecord.c'; SHA='683aa3ed65a490f9b22c1e2de4bfb886b3bc485fa91f828d940b4932e9218321'; N,W,T=31,30,187
OLD=b'{ uint8_t first = (uint8_t)((2u * (tick % NODES)) % NODES), second = (uint8_t)((2u * (tick % NODES) + 1u) % NODES), selected[2]; unsigned grant;'
def req(x,m):
 if not x:raise ValueError(m)
def sha(x):return hashlib.sha256(x if isinstance(x,bytes) else Path(x).read_bytes()).hexdigest()
def counts(offset):
 t=np.arange(T)[:,None];n=np.arange(N)[None];on=((t*17+n*29)%37==0).astype(np.uint16)*np.uint16(32);off=((t*13+n*7)%41==0).astype(np.uint16)*np.uint16(65535);on[5,2]=65535;off[9,8]=32;return on,off
def source(pair,mixed):
 raw=CFILE.read_bytes();req(sha(raw)==SHA and raw.count(OLD)==1,'frozen C')
 if mixed:
  decl=b'{ uint8_t first = (((relative - 1u) / 30u) % 2u) ? 2u : (uint8_t)((2u * (tick % NODES)) % NODES), second = (((relative - 1u) / 30u) % 2u) ? 8u : (uint8_t)((2u * (tick % NODES) + 1u) % NODES), selected[2]; unsigned grant;'
 else: decl=OLD if not pair else b'{ uint8_t first = 2u, second = 8u, selected[2]; unsigned grant;'
 raw=raw.replace(OLD,decl)
 if mixed:
  old=b'for (grant = 0; grant < 2; ++grant) {';new=b'for (grant = 0; grant < ((relative - 1u) % 30u == 0u ? 0u : 2u); ++grant) {';req(raw.count(old)==1,'grant');raw=raw.replace(old,new)
 return raw
def run_c(out,on,off,offset,pair,mixed):
 src=source(pair,mixed);(out/'generated.c').write_bytes(src);inp=np.empty((T,N,2),'<u2');inp[:,:,0],inp[:,:,1]=on,off;payload=inp.tobytes();(out/'stdin.u16le.gz').write_bytes(gzip.compress(payload,mtime=0))
 with tempfile.TemporaryDirectory() as td:
  exe=Path(td)/'q';cmd=['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror',str(out/'generated.c'),'-o',str(exe),'-DPENDING_RULE=0','-DSOURCE_TICK_OFFSET=%du'%offset]
  build=subprocess.run(cmd,capture_output=True,timeout=8);(out/'compiler.stderr.gz').write_bytes(gzip.compress(build.stderr,mtime=0))
  meta={'command':cmd,'build_returncode':build.returncode,'version':subprocess.run(['gcc','--version'],capture_output=True,timeout=8).stdout.decode(),'generated_sha256':sha(src),'stdin_sha256':sha(payload),'compiler_stderr_sha256':sha(build.stderr)}
  (out/'compiler.json').write_text(json.dumps(meta,sort_keys=True)+'\n');req(build.returncode==0,'gcc')
  meta['executable_sha256']=sha(exe.read_bytes());run=subprocess.run([str(exe)],input=payload,capture_output=True,timeout=8)
  (out/'stdout.records.gz').write_bytes(gzip.compress(run.stdout,mtime=0));(out/'runtime.stderr.gz').write_bytes(gzip.compress(run.stderr,mtime=0))
  meta.update(runtime_returncode=run.returncode,stdout_sha256=sha(run.stdout),runtime_stderr_sha256=sha(run.stderr));(out/'compiler.json').write_text(json.dumps(meta,sort_keys=True)+'\n');req(run.returncode==0,'C')
 return cwire.parse(run.stdout),meta
def oracle(jobs,offset):
 known=np.zeros((T,N),bool);on=np.zeros((T,N),np.uint16);off=on.copy();fields={k:np.zeros((T,N),d) for k,d in [('observed_on',np.uint16),('observed_off',np.uint16),('current_known',bool),('history_age_on',np.uint8),('history_age_off',np.uint8),('history_rolling_on',np.uint32),('history_rolling_off',np.uint32),('history_known_fraction',np.float32),('history_source_age',np.uint8)]};fields['context_cache']=np.full((T,N),255,np.uint8);fields['context_source_age']=np.full((T,N),30,np.uint8)
 by_tick={}
 for job in jobs: by_tick.setdefault(job[1],[]).append(job)
 for t in range(T):
  lo=max(0,t-29)
  for job in by_tick.get(offset+t,[]):
   n,delivery,blob=job[0],job[1],job[9];req(delivery==offset+t,'job time')
   if blob:
    pn,s,a,b=decode_raw(blob);req(pn==n and max(offset,delivery-29)<=s<=delivery,'raw');q=s-offset;known[q,n]=True;on[q,n],off[q,n]=a,b
   else:known[lo:t+1,n]=True
  k=known[lo:t+1];a,b=on[lo:t+1],off[lo:t+1];fields['current_known'][t]=known[t];fields['observed_on'][t]=on[t]*known[t];fields['observed_off'][t]=off[t]*known[t];fields['history_rolling_on'][t]=a.sum(0,dtype=np.uint32);fields['history_rolling_off'][t]=b.sum(0,dtype=np.uint32);fields['history_known_fraction'][t]=k.sum(0).astype(np.float32)/(t-lo+1)
  for key,v in [('on',a),('off',b)]:
   hit=k&(v>0);fields['history_age_'+key][t]=np.where(hit.any(0),np.argmax(hit[::-1],0),30)
 return fields
def case(out,offset,pair,mixed):
 on,off=counts(offset);(jobs,expired,final,nexttick),meta=run_c(out,on,off,offset,pair,mixed);net=LeaseNetwork((2,8),offset,paid=mixed,mode=1 if pair else 0);got=[];exp=[];snap=[];cost=[];controls=[]
 for t in range(T):
  mode=(t//30)%2 if mixed else None;r=net.step(on[t],off[t],**({'mode':mode} if mixed and t%30==0 else {}));got+=r['jobs'];exp+=r['expired'];snap.append(r['observation']);cost.append(r['costs']);controls.append(r['control'])
  expected=((31|((offset+t)<<5)|(mode<<37)).to_bytes(6,'little') if mixed and t%30==0 else b'')
  req(r['control']==expected,'independent control bit layout')
  raw=sum(len(j[9]) for j in r['jobs']);req(r['costs']['TX_bytes']==raw+len(expected) and r['costs']['RX_bytes']==raw+31*len(expected),'all wire costs')
  req(r['costs']['slot_tests']==sum(j[10] for j in r['jobs']) and r['costs']['expired_records']==len(r['expired']),'queue work costs')
  req(r['costs']['B12_overflows']==int(raw+len(expected)>12) and r['costs']['individual_recipient_B12_overflows']==int(max(raw,len(expected))>12),'escape overflow retention')
 req(got==jobs and exp==expired,'sender jobs/expiries')
 req(net.sender.snapshot()['final_bytes']==final and net.next_tick==nexttick,'sender final')
 want=oracle(jobs,offset);actual={k:np.concatenate([x[k] for x in snap]) for k in want};req(all(actual[k].dtype==want[k].dtype and np.array_equal(actual[k],want[k]) for k in want),'receiver oracle')
 req(np.array_equal(receiver_features(actual),projection.receiver_features(want)),'806 projection')
 np.savez_compressed(out/'receiver.npz',**actual)
 (out/'controls.gz').write_bytes(gzip.compress(b''.join(controls),mtime=0))
 (out/'costs.json.gz').write_bytes(gzip.compress(json.dumps(cost,sort_keys=True).encode(),mtime=0))
 boundary=[i for i in range(T) if mixed and i%30==0];req(all(cost[i]['control_TX_bytes']==6 and cost[i]['control_RX_bytes']==186 and cost[i]['data_queries']==0 for i in boundary),'control costs')
 return {'offset':offset,'pair':pair,'mixed_paid':mixed,'jobs':len(jobs),'expiries':len(expired),'next_tick':nexttick,'generated_sha256':meta['generated_sha256'],'all_sender_jobs_and_final_exact':True,'all_receiver_fields_and_806_exact':True,'control_boundaries':len(boundary),'raw_TX_bytes':sum(x['raw_TX_bytes'] for x in cost),'control_TX_bytes':sum(x['control_TX_bytes'] for x in cost),'control_RX_bytes':sum(x['control_RX_bytes'] for x in cost)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();previous.pilot.source.sources.headers.metadata.archive.establish_resources();gate=previous.pilot.source.sources.headers.metadata.archive.resource_gate();out=Path(a.output);req(not out.exists(),'append-only output');out.mkdir(parents=True);started=time.monotonic();rows=[]
 try:
  for offset in (43,86400):
   for name,pair,mixed in [('cyclic_unforced',False,False),('static_unforced',True,False),('mixed_paid',False,True)]:
    d=out/(str(offset)+'_'+name);d.mkdir();rows.append(case(d,offset,pair,mixed))
  head,dirty=repository_state(ROOT)
  result={'schema':'autorole.casas.paid-lease-synthetic-qualification.v1','complete':True,'resources':gate,'cases':rows,'template_sha256':SHA,'provenance':{'commit':head,'git_status':dirty.splitlines()},'source_sha256':{str(p):sha(ROOT/p) for p in ('scripts/data/qualify_casas_paid_lease.py','scripts/data/replay_casas_local_observations.py','scripts/data/casas_pendingrecord_c.py','src/autorole/data/casas_paid_lease.py','src/autorole/data/casas_lease_sender.py','src/autorole/data/casas_lease_receiver.py','src/autorole/data/casas_pendingrecord.c','src/autorole/data/casas_wire.py','src/autorole/data/casas_context.py')},'scope':'synthetic instrument qualification only; C has no control codec or deployment RAM claim'}
 except Exception as e:result={'schema':'autorole.casas.paid-lease-synthetic-qualification.v1','complete':False,'terminal_error':type(e).__name__+': '+str(e)}
 result.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);body=json.dumps(result,sort_keys=True,indent=2)+'\n';req(len(body.encode())+sum(x.stat().st_size for x in out.rglob('*') if x.is_file())<=8<<20,'cap');(out/'result.json').write_text(body);print(json.dumps({'complete':result['complete']}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
