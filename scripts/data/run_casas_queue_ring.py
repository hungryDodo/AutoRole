#!/usr/bin/env python3
"""Bounded C11 queue-ring qualification against frozen FIFO/LIFO traces."""
from __future__ import annotations
import argparse, gzip, hashlib, json, os, resource, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
import yaml
import run_casas_local_history as pilot
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT=pilot.ROOT;BASE=ROOT/'outputs/p1r_activity/casas_queue_ring_v1';CONFIG=ROOT/'configs/tasks/casas_queue_ring_v1.yaml';CFILE=ROOT/'src/autorole/data/casas_queue.c';N,W=31,30
def req(x,m):
 if not x:raise ValueError(m)
def sha(x):
 h=hashlib.sha256();data=Path(x).read_bytes() if isinstance(x,(str,Path)) else x;h.update(data);return h.hexdigest()
def u16(b,o):return int.from_bytes(b[o:o+2],'little')
def u32(b,o):return int.from_bytes(b[o:o+4],'little')
def raw(node,tick,on,off):
 e=on>=32 or off>=32;v=node|(tick<<5)|(int(e)<<37)|(on<<38)|(off<<(54 if e else 43));return v.to_bytes(9 if e else 6,'little')
def decode_raw(b):
 v=int.from_bytes(b,'little');n=v&31;t=(v>>5)&(2**32-1);e=(v>>37)&1;bits=70 if e else 48;req(n<N and len(b)==(9 if e else 6) and v>>bits==0,'raw header/padding');a=(v>>38)&(65535 if e else 31);d=(v>>(54 if e else 43))&(65535 if e else 31);req(bool(e)==(a>=32 or d>=32),'raw canonical');return n,t,a,d
def parse(data):
 p=0;jobs=[];expired=[];final=None
 while p<len(data):
  kind=data[p];p+=1
  if kind==1:
   req(p+13<=len(data),'expiry truncation');expired.append((data[p],u32(data,p+1),u16(data,p+5),u16(data,p+7),u32(data,p+9)));p+=13
  elif kind==0:
   req(p+24<=len(data),'job truncation');n=data[p];tick=u32(data,p+1);on=u16(data,p+5);off=u16(data,p+7);ao=data[p+9];af=data[p+10];so=u32(data,p+11);sf=u32(data,p+15);pending=u32(data,p+19);size=data[p+23];p+=24;req(size in (0,6,9) and p+size<=len(data),'job packet');blob=data[p:p+size];p+=size;jobs.append((n,tick,on,off,ao,af,so,sf,pending,blob))
  elif kind==2:
   req(final is None and p+N*139+4==len(data),'final truncation');final=data[p:p+N*139];next_tick=u32(data,p+N*139);p=len(data)
  else:raise ValueError('record type')
 req(final is not None,'missing final');return jobs,expired,final,next_tick
def mask(ticks,offset):
 m=np.zeros((ticks,N),bool);r=np.arange(ticks);m[r,2*(r+offset)%N]=True;m[r,(2*(r+offset)+1)%N]=True;return m
def final_bytes(state):
 out=bytearray()
 for s in state:
  for x in (s['on'],s['off']):out+=int(x).to_bytes(2,'little')
  for key,width in (('ron',2),('rof',2)):
   for x in s[key]:out+=int(x).to_bytes(width,'little')
  for x in (s['so'],s['sf']):out+=int(x).to_bytes(4,'little')
  out+=bytes((s['ao'],s['af'],s['idx']))+int(s['pending']).to_bytes(4,'little')
 return bytes(out)
def source(path,split):
 a,b=(0,86400) if split=='train' else (86400,120960)
 with np.load(path,allow_pickle=False) as z:on=z['on_counts'][a:b].copy();off=z['off_counts'][a:b].copy()
 req(on.shape==off.shape==(b-a,N) and on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and np.all(on>=0) and np.all(off>=0) and np.all(on<=65535) and np.all(off<=65535),'counter source');return on.astype(np.uint16),off.astype(np.uint16),a
def refs(policy,split):
 stage=('receiver_' if split=='train' else 'assess_')+policy;r,b=pilot.prior(stage);p=pilot.BASE/stage/'trace.npz'
 with np.load(p,allow_pickle=False) as z:req({'wire','offsets','coords','source_ticks','expired_records'}<=set(z.files),'reference fields');v={k:z[k].copy() for k in ('wire','offsets','coords','source_ticks','expired_records')}
 return r,b,p,v
def run_c(on,off,policy,offset,out):
 with tempfile.TemporaryDirectory() as td:
  exe=Path(td)/'queue';cmd=['gcc','-std=c11','-O2','-Wall','-Wextra','-Werror',str(CFILE),'-o',str(exe),'-DQUEUE_LIFO='+str(int(policy=='lifo')),'-DSOURCE_TICK_OFFSET='+str(offset)+'u']
  build=subprocess.run(cmd,capture_output=True,text=True,timeout=8);req(build.returncode==0,'C compile '+build.stderr);version=subprocess.run(['gcc','--version'],capture_output=True,text=True,timeout=8).stdout
  layout=subprocess.run([str(exe),'--layout'],capture_output=True,text=True,timeout=8);req(layout.returncode==0,'layout');layout=json.loads(layout.stdout)
  req(layout['node_payload_bytes']==139 and layout['charged_payload_bytes']==143 and layout['charged_host_bytes']<=247,'layout allowance')
  inter=np.empty((len(on),N,2),'<u2');inter[:,:,0]=on;inter[:,:,1]=off;payload=inter.tobytes();proc=subprocess.run([str(exe)],input=payload,capture_output=True,timeout=8);req(proc.returncode==0,'C execution '+proc.stderr.decode(errors='replace'));exe_sha=sha(exe)
  (out/'stdin.u16le.gz').write_bytes(gzip.compress(payload,mtime=0));(out/'stdout.records.gz').write_bytes(gzip.compress(proc.stdout,mtime=0));(out/'compiler.stderr.gz').write_bytes(gzip.compress(build.stderr.encode(),mtime=0))
 return proc.stdout,layout,{'stdin_sha256':sha(payload),'stdout_sha256':sha(proc.stdout),'compiler_stderr_sha256':sha(build.stderr.encode()),'compiler_command':cmd,'compiler_version':version,'executable_sha256':exe_sha}
def verify(on,off,offset,policy,records,reference):
 jobs,expired,final,next_tick=parse(records);ticks=len(on);m=mask(ticks,offset);req(len(jobs)==2*ticks and next_tick==offset+ticks,'job clock')
 c=np.cumsum(on,dtype=np.uint64,axis=0);so=(c-np.vstack((np.zeros((W,N),np.uint64),c[:-W]))[:ticks]).astype(np.uint32);c=np.cumsum(off,dtype=np.uint64,axis=0);sf=(c-np.vstack((np.zeros((W,N),np.uint64),c[:-W]))[:ticks]).astype(np.uint32);rows=np.arange(ticks)[:,None];ao=np.minimum(rows-np.maximum.accumulate(np.where(on>0,rows,-W),axis=0),W).astype(np.uint8);af=np.minimum(rows-np.maximum.accumulate(np.where(off>0,rows,-W),axis=0),W).astype(np.uint8)
 packet={}
 for i,(d,n) in enumerate(reference['coords']):
  blob=bytes(reference['wire'][reference['offsets'][i]:reference['offsets'][i+1]]);req(decode_raw(blob)[1]==int(reference['source_ticks'][i]),'reference source clock');key=(int(d),int(n));req(key not in packet,'duplicate reference packet');packet[key]=blob
 sets=[set() for _ in range(N)];ji=ei=search=0;seen=[]
 for t in range(ticks):
  tick=offset+t;old=t-W
  if old>=0:
   for n in range(N):
    if old in sets[n]:
     want=(n,offset+old,int(on[old,n]),int(off[old,n]),tick);req(ei<len(expired) and expired[ei]==want,'expiry');seen.append(want);ei+=1;sets[n].remove(old)
  for n in range(N):
   if on[t,n] or off[t,n]:sets[n].add(t)
  for n in sorted(np.flatnonzero(m[t]).tolist()):
   choices=sets[n];source=(max(choices) if policy=='lifo' else min(choices)) if choices else None;blob=b''
   if source is not None:
    age=t-source;search+=age+1 if policy=='lifo' else W-age;blob=raw(n,offset+source,int(on[source,n]),int(off[source,n]));choices.remove(source)
   pending=sum(1<<(s%W) for s in choices);got=jobs[ji];ji+=1;req(got[:9]==(n,tick,int(on[t,n]),int(off[t,n]),int(ao[t,n]),int(af[t,n]),int(so[t,n]),int(sf[t,n]),pending) and got[9]==blob,'independent H30/job')
   req(blob==packet.get((t,n),b''),'reference packet keyed')
 req(ji==len(jobs) and ei==len(expired),'record exhaustion');refexp=[(int(x[1]),int(x[0]),int(x[2]),int(x[3]),offset+int(x[4])) for x in reference['expired_records']];req(refexp==seen,'reference expiries')
 state=[];start=max(0,ticks-W)
 for n in range(N):
  ron=[0]*W;rof=[0]*W
  for s in range(start,ticks):ron[s%W]=int(on[s,n]);rof[s%W]=int(off[s,n])
  state.append({'on':int(on[-1,n]),'off':int(off[-1,n]),'ron':ron,'rof':rof,'so':int(so[-1,n]),'sf':int(sf[-1,n]),'ao':int(ao[-1,n]),'af':int(af[-1,n]),'idx':ticks%W,'pending':sum(1<<(s%W) for s in sets[n])})
 req(final==final_bytes(state),'independent final rings');remaining=sorted((n,offset+s,int(on[s,n]),int(off[s,n])) for n in range(N) for s in sets[n]);req(all(start<=s-offset<ticks and (a or b) for _,s,a,b in remaining),'unexpired mask');canonical=sha(b''.join(packet[k] for k in sorted(packet)));actual=sha(b''.join(j[9] for j in jobs if j[9]));req(canonical==actual,'canonical delivery packet SHA');return {'jobs':len(jobs),'expiries':len(expired),'delivered_packets':sum(bool(j[9]) for j in jobs),'pending_bit_searches':search,'remaining_unexpired_records':len(remaining),'remaining_unexpired_sha256':sha(json.dumps(remaining,separators=(',',':')).encode()),'canonical_delivery_sha256':actual}
def main():
 p=argparse.ArgumentParser();p.add_argument('--policy',choices=('fifo','lifo'),required=True);p.add_argument('--split',choices=('train','assessment'),required=True);a=p.parse_args();out=BASE/(a.policy+'_'+a.split);req(not out.exists(),'append-only');out.mkdir(parents=True)
 pilot.source.sources.headers.metadata.archive.establish_resources();res=pilot.source.sources.headers.metadata.archive.resource_gate();head,_=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);req(raw==subprocess.check_output(['git','show','075823c2:configs/tasks/casas_queue_ring_v1.yaml'],cwd=ROOT),'registered frozen config');cfg=yaml.safe_load(raw);req(cfg['schema']=='autorole.casas.queue-ring.v1' and cfg['status']=='frozen_new_implementation_state_compilation_not_original_pilot_rescue' and cfg['implementation']['node_array_payload_bytes']==139 and cfg['implementation']['complete_logical_payload_bytes_per_node']==143 and cfg['implementation']['common_total_allowance_bytes_per_node']==247 and cfg['source']['splits']=={'train':[0,86400],'assessment':[86400,120960]},'frozen config');cbytes=committed_bytes(CFILE,ROOT,head);self_bytes=committed_bytes(Path(__file__),ROOT,head);cfgpath=ROOT/cfg['source']['path'];req(cfgpath.is_file() and not cfgpath.is_symlink() and cfgpath.resolve().is_relative_to(ROOT) and sha(cfgpath)==cfg['source']['sha256'],'source pin');on,off,offset=source(cfgpath,a.split);reference,bind,rp,ref=refs(a.policy,a.split);prov={'commit':head,'config_sha256':sha(raw),'queue_c_sha256':hashlib.sha256(cbytes).hexdigest(),'runner_committed_sha256':hashlib.sha256(self_bytes).hexdigest(),'argv':sys.argv};report={'schema':'autorole.casas.queue-ring-result.v1','complete':False,'policy':a.policy,'split':a.split,'resources':res,'provenance':prov,'input_bindings':[file_evidence(cfgpath,purpose='on/off only'),bind,file_evidence(rp,purpose='frozen packet/expiry trace')],'scope':'C11 state qualification only; no labels, masks, quality, MAC conversion, or physical claim.'};start=time.monotonic()
 try:
  records,layout,hashes=run_c(on,off,a.policy,offset,out);check=verify(on,off,offset,a.policy,records,ref);cost={'all_node_history_updates':int(on.size),'history_scalar_proxy':int(20*on.size),'pending_expiry_tests':int(on.size),'pending_slot_clears':int(on.size),'pending_slot_sets':int(np.count_nonzero((on>0)|(off>0))),'pending_nonempty_tests':2*len(on),'queue_pops':check['delivered_packets'],'bit_searches':check['pending_bit_searches'],'common_clock_bytes_per_node':4,'charged_payload_bytes_per_node':143,'MACs':0};report.update(complete=True,layout=layout,artifacts_hashes=hashes,replay=check,logical_costs=cost)
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,artifacts=[file_evidence(x,purpose='deterministic C qualification evidence') for x in sorted(out.iterdir()) if x.is_file()]);
 if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
 body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();req(len(body)+sum(x.stat().st_size for x in out.iterdir() if x.is_file())<=8<<20,'output cap');write_exclusive_json(out/'result.json',report);print(json.dumps({'complete':report['complete']}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
