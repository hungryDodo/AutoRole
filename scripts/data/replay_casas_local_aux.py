#!/usr/bin/env python3
"""Independent CUR/HIST quantization and CUR/NULL raw-twin audit."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import run_casas_local_history as runner
import replay_casas_local_observations as packets
from autorole.utils.provenance import committed_bytes

ROOT=runner.ROOT;BASE=runner.BASE;N,C,W=31,11,30
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def evidence(p,purpose):
 p=Path(p);return {'path':str(p.relative_to(ROOT)),'sha256':sha(p),'size_bytes':p.stat().st_size,'purpose':purpose}
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 return x
def source(path):
 with np.load(path,allow_pickle=False) as z:on=z['on_counts'][86400:120960].copy();off=z['off_counts'][86400:120960].copy();y=z['target_ids'][86400:120960].copy();scored=z['scored_mask'][86400:120960].copy()
 t=len(on);req(on.shape==off.shape==(t,N) and y.shape==scored.shape==(t,) and np.all((y[scored]>=0)&(y[scored]<C)),'assessment source');g=np.arange(86400,120960);mask=np.zeros(on.shape,bool);mask[np.arange(t),2*g%N]=True;mask[np.arange(t),(2*g+1)%N]=True
 return on,off,y,scored,mask
def history(on,off):
 t=len(on);ticks=np.arange(t)[:,None]
 def age(x):return np.minimum(ticks-np.maximum.accumulate(np.where(x>0,ticks,-W),axis=0),W).astype(np.uint8)
 def roll(x):
  c=np.cumsum(x,dtype=np.uint64,axis=0);return (c-np.vstack((np.zeros((W,N),np.uint64),c[:-W]))[:t]).astype(np.uint32)
 return age(on),age(off),roll(on),roll(off)
def runtime(arm):
 runner.prior('encoder_'+arm);rp=BASE/('encoder_'+arm)/'runtime.npz'
 with np.load(rp,allow_pickle=False) as z:w=z['W'].copy();b=z['bias'].copy();l=[z['lut_'+str(i)].copy() for i in range(37)]
 req(w.shape==(37,C) and b.shape==(C,) and all(x.dtype==np.int8 for x in l),'runtime');return w,b,l,rp
def model(arm):
 m=json.loads((BASE/('encoder_'+arm)/'model.json').read_text());return {k:np.asarray(m[k],np.float64) for k in ('theta','mean','std')}
def qfeatures(on,off,mask,arm):
 ao,af,ro,rf=history(on,off);co=np.argwhere(mask);q=np.empty((len(co),37),np.int8);f=(on,off,ao,af,ro,rf);bounds=(31,31,30,30,1023,1023);w,b,l,_=runtime(arm)
 for i,(v,cap) in enumerate(zip(f,bounds)):q[:,i]=l[i][np.minimum(v[co[:,0],co[:,1]],cap)] if arm=='HIST' or i<2 else l[i][0]
 for n in range(N):q[:,6+n]=l[6+n][(co[:,1]==n).astype(np.int8)]
 x=np.column_stack([np.minimum(v[co[:,0],co[:,1]],cap)/cap for v,cap in zip(f,bounds)])
 if arm=='CUR':x[:,2:6]=0
 x=np.c_[x,np.eye(N)[co[:,1]]];return co,x,q,w,b,l
def macro(y,p):
 cm=np.bincount(C*y.astype(int)+p,minlength=C*C).reshape(C,C);d=cm.sum(0)+cm.sum(1);return float(np.divide(2*np.diag(cm),d,out=np.zeros(C),where=d>0).mean())
def local_audit(on,off,y,scored,mask,arm):
 localmask=np.broadcast_to(scored[:,None],on.shape);co,x,q,w,b,l=qfeatures(on,off,localmask,arm);m=model(arm);z=np.clip((x-m['mean'])/m['std'],-6,6)/6;fp=(np.c_[z,np.ones(len(z))]@m['theta']).argmax(1).reshape(-1,N);ip=(q.astype(np.int64)@w.astype(np.int64)+b.astype(np.int64)).argmax(1).reshape(-1,N);target=y[scored]
 a=float(np.mean([macro(target,fp[:,n]) for n in range(N)]));d=float(np.mean([macro(target,ip[:,n]) for n in range(N)]));return {'mean_node_macroF1_float':a,'mean_node_macroF1_int8':d,'float_minus_int8':a-d,'loss_le_0_01':bool(a-d<=.01)},co,q,l
def raw_twin(on,off,mask,raw,context,arm,luts=None,w=None,b=None):
 wire,offsets,coords=(np.asarray(raw[k]) for k in ('wire','offsets','coords'));expected=mask&((on>0)|(off>0));req(coords.shape==(len(offsets)-1,2) and offsets[0]==0 and offsets[-1]==len(wire) and np.all(np.diff(offsets.astype(np.int64))>0),'raw offsets')
 seen=set()
 for t,n in coords:
  key=(int(t),int(n));req(0<=key[0]<len(on) and 0<=key[1]<N and key not in seen and expected[key],'raw coordinate');seen.add(key)
 req(len(seen)==int(expected.sum()),'raw coordinate roster')
 known=np.zeros(on.shape,bool);ron=np.zeros(on.shape,np.uint16);rof=np.zeros(on.shape,np.uint16);tx=np.zeros(len(on),np.uint32)
 for i,(t,n) in enumerate(coords):
  got=packets.decode(bytes(wire[offsets[i]:offsets[i+1]]),'raw');req(got==(int(n),86400+int(t),int(on[t,n]),int(off[t,n])),'raw packet/source tick');ron[t,n],rof[t,n]=got[2:];tx[t]+=offsets[i+1]-offsets[i]
 known[mask]=True;req(np.array_equal(ron[mask],on[mask]*(on[mask]>0)) and np.array_equal(rof[mask],off[mask]*(off[mask]>0)),'known selected zeros')
 result={'all_features_and_probabilities_exact':True,'TX_bytes':int(tx.sum()),'B12_overflows':int((tx>12).sum())}
 if arm=='CUR':
  co=np.argwhere(mask);q=np.empty((len(co),37),np.int8)
  for i in range(2):q[:,i]=luts[i][np.minimum((ron,rof)[i][co[:,0],co[:,1]],31)]
  for i in range(2,6):q[:,i]=luts[i][0]
  for n in range(N):q[:,6+n]=luts[6+n][(co[:,1]==n).astype(np.int8)]
  codes=(q.astype(np.int64)@w.astype(np.int64)+b.astype(np.int64)).argmax(1).astype(np.uint8);req(np.array_equal(context['codes'][mask],codes),'CUR raw codes');result.update(receiver_extra_NN_calls=2*len(on),receiver_extra_NN_MACs=2*len(on)*407,receiver_extra_model_LUT_bytes=2687)
 else:
  cache=np.full(N,255,np.uint8);age=np.full(N,30,np.uint8);ec=np.full(on.shape,255,np.uint8);ea=np.full(on.shape,30,np.uint8)
  for t in range(len(on)):
   age=np.minimum(age+1,30)
   for n in np.flatnonzero(mask[t]):cache[n]=0;age[n]=0
   ec[t],ea[t]=cache,age
  req(np.array_equal(context['context_cache'],ec) and np.array_equal(context['context_source_age'],ea) and np.array_equal(context['current_known'],known),'NULL raw cache/clock');result.update(receiver_extra_NN_calls=0,receiver_extra_NN_MACs=0,receiver_extra_model_LUT_bytes=0)
 cache=np.full(N,255,np.uint8);age=np.full(N,30,np.uint8);ec=np.full(on.shape,255,np.uint8);ea=np.full(on.shape,30,np.uint8)
 for t in range(len(on)):
  age=np.minimum(age+1,30)
  for n in np.flatnonzero(mask[t]):cache[n]=context['codes'][t,n];age[n]=0
  ec[t],ea[t]=cache,age
 req(np.array_equal(raw['observed_on'],ron) and np.array_equal(raw['observed_off'],rof) and np.array_equal(raw['current_known'],known) and np.array_equal(raw['tx_bytes_per_tick'],tx),'raw decoded observation/accounting')
 req(np.array_equal(context['current_known'],known) and np.array_equal(context['observed_on'][mask],ron[mask]) and np.array_equal(context['observed_off'][mask],rof[mask]) and np.array_equal(context['context_cache'],ec) and np.array_equal(context['context_source_age'],ea),'raw/context query-clock features')
 return result,{'reports':len(coords),'tx_bytes_per_tick_sha256':hashlib.sha256(tx.tobytes()).hexdigest()}
def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=('CUR','HIST','NULL'),required=True);a=p.parse_args();out=BASE/('independent_aux_'+a.arm);req(not out.exists(),'append-only');out.mkdir(parents=True)
 runner.source.sources.headers.metadata.archive.establish_resources();res=runner.source.sources.headers.metadata.archive.resource_gate();cfg,path,bindings,prov=runner.load();self_sha=hashlib.sha256(committed_bytes(Path(__file__),ROOT,prov['commit'])).hexdigest();helper_sha=hashlib.sha256(committed_bytes(Path(packets.__file__),ROOT,prov['commit'])).hexdigest();prov['replay_committed_sha256']=self_sha;prov['packet_helper_committed_sha256']=helper_sha;start=time.monotonic();report={'schema':'autorole.casas.local-history-independent-aux.v1','complete':False,'arm':a.arm,'resources':res,'provenance':prov,'input_bindings':bindings,'replay_source_snapshot_sha256':self_sha,'packet_helper_snapshot_sha256':helper_sha}
 try:
  prod,bind=runner.prior('assess_'+a.arm);report['input_bindings'].append(bind);ap=BASE/('assess_'+a.arm)/'trace.npz';report['input_bindings'].append(evidence(ap,'authenticated assessment context trace'));on,off,y,scored,mask=source(path)
  with np.load(ap,allow_pickle=False) as z:context={k:z[k].copy() for k in z.files}
  if a.arm in ('CUR','HIST'):
   local,co,q,l=local_audit(on,off,y,scored,mask,a.arm);req(local==prod['local_quantization'],'local quantization');report['local_quantization']=local
  if a.arm in ('CUR','NULL'):
   cp=BASE/('assess_'+a.arm)/'compiled_raw.npz';report['input_bindings'].append(evidence(cp,'authenticated compiled raw twin'))
   with np.load(cp,allow_pickle=False) as z:raw={k:z[k].copy() for k in z.files}
   if a.arm=='CUR':w,b,l,rp=runtime('CUR');report['input_bindings'].append(evidence(rp,'authenticated CUR runtime'));extra,diag=raw_twin(on,off,mask,raw,context,a.arm,l,w,b)
   else:extra,diag=raw_twin(on,off,mask,raw,context,a.arm)
   req(extra==prod['compiled_original_raw_twin'],'raw twin');report['compiled_raw_twin']=extra;report['compiled_raw_diagnostics']=diag
  report.update(complete=True,array_counts={'ticks':len(on),'nodes':N,'private_onsets':int(scored.sum())},units={'macroF1':'unitless','bytes':'application_TX_RX'},directions={'float_minus_int8':'<=0.01'})
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25);body=(json.dumps(plain(report),sort_keys=True,indent=2,allow_nan=False)+'\n').encode();req(len(body)<=8<<20,'output cap');(out/'result.json').write_bytes(body);print(json.dumps({'complete':report['complete']}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
