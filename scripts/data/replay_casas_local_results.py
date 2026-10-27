#!/usr/bin/env python3
"""Independent frozen CASAS local-result replay; no production feature math."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import run_casas_local_history as runner
import replay_casas_local_observations as obsreplay
from autorole.utils.provenance import committed_bytes

ROOT=runner.ROOT;BASE=runner.BASE;ARMS=('CUR','HIST','coarse','NULL','fifo','lifo','history_k1','full_current','full_history');N,C,W=31,11,30
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def evidence(p,purpose):
 p=Path(p);return {'path':str(p.relative_to(ROOT)),'sha256':sha(p),'size_bytes':p.stat().st_size,'purpose':purpose}
def array_note(a):
 a=np.asarray(a);return {'shape':list(a.shape),'dtype':str(a.dtype),'sha256':hashlib.sha256(np.ascontiguousarray(a).view(np.uint8)).hexdigest()}
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 return x
def source(path,split):
 a,b=(0,86400) if split=='train' else (86400,120960)
 with np.load(path,allow_pickle=False) as z:on=z['on_counts'][a:b].copy();off=z['off_counts'][a:b].copy();y=z['target_ids'][a:b].copy();scored=z['scored_mask'][a:b].copy()
 req(on.shape==off.shape==(b-a,N) and y.shape==scored.shape==(b-a,) and on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and y.dtype.kind in 'iu' and scored.dtype==bool and np.all((y[scored]>=0)&(y[scored]<C)),'source split');ticks=np.arange(a,b);mask=np.zeros(on.shape,bool);mask[np.arange(len(on)),2*ticks%N]=True;mask[np.arange(len(on)),(2*ticks+1)%N]=True
 return on,off,y,scored,mask,a
def history(on,off):
 t=len(on);tick=np.arange(t)[:,None]
 def age(x):return np.minimum(tick-np.maximum.accumulate(np.where(x>0,tick,-W),axis=0),W).astype(np.uint8)
 def roll(x):
  c=np.cumsum(x,dtype=np.uint64,axis=0);return (c-np.vstack((np.zeros((W,N),np.uint64),c[:-W]))[:t]).astype(np.uint32)
 return age(on),age(off),roll(on),roll(off)
def codes(on,off,mask,arm):
 out=np.full(on.shape,255,np.uint8)
 if arm=='NULL':out[mask]=0;return out
 ao,af,ro,rf=history(on,off)
 if arm=='coarse':
  def b(x):return np.where(x==0,0,np.where(x<=5,1,np.where(x<=29,2,3)))
  out[mask]=(b(ao[mask])|(b(af[mask])<<2)).astype(np.uint8);return out
 if arm not in ('CUR','HIST'):return out
 with np.load(BASE/('encoder_'+arm)/'runtime.npz',allow_pickle=False) as z:w=z['W'].copy();bias=z['bias'].copy();l=[z['lut_'+str(i)].copy() for i in range(37)]
 req(w.shape==(37,C) and bias.shape==(C,) and all(x.dtype==np.int8 for x in l),'runtime')
 co=np.argwhere(mask);q=np.empty((len(co),37),np.int8);fields=(on,off,ao,af,ro,rf);bounds=(31,31,30,30,1023,1023)
 for i,(f,b) in enumerate(zip(fields,bounds)):q[:,i]=l[i][np.minimum(f[co[:,0],co[:,1]],b)] if arm=='HIST' or i<2 else l[i][0]
 for n in range(N):q[:,6+n]=l[6+n][(co[:,1]==n).astype(np.int8)]
 out[mask]=(q.astype(np.int32)@w.astype(np.int32)+bias).argmax(1).astype(np.uint8);return out
def features(o,rows):
 on,off,known,cache=(np.asarray(o[k]) for k in ('observed_on','observed_off','current_known','context_cache'));rows=np.asarray(rows)
 def opt(k,d,cap):
  if k not in o:return np.full((len(rows),N),d)
  a=np.asarray(o[k]);req(a.shape==on.shape,k);a=a[rows];req(np.isfinite(a).all() and np.all((a>=0)&(a<=cap)),k);return a
 ao,af=opt('history_age_on',0,30),opt('history_age_off',0,30);ro,rf=opt('history_rolling_on',0,30*65535),opt('history_rolling_off',0,30*65535);fr,hs,cs=opt('history_known_fraction',0,1),opt('history_source_age',30,30),opt('context_source_age',30,30)
 x=np.zeros((len(rows),N,26));x[:,:,0]=np.minimum(on[rows],31)/31;x[:,:,1]=np.minimum(off[rows],31)/31;x[:,:,2]=known[rows];x[:,:,3:7]=np.stack((np.minimum(ao,30)/30,np.minimum(af,30)/30,np.minimum(ro,1023)/1023,np.minimum(rf,1023)/1023),-1);x[:,:,7]=fr;x[:,:,8]=hs/30;x[:,:,9]=cs/30
 for c in range(16):x[:,:,10+c]=cache[rows]==c
 return x.reshape(len(rows),806)
def digest(o):
 h=hashlib.sha256()
 for a in range(0,len(o['observed_on']),512):h.update(features(o,np.arange(a,min(a+512,len(o['observed_on'])))).astype('<f8').tobytes())
 return h.hexdigest()
def load_model(p):
 m=json.loads(Path(p).read_text());[m.__setitem__(k,np.asarray(m[k],np.float64)) for k in ('theta','mean','std','class_weights')];return m
def probabilities(m,x):
 z=np.clip((x-m['mean'])/m['std'],-6,6)/6;l=np.c_[z,np.ones(len(z))]@m['theta'];l-=l.max(1,keepdims=True);p=np.exp(l);return p/p.sum(1,keepdims=True)
def metrics(y,p):
 pred=p.argmax(1);cm=np.bincount(C*y.astype(int)+pred,minlength=C*C).reshape(C,C);den=cm.sum(0)+cm.sum(1);f=np.divide(2*np.diag(cm),den,out=np.zeros(C),where=den>0);return {'macroF1':float(f.mean()),'NLL_nats_per_onset':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),'confusion':cm.tolist(),'onsets':len(y)}
def costs(on,off,o,arm):
 tx=np.asarray(o['tx_bytes_per_tick']);nn=2*len(on) if arm in ('CUR','HIST') else 0
 return {'all_tick_count':len(on),'all_node_counter_updates':int(on.size),'PIR_record_events':int(on.sum(dtype=np.uint64)+off.sum(dtype=np.uint64)),'own_history_updates':int(on.size),'own_history_scalar_proxy':int(20*on.size),'local_NN_calls':nn,'local_NN_MACs':nn*407,'TX_bytes':int(tx.sum()),'RX_bytes':int(tx.sum()),'reports':len(o['coords']),'B12_overflows':int((tx>12).sum()),'max_bytes_per_tick':int(tx.max()),'all_tick_readout_MACs':len(on)*806*11,'readout_parameter_bytes_float64':(807*11+2*806)*8,'shared_local_provisioned_bytes_per_node':407+44+2236 if nn else 0,'own_history_array_bytes_per_node':135,'persistent_capacity_allowance_bytes_per_node':247,'queue_array_bytes_per_node':247 if arm in ('fifo','lifo') else 0,'scope':'logical counts and array payload only; all31 history paid; no sensing savings or physical measurement'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--arm',choices=ARMS,required=True);p.add_argument('--split',choices=('train','assessment'),required=True);a=p.parse_args();stage=('receiver_' if a.split=='train' else 'assess_')+a.arm;out=BASE/('independent_results_'+a.split+'_'+a.arm);req(not out.exists(),'append-only');out.mkdir(parents=True)
 runner.source.sources.headers.metadata.archive.establish_resources();resources=runner.source.sources.headers.metadata.archive.resource_gate();cfg,path,bindings,prov=runner.load();self_sha=hashlib.sha256(committed_bytes(Path(__file__),ROOT,prov['commit'])).hexdigest();helper_sha=hashlib.sha256(committed_bytes(Path(obsreplay.__file__),ROOT,prov['commit'])).hexdigest();prov['replay_committed_sha256']=self_sha;prov['observation_helper_committed_sha256']=helper_sha;start=time.monotonic();report={'schema':'autorole.casas.local-history-independent-results.v1','complete':False,'arm':a.arm,'split':a.split,'resources':resources,'provenance':prov,'input_bindings':bindings,'replay_source_snapshot_sha256':self_sha,'observation_helper_snapshot_sha256':helper_sha,'scope':'Independent metrics/feature replay; production optimizer and causal trace construction are not reproduced here.'}
 try:
  prod,binding=runner.prior(stage);report['input_bindings'].append(binding);tp=BASE/stage/'trace.npz';report['input_bindings'].append(evidence(tp,'authenticated trace'))
  with np.load(tp,allow_pickle=False) as z:trace={k:z[k].copy() for k in z.files}
  on,off,y,scored,mask,offset=source(path,a.split)
  if a.arm in ('CUR','HIST'):
   _,eb=runner.prior('encoder_'+a.arm);report['input_bindings'].append(eb);report['input_bindings'].append(evidence(BASE/('encoder_'+a.arm)/'runtime.npz','authenticated encoder runtime'))
  code=codes(on,off,mask,a.arm);req('codes' not in trace or np.array_equal(trace['codes'],code),'independent context codes')
  check=obsreplay.verify(a.arm,a.split,on=on,off=off,codes=code,mask=mask,tick_offset=offset,wire=trace['wire'],offsets=trace['offsets'],coords=trace['coords'],source_ticks=trace.get('source_ticks'),expired_records=trace.get('expired_records'));o=check['observation'];d=digest(o);req(d==check['feature_sha256']==prod['all_tick_feature_sha256'],'feature SHA');req(set(trace)>=set(o),'trace roster')
  for key,value in o.items():req(key in trace and np.array_equal(trace[key],value),'trace '+key)
  req(check['reports']==len(trace['coords']) and np.array_equal(check['tx_bytes_per_tick'],trace['tx_bytes_per_tick']),'trace packet/TX accounting');o.update(tx_bytes_per_tick=check['tx_bytes_per_tick'],coords=trace['coords']);co=costs(on,off,o,a.arm);req(co==prod['costs'],'costs');report.update(observation_verification={'reports':int(check['reports']),'feature_sha256':check['feature_sha256'],'fields':{k:array_note(v) for k,v in o.items() if isinstance(v,np.ndarray)},'tx_bytes_per_tick':array_note(check['tx_bytes_per_tick'])},trace_fields=sorted(trace),feature_sha256=d,costs=co)
  if a.split=='assessment':
   mp=BASE/('receiver_'+a.arm)/'model.json';report['input_bindings'].append(evidence(mp,'saved receiver model'));m=load_model(mp);allp=np.vstack([probabilities(m,features(o,np.arange(i,min(i+512,len(on))))) for i in range(0,len(on),512)]);pp=BASE/stage/'predictions.npz';report['input_bindings'].append(evidence(pp,'saved predictions'))
   with np.load(pp,allow_pickle=False) as z:req(np.array_equal(z['scored_mask'],scored) and np.array_equal(z['target_ids_private'],y) and np.allclose(z['probabilities'],allp,atol=1e-12,rtol=1e-12),'probabilities')
   q={'metrics':metrics(y[scored],allp[scored]),'days':[metrics(y[i:i+8640][scored[i:i+8640]],allp[i:i+8640][scored[i:i+8640]]) for i in range(0,len(on),8640)]};req(q['metrics']==prod['metrics'] and q['days']==prod['days'],'metrics');report['assessment']=q
  report.update(complete=True,array_counts={'ticks':len(on),'nodes':N,'classes':C,'private_onsets':int(scored.sum())},units={'NLL':'nats_per_onset','bytes':'application_TX_RX','feature_bounds':'counts31 ages30 rolling1023'},directions={'B12_overflows':'zero required for feasibility'})
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25);body=(json.dumps(plain(report),sort_keys=True,indent=2,allow_nan=False)+'\n').encode();req(len(body)<=8<<20,'output cap');(out/'result.json').write_bytes(body);print(json.dumps({'complete':report['complete']}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
