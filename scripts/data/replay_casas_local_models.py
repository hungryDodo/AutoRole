#!/usr/bin/env python3
"""Independent saved-model certificate replay for the frozen CASAS local pilot."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time
from pathlib import Path

import numpy as np

import run_casas_local_history as runner
from autorole.utils.provenance import committed_bytes

ROOT=runner.ROOT; BASE=runner.BASE; ARMS=('CUR','HIST','coarse','NULL','fifo','lifo','history_k1','full_current','full_history')
N,T,W,C=31,86400,30,11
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
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 return x
def model(path):
 r=json.loads(Path(path).read_text())
 for k in ('theta','mean','std','class_weights'):r[k]=np.asarray(r[k],np.float64)
 return r
def arrays(path):
 with np.load(path,allow_pickle=False) as z:on=z['on_counts'][:T].copy();off=z['off_counts'][:T].copy();y=z['target_ids'][:T].copy();scored=z['scored_mask'][:T].copy()
 req(on.shape==off.shape==(T,N) and y.shape==scored.shape==(T,) and on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and y.dtype.kind in 'iu' and scored.dtype==bool and np.all((y[scored]>=0)&(y[scored]<C)),'source arrays')
 return on,off,y,scored
def history(on,off):
 def roll(x):
  c=np.cumsum(x,dtype=np.uint64,axis=0);return (c-np.vstack((np.zeros((W,N),np.uint64),c[:-W]))[:T]).astype(np.uint32)
 def age(x):
  ticks=np.arange(T)[:,None];last=np.maximum.accumulate(np.where(x>0,ticks,-W),axis=0);return np.minimum(ticks-last,W).astype(np.uint8)
 return on.astype(np.uint16),off.astype(np.uint16),age(on),age(off),roll(on),roll(off)
def encoder(on,off,scored,arm):
 h=history(on,off);coords=np.argwhere(np.broadcast_to(scored[:,None],(T,N)));v=[x[coords[:,0],coords[:,1]] for x in h];bounds=(31,31,30,30,1023,1023)
 x=np.column_stack([np.minimum(a,b)/b for a,b in zip(v,bounds)])
 if arm=='CUR':x[:,2:6]=0
 return np.c_[x,np.eye(N)[coords[:,1]]],coords
def receive(trace,scored):
 on,off,known,cache=(np.asarray(trace[k]) for k in ('observed_on','observed_off','current_known','context_cache'));rows=np.flatnonzero(scored)
 req(on.shape==off.shape==known.shape==cache.shape==(T,N) and known.dtype==bool,'receiver trace')
 def optional(key,default,limit):
  a=np.asarray(trace[key]) if key in trace else np.full((T,N),default);req(a.shape==(T,N) and np.isfinite(a).all() and np.all((a>=0)&(a<=limit)),key);return a[rows]
 ao,af=optional('history_age_on',0,30),optional('history_age_off',0,30);ro,rf=optional('history_rolling_on',0,30*65535),optional('history_rolling_off',0,30*65535)
 frac,hs,cs=optional('history_known_fraction',0,1),optional('history_source_age',30,30),optional('context_source_age',30,30)
 x=np.zeros((len(rows),N,26),np.float64);x[:,:,0]=np.minimum(on[rows],31)/31;x[:,:,1]=np.minimum(off[rows],31)/31;x[:,:,2]=known[rows]
 x[:,:,3:7]=np.stack((np.minimum(ao,30)/30,np.minimum(af,30)/30,np.minimum(ro,1023)/1023,np.minimum(rf,1023)/1023),-1);x[:,:,7]=frac;x[:,:,8]=hs/30;x[:,:,9]=cs/30
 for code in range(16):x[:,:,10+code]=(cache[rows]==code)
 return x.reshape(len(rows),806)
def objective(m,x,y):
 z=np.clip((x-m['mean'])/m['std'],-6,6)/6;d=np.c_[z,np.ones(len(z))];logits=d@m['theta'];s=logits-logits.max(1,keepdims=True);logp=s-np.log(np.exp(s).sum(1,keepdims=True));loss=-np.mean(m['class_weights'][y]*logp[np.arange(len(y)),y])+.0005*np.sum(m['theta']**2)
 residual=np.exp(logp);residual[np.arange(len(y)),y]-=1;grad=d.T@(residual*m['class_weights'][y,None]/len(y))+.001*m['theta'];return float(loss),grad
def certificate(m,x,y):
 counts=np.bincount(y,minlength=C);weights=len(y)/(C*counts);req(m['theta'].shape==(x.shape[1]+1,C) and m['mean'].shape==m['std'].shape==(x.shape[1],) and m['class_weights'].shape==(C,) and np.isfinite(m['theta']).all() and np.all(m['std']>=1e-6),'model shapes')
 req(np.allclose(m['mean'],x.mean(0),atol=1e-12,rtol=0) and np.allclose(m['std'],np.maximum(x.std(0),1e-6),atol=1e-12,rtol=0) and np.allclose(m['class_weights'],weights,atol=1e-12,rtol=0),'scaler/weights')
 loss,grad=objective(m,x,y);norm=float(np.linalg.norm(grad));gap=float(np.sum(grad*grad)/.002);req(m['success'] and abs(loss-m['final_objective'])<=1e-12 and abs(norm-m['gradient_norm'])<=1e-12 and abs(gap-m['gap_upper_bound'])<=1e-12 and gap<=1e-6,'certificate')
 expected={'storage_elements':int(m['theta'].size+2*x.shape[1]),'storage_bytes_float64':int((m['theta'].size+2*x.shape[1])*8),'classifier_macs_excluding_bias':int(x.shape[1]*C),'bias_adds':C}
 req(all(m['cost'][k]==v for k,v in expected.items()),'storage/MAC counts')
 return {'rows':len(x),'dimension':x.shape[1],'objective':loss,'gradient_norm':norm,'gap_upper_bound':gap,'mean_max_abs_error':float(np.max(abs(m['mean']-x.mean(0)))),'std_max_abs_error':float(np.max(abs(m['std']-np.maximum(x.std(0),1e-6))))}
def integer(m,runtime):
 theta=m['theta'];scale=float(np.abs(theta[:-1]).max()/127 or 1/127);w=np.clip(np.rint(theta[:-1]/scale),-127,127).astype(np.int8);bias=np.rint(theta[-1]/((1/127)*scale)).astype(np.int32)
 req(set(runtime.files)=={'W','bias',*{'lut_'+str(i) for i in range(37)}} and np.array_equal(runtime['W'],w) and np.array_equal(runtime['bias'],bias),'runtime head')
 tables=[];bounds=(31,31,30,30,1023,1023)
 for i in range(37):
  values=np.arange((bounds[i]+1) if i<6 else 2,dtype=float);values=values/bounds[i] if i<6 else values;phi=np.clip((values-m['mean'][i])/m['std'][i],-6,6)/6;q=np.rint(np.clip(phi,-1,1)/(1/127)).astype(np.int8);req(np.array_equal(runtime['lut_'+str(i)],q),'runtime LUT '+str(i));tables.append(len(q))
 req(sum(tables)==2236,'LUT bytes');return {'weight_scale':scale,'weight_max_abs_error':int(np.max(abs(runtime['W'].astype(np.int16)-w.astype(np.int16)))),'bias_max_abs_error':int(np.max(abs(runtime['bias'].astype(np.int64)-bias.astype(np.int64)))),'lut_entries':sum(tables)}
def main():
 p=argparse.ArgumentParser();p.add_argument('--kind',required=True,choices=('encoder','receiver'));p.add_argument('--arm',required=True,choices=ARMS);a=p.parse_args();name='independent_models_'+a.kind+'_'+a.arm;out=BASE/name;req(not out.exists(),'append-only output');out.mkdir(parents=True)
 runner.source.sources.headers.metadata.archive.establish_resources();resources=runner.source.sources.headers.metadata.archive.resource_gate();cfg,path,bindings,prov=runner.load();self_sha=hashlib.sha256(committed_bytes(Path(__file__),ROOT,prov['commit'])).hexdigest();prov['replay_committed_sha256']=self_sha;start=time.monotonic();report={'schema':'autorole.casas.local-history-independent-models.v1','complete':False,'kind':a.kind,'arm':a.arm,'resources':resources,'provenance':prov,'input_bindings':bindings,'replay_source_snapshot_sha256':self_sha,'scope':'Independent scaler/objective/artifact replay; no optimizer trajectory reproduction or causal trace audit.'}
 try:
  stage='encoder_'+a.arm if a.kind=='encoder' else 'receiver_'+a.arm;prior,binding=runner.prior(stage);report['input_bindings'].append(binding);report['input_bindings'].append(evidence(BASE/stage/'model.json','authenticated saved model'));m=model(BASE/stage/'model.json');on,off,y,scored=arrays(path)
  if a.kind=='encoder':
   req(a.arm in ('CUR','HIST'),'encoder arm');x,coords=encoder(on,off,scored,a.arm);check=certificate(m,x,y[coords[:,0]])
   report['input_bindings'].append(evidence(BASE/stage/'runtime.npz','authenticated saved runtime'))
   with np.load(BASE/stage/'runtime.npz',allow_pickle=False) as runtime:check['int8']=integer(m,runtime)
   check['coordinate_rows']=len(coords)
  else:
   report['input_bindings'].append(evidence(BASE/stage/'trace.npz','authenticated saved receiver trace'))
   with np.load(BASE/stage/'trace.npz',allow_pickle=False) as trace:x=receive(trace,scored)
   check=certificate(m,x,y[scored]);check['training_trace_causality_audited_here']=False
  report.update(complete=True,model_sha256=sha(BASE/stage/'model.json'),verified=check,array_counts={'train_ticks':T,'nodes':N,'classes':C},numeric_units={'objective':'balanced_cross_entropy_plus_ridge','gradient_norm':'L2','gap_upper_bound':'objective'},directions={'certificate_gap_upper_bound':'<=1e-6'})
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25);body=(json.dumps(plain(report),sort_keys=True,indent=2,allow_nan=False)+'\n').encode();req(len(body)<=8<<20,'output cap');(out/'result.json').write_bytes(body);print(json.dumps({'complete':report['complete']}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
