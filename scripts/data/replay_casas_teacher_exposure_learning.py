#!/usr/bin/env python3
"""Independent roster, teacher-head, and lease-ridge replay for protocol 618."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import run_casas_teacher_exposure as run
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=run.ROOT; BASE=run.BASE; CONFIG=run.CONFIG; ARMS=('excluded','included'); W,C=806,11
MODULES=('scripts/data/replay_casas_teacher_exposure_learning.py','scripts/data/run_casas_teacher_exposure.py','scripts/data/casas_teacher_roster.py','scripts/data/casas_lease_io.py','src/autorole/models/soft_code.py','src/autorole/data/casas_lease_learning.py','src/autorole/utils/provenance.py')
def req(x,m):
 if not x: raise ValueError(m)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x
def close(a,b,p='value',tol=1e-12):
 if isinstance(a,dict):
  req(isinstance(b,dict) and set(a)==set(b),p+' keys'); [close(v,b[k],p+'.'+str(k),tol) for k,v in a.items()]
 elif isinstance(a,(list,tuple)):
  req(isinstance(b,(list,tuple)) and len(a)==len(b),p+' length'); [close(x,y,p+'[]',tol) for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)): req(np.isfinite(a) and np.isfinite(b) and abs(float(a)-float(b))<=tol+tol*abs(float(b)),p+' float')
 else:req(a==b,p+' exact')
def evidence(p,bind,purpose): bind.append(file_evidence(p,purpose=purpose))
def loadnpz(p,bind,purpose):
 evidence(p,bind,purpose)
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def xcheck(x,n):
 x=np.asarray(x,np.float64);req(x.ndim==2 and x.shape[1]==W and len(x) and np.isfinite(x).all(),n+' features');return x
def roster_ids(ticks,days,target):
 ticks=np.asarray(ticks,np.int64); days=np.asarray(days,np.int64); req(days.shape==(5,) and np.all(days[1:]>days[:-1]) and np.all(np.diff(ticks)>0),'roster source order')
 by={int(d):ticks[ticks//8640==d] for d in days};req(all(len(v) for v in by.values()) and np.all(np.isin(ticks//8640,days)),'roster day coverage')
 i=int(np.flatnonzero(days==target)[0]); donor=int(days[(i+1)%5]); prefix=b'autorole-teacher-exposure-v1:'
 order=lambda ids:np.asarray(sorted(ids.tolist(),key=lambda t:(hashlib.sha256(prefix+str(int(t)).encode('ascii')).digest(),int(t))),np.int64)
 n=min(len(by[target]),len(by[donor])); take_t,take_d=np.sort(order(by[target])[:n]),np.sort(order(by[donor])[:n]); common=np.sort(np.concatenate([by[int(d)] for d in days if d not in (target,donor)]))
 return {'common_ids':common,'excluded_ids':np.sort(np.concatenate((common,take_d))),'included_ids':np.sort(np.concatenate((common,take_t))),'selected_target_ids':take_t,'selected_donor_ids':take_d,'donor_day':donor,'N':int(n),'exposure_fraction':float(n/len(by[target]))}
def task(model,x,y):
 x=xcheck(x,'task');y=np.asarray(y);req(y.shape==(len(x),) and y.dtype.kind in 'iu' and y.dtype.kind!='b' and np.all((y>=0)&(y<C)),'task labels')
 mean,std,th=(np.asarray(model[k],np.float64) for k in ('mean','std','theta'));req(mean.shape==std.shape==(W,) and th.shape==(W+1,C) and np.all(std>0),'task model')
 z=np.clip((x-mean)/std,-6,6)/6; d=np.column_stack((z,np.ones(len(x)))); a=d@th;a-=a.max(1,keepdims=True); p=np.exp(a);p/=p.sum(1,keepdims=True);req(np.isfinite(p).all() and np.all(p[np.arange(len(y)),y]>0),'teacher probabilities')
 return d,p,-np.log(p[np.arange(len(y)),y])
def lossgrad(theta,d,y,w,ridge=.001):
 a=d@theta;a-=a.max(1,keepdims=True);lp=a-np.log(np.exp(a).sum(1,keepdims=True)); one=np.eye(C)[y]; loss=-np.mean(w*np.sum(one*lp,1))+.5*ridge*np.sum(theta*theta);g=d.T@((np.exp(lp)-one)*(w/len(d))[:,None])+ridge*theta;return float(loss),g
def selected_rows(source,fold,selected,bind):
 xs=[];ys=[];allticks=[]
 for policy in run.parent.POLICIES:
  rows=[run.rows(source,fold,day,policy) for day in run.parent.days(fold)]; m={k:np.concatenate([r[k] for r in rows]) for k in ('features','scene_ticks','target_ids_private')}; mask=np.isin(m['scene_ticks'],selected);req(mask.sum()==len(selected) and np.array_equal(m['scene_ticks'][mask],selected),'teacher IDs policy order');xs.append(m['features'][mask]);ys.append(m['target_ids_private'][mask]);allticks.append(m['scene_ticks'][mask])
 req(all(np.array_equal(allticks[0],v) for v in allticks[1:]),'same selected ticks all policies');return np.concatenate(xs),np.concatenate(ys)
def producer(name,bind): return run.prior(name,bind)
def roster(cfg,out,bind,fold):
 source=run.inputs(cfg,bind); days=run.parent.days(fold); ticks=np.concatenate([run.rows(source,fold,d,'fixed_cyclic')['scene_ticks'] for d in days]); saved=producer(run.stage_name('roster',fold),bind); path=BASE/run.stage_name('roster',fold)/'rosters.json';evidence(path,bind,'producer roster JSON'); got=json.loads(path.read_text());values=[]
 req(len(got)==5,'exactly five target-day rosters')
 for d,item in zip(days,got):
  own=roster_ids(ticks,np.asarray(days,np.int64),d);render={'target_day':d,**{k:plain(v) for k,v in own.items()}};close(render,item,'roster '+str(d));values.append(render)
 result={'fold':fold,'train_days':list(days),'target_days':list(days),'rosters':values,'labels_or_features_used_for_roster':False,'held_labels_used':False};close(result,{k:saved[k] for k in result},'producer roster');write_exclusive_json(out/'rosters.json',values);return result
def teacher(cfg,out,bind,fold,day,arm):
 req(day in run.parent.days(fold) and arm in ARMS,'teacher domain');source=run.inputs(cfg,bind);_,rs=run.read_rosters(fold,bind); rv=rs[day];sel=np.asarray(rv[arm+'_ids'],np.int64);saved=producer(run.stage_name('teacher',fold,day,arm),bind);x,y=selected_rows(source,fold,sel,bind);counts=np.bincount(y,minlength=C);req(np.all(counts[y]>0),'no class repair');w=1./counts[y];w=w/w.mean();mean=x.mean(0);std=np.maximum(x.std(0),1e-6);design=np.column_stack((np.clip((x-mean)/std,-6,6)/6,np.ones(len(x))));model=json.loads((BASE/run.stage_name('teacher',fold,day,arm)/'model.json').read_text());evidence(BASE/run.stage_name('teacher',fold,day,arm)/'model.json',bind,'teacher model')
 theta=np.asarray(model['theta'],np.float64);req(theta.shape==(W+1,C),'teacher theta');obj,grad=lossgrad(theta,design,y,w);gn=float(np.linalg.norm(grad)); req(abs(float(model['final_objective'])-obj)<=1e-12+1e-12*abs(obj) and abs(float(model['gradient_norm'])-gn)<=1e-10+1e-10*gn and abs(float(model['gap_upper_bound'])-gn*gn/.002)<=1e-10 and model['success'] and model['gap_upper_bound']<=1e-6 and gn*gn/.002<=1e-6,'teacher certificate')
 req(np.array_equal(np.asarray(model['mean']),mean) and np.array_equal(np.asarray(model['std']),std) and np.array_equal(np.asarray(model['actual_row_weights']),w),'teacher scaler/weights')
 target=run.rows(source,fold,day,'fixed_cyclic'); labels={int(t):int(v) for t,v in zip(target['scene_ticks'],target['target_ids_private'])};branch=run.arrays(source,f'utility_f{fold}_d{day}','branch_rows.npz');bt,bm=branch['scene_ticks_and_mode'].T;by=np.asarray([labels[int(t)] for t in bt],np.int64);_,prob,nll=task(model,branch['features'],by); req(np.isfinite(nll).all(),'uncapped NLL')
 lease=[np.zeros(288,np.float64),np.zeros(288,np.float64)]
 for tick,mode,value in zip(bt,bm,nll):
  j=(int(tick)-day*8640)//30;req(0<=j<288 and mode in (0,1),'lease clock');lease[int(mode)][j]+=value
 old=run.arrays(source,f'utility_f{fold}_d{day}','targets.npz'); req(old['features'].shape==(288,W) and np.array_equal(old['scene_ticks'],np.arange(day*8640,(day+1)*8640,30)),'parent target inputs')
 mask=np.isin(target['scene_ticks'],np.asarray(rv['selected_target_ids'],np.int64)); emask=np.asarray([mask[np.flatnonzero(target['scene_ticks']==tick)[0]] for tick in bt],bool);want={'features':old['features'],'scene_ticks':old['scene_ticks'],'onset_counts':old['onset_counts'],'losses_cyclic':lease[0],'losses_static':lease[1],'target_cyclic_minus_static':lease[0]-lease[1]};wantrows={'scene_ticks':bt,'mode':bm,'nll':nll,'target_selected_mask':emask};tdir=BASE/run.stage_name('teacher',fold,day,arm);have=loadnpz(tdir/'targets.npz',bind,'teacher targets');hrows=loadnpz(tdir/'teacher_rows.npz',bind,'teacher per-onset NLL')
 for a,b,n in ((want,have,'targets'),(wantrows,hrows,'teacher rows')):
  req(set(a)==set(b),n+' keys')
  for k,v in a.items():req(np.asarray(v).dtype==b[k].dtype and np.array_equal(v,b[k]),n+'/'+k)
 req(saved['selected_ids']==sel.tolist() and saved['selected_rows_per_policy']==len(sel) and saved['rows']==len(x) and saved['class_counts']==counts.tolist() and saved['teacher_model_sha256']==sha(tdir/'model.json') and saved['target_selected_onsets']==int(mask.sum()) and saved['target_exposed_onsets']==(int(mask.sum()) if arm=='included' else 0) and saved['target_other_onsets']==int((~mask).sum()),'teacher report')
 np.savez_compressed(out/'targets.npz',**want);np.savez_compressed(out/'teacher_rows.npz',**wantrows);return {'fold':fold,'day':day,'arm':arm,'selected_ids':sel.tolist(),'selected_rows_per_policy':len(sel),'rows':len(x),'class_counts':counts.tolist(),'success':True,'gap_upper_bound':float(gn*gn/.002),'teacher_model_sha256':sha(tdir/'model.json'),'target_selected_onsets':int(mask.sum()),'target_exposed_onsets':int(mask.sum()) if arm=='included' else 0,'target_other_onsets':int((~mask).sum()),'held_labels_used':False,'no_class_rescue_or_fit_retry':True}
def fit(cfg,out,bind,fold,arm):
 run.inputs(cfg,bind); xs=[];ys=[]
 for day in run.parent.days(fold):
  rep=producer(run.stage_name('teacher',fold,day,arm),bind);req(rep['success'] and rep['gap_upper_bound']<=1e-6,'teacher cert');z=loadnpz(BASE/run.stage_name('teacher',fold,day,arm)/'targets.npz',bind,'teacher lease targets');xs.append(z['features']);ys.append(z['target_cyclic_minus_static'])
 x=np.concatenate(xs);y=np.concatenate(ys);req(x.shape==(1440,W) and y.shape==(1440,),'utility rows');mean=x.mean(0);std=x.std(0);std[std==0]=1.;d=np.column_stack((np.ones(len(x)),(x-mean)/std));normal=d.T@d+len(x)*np.eye(W+1);rhs=d.T@y;aug=np.vstack((d,np.sqrt(len(x))*np.eye(W+1)));coef=np.linalg.lstsq(aug,np.r_[y,np.zeros(W+1)],rcond=None)[0];pred=d@coef;objective=float(np.mean((pred-y)**2)/2+np.sum(coef**2)/2)
 path=BASE/run.stage_name('fit',fold,arm=arm)/'model.json';model=json.loads(path.read_text());evidence(path,bind,'saved utility model');saved=np.asarray(model['theta'],np.float64);res=float(np.max(np.abs(normal@saved-rhs))/max(1.,float(np.max(np.abs(rhs)))));req(np.max(np.abs(saved-coef))<=1e-9 and np.array_equal(np.asarray(model['mean']),mean) and np.array_equal(np.asarray(model['std']),std) and res<=1e-8 and abs(float(model['objective'])-objective)<=1e-12+1e-12*abs(objective),'utility model/certificate')
 rep=producer(run.stage_name('fit',fold,arm=arm),bind);want={'fold':fold,'arm':arm,'rows':len(y),'normal_equation_relative_residual':res,'objective':objective,'held_labels_used':False,'no_retry':True};
 for k,v in want.items():close(v,rep[k],'fit report '+k,tol=1e-9)
 np.savez_compressed(out/'fit_check.npz',prediction=pred,teacher_target=y);return want
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('roster','teacher','fit'));p.add_argument('--fold',type=int,choices=(0,1));p.add_argument('--day',type=int,choices=range(10));p.add_argument('--arm',choices=ARMS);a=p.parse_args();req(a.fold is not None,'fold');req((a.stage=='teacher')==(a.day is not None),'day');req((a.stage in ('teacher','fit'))==(a.arm is not None),'arm');run.resources.establish_resources();gate=run.resources.resource_gate();cfg,_=run.cfgload();head,dirty=repository_state(ROOT);prov={'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}};name='replay_'+run.stage_name(a.stage,a.fold,a.day,a.arm);out=BASE/name;req(not out.exists(),'append-only replay');out.mkdir(parents=True);bind=[];start=time.monotonic();report={'schema':'autorole.casas.teacher-exposure-learning-replay.v1','stage':name,'complete':False,'resources':gate,'provenance':prov,'input_bindings':bind}
 try: report.update(roster(cfg,out,bind,a.fold) if a.stage=='roster' else teacher(cfg,out,bind,a.fold,a.day,a.arm) if a.stage=='teacher' else fit(cfg,out,bind,a.fold,a.arm),complete=True)
 except Exception as e: report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[file_evidence(v,purpose='independent teacher replay') for v in sorted(out.iterdir()) if v.is_file()])
 if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(report)))+sum(v.stat().st_size for v in out.iterdir())<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(report));print(json.dumps({k:report.get(k) for k in ('stage','complete','terminal_error')}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
