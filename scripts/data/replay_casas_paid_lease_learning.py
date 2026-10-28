#!/usr/bin/env python3
"""Independent prepare/task/utility math replay for frozen paid-lease stages."""
from __future__ import annotations
import argparse, hashlib, json, resource, time
from collections import Counter
from pathlib import Path
import numpy as np
import audit_sensorscope_metadata as resources
import casas_lease_io as io
import replay_casas_local_models as history_helper
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT, BASE = io.ROOT, io.BASE; C, N, D = 11, 31, 8640
SELF = Path(__file__).relative_to(ROOT).as_posix(); HELPER = Path(history_helper.__file__).relative_to(ROOT).as_posix()
def req(x, m):
 if not x: raise ValueError(m)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x
def name(stage, fold): return 'replay_'+stage+'_f'+str(fold)
def read(name_, file):
 with np.load(BASE/name_/file,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def lp(logits):
 z=logits-logits.max(1,keepdims=True);return z-np.log(np.exp(z).sum(1,keepdims=True))
def saved_ridge_residual(design,y,theta,declared):
 normal=design.T@design+len(design)*np.eye(design.shape[1]);rhs=design.T@y
 residual=float(np.max(np.abs(normal@theta-rhs))/max(1.,float(np.max(np.abs(rhs)))))
 req(np.isfinite(residual) and residual<=1e-8 and abs(residual-declared)<=1e-12,'saved utility normal residual')
 return residual
def coarse(on,off,ticks):
 """Day-reset causal H30 rebuilt independently from prefix sums/last hits."""
 out=np.empty((len(ticks),N),np.uint8)
 for day in range(10):
  lo,hi=day*D,(day+1)*D; rows=np.flatnonzero((ticks>=lo)&(ticks<hi));
  if not len(rows):continue
  # Zero-pad each day into the independent helper's frozen 86400-tick API.
  # Only its first local day is retained, so no prior-day history can enter codes.
  pad_on=np.zeros((history_helper.T,N),np.uint16);pad_off=pad_on.copy();pad_on[:D]=on[lo:hi];pad_off[:D]=off[lo:hi]
  h=history_helper.history(pad_on,pad_off);a=(h[2][:D],h[3][:D])
  bucket=lambda x:np.where(x==0,0,np.where(x<=5,1,np.where(x<=29,2,3)))
  q=ticks[rows]-lo;out[rows]=(bucket(a[0][q])|(bucket(a[1][q])<<2)).astype(np.uint8)
 return out
def select(codes,y,ticks):
 pairs=np.asarray([(i,j) for i in range(N) for j in range(i+1,N)],np.int16);held=np.empty((5,len(y)),bool);train=np.empty_like(held);nll=np.empty((len(pairs),len(y)));pooled=np.empty(len(pairs));stats=[]
 days=ticks//D
 for d in range(5):
  held[d]=days==d;train[d]=~held[d];req(held[d].any() and train[d].any(),'inner support')
 for pi,(i,j) in enumerate(pairs):
  joint=(16*codes[:,i]+codes[:,j]).astype(np.uint8);total=0.
  for d in range(5):
   count=Counter(zip(joint[train[d]].tolist(),y[train[d]].tolist()));den=Counter(joint[train[d]].tolist());idx=np.flatnonzero(held[d]);v=np.asarray([-np.log((count[(int(joint[k]),int(y[k]))]+1)/(den[int(joint[k])]+C)) for k in idx],np.float64);nll[pi,idx]=v;total+=float(v.sum());stats.append((pi,d,count,den))
  pooled[pi]=total/len(y)
 winner=int(np.argmin(pooled));return pairs,nll,pooled,train,held,winner,stats
def prepare(cfg,b,fold):
 on,off,y,sc=io.load_source(cfg,b);ticks=np.flatnonzero(sc);days=ticks//D; outer=np.isin(days,io.days(fold));codes=coarse(on,off,ticks);p,n,score,tr,he,w,_=select(codes[outer],y[sc][outer],ticks[outer]-min(io.days(fold))*D);saved=read('prepare_f'+str(fold),'selection.npz')
 for k,v in {'codes':codes[outer],'target_ids_private':y[sc][outer],'scene_ticks':ticks[outer],'pairs':p,'held_nll':n,'pooled_NLL':score,'train_masks':tr,'held_masks':he}.items():req(k in saved and np.allclose(saved[k],v,rtol=0,atol=1e-14),'prepare '+k)
 report=io.prior('prepare_f'+str(fold),b);req(report['winner_index']==w and report['selected_pair']==p[w].tolist(),'prepare winner');return {'winner_index':w,'selected_pair':p[w].tolist(),'all_465_pair_scores_and_masks_exact':True,'held_labels_passed_to_selector':False}
def task(cfg,b,fold):
 xs=[];ys=[]
 for policy in io.POLICIES:
  for day in io.days(fold):
   stage='stream_f%d_d%d_%s'%(fold,day,policy);io.prior(stage,b);r=read(stage,'rows.npz');req(r['features'].shape[1]==806 and np.all(r['scene_ticks']//D==day),'task rows');xs.append(r['features']);ys.append(r['target_ids_private'])
 x,y=np.concatenate(xs),np.concatenate(ys);req(np.all((y>=0)&(y<C)),'fixed11 task labels');counts=np.bincount(y,minlength=C);req(np.all(counts[np.unique(y)]>0),'observed task class support')
 model_path=BASE/('fit_task_f'+str(fold))/'model.json';b.append(file_evidence(model_path,purpose='consumed frozen task model'));m=json.loads(model_path.read_text());theta=np.asarray(m['theta'],float);mean=np.asarray(m['mean'],float);std=np.asarray(m['std'],float);weights=1/counts[y];weights/=weights.mean();z=np.clip((x-mean)/std,-6,6)/6;design=np.c_[z,np.ones(len(x))];logp=lp(design@theta);loss=float(-np.mean(weights*logp[np.arange(len(y)),y])+.0005*np.sum(theta*theta));g=design.T@((np.exp(logp)-np.eye(C)[y])*(weights/len(y))[:,None])+.001*theta;gap=float(np.sum(g*g)/.002);r=io.prior('fit_task_f'+str(fold),b);req(np.allclose(mean,x.mean(0),atol=1e-12,rtol=0) and np.allclose(std,np.maximum(x.std(0),1e-6),atol=1e-12,rtol=0) and abs(loss-m['final_objective'])<=1e-9 and abs(gap-r['gap_upper_bound'])<=1e-9 and gap<=1e-6,'task certificate');return {'rows':len(y),'model_sha256':sha(model_path),'full_gradient_gap_exact':True}
def utility(cfg,b,fold):
 xs=[];ys=[]
 for day in io.days(fold):
  stage='utility_f%d_d%d'%(fold,day);io.prior(stage,b);r=read(stage,'targets.npz');xs.append(r['features']);ys.append(r['target_cyclic_minus_static'])
 x,y=np.concatenate(xs),np.concatenate(ys);mean=x.mean(0);std=x.std(0);std[std==0]=1;design=np.c_[np.ones(len(x)),(x-mean)/std];aug=np.vstack((design/np.sqrt(len(x)),np.eye(design.shape[1])));target=np.r_[y/np.sqrt(len(x)),np.zeros(design.shape[1])];theta=np.linalg.lstsq(aug,target,rcond=None)[0]
 model_path=BASE/('fit_utility_f'+str(fold))/'model.json';b.append(file_evidence(model_path,purpose='consumed frozen utility model'));model=json.loads(model_path.read_text());saved=np.asarray(model['theta'],float);saved_res=saved_ridge_residual(design,y,saved,model['normal_residual_relative_inf']);normal=design.T@design+len(x)*np.eye(design.shape[1]);rhs=design.T@y;res=float(np.max(abs(normal@theta-rhs))/max(1.,float(np.max(abs(rhs)))));pred=design@theta;objective=float(np.mean((pred-y)**2)/2+np.sum(theta**2)/2);saved_pred=design@saved;r=io.prior('fit_utility_f'+str(fold),b);req(np.allclose(theta,saved,rtol=0,atol=1e-9) and np.allclose(mean,model['mean'],rtol=0,atol=1e-12) and np.allclose(std,model['std'],rtol=0,atol=1e-12) and abs(objective-model['objective'])<=1e-9 and np.allclose(pred,saved_pred,rtol=0,atol=1e-9) and res<=1e-8 and model['normal_residual_relative_inf']<=1e-8 and r['normal_equation_relative_residual']<=1e-8,'utility fit');return {'rows':len(y),'model_sha256':sha(model_path),'least_squares_refit_exact':True,'normal_equation_relative_residual':res,'saved_coefficient_relative_residual':saved_res,'saved_manual_positive_mode_rows':int((saved_pred>0).sum()),'mode_scope':'saved-coefficient manual modes only; closed-loop mode equality belongs to the separate runtime replay'}
def main():
 resources.establish_resources();gate=resources.resource_gate()
 p=argparse.ArgumentParser();p.add_argument('stage',choices=('prepare','fit_task','fit_utility'));p.add_argument('--fold',type=int,choices=(0,1),required=True);a=p.parse_args();cfg,prov=io.cfgload();head,_=repository_state(ROOT);selfsha=hashlib.sha256(committed_bytes(ROOT/SELF,ROOT,head)).hexdigest();helpersha=hashlib.sha256(committed_bytes(ROOT/HELPER,ROOT,head)).hexdigest();req(sha(ROOT/SELF)==selfsha and sha(ROOT/HELPER)==helpersha,'committed replay sources');out=BASE/name(a.stage,a.fold);req(not out.exists(),'append-only');out.mkdir(parents=True);b=[file_evidence(ROOT/SELF,purpose='committed replay source'),file_evidence(ROOT/HELPER,purpose='independent history helper')];report={'schema':'autorole.casas.paid-lease-learning-replay.v1','stage':a.stage,'fold':a.fold,'complete':False,'resources':gate,'provenance':{**prov,'replay_commit':head,'replay_sha256':selfsha,'history_helper_sha256':helpersha},'input_bindings':b,'scope':'independent saved-artifact math replay; no optimizer trajectory or held decision claim'};start=time.monotonic()
 try:report.update({'prepare':prepare,'fit_task':task,'fit_utility':utility}[a.stage](cfg,b,a.fold),complete=True)
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[file_evidence(x,purpose='learning replay artifact') for x in sorted(out.iterdir()) if x.is_file()])
 if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(report)))+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'learning replay output cap')
 write_exclusive_json(out/'result.json',plain(report));print(json.dumps({'complete':report['complete'],'stage':a.stage,'fold':a.fold}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
