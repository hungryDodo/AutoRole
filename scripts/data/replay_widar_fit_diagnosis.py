#!/usr/bin/env python3
"""Independent literal FIT-only replay for Widar diagnosis 637."""
from __future__ import annotations
import argparse,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json
import diagnose_widar_fit as primary

ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/widar_fit_diagnosis_v1';CONFIG=ROOT/'configs/tasks/widar_fit_diagnosis_v1.yaml'
MODULES=('scripts/data/replay_widar_fit_diagnosis.py','scripts/data/diagnose_widar_fit.py','src/autorole/models/widar_fit_diagnostics.py','src/autorole/models/widar_perception.py','src/autorole/models/int8_linear.py','src/autorole/utils/provenance.py')
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)):return [plain(v) for v in x]
 return x
def close(a,b,label='value'):
 if isinstance(a,dict):req(isinstance(b,dict) and set(a)==set(b),label+' keys');[close(v,b[k],label+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,(tuple,list)):req(isinstance(b,(tuple,list)) and len(a)==len(b),label+' length');[close(x,y,label+'[]') for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)):req(abs(float(a)-float(b))<=1e-12,label+' float')
 else:req(a==b,label+' exact')
def bind(path,b,purpose):b.append(file_evidence(path,purpose=purpose))
def load_npz(path,b,purpose):
 bind(path,b,purpose)
 with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def history(cheap,heavy):
 step=cheap.astype(np.float64) if heavy is None else np.concatenate((cheap,heavy),axis=1).astype(np.float64)
 req(step.ndim==2 and step.shape[1] in (13,29) and len(step)>=4,'source frontend shape')
 return np.asarray([step[i-3:i+1].reshape(-1) for i in range(3,len(step))],np.float64)
def pairs(centers,units):
 by={(u['gesture'],u['repetition'],u['receiver']):centers[i] for i,u in enumerate(units)};cross=[];receivers={}
 for r in (1,2):
  same=[];different=[];nearest=[]
  for g in range(1,7):
   choices=[]
   for h in range(1,7):
    d=float(np.mean((by[g,1,r]-by[h,2,r])**2));choices.append((d,h));(same if g==h else different).append(d);cross.append({'receiver':r,'gesture_rep1':g,'gesture_rep2':h,'same_class':g==h,'distance':d})
   order=sorted(choices);nearest.append({'gesture':g,'nearest_gesture':order[0][1],'matching_rank':next(i+1 for i,(_,h) in enumerate(order) if h==g)})
  s=float(np.mean(same));d=float(np.mean(different));receivers[str(r)]={'same_mean_distance':s,'different_mean_distance':d,'different_minus_same':d-s,'different_over_same':None if s==0 else d/s,'nearest_correct':sum(x['nearest_gesture']==x['gesture'] for x in nearest),'nearest':nearest}
 rx=[{'gesture':g,'repetition':d,'distance':float(np.mean((by[g,d,1]-by[g,d,2])**2))} for g in range(1,7) for d in (1,2)]
 return {'dimension':centers.shape[1],'cross_repetition':cross,'cross_receiver':rx,'receivers':receivers,'mean_matched_cross_receiver_distance':float(np.mean([x['distance'] for x in rx]))}
def factorial(phi,theta,q):
 W,b=theta[:-1],theta[-1];sx=float(q['input_scale']);sw=float(q['weight_scale']);qx=np.rint(np.clip(phi,-1,1)/sx).astype(np.int8);qW=np.asarray(q['W'],np.int8);qb=np.asarray(q['bias'],np.int32);bound=np.abs(qb.astype(np.int64))+127*np.abs(qW.astype(np.int64)).sum(0);req(np.all(bound<=np.iinfo(np.int32).max),'int32 bound');integer=qx.astype(np.int64)@qW.astype(np.int64)+qb.astype(np.int64);req(np.all((integer>=np.iinfo(np.int32).min)&(integer<=np.iinfo(np.int32).max)),'int32 accumulator')
 xq=qx.astype(np.float64)*sx;Wq=qW.astype(np.float64)*sw;bq=qb.astype(np.float64)*sx*sw;L00=phi@W+b;L10=xq@W+b;L01=phi@Wq+bq;L11=integer.astype(np.float64)*sx*sw;interaction=L11-L10-L01+L00;expected=(xq-phi)@(Wq-W);total=L11-L00;inp=L10-L00;weight=L01-L00;req(np.max(np.abs(interaction-expected))<=1e-12 and np.max(np.abs(total-inp-weight-interaction))<=1e-12,'factorial identities');margin=np.sort(L00,axis=1)[:,-1]-np.sort(L00,axis=1)[:,-2];linf=np.abs(total).max(1);p00=L00.argmax(1);p11=L11.argmax(1);req(np.all(margin[p11!=p00]<=2*linf[p11!=p00]+1e-12),'flip bound')
 return {'L00':L00,'L10':L10,'L01':L01,'L11':L11,'qx':qx,'integer':integer.astype(np.int32),'input_error':inp,'weight_error':weight,'interaction':interaction,'expected_interaction':expected,'total_error':total,'pred00':p00,'pred10':L10.argmax(1),'pred01':L01.argmax(1),'pred11':p11,'margin00':margin,'error_linf':linf}
def errors(a):
 out={}
 for k in ('input_error','weight_error','interaction','total_error'):
  x=a[k];out[k]={'max_abs':float(np.abs(x).max()),'RMS':float(np.sqrt(np.mean(x*x)))}
 out.update(rows=len(a['margin00']),input_only_flips=int(np.count_nonzero(a['pred10']!=a['pred00'])),weights_only_flips=int(np.count_nonzero(a['pred01']!=a['pred00'])),full_flips=int(np.count_nonzero(a['pred11']!=a['pred00'])),float_margin_min=float(a['margin00'].min()),float_margin_mean=float(a['margin00'].mean()),float_margin_max=float(a['margin00'].max()),flip_necessary_bound_PASS=True,interaction_identity_max_abs=float(np.abs(a['interaction']-a['expected_interaction']).max()))
 return out
def grid_counts(canonical,times,valid):
 zero=np.all(canonical==0,axis=(1,2,3));grid=np.arange(1,valid.size+1,dtype=np.int64).reshape(valid.shape)*1000
 hold=np.searchsorted(times,grid,side='right')-1;no_past=hold<0;safe=np.maximum(hold,0)
 stale=(~no_past)&(grid-times[safe]>5000);zero_grid=(~no_past)&(~stale)&zero[safe]
 req(np.array_equal(valid,~(no_past|stale|zero_grid)) and int((~valid).sum())==int(no_past.sum()+stale.sum()+zero_grid.sum()),'grid invalidity partition')
 return dict(zero_energy_packets=int(zero.sum()),no_past_grid_points=int(no_past.sum()),stale_grid_points=int(stale.sum()),zero_energy_grid_points=int(zero_grid.sum()))
def profile(inputs,profile,b):
 saved=json.loads((BASE/'primary'/profile/'result.json').read_text());bind(BASE/'primary'/profile/'result.json',b,'primary diagnostic report');req(saved['complete'] and saved['profile']==profile and saved['rows']==366 and saved['node_trials']==24,'primary profile')
 verify_file_evidence(saved['arrays']);arrays=load_npz(BASE/'primary'/profile/'arrays.npz',b,'primary diagnostic arrays');units=inputs['units'];raw=[];row=[];ends=[]
 for i,u in enumerate(units):
  z=u['arrays'];x=history(z['cheap_i32'],z['heavy_i8'] if profile=='full' else None);req(np.isfinite(x).all(),'finite history');raw.append(x);row.extend([i]*len(x));ends.extend(z['window_ends_us'][3:].tolist())
 X=np.vstack(raw);row=np.asarray(row,np.int32);ends=np.asarray(ends,np.int64);model=inputs['models'][profile]['float'];q=inputs['models'][profile]['quantized'];mean,std,theta=(model[k].astype(np.float64) for k in ('mean','std','theta'));req(X.shape==(366,inputs['config']['information']['profiles'][profile]) and np.array_equal(mean,X.mean(0)) and np.array_equal(std,np.maximum(X.std(0),1e-6)),'FIT scaler')
 standardized=(X-mean)/std;phi=np.clip(standardized,-6,6)/6;centroids=np.stack([phi[row==i].mean(0) for i in range(24)]);blocks={'all':np.arange(X.shape[1])}
 if profile=='full':blocks.update(cheap=np.asarray([29*t+c for t in range(4) for c in range(13)]),spectral=np.asarray([29*t+c for t in range(4) for c in range(13,28)]),validity=np.asarray([29*t+28 for t in range(4)]))
 dist={name:pairs(centroids[:,ix], [u['meta'] for u in units]) for name,ix in blocks.items()};a=factorial(phi,theta,q)
 for k,v in {'rawX':X,'phi':phi,'row_unit':row,'readout_ends_us':ends,'centroids':centroids,**a}.items():req(np.array_equal(arrays[k],v) if not np.issubdtype(np.asarray(v).dtype,np.floating) else np.allclose(arrays[k],v,rtol=0,atol=1e-12),'stored '+k)
 per=[]
 for i,u in enumerate(units):
  ix=row==i;z=u['arrays'];valid=z['grid_valid'].astype(bool);quality=grid_counts(z['canonical_i8'],z['elapsed_us'],valid)
  per.append(dict(**u['meta'],readouts=int(ix.sum()),**quality,grid_points=int(valid.size),grid_valid_points=int(valid.sum()),invalid_grid_points=int((~valid).sum()),grid_valid_fraction=float(valid.mean()),standardized_clipped_coordinates=int(np.count_nonzero(np.abs(standardized[ix])>6)),standardized_total_coordinates=int(standardized[ix].size),errors=errors({k:v[ix] for k,v in a.items()})))
 own={'schema':'autorole.widar-FIT-diagnostic-profile.v1','complete':True,'profile':profile,'rows':366,'node_trials':24,'dimension':X.shape[1],'units':per,'distances':dist,'rounding':errors(a)};close(own,{k:v for k,v in saved.items() if k!='arrays'},'profile aggregates')
 return {'profile':profile,'all_history_centroid_pairtable_factorial_dataquality_arrays_aggregates_exact':True}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.parse_args();out=BASE/'replay';req(not out.exists(),'append-only replay');out.mkdir(parents=True);head,dirty=repository_state(ROOT);b=[file_evidence(ROOT/m,purpose='committed independent diagnosis replay') for m in MODULES]+[file_evidence(CONFIG,purpose='frozen diagnosis config')];r={'schema':'autorole.widar-fit-diagnosis-independent-replay.v1','complete':False,'provenance':{'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}},'input_bindings':b};start=time.monotonic()
 try:
  inputs=primary.load_fit_inputs();b.extend(inputs['input_bindings']);reports=[profile(inputs,p,b) for p in ('cheap','full')];r.update(profiles=reports,DEV_numeric_files_opened=0,new_fits=0,new_network_requests=0,all_required_proofs_complete=True,complete=True)
 except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(r)))<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('complete','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
