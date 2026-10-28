#!/usr/bin/env python3
"""Independent arithmetic replay of retained paid-lease audit artifacts."""
from __future__ import annotations
import argparse,csv,hashlib,json,resource,sys,time
from pathlib import Path
import numpy as np
import audit_casas_paid_lease as producer
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=producer.ROOT; BASE=ROOT/'outputs/p1r_activity/casas_lease_audit_v1'; CONFIG=ROOT/'configs/tasks/casas_lease_audit_v1.yaml'
MODULES=('scripts/data/replay_casas_lease_audit.py','scripts/data/audit_casas_paid_lease.py','scripts/data/casas_lease_audit_math.py','src/autorole/models/soft_code.py','src/autorole/data/casas_lease_learning.py','src/autorole/utils/provenance.py')
W,C=806,11
def req(x,s):
 if not x: raise ValueError(s)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [plain(v) for v in x]
 return x
def fx(x,n):
 x=np.asarray(x,np.float64); req(x.ndim==2 and x.shape[1]==W and len(x) and np.isfinite(x).all(),n+' features'); return x
def nll(m,x,y):
 x=fx(x,'task'); y=np.asarray(y); req(y.shape==(len(x),) and y.dtype.kind in 'iu' and y.dtype.kind!='b' and np.all((y>=0)&(y<C)),'labels')
 mean,std,th=(np.asarray(m[k],np.float64) for k in ('mean','std','theta')); req(mean.shape==std.shape==(W,) and th.shape==(W+1,C) and np.all(std>0),'task model')
 req(np.isfinite(mean).all() and np.isfinite(std).all() and np.isfinite(th).all(),'finite task model')
 z=np.clip((x-mean)/std,-6,6)/6; a=np.column_stack((z,np.ones(len(x))))@th; a-=a.max(1,keepdims=True); lp=a-np.log(np.exp(a).sum(1,keepdims=True)); return np.minimum(-lp[np.arange(len(x)),y],-np.log(1e-300))
def uscore(m,x):
 x=fx(x,'utility'); th,mean,std=(np.asarray(m[k],np.float64) for k in ('theta','mean','std')); req(th.shape==(W+1,) and mean.shape==std.shape==(W,) and np.all(std>0),'utility model'); return th[0]+((x-mean)/std)@th[1:]
def close(a,b,p='value'):
 if isinstance(a,dict):
  req(isinstance(b,dict) and set(a)==set(b),p+' keys'); [close(v,b[k],p+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,(list,tuple)):
  req(isinstance(b,(list,tuple)) and len(a)==len(b),p+' length'); [close(x,y,p+'[]') for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)): req(np.isfinite(a) and np.isfinite(b) and abs(float(a)-float(b))<=1e-12+1e-12*abs(float(b)),p+' float')
 else: req(a==b,p+' exact')
def npzcheck(path,want,bind):
 with np.load(path,allow_pickle=False) as z:
  req(set(z.files)==set(want),'npz keys '+path.name)
  for k,v in want.items():
   actual=z[k];expected=np.asarray(v)
   req(actual.dtype==expected.dtype and actual.shape==expected.shape,'npz schema '+path.name+'/'+k)
   req(np.allclose(actual,expected,rtol=0,atol=1e-12) if expected.dtype.kind=='f' else np.array_equal(actual,expected),'npz '+path.name+'/'+k)
 bind.append(file_evidence(path,purpose='producer audit vector comparison'))
def tables(path,want,bind):
 with path.open(newline='') as f: got=list(csv.DictReader(f))
 req(len(got)==len(want),'table length '+path.name)
 for a,b in zip(got,want):
  req(set(a)==set(b),'table keys '+path.name)
  for k,v in b.items():
   if v is None: req(a[k]=='','table null')
   elif isinstance(v,(float,np.floating)): req(abs(float(a[k])-float(v))<=1e-12+1e-12*abs(float(v)),'table float')
   else: req(a[k]==str(v),'table exact')
 bind.append(file_evidence(path,purpose='producer audit table comparison'))
def readout(d,f):
 out,q,cl,means={},[],[],{}; sy=d['groups']['train']['fixed_cyclic']['target_ids_private']; support=np.bincount(sy,minlength=C)
 for split,pols in d['groups'].items():
  means[split]={}
  for pol,r in pols.items():
   y,x,t=(r[k] for k in ('target_ids_private','features','scene_ticks')); v=nll(d['head'],x,y); pre=split+'__'+pol; out.update({pre+'__nll':v,pre+'__y':y,pre+'__ticks':t}); means[split][pol]=float(v.mean())
   q.append({'fold':f,'split':split,'policy':pol,'onsets':len(y),'NLL_nats_per_onset':float(v.mean()),'source':'nll_rows.npz','source_fields':pre+'__nll','direction':'lower_is_better','units':'nats/onset'})
   for c in range(C):
    mask=y==c; cl.append({'fold':f,'split':split,'policy':pol,'class_id':c,'training_unique_class_onsets':int(support[c]),'scored_class_onsets':int(mask.sum()),'NLL_nats_per_class_onset':float(v[mask].mean()) if mask.any() else None,'source_fields':pre+'__y,'+pre+'__nll','units':'onsets,nats/class-onset'})
 return out,q,cl,means,support
def forecast(m,t):
 x=fx(t['features'],'teacher'); a,b,c=(np.asarray(t[k],np.float64) for k in ('losses_cyclic','losses_static','onset_counts')); z=np.asarray(t['target_cyclic_minus_static'],np.float64); req(a.shape==b.shape==c.shape==z.shape==(len(x),) and np.all(c>=0) and np.allclose(z,a-b,rtol=0,atol=1e-12) and np.all((c!=0)|((a==0)&(b==0))),'teacher target guard')
 p=uscore(m,x); mode=(p>0).astype(np.uint8); tm=(z>0).astype(np.uint8); chosen=np.where(mode,b,a); regret=chosen-np.minimum(a,b); ne=c>0; on=int(c.sum()); req(on>0,'onsets')
 rate=lambda mask:None if not mask.any() else float(np.mean(mode[mask]!=tm[mask]))
 return {'prediction':p,'modes':mode,'target_modes':tm,'regret':regret},{'MSE_all':float(np.mean((p-z)**2)),'MSE_nonempty':None if not ne.any() else float(np.mean((p[ne]-z[ne])**2)),'zero_predictor_MSE':float(np.mean(z**2)),'zero_predictor_MSE_nonempty':None if not ne.any() else float(np.mean(z[ne]**2)),'target_mean':float(z.mean()),'prediction_mean':float(p.mean()),'target_mean_nonempty':None if not ne.any() else float(z[ne].mean()),'prediction_mean_nonempty':None if not ne.any() else float(p[ne].mean()),'mode_disagreement_all':rate(np.ones(len(x),bool)),'mode_disagreement_nonempty':rate(ne),'empty_leases':int((~ne).sum()),'leases':len(x),'onsets':on,'selected_loss_sum':float(chosen.sum()),'always_cyclic_loss_sum':float(a.sum()),'always_static_loss_sum':float(b.sum()),'hindsight_loss_sum':float(np.minimum(a,b).sum()),'regret_sum':float(regret.sum()),'regret_nats_per_onset':float(regret.sum()/on)}
def anchor(m,a,o,s):
 a,o=fx(a,'anchor cyclic'),fx(o,'anchor own'); s=np.asarray(s); req(a.shape==o.shape and s.shape==(len(o),) and s.dtype.kind in 'iu' and np.all((s==0)|(s==1)),'anchor inputs')
 # Deliberately one invocation per boundary: this is the retained runtime shape.
 ascore=np.asarray([uscore(m,row[None])[0] for row in a]); oscore=np.asarray([uscore(m,row[None])[0] for row in o]); am=(ascore>0).astype(np.uint8); om=(oscore>0).astype(np.uint8); req(np.array_equal(om,s),'saved modes')
 d=am!=om; cols=[7+26*n for n in range(31)]
 return {'anchor_scores':ascore,'own_scores':oscore,'anchor_modes':am,'own_modes':om,'disagree':d},{'count':int(len(o)),'disagreement_count':int(d.sum()),'disagreement_rate':float(d.mean()),'staticfrac':float(om.mean()),'mean_paid_known_fraction':float(o[:,cols].mean()),'anchor_static_fraction':float(am.mean()),'own_static_fraction':float(om.mean()),'anchor_mean_paid_known_fraction':float(a[:,cols].mean()),'own_mean_paid_known_fraction':float(o[:,cols].mean())}
def state(a,b,c,d):
 a,b,c,d=(fx(v,'state') for v in (a,b,c,d)); req(a.shape==b.shape==c.shape==d.shape,'state shape'); l0,l1=np.abs(a-c).sum(1),np.abs(b-d).sum(1); e0,e1=l0==0,l1==0
 return {'cyclic_exactmatches':e0,'static_exactmatches':e1,'cyclic_L1norms':l0,'static_L1norms':l1},{'rows':int(len(l0)),'cyclic_exact_count':int(e0.sum()),'static_exact_count':int(e1.sum()),'cyclic_exact_rate':float(e0.mean()),'static_exact_rate':float(e1.mean()),'cyclic_L1_mean':float(l0.mean()),'static_L1_mean':float(l1.mean()),'cyclic_L1_max':float(l0.max()),'static_L1_max':float(l1.max())}
def stage(name,bind): return producer.prior(name,bind)
def fold(cfg,out,bind,f):
 producer.Inputs(cfg,bind); d=producer.collect(cfg,bind,f); saved=stage('fold'+str(f),bind); nr,rr,cr,means,support=readout(d,f); fa,fs=forecast(d['utility'],d['target']); bd=d['boundary']; aa,ast=anchor(d['utility'],bd['fixed_cyclic']['features'],bd['learned']['features'],bd['learned']['modes']); br=d['branch']; mode=br['scene_ticks_and_mode'][:,1]; req(np.all(np.isin(mode,[0,1])),'branch modes'); x0,x1=br['features'][mode==0],br['features'][mode==1]
 for x,p,key,m in ((x0,'fixed_cyclic','losses_cyclic',0),(x1,'fixed_static','losses_static',1)):
  rows=d['groups']['train'][p]; req(np.array_equal(br['scene_ticks_and_mode'][mode==m,0],rows['scene_ticks']),'branch tick alignment'); req(abs(float(nll(d['head'],x,rows['target_ids_private']).sum())-float(d['target'][key].sum()))<=1e-9,'branch target NLL')
 sa,ss=state(x0,x1,d['groups']['train']['fixed_cyclic']['features'],d['groups']['train']['fixed_static']['features']); bn={'cyclic':float(nll(d['head'],x0,d['groups']['train']['fixed_cyclic']['target_ids_private']).mean()),'static':float(nll(d['head'],x1,d['groups']['train']['fixed_static']['target_ids_private']).mean())}
 gt=means['train']['fixed_cyclic']-means['train']['fixed_static']; gh=means['held']['fixed_cyclic']-means['held']['fixed_static']; result={'fold':f,'readout':{'G_train_nats_per_onset':gt,'G_held_nats_per_onset':gh,'G_change_nats_per_onset':gh-gt,'relative_cyclic_optimism_pattern':bool(gh>gt),'policy_means':means,'training_unique_class_counts':support.tolist()},'forecast':fs,'anchor':ast,'state_support':ss,'readout_rows':rr,'class_rows':cr,'alignment_scope':'same-tick control trajectory only; not absence from all teacher training feature support','branch_NLL_nats_per_onset':bn}
 for k,v in result.items(): close(v,saved[k],'producer.'+k)
 files={'nll_rows.npz':nr,'forecast.npz':{**fa,'scene_ticks':d['target']['scene_ticks']},'anchor.npz':{**aa,'scene_ticks':bd['learned']['scene_ticks']},'state_support.npz':{**sa,'cyclic_branch_nll':nll(d['head'],x0,d['groups']['train']['fixed_cyclic']['target_ids_private']),'static_branch_nll':nll(d['head'],x1,d['groups']['train']['fixed_static']['target_ids_private']),'scene_ticks':d['groups']['train']['fixed_cyclic']['scene_ticks']}}
 for n,v in files.items(): npzcheck(BASE/('fold'+str(f))/n,v,bind); np.savez_compressed(out/n,**v)
 tables(BASE/('fold'+str(f))/'readout.csv',rr,bind); tables(BASE/('fold'+str(f))/'class_support.csv',cr,bind)
 return result|{'scope':'independent arithmetic replay of descriptive retained artifacts; no fit, rollout, gate change, or held conditional regret'}
def ownprior(name,bind,prov):
 p=BASE/name/'result.json'; r=json.loads(p.read_text()); req(r.get('complete') is True and r.get('schema')=='autorole.casas.lease-audit-replay-result.v1' and r.get('stage')==name and all(r['provenance'][k]==prov[k] for k in ('commit','config_sha256','module_sha256')),'replay identity '+name)
 req(r['elapsed_seconds']<=25 and r['resources']['address_space_limit_bytes']<=1<<30,'replay resource bounds')
 for e in (*r['artifacts'],*r['input_bindings']): verify_file_evidence(e)
 bind.append(file_evidence(p,purpose='complete independent replay '+name)); return r
def summary(out,bind,prov):
 rows=[ownprior('replay_fold'+str(f),bind,prov) for f in (0,1)]; req({r['fold'] for r in rows}=={0,1},'both replay folds'); pats=[r['readout']['relative_cyclic_optimism_pattern'] for r in rows]; changes=sum(r['anchor']['disagreement_count'] for r in rows); result={'folds':[{k:r[k] for k in ('fold','readout','forecast','anchor','state_support','branch_NLL_nats_per_onset')} for r in rows],'relative_cyclic_optimism_lacks_support_on_both_folds':not any(pats),'anchor_action_sensitivity_rejected':changes==0,'anchor_action_disagreements':changes,'parent616_gate_unchanged_false':True,'claim_boundary':'descriptive patterns do not identify self-fit causality, harmful distribution shift, held conditional regret or paper mechanism','next_design_requires':'cause-specific falsifier and size-matched control; no retuning of616'}
 saved=stage('summarize',bind)
 for k,v in result.items(): close(v,saved[k],'producer summary.'+k)
 return result
def main():
 p=argparse.ArgumentParser(description=__doc__); p.add_argument('stage',choices=('fold','summarize')); p.add_argument('--fold',type=int,choices=(0,1)); a=p.parse_args(); req((a.stage=='fold')==(a.fold is not None),'fold argument'); producer.resources.establish_resources(); gate=producer.resources.resource_gate(); cfg,_=producer.cfgload(); head,dirty=repository_state(ROOT); prov={'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}}; name='replay_fold'+str(a.fold) if a.stage=='fold' else 'replay_summarize'; out=BASE/name; req(not out.exists(),'append-only replay'); out.mkdir(parents=True); bind=[]; t=time.monotonic(); r={'schema':'autorole.casas.lease-audit-replay-result.v1','stage':name,'complete':False,'resources':gate,'provenance':prov,'input_bindings':bind}
 try: r.update(fold(cfg,out,bind,a.fold) if a.stage=='fold' else summary(out,bind,prov),complete=True)
 except Exception as e: r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[file_evidence(x,purpose='independent arithmetic replay') for x in sorted(out.iterdir()) if x.is_file()])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(r)))+sum(x.stat().st_size for x in out.iterdir())<=8<<20,'output cap'); write_exclusive_json(out/'result.json',plain(r)); print(json.dumps({k:r.get(k) for k in ('stage','complete','terminal_error')})); return 0 if r['complete'] else 1
if __name__=='__main__': raise SystemExit(main())
