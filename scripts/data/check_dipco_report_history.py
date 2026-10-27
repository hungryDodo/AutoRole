#!/usr/bin/env python3
"""S02 finite paid-report history baseline, with no S04 access."""
from __future__ import annotations
import argparse,hashlib,itertools,json,resource,sys,time
from pathlib import Path
import numpy as np
import yaml
import audit_dipco_acoustic_proxy as sources
import check_dipco_report_filter as parent606
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.models.report_history import report_history_features
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state
ROOT=sources.ROOT;CONFIG=ROOT/'configs/tasks/dipco_report_history_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_report_history_v1'
F=('band_linear','cheap_rbf');A=('history','previous_value_cut');S=('static01','static02','static12','cyclic');D=tuple(itertools.product((0,1),repeat=3));MODULES=tuple(dict.fromkeys((*parent606.MODULES,'scripts/data/check_dipco_report_history.py','src/autorole/models/report_history.py','src/autorole/models/convex_activity.py')))
def req(x,m):
 if not x:raise ValueError(m)
def quality(y,p):
 c=np.zeros((3,3),np.int64);np.add.at(c,(y,p),1);d=c.sum(0)+c.sum(1);z=np.divide(2*np.diag(c),d,out=np.zeros(3),where=d!=0);return {'macroF1':float(z.mean()),'accuracy':float(np.trace(c)/len(y)),'confusion':c.tolist()}
def sched(n,t):return tuple(sorted((2*t+i)%3 for i in range(2))) if n=='cyclic' else tuple(map(int,n[6:]))
def masks():return {n:np.array([[i in sched(n,t) for i in range(3)] for t in range(180)],bool) for n in S}
def train_prefix_inputs(hard,y,arm):
 hard=np.asarray(hard);y=np.asarray(y);req(arm in A and hard.shape==(360,3) and hard.dtype.kind in 'iu' and np.all((hard>=0)&(hard<3)) and y.shape==(360,) and y.dtype.kind in 'iu' and np.all((y>=0)&(y<3)),'full prefix inputs')
 x=[];q=[]
 for m in masks().values():
  for d in D:x.append(report_history_features(hard[:180],m,np.asarray(d),value_history=arm=='history')['features']);q.append(y[:180])
 x=np.concatenate(x);q=np.concatenate(q);req(x.shape==(5760,30) and q.shape==(5760,),'prefix cases');return x,q
def baseline_gate(x):return set(x)==set(F) and all(v['mean_history_macroF1']-v['mean_previous_value_cut_macroF1']>=.02 and v['mean_history_NLL_nats']<=v['mean_previous_value_cut_NLL_nats']+1e-12 for v in x.values())
def frozen_contract(c):
 req(c['schema']=='autorole.dipco.report-history.v1' and c['status']=='frozen_internal_S02_finite_history_value_cut_baseline' and c['design']['families']==list(F) and c['design']['arms']==list(A) and c['design']['quota']==2 and c['design']['schedules']==list(S) and c['design']['total_runs']==128 and c['fit']['basis']=='linear' and c['fit']['ridge']==.001 and c['fit']['maxiter']==300 and c['fit']['maxfun']==500 and c['fit']['gtol']==1e-8 and c['fit']['ftol']==1e-14 and c['fit']['certificate_gap_maximum']==1e-6 and c['analysis']['minimum_mean_macroF1_gain']==.02 and c['analysis']['maximum_mean_NLL_increase_nats']==0.0,'frozen config')
def find(items,s):
 q=[Path(x['path']) for x in items if str(x['path']).endswith(s)];req(len(q)==1,'missing '+s);return q[0]
def verified_artifact(x):
 p=Path(x['path']);p=p if p.is_absolute() else ROOT/p;req(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) and p.stat().st_size==x['size_bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==x['sha256'],'fit artifact');return p
def load():
 h,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,h);c=yaml.safe_load(raw);frozen_contract(c)
 p,b=sources.authenticate_reports(c['source']['reports']);req(p['parent']['complete'] and p['replay']['complete'] and p['parent']['baseline_feasibility_gate'] is False,'606 source')
 v={'commit':h,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'module_sha256':{x:hashlib.sha256(committed_bytes(ROOT/x,ROOT,h)).hexdigest() for x in MODULES}};return c,p,b,v
def labels(p):
 with np.load(find(p['parent']['input_bindings'],'own_targets_private.npz'),allow_pickle=False) as z:y=z['S02_targets'].copy()
 req(y.shape==(360,3) and np.array_equal(y,np.broadcast_to(y[:,:1],y.shape)),'S02 labels');return y[:,0].astype(np.int64)
def hard(p,family):
 with np.load(find(p['parent']['artifacts'],'report_filter_private.npz'),allow_pickle=False) as z:x=z[family+'__hardclass'].copy()
 req(x.shape==(360,3) and x.dtype.kind in 'iu' and np.all((x>=0)&(x<3)),'hard reports');return x
def cert(m):return m['success'] and np.isfinite(m['gap_upper_bound']) and m['gap_upper_bound']<=1e-6
def fit(p,out):
 y=labels(p);rows=[]
 for family in F:
  h=hard(p,family)
  for arm in A:
   x,q=train_prefix_inputs(h,y,arm);m=fit_convex(x,q,basis='linear',ridge=.001,maxiter=300,maxfun=500,gtol=1e-8,ftol=1e-14);name=family+'__'+arm;np.savez_compressed(out/(name+'.npz'),theta=m['theta'],mean=m['mean'],std=m['std'],class_weights=m['class_weights']);row={'family':family,'arm':arm,'artifact':file_evidence(out/(name+'.npz'),purpose='frozen history decoder'),'success':m['success'],'gap_upper_bound':m['gap_upper_bound'],'gradient_norm':m['gradient_norm'],'final_objective':m['final_objective'],'trace':m['trace'],'cost':m['cost'],'optimization_certified':cert(m),'training_rows':5760,'unique_target_ticks':180,'parameter_array_bytes':1224,'effective_df_equality_claim':False}
   row.update({key:m[key] for key in ('initial_objective','nit','nfev','njev','total_calls_including_final','message','status')});rows.append(row)
   checkpoint=out/(name+'_diagnostic.json');checkpoint.write_text(json.dumps(row,sort_keys=True,indent=2,allow_nan=False)+'\n')
 (out/'fit_diagnostics.json').write_text(json.dumps({'models':rows},sort_keys=True,indent=2,allow_nan=False)+'\n');return y,rows
def cost(parent,t):
 req(all(parent[key]==t['counts'][key] for key in ('selected','delivered','pending')),'same paid jobs')
 c=parent.copy();c.pop('shared_model_bytes',None);n=c['selected'];r=6*t['counts']['delivered']+585*180;c.update(selected=n,delivered=t['counts']['delivered'],pending=t['counts']['pending'],updates=t['counts']['delivered'],transition_propagations=0,receiver_scalar_proxy=r,abstract_scalar_work_proxy=c['sender_scalar_proxy']+r,special_function_calls=c['special_function_calls']+540,current_cache_bytes=18,decoder_parameter_array_bytes=1224,shared_model_bytes=1224,modeled_array_payload_bytes=1242,cache_scope='persistent array payload excluding scratch, traces, runtime RAM, and physical memory');return c
def validate_fit(r,v):
 req(r['stage']=='fit' and r['complete'] and all(r['provenance'][key]==v[key] for key in ('commit','config_sha256','module_sha256')),'fit provenance')
 req(len(r['models'])==4 and {(x['family'],x['arm']) for x in r['models']}==set(itertools.product(F,A)),'fit roster')
 for x in r['models']:req(x['success'] is True and x['optimization_certified'] is True and np.isfinite(x['gap_upper_bound']) and 0<=x['gap_upper_bound']<=1e-6 and x['training_rows']==5760 and x['unique_target_ticks']==180,'fit certificate')
def authenticate_fit(expected,v):
 p=BASE/'fit/result.json';req(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) and hashlib.sha256(p.read_bytes()).hexdigest()==expected,'fit SHA');r=json.loads(p.read_text());validate_fit(r,v)
 for x in r['models']:verified_artifact(x['artifact'])
 for x in r['artifacts']:verified_artifact(x)
 return r,file_evidence(p,purpose='authenticated history fit result')
def evaluate(c,p,fr,out,provenance):
 validate_fit(fr,provenance);y=labels(p);models={}
 for x in fr['models']:
  with np.load(verified_artifact(x['artifact']),allow_pickle=False) as z:models[(x['family'],x['arm'])]={'basis':'linear',**{k:z[k].copy() for k in ('theta','mean','std','class_weights')}}
 rows=[];arrays={};summary={}
 for family in F:
  hs=hard(p,family);familyrows=[]
  for name,mask in masks().items():
   for d in D:
    parent=next(x for x in p['parent']['rows'] if x['family']==family and x['schedule']==name and x['delay']==list(d) and x['mode']=='latest')
    for arm in A:
     t=report_history_features(hs[180:],mask,np.asarray(d),value_history=arm=='history');pr=predict_proba(models[(family,arm)],t['features']);req(np.isfinite(pr).all() and np.all(pr>0) and np.allclose(pr.sum(1),1,atol=1e-12,rtol=0),'probabilities');pred=pr.argmax(1).astype(np.uint8);q=quality(y[180:],pred);ident=f'{family}_{name}_d{"".join(map(str,d))}_{arm}';row={'id':ident,'family':family,'schedule':name,'delay':list(d),'arm':arm,'quality':q,'class2_recall':q['confusion'][2][2]/sum(q['confusion'][2]),'NLL_nats':float(-np.mean(np.log(pr[np.arange(180),y[180:]]))),'costs':cost(parent['costs'],t)};rows.append(row);familyrows.append(row);arrays.update({ident+'__features':t['features'],ident+'__latest_source_tick':t['latest_source_tick'],ident+'__previous_source_tick':t['previous_source_tick'],ident+'__assimilations':t['assimilations'],ident+'__predictions':pred,ident+'__probabilities':pr})
  h=[x for x in familyrows if x['arm']=='history'];v=[x for x in familyrows if x['arm']=='previous_value_cut'];summary[family]={'mean_history_macroF1':float(np.mean([x['quality']['macroF1'] for x in h])),'mean_previous_value_cut_macroF1':float(np.mean([x['quality']['macroF1'] for x in v])),'mean_history_NLL_nats':float(np.mean([x['NLL_nats'] for x in h])),'mean_previous_value_cut_NLL_nats':float(np.mean([x['NLL_nats'] for x in v]))}
 req(len(rows)==128,'roster');np.savez_compressed(out/'trajectories_private.npz',**arrays);return rows,summary
def main():
 a=argparse.ArgumentParser();a.add_argument('stage',choices=('fit','evaluate'));a.add_argument('--fit-sha');args=a.parse_args();stage=args.stage;req(stage=='fit' or args.fit_sha,'evaluate requires --fit-sha');c,p,b,v=load();out=sources.headers.metadata.output_guard(BASE/stage);out.mkdir(parents=True,exist_ok=False);start=time.monotonic();r={'schema':'autorole.dipco.report-history-result.v1','stage':stage,'complete':False,'provenance':v,'input_bindings':b,'S04_scores_computed':False,'new_GETs':0,'neural_heads_refit':False,'parent606_fixed_gate_remains_false':True,'parent603_and599_gates_remain_false':True}
 try:
  sources.headers.metadata.archive.establish_resources();r['resources']=sources.headers.metadata.archive.resource_gate()
  if stage=='fit':
   _,m=fit(p,out);r['models']=m;req(all(x['optimization_certified'] for x in m),'certificates before tail');r.update(complete=True,labels_source='S02 first180 only')
  else:
   fr,fitbind=authenticate_fit(args.fit_sha,v);r['input_bindings'].append(fitbind);r['input_bindings'].extend(x['artifact'] for x in fr['models']);rows,s=evaluate(c,p,fr,out,v);r.update(complete=True,models=fr['models'],rows=rows,summaries=s,baseline_feasibility_gate=baseline_gate(s))
 except Exception as e:r['terminal_error']=f'{type(e).__name__}: {e}'
 r.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,artifacts=[file_evidence(x,purpose='history decoder artifact') for x in sorted(out.iterdir()) if x.is_file()]);body=(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();req(len(body)+sum(x.stat().st_size for x in out.iterdir() if x.is_file())<=8<<20,'output cap');sources.headers.metadata.archive.exclusive(out/'result.json',body);return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
