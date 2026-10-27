#!/usr/bin/env python3
"""Frozen shared FIFO/LIFO receiver-readout control, conditional on C qualification."""
from __future__ import annotations
import argparse, ast, csv, hashlib, json, resource, sys, time, zipfile
from pathlib import Path
import numpy as np
import yaml
import run_casas_local_history as pilot
from autorole.data.casas_context import receiver_features
from autorole.models.convex_activity import fit_convex, predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, write_exclusive_json

ROOT=pilot.ROOT; BASE=ROOT/'outputs/p1r_activity/casas_common_receiver_v1'; CONFIG=ROOT/'configs/tasks/casas_common_receiver_v1.yaml'
POLICIES=('fifo','lifo'); CASES=tuple(p+'_'+s for p in POLICIES for s in ('train','assessment'))
MODULES=('scripts/data/run_casas_common_receiver.py','src/autorole/data/casas_context.py','src/autorole/models/convex_activity.py','src/autorole/utils/provenance.py')
def req(x,m):
 if not x: raise ValueError(m)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)): return [plain(v) for v in x]
 return x
def bind(path,purpose): return file_evidence(path,purpose=purpose)
def summary():
 path=ROOT/'outputs/p1r_activity/casas_queue_ring_v1/summary/result.json'; value=json.loads(path.read_bytes())
 req(value.get('schema')=='autorole.casas.queue-ring-summary.v1' and value.get('complete') is True and value.get('qualified') is True,'unqualified 611 summary')
 cases=value.get('cases'); req(isinstance(cases,dict) and set(cases)==set(CASES),'611 case set'); queue_cfg=ROOT/'configs/tasks/casas_queue_ring_v1.yaml'; queue_sha=sha(queue_cfg)
 parent={Path(x['path']).resolve():x for x in value.get('input_bindings',[]) if isinstance(x,dict) and 'path' in x}
 out=[]
 for name in CASES:
  row=cases[name]; req(row.get('complete') is True and row.get('C_parity') is True,'611 incomplete C parity '+name)
  layout=row.get('layout',{}); req(layout.get('charged_payload_bytes')==143 and layout.get('charged_host_bytes',248)<=247,'611 layout '+name)
  p=ROOT/row['result_path']; req(p.resolve() in parent and p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) and sha(p)==parent[p.resolve()].get('sha256'),'611 binding '+name)
  actual=json.loads(p.read_bytes()); req(actual.get('schema')=='autorole.casas.queue-ring-result.v1' and actual.get('complete') is True and actual.get('policy')+'_'+actual.get('split')==name and actual.get('provenance',{}).get('config_sha256')==queue_sha and actual.get('layout')==layout,'611 actual case '+name)
  for item in actual.get('artifacts',[]):
   ap=Path(item['path']); req(ap.is_file() and ap.stat().st_size==item['size_bytes'] and sha(ap)==item['sha256'],'611 changed artifact')
  row['actual']=actual; out.append(bind(p,'qualified C queue '+name))
 return value,[bind(path,'qualified queue summary'),*out]
def cfgload():
 head,dirty=repository_state(ROOT); raw=committed_bytes(CONFIG,ROOT,head); cfg=yaml.safe_load(raw)
 req(cfg['schema']=='autorole.casas.common-receiver.v1' and cfg['status']=='frozen_exploratory_common_readout_probe_conditional_on_queue_qualification' and cfg['source']['train_ticks']==[0,86400] and cfg['source']['assessment_ticks']==[86400,120960] and cfg['training']['receiver']=='one_linear_softmax_head_and_one_common_scaler_for_both_policies' and cfg['evaluation']['policy_changes'].startswith('none_FIFO_LIFO') and cfg['training']['optimizer']==dict(basis='linear',n_classes=11,ridge=.001,maxiter=300,maxfun=500,gtol=1e-8,ftol=1e-14),'frozen common config')
 return cfg,{'commit':head,'git_status':dirty.splitlines(),'config_sha256':hashlib.sha256(raw).hexdigest(),'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES},'argv':sys.argv}
def module_now(): return {p:sha(ROOT/p) for p in MODULES}
def trace(policy,split):
 report,edge=pilot.prior(('receiver_' if split=='train' else 'assess_')+policy); path=pilot.BASE/(('receiver_' if split=='train' else 'assess_')+policy)/'trace.npz'
 with np.load(path,allow_pickle=False) as z: obs={k:z[k].copy() for k in z.files}
 req({'observed_on','observed_off','current_known','context_cache','context_source_age'}<=set(obs),'610 receiver trace'); return obs,edge,bind(path,'authenticated 610 receiver trace')
def private_interval(path,key,start,end):
 # Decode only the requested numeric interval; do not materialize a whole NPZ member.
 with zipfile.ZipFile(path) as archive, archive.open(key+'.npy') as stream:
  req(stream.read(6)==b'\x93NUMPY','NPY magic'); version=tuple(stream.read(2)); req(version in ((1,0),(2,0)),'NPY version')
  width=2 if version==(1,0) else 4; length=int.from_bytes(stream.read(width),'little'); req(0<length<65536,'NPY header bound')
  header=ast.literal_eval(stream.read(length).decode('latin1')); dtype=np.dtype(header['descr'])
  req(header['shape']==(120960,) and header['fortran_order'] is False and not dtype.hasobject and dtype.kind in 'iub' and 0<=start<end<=120960,'private interval header')
  skip=start*dtype.itemsize
  while skip:
   block=stream.read(min(skip,65536)); req(bool(block),'private interval skip'); skip-=len(block)
  data=stream.read((end-start)*dtype.itemsize); req(len(data)==(end-start)*dtype.itemsize,'private interval truncated')
 return np.frombuffer(data,dtype=dtype).copy()
def labels(cfg,split):
 start,end=cfg['source'][split+'_ticks']; p=ROOT/cfg['source']['path']; req(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(ROOT) and sha(p)==cfg['source']['sha256'],'label NPZ SHA')
 y=private_interval(p,'target_ids',start,end); scored=private_interval(p,'scored_mask',start,end)
 req(y.shape==scored.shape==(end-start,) and y.dtype.kind in 'iu' and scored.dtype==bool and np.all((y[scored]>=0)&(y[scored]<11)),'private labels'); return y,scored,bind(p,'target_ids/scored_mask slices only')
def metrics(y,p):
 pred=p.argmax(1); cm=np.bincount(11*y.astype(int)+pred,minlength=121).reshape(11,11); den=cm.sum(0)+cm.sum(1); f=np.divide(2*np.diag(cm),den,out=np.zeros(11),where=den>0)
 return {'macroF1':float(f.mean()),'NLL_nats_per_onset':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),'confusion':cm.tolist(),'onsets':len(y)}
def digest(obs):
 out=hashlib.sha256()
 for start in range(0,len(obs['observed_on']),512):
  out.update(receiver_features(obs,np.arange(start,min(start+512,len(obs['observed_on'])))).astype('<f8',copy=False).tobytes())
 return out.hexdigest()
def predict(obs,model):
 out=hashlib.sha256(); p=np.empty((len(obs['observed_on']),11),np.float64)
 for start in range(0,len(p),512):
  x=receiver_features(obs,np.arange(start,min(start+512,len(p)))); out.update(x.astype('<f8',copy=False).tobytes()); p[start:start+len(x)]=predict_proba(model,x)
 return p,out.hexdigest()
def model_path(): return BASE/'fit/model.json'
def read_model():
 value=json.loads(model_path().read_text()); return {k:np.asarray(value[k],np.float64) if k in ('theta','mean','std','class_weights') else value[k] for k in value}
def fit(cfg,out,bindings):
 q,queue_bindings=summary(); bindings.extend(queue_bindings)
 xs=[]; masks=[]
 for policy in POLICIES:
  obs,parent,tb=trace(policy,'train'); bindings.extend((parent,tb)); masks.append(obs)
 y,scored,edge=labels(cfg,'train'); bindings.append(edge)
 for obs in masks: xs.append(receiver_features(obs,np.flatnonzero(scored)))
 X=np.vstack(xs); Y=np.concatenate((y[scored],y[scored])); opt=cfg['training']['optimizer']; result=fit_convex(X,Y,**opt)
 write_exclusive_json(out/'model.json',plain(result)); req(result['success'] and result['gap_upper_bound']<=1e-6,'common fit certificate')
 return {'rows':len(X),'class_counts':np.bincount(Y,minlength=11).tolist(),'success':result['success'],'gap_upper_bound':result['gap_upper_bound'],'model_sha256':sha(out/'model.json'),'assessment_labels_used':False,'qualified_queue_payload_bytes_per_node':max(v['layout']['charged_payload_bytes'] for v in q['cases'].values())}
def evaluate(cfg,out,bindings,policy):
 req(model_path().is_file(),'missing completed fit'); fitreport=json.loads((BASE/'fit/result.json').read_bytes()); req(fitreport.get('complete') and fitreport.get('success') and fitreport.get('gap_upper_bound',np.inf)<=1e-6 and fitreport.get('provenance',{}).get('config_sha256')==hashlib.sha256(CONFIG.read_bytes()).hexdigest() and fitreport.get('provenance',{}).get('module_sha256')==module_now() and fitreport.get('model_sha256')==sha(model_path()),'uncertified fit')
 bindings.extend((bind(BASE/'fit/result.json','certified common fit'),bind(model_path(),'frozen shared model and scaler')))
 q,queue_bindings=summary(); bindings.extend(queue_bindings); obs,parent,tb=trace(policy,'assessment'); bindings.extend((parent,tb)); model=read_model(); p,digest=predict(obs,model)
 y,scored,edge=labels(cfg,'assessment'); bindings.append(edge); np.savez_compressed(out/'predictions.npz',probabilities=p,target_ids_private=y[scored],scored_mask=scored)
 days=[metrics(y[i:i+8640][scored[i:i+8640]],p[i:i+8640][scored[i:i+8640]]) for i in range(0,len(y),8640)]
 old=json.loads((pilot.BASE/('assess_'+policy)/'result.json').read_bytes())['costs']; costs={'all_tick_receiver_calls':len(y),'all_tick_receiver_MACs':int(len(y)*806*11),'readout_model_scaler_bytes':int(model['theta'].nbytes+model['mean'].nbytes+model['std'].nbytes),'queue_payload_bytes_per_node':143,'queue_host_bytes_per_node':max(v['layout']['charged_host_bytes'] for v in q['cases'].values()),'queue_logical_work':q['cases'][policy+'_assessment']['actual']['logical_costs'],'authenticated_610_TX_RX_reports_B12_maxbytes':{k:old[k] for k in ('TX_bytes','RX_bytes','reports','B12_overflows','max_bytes_per_tick')},'source_fields':'611 cases.*.actual.logical_costs/layout; authenticated 610 assess costs'}
 return {'policy':policy,'metrics':metrics(y[scored],p[scored]),'days':days,'all_tick_feature_sha256':digest,'costs':costs,'model_sha256':sha(model_path())}
def summarize(cfg,out,bindings):
 rows={}
 for p in POLICIES:
  r=json.loads((BASE/('evaluate_'+p)/'result.json').read_bytes()); req(r.get('complete') and r.get('model_sha256')==sha(model_path()),'incomplete evaluation '+p); bindings.append(bind(BASE/('evaluate_'+p)/'result.json','common readout evaluation')); rows[p]=r
 daily=[rows['lifo']['days'][i]['macroF1']-rows['fifo']['days'][i]['macroF1'] for i in range(4)]; f=rows['lifo']['metrics']['macroF1']-rows['fifo']['metrics']['macroF1']; n=rows['lifo']['metrics']['NLL_nats_per_onset']-rows['fifo']['metrics']['NLL_nats_per_onset']
 table=[{'policy':p,'macroF1':rows[p]['metrics']['macroF1'],'NLL_nats_per_onset':rows[p]['metrics']['NLL_nats_per_onset'],'source':'evaluate_'+p+'/result.json','source_fields':'metrics.macroF1,metrics.NLL_nats_per_onset','units':'unitless,nats/onset'} for p in POLICIES]
 with (out/'quality.csv').open('x',newline='') as file:
  writer=csv.DictWriter(file,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
 dayrows=[{'day':i+1,'LIFO_minus_FIFO_macroF1':d,'units':'unitless','source_fields':'evaluate_lifo/result.json:days[%d].macroF1 minus evaluate_fifo/result.json:days[%d].macroF1'%(i,i)} for i,d in enumerate(daily)]
 with (out/'paired_days.csv').open('x',newline='') as file:
  writer=csv.DictWriter(file,fieldnames=list(dayrows[0]));writer.writeheader();writer.writerows(dayrows)
 gate={'macroF1_minimum':.02,'NLL_maximum':0.,'positive_days_minimum':2,'observed_macroF1':f,'observed_NLL':n,'observed_positive_days':sum(x>0 for x in daily),'positive':bool(f>=.02 and n<=0 and sum(x>0 for x in daily)>=2)}; write_exclusive_json(out/'frozen_gate.json',gate)
 separate={p:json.loads((pilot.BASE/('assess_'+p)/'result.json').read_text())['metrics'] for p in POLICIES}
 return {'table':table,'LIFO_minus_FIFO':{'macroF1':f,'NLL_nats_per_onset':n,'daily_macroF1':daily,'positive_days':sum(x>0 for x in daily)},'positive':gate['positive'],'separate_receiver_reference_descriptive_only':separate,'interpretation':'common-head control only; no recency causality claim'}
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=('fit','evaluate','summarize')); ap.add_argument('--policy',choices=POLICIES); a=ap.parse_args(); req((a.stage=='evaluate')==(a.policy is not None),'policy only for evaluate')
 pilot.source.sources.headers.metadata.archive.establish_resources(); resources=pilot.source.sources.headers.metadata.archive.resource_gate(); cfg,prov=cfgload(); out=BASE/(a.stage if a.stage!='evaluate' else 'evaluate_'+a.policy); req(not out.exists(),'append-only'); out.mkdir(parents=True); start=time.monotonic(); bindings=[]; report={'schema':'autorole.casas.common-receiver-result.v1','complete':False,'stage':a.stage,'resources':resources,'provenance':prov,'input_bindings':bindings}
 try:
  value=fit(cfg,out,bindings) if a.stage=='fit' else evaluate(cfg,out,bindings,a.policy) if a.stage=='evaluate' else summarize(cfg,out,bindings); report.update(value,complete=True)
 except Exception as e: report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[bind(p,'common receiver artifact') for p in sorted(out.iterdir()) if p.is_file()])
 if report['elapsed_seconds']>25: report.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(report)))+sum(p.stat().st_size for p in out.iterdir())<=8<<20,'output cap'); write_exclusive_json(out/'result.json',plain(report)); print(json.dumps({'stage':a.stage,'complete':report['complete']})); return 0 if report['complete'] else 1
if __name__=='__main__': raise SystemExit(main())
