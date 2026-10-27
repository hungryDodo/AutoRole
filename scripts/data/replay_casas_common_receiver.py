#!/usr/bin/env python3
"""Independent replay for the frozen shared FIFO/LIFO receiver control."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import run_casas_common_receiver as common
import replay_casas_local_observations as projection
from autorole.utils.provenance import committed_bytes, file_evidence

ROOT=common.ROOT;BASE=common.BASE;P=('fifo','lifo');C=11
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 return x
def evidence(p,purpose):return file_evidence(p,purpose=purpose)
def production(stage,bindings):
 path=BASE/stage/'result.json';r=json.loads(path.read_text())
 req(r['complete'] and r['provenance']['config_sha256']==sha(common.CONFIG) and r['provenance']['module_sha256']==common.module_now(),'production stage identity')
 for item in r['artifacts']:
  p=Path(item['path']);req(p.is_file() and p.stat().st_size==item['size_bytes'] and sha(p)==item['sha256'],'changed producer artifact')
 bindings.append(evidence(path,'authenticated frozen producer stage'));return r
def model(path):
 m=json.loads(Path(path).read_text());[m.__setitem__(k,np.asarray(m[k],np.float64)) for k in ('theta','mean','std','class_weights')];return m
def features(obs,rows):return projection.receiver_features(obs,rows)
def digest(obs):
 h=hashlib.sha256()
 for a in range(0,len(obs['observed_on']),512):h.update(features(obs,np.arange(a,min(a+512,len(obs['observed_on'])))).astype('<f8').tobytes())
 return h.hexdigest()
def objective(m,x,y):
 z=np.clip((x-m['mean'])/m['std'],-6,6)/6;d=np.c_[z,np.ones(len(z))];l=d@m['theta'];s=l-l.max(1,keepdims=True);lp=s-np.log(np.exp(s).sum(1,keepdims=True));loss=-np.mean(m['class_weights'][y]*lp[np.arange(len(y)),y])+.0005*np.sum(m['theta']**2);r=np.exp(lp);r[np.arange(len(y)),y]-=1;g=d.T@(r*m['class_weights'][y,None]/len(y))+.001*m['theta'];return float(loss),g
def certify(m,x,y):
 count=np.bincount(y,minlength=C);weights=len(y)/(C*count);req(m['theta'].shape==(807,C) and m['mean'].shape==m['std'].shape==(806,) and m['class_weights'].shape==(C,) and np.all(m['std']>=1e-6),'model shape')
 req(np.allclose(m['mean'],x.mean(0),atol=1e-12,rtol=0) and np.allclose(m['std'],np.maximum(x.std(0),1e-6),atol=1e-12,rtol=0) and np.allclose(m['class_weights'],weights,atol=1e-12,rtol=0),'scaler/weights')
 loss,g=objective(m,x,y);norm=float(np.linalg.norm(g));gap=float(np.sum(g*g)/.002);req(m['success'] and abs(loss-m['final_objective'])<=1e-12 and abs(norm-m['gradient_norm'])<=1e-12 and abs(gap-m['gap_upper_bound'])<=1e-12 and gap<=1e-6,'certificate');req(m['cost']['storage_elements']==10489 and m['cost']['storage_bytes_float64']==83912 and m['cost']['classifier_macs_excluding_bias']==806*11,'storage/MAC')
 return {'rows':len(x),'objective':loss,'gradient_norm':norm,'gap_upper_bound':gap,'mean_max_error':float(abs(m['mean']-x.mean(0)).max()),'std_max_error':float(abs(m['std']-np.maximum(x.std(0),1e-6)).max())}
def probs(m,obs):
 out=[]
 for a in range(0,len(obs['observed_on']),512):
  x=features(obs,np.arange(a,min(a+512,len(obs['observed_on']))));z=np.clip((x-m['mean'])/m['std'],-6,6)/6;l=np.c_[z,np.ones(len(x))]@m['theta'];l-=l.max(1,keepdims=True);p=np.exp(l);out.append(p/p.sum(1,keepdims=True))
 return np.vstack(out)
def metrics(y,p):
 pred=p.argmax(1);cm=np.bincount(C*y.astype(int)+pred,minlength=C*C).reshape(C,C);den=cm.sum(0)+cm.sum(1);f=np.divide(2*np.diag(cm),den,out=np.zeros(C),where=den>0);return {'macroF1':float(f.mean()),'NLL_nats_per_onset':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),'confusion':cm.tolist(),'onsets':len(y)}
def fit_inputs(cfg,bindings):
 xs=[];ys=[]
 y,scored,b=common.labels(cfg,'train');bindings.append(b)
 for policy in P:
  obs,parent,tb=common.trace(policy,'train');bindings.extend((parent,tb));xs.append(features(obs,np.flatnonzero(scored)));ys.append(y[scored])
 return np.vstack(xs),np.concatenate(ys)
def costs(queue,policy,ticks,old):
 actual=queue['cases'][policy+'_assessment']['actual']['logical_costs'];return {'all_tick_receiver_calls':ticks,'all_tick_receiver_MACs':ticks*806*11,'readout_model_scaler_bytes':83912,'queue_payload_bytes_per_node':143,'queue_host_bytes_per_node':max(x['layout']['charged_host_bytes'] for x in queue['cases'].values()),'queue_logical_work':actual,'authenticated_610_TX_RX_reports_B12_maxbytes':{k:old[k] for k in ('TX_bytes','RX_bytes','reports','B12_overflows','max_bytes_per_tick')},'source_fields':'611 cases.*.actual.logical_costs/layout; authenticated 610 assess costs'}
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('fit','evaluate','summary'),required=True);p.add_argument('--policy',choices=P);a=p.parse_args();req((a.mode=='evaluate')==(a.policy is not None),'policy only evaluate');name='replay_'+a.mode+(('_'+a.policy) if a.policy else '');out=BASE/name;req(not out.exists(),'append-only');out.mkdir(parents=True)
 common.pilot.source.sources.headers.metadata.archive.establish_resources();resources=common.pilot.source.sources.headers.metadata.archive.resource_gate();cfg,prov=common.cfgload();self_sha=hashlib.sha256(committed_bytes(Path(__file__),ROOT,prov['commit'])).hexdigest();helper_sha=hashlib.sha256(committed_bytes(Path(projection.__file__),ROOT,prov['commit'])).hexdigest();prov.update(replay_committed_sha256=self_sha,projection_helper_committed_sha256=helper_sha);bindings=[];report={'schema':'autorole.casas.common-receiver-independent-replay.v1','complete':False,'mode':a.mode,'policy':a.policy,'resources':resources,'provenance':prov,'input_bindings':bindings,'replay_source_snapshot_sha256':self_sha,'projection_helper_snapshot_sha256':helper_sha,'scope':'Independent saved-model/result replay; no optimizer trajectory, causal-age, novelty, or confirmation claim.'};start=time.monotonic()
 try:
  queue,qb=common.summary();bindings.extend(qb)
  if a.mode=='fit':
   prod=production('fit',bindings);bindings.append(evidence(BASE/'fit/model.json','saved common model'));x,y=fit_inputs(cfg,bindings);m=model(BASE/'fit/model.json');check=certify(m,x,y);req(prod['rows']==len(x) and prod['class_counts']==np.bincount(y,minlength=C).tolist() and prod['model_sha256']==sha(BASE/'fit/model.json'),'fit report');report.update(complete=True,verified=check,counts={'private_train_onsets':len(y)//2,'mixture_rows':len(y),'features':806})
  elif a.mode=='evaluate':
   fit=production('fit',bindings);req(fit['model_sha256']==sha(BASE/'fit/model.json'),'fit auth');bindings.append(evidence(BASE/'fit/model.json','saved common model'));prod=production('evaluate_'+a.policy,bindings);req(prod['model_sha256']==sha(BASE/'fit/model.json'),'production evaluation');obs,parent,tb=common.trace(a.policy,'assessment');bindings.extend((parent,tb));y,scored,b=common.labels(cfg,'assessment');bindings.append(b);m=model(BASE/'fit/model.json');pall=probs(m,obs);d=digest(obs);req(d==prod['all_tick_feature_sha256'],'feature SHA');pp=BASE/('evaluate_'+a.policy)/'predictions.npz';bindings.append(evidence(pp,'saved probabilities'))
   with np.load(pp,allow_pickle=False) as z:req(np.array_equal(z['scored_mask'],scored) and z['target_ids_private'].shape==(int(scored.sum()),) and np.array_equal(z['target_ids_private'],y[scored]) and np.allclose(z['probabilities'],pall,atol=1e-12,rtol=1e-12),'predictions')
   days=[metrics(y[i:i+8640][scored[i:i+8640]],pall[i:i+8640][scored[i:i+8640]]) for i in range(0,len(y),8640)];old=json.loads((common.pilot.BASE/('assess_'+a.policy)/'result.json').read_text())['costs'];co=costs(queue,a.policy,len(y),old);req(metrics(y[scored],pall[scored])==prod['metrics'] and days==prod['days'] and co==prod['costs'],'evaluation results');report.update(complete=True,feature_sha256=d,metrics=prod['metrics'],days=days,costs=co,counts={'assessment_ticks':len(y),'private_onsets':int(scored.sum())})
  else:
   rows={}
   for policy in P:
    r=production('evaluate_'+policy,bindings);req(r['model_sha256']==sha(BASE/'fit/model.json'),'evaluation auth');pp=BASE/('replay_evaluate_'+policy)/'result.json';verified=json.loads(pp.read_text());req(verified['complete'] and verified['metrics']==r['metrics'] and verified['days']==r['days'],'missing independent evaluation proof');bindings.append(evidence(pp,'independently replayed metrics'));rows[policy]=verified
   daily=[rows['lifo']['days'][i]['macroF1']-rows['fifo']['days'][i]['macroF1'] for i in range(4)];f=rows['lifo']['metrics']['macroF1']-rows['fifo']['metrics']['macroF1'];n=rows['lifo']['metrics']['NLL_nats_per_onset']-rows['fifo']['metrics']['NLL_nats_per_onset'];gate=bool(f>=.02 and n<=0 and sum(x>0 for x in daily)>=2);prod=production('summarize',bindings);expected={'macroF1':f,'NLL_nats_per_onset':n,'daily_macroF1':daily,'positive_days':sum(x>0 for x in daily)};req(prod['positive']==gate and prod['LIFO_minus_FIFO']==expected,'producer summary');report.update(complete=True,LIFO_minus_FIFO=expected,positive=gate,gate={'macroF1_minimum':.02,'NLL_maximum':0.,'positive_days_minimum':2})
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25);body=(json.dumps(plain(report),sort_keys=True,indent=2,allow_nan=False)+'\n').encode();req(len(body)<=8<<20,'output cap');(out/'result.json').write_bytes(body);print(json.dumps({'complete':report['complete']}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
