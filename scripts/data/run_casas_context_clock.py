#!/usr/bin/env python3
"""Train-only public-clock mixture control for frozen CASA authority traces."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time
from pathlib import Path
import numpy as np
import yaml
import audit_sensorscope_metadata as resources
import casas_authority_driver as driver
import casas_lease_io as lease
import run_casas_common_receiver as metrics
import run_casas_query_authority as authority
from autorole.data.casas_lease_learning import choose_modes
from autorole.models.soft_code import predict_proba
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=authority.ROOT; BASE=ROOT/'outputs/p1r_activity/casas_context_clock_v1'; CONFIG=ROOT/'configs/tasks/casas_context_clock_v1.yaml'
PARENT_SHA='21cd548f5b4747ed3993782573a650d860cd91e1697dce7720db4a62659ba1f3'
MODULES=('scripts/data/run_casas_context_clock.py','scripts/data/casas_authority_driver.py',*authority.MODULES)
def req(x,m):
 if not x: raise ValueError(m)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def cfgload():
 head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
 req(cfg['schema']=='autorole.casas.context-clock.v1' and cfg['status']=='frozen_exploratory_train_only_public_clock_mixture','context clock schema')
 req(cfg['parent']['sha256']==PARENT_SHA and cfg['source']['allowed_ticks']==[0,86400] and cfg['authority']['lease_ticks']==30 and cfg['quota']['K'].startswith('integer_half_up'),'frozen source/quota')
 return cfg,{'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}}
def stage_name(stage,fold=None,day=None):
 return stage+(f'_f{fold}' if fold is not None else '')+(f'_d{day}' if day is not None else '')
def bind(path,bindings,purpose): bindings.append(file_evidence(path,purpose=purpose))
def prior(name,bindings):
 path=BASE/name/'result.json';r=json.loads(path.read_text());req(r.get('complete') is True and r.get('stage')==name and r.get('schema')=='autorole.casas.context-clock-result.v1','completed clock stage '+name)
 req(r['provenance']['config_sha256']==sha(CONFIG) and r['provenance']['module_sha256']=={m:sha(ROOT/m) for m in MODULES},'clock provenance '+name)
 for e in (*r.get('artifacts',()),*r.get('input_bindings',())):verify_file_evidence(e)
 bind(path,bindings,'completed context-clock stage '+name);return r
def parent_inputs(bindings):
 path=ROOT/'outputs/p1r_activity/casas_query_authority_v1/replay_summarize/result.json';req(path.is_file() and sha(path)==PARENT_SHA,'pinned 619 independent final')
 result=json.loads(path.read_text());req(result.get('complete') is True and result.get('primary_protocol_gate') is True and result.get('all_required_proofs_complete') is True,'qualified 619 independent final')
 for item in (*result.get('artifacts',()),*result.get('input_bindings',())): verify_file_evidence(item)
 bind(path,bindings,'qualified 619 independent final')
 cfg619,prov=authority.cfgload();req(prov['config_sha256']==result['provenance']['config_sha256'],'pinned 619 config');bind(authority.CONFIG,bindings,'frozen 619 config source boundary');return cfg619
def model_inputs(bindings,fold):
 cfg619=parent_inputs(bindings);return authority.models(cfg619,bindings,fold)
def source_inputs(bindings):
 parent_inputs(bindings);cfg616,_=lease.cfgload();req(cfg616['source']['allowed_ticks']==[0,86400],'first ten consumed FIT days');bind(lease.CONFIG,bindings,'immutable616 source interval');return lease.load_source(cfg616,bindings)
def npz(path,bindings,purpose):
 bind(path,bindings,purpose)
 with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def quota_values(fold,bindings):
 modes=[];reports=[]
 for day in lease.days(fold):
  report=prior(stage_name('train',fold,day),bindings);reports.append(report)
  req(report['fold']==fold and report['day']==day and report['policy']=='frozen618_excluded_context','training report identity')
  value=npz(BASE/stage_name('train',fold,day)/'boundary.npz',bindings,'development-only train boundary modes')
  req(value['modes'].shape==(288,) and value['modes'].dtype.kind in 'iu' and np.all((value['modes']==0)|(value['modes']==1)),'five development mode rows')
  req(np.array_equal(value['scene_ticks'],day*8640+30*np.arange(288)),'training-only public boundary roster')
  modes.append(value['modes'].astype(np.int64))
 values=np.concatenate(modes);req(values.shape==(1440,),'all five training day modes')
 s=int(values.sum());k=(2*s+5)//10;req(0<=k<=288,'quota range');return values,s,k,reports
def quota_complete(bindings):
 reports=[prior(stage_name('quota',fold),bindings) for fold in (0,1)]
 for fold,report in enumerate(reports):
  req(report['fold']==fold and report['mask_days']==list(lease.days(fold)) and report['mode_rows']==1440 and report['held_labels_used'] is False,'quota training fence')
  s,k=report['S_static_modes'],report['K_static_per_288_leases']
  req(type(s) is int and type(k) is int and 0<=s<=1440 and k==(2*s+5)//10,'frozen quota arithmetic')
 return reports
def train(cfg,out,bindings,fold,day):
 req(day in lease.days(fold),'outer train day only');pair,head,utility=model_inputs(bindings,fold);on,off,y,scored=source_inputs(bindings);lo=day*8640;hi=lo+8640
 def decision(local,features): return int(choose_modes(utility,np.asarray(features,np.float64).reshape(1,806))[0])
 trace=driver.simulate(out,on[lo:hi],off[lo:hi],y[lo:hi],scored[lo:hi],pair,lo,decision,utility_calls=True,clock_schedule=False)
 rows=npz(out/'rows.npz',bindings,'train trace rows');p=predict_proba(head,rows['features']);np.savez_compressed(out/'probabilities.npz',probabilities=p,target_ids_private=rows['target_ids_private'])
 return {**trace,'fold':fold,'day':day,'policy':'frozen618_excluded_context','metrics':metrics.metrics(rows['target_ids_private'],p),'held_labels_used_for_quota':False}
def quota(cfg,out,bindings,fold):
 values,s,k,reports=quota_values(fold,bindings);maskdays=list(lease.days(fold));payload={'fold':fold,'mask_days':maskdays,'mode_rows':len(values),'S_static_modes':s,'K_static_per_288_leases':k,'rounding':'floor((2*S+5)/10)','held_labels_used':False,'train_reports':[r['stage'] for r in reports]}
 write_exclusive_json(out/'quota.json',payload);return payload
def beatty(k):
 req(type(k) is int and 0<=k<=288,'integer quota')
 return np.asarray([((j+1)*k)//288-(j*k)//288 for j in range(288)],np.uint8)
def clock(cfg,out,bindings,fold,day):
 req(day in lease.days(fold,held=True),'outer held day only');quotas=quota_complete(bindings);q=next(r for r in quotas if r['fold']==fold);k=int(q['K_static_per_288_leases'])
 pair,head,_=model_inputs(bindings,fold);on,off,y,scored=source_inputs(bindings);lo=day*8640;hi=lo+8640
 def decision(local,features):
  req(0<=local<8640 and local%30==0,'clock decision boundary');j=local//30;return ((j+1)*k)//288-(j*k)//288
 trace=driver.simulate(out,on[lo:hi],off[lo:hi],y[lo:hi],scored[lo:hi],pair,lo,decision,utility_calls=False,clock_schedule=True)
 rows=npz(out/'rows.npz',bindings,'held clock rows');p=predict_proba(head,rows['features']);np.savez_compressed(out/'probabilities.npz',probabilities=p,target_ids_private=rows['target_ids_private']);schedule=beatty(k);req(int(schedule.sum())==k,'Beatty quota');np.savez_compressed(out/'clock_schedule.npz',modes=schedule)
 return {**trace,'fold':fold,'day':day,'policy':'public_trainonly_Beatty_clock','K_static_per_288_leases':k,'actual_static_modes':int(schedule.sum()),'metrics':metrics.metrics(rows['target_ids_private'],p),'held_labels_used_for_schedule':False}
def collect(names,bindings,base,report_reader):
 probs=[];labels=[];cost={};reports=[]
 for name in names:
  r=report_reader(name,bindings);reports.append(r);z=npz(base/name/'probabilities.npz',bindings,'held probabilities');probs.append(z['probabilities']);labels.append(z['target_ids_private'])
  for key,value in r['costs'].items():cost[key]=cost.get(key,0)+value
 return np.concatenate(labels),np.concatenate(probs),cost,reports
def runs(modes):
 a=np.asarray(modes);req(a.shape==(288,) and np.all((a==0)|(a==1)),'day modes')
 cuts=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,288]
 return {str(mode):[int(end-start) for start,end in zip(cuts[:-1],cuts[1:]) if a[start]==mode] for mode in (0,1)}
def summary(cfg,out,bindings):
 cfg619=parent_inputs(bindings);old=[];clock=[]
 for fold in (0,1):
  old.extend(authority.stage_name(fold,d,'persistent','excluded') for d in lease.days(fold,held=True));clock.extend(stage_name('clock',fold,d) for d in lease.days(fold,held=True))
 table=[];fold_rows=[]
 for label,names in (('context619_persistent_excluded',old),('public_trainonly_clock',clock)):
  base,reader=(authority.BASE,authority.prior) if label.startswith('context') else (BASE,prior)
  y,p,c,r=collect(names,bindings,base,reader);req(len(y)==350,'all held private onsets');table.append({'arm':label,'metrics':metrics.metrics(y,p),'costs':c,'reports':[v['stage'] for v in r],'host_stage_elapsed_seconds':sum(v['elapsed_seconds'] for v in r)})
  for fold in (0,1):
   subset=[n for n in names if f'_f{fold}_' in n];fy,fp,fc,fr=collect(subset,bindings,base,reader);fold_rows.append({'fold':fold,'arm':label,'metrics':metrics.metrics(fy,fp),'costs':fc,'reports':[v['stage'] for v in fr],'host_stage_elapsed_seconds':sum(v['elapsed_seconds'] for v in fr)})
 context=next(v for v in table if v['arm'].startswith('context'));clockrow=next(v for v in table if v['arm'].startswith('public'))
 contrasts=[]
 for fold in (0,1):
  a=next(v for v in fold_rows if v['fold']==fold and v['arm'].startswith('context'));b=next(v for v in fold_rows if v['fold']==fold and v['arm'].startswith('public'));contrasts.append({'fold':fold,'NLL_context_minus_clock_nats_per_onset':a['metrics']['NLL_nats_per_onset']-b['metrics']['NLL_nats_per_onset'],'macroF1_context_minus_clock':a['metrics']['macroF1']-b['metrics']['macroF1'],'TX_context_minus_clock_bytes':a['costs']['TX_bytes']-b['costs']['TX_bytes'],'RX_context_minus_clock_bytes':a['costs']['RX_bytes']-b['costs']['RX_bytes']})
 capkeys=('B12_overflows','aggregate_RX_cap_overflows','individual_recipient_B12_overflows');caps=all(v['costs'][k]==0 for v in table for k in capkeys)
 stateok=all(r['analytical_private_state_bytes']<=247 and r['analytical_host_state_bytes']<=247 for n in old for r in [authority.prior(n,bindings)]) and all(r['analytical_private_state_bytes']<=247 and r['analytical_host_state_bytes']<=247 for n in clock for r in [prior(n,bindings)])
 report_rows=[authority.prior(n,bindings) for n in old]+[prior(n,bindings) for n in clock]
 macok=all(r['costs']['utility_prediction_MACs']<=806*r['costs']['controller_mode_decisions'] for r in report_rows)
 numerical=bool(caps and stateok and macok and all(v['NLL_context_minus_clock_nats_per_onset']<0 and v['macroF1_context_minus_clock']>=-.005 and v['TX_context_minus_clock_bytes']<=0 and v['RX_context_minus_clock_bytes']<=0 for v in contrasts))
 quotas=quota_complete(bindings);held_modes=[]
 for f in (0,1):
  k=int(next(q for q in quotas if q['fold']==f)['K_static_per_288_leases']);context_count=sum(int(npz(authority.BASE/n/'boundary.npz',bindings,'held context modes')['modes'].sum()) for n in old if f'_f{f}_' in n);clock_count=5*k
  held_modes.append({'fold':f,'K_static_per_288_leases':k,'context_static_modes':context_count,'clock_static_modes':clock_count,'context_static_fraction':context_count/(5*288),'clock_static_fraction':clock_count/(5*288)})
  lengths={'context':{'0':[],'1':[]},'clock':{'0':[],'1':[]}}
  for arm,names,base in (('context',old,authority.BASE),('clock',clock,BASE)):
   for name in names:
    if f'_f{f}_' not in name:continue
    lengths_day=runs(npz(base/name/'boundary.npz',bindings,'held daily run lengths')['modes'])
    for mode in ('0','1'):lengths[arm][mode].extend(lengths_day[mode])
  held_modes[-1]['within_day_run_lengths']=lengths
 retained=authority.prior('summarize',bindings)
 quota_payloads=[{k:q[k] for k in ('fold','mask_days','mode_rows','S_static_modes','K_static_per_288_leases','rounding','held_labels_used','train_reports')} for q in quotas]
 return {'table':table,'folds':fold_rows,'fold_contrasts':contrasts,'quota':quota_payloads,'actual_held_mode_proportions':held_modes,'resource_cap_gate':caps,'state_gate':stateok,'prediction_MAC_allowance_gate':macok,'numerical_quality_wire_gate':numerical,'primary_quality_wire_gate':None,'all_required_proofs_complete':False,'retained619_excluded_persistent':context,'retained619_all_controls':retained['table'],'retained616_public_controls':retained['retained616_controls'],'prediction_MAC_allowance_per_boundary':806,'context_actual_utility_MACs':context['costs'].get('utility_prediction_MACs',0),'clock_actual_neural_MACs':clockrow['costs']['utility_prediction_MACs'],'clock_public_integer_work':{k:clockrow['costs'].get(k,0) for k in ('public_clock_schedule_evaluations','public_clock_integer_multiplications','public_clock_integer_divisions','public_clock_integer_additions','public_clock_integer_subtractions')},'stored_model_bytes':{'context_utility_scaler_float64':19352,'clock_quota_controller':2},'host_elapsed_scope':'full retained stages include input authentication, feature audits and I/O; not measured inference latency','claim_boundary':'quality-and-wire point comparison only; extra CPU unpriced, no role/full-resource/novelty/confirmation admission'}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('train','quota','clock','summarize'));p.add_argument('--fold',type=int,choices=(0,1));p.add_argument('--day',type=int,choices=range(10));a=p.parse_args();req((a.stage in ('train','quota','clock'))==(a.fold is not None),'fold argument');req((a.stage in ('train','clock'))==(a.day is not None),'day argument');resources.establish_resources();gate=resources.resource_gate();cfg,prov=cfgload();name=stage_name(a.stage,a.fold,a.day);out=BASE/name;req(not out.exists(),'append-only stage');out.mkdir(parents=True);bindings=[];report={'schema':'autorole.casas.context-clock-result.v1','stage':name,'complete':False,'provenance':prov,'resources':gate,'input_bindings':bindings};start=time.monotonic()
 try:report.update(train(cfg,out,bindings,a.fold,a.day) if a.stage=='train' else quota(cfg,out,bindings,a.fold) if a.stage=='quota' else clock(cfg,out,bindings,a.fold,a.day) if a.stage=='clock' else summary(cfg,out,bindings),complete=True)
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[file_evidence(v,purpose='context-clock evidence') for v in sorted(out.iterdir()) if v.is_file()])
 if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(report)))+sum(v.stat().st_size for v in out.iterdir())<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(report));print(json.dumps({k:report.get(k) for k in ('stage','complete','terminal_error')}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
