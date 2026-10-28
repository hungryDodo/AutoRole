#!/usr/bin/env python3
"""Independent scalar-token replay for the frozen public context-clock study."""
from __future__ import annotations
import argparse, gzip, hashlib, json, re, resource, sys, time
from pathlib import Path
import numpy as np
import audit_sensorscope_metadata as resources
import replay_casas_paid_lease as old
import replay_casas_query_authority as scalar
import run_casas_context_clock as producer
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT,BASE,CONFIG=producer.ROOT,producer.BASE,producer.CONFIG
MODULES=('scripts/data/replay_casas_context_clock.py','scripts/data/replay_casas_query_authority.py','scripts/data/replay_casas_paid_lease.py','scripts/data/replay_casas_local_observations.py','scripts/data/run_casas_queue_ring.py','scripts/data/run_casas_context_clock.py','scripts/data/casas_authority_driver.py','src/autorole/utils/provenance.py')
def req(x,m):
 if not x: raise ValueError(m)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,np.generic): return x.item()
 if isinstance(x,dict): return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(tuple,list)): return [plain(v) for v in x]
 return x
def close(a,b,label='value'):
 if isinstance(a,dict): req(isinstance(b,dict) and set(a)==set(b),label+' keys');[close(v,b[k],label+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,(tuple,list)): req(isinstance(b,(tuple,list)) and len(a)==len(b),label+' length');[close(x,y,label+'[]') for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)): req(abs(float(a)-float(b))<=1e-12+1e-12*abs(float(b)),label+' float')
 else: req(a==b,label+' exact')
def npz(path,b,purpose):
 b.append(file_evidence(path,purpose=purpose))
 with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def rname(stage,fold=None,day=None): return 'replay_'+producer.stage_name(stage,fold,day)
def prod(name,b): return producer.prior(name,b)
def replay_prior(name,b):
 path=BASE/name/'result.json';r=json.loads(path.read_text());req(r.get('complete') is True and r.get('stage')==name and r.get('schema')=='autorole.casas.context-clock-replay.v1','completed replay '+name)
 m=re.fullmatch(r'replay_(train|clock)_f([01])_d([0-9]+)|replay_quota_f([01])|replay_summarize',name);req(m is not None,'replay name')
 if m.group(1): req(r['fold']==int(m.group(2)) and r['day']==int(m.group(3)),'replay trace identity')
 if m.group(4): req(r['fold']==int(m.group(4)),'replay quota identity')
 req(r['provenance']['config_sha256']==sha(CONFIG) and r['elapsed_seconds']<=25 and r['resources']['address_space_limit_bytes']<=1<<30,'replay provenance/resources')
 commit=r['provenance']['commit'];mods=r['provenance']['module_sha256'];req(mods=={m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,commit)).hexdigest() for m in mods},'replay committed modules')
 for e in (*r.get('artifacts',()),*r.get('input_bindings',())): verify_file_evidence(e)
 b.append(file_evidence(path,purpose='complete context-clock replay '+name));return r
def score(model,x): return scalar.score(model,x)
def packets(mode,pair,boundary,phase): return scalar.persistent(mode,pair,boundary,phase)
def beatty(k):
 req(type(k) is int and 0<=k<=288,'integer quota')
 return np.asarray([((j+1)*k)//288-(j*k)//288 for j in range(288)],np.uint8)

def verify_trace(trace,on,off,y,scored,pair,offset,modes,utility_calls,clock_schedule,b):
 """Expected values use only the frozen scalar ledger and RefState."""
 fields=npz(trace/'snapshot_fields.npz',b,'producer receiver fields');rows=npz(trace/'rows.npz',b,'producer onset rows');boundary=npz(trace/'boundary.npz',b,'producer boundaries');cost=npz(trace/'costs.npz',b,'producer costs')
 b.extend(file_evidence(trace/n,purpose='exact independently replayed trace state') for n in ('trace_jobs.json.gz','grants.json.gz','authority_state.bin','final_state.bin'))
 jobs=json.loads(gzip.decompress((trace/'trace_jobs.json.gz').read_bytes()));grants=json.loads(gzip.decompress((trace/'grants.json.gz').read_bytes()))
 req(set(fields)==set(producer.lease.FIELDS) and all(v.shape==(len(on),31) for v in fields.values()),'all eleven snapshot fields')
 req(set(rows)=={'features','scene_ticks','target_ids_private'} and rows['features'].shape[1]==806,'row schema')
 req(set(boundary)=={'features','scene_ticks','modes'} and boundary['features'].shape==(len(on)//30,806),'boundary schema')
 grant_map={i:tuple(bytes.fromhex(x) for x in values) for i,values in grants};ref=old.RefState(offset,pair);ledger=scalar.Ledger();contexts=[];features=[];total={k:0 for k in cost}
 req(len(jobs)==len(on) and len(modes)==len(on)//30,'complete timeline')
 for local in range(len(on)):
  tick=offset+local;phase=local%30
  if phase==0: contexts.append(old.projection.receiver_features(ref.snapshot())[0])
  mode=int(modes[local//30]);want=packets(mode,pair,tick-phase,phase);req(grant_map.get(local,())==want,'persistent grants')
  ledger.receive(want,tick);queries=ledger.queries(tick);req(queries in ((),scalar.public_pair(pair,tick,mode)),'local token query')
  ref.pair=queries;want_jobs,raw,scans=ref.step(on[local],off[local],1,not bool(queries))
  saved=[tuple(v[:9]+[bytes.fromhex(v[9])]+v[10:]) for v in jobs[local]];req(saved==want_jobs,'full 13-field source job')
  snap=ref.snapshot()
  for key,value in snap.items(): req(fields[key].dtype==value.dtype and np.array_equal(fields[key][local],value[0]),'snapshot '+key)
  if scored[local]: features.append(old.projection.receiver_features(snap)[0])
  calls=int(utility_calls and phase==0);clock=int(clock_schedule and phase==0);delay=sum(scalar.unpack(p)[1]-tick for p in want)
  expected={'raw_TX_bytes':raw,'raw_RX_bytes':raw,'control_TX_bytes':6*len(want),'control_RX_bytes':6*len(want),'TX_bytes':raw+6*len(want),'RX_bytes':raw+6*len(want),'data_queries':len(queries),'missed_public_query_opportunities':2-len(queries),'all_node_history_updates':31,'slot_tests':scans,'expired_records':ref.last_costs['expired_records'],'B12_overflows':int(raw+6*len(want)>12),'aggregate_RX_cap_overflows':int(raw+6*len(want)>12),'individual_recipient_B12_overflows':int(max(raw,6 if want else 0)>12),'authority_eligibility_predicate_calls':31,'authority_expiry_slot_visits':31,'authority_token_slot_reads':62+len(want),'authority_grant_validations':len(want),'authority_grant_packet_bytes_read':6*len(want),'grant_activation_delay_ticks_sum':delay,'handover_first_data_delay_ticks':(1 if mode else 16) if phase==0 else 0,'controller_grant_words_generated':len(want),'controller_mode_decisions':int(phase==0),'logical_task_readout_MACs':806*11,'utility_decision_calls':calls,'utility_prediction_MACs':806*calls,'utility_scaler_subtractions':806*calls,'utility_scaler_divisions':806*calls,'utility_bias_adds':calls,'utility_comparisons':calls,'public_clock_schedule_evaluations':clock,'public_clock_integer_multiplications':2*clock,'public_clock_integer_divisions':3*clock,'public_clock_integer_additions':clock,'public_clock_integer_subtractions':clock}
  req(set(cost)==set(expected) and all(v.shape==(len(on),) for v in cost.values()),'all cost fields')
  for k,v in expected.items(): req(int(cost[k][local])==v,'cost '+k);total[k]+=v
 req(np.array_equal(boundary['features'],np.asarray(contexts)) and np.array_equal(boundary['scene_ticks'],np.arange(offset,offset+len(on),30)) and np.array_equal(boundary['modes'],np.asarray(modes,np.uint8)),'boundary rows')
 req((trace/'authority_state.bin').read_bytes()==ledger.packed(offset+len(on)-1),'final31_by6B authority tokens')
 req((trace/'final_state.bin').read_bytes()==ref.final_bytes(),'final 31-node sender state')
 ticks=offset+np.flatnonzero(scored);x=np.asarray(features,np.float64).reshape(-1,806)
 req(np.array_equal(rows['scene_ticks'],ticks) and np.array_equal(rows['target_ids_private'],y[scored]) and np.array_equal(rows['features'],x),'scored 806 feature rows')
 return x,rows['target_ids_private'],total

def train(cfg,out,b,fold,day):
 req(day in producer.lease.days(fold),'training day');saved=prod(producer.stage_name('train',fold,day),b);pair,head,utility=producer.model_inputs(b,fold);on,off,y,scored=producer.source_inputs(b);lo=day*8640;trace=BASE/producer.stage_name('train',fold,day)
 # These are saved only as trace artifacts.  verify_trace independently proves
 # that each is the RefState pre-source snapshot before this score is used.
 boundary=npz(trace/'boundary.npz',b,'train pre-source boundaries');modes=[int(score(utility,x)>0) for x in boundary['features']]
 x,labels,cost=verify_trace(trace,on[lo:lo+8640],off[lo:lo+8640],y[lo:lo+8640],scored[lo:lo+8640],pair,lo,modes,True,False,b)
 pz=npz(trace/'probabilities.npz',b,'train probabilities');p=pz['probabilities'];req(np.allclose(p,old.task_probabilities(head,x),rtol=2e-12,atol=2e-13) and np.array_equal(pz['target_ids_private'],labels),'task probabilities');q=old.metric(labels,p);close(q,saved['metrics'],'train metrics');req(cost==saved['costs'] and saved['next_tick']==lo+8640 and saved['analytical_private_state_bytes']==149 and saved['analytical_host_state_bytes']==150,'train accounting')
 return {'fold':fold,'day':day,'all_source_state_wire_receiver_calendar_costs_exact':True,'all_probabilities_and_metrics_exact':True,'all_caps_exact':True,'caps_satisfied':all(cost[k]==0 for k in ('B12_overflows','aggregate_RX_cap_overflows','individual_recipient_B12_overflows')),'metrics':q,'costs':cost,'boundary_modes':modes}

def quota(cfg,out,b,fold):
 saved=prod(producer.stage_name('quota',fold),b);values=[]
 for day in producer.lease.days(fold):
  r=replay_prior(rname('train',fold,day),b);req(r['all_source_state_wire_receiver_calendar_costs_exact'],'train proof')
  z=npz(BASE/producer.stage_name('train',fold,day)/'boundary.npz',b,'verified training modes');req(z['modes'].shape==(288,) and np.array_equal(z['scene_ticks'],day*8640+30*np.arange(288)),'training boundary roster');values.append(z['modes'])
 v=np.concatenate(values);s=int(v.sum());k=(2*s+5)//10;payload={'fold':fold,'mask_days':list(producer.lease.days(fold)),'mode_rows':1440,'S_static_modes':s,'K_static_per_288_leases':k,'rounding':'floor((2*S+5)/10)','held_labels_used':False,'train_reports':[producer.stage_name('train',fold,d) for d in producer.lease.days(fold)]};qpath=BASE/producer.stage_name('quota',fold)/'quota.json';b.append(file_evidence(qpath,purpose='producer quota payload'))
 req(json.loads(qpath.read_text())==payload and all(saved[k0]==payload[k0] for k0 in ('fold','mask_days','mode_rows','S_static_modes','K_static_per_288_leases','held_labels_used')),'quota exact')
 return {**payload,'all_quota_inputs_exact':True}

def clock(cfg,out,b,fold,day):
 req(day in producer.lease.days(fold,held=True),'held day');q=[replay_prior(rname('quota',f),b) for f in (0,1)]
 for f,value in enumerate(q): req(value['fold']==f and value['mask_days']==list(producer.lease.days(f)) and value['mode_rows']==1440 and value['held_labels_used'] is False and value['K_static_per_288_leases']==(2*value['S_static_modes']+5)//10,'both completed quotas')
 k=int(q[fold]['K_static_per_288_leases']);modes=beatty(k);req(int(modes.sum())==k,'clock quota')
 saved=prod(producer.stage_name('clock',fold,day),b);pair,head,_=producer.model_inputs(b,fold);on,off,y,scored=producer.source_inputs(b);lo=day*8640;trace=BASE/producer.stage_name('clock',fold,day);z=npz(trace/'clock_schedule.npz',b,'saved public clock');req(set(z)=={'modes'} and np.array_equal(z['modes'],modes),'clock schedule')
 x,labels,cost=verify_trace(trace,on[lo:lo+8640],off[lo:lo+8640],y[lo:lo+8640],scored[lo:lo+8640],pair,lo,modes,False,True,b);pz=npz(trace/'probabilities.npz',b,'clock probabilities');p=pz['probabilities'];req(np.allclose(p,old.task_probabilities(head,x),rtol=2e-12,atol=2e-13) and np.array_equal(pz['target_ids_private'],labels),'task probabilities and private labels');qmetric=old.metric(labels,p);close(qmetric,saved['metrics'],'clock metrics');req(cost==saved['costs'] and saved['next_tick']==lo+8640 and saved['analytical_private_state_bytes']==149 and saved['analytical_host_state_bytes']==150,'clock accounting')
 return {'fold':fold,'day':day,'K_static_per_288_leases':k,'all_source_state_wire_receiver_calendar_costs_exact':True,'all_probabilities_and_metrics_exact':True,'all_caps_exact':True,'caps_satisfied':all(cost[x]==0 for x in ('B12_overflows','aggregate_RX_cap_overflows','individual_recipient_B12_overflows')),'metrics':qmetric,'costs':cost,'boundary_modes':modes.tolist()}

def aggregate(arm,records):
 labels=np.concatenate([r['labels'] for r in records]);prob=np.concatenate([r['probabilities'] for r in records]);cost={}
 for r in records:
  for k,v in r['report']['costs'].items():cost[k]=cost.get(k,0)+v
 return {'arm':arm,'metrics':old.metric(labels,prob),'costs':cost,'reports':[r['name'] for r in records],'host_stage_elapsed_seconds':sum(r['report']['elapsed_seconds'] for r in records)}
def runs(modes):
 a=np.asarray(modes);req(a.shape==(288,) and np.all((a==0)|(a==1)),'daily modes');cuts=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,288]
 return {str(v):[int(end-start) for start,end in zip(cuts[:-1],cuts[1:]) if a[start]==v] for v in (0,1)}
def summary(cfg,out,b):
 producer.parent_inputs(b)
 trains=[replay_prior(rname('train',f,d),b) for f in (0,1) for d in producer.lease.days(f)]
 replay_quota=[replay_prior(rname('quota',f),b) for f in (0,1)]
 clocks=[replay_prior(rname('clock',f,d),b) for f in (0,1) for d in producer.lease.days(f,held=True)]
 req(all(x['all_source_state_wire_receiver_calendar_costs_exact'] and x['all_probabilities_and_metrics_exact'] and x['all_caps_exact'] for x in trains+clocks),'all trace proofs')
 quotas=[]
 for f,r in enumerate(replay_quota):
  req(r['fold']==f and r['mask_days']==list(producer.lease.days(f)) and r['mode_rows']==1440 and r['held_labels_used'] is False and r['K_static_per_288_leases']==(2*r['S_static_modes']+5)//10,'quota proof')
  quotas.append({k:r[k] for k in ('fold','mask_days','mode_rows','S_static_modes','K_static_per_288_leases','rounding','held_labels_used','train_reports')})
 old_records=[];clock_records=[]
 for f in (0,1):
  for d in producer.lease.days(f,held=True):
   name=producer.authority.stage_name(f,d,'persistent','excluded');report=producer.authority.prior(name,b);z=npz(producer.authority.BASE/name/'probabilities.npz',b,'authenticated 619 held probabilities');old_records.append({'fold':f,'day':d,'name':name,'report':report,'labels':z['target_ids_private'],'probabilities':z['probabilities'],'modes':npz(producer.authority.BASE/name/'boundary.npz',b,'authenticated 619 modes')['modes']})
   name=producer.stage_name('clock',f,d);report=prod(name,b);z=npz(BASE/name/'probabilities.npz',b,'verified clock held probabilities');clock_records.append({'fold':f,'day':d,'name':name,'report':report,'labels':z['target_ids_private'],'probabilities':z['probabilities'],'modes':npz(BASE/name/'boundary.npz',b,'verified clock modes')['modes']})
 req(sum(len(r['labels']) for r in old_records)==sum(len(r['labels']) for r in clock_records)==350,'held roster')
 table=[aggregate('context619_persistent_excluded',old_records),aggregate('public_trainonly_clock',clock_records)];context,clockrow=table
 folds=[];contrasts=[]
 for f in (0,1):
  a,brow=aggregate(context['arm'],[r for r in old_records if r['fold']==f]),aggregate(clockrow['arm'],[r for r in clock_records if r['fold']==f]);a['fold']=f;brow['fold']=f;folds.extend((a,brow));contrasts.append({'fold':f,'NLL_context_minus_clock_nats_per_onset':a['metrics']['NLL_nats_per_onset']-brow['metrics']['NLL_nats_per_onset'],'macroF1_context_minus_clock':a['metrics']['macroF1']-brow['metrics']['macroF1'],'TX_context_minus_clock_bytes':a['costs']['TX_bytes']-brow['costs']['TX_bytes'],'RX_context_minus_clock_bytes':a['costs']['RX_bytes']-brow['costs']['RX_bytes']})
 folds.sort(key=lambda row:(row['arm'],row['fold']))
 caps=all(row['costs'][k]==0 for row in table for k in ('B12_overflows','aggregate_RX_cap_overflows','individual_recipient_B12_overflows'))
 reports=[r['report'] for r in old_records+clock_records];stateok=all(r['analytical_private_state_bytes']<=247 and r['analytical_host_state_bytes']<=247 for r in reports);macok=all(r['costs']['utility_prediction_MACs']<=806*r['costs']['controller_mode_decisions'] for r in reports)
 held=[]
 for f,q in enumerate(quotas):
  group_old=[r for r in old_records if r['fold']==f];group_clock=[r for r in clock_records if r['fold']==f];lengths={'context':{'0':[],'1':[]},'clock':{'0':[],'1':[]}}
  for label,group in (('context',group_old),('clock',group_clock)):
   for r in group:
    for key,value in runs(r['modes']).items():lengths[label][key].extend(value)
  context_count=sum(int(r['modes'].sum()) for r in group_old);clock_count=sum(int(r['modes'].sum()) for r in group_clock);req(clock_count==5*q['K_static_per_288_leases'],'five fixed public schedules');held.append({'fold':f,'K_static_per_288_leases':q['K_static_per_288_leases'],'context_static_modes':context_count,'clock_static_modes':clock_count,'context_static_fraction':context_count/(5*288),'clock_static_fraction':clock_count/(5*288),'within_day_run_lengths':lengths})
 numerical=bool(caps and stateok and macok and all(v['NLL_context_minus_clock_nats_per_onset']<0 and v['macroF1_context_minus_clock']>=-.005 and v['TX_context_minus_clock_bytes']<=0 and v['RX_context_minus_clock_bytes']<=0 for v in contrasts))
 retained=producer.authority.prior('summarize',b);own={'table':table,'folds':folds,'fold_contrasts':contrasts,'quota':quotas,'actual_held_mode_proportions':held,'resource_cap_gate':caps,'state_gate':stateok,'prediction_MAC_allowance_gate':macok,'numerical_quality_wire_gate':numerical,'primary_quality_wire_gate':numerical,'all_required_proofs_complete':True,'decision_gate':numerical,'retained619_excluded_persistent':context,'retained619_all_controls':retained['table'],'retained616_public_controls':retained['retained616_controls'],'prediction_MAC_allowance_per_boundary':806,'context_actual_utility_MACs':context['costs']['utility_prediction_MACs'],'clock_actual_neural_MACs':clockrow['costs']['utility_prediction_MACs'],'clock_public_integer_work':{k:clockrow['costs'][k] for k in ('public_clock_schedule_evaluations','public_clock_integer_multiplications','public_clock_integer_divisions','public_clock_integer_additions','public_clock_integer_subtractions')},'stored_model_bytes':{'context_utility_scaler_float64':19352,'clock_quota_controller':2},'host_elapsed_scope':'full retained stages include input authentication, feature audits and I/O; not measured inference latency','claim_boundary':'quality-and-wire point comparison only; extra CPU unpriced, no role/full-resource/novelty/confirmation admission'}
 saved=prod('summarize',b);req(saved['primary_quality_wire_gate'] is None and saved['all_required_proofs_complete'] is False,'producer awaits replay')
 for k in ('table','folds','fold_contrasts','quota','actual_held_mode_proportions','resource_cap_gate','state_gate','prediction_MAC_allowance_gate','numerical_quality_wire_gate','retained619_excluded_persistent','retained619_all_controls','retained616_public_controls','prediction_MAC_allowance_per_boundary','context_actual_utility_MACs','clock_actual_neural_MACs','clock_public_integer_work','stored_model_bytes','host_elapsed_scope','claim_boundary'):close(own[k],saved[k],'producer '+k)
 return own

def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=('train','quota','clock','summarize'));ap.add_argument('--fold',type=int,choices=(0,1));ap.add_argument('--day',type=int,choices=range(10));a=ap.parse_args();req((a.stage in ('train','quota','clock'))==(a.fold is not None) and (a.stage in ('train','clock'))==(a.day is not None),'stage arguments')
 resources.establish_resources();gate=resources.resource_gate();cfg,_=producer.cfgload();head,dirty=repository_state(ROOT);prov={'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}};name=rname(a.stage,a.fold,a.day);out=BASE/name;req(not out.exists(),'append-only replay');out.mkdir(parents=True);b=[file_evidence(ROOT/m,purpose='committed independent context-clock verifier') for m in MODULES]+[file_evidence(CONFIG,purpose='frozen context-clock config')];r={'schema':'autorole.casas.context-clock-replay.v1','stage':name,'complete':False,'resources':gate,'provenance':prov,'input_bindings':b};start=time.monotonic()
 try:r.update(train(cfg,out,b,a.fold,a.day) if a.stage=='train' else quota(cfg,out,b,a.fold) if a.stage=='quota' else clock(cfg,out,b,a.fold,a.day) if a.stage=='clock' else summary(cfg,out,b),complete=True)
 except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(r)))<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('stage','complete','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
