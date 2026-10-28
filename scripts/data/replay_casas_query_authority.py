#!/usr/bin/env python3
"""Independent scalar-token replay for finite query authority."""
from __future__ import annotations
import argparse, gzip, hashlib, json, re, resource, sys, time
from pathlib import Path
import numpy as np
import audit_sensorscope_metadata as resources
import replay_casas_paid_lease as old
import run_casas_query_authority as run
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT,BASE,CONFIG=run.ROOT,run.BASE,run.CONFIG
POLICIES,TRANSPORTS=run.POLICIES,run.TRANSPORTS
MODULES=('scripts/data/replay_casas_query_authority.py','scripts/data/run_casas_query_authority.py','scripts/data/replay_casas_paid_lease.py','scripts/data/replay_casas_local_observations.py','scripts/data/run_casas_queue_ring.py','src/autorole/utils/provenance.py')
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def pname(f,d,t,p):return 'run_f%d_d%d_%s_%s'%(f,d,t,p)
def rname(f,d,t,p):return 'replay_'+pname(f,d,t,p)
def npz(p,b,purpose):
 b.append(file_evidence(p,purpose=purpose))
 with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def unpack(packet):
 """Independent 48-bit parser; padding and end are checked without kernel code."""
 req(isinstance(packet,bytes) and len(packet)==6,'grant width');w=int.from_bytes(packet,'little')
 req(w>>43==0,'grant padding');node=w&31;start=(w>>5)&((1<<32)-1);span=(w>>37)&31;schedule=(w>>42)&1
 req(0<=node<31 and 1<=span<=30 and start+span<=1<<32,'grant fields');return node,start,span,schedule
def grant(node,start,span,schedule):
 req(0<=node<31 and 1<=span<=30 and schedule in (0,1) and 0<=start and start+span<=1<<32,'grant encode')
 return (node|(start<<5)|(span<<37)|(schedule<<42)).to_bytes(6,'little')
def public_pair(pair,tick,mode):return tuple(pair) if mode else tuple(sorted(((2*tick)%31,(2*tick+1)%31)))
def persistent(mode,pair,boundary,phase):
 if mode:
  allp=(grant(n,boundary+1,29,1) for n in pair)
 else: allp=(grant(n,boundary+16,14,0) for n in range(31))
 values=tuple(allp);return values[2*phase:2*phase+2]
def explicit(mode,pair,tick,phase):return tuple(grant(n,tick+1,1,1) for n in public_pair(pair,tick+1,mode)) if phase%2==0 else ()

class Ledger:
 """Independent local-token slots: no sensing, receiver, or producer kernel state."""
 def __init__(self):self.slot=[None]*31
 def receive(self,packets,tick):
  decoded=[unpack(v) for v in packets];req(len(decoded)<=2 and len({v[0] for v in decoded})==len(decoded),'batch addresses')
  for node,start,span,schedule in decoded:
   prior=self.slot[node];req(start>tick and (prior is None or tick>=prior[1]+prior[2]) and (prior is None or start>prior[1]),'causal replacement')
  for v in decoded:self.slot[v[0]]=v
 def queries(self,tick):
  out=[]
  for node,value in enumerate(self.slot):
   if value is None:continue
   _,start,span,schedule=value
   if start<=tick<start+span and (schedule or node in ((2*tick)%31,(2*tick+1)%31)):out.append(node)
  req(len(out)<=2,'local query cardinality');return tuple(out)
 def packed(self,tick):return b''.join(b'\0'*6 if v is None or tick>=v[1]+v[2] else grant(*v) for v in self.slot)

def score(model,x):
 x=np.asarray(x,np.float64);th=np.asarray(model['theta'],np.float64);mean=np.asarray(model['mean'],np.float64);std=np.asarray(model['std'],np.float64)
 req(x.shape==(806,) and th.shape==(807,) and mean.shape==std.shape==(806,) and np.all(std>0),'utility model');return float(th[0]+((x-mean)/std)@th[1:])
def mode(policy,local,ref,utility):
 if policy=='static':return 1
 if policy=='cyclic':return 0
 if policy=='alternating':return (local//30)%2
 req(policy=='excluded','policy');return int(score(utility,old.projection.receiver_features(ref.snapshot())[0])>0)

def producer(name,b):return run.prior(name,b)
def replay_prior(name,b):
 p=BASE/name/'result.json';r=json.loads(p.read_text());req(r.get('complete') is True and r['stage']==name,'replay identity')
 req(r['schema']=='autorole.casas.query-authority-replay.v1','replay schema')
 m=re.match(r'replay_run_f([01])_d([0-9]+)_(persistent|explicit)_(static|cyclic|alternating|excluded)$',name);req(m is not None,'replay name')
 req((r['fold'],r['day'],r['transport'],r['policy'])==(int(m.group(1)),int(m.group(2)),m.group(3),m.group(4)),'replay stage fields')
 req(r['provenance']['config_sha256']==sha(CONFIG) and r['elapsed_seconds']<=25 and r['resources']['address_space_limit_bytes']<=1<<30,'replay resources')
 commit=r['provenance']['commit'];mods=r['provenance']['module_sha256'];want={q:hashlib.sha256(committed_bytes(ROOT/q,ROOT,commit)).hexdigest() for q in mods};req(mods==want,'committed modules')
 for item in (*r.get('artifacts',()),*r.get('input_bindings',())):verify_file_evidence(item)
 b.append(file_evidence(p,purpose='complete authority replay '+name));return r

def close(a,b,label='value'):
 if isinstance(a,dict):req(isinstance(b,dict) and set(a)==set(b),label+' keys');[close(v,b[k],label+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,(list,tuple)):req(isinstance(b,(list,tuple)) and len(a)==len(b),label+' length');[close(x,y,label+'[]') for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)):req(abs(float(a)-float(b))<=1e-12+1e-12*abs(float(b)),label+' float')
 else:req(a==b,label+' exact')

def verify_trace(d,on,off,y,scored,pair,offset,transport,policy,utility,prod,b):
 """Verify actual trace with scalar tokens plus independent old RefState only."""
 fields=npz(d/'snapshot_fields.npz',b,'producer receiver fields');rows=npz(d/'rows.npz',b,'producer onset rows');boundary=npz(d/'boundary.npz',b,'producer boundaries');cost=npz(d/'costs.npz',b,'producer costs')
 b.extend(file_evidence(d/name,purpose='exact independently replayed wire or final state') for name in ('trace_jobs.json.gz','grants.json.gz','authority_state.bin','final_state.bin'))
 jobs=json.loads(gzip.decompress((d/'trace_jobs.json.gz').read_bytes()));grants=json.loads(gzip.decompress((d/'grants.json.gz').read_bytes()))
 req(set(fields)==set(run.parent.FIELDS) and all(v.shape==(len(on),31) for v in fields.values()),'all snapshot fields/shapes')
 req(set(rows)=={'features','scene_ticks','target_ids_private'} and rows['features'].shape[1]==806,'row schema')
 req(set(boundary)=={'features','scene_ticks','modes'} and boundary['features'].shape==(len(on)//30,806),'boundary schema')
 ref=old.RefState(offset,pair);ledger=Ledger();grant_map={x[0]:tuple(bytes.fromhex(q) for q in x[1]) for x in grants};modes=[];contexts=[];feature_rows=[];expected_grants=[];totals={k:0 for k in cost}
 # RefState is used for pre-source paid observation and final sender serialization;
 # token-derived queries are independently checked against the compiled trace below.
 for local in range(len(on)):
  tick=offset+local
  if local%30==0:modes.append(mode(policy,local,ref,utility));contexts.append(old.projection.receiver_features(ref.snapshot())[0])
  phase=local%30;want=persistent(modes[-1],pair,tick-phase,phase) if transport=='persistent' else explicit(modes[-1],pair,tick,phase)
  req(grant_map.get(local,())==want,'independent grant schedule');ledger.receive(want,tick);queries=ledger.queries(tick)
  req(queries in ((),public_pair(pair,tick,modes[-1])),'local token query predicate');expected_grants.append(want)
  # RefState is a prior independent sender/receiver reference.  Giving it the
  # independently authorized local pair (or an empty pair) exercises its sender
  # state without invoking the new token kernel or producer simulator.
  ref.pair=queries;ref_jobs,raw,scans=ref.step(on[local],off[local],1,not bool(queries))
  saved_jobs=[tuple(v[:9]+[bytes.fromhex(v[9])]+v[10:]) for v in jobs[local]];req(ref_jobs==saved_jobs,'full 13-field source-wire job tuples')
  snapshot=ref.snapshot()
  for key,value in snapshot.items():req(fields[key].dtype==value.dtype and np.array_equal(fields[key][local],value[0]),'receiver field '+key)
  if scored[local]:feature_rows.append(old.projection.receiver_features(snapshot)[0])
  delay=sum(unpack(packet)[1]-tick for packet in want)
  handover=(1 if transport=='explicit' or modes[-1] else 16) if phase==0 else 0
  expected={'raw_TX_bytes':raw,'raw_RX_bytes':raw,'control_TX_bytes':6*len(want),'control_RX_bytes':6*len(want),
            'TX_bytes':raw+6*len(want),'RX_bytes':raw+6*len(want),'data_queries':len(queries),'missed_public_query_opportunities':2-len(queries),
            'all_node_history_updates':31,'slot_tests':scans,'expired_records':ref.last_costs['expired_records'],
            'B12_overflows':int(raw+6*len(want)>12),'aggregate_RX_cap_overflows':int(raw+6*len(want)>12),
            'individual_recipient_B12_overflows':int(max(raw,6 if want else 0)>12),'authority_eligibility_predicate_calls':31,
            'authority_expiry_slot_visits':31,'authority_token_slot_reads':62+len(want),'authority_grant_validations':len(want),'authority_grant_packet_bytes_read':6*len(want),
            'controller_grant_words_generated':len(want),'controller_mode_decisions':int(phase==0),'logical_task_readout_MACs':806*11,
            'utility_decision_calls':int(policy=='excluded' and phase==0),'utility_prediction_MACs':806*int(policy=='excluded' and phase==0),
            'utility_scaler_subtractions':806*int(policy=='excluded' and phase==0),'utility_scaler_divisions':806*int(policy=='excluded' and phase==0),
            'utility_bias_adds':int(policy=='excluded' and phase==0),'utility_comparisons':int(policy=='excluded' and phase==0),
            'grant_activation_delay_ticks_sum':delay,'handover_first_data_delay_ticks':handover}
  req(set(cost)==set(expected) and all(value.shape==(len(on),) for value in cost.values()),'cost keyset/shapes')
  for k,v in expected.items():req(int(cost[k][local])==v,'cost '+k);totals[k]+=v
 req(np.array_equal(boundary['features'],np.asarray(contexts)) and np.array_equal(boundary['modes'],np.asarray(modes,np.uint8)),'pre-source boundary decisions')
 req(np.array_equal(boundary['scene_ticks'],np.arange(offset,offset+len(on),30)),'boundary ticks')
 req((d/'authority_state.bin').read_bytes()==ledger.packed(offset+len(on)-1),'final authority slots')
 req((d/'final_state.bin').read_bytes()==ref.final_bytes() and prod['analytical_private_state_bytes']==149 and prod['analytical_host_state_bytes']==150,'all31 sender final state')
 ticks=offset+np.flatnonzero(scored);req(np.array_equal(rows['scene_ticks'],ticks) and np.array_equal(rows['target_ids_private'],y[scored]),'all scored rows/labels')
 independent_features=np.asarray(feature_rows,np.float64).reshape(-1,806);req(np.array_equal(rows['features'],independent_features),'all independent 806 onset features')
 req(totals==prod['costs'],'all costs totals')
 return independent_features,rows['target_ids_private'],totals,modes

def evaluate(cfg,out,b,fold,day,transport,policy):
 name=pname(fold,day,transport,policy);prod=producer(name,b);source=run.inputs(cfg,b);pair,head,utility=run.models(cfg,b,fold);oldcfg,_=run.parent.cfgload();on,off,y,scored=run.parent.load_source(oldcfg,b);lo=day*8640;d=BASE/name
 features,labels,totals,modes=verify_trace(d,on[lo:lo+8640],off[lo:lo+8640],y[lo:lo+8640],scored[lo:lo+8640],pair,lo,transport,policy,utility,prod,b)
 saved_prob=npz(d/'probabilities.npz',b,'producer probabilities')
 probabilities=old.task_probabilities(head,features);req(np.allclose(saved_prob['probabilities'],probabilities,rtol=2e-12,atol=2e-13) and np.array_equal(saved_prob['target_ids_private'],labels),'task probabilities')
 quality=old.metric(labels,probabilities);close(quality,prod['metrics'],'fixed eleven metrics')
 caps=all(totals[k]==0 for k in ('B12_overflows','aggregate_RX_cap_overflows','individual_recipient_B12_overflows'))
 return {'fold':fold,'day':day,'transport':transport,'policy':policy,'all_grants_and_local_queries_exact':True,'all_probabilities_metrics_costs_exact':True,'all_caps_exact':True,'caps_satisfied':caps,'metrics':quality,'costs':totals,'boundary_modes':modes}

def summary(cfg,out,b):
 reports=[]
 for f in (0,1):
  for d in run.parent.days(f,held=True):
   for t in TRANSPORTS:
    for p in POLICIES:
     r=replay_prior(rname(f,d,t,p),b);req(r['all_grants_and_local_queries_exact'] and r['all_probabilities_metrics_costs_exact'] and r['all_caps_exact'],'component proof');reports.append(r)
 prod=producer('summarize',b);req(prod['primary_protocol_gate'] is None,'producer gate pending')
 table=[]
 for t in TRANSPORTS:
  for p in POLICIES:
   rr=[r for r in reports if r['transport']==t and r['policy']==p];q={k:sum(r['costs'][k] for r in rr) for k in rr[0]['costs']};table.append({'transport':t,'policy':p,'metrics':old.metric(np.concatenate([npz(BASE/pname(r['fold'],r['day'],t,p)/'probabilities.npz',b,'held probabilities')['target_ids_private'] for r in rr]),np.concatenate([npz(BASE/pname(r['fold'],r['day'],t,p)/'probabilities.npz',b,'held probabilities')['probabilities'] for r in rr])),'costs':q})
 by={(x['transport'],x['policy']):x for x in table};contrast=[]
 for f in (0,1):
  a=[r for r in reports if r['fold']==f and r['transport']=='persistent' and r['policy']=='excluded'];e=[r for r in reports if r['fold']==f and r['transport']=='explicit' and r['policy']=='excluded']
  def fold_metric(items):
   values=[npz(BASE/pname(r['fold'],r['day'],r['transport'],r['policy'])/'probabilities.npz',b,'fold probabilities') for r in items]
   return old.metric(np.concatenate([v['target_ids_private'] for v in values]),np.concatenate([v['probabilities'] for v in values]))
  ma,me=fold_metric(a),fold_metric(e)
  contrast.append({'fold':f,'NLL_explicit_minus_persistent_nats_per_onset':me['NLL_nats_per_onset']-ma['NLL_nats_per_onset'],'macroF1_persistent_minus_explicit':ma['macroF1']-me['macroF1'],'TX_persistent_minus_explicit_bytes':sum(r['costs']['TX_bytes'] for r in a)-sum(r['costs']['TX_bytes'] for r in e),'RX_persistent_minus_explicit_bytes':sum(r['costs']['RX_bytes'] for r in a)-sum(r['costs']['RX_bytes'] for r in e)})
 caps=all(r['caps_satisfied'] for r in reports);primary=bool(caps and all(x['NLL_explicit_minus_persistent_nats_per_onset']>0 and x['macroF1_persistent_minus_explicit']>=-.005 and x['TX_persistent_minus_explicit_bytes']<0 and x['RX_persistent_minus_explicit_bytes']<0 for x in contrast))
 candidate=by[('persistent','excluded')];parent_summary=run.inputs(cfg,b).report('summarize');strong=[v for v in parent_summary['table'] if v['policy'] in ('static_without_control_ticks','cyclic_without_control_ticks')]
 def dominates(control):
  cv=(control['NLL_nats_per_onset'],-control['macroF1'],control['TX_bytes'],control['RX_bytes'],control['slot_tests']);av=(candidate['metrics']['NLL_nats_per_onset'],-candidate['metrics']['macroF1'],candidate['costs']['TX_bytes'],candidate['costs']['RX_bytes'],candidate['costs']['slot_tests']);return all(x<=y for x,y in zip(cv,av)) and any(x<y for x,y in zip(cv,av))
 frontier=not any(dominates(control) for control in strong)
 result={'table':table,'excluded_fold_contrasts':contrast,'resource_cap_gate':caps,'primary_protocol_gate':primary,'strong_public_frontier_gate':frontier,'numerical_feasibility_gate':bool(primary and frontier),'feasibility_gate':bool(primary and frontier),'all_required_proofs_complete':True,'scalar_same_graph_FSM_and_trace_equal':True}
 for key in ('table','excluded_fold_contrasts','resource_cap_gate','numerical_primary_protocol_gate','strong_public_frontier_gate','numerical_feasibility_gate'):
  close(result['primary_protocol_gate'] if key=='numerical_primary_protocol_gate' else result[key],prod[key],key)
 return result

def main():
 ap=argparse.ArgumentParser();ap.add_argument('stage',choices=('run','summarize'));ap.add_argument('--fold',type=int,choices=(0,1));ap.add_argument('--day',type=int,choices=range(10));ap.add_argument('--transport',choices=TRANSPORTS);ap.add_argument('--policy',choices=POLICIES);a=ap.parse_args();provided=all(v is not None for v in (a.fold,a.day,a.transport,a.policy));req(provided if a.stage=='run' else not any(v is not None for v in (a.fold,a.day,a.transport,a.policy)),'args')
 resources.establish_resources();gate=resources.resource_gate();cfg,_=run.cfgload();head,dirty=repository_state(ROOT);prov={'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}};n=rname(a.fold,a.day,a.transport,a.policy) if a.stage=='run' else 'replay_summarize';out=BASE/n;req(not out.exists(),'append only');out.mkdir();b=[file_evidence(ROOT/m,purpose='committed independent authority verifier') for m in MODULES]+[file_evidence(CONFIG,purpose='frozen authority config')];r={'schema':'autorole.casas.query-authority-replay.v1','stage':n,'complete':False,'resources':gate,'provenance':prov,'input_bindings':b};start=time.monotonic()
 try:r.update(evaluate(cfg,out,b,a.fold,a.day,a.transport,a.policy) if a.stage=='run' else summary(cfg,out,b),complete=True)
 except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(r)))<=8<<20,'cap');write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('stage','complete','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
