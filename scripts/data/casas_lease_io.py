"""Frozen protocol I/O and paid lease trace retention; no model fitting logic."""
from __future__ import annotations
import gzip, hashlib, json
from pathlib import Path
import numpy as np
import yaml

import run_casas_decoder_utility as source
from autorole.data.casas_paid_lease import LeaseNetwork
from autorole.data.casas_context import receiver_features
from autorole.data.casas_lease_learning import choose_modes
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state, verify_file_evidence

ROOT=source.ROOT; BASE=ROOT/'outputs/p1r_activity/casas_paid_lease_v1'; CONFIG=ROOT/'configs/tasks/casas_paid_lease_v1.yaml'
POLICIES=('fixed_cyclic','fixed_static','alternating_leases','cyclic_without_control_ticks','static_without_control_ticks')
MODULES=('scripts/data/run_casas_paid_lease.py','scripts/data/casas_lease_io.py','src/autorole/data/casas_lease_learning.py','src/autorole/data/casas_paid_lease.py','src/autorole/data/casas_lease_sender.py','src/autorole/data/casas_lease_receiver.py','scripts/data/run_casas_decoder_utility.py','scripts/data/run_casas_common_receiver.py','src/autorole/data/casas_static_pair.py','src/autorole/data/casas_context.py','src/autorole/data/casas_wire.py','src/autorole/models/soft_code.py','src/autorole/utils/provenance.py')
FIELDS=('observed_on','observed_off','current_known','context_cache','context_source_age','history_age_on','history_age_off','history_rolling_on','history_rolling_off','history_known_fraction','history_source_age')
def req(x,m):
 if not x:raise ValueError(m)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def qualification(bindings=None):
 path=BASE/'synthetic_qualification_v1/result.json';r=json.loads(path.read_text())
 req(r.get('complete') is True and len(r.get('cases',[]))==6,'synthetic instrument qualification required')
 for p,digest in r['source_sha256'].items():req(sha(ROOT/p)==digest,'instrument changed after qualification: '+p)
 req(all(v['all_sender_jobs_and_final_exact'] and v['all_receiver_fields_and_806_exact'] for v in r['cases']),'instrument parity missing')
 if bindings is not None:bindings.append(file_evidence(path,purpose='six-case current-source synthetic instrument qualification'))
 return sha(path)
def cfgload():
 head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
 req(cfg['schema']=='autorole.casas.paid-lease.v1' and cfg['status']=='frozen_exploratory_train_only_paid_lease_v1' and cfg['source']['allowed_ticks']==[0,86400] and cfg['source']['nodes']==31 and cfg['source']['classes']==11 and cfg['calendar']['lease_ticks']==30 and cfg['folds']['held_day_blocks']==[[0,1,2,3,4],[5,6,7,8,9]] and cfg['task_decoder']['optimizer']==dict(ridge=.001,maxiter=300,maxfun=500,gtol=1e-8,ftol=1e-14),'frozen protocol')
 return cfg,{'commit':head,'git_status':dirty.splitlines(),'config_sha256':sha(CONFIG),'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES},'instrument_qualification_sha256':qualification()}
def prior(name,bindings):
 path=BASE/name/'result.json';r=json.loads(path.read_text());req(r.get('complete') and r.get('stage')==name and r['provenance']['config_sha256']==sha(CONFIG) and r['provenance']['module_sha256']=={p:sha(ROOT/p) for p in MODULES},'prior identity')
 req(r['provenance'].get('instrument_qualification_sha256')==qualification(),'changed instrument qualification')
 for item in r.get('artifacts',[]):
  p=verify_file_evidence(item);req(p.resolve().is_relative_to(ROOT),'artifact escapes root')
 for item in r.get('input_bindings',[]):
  p=verify_file_evidence(item);req(p.resolve().is_relative_to(ROOT),'input escapes root')
 bindings.append(file_evidence(path,purpose='completed paid lease stage '+name));return r
def load_source(cfg,bindings):
 path=ROOT/cfg['source']['path'];req(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT) and sha(path)==cfg['source']['sha256'],'source identity');bindings.append(file_evidence(path,purpose='first ten FIT days only'))
 on,off=(source.interval(path,k,(31,)) for k in ('on_counts','off_counts'));y,scored=(source.interval(path,k,()) for k in ('target_ids','scored_mask'))
 req(on.shape==off.shape==(86400,31) and on.dtype.kind in 'iu' and off.dtype.kind in 'iu' and np.all((on>=0)&(on<=65535)) and np.all((off>=0)&(off<=65535)) and scored.dtype==bool and int(scored.sum())==350 and np.all((y[scored]>=0)&(y[scored]<11)),'source domain');return on.astype(np.uint16),off.astype(np.uint16),y.astype(np.int64),scored
def days(fold,held=False):
 req(fold in (0,1),'fold');block=range(5*fold,5*fold+5);return tuple(block if held else [d for d in range(10) if d not in block])
def pair(fold,bindings):
 r=prior('prepare_f'+str(fold),bindings);v=r['selected_pair'];req(isinstance(v,list) and len(v)==2 and 0<=v[0]<v[1]<31,'selected pair');return tuple(v)
def network(pair,day,policy):
 req(policy in POLICIES and 0<=day<10,'policy/day');static=policy in ('fixed_static','static_without_control_ticks');return LeaseNetwork(pair,day*8640,paid=policy not in ('cyclic_without_control_ticks','static_without_control_ticks'),mode=1 if static else 0)
def _mode(policy,local,predictor,net):
 if policy in ('fixed_cyclic','cyclic_without_control_ticks'):return 0
 if policy in ('fixed_static','static_without_control_ticks'):return 1
 if policy=='alternating_leases':return (local//30)%2
 req(policy=='learned' and predictor is not None,'learned policy predictor');return int(choose_modes(predictor,receiver_features(net.snapshot()))[0])
def advance(net,onrow,offrow,policy,predictor=None):
 boundary=net.boundary;mode=_mode(policy,net.steps,predictor,net) if boundary else None
 return net.step(onrow,offrow,**({'mode':mode} if boundary else {}))
def write_trace(out,net,on,off,y,scored,policy,predictor=None):
 out=Path(out);req(on.shape==off.shape==(8640,31) and y.shape==scored.shape==(8640,),'day arrays');start=net.next_tick;snap={k:[] for k in FIELDS};features=[];row_ticks=[];boundaries=[];boundary_ticks=[];modes=[];jobs=[];controls=[];cost={}
 for tick in range(8640):
  chosen=None
  if net.boundary:
   boundaries.append(receiver_features(net.snapshot())[0]);boundary_ticks.append(net.next_tick);chosen=_mode(policy,net.steps,predictor,net);modes.append(chosen)
  row=net.step(on[tick],off[tick],**({'mode':chosen} if chosen is not None else {}));obs=row['observation']
  for k in FIELDS:snap[k].append(obs[k][0])
  if scored[tick]:features.append(receiver_features(obs)[0]);row_ticks.append(start+tick)
  encoded=[]
  for job in row['jobs']:
   value=list(job);value[9]=bytes(value[9]).hex();encoded.append(value)
  jobs.append(encoded)
  if row['control']:controls.append([tick,bytes(row['control']).hex()])
  for k,v in row['costs'].items():cost.setdefault(k,[]).append(v)
 arrays={k:np.asarray(v) for k,v in snap.items()};np.savez_compressed(out/'snapshot_fields.npz',**arrays)
 np.savez_compressed(out/'rows.npz',features=np.asarray(features,np.float64).reshape(-1,806),scene_ticks=np.asarray(row_ticks,np.int64),target_ids_private=y[scored].astype(np.int64))
 np.savez_compressed(out/'boundary.npz',features=np.asarray(boundaries,np.float64).reshape(-1,806),scene_ticks=np.asarray(boundary_ticks,np.int64),modes=np.asarray(modes,np.uint8))
 np.savez_compressed(out/'costs.npz',**{k:np.asarray(v) for k,v in cost.items()})
 (out/'trace_jobs.json.gz').write_bytes(gzip.compress(json.dumps(jobs,separators=(',',':')).encode(),mtime=0));(out/'controls.json.gz').write_bytes(gzip.compress(json.dumps(controls,separators=(',',':')).encode(),mtime=0))
 final=net.sender.snapshot()['final_bytes'];(out/'final_state.bin').write_bytes(final)
 totals={k:int(np.asarray(v).sum()) for k,v in cost.items()};calls=len(boundaries) if policy=='learned' else 0
 totals.update(logical_task_readout_MACs=8640*806*11,utility_decision_calls=calls,utility_prediction_MACs=806*calls,utility_scaler_subtractions=806*calls,utility_scaler_divisions=806*calls,utility_bias_adds=calls,utility_comparisons=calls)
 metadata={'ticks':8640,'onsets':int(scored.sum()),'policy':policy,'logical_all_tick_readout_MACs':8640*806*11,'model_cost_proxy':'task readout logical only; private-onset rows projected numerically; utility inference actually called once per paid learned boundary','all_node_sensing_history_updates':8640*31,'analytical_private_state_bytes':146,'analytical_host_state_bytes':147,'task_model_scaler_bytes_float64':83912,'utility_model_scaler_bytes_float64':19352 if policy=='learned' else 0,'final_state_artifact':'final_state.bin','next_tick':net.next_tick,'costs':totals,'source_fields':'on/off only advance sender; private labels only rows.npz target_ids_private','receiver_feature_fields':'postdelivery rows; pre-source boundary snapshots'}
 req(sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'trace artifact cap');return metadata

__all__=['ROOT','BASE','CONFIG','POLICIES','MODULES','cfgload','prior','load_source','days','pair','network','advance','write_trace','qualification']
