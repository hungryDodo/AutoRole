#!/usr/bin/env python3
"""Frozen availability/information factorial on consumed METR development."""
from __future__ import annotations
import argparse,hashlib,json,os
from pathlib import Path
import sys,time
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import yaml
import audit_sensorscope_metadata as caps
from evaluate_metr_paid_peer import load_prepared,save_npz,finish
from fit_metr_local_forecast import anchors,metrics
from autorole.data import metr_budget as budget,metr_peer
from autorole.models import local_forecast as kernel
from autorole.utils.provenance import committed_bytes,file_evidence,verify_file_evidence,repository_state,write_exclusive_json

CONFIG='configs/tasks/metr_sensing_budget_v1.yaml';CASES=['full','half_1729','half_2718','half_3141'];DIMS={'simple':27,'stateful':84,'age':87,'peer':87}
MODULES=['scripts/data/evaluate_metr_sensing_budget.py','src/autorole/data/metr_budget.py','src/autorole/data/metr_peer.py','src/autorole/models/local_forecast.py','scripts/data/evaluate_metr_paid_peer.py','scripts/data/fit_metr_local_forecast.py','scripts/data/qualify_pems_roster.py','scripts/data/qualify_pems_trace.py','src/autorole/data/pems_hdf.py','src/autorole/utils/provenance.py','src/autorole/utils/q7.py','scripts/data/audit_sensorscope_metadata.py']
def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def inventory():
 head,dirty=repository_state(ROOT);raw=committed_bytes(ROOT/CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
 assert cfg['schema']=='autorole.metr-sensing-budget.v1' and cfg['availability']['cases']==CASES and cfg['models']['learned_arms']==list(DIMS)
 assert [cfg['partitions'][k] for k in ['FIT','DEV','RESERVED']]==[[0,8064],[8064,12096],[12096,34272]]
 return cfg,{'commit':head,'git_status':dirty.splitlines(),'config':CONFIG,'config_sha256':sha(raw),'module_sha256':{p:sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'command':sys.argv}
def parent_data(cfg):
 p=ROOT/cfg['parent']['prepared'];review=ROOT/cfg['parent']['result']
 assert sha(review.read_bytes())==cfg['parent']['sha256'] and read(review)['complete']
 assert sha((p/'result.json').read_bytes())==cfg['parent']['prepared_sha256'] and sha((p/'data.npz').read_bytes())==cfg['parent']['prepared_data_sha256']
 data,bound=load_prepared(p);ids=read(p/'graph.json')['station_ids']
 return data,ids,[bound,file_evidence(review,purpose='negative_continuous_sensing_parent')]
def groups(case,ids):return np.zeros(len(ids),dtype=np.int8) if case=='full' else budget.groups_for_seed(ids,int(case.split('_')[1]))
def observations(data,case,which,group):
 start=0 if which=='fit' else 8064;q=data[which+'_q'];v=data[which+'_valid']
 active=budget.activity(len(q),207,start,None if case=='full' else group,full=case=='full')
 oq,ov=budget.observe(q,v,active);context=budget.build_context(oq,ov,start)
 return oq,ov,active,context
def reduced(scores):return {name:{'pooled':score['pooled'],'weeks':score['weeks']} for name,score in scores.items()}
def cohort_metrics(predictions,data,active):
 rows=anchors(0,4032);out={}
 for label,cohort in [('active_anchor',active[rows]),('inactive_anchor',~active[rows])]:
  out[label]={}
  for name,pred in predictions.items():
   error=np.asarray(pred,dtype=np.float64)-data['target'];parts=[]
   for select in [np.ones((len(rows),1),bool),(data['target_rows']<10080)[:,None],(data['target_rows']>=10080)[:,None]]:
    values=error[data['eligible']&cohort&select];parts.append({'eligible_cells':int(values.size),'mae_rawunits':None if not values.size else float(np.mean(np.abs(values))),'rmse_rawunits':None if not values.size else float(np.sqrt(np.mean(values*values)))})
   out[label][name]={'pooled':parts[0],'weeks':parts[1:]}
 return out
def costs(data,active,observed_valid,arm):
 learned=arm in DIMS;paid=arm in ['age','peer','direct'];stateful=arm in ['stateful','age','peer'];degree=np.bincount(data['peers'],minlength=207);D=DIMS.get(arm,0)
 sent=active[:,data['peers']];send=int(sent.sum()) if paid else 0;delivered=int(sent[:-1].sum()) if paid else 0
 switches=int(np.count_nonzero(active[1:]!=active[:-1])+active[0].sum()+active[-1].sum())
 return {'DEV_sensing_attempts':int(active.sum()),'DEV_frontend_checks':int(active.sum()),'DEV_switch_commands':switches,'DEV_inference_calls':831726,'DEV_prediction_MAC':831726*D,'DEV_history_value_mask_writes':1669248 if learned else 0,'DEV_lastvalid_updates':int(observed_valid.sum()),'DEV_EMA_updates':int(observed_valid.sum())*2 if stateful else 0,'DEV_clock_zero_writes':831726*55 if stateful else 0,'DEV_clock_onehot_set_writes':831726*2 if stateful else 0,
         'history_bytes_each_node':24 if learned else 0,'lastvalid_cache_bytes_each_node':6,'EMA_bytes_each_node':2 if stateful else 0,'rawtick_bytes_each_node':4,'group_bytes_each_node':1,'model_bytes_each_node':D+6 if learned else 1,'inference_working_fields_bytes_each_node':D+13 if learned else (11 if paid else 2),
         'receiver_cache_bytes_each_node':10 if paid else 0,'packet_working_fields_bytes_each_node':24 if paid else 0,'route_bytes_per_node':((4+2*degree) if paid else np.zeros(207,int)).tolist(),'inflight_bytes_per_node':((12*degree) if paid else np.zeros(207,int)).tolist(),
         'sent_packets':send,'delivered_packets':delivered,'TX_bytes':send*12,'RX_bytes':delivered*12,'RX_listen_tick_opportunities':834624 if paid else 0,'packet_serialize_calls':send,'packet_parse_calls':delivered,'peer_cache_updates':delivered,'direct_fulltimestamp_comparisons':831726 if arm=='direct' else 0,'scope':'analytical per-node fields and operations, not host array work, full MCU peak RAM, measured energy/radio/latency'}
def prepare(out,cfg,prov):
 started=time.monotonic();gate=caps.resource_gate();data,ids,bindings=parent_data(cfg);case_reports={};arrays={}
 for case in CASES:
  group=groups(case,ids);arrays['groups_'+case]=group;audits={};digests={}
  for which,start in [('fit',0),('dev',8064)]:
   q,v,active,context=observations(data,case,which,group);packets=budget.build_packets(q,v,active,data['peers'],start)
   audits[which]=metr_peer.packet_audit(packets,partition_stop=start+len(q));digests[which]={'activity_sha256':sha(active.tobytes()),'observed_q_sha256':sha(q.tobytes()),'observed_valid_sha256':sha(v.tobytes()),'sensing_attempts':int(active.sum())}
   if which=='dev':
    rules=budget.rule_predictions(context,anchors(0,4032),data['peers'],8064,packets)
    for name,pred in rules.items():arrays[case+'_'+name]=pred
    scores=metrics(rules,data['target'],data['eligible'],data['target_rows']);cohorts=cohort_metrics(rules,data,active)
    rulecost={arm:costs(data,active,v,arm) for arm in ['hold','direct']}
    assert int(active.sum())==(834624 if case=='full' else 417312)
    assert rulecost['hold']['DEV_switch_commands']==(414 if case=='full' else 34776)
  case_reports[case]={'groups':group.tolist(),'digests':digests,'wire_audits':audits,'rule_metrics':scores,'rule_cohorts':cohorts,'rule_costs':rulecost}
 save_npz(out/'rules_and_groups.npz',**arrays)
 finish(out,{'schema':'autorole.metr-budget-prepared.v1','action':'prepare','resources':gate,'provenance':prov,'input_bindings':bindings,'cases':case_reports,'reserved_unopened':[12096,34272],'no_new_source_values':True},started)
def fit(out,prepared,case,arm,cfg,prov):
 started=time.monotonic();gate=caps.resource_gate();data,ids,bindings=parent_data(cfg);prep=read(prepared/'result.json');assert prep['complete'] and prep['schema']=='autorole.metr-budget-prepared.v1'
 for item in prep['output_artifacts']:verify_file_evidence(item)
 bindings.append(file_evidence(prepared/'result.json',purpose='prospective_groups_and_rules'));group=groups(case,ids);assert group.tolist()==prep['cases'][case]['groups'];D=DIMS[arm]
 q,v,active,context=observations(data,case,'fit',group);packets=budget.build_packets(q,v,active,data['peers'],0) if arm in ['age','peer'] else None
 selected=anchors(0,8064);gram=np.zeros((D+1,D+1));cross=np.zeros(D+1);count=0
 for offset in range(0,len(selected),288):
  rows=selected[offset:offset+288];feature=budget.feature_batch(q,v,rows,data['peers'],0,arm,context,packets).reshape(-1,D)
  labels=data['fit_valid'][rows+3].reshape(-1);design=np.column_stack((np.ones(int(labels.sum())),feature[labels].astype(np.float64)/127));target=data['fit_q'][rows+3].reshape(-1)[labels].astype(np.float64)/127
  gram+=design.T@design;cross+=design.T@target;count+=len(target)
 assert count==1503541;theta=kernel.fit_ridge_from_stats(gram,cross,count,.001);model=kernel.quantize_model(theta)
 q,v,active,context=observations(data,case,'dev',group);packets=budget.build_packets(q,v,active,data['peers'],8064) if arm in ['age','peer'] else None
 selected=anchors(0,4032);integer=np.empty((len(selected),207),np.int8);floating=np.empty(integer.shape,np.float32)
 for offset in range(0,len(selected),288):
  rows=selected[offset:offset+288];feature=budget.feature_batch(q,v,rows,data['peers'],8064,arm,context,packets).reshape(-1,D);section=slice(offset,offset+len(rows));shape=(len(rows),207)
  integer[section]=kernel.predict_int(feature,model).reshape(shape);floating[section]=kernel.predict_float(feature,theta).reshape(shape).astype(np.float32)
 predictions={'integer':integer,'float':floating};scores=metrics(predictions,data['target'],data['eligible'],data['target_rows'])
 save_npz(out/'model.npz',theta=theta,W=model['weights'],bias=model['bias'],shift=np.uint8(model['shift']),gram=gram,cross=cross,count=np.int64(count))
 save_npz(out/'predictions.npz',integer=integer,floating=floating)
 finish(out,{'schema':'autorole.metr-budget-model.v1','action':'fit','case':case,'arm':arm,'dimension':D,'resources':gate,'provenance':prov,'input_bindings':bindings,'fit_eligible_targets':count,'metrics':scores,'cohorts':cohort_metrics(predictions,data,active),'integer_minus_float_MAE_rawunits':scores['integer']['pooled']['mae_rawunits']-scores['float']['pooled']['mae_rawunits'],'costs':costs(data,active,v,arm),'weight_shift':model['shift']},started)
def summarize(out,prepared,models,cfg,prov):
 started=time.monotonic();gate=caps.resource_gate();prep=read(prepared/'result.json');bindings=[file_evidence(prepared/'result.json',purpose='prepared_rules')];reports={};scores={};resource={};cohorts={}
 for case in CASES:
  scores[case]={name:reduced({name:s})[name] for name,s in prep['cases'][case]['rule_metrics'].items()};resource[case]=dict(prep['cases'][case]['rule_costs']);cohorts[case]=dict(prep['cases'][case]['rule_cohorts']);reports[case]={}
  for arm in DIMS:
   path=models/case/arm/'result.json';r=read(path);assert r['complete'] and r['case']==case and r['arm']==arm
   for item in r['output_artifacts']:verify_file_evidence(item)
   reports[case][arm]=r;scores[case][arm]=reduced(r['metrics']);resource[case][arm]=r['costs'];cohorts[case][arm]=r['cohorts'];bindings.append(file_evidence(path,purpose='fixed_model'))
 numerical=all(reports[c][a]['integer_minus_float_MAE_rawunits']<=.25 for c in CASES for a in DIMS);comparisons={};passrows=[]
 for case in CASES[1:]:
  rows=[]
  for week in range(2):
   peer=scores[case]['peer']['integer']['weeks'][week];controls=[scores[case][a]['integer']['weeks'][week] for a in ['simple','stateful','age']]+[scores[case][a]['weeks'][week] for a in ['hold','direct']]
   best_mae=min(x['mae_rawunits'] for x in controls);best_rmse=min(x['rmse_rawunits'] for x in controls)
   interaction=(scores[case]['age']['integer']['weeks'][week]['mae_rawunits']-peer['mae_rawunits'])-(scores['full']['age']['integer']['weeks'][week]['mae_rawunits']-scores['full']['peer']['integer']['weeks'][week]['mae_rawunits'])
   float_interaction=(scores[case]['age']['float']['weeks'][week]['mae_rawunits']-scores[case]['peer']['float']['weeks'][week]['mae_rawunits'])-(scores['full']['age']['float']['weeks'][week]['mae_rawunits']-scores['full']['peer']['float']['weeks'][week]['mae_rawunits'])
   checks={'peer_MAE_1percent':peer['mae_rawunits']<=.99*best_mae,'peer_RMSE_guard':peer['rmse_rawunits']<=1.01*best_rmse,'interaction_ge0point02':interaction>=.02};passrows.extend(checks.values())
   rows.append({'week':week,'peer_MAE_rawunits':peer['mae_rawunits'],'best_control_MAE_rawunits':best_mae,'peer_RMSE_rawunits':peer['rmse_rawunits'],'best_control_RMSE_rawunits':best_rmse,'integer_interaction_rawunits':interaction,'float_interaction_rawunits':float_interaction,'checks':checks})
  comparisons[case]=rows
 finish(out,{'schema':'autorole.metr-budget-summary.v1','action':'summarize','resources':gate,'provenance':prov,'input_bindings':bindings,'primary_gate':all(passrows+[numerical]),'all16_numerical_guard':numerical,'comparisons':comparisons,'metrics':scores,'cohorts':cohorts,'costs':resource,'scope':'paired consumed-source availability/information factorial including refits and quantization; no population/source-independent confirmation, novel role, net physical cost or radio claim; RESERVED12096plus/allBAY unopened'},started)
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','fit','summarize']);p.add_argument('--output',type=Path,required=True);p.add_argument('--prepared',type=Path);p.add_argument('--models',type=Path);p.add_argument('--case',choices=CASES);p.add_argument('--arm',choices=DIMS);args=p.parse_args();caps.establish_resources();cfg,prov=inventory();args.output.mkdir(parents=True,exist_ok=False)
 try:
  if args.action=='prepare':prepare(args.output,cfg,prov)
  elif args.action=='fit':
   assert args.prepared is not None and args.case is not None and args.arm is not None;fit(args.output,args.prepared,args.case,args.arm,cfg,prov)
  else:
   assert args.prepared is not None and args.models is not None;summarize(args.output,args.prepared,args.models,cfg,prov)
 except Exception as error:
  write_exclusive_json(args.output/'failure.json',{'complete':False,'error':type(error).__name__+': '+str(error),'provenance':prov,'partial_artifacts_preserved':True});raise
if __name__=='__main__':main()
