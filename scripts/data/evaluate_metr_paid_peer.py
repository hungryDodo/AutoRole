#!/usr/bin/env python3
"""Fixed paid-peer information opportunity on already consumed METR FIT/DEV."""
from __future__ import annotations
import argparse,csv,hashlib,io,json,os
from pathlib import Path
import sys,time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'src'))
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import numpy as np
import yaml
import audit_sensorscope_metadata as caps
from qualify_pems_trace import _bind_opaque_source,_strict_ids
from qualify_pems_roster import parse_roster,check_station_id_order
from fit_metr_local_forecast import anchors,metrics
from autorole.data.pems_hdf import inspect_metadata,guard_decode_footprint
from autorole.data import metr_peer as peer
from autorole.models import local_forecast as kernel
from autorole.utils.provenance import committed_bytes,file_evidence,verify_file_evidence,repository_state,write_exclusive_json
from autorole.utils.q7 import round_half_away_from_zero

CONFIG='configs/tasks/metr_paid_peer_opportunity_v1.yaml'
PARENT_SHA='fd599b56a2e721cc42ce696af4621a33cf4fe4dc580adeecdd83e53d684affde'
ARMS=['local','age_p1','self_p1','peer_p1','age_p12','self_p12','peer_p12']
MODULES=['scripts/data/evaluate_metr_paid_peer.py','src/autorole/data/metr_peer.py','src/autorole/models/local_forecast.py','src/autorole/data/pems_hdf.py','src/autorole/utils/q7.py','src/autorole/utils/provenance.py','scripts/data/qualify_pems_roster.py','scripts/data/qualify_pems_trace.py','scripts/data/fit_metr_local_forecast.py','scripts/data/audit_sensorscope_metadata.py']

def sha(raw):return hashlib.sha256(raw).hexdigest()
def read(path):return json.loads(Path(path).read_text())
def inventory():
 head,dirty=repository_state(ROOT);raw=committed_bytes(ROOT/CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
 assert cfg['schema']=='autorole.metr-paid-peer-opportunity.v1'
 assert [cfg['partitions'][k] for k in ['FIT','DEV','RESERVED']]==[[0,8064],[8064,12096],[12096,34272]]
 assert cfg['models']['arms']==ARMS and cfg['features']['total_dimension']==84
 return cfg,{'commit':head,'git_status':dirty.splitlines(),'config':CONFIG,'config_sha256':sha(raw),'module_sha256':{p:sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'command':sys.argv}

def save_npz(path,**arrays):
 with path.open('xb') as stream:np.savez_compressed(stream,**arrays)

def finish(out,result,started):
 result.update(complete=True,elapsed_seconds=time.monotonic()-started,versions={'numpy':np.__version__,'python':sys.version})
 result['output_artifacts']=[file_evidence(p,purpose='paid_peer_evidence') for p in sorted(out.iterdir()) if p.is_file()]
 assert sum(p.stat().st_size for p in out.iterdir())+len(json.dumps(result,allow_nan=False))<=8<<20
 write_exclusive_json(out/'result.json',result)
 print(json.dumps({k:result[k] for k in ['complete','action','elapsed_seconds']}))

def prepare(out,cfg,prov):
 started=time.monotonic();gate=caps.resource_gate();source_cfg=cfg['source'];parent=ROOT/cfg['parent']['result']
 assert sha(parent.read_bytes())==PARENT_SHA and read(parent)['complete']
 roster_path=ROOT/source_cfg['roster'];id_path=ROOT/source_cfg['ordered_ids']
 assert sha(roster_path.read_bytes())==source_cfg['roster_sha256'] and sha(id_path.read_bytes())==source_cfg['ordered_ids_sha256']
 roster=parse_roster(roster_path.read_bytes());check_station_id_order(roster['station_ids'],id_path.read_bytes())
 ids=_strict_ids(id_path.read_bytes());coords=np.array([[float(row['latitude']),float(row['longitude'])] for row in csv.DictReader(io.StringIO(roster_path.read_text()))])
 peers=peer.nearest_peers(coords);outdegree=np.bincount(peers,minlength=207)
 assert len(peers)==207 and np.all(peers!=np.arange(207))
 source=ROOT/source_cfg['path'];bound=_bind_opaque_source(source,ROOT/source_cfg['assembly'])
 assert bound['sha256']==source_cfg['sha256'] and bound['size_bytes']==57038056
 meta=inspect_metadata(source,ids);layout=meta['datasets']['block0_values']
 assert meta['rows']==34272 and meta['stations']==207 and meta['expected_to_hdf_permutation']==list(range(207))
 assert layout['dtype']=='<f8' and layout['chunks'] is None and not layout['filters']
 for start,stop in [(0,8064),(8064,12096)]:assert guard_decode_footprint(layout['shape'],None,start,stop)==(start,stop)
 import h5py
 assert h5py.__version__=='3.16.0'
 write_exclusive_json(out/'exposure.json',{'value_decode_attempted':True,'authorized_rows':{'FIT':[0,8064],'DEV':[8064,12096]},'reserved_unopened':[12096,34272],'provenance':prov})
 with h5py.File(source,'r') as handle:
  fit_raw=handle['df/block0_values'][0:8064,:];dev_raw=handle['df/block0_values'][8064:12096,:]
 fq,fv,fc=kernel.quantize_signal(fit_raw);dq,dv,dc=kernel.quantize_signal(dev_raw)
 assert {'FIT':fc,'DEV':dc}==read(parent)['diagnostics']
 assert int(round_half_away_from_zero(np.mean(fq[fv])))==59
 selected=anchors(0,4032);target=dev_raw[selected+3];eligible=dv[selected+3];target_rows=selected+8067
 assert int(eligible.sum())==744931
 save_npz(out/'data.npz',fit_q=fq,fit_valid=fv,dev_q=dq,dev_valid=dv,target=target,eligible=eligible,target_rows=target_rows,peers=peers,coordinates=coords)
 graph={'station_ids':ids,'incoming_peer_column':peers.tolist(),'outgoing_degree':outdegree.tolist(),'scope':'nominal nearest logical association; no radio or density inference'}
 write_exclusive_json(out/'graph.json',graph)
 audits={}
 for name,q,valid,start in [('FIT',fq,fv,0),('DEV',dq,dv,8064)]:
  for period in [1,12]:
   packets=peer.build_packets(q,valid,peers,start,period)
   audits[name+'_p'+str(period)]=peer.packet_audit(packets,partition_stop=start+len(q))
 write_exclusive_json(out/'wire_audits.json',audits)
 finish(out,{'schema':'autorole.metr-peer-prepared.v1','action':'prepare','resources':gate,'provenance':prov,'input_bindings':[bound,file_evidence(parent,purpose='local_baseline_parent'),file_evidence(roster_path,purpose='nominal_roster'),file_evidence(id_path,purpose='ordered_station_ids')],'diagnostics':{'FIT':fc,'DEV':dc},'value_exposure_rows':{'FIT':[0,8064],'DEV':[8064,12096]},'reserved_unopened':[12096,34272],'h5py_version':h5py.__version__},started)

def load_prepared(path):
 report=read(path/'result.json');assert report['complete'] and report['schema']=='autorole.metr-peer-prepared.v1'
 for item in report['output_artifacts']:verify_file_evidence(item)
 with np.load(path/'data.npz',allow_pickle=False) as saved:data={k:saved[k] for k in saved.files}
 return data,file_evidence(path/'result.json',purpose='prepared_development_input')

def costs(data,mode,period):
 degree=np.bincount(data['peers'],minlength=207);paid=mode!='local'
 sends=len(np.arange(8064,12096)[np.arange(8064,12096)%period==0])*207 if paid else 0
 delivered=len(np.arange(8064,12095)[np.arange(8064,12095)%period==0])*207 if paid else 0
 route=(4+2*degree) if paid else np.zeros(207,dtype=int)
 return {'DEV_sensing_values':834624,'DEV_frontend_checks':834624,'DEV_history_value_mask_writes':1669248,
         'DEV_valid_EMA_updates':int(data['dev_valid'].sum())*2,'DEV_EMA_integer_mul_add_round_each':int(data['dev_valid'].sum())*2,
         'DEV_inference_calls':831726,'DEV_prediction_MAC':831726*84,'DEV_clock_zero_writes':831726*55,'DEV_clock_onehot_set_writes':831726*2,
         'model_bytes_each_node':90,'history_bytes_each_node':24,'EMA_bytes_each_node':2,'rawtick_bytes_each_node':4,
         'receiver_cache_bytes_each_node':10 if paid else 0,'packet_working_fields_bytes_each_node':24 if paid else 0,
         'logical_route_bytes_per_node':route.tolist(),'sender_inflight_bytes_per_node':(12*degree if paid else np.zeros(207,dtype=int)).tolist(),
         'inference_working_fields_bytes_each_node':97,'wire_packet_bytes':12,'sent_packets':sends,'delivered_packets':delivered,
         'TX_bytes':sends*12,'RX_bytes':delivered*12,'packet_serialize_calls':sends,'packet_parse_calls':delivered,'cache_updates':delivered,
         'logical_link_delay_ticks':1 if paid else 0,'allnodes_always_sense':True,'scope':'logical payload fields and operations only; no full peak RAM, physical energy/latency/radio claim'}

def fit(out,prepared,arm,cfg,prov):
 started=time.monotonic();gate=caps.resource_gate();data,bound=load_prepared(prepared)
 mode,period=('local',12) if arm=='local' else (arm.split('_p')[0],int(arm.split('_p')[1]))
 context=peer.build_context(data['fit_q'],data['fit_valid'],fallback=59,global_start=0)
 packets=None if mode=='local' else peer.build_packets(data['fit_q'],data['fit_valid'],data['peers'],0,period)
 selected=anchors(0,8064);gram=np.zeros((85,85));cross=np.zeros(85);count=0
 for offset in range(0,len(selected),288):
  rows=selected[offset:offset+288];feature=peer.feature_batch(data['fit_q'],data['fit_valid'],rows,data['peers'],period,mode,0,59,context=context,packets=packets).reshape(-1,84)
  valid=data['fit_valid'][rows+3].reshape(-1)
  design=np.column_stack((np.ones(int(valid.sum())),feature[valid].astype(np.float64)/127));target=data['fit_q'][rows+3].reshape(-1)[valid].astype(np.float64)/127
  gram+=design.T@design;cross+=design.T@target;count+=len(target)
 assert count==1503541
 theta=kernel.fit_ridge_from_stats(gram,cross,count,ridge=.001);model=kernel.quantize_model(theta)
 context=peer.build_context(data['dev_q'],data['dev_valid'],fallback=59,global_start=8064)
 packets=None if mode=='local' else peer.build_packets(data['dev_q'],data['dev_valid'],data['peers'],8064,period)
 selected=anchors(0,4032);integer=np.empty((len(selected),207),dtype=np.int8);floating=np.empty(integer.shape,dtype=np.float32)
 for offset in range(0,len(selected),288):
  rows=selected[offset:offset+288];feature=peer.feature_batch(data['dev_q'],data['dev_valid'],rows,data['peers'],period,mode,8064,59,context=context,packets=packets).reshape(-1,84)
  shape=(len(rows),207);section=slice(offset,offset+len(rows))
  integer[section]=kernel.predict_int(feature,model).reshape(shape);floating[section]=kernel.predict_float(feature,theta).reshape(shape).astype(np.float32)
 scores=metrics({'integer':integer,'float':floating},data['target'],data['eligible'],data['target_rows'])
 save_npz(out/'model.npz',theta=theta,W=model['weights'],bias=model['bias'],shift=np.uint8(model['shift']),gram=gram,cross=cross,count=np.int64(count))
 save_npz(out/'predictions.npz',integer=integer,floating=floating)
 finish(out,{'schema':'autorole.metr-peer-model.v1','action':'fit','arm':arm,'mode':mode,'period':period,'resources':gate,'provenance':prov,'input_bindings':[bound],'fit_eligible_targets':count,'metrics':scores,'integer_minus_float_MAE_rawunits':scores['integer']['pooled']['mae_rawunits']-scores['float']['pooled']['mae_rawunits'],'costs':costs(data,mode,period),'weight_shift':model['shift']},started)

def summarize(out,prepared,models,cfg,prov):
 started=time.monotonic();gate=caps.resource_gate();data,bound=load_prepared(prepared);reports={};bindings=[bound]
 for arm in ARMS:
  path=models/arm/'result.json';r=read(path);assert r['complete'] and r['arm']==arm
  for item in r['output_artifacts']:verify_file_evidence(item)
  reports[arm]=r;bindings.append(file_evidence(path,purpose='fixed_arm_result'))
 quantization=all(r['integer_minus_float_MAE_rawunits']<=.25 for r in reports.values())
 gates={};contrasts={}
 for period in [1,12]:
  candidate=reports['peer_p'+str(period)]['metrics']['integer'];controls=['local','age_p'+str(period),'self_p'+str(period)]
  mae=[];rmse=[];rows=[]
  for week in range(2):
   best_mae=min(reports[k]['metrics']['integer']['weeks'][week]['mae_rawunits'] for k in controls)
   best_rmse=min(reports[k]['metrics']['integer']['weeks'][week]['rmse_rawunits'] for k in controls)
   observed=candidate['weeks'][week];mae.append(observed['mae_rawunits']<=.99*best_mae);rmse.append(observed['rmse_rawunits']<=1.01*best_rmse)
   rows.append({'week':week,'peer_MAE_rawunits':observed['mae_rawunits'],'best_control_MAE_rawunits':best_mae,'peer_RMSE_rawunits':observed['rmse_rawunits'],'best_control_RMSE_rawunits':best_rmse,'MAE_1percent_gain':mae[-1],'RMSE_within1percent_degradation':rmse[-1]})
  gates[str(period)]={'MAE_1percent_both_weeks':all(mae),'RMSE_guard_both_weeks':all(rmse),'all7_quantization_guard':quantization,'pass':all(mae+rmse+[quantization])};contrasts[str(period)]=rows
 finish(out,{'schema':'autorole.metr-peer-summary.v1','action':'summarize','resources':gate,'provenance':prov,'input_bindings':bindings,
             'primary_period':12,'primary_gate':gates['12']['pass'],'secondary_period1_gate':gates['1']['pass'],'gates':gates,'contrasts':contrasts,
             'metrics':{arm:report['metrics'] for arm,report in reports.items()},'costs':{arm:report['costs'] for arm,report in reports.items()},
             'units':'source raw units unspecified MAE/RMSE lowerbetter; index ticks not measured latency','scope':'consumed processed development information-value diagnostic; no actor/novelty/net resource/native/independent-unit confirmation claim; RESERVED12096plus/allBAY unopened'},started)

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=['prepare','fit','summarize']);parser.add_argument('--output',type=Path,required=True);parser.add_argument('--prepared',type=Path);parser.add_argument('--models',type=Path);parser.add_argument('--arm',choices=ARMS)
 args=parser.parse_args();caps.establish_resources();cfg,prov=inventory();args.output.mkdir(parents=True,exist_ok=False)
 try:
  if args.action=='prepare':prepare(args.output,cfg,prov)
  elif args.action=='fit':
   assert args.prepared is not None and args.arm is not None;fit(args.output,args.prepared,args.arm,cfg,prov)
  else:
   assert args.prepared is not None and args.models is not None;summarize(args.output,args.prepared,args.models,cfg,prov)
 except Exception as error:
  write_exclusive_json(args.output/'failure.json',{'complete':False,'error':type(error).__name__+': '+str(error),'provenance':prov,'command':sys.argv,'partial_artifacts_preserved':True});raise

if __name__=='__main__':main()
