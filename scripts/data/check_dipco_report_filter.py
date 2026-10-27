#!/usr/bin/env python3
"""S02 tail-only hard-report baseline feasibility check; never opens S04 arrays."""
from __future__ import annotations
import hashlib,itertools,json,resource,sys,time
from pathlib import Path
import numpy as np
import yaml
import audit_dipco_acoustic_proxy as sources
import check_dipco_int8_head as integer
import evaluate_dipco_convex_check as old
from autorole.models.convex_activity import predict_proba
from autorole.models.report_filter import fit_report_model,replay_report_decoder
from autorole.data.timeline_wire import decode_packets
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=sources.ROOT;CONFIG=ROOT/'configs/tasks/dipco_report_filter_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_report_filter_v1';NODES=('U01','U02','U03')
MODULES=tuple(dict.fromkeys((*integer.MODULES,'scripts/data/check_dipco_report_filter.py','scripts/data/audit_dipco_acoustic_proxy.py','scripts/data/evaluate_dipco_convex_check.py','src/autorole/models/convex_activity.py','src/autorole/models/report_filter.py','src/autorole/data/timeline_wire.py')))
def require(x,m):
 if not x:raise ValueError(m)
def quality(y,p):
 c=np.zeros((3,3),np.int64);np.add.at(c,(y,p),1);d=c.sum(0)+c.sum(1);f=np.divide(2*np.diag(c),d,out=np.zeros(3),where=d!=0);return {'macroF1':float(f.mean()),'accuracy':float(np.trace(c)/len(y)),'confusion':c.tolist()}
def schedule(name,t):
 if name=='cyclic':return tuple(sorted((t*2+i)%3 for i in range(2)))
 return tuple(map(int,name.removeprefix('static')))
def validate_old_fit(report):
 require(report['complete'] and report['all_optimization_certified'] and report['training_unique_ticks']==180,'old prefix-only fit')
 require({r['profile'] for r in report['models']}=={'band_linear','cheap_rbf'},'old head roster')
def calibrate_prefix(labels,reports):
 labels=np.asarray(labels);reports=np.asarray(reports);require(labels.shape==(360,) and reports.shape==(360,3),'full360 calibration input')
 return fit_report_model(labels[:180],reports[:180])
def wire_packets(hard):
 import struct
 hard=np.asarray(hard);require(hard.shape==(360,3) and hard.dtype.kind in 'iu' and np.all((hard>=0)&(hard<=2)),'hard labels')
 out=np.empty((360,3,4),np.uint8)
 for tick in range(360):
  for node in range(3):out[tick,node]=np.frombuffer(struct.pack('<BH',node,tick)+bytes([int(hard[tick,node])]),dtype=np.uint8)
 return out
def baseline_gate(summaries):return set(summaries)=={'band_linear','cheap_rbf'} and all(s['mean_latest_NLL_nats']-s['mean_filter_NLL_nats']>=.01 and s['mean_filter_macroF1']>=s['mean_latest_macroF1']-1e-12 for s in summaries.values())
def cost_accounting(trace,model,basis,mask):
 c=trace['costs'];n=c['selected'];r=len(model['mean']);d=model['theta'].shape[0]-1;band=basis=='linear';frontend=39525 if band else 79998;fft=1120000*n if band else 0;special=(35 if band else 195)*n;job=frontend+5*r+(0 if band else 6*d)+2*(3*d)+3+10+2;valid=(trace['latest_source_tick']>=0).sum(1);receiver=8*c['updates']+18*c['transition_propagations']+int(np.sum(3*valid+2));
 previous=np.zeros(3,bool);changes=epochs=0
 for row in mask:
  changed=int(np.count_nonzero(row!=previous));changes+=changed;epochs+=bool(changed);previous=row
 return {**c,'logical_waveform_samples_processed':16000*n,'approximate_FFT_scalar_operations':fft,'frontend_nonFFT_scalar_proxy':frontend*n,'logical_head_MACs':3*d*n,'float_head_MACs':3*d*n,'head_bias_adds':3*n,'full_report_TX_bytes':4*n,'full_report_RX_bytes':4*n,'full_report_TX_RX_bytes':8*n,'sender_scalar_proxy':n*job+fft,'receiver_scalar_proxy':receiver,'abstract_scalar_work_proxy':n*job+fft+receiver,'special_function_calls':special,'membership_state_changes':changes,'mask_change_epochs':epochs,'control_TX_RX_bytes':0,'current_cache_bytes':78,'shared_model_bytes':168,'modeled_array_payload_bytes':246,'cache_scope':'persistent array payload excluding scratch, traces, neural model, and physical RAM'}
def load():
 head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw);require(cfg['schema']=='autorole.dipco.report-filter.v1' and cfg['status']=='frozen_internal_S02_noisy_report_baseline_feasibility' and cfg['design']['families']==['band_linear','cheap_rbf'] and cfg['design']['quota']==2 and cfg['design']['schedules']==['static01','static02','static12','cyclic'] and cfg['design']['total_runs']==128 and cfg['decoder']['modes']==['latest','filter'] and cfg['analysis']['minimum_nll_gain_nats']==.01 and cfg['analysis']['maximum_mean_macroF1_loss']==0.0,'frozen config')
 reports,bindings=sources.authenticate_reports(cfg['source']['reports']);validate_old_fit(reports['old_fit'])
 prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}
 return cfg,reports,bindings,prov
def main():
 cfg,reports,bindings,prov=load();out=sources.headers.metadata.output_guard(BASE/'check');out.mkdir(parents=True,exist_ok=False);start=time.monotonic();report={'schema':'autorole.dipco.report-filter-result.v1','complete':False,'provenance':prov,'input_bindings':bindings,'S04_scores_computed':False,'new_GETs':0,'neural_heads_refit':False,'report_calibration_models_fitted':True,'old599_joint_gate_passed':False,'parent603_gate_remains_false':True,'parent604_is_diagnostic_not_a_gate':True}
 try:
  sources.headers.metadata.archive.establish_resources();report['resources']=sources.headers.metadata.archive.resource_gate()
  local=ROOT/'outputs/p1r_activity/dipco_local_timeline_v1';
  with np.load(local/'prepare/own_targets_private.npz',allow_pickle=False) as z:y=z['S02_targets'].copy()
  require(y.shape==(360,3) and np.array_equal(y,np.broadcast_to(y[:,:1],y.shape)),'shared S02 labels');y=y[:,0]
  prefix=ROOT/'outputs/p1r_activity/dipco_signal_prefix_v1';tail=ROOT/'outputs/p1r_activity/dipco_fit_extension_v1'
  with np.load(prefix/'audit/diagnostic.npz',allow_pickle=False) as z:band0=z['features'].copy()
  with np.load(tail/'audit/diagnostic.npz',allow_pickle=False) as z:band1=z['features'].copy()
  cheap0=integer.cheap([prefix/n/'pcm.bin' for n in NODES]);cheap1=integer.cheap([tail/n/'pcm.bin' for n in NODES])
  arrays={};rows=[];summaries={}
  for family,basis,features in (('band_linear','linear',(band0,band1)),('cheap_rbf','rbf',(cheap0,cheap1))):
   artifact=next(r['artifact']['path'] for r in reports['old_fit']['models'] if r['profile']==family);model=old._frozen_model(artifact,basis)
   pre=predict_proba(model,features[0].reshape(540,-1)).astype(np.float32).reshape(180,3,3)
   with np.load(artifact,allow_pickle=False) as z:require(np.array_equal(pre,z['FIT_wire_posteriors']),'prefix posterior identity')
   tailp=predict_proba(model,features[1].reshape(540,-1)).astype(np.float32).reshape(180,3,3);hard=np.concatenate((pre,tailp)).argmax(2).astype(np.uint8);packets=wire_packets(hard);decoded=decode_packets(packets,'hard_class',1).argmax(2).astype(np.uint8);cal=calibrate_prefix(y,decoded);arrays[family+'__hardclass']=decoded;arrays[family+'__packets']=packets;arrays[family+'__posteriors']=np.concatenate((pre,tailp));arrays[family+'__T']=cal['T'];arrays[family+'__C']=cal['C'];arrays[family+'__prior']=cal['prior'];arrays[family+'__prior_counts']=cal['prior_counts'];arrays[family+'__transition_counts']=cal['transition_counts'];arrays[family+'__emission_counts']=cal['emission_counts']
   familyrows=[]
   for name in ('static01','static02','static12','cyclic'):
    mask=np.array([[node in schedule(name,t) for node in range(3)] for t in range(180)],bool)
    arrays[family+'__mask__'+name]=mask
    for delay in itertools.product((0,1),repeat=3):
     for mode in ('latest','filter'):
      trace=replay_report_decoder(decoded[180:],mask,delay,cal,mode);q=quality(y[180:],trace['predictions']);probs=trace['probabilities'];require(np.isfinite(probs).all() and np.all(probs>0) and np.allclose(probs.sum(1),1,atol=1e-12,rtol=0),'strict decoder probabilities');nll=float(-np.mean(np.log(probs[np.arange(180),y[180:]])))
      ident=f'{family}_{name}_d{"".join(map(str,delay))}_{mode}';row={'id':ident,'family':family,'schedule':name,'delay':list(delay),'mode':mode,'quality':q,'class2_recall':q['confusion'][2][2]/sum(q['confusion'][2]),'NLL_nats':nll,'costs':cost_accounting(trace,model,basis,mask)}
      rows.append(row);familyrows.append(row)
      for field in ('predictions','probabilities','latest_source_tick','per_node_beliefs','assimilations'):arrays[ident+'__'+field]=trace[field]
   latest=[r for r in familyrows if r['mode']=='latest'];filt=[r for r in familyrows if r['mode']=='filter'];summaries[family]={'mean_latest_NLL_nats':float(np.mean([r['NLL_nats'] for r in latest])),'mean_filter_NLL_nats':float(np.mean([r['NLL_nats'] for r in filt])),'mean_latest_macroF1':float(np.mean([r['quality']['macroF1'] for r in latest])),'mean_filter_macroF1':float(np.mean([r['quality']['macroF1'] for r in filt]))}
  require(len(rows)==128,'all fixed runs retained');np.savez_compressed(out/'report_filter_private.npz',**arrays);gate=baseline_gate(summaries);report.update(complete=True,rows=rows,summaries=summaries,baseline_feasibility_gate=gate,interpretation='Prefix-calibrated S02 tail baseline feasibility only; no actor admission, selector, role, or 603 rescue claim.')
 except Exception as e:report['terminal_error']=f'{type(e).__name__}: {e}'
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='report_filter_private') for p in sorted(out.iterdir()) if p.is_file()]);body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();require(len(body)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'cap');sources.headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({'complete':report['complete'],'terminal_error':report.get('terminal_error')}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
