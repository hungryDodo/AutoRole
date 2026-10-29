#!/usr/bin/env python3
"""Independent literal replay of the frozen Widar perception heads."""
from __future__ import annotations
import argparse,hashlib,json,math,resource,sys,time
from pathlib import Path
import numpy as np
import yaml
import audit_sensorscope_metadata as resources
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=Path(__file__).resolve().parents[2];DEFAULT=ROOT/'outputs/p1r_activity/widar_perception_pilot_v1';CONFIG=ROOT/'configs/tasks/widar_perception_pilot_v1.yaml'
MODULES=('scripts/data/replay_widar_perception.py','scripts/data/fit_widar_perception.py','src/autorole/models/widar_perception.py','src/autorole/models/int8_linear.py','src/autorole/models/convex_activity.py','src/autorole/utils/provenance.py')
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {str(k):plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def close(a,b,label='value'):
 if isinstance(a,dict):req(isinstance(b,dict) and set(a)==set(b),label+' keys');[close(v,b[k],label+'.'+str(k)) for k,v in a.items()]
 elif isinstance(a,(list,tuple)):req(isinstance(b,(list,tuple)) and len(a)==len(b),label+' length');[close(x,y,label+'[]') for x,y in zip(a,b)]
 elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)):req(abs(float(a)-float(b))<=1e-12+1e-12*abs(float(b)),label+' float')
 else:req(a==b,label+' exact')
def bind(path,b,purpose):b.append(file_evidence(path,purpose=purpose))
def load_json(path,b,purpose):bind(path,b,purpose);return json.loads(Path(path).read_text())
def load_npz(path,b,purpose):
 bind(path,b,purpose)
 with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def verify_records(records):
 for item in records:verify_file_evidence(item)
def softmax(logits):
 z=logits-logits.max(1,keepdims=True);q=np.exp(z);return q/q.sum(1,keepdims=True)
def history(cheap,heavy):
 req(cheap.ndim==2 and cheap.shape[1]==13 and cheap.dtype==np.int32 and len(cheap)>=4,'cheap arrays')
 if heavy is not None:req(heavy.ndim==2 and heavy.shape==(len(cheap),16) and heavy.dtype==np.int8,'heavy arrays')
 step=cheap.astype(np.float64) if heavy is None else np.concatenate((cheap,heavy),axis=1).astype(np.float64)
 return np.asarray([step[i-3:i+1].reshape(-1) for i in range(3,len(step))],np.float64)
def metadata(ends):
 ends=np.asarray(ends);req(ends.ndim==1 and np.array_equal(ends,np.arange(1,len(ends)+1)*100000),'local window ends')
 return ends[3:].astype(np.int64,copy=True)
def score(y,p,trials):
 req(y.shape==(len(p),)==trials.shape and p.shape[1]==6,'score shapes');cm=np.zeros((6,6));values=[];units={}
 for trial in sorted(set(trials.tolist())):
  ix=trials==trial;req(len(np.unique(y[ix]))==1,'trial labels');prob=p[ix];label=y[ix];values.append(float(-np.log(np.maximum(prob[np.arange(len(label)),label],1e-12)).mean()))
  weight=1/len(label);np.add.at(cm,(label,prob.argmax(1)),weight);units[str(trial)]={'NLL_nats':values[-1],'rows':int(ix.sum()),'label':int(label[0])}
 den=cm.sum(0)+cm.sum(1);f1=np.divide(2*np.diag(cm),den,out=np.zeros(6),where=den>0)
 return {'trial_NLL_nats':float(np.mean(values)),'macroF1':float(f1.mean()),'confusion':cm.tolist(),'node_trials':len(values),'per_node_trial':units}
def objective(theta,phi,y,weights,ridge):
 design=np.column_stack((phi,np.ones(len(phi))));logits=design@theta;z=logits-logits.max(1,keepdims=True);lp=z-np.log(np.exp(z).sum(1,keepdims=True));loss=float(-np.mean(weights[y]*lp[np.arange(len(y)),y])+.5*ridge*np.sum(theta*theta));res=np.exp(lp);res[np.arange(len(y)),y]-=1;res*=weights[y,None]/len(y);grad=design.T@res+ridge*theta
 return loss,grad
def quant(theta,phi):
 W=theta[:-1];maximum=float(np.abs(W).max());ws=maximum/127 if maximum else 1/127;ins=1/127;qx=np.rint(np.clip(phi,-1,1)/ins).astype(np.int8);qW=np.clip(np.rint(W/ws),-127,127).astype(np.int8);bias=np.rint(theta[-1]/(ins*ws)).astype(np.int32);bound=np.abs(bias.astype(np.int64))+127*np.abs(qW.astype(np.int64)).sum(0);req(np.all(bound<=np.iinfo(np.int32).max),'int32 bound');acc=qx.astype(np.int64)@qW.astype(np.int64)+bias.astype(np.int64);req(np.all((acc>=np.iinfo(np.int32).min)&(acc<=np.iinfo(np.int32).max)),'acc bound')
 return qx,qW,bias,ins,ws,acc.astype(np.int32)
def authenticate_manifest(manifest,cfg,b):
 req(manifest.get('complete') is True and len(manifest.get('members',()))==48 and manifest['config']['sha256']==sha(CONFIG),'manifest/config')
 verify_records((*manifest.get('input_bindings',()),*manifest.get('artifacts',())))
 members=manifest['members'];want={(g,d,r) for g in range(1,7) for d in range(1,5) for r in (1,2)};req({(m['gesture'],m['repetition'],m['receiver']) for m in members}==want,'fixed cohort')
 for m in members:
  req(m['trial_id']==f"g{m['gesture']:02d}_d{m['repetition']:02d}" and m['split']==('FIT' if m['repetition'] in (1,2) else 'DEV') and m['complete'] and m['full_DEFLATE_EOF_size_CRC'] and m['windows']>=4,'member identity')
  item=m['arrays'];actual=file_evidence(item['path'],purpose='authenticated frontend arrays before numeric read');req(actual['size_bytes']==item['size_bytes'] and actual['sha256']==item['sha256'],'member array hash');b.append(actual)
 return members
def replay_profile(base,cfg,b,profile,members):
 out=base/'fit'/profile;result=load_json(out/'result.json',b,'completed fit result');req(result.get('complete') is True and result['profile']==profile,'fit identity');verify_records((*result.get('input_bindings',()),*result.get('artifacts',())))
 fmodel=load_npz(out/'float_model.npz',b,'saved float head');qmodel=load_npz(out/'quantized_model.npz',b,'saved quantized head');arrays=load_npz(out/'arrays.npz',b,'saved assessment arrays');opt=load_json(out/'optimization.json',b,'saved optimizer diagnostics');bind(out/'cacc.bin',b,'host C accumulator bytes')
 X=[];labels=[];splits=[];trials=[];receivers=[];ends=[]
 for m in members:
  z=load_npz(m['arrays']['path'],b,'authenticated source frontend arrays');cheap,heavy=z['cheap_i32'],z['heavy_i8'];row=history(cheap,heavy if profile=='full' else None);end=metadata(z['window_ends_us']);req(row.shape==(m['windows']-3,cfg['models']['profiles'][profile]['dimension']) and np.array_equal(end,z['window_ends_us'][3:]),'literal four-window history')
  X.append(row);labels.extend([m['gesture']-1]*len(row));splits.extend([m['split']]*len(row));trials.extend([m['trial_id']+'_r'+str(m['receiver'])]*len(row));receivers.extend([m['receiver']]*len(row));ends.extend(end.tolist())
 X=np.vstack(X);y=np.asarray(labels,np.int64);splits=np.asarray(splits);trials=np.asarray(trials);receivers=np.asarray(receivers,np.int8);ends=np.asarray(ends,np.int64);dim=X.shape[1];req(dim==cfg['models']['profiles'][profile]['dimension'],'dimension')
 for key,value in {'rawX':X,'labels':y,'splits':splits,'trials':trials,'receivers':receivers,'window_ends_us':ends}.items():req(np.array_equal(arrays[key],value),'saved frontend arrays')
 theta,mean,std,weights=(fmodel[k].astype(np.float64) for k in ('theta','mean','std','class_weights'));fit=splits=='FIT';counts=np.bincount(y[fit],minlength=6);req(theta.shape==(dim+1,6) and np.array_equal(mean,X[fit].mean(0)) and np.array_equal(std,np.maximum(X[fit].std(0),1e-6)) and np.array_equal(weights,len(y[fit])/(6*counts)),'FIT-only scalar/class weights')
 phi=np.clip((X-mean)/std,-6,6)/6;pfloat=softmax(np.column_stack((phi,np.ones(len(phi))) )@theta);qx,W,bias,ins,ws,acc=quant(theta,phi);pint8=softmax(acc.astype(np.float64)*ins*ws)
 req(np.array_equal(qx,arrays['qx']) and np.array_equal(W,qmodel['W']) and np.array_equal(bias,qmodel['bias']) and np.array_equal(acc,arrays['acc']),'literal int8 tensors');close(float(qmodel['input_scale']),ins,'input scale');close(float(qmodel['weight_scale']),ws,'weight scale')
 req(np.allclose(pfloat,arrays['pfloat'],rtol=1e-12,atol=1e-12) and np.allclose(pint8,arrays['pint8'],rtol=1e-12,atol=1e-12),'probabilities')
 cacc=np.frombuffer((out/'cacc.bin').read_bytes(),dtype='<i4').reshape(acc.shape);req(np.array_equal(cacc,acc),'C accumulators')
 loss,grad=objective(theta,phi[fit],y[fit],weights,cfg['models']['ridge']);gap=float(np.sum(grad*grad)/(2*cfg['models']['ridge']));close(loss,opt['final_objective'],'objective');close(float(np.linalg.norm(grad)),opt['gradient_norm'],'gradient');close(gap,result['gap_upper_bound'],'gap')
 metrics={}
 for split in ('FIT','DEV'):
  ix=splits==split;metrics[split]={kind:score(y[ix],p[ix],trials[ix]) for kind,p in (('float',pfloat),('int8',pint8),('uniform',np.full_like(pfloat,1/6)))};metrics[split]['per_receiver']={str(r):{kind:score(y[ix&(receivers==r)],p[ix&(receivers==r)],trials[ix&(receivers==r)]) for kind,p in (('float',pfloat),('int8',pint8))} for r in (1,2)}
 close(metrics,result['metrics'],'all trial metrics')
 costs=dict(history_windows=4,history_payload_bytes=4*(13*4+(16 if profile=='full' else 0)),initial_warmup_windows_charged=3,readout_rows=int(len(X)),normalizer_dimensions=dim,scaler_reference_subtracts=dim,scaler_reference_divisions=dim,scaler_reference_clips=dim,head_reference_macs_per_readout=dim*6,bias_adds_per_readout=6,quantization_RNE_per_readout=dim,head_parameter_bytes=W.nbytes+bias.nbytes,scalar_scale_parameter_bytes=16,scaler_float64_parameter_bytes=mean.nbytes+std.nbytes,model_parameter_bytes_float64=(theta.size+mean.size+std.size)*8,C_executable_bytes=(out/'int8_head').stat().st_size,total_head_reference_macs=int(len(X)*dim*6),acquisition_and_radio_energy_userspace_latency_UNKNOWN=True,full_frontend_jobs_charged=sum(m['windows'] for m in members) if profile=='full' else 0,offline_audit_CSI_decodes_not_free_deployed_cheap_inputs=True)
 close(costs,result['costs'],'costs');guard=cfg['evaluation']['int8_guard_each_profile'];nll=metrics['DEV']['int8']['trial_NLL_nats']-metrics['DEV']['float']['trial_NLL_nats'];f1=metrics['DEV']['float']['macroF1']-metrics['DEV']['int8']['macroF1'];own_guard={'NLL_increase_nats':nll,'macroF1_loss':f1,'passed':bool(nll<=guard['maximum_NLL_increase_vs_float_nats'] and f1<=guard['maximum_macroF1_loss_vs_float'])};close(own_guard,result['int8_guard'],'int8 guard')
 return {'profile':profile,'all_frontend_history_scaler_head_int8_C_metrics_costs_exact':True,'metrics':metrics,'costs':costs,'gap_upper_bound':gap,'int8_guard':own_guard}
def main():
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--base',type=Path,default=DEFAULT);a=ap.parse_args();resources.establish_resources();base=a.base.resolve();out=base/'replay';req(not out.exists(),'append-only replay');out.mkdir(parents=True);head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw);req(cfg['schema']=='autorole.widar-perception-pilot.v1' and cfg['models']['profiles']['cheap']['dimension']==52 and cfg['models']['profiles']['full']['dimension']==116,'frozen Widar schema');b=[file_evidence(ROOT/m,purpose='committed independent Widar verifier') for m in MODULES]+[file_evidence(CONFIG,purpose='frozen Widar config')];r={'schema':'autorole.widar-perception-independent-replay.v1','stage':'replay','complete':False,'resources':resources.resource_gate(),'provenance':{'commit':head,'git_status':dirty.splitlines(),'argv':sys.argv,'config_sha256':sha(CONFIG),'module_sha256':{m:hashlib.sha256(committed_bytes(ROOT/m,ROOT,head)).hexdigest() for m in MODULES}},'input_bindings':b};started=time.monotonic()
 try:
  manifest=load_json(base/'prepare/result.json',b,'prepare manifest');members=authenticate_manifest(manifest,cfg,b);reports=[replay_profile(base,cfg,b,p,members) for p in ('cheap','full')];r.update(profiles=reports,all_required_proofs_complete=True,both_int8_guards_pass=all(x['int8_guard']['passed'] for x in reports),complete=True)
 except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
 r.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[])
 if r['elapsed_seconds']>25:r.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(r)))<=8<<20,'output cap');write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('complete','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
