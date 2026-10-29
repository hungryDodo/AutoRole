#!/usr/bin/env python3
"""Independent per-case verifier for the frozen METR sensing-budget factorial."""
from __future__ import annotations
import argparse, hashlib, json, os, struct, subprocess, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'src'))
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import yaml
import audit_sensorscope_metadata as caps
from autorole.data.pems_hdf import inspect_metadata
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

CFG='configs/tasks/metr_sensing_budget_v1.yaml'; OLD='configs/tasks/metr_paid_peer_opportunity_v1.yaml'; N=207
DIMS={'simple':27,'stateful':84,'age':87,'peer':87}; OWN=('scripts/data/replay_metr_sensing_budget.py','src/autorole/data/pems_hdf.py','src/autorole/utils/provenance.py','src/autorole/utils/q7.py','scripts/data/audit_sensorscope_metadata.py',CFG,OLD)
OPERATIONS='configs/tasks/metr_sensing_budget_replay_v1.yaml'
WIRE=np.dtype([('sender','<u2'),('receiver','<u2'),('tick','<u4'),('sequence','<u2'),('q','u1'),('valid','u1')])
def sha(x):return hashlib.sha256(x).hexdigest()
def hist(c,p):return subprocess.check_output(['git','show',f'{c}:{p}'],cwd=ROOT)
def rnd(x):x=np.asarray(x,float);return np.copysign(np.floor(abs(x)+.5),x)
def anch(a,b):return np.arange(a+11,b-3,dtype=np.int64)
def quant(x):f=np.isfinite(x);v=f&(x!=0);return np.where(v,np.clip(rnd(np.where(f,x,0)),0,127),0).astype(np.int8),v
def md(a,b):
 if isinstance(a,dict) and isinstance(b,dict):return float('inf') if set(a)!=set(b) else max((md(a[k],b[k]) for k in a),default=0.)
 if isinstance(a,list) and isinstance(b,list):return float('inf') if len(a)!=len(b) else max((md(x,y) for x,y in zip(a,b,strict=True)),default=0.)
 if a is None or b is None:return 0. if a is b else float('inf')
 if isinstance(a,(int,float)) and not isinstance(a,bool) and isinstance(b,(int,float)) and not isinstance(b,bool):return abs(float(a)-float(b))
 return 0. if a==b else float('inf')
def ad(a,b):return float(np.max(abs(np.asarray(a,float)-np.asarray(b,float)))) if np.size(a) else 0.
def groups(ids,seed):
 keys=[(sha(f'autorole627:{seed}:{str(x)}'.encode('ascii')),i) for i,x in enumerate(ids)]; out=np.ones(len(ids),np.int8);out[[i for _,i in sorted(keys)[:(len(ids)+1)//2]]]=0;return out
def active(T,start,g,full):return np.ones((T,N),bool) if full else ((start+np.arange(T)[:,None])//24+g[None])%2==0
def observe(q,v,a):return np.where(a,q,0).astype(np.int8),a&v
def state(q,v,start):
 em=np.empty((len(q),N,2),np.int8);s=np.full((N,2),59,np.int16);lq=np.zeros((len(q),N),np.int8);lv=np.zeros((len(q),N),np.int8);lt=np.full((len(q),N),-1,np.int64);cq=np.zeros(N,np.int8);ct=np.full(N,-1,np.int64)
 for t in range(len(q)):
  ok=v[t]; z=q[t].astype(np.int16);s[ok,0]=(7*s[ok,0]+z[ok]+4)//8;s[ok,1]=(31*s[ok,1]+z[ok]+16)//32;em[t]=s;cq[ok]=q[t,ok];ct[ok]=start+t;lq[t]=cq;lv[t]=np.where(ct>=0,127,0);lt[t]=ct
 return em,lq,lv,lt
def packets(q,v,a,peers,start):
 rows,recv=np.nonzero(a[:,peers]);sender=peers[recv];r=np.empty(len(rows),WIRE)
 r['sender']=sender;r['receiver']=recv;r['tick']=start+rows;r['sequence']=(start+rows)%65536;r['q']=q[rows,sender];r['valid']=v[rows,sender]
 return r
def audit(r,stop):
 digest=hashlib.sha256()
 for off in range(0,len(r),65536):digest.update(r[off:off+65536].tobytes())
 d=int(np.count_nonzero(r['tick'].astype(np.int64)+1<stop));names=WIRE.names
 def record(x):return dict(zip(names,struct.unpack('<HHIHBB',x.tobytes())))
 return {'packet_bytes':12,'packet_count':len(r),'tx_bytes':12*len(r),'delivered_packets':d,'rx_bytes':12*d,'sha256':digest.hexdigest(),'first_packet':None if not len(r) else record(r[0]),'last_packet':None if not len(r) else record(r[-1]),'first_packet_hex':None if not len(r) else r[0].tobytes().hex(),'last_packet_hex':None if not len(r) else r[-1].tobytes().hex()}
def cache(q,v,a,peers,start):
 # Derive the latest ACTIVE acquisition strictly before each decision tick,
 # independently of the production transcript parser/cache propagation.
 latest=np.where(a,np.arange(len(q),dtype=np.int32)[:,None],-1);np.maximum.accumulate(latest,axis=0,out=latest)
 before=np.vstack((np.full((1,N),-1,np.int32),latest[:-1]));sent=before[:,peers];known=sent>=0;safe=np.maximum(sent,0)
 return np.where(known,q[safe,peers[None,:]],0).astype(np.int8),np.where(known&v[safe,peers[None,:]],127,0).astype(np.int8),np.where(known,start+sent,-1).astype(np.int64)
def feats(q,v,rows,start,arm,em,lq,lv,lt,remote=None):
 off=np.arange(12);own=q[rows[:,None]-off].transpose(0,2,1);mask=np.where(v[rows[:,None]-off],127,0).astype(np.int8).transpose(0,2,1);g=start+rows;age=np.where(lt[rows]<0,127,np.minimum(g[:,None]-lt[rows],127)).astype(np.int8);last=np.stack((lq[rows],lv[rows],age),2)
 if arm=='simple':return np.concatenate((own,mask,last),2)
 clock=np.zeros((len(rows),55),np.int8);clock[np.arange(len(rows)),(g%288)//6]=127;clock[np.arange(len(rows)),48+(g//288)%7]=127;base=np.concatenate((own,mask,np.broadcast_to(clock[:,None],(len(rows),N,55)),em[rows],last),2)
 if arm in ('age','peer'):
  rq,rv,rt=remote;ra=np.where(rt[rows]<0,127,np.minimum(g[:,None]-rt[rows],127)).astype(np.int8);extra=np.stack((np.zeros_like(ra),np.zeros_like(ra),ra),2) if arm=='age' else np.stack((rq[rows],rv[rows],ra),2);base=np.concatenate((base,extra),2)
 return base
def metric(p,t,e,rows):
 out={}
 def s(err,sel):
  z=err[e&sel];return {'eligible_cells':int(z.size),'mae_rawunits':None if not len(z) else float(np.mean(abs(z))),'rmse_rawunits':None if not len(z) else float(np.sqrt(np.mean(z*z)))}
 for n,x in p.items():
  er=np.asarray(x,float)-t;out[n]={'pooled':s(er,np.ones((len(rows),1),bool)),'weeks':[s(er,((rows<10080)if w==0 else(rows>=10080))[:,None])for w in range(2)],'days':[{'index_day':d,**s(er,(rows//288==d)[:,None])}for d in range(28,42)],'nodes':[{'node_column':i,**s(er,(np.arange(N)==i)[None])}for i in range(N)]}
 return out
def cohorts(p,data,a):
 rows=anch(0,4032);o={}
 for lab,c in (('active_anchor',a[rows]),('inactive_anchor',~a[rows])):
  o[lab]={}
  for name,x in p.items():
   error=np.asarray(x,float)-data['target'];parts=[]
   for select in [np.ones((len(rows),1),bool),(data['target_rows']<10080)[:,None],(data['target_rows']>=10080)[:,None]]:
    z=error[data['eligible']&c&select];parts.append({'eligible_cells':int(z.size),'mae_rawunits':None if not z.size else float(np.mean(abs(z))),'rmse_rawunits':None if not z.size else float(np.sqrt(np.mean(z*z)))})
   o[lab][name]={'pooled':parts[0],'weeks':parts[1:]}
 return o
def qm(theta):
 for s in range(14,-1,-1):
  w=rnd(theta[1:]*(1<<s));b=rnd(np.asarray(127*theta[0]*(1<<s))).item()
  if np.all(abs(w)<=127) and np.iinfo(np.int32).min<=b<=np.iinfo(np.int32).max and abs(int(b))+int(np.sum(abs(w.astype(np.int64))*127))<=np.iinfo(np.int32).max:return w.astype(np.int8),np.int32(b),s
 raise ValueError('model')
def ip(x,w,b,s):a=x.astype(np.int64)@w.astype(np.int64)+int(b);return np.clip(np.sign(a)*((abs(a)+(1<<s)//2)//(1<<s)),0,127).astype(np.int8)
def costs(data,a,ov,arm):
 learned=arm in DIMS;paid=arm in ('age','peer','direct');stateful=arm in ('stateful','age','peer');degree=np.bincount(data['peers'],minlength=N);D=DIMS.get(arm,0);sent=int(a[:,data['peers']].sum()) if paid else 0;delivered=int(a[:-1,data['peers']].sum()) if paid else 0;switch=int(np.count_nonzero(a[1:]!=a[:-1])+a[0].sum()+a[-1].sum())
 return {'DEV_sensing_attempts':int(a.sum()),'DEV_frontend_checks':int(a.sum()),'DEV_switch_commands':switch,'DEV_inference_calls':831726,'DEV_prediction_MAC':831726*D,'DEV_history_value_mask_writes':1669248 if learned else 0,'DEV_lastvalid_updates':int(ov.sum()),'DEV_EMA_updates':int(ov.sum())*2 if stateful else 0,'DEV_clock_zero_writes':831726*55 if stateful else 0,'DEV_clock_onehot_set_writes':831726*2 if stateful else 0,'history_bytes_each_node':24 if learned else 0,'lastvalid_cache_bytes_each_node':6,'EMA_bytes_each_node':2 if stateful else 0,'rawtick_bytes_each_node':4,'group_bytes_each_node':1,'model_bytes_each_node':D+6 if learned else 1,'inference_working_fields_bytes_each_node':D+13 if learned else (11 if paid else 2),'receiver_cache_bytes_each_node':10 if paid else 0,'packet_working_fields_bytes_each_node':24 if paid else 0,'route_bytes_per_node':((4+2*degree)if paid else np.zeros(N,int)).tolist(),'inflight_bytes_per_node':((12*degree)if paid else np.zeros(N,int)).tolist(),'sent_packets':sent,'delivered_packets':delivered,'TX_bytes':sent*12,'RX_bytes':delivered*12,'RX_listen_tick_opportunities':834624 if paid else 0,'packet_serialize_calls':sent,'packet_parse_calls':delivered,'peer_cache_updates':delivered,'direct_fulltimestamp_comparisons':831726 if arm=='direct' else 0,'scope':'analytical per-node fields and operations, not host array work, full MCU peak RAM, measured energy/radio/latency'}
def evidence(p):
 r=json.loads((p/'result.json').read_text());
 if not r.get('complete'):raise ValueError('incomplete evidence')
 for x in r.get('input_bindings',[])+r.get('output_artifacts',[]):verify_file_evidence(x)
 return r
def plain(x):
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,list):return [plain(v) for v in x]
 return x.item() if isinstance(x,np.generic) else x
def check_provenance(r):
 pr=r['provenance']
 if sha(hist(pr['commit'],pr['config']))!=pr['config_sha256']:raise ValueError('historical config')
 for f,h in pr['module_sha256'].items():
  if sha(hist(pr['commit'],f))!=h:raise ValueError('historical module')
def main():
 p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--models',type=Path,required=True);p.add_argument('--case',required=True,choices=['full','half_1729','half_2718','half_3141']);p.add_argument('--group',choices=['all','base','paid'],default='all');p.add_argument('--output',type=Path,required=True);z=p.parse_args();caps.establish_resources();z.output.mkdir(parents=True,exist_ok=False)
 try:
  began=time.monotonic();gate=caps.resource_gate();head,dirty=repository_state(ROOT)
  own={x:sha(committed_bytes(ROOT/x,ROOT,head))for x in OWN};cfg=yaml.safe_load(committed_bytes(ROOT/CFG,ROOT,head));old=yaml.safe_load(committed_bytes(ROOT/OLD,ROOT,head));prep=evidence(z.prepared)
  operations_raw=committed_bytes(ROOT/OPERATIONS,ROOT,head);operations=yaml.safe_load(operations_raw);own[OPERATIONS]=sha(operations_raw)
  assert operations['case_groups']=={'base':['simple','stateful'],'paid':['age','peer']}
  replay_chunk=operations['statistics_chunk_anchors'];assert replay_chunk==144
  selected_arms=list(DIMS) if z.group=='all' else operations['case_groups'][z.group]
  assert cfg['schema']=='autorole.metr-sensing-budget.v1' and [cfg['partitions'][k] for k in ['FIT','DEV','RESERVED']]==[[0,8064],[8064,12096],[12096,34272]]
  assert prep['schema']=='autorole.metr-budget-prepared.v1' and prep['reserved_unopened']==[12096,34272]
  check_provenance(prep);parent=ROOT/cfg['parent']['prepared'];review=ROOT/cfg['parent']['result'];parent_report=evidence(parent)
  assert sha((parent/'result.json').read_bytes())==cfg['parent']['prepared_sha256'] and sha((parent/'data.npz').read_bytes())==cfg['parent']['prepared_data_sha256'] and sha(review.read_bytes())==cfg['parent']['sha256']
  with np.load(parent/'data.npz',allow_pickle=False)as h:data={k:h[k]for k in h.files}
  ids=json.loads((parent/'graph.json').read_text())['station_ids'];source=ROOT/old['source']['path']
  assert any(Path(x['path']).resolve()==source.resolve() and x['sha256']==old['source']['sha256'] for x in parent_report['input_bindings'])
  meta=inspect_metadata(source,ids);layout=meta['datasets']['block0_values']
  assert meta['rows']==34272 and meta['stations']==N and meta['expected_to_hdf_permutation']==list(range(N)) and layout['chunks'] is None and layout['dtype']=='<f8' and layout['filters']==[]
  import h5py
  assert h5py.__version__=='3.16.0'
  with h5py.File(source,'r')as h:off=h['df/block0_values'].id.get_offset()
  assert isinstance(off,int) and off>0
  write_exclusive_json(z.output/'exposure.json',{'authorized_rows':{'FIT':[0,8064],'DEV':[8064,12096]},'reserved_unopened':[12096,34272],'commit':head,'command':sys.argv,'read':'contiguous raw offset count12096x207 only'})
  with source.open('rb')as h:h.seek(off);raw=np.fromfile(h,dtype='<f8',count=12096*N)
  assert raw.size==12096*N;raw=raw.reshape(12096,N);fq,fv=quant(raw[:8064]);dq,dv=quant(raw[8064:]);rows=anch(0,4032)
  rawproof=all(np.array_equal(data[k],x)for k,x in {'fit_q':fq,'fit_valid':fv,'dev_q':dq,'dev_valid':dv,'target':raw[8064:][rows+3],'eligible':dv[rows+3],'target_rows':rows+8067}.items())
  group=np.zeros(N,np.int8)if z.case=='full' else groups(ids,int(z.case.split('_')[1]));caseprep=prep['cases'][z.case];auds={};observed={}
  with np.load(z.prepared/'rules_and_groups.npz',allow_pickle=False)as h:rules={k:h[k]for k in h.files}
  for label,q,v,start in (('fit',fq,fv,0),('dev',dq,dv,8064)):
   a=active(len(q),start,group,z.case=='full');oq,ov=observe(q,v,a);wire=packets(oq,ov,a,data['peers'],start);auds[label]=audit(wire,start+len(q));observed[label]=(oq,ov,a)
  proof={'raw_parent_exact':rawproof,'groups_exact':np.array_equal(group,rules['groups_'+z.case]),'prepared_group_exact':group.tolist()==caseprep['groups'],'wire_exact':auds==caseprep['wire_audits'],'activity_digest_exact':all(sha(observed[x][2].tobytes())==caseprep['digests'][x]['activity_sha256'] and sha(observed[x][0].tobytes())==caseprep['digests'][x]['observed_q_sha256'] and sha(observed[x][1].tobytes())==caseprep['digests'][x]['observed_valid_sha256'] for x in observed),'no_reserved_reads':True}
  em,lq,lv,lt=state(*observed['dev'][:2],8064);rq,rv,rt=cache(*observed['dev'],data['peers'],8064)
  hold=np.where(lv[rows]==127,lq[rows],59).astype(np.int8);direct=np.where((rv[rows]==127)&((lt[rows]<0)|(rt[rows]>lt[rows])),rq[rows],hold).astype(np.int8)
  rulepred={'hold':hold,'direct':direct};rulemetrics=metric(rulepred,data['target'],data['eligible'],data['target_rows']);rulecohorts=cohorts(rulepred,data,observed['dev'][2])
  rulecost={a:costs(data,observed['dev'][2],observed['dev'][1],a) for a in ['hold','direct']}
  proof.update(rules_exact=np.array_equal(hold,rules[z.case+'_hold'])and np.array_equal(direct,rules[z.case+'_direct']),rule_metrics_exact=md(rulemetrics,caseprep['rule_metrics'])<=1e-10,rule_cohorts_exact=md(rulecohorts,caseprep['rule_cohorts'])<=1e-10,rule_costs_exact=rulecost==caseprep['rule_costs'])
  bindings=[file_evidence(z.prepared/'result.json',purpose='prepared_masks_rules'),file_evidence(parent/'result.json',purpose='retained626_source_input')]
  report={'schema':'autorole.metr-budget-replay.v1','complete':False,'case':z.case,'group':z.group,'resources':gate,'replay_provenance':{'commit':head,'git_status':dirty.splitlines(),'committed_input_sha256':own},'proofs':proof,'arms':{},'wire_audits':auds,'rule_metrics':rulemetrics,'rule_cohorts':rulecohorts,'rule_costs':rulecost,'input_bindings':bindings}
  oq,ov,aa=observed['fit'];e,lqf,lvf,ltf=state(oq,ov,0);rqf,rvf,rtf=cache(oq,ov,aa,data['peers'],0);fitrows=anch(0,8064)
  for arm in selected_arms:
   D=DIMS[arm]
   folder=z.models/z.case/arm;result=evidence(folder);check_provenance(result);assert result['case']==z.case and result['arm']==arm
   bindings.append(file_evidence(folder/'result.json',purpose='primary_model'))
   with np.load(folder/'model.npz',allow_pickle=False)as h:m={k:h[k]for k in h.files}
   with np.load(folder/'predictions.npz',allow_pickle=False)as h:pred={k:h[k]for k in h.files}
   G=np.zeros((D+1,D+1));c=np.zeros(D+1);n=0
   for i in range(0,len(fitrows),replay_chunk):
    xrows=fitrows[i:i+replay_chunk];x=feats(oq,ov,xrows,0,arm,e,lqf,lvf,ltf,(rqf,rvf,rtf)if arm in ('age','peer')else None).reshape(-1,D);ok=fv[xrows+3].reshape(-1);X=np.column_stack((np.ones(ok.sum()),x[ok].astype(float)/127));y=fq[xrows+3].reshape(-1)[ok].astype(float)/127;G+=X.T@X;c+=X.T@y;n+=len(y)
   theta,_,rank,_=np.linalg.lstsq(G+np.diag([0.]+[n*.001]*D),c,rcond=None);w,b,s=qm(theta);integer=np.empty((len(rows),N),np.int8);floating=np.empty((len(rows),N),np.float32)
   for i in range(0,len(rows),replay_chunk):
    selected=rows[i:i+replay_chunk];x=feats(*observed['dev'][:2],selected,8064,arm,em,lq,lv,lt,(rq,rv,rt)if arm in ('age','peer')else None).reshape(-1,D);shape=(len(selected),N)
    integer[i:i+len(selected)]=ip(x,w,b,s).reshape(shape);floating[i:i+len(selected)]=np.clip(127*theta[0]+x@theta[1:],0,127).reshape(shape).astype(np.float32)
   retained={'integer':integer,'float':pred['floating']};scores=metric(retained,data['target'],data['eligible'],data['target_rows']);cohort=cohorts(retained,data,observed['dev'][2])
   ap={'rank_full':rank==D+1,'theta_max_abs_diff':ad(theta,m['theta']),'gram_max_abs_diff':ad(G,m['gram']),'cross_max_abs_diff':ad(c,m['cross']),'count_exact':n==int(m['count']),'weights_exact':np.array_equal(w,m['W']),'bias_exact':b==m['bias'],'shift_exact':s==int(m['shift']),'integer_exact':np.array_equal(integer,pred['integer']),'float_max_abs_diff':ad(floating,pred['floating']),'metrics_max_abs_diff':md(scores,result['metrics']),'cohorts_max_abs_diff':md(cohort,result['cohorts']),'cost_exact':costs(data,observed['dev'][2],observed['dev'][1],arm)==result['costs']}
   ap.update(statistics_within_tolerance=ap['theta_max_abs_diff']<=1e-9 and ap['gram_max_abs_diff']<=1e-7 and ap['cross_max_abs_diff']<=1e-7,float_within_tolerance=ap['float_max_abs_diff']<=1e-5,metrics_within_tolerance=ap['metrics_max_abs_diff']<=1e-10,cohorts_within_tolerance=ap['cohorts_max_abs_diff']<=1e-10)
   report['arms'][arm]={'proofs':plain(ap),'metrics':scores,'cohorts':cohort,'costs':result['costs'],'integer_minus_float_MAE_rawunits':scores['integer']['pooled']['mae_rawunits']-scores['float']['pooled']['mae_rawunits']}
   print(json.dumps({'case':z.case,'group':z.group,'arm_completed':arm}),flush=True)
  report=plain(report);report['complete']=all(v for v in report['proofs'].values()if isinstance(v,bool)) and all(v for a in report['arms'].values()for v in a['proofs'].values()if isinstance(v,bool));report['elapsed_seconds']=time.monotonic()-began;report['versions']={'numpy':np.__version__,'h5py':h5py.__version__,'python':sys.version};report['command']=sys.argv;report['output_artifacts']=[file_evidence(z.output/'exposure.json',purpose='authorized_raw_decode')]
  if len(json.dumps(report,allow_nan=False).encode())>8<<20:raise ValueError('budget')
  write_exclusive_json(z.output/'result.json',report);print(json.dumps({'complete':report['complete'],'case':z.case}))
  if not report['complete']:raise SystemExit(1)
 except Exception as error:write_exclusive_json(z.output/'failure.json',{'complete':False,'error':type(error).__name__+': '+str(error),'partial_artifacts_preserved':True,'command':sys.argv,'value_decode_attempted':(z.output/'exposure.json').exists()});raise
if __name__=='__main__':main()
