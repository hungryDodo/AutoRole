#!/usr/bin/env python3
"""Independent replay of frozen train-selected CASAS static-pair stages."""
from __future__ import annotations
import argparse, csv, gzip, hashlib, json, os, resource, time
from collections import Counter
from pathlib import Path
for _v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ.setdefault(_v,'1')
import numpy as np
import replay_casas_local_models as local
import replay_casas_local_observations as projection
import run_casas_static_pair as runner
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
ROOT,BASE,C,N,W=runner.ROOT,runner.BASE,11,31,30; SELF=Path(__file__).relative_to(ROOT).as_posix()
def req(x,m):
 if not x:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def plain(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [plain(v) for v in x]
 return x
def lp(z):z=z-z.max(1,keepdims=True);return z-np.log(np.exp(z).sum(1,keepdims=True))
def features(o,rows=None):return projection.receiver_features(o,np.arange(len(o['observed_on'])) if rows is None else rows)
def digest(o):return projection.feature_sha256(o)
def model(p):
 m=json.loads(Path(p).read_text());
 for k in ('theta','mean','std','class_weights'):m[k]=np.asarray(m[k],float)
 return m
def metric(y,p):
 q=p.argmax(1);cm=np.bincount(C*y.astype(int)+q,minlength=C*C).reshape(C,C);d=cm.sum(0)+cm.sum(1);f=np.divide(2*np.diag(cm),d,out=np.zeros(C),where=d>0)
 return {'macroF1':float(f.mean()),'NLL_nats_per_onset':float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-300)).mean()),'confusion':cm.tolist(),'onsets':len(y)}
def close(a,b):
 if isinstance(a,dict):return a.keys()==b.keys() and all(close(a[k],b[k]) for k in a)
 if isinstance(a,list):return len(a)==len(b) and all(close(x,y) for x,y in zip(a,b))
 return bool(np.isclose(a,b,rtol=2e-12,atol=2e-13)) if isinstance(a,float) else a==b
def selected(bindings):
 r=runner.prior('select',bindings);p=BASE/'select/selected_pair.json';v=json.loads(p.read_text());bindings.append(file_evidence(p,purpose='frozen selected pair'));req(v['selected_pair']==r['selected_pair'],'pair');return tuple(v['selected_pair'])
def select_math(cfg,bindings):
 on,off,off0=runner.previous.counts(cfg,'train',bindings);y,scored,e=runner.previous.common.labels(cfg,'train');bindings.append(e);ticks=np.flatnonzero(scored);h=local.history(on,off)
 def b(x):return np.where(x==0,0,np.where(x<=5,1,np.where(x<=29,2,3)))
 codes=(b(h[2][ticks])|(b(h[3][ticks])<<2)).astype(np.uint8); labels=y[scored]; pairs=np.asarray([(i,j) for i in range(N) for j in range(i+1,N)],np.int16)
 held=np.array([((ticks>=d*8640)&(ticks<(d+1)*8640)) for d in range(10)]);train=np.array([(~q)&((ticks<d*8640)|(ticks>=(d+1)*8640+29)) for d,q in enumerate(held)])
 nll=np.empty((len(pairs),len(ticks)));pooled=np.empty(len(pairs));stats=[]
 for pi,(a,bv) in enumerate(pairs):
  joint=(16*codes[:,a].astype(np.uint16)+codes[:,bv]).astype(np.uint8);total=0.
  for d in range(10):
   tab=Counter(zip(joint[train[d]].tolist(),labels[train[d]].tolist())); joint_count=Counter(joint[train[d]].tolist()); held_joint=joint[held[d]];held_y=labels[held[d]];num=np.asarray([tab[(int(z),int(q))]+1 for z,q in zip(held_joint,held_y)],float);den=np.asarray([joint_count[int(z)]+C for z in held_joint],float);v=-np.log(np.divide(num,den));nll[pi,held[d]]=v;total+=float(v.sum());classes=[sum(value for (z,q),value in tab.items() if q==klass) for klass in range(C)];stats.append((int(train[d].sum()),int(held[d].sum()),int((~train[d]&~held[d]).sum()),classes,np.bincount(held_y,minlength=C).tolist(),float(v.sum()),float(v.mean())))
  pooled[pi]=total/len(ticks)
 return codes,labels,ticks,pairs,nll,pooled,train,held,stats,int(np.argmin(pooled))
def stream_fields(trace,split,pair):
 T=86400 if split=='train' else 34560;offset=0 if split=='train' else 86400;wire=np.asarray(trace['wire'],np.uint8);ofs=np.asarray(trace['offsets']);coords=np.asarray(trace['coords']);req(coords.shape==(len(ofs)-1,2) and ofs[0]==0 and ofs[-1]==len(wire),'wire')
 ev={};sources=[];tx=np.zeros(T,np.uint32)
 for i,(t,n) in enumerate(coords):
  t,n=int(t),int(n);req(0<=t<T and n in pair and (t,n) not in ev,'coord');raw=projection.decode(bytes(wire[ofs[i]:ofs[i+1]]),'raw');g=offset+t;req(raw[0]==n and raw[2]+raw[3]>0 and max(offset,g-29)<=raw[1]<=g,'raw');ev[t,n]=raw;sources.append(raw[1]);tx[t]+=int(ofs[i+1]-ofs[i])
 known=np.zeros((T,N),bool);ron=np.zeros((T,N),np.uint16);rof=ron.copy();shape=(T,N);o={'observed_on':ron.copy(),'observed_off':rof.copy(),'current_known':np.zeros(shape,bool),'context_cache':np.full(shape,255,np.uint8),'context_source_age':np.full(shape,30,np.uint8),'history_age_on':np.full(shape,30,np.uint8),'history_age_off':np.full(shape,30,np.uint8),'history_rolling_on':np.zeros(shape,np.uint32),'history_rolling_off':np.zeros(shape,np.uint32),'history_known_fraction':np.zeros(shape,np.float32),'history_source_age':np.zeros(shape,np.uint8),'reportmask':np.zeros(shape,bool),'TXreports':np.zeros(shape,bool)}
 for t in range(T):
  lo=max(0,t-29)
  for n in pair:
   raw=ev.get((t,n))
   if raw is None:known[lo:t+1,n]=True
   else:
    s=raw[1]-offset;known[s,n]=True;ron[s,n],rof[s,n]=raw[2:];o['reportmask'][t,n]=o['TXreports'][t,n]=True
  k=known[lo:t+1];a,b=ron[lo:t+1],rof[lo:t+1];o['current_known'][t]=known[t];o['observed_on'][t]=ron[t]*known[t];o['observed_off'][t]=rof[t]*known[t];o['history_rolling_on'][t]=a.sum(0,dtype=np.uint32);o['history_rolling_off'][t]=b.sum(0,dtype=np.uint32);o['history_known_fraction'][t]=k.sum(0).astype(np.float32)/(t-lo+1)
  for key,v in (('on',a),('off',b)):
   hit=k&(v>0);o['history_age_'+key][t]=np.where(hit.any(0),np.argmax(hit[::-1],0),30)
 req(np.array_equal(np.asarray(sources,np.int64),trace['source_ticks']),'sources');return o,tx
def static_trace(split,bindings):
 r=runner.prior('stream_'+split,bindings);p=BASE/('stream_'+split)/'trace.npz';bindings.append(file_evidence(p,purpose='static trace'))
 with np.load(p,allow_pickle=False) as z:t={k:z[k].copy() for k in z.files}
 o,tx=stream_fields(t,split,selected(bindings))
 for k in runner.previous.FIELDS:
  req(k in t and o[k].dtype==t[k].dtype and np.array_equal(o[k],t[k]),'field '+k)
 for k in ('reportmask','TXreports'):
  if k in t:req(o[k].dtype==t[k].dtype and np.array_equal(o[k],t[k]),k)
 req(np.array_equal(tx,t['tx_bytes_per_tick']) and digest(o)==r['all_tick_feature_sha256'],'stream digest');return t,r
def c_audit(split,pair,report,bindings):
 d=BASE/('stream_'+split);records=d/'stdout.records.gz';generated=d/'generated.c';stdin=d/'stdin.u16le.gz';compiler=d/'compiler.json';layout=d/'layout.json'
 for p in (records,generated,stdin,compiler,layout):bindings.append(file_evidence(p,purpose='static C offline audit; never receiver inputs'))
 raw=gzip.decompress(records.read_bytes());jobs,expired,final,next_tick=runner.runtime.pending.parse(raw)
 T=86400 if split=='train' else 34560;offset=0 if split=='train' else 86400
 payload=gzip.decompress(stdin.read_bytes())
 req(len(payload)==T*N*2*2 and len(jobs)==2*T and next_tick==offset+T,'C record/input shape')
 source=np.frombuffer(payload,dtype='<u2').reshape(T,N,2)
 template=runner.runtime.TEMPLATE.read_bytes()
 req(hashlib.sha256(template).hexdigest()=='683aa3ed65a490f9b22c1e2de4bfb886b3bc485fa91f828d940b4932e9218321','frozen C source')
 start=template.index(b'{ uint8_t first = ');end=template.index(b'unsigned grant;',start)+len(b'unsigned grant;')
 replacement=('{ static const uint8_t STATIC_QUERY_NODES[2] = {%du,%du}; uint8_t first=STATIC_QUERY_NODES[0], second=STATIC_QUERY_NODES[1], selected[2]; unsigned grant;' % pair).encode()
 req(generated.read_bytes()==template[:start]+replacement+template[end:],'independent one-query-declaration patch')
 meta=json.loads(compiler.read_text());lay=json.loads(layout.read_text())
 req(meta['template_sha256']==hashlib.sha256(template).hexdigest() and meta['static_pair']==list(pair) and meta['stdin_sha256']==hashlib.sha256(payload).hexdigest() and meta['stdout_sha256']==hashlib.sha256(raw).hexdigest() and meta['compiler_returncode']==meta['runtime_returncode']==0,'compiler/input/output bindings')
 pending=sum(int.from_bytes(final[n*139+135:n*139+139],'little').bit_count() for n in range(N))
 costs=report['costs']
 expected={'all_ticks':T,'all_node_counter_updates':T*N,'all_node_H30_updates':T*N,'history_scalar_proxy':20*T*N,'fixed_query_grants':2*T,
  'pending_expiry_tests':T*N,'pending_slot_clears':T*N,'pending_slot_sets':int(np.count_nonzero((source[:,:,0]>0)|(source[:,:,1]>0))),
  'actual_slot_tests':sum(j[10] for j in jobs),'actual_content_checks':sum(j[11] for j in jobs),'preferred_selections':sum(j[12] for j in jobs),
  'reports':sum(bool(j[9]) for j in jobs),'expired_records':len(expired),'terminal_pending_records':pending,
  'private_persistent_payload_bytes_per_node':143,'immutable_pair_descriptor_bytes_per_node':2,'all31_immutable_pair_descriptor_bytes':62,
  'charged_payload_plus_descriptor_bytes_per_node':145,'charged_host_plus_descriptor_bytes_per_node':146,'local_NN_calls':0}
 tx=np.asarray([len(jobs[2*t][9])+len(jobs[2*t+1][9]) for t in range(T)],np.uint32)
 expected.update(TX_bytes=int(tx.sum()),RX_bytes=int(tx.sum()),B12_overflows=int((tx>12).sum()),max_bytes_per_tick=int(tx.max()))
 req(set(costs)==set(expected)|{'scope'} and all(costs[k]==v for k,v in expected.items()),'all independently counted stream costs')
 with np.load(d/'trace.npz',allow_pickle=False) as z:
  req(b''.join(j[9] for j in jobs)==bytes(z['wire']) and np.array_equal(tx,z['tx_bytes_per_tick']),'C wire versus receiver trace')
 req(lay==report['layout'] and lay['base_private_payload_bytes']==143 and lay['base_private_host_bytes']==144 and lay['immutable_pair_descriptor_bytes']==2 and lay['charged_payload_bytes']==145 and lay['charged_host_bytes']==146,'C costs/layout')
 return {'jobs':len(jobs),'all_stream_costs_exact':True,'terminal_pending_records':pending,'generated_source_sha256':sha(generated),'generated_source_single_patch_exact':True,'stdout_records_sha256':meta['stdout_sha256']}
def certify(m,x,y):
 count=np.bincount(y,minlength=C);cw=len(y)/(C*count);req(np.allclose(m['mean'],x.mean(0),atol=1e-12,rtol=0) and np.allclose(m['std'],np.maximum(x.std(0),1e-6),atol=1e-12,rtol=0) and np.allclose(m['class_weights'],cw,atol=1e-12,rtol=0),'scaler')
 d=np.c_[np.clip((x-m['mean'])/m['std'],-6,6)/6,np.ones(len(x))];l=lp(d@m['theta']);loss=-np.mean(m['class_weights'][y]*l[np.arange(len(y)),y])+.0005*np.sum(m['theta']**2);r=np.exp(l);r[np.arange(len(y)),y]-=1;g=d.T@(r*m['class_weights'][y,None]/len(y))+.001*m['theta'];norm=float(np.linalg.norm(g));gap=float((g*g).sum()/.002);req(m['success'] and np.isclose(loss,m['final_objective'],rtol=2e-12,atol=2e-13) and np.isclose(norm,m['gradient_norm'],rtol=2e-12,atol=2e-13) and np.isclose(gap,m['gap_upper_bound'],rtol=2e-12,atol=2e-13) and gap<=1e-6 and m['cost']['storage_bytes_float64']==83912,'certificate');return {'objective':float(loss),'gradient_norm':norm,'gap_upper_bound':gap,'rows':len(x)}
def probs(m,o):
 out=[]
 for i in range(0,len(o['observed_on']),512):
  x=features(o,np.arange(i,min(i+512,len(o['observed_on']))));z=np.c_[np.clip((x-m['mean'])/m['std'],-6,6)/6,np.ones(len(x))]@m['theta'];out.append(np.exp(lp(z)))
 return np.vstack(out)
def name(mode,policy=None,readout=None,split=None):return 'replay_'+mode+('_'+policy if policy else '')+('_'+readout if readout else '')+('_'+split if split else '')
def work(a,cfg,b):
 if a.mode=='select':
  runner.prior('select',b)
  c,y,t,p,n,po,tr,he,st,w=select_math(cfg,b);saved=BASE/'select/selection.npz';b.append(file_evidence(saved,purpose='selection arrays'))
  with np.load(saved,allow_pickle=False) as z:
   for k,v in {'codes':c,'labels_private':y,'scene_ticks':t,'pairs':p,'held_nll':n,'pooled_NLL':po,'train_masks':tr,'held_masks':he}.items():req(np.array_equal(z[k],v),'selection '+k)
  rows=list(csv.DictReader((BASE/'select/fold_scores.csv').open()));req(len(rows)==len(st),'fold roster')
  for index,(row,(trn,hld,pur,tc,hc,su,me)) in enumerate(zip(rows,st)):
   req((int(row['pair_index']),int(row['day']))==(index//10,index%10) and json.loads(row['pair'])==p[index//10].tolist() and (int(row['train_rows']),int(row['held_rows']),int(row['purged_rows']))==(trn,hld,pur) and json.loads(row['train_class_counts'])==tc and json.loads(row['held_class_counts'])==hc and float(row['held_NLLsum'])==su and float(row['held_NLLmean'])==me,'fold stat')
  pair_rows=list(csv.DictReader((BASE/'select/pair_scores.csv').open()));req(len(pair_rows)==465,'pair score roster')
  for index,row in enumerate(pair_rows):
   req(int(row['pair_index'])==index and (int(row['node0_zero_based']),int(row['node1_zero_based']))==tuple(p[index]) and float(row['pooled_NLL_nats_per_onset'])==po[index] and row['winner']==str(index==w),'pair CSV score')
  r=runner.prior('select',b);winner=json.loads((BASE/'select/selected_pair.json').read_text());req(r['winner_index']==w and r['selected_pair']==p[w].tolist() and winner['selected_pair']==p[w].tolist() and winner['selected_sensor_ids']==['M%03d'%(x+1) for x in p[w]] and winner['selector_provisioned_bytes_per_node']==2 and winner['pooled_selection_NLL_nats_per_onset']==po[w],'winner');return {'selected_pair':p[w].tolist(),'winner_index':w,'all465_scores_and_masks_exact':True,'all4650_fold_stats_exact':True}
 if a.mode=='stream':
  o,r=static_trace(a.split,b);pair=selected(b);return {'split':a.split,'all_receiver_fields_exact':True,'all_tick_feature_sha256':digest(o),'costs':r['costs'],'selected_pair':list(pair),'offline_C_audit':c_audit(a.split,pair,r,b)}
 if a.mode=='fit':
  y,sc,e=runner.previous.common.labels(cfg,'train');b.append(e);so,sr=static_trace('train',b);x=features(so,np.flatnonzero(sc));Y=y[sc]
  if a.readout=='common':cy,cr=runner.cyclic_trace('train',b);x=np.vstack((features(cy,np.flatnonzero(sc)),x));Y=np.tile(Y,2)
  m=model(BASE/('fit_'+a.readout)/'model.json');b.append(file_evidence(BASE/('fit_'+a.readout)/'model.json',purpose='readout'));q=certify(m,x,Y);r=runner.prior('fit_'+a.readout,b);req(r['rows']==len(x) and r['class_counts']==np.bincount(Y,minlength=C).tolist() and r['model_sha256']==sha(BASE/('fit_'+a.readout)/'model.json'),'fit');return {'readout':a.readout,'verified':q,'model_sha256':sha(BASE/('fit_'+a.readout)/'model.json')}
 if a.mode=='evaluate':
  fits=runner.both_fits(b);req(fits[a.readout]['success'],'fit');o,s=(static_trace('assessment',b) if a.policy=='static' else runner.cyclic_trace('assessment',b));m=model(BASE/('fit_'+a.readout)/'model.json');p=probs(m,o);y,sc,e=runner.previous.common.labels(cfg,'assessment');b.append(e);path=BASE/('evaluate_'+a.policy+'_'+a.readout)/'predictions.npz';b.append(file_evidence(path,purpose='probabilities'))
  with np.load(path,allow_pickle=False) as z:req(np.array_equal(z['scored_mask'],sc) and np.array_equal(z['target_ids_private'],y[sc]) and np.allclose(z['probabilities'],p,rtol=2e-12,atol=2e-13),'prob')
  q=metric(y[sc],p[sc]);days=[metric(y[i:i+8640][sc[i:i+8640]],p[i:i+8640][sc[i:i+8640]]) for i in range(0,len(y),8640)];r=runner.prior('evaluate_'+a.policy+'_'+a.readout,b);cost={**s['costs'],'all_tick_readout_MACs':len(y)*806*C,'readout_model_scaler_bytes_float64':83912};req(close(q,r['metrics']) and close(days,r['days']) and cost==r['costs'],'eval');return {'policy':a.policy,'readout':a.readout,'metrics':q,'days':days,'costs':cost,'model_sha256':sha(BASE/('fit_'+a.readout)/'model.json')}
 rows={}
 for pol,rd in runner.EVALS:
  r=runner.prior('evaluate_'+pol+'_'+rd,b);x=json.loads((BASE/name('evaluate',pol,rd)/'result.json').read_text());req(x['complete'] and close(x['metrics'],r['metrics']),'replay eval');rows[pol,rd]=x
 old,edge=runner.previous.pilot.prior('assess_lifo');b.append(edge);oldpath=runner.previous.pilot.BASE/'assess_lifo/predictions.npz';b.append(file_evidence(oldpath,purpose='authenticated original610 probabilities'))
 y,sc,e=runner.previous.common.labels(cfg,'assessment');b.append(e)
 with np.load(oldpath,allow_pickle=False) as z:op,mask=z['probabilities'],z['scored_mask']
 req(np.array_equal(mask,sc),'610 roster');strong={'metrics':metric(y[sc],op[sc]),'days':[metric(y[i:i+8640][sc[i:i+8640]],op[i:i+8640][sc[i:i+8640]]) for i in range(0,len(y),8640)]};req(close(strong['metrics'],old['metrics']) and close(strong['days'],old['days']),'610 metrics');_,cy=runner.cyclic_trace('assessment',b);strong['costs']={**cy['costs'],'all_tick_readout_MACs':34560*806*C,'readout_model_scaler_bytes_float64':83912}
 def con(a,z):
  d=[a['days'][i]['macroF1']-z['days'][i]['macroF1'] for i in range(4)];f=a['metrics']['macroF1']-z['metrics']['macroF1'];n=a['metrics']['NLL_nats_per_onset']-z['metrics']['NLL_nats_per_onset'];return {'macroF1_change':f,'NLL_change_nats_per_onset':n,'daily_macroF1_changes':d,'positive_days':sum(v>0 for v in d),'quality_gate':bool(f>=.02 and n<=0 and sum(v>0 for v in d)>=2)}
 cs={'common':con(rows['static','common'],rows['cyclic','common']),'matched_separate':con(rows['static','static_separate'],strong)};caps=all(rows['static',rd]['costs']['B12_overflows']==0 and rows['static',rd]['costs']['charged_host_plus_descriptor_bytes_per_node']<=247 for rd in runner.READOUTS);primary=bool(caps and all(v['quality_gate'] for v in cs.values()));secondary=bool(caps and all(v['macroF1_change']>=-.01 and v['NLL_change_nats_per_onset']<=.02 for v in cs.values()));r=runner.prior('summarize',b);req(close(cs,r['contrasts']) and primary==r['primary_advantage_gate'] and secondary==r['secondary_empirical_tolerance_gate'],'summary');return {'contrasts':cs,'resource_cap_gate':caps,'primary_advantage_gate':primary,'secondary_empirical_tolerance_gate':secondary,'selected_pair':list(selected(b))}
def main():
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=('select','stream','fit','evaluate','summary'),required=True);p.add_argument('--split',choices=('train','assessment'));p.add_argument('--readout',choices=runner.READOUTS);p.add_argument('--policy',choices=('cyclic','static'));a=p.parse_args();req((a.mode=='stream')==(a.split is not None) and (a.mode in ('fit','evaluate'))==(a.readout is not None) and (a.mode=='evaluate')==(a.policy is not None) and (a.mode!='evaluate' or (a.policy,a.readout) in runner.EVALS),'args')
 runner.previous.pilot.source.sources.headers.metadata.archive.establish_resources();res=runner.previous.pilot.source.sources.headers.metadata.archive.resource_gate();head,dirty=repository_state(ROOT);req(sha(ROOT/SELF)==hashlib.sha256(committed_bytes(ROOT/SELF,ROOT,head)).hexdigest(),'committed self');cfg,prov=runner.cfgload();helper=Path(projection.__file__).relative_to(ROOT);local_helper=Path(local.__file__).relative_to(ROOT);hs=hashlib.sha256(committed_bytes(ROOT/helper,ROOT,head)).hexdigest();ls=hashlib.sha256(committed_bytes(ROOT/local_helper,ROOT,head)).hexdigest();req(sha(ROOT/helper)==hs and sha(ROOT/local_helper)==ls,'committed helpers');out=BASE/name(a.mode,a.policy,a.readout,a.split);req(not out.exists(),'append-only');out.mkdir(parents=True);b=[file_evidence(ROOT/SELF,purpose='replay source'),file_evidence(ROOT/helper,purpose='frozen projection helper'),file_evidence(ROOT/local_helper,purpose='frozen local-model helper')];report={'schema':'autorole.casas.static-pair-independent-replay.v1','mode':a.mode,'complete':False,'resources':res,'provenance':{**prov,'replay_commit':head,'replay_sha256':sha(ROOT/SELF),'helper_sha256':hs,'local_helper_sha256':ls,'git_status':dirty.splitlines()},'input_bindings':b,'scope':'independent replay; no optimizer trajectory, C re-execution, or physical claim'};start=time.monotonic()
 try:report.update(work(a,cfg,b),complete=True)
 except Exception as e:report['terminal_error']=type(e).__name__+': '+str(e)
 report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,artifacts=[file_evidence(x,purpose='replay artifact') for x in sorted(out.iterdir()) if x.is_file()]);
 if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
 req(len(json.dumps(plain(report)))+sum(x.stat().st_size for x in out.iterdir())<=8<<20,'cap');write_exclusive_json(out/'result.json',plain(report));print(json.dumps({'complete':report['complete'],'mode':a.mode}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
