#!/usr/bin/env python3
"""Frozen consumed-design local perception prerequisite; no actor or old mask rescue."""
from __future__ import annotations
import argparse,binascii,hashlib,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import yaml
from autorole.data.daphnet import verified_archive
from autorole.data.daphnet_delivered import member,parse_member,window_index,features,binary_score
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.models.int8_linear import quantize_head,quantize_input,accumulate,dequantize_logits,write_c_header
from autorole.utils.provenance import committed_bytes,file_evidence,verify_file_evidence,repository_state,write_exclusive_json
from fit_widar_perception import execute,plain,softmax
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/daphnet_delivered_local_perception_v1'
CONFIG=ROOT/'configs/tasks/daphnet_delivered_local_perception_v1.yaml'
PARENT=ROOT/'outputs/p1r_activity/delivered_inference_task_spec_v1/result.json'
CODE=('scripts/data/run_daphnet_delivered.py','scripts/data/verify_daphnet_delivered.py','scripts/data/replay_daphnet_delivered.py',
      'scripts/data/fit_widar_perception.py','src/autorole/data/daphnet.py','src/autorole/data/daphnet_delivered.py',
      'src/autorole/models/convex_activity.py','src/autorole/models/int8_linear.py','src/autorole/models/int8_head.c','src/autorole/utils/provenance.py')
RUNS={1:(1,2),2:(1,2),3:(1,2,3),4:(1,),5:(1,2),6:(1,2)}
def need(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ev(p,purpose='frozen local-perception evidence'):return file_evidence(Path(p),purpose=purpose)
def load(p):return json.loads(Path(p).read_text())
def loadnpz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def binding_set(records,paths):
    need(isinstance(records,list) and len(records)==len(paths),'complete mandatory binding set')
    expected=[Path(p).resolve() for p in paths]
    actual=[Path(r.get('path','')).resolve() for r in records if isinstance(r,dict)]
    need(len(actual)==len(expected) and len(set(actual))==len(actual) and set(actual)==set(expected),'canonical binding paths before file reads')
    for r in records:verify_file_evidence(r)
def config():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    for p in CODE:committed_bytes(ROOT/p,ROOT,head)
    need(cfg['schema']=='autorole.daphnet-delivered-local-perception.v1','schema')
    original=yaml.safe_load(subprocess.check_output(['git','show','193360d5:configs/tasks/daphnet_delivered_local_perception_v1.yaml'],cwd=ROOT))
    need({k:v for k,v in cfg.items() if k!='implementation_metadata'}==original,'scientific fields unchanged from prevalue design')
    need(sha(PARENT)=='ae6513789dd1428c8ac00a4f3515fe939e9a9387412a753a52542b66d8cc3d09','qualified task parent SHA')
    for line in (ROOT/'EXPERIMENT_INDEX.jsonl').read_bytes().splitlines(keepends=True):
        if json.loads(line)['id']=='autorole-p1r-delivered-inference-task-v1-20261029':
            need(hashlib.sha256(line).hexdigest()=='412e6f7ad6635a2b1def51606fa8284573323b80209017a3b98af0ffeb8fc8e7','parent indexed row');break
    else:raise ValueError('missing qualified task index')
    need(load(PARENT)['complete'] and load(PARENT)['publication_goal_ACTIVE'],'complete ordinary task prerequisite')
    return cfg
def basepaths():return [CONFIG,PARENT]+[ROOT/p for p in CODE]
def bindings():return [ev(p) for p in basepaths()]
def prepdir(subject,run):member(subject,run);return BASE/f'prepare/S{subject:02d}R{run:02d}'
def records():return [(s,r) for s in RUNS for r in RUNS[s]]
def prepare(cfg,subject,run,out):
    name=member(subject,run) # must precede archive/member access
    archive=Path(cfg['source']['archive']);need(archive.stat().st_size==cfg['source']['archive_bytes'] and sha(archive)==cfg['source']['archive_sha256'],'source identity before member open')
    with verified_archive(archive) as z:
        info=z.getinfo(name);need(not info.flag_bits&1 and 0<info.file_size<=128<<20,'bounded source member')
        raw=z.read(name);need(len(raw)==info.file_size and binascii.crc32(raw)&0xffffffff==info.CRC,'complete source EOF size CRC')
        rows=parse_member(raw)
    ix=window_index(rows,subject,run);wins=ix['windows'];need(wins,'at least one scored window')
    write_exclusive_json(out/'indices.json',ix);np.savez_compressed(out/'raw_rows.npz',rows=rows)
    hann=.5-.5*np.cos(2*np.pi*np.arange(256,dtype=np.float64)/255);np.save(out/'hann.npy',hann,allow_pickle=False)
    cheap=[];full=[];powers=[];common={};extra={};buffers=None;aux=[]
    for i,w in enumerate(wins):
        cf=[];ff=[];pw=[]
        for node in range(3):
            x=rows[w['start']:w['stop'],1+3*node:4+3*node].astype(np.float64)
            c=features(x,profile='cheap');f=features(x,profile='full')
            need(np.array_equal(c['cheap'],f['cheap']) and c['full'] is None and c['aux']['powers'] is None,'cheap path excludes full frontend')
            need(np.array_equal(f['aux']['hann'],hann),'fixed common Hann')
            cf.append(c['cheap']);ff.append(f['full']);pw.append(f['aux']['powers'])
            for k,v in f['costs']['common'].items():common[k]=common.get(k,0)+v
            for k,v in f['costs']['extra'].items():extra[k]=extra.get(k,0)+v
            buffers=dict(cheap=c['costs']['buffers'],full=f['costs']['buffers'])
        cheap.append(cf);full.append(ff);powers.append(pw)
        if len(powers)==96 or i+1==len(wins):
            p=out/f'powers_{len(aux):04d}.npz';np.savez_compressed(p,powers=np.asarray(powers,np.float64));need(p.stat().st_size<8<<20,'per-array cap');aux.append(ev(p,'per-window float64 spectral powers'));powers=[]
    starts=np.asarray([w['start'] for w in wins],np.int64);ends=starts+255
    arrays=dict(cheapX=np.asarray(cheap,np.float64),fullX=np.asarray(full,np.float64),labels=(rows[ends,10]==2).astype(np.int64),
                starts=starts,endpoints=ends,source_clock=rows[ends,0],segment_ids=np.asarray([w['segment_id'] for w in wins],np.int64),
                windows=np.asarray([w['window'] for w in wins],np.int64),train_selected=np.asarray([w['train_selected'] for w in wins],bool))
    np.savez_compressed(out/'features.npz',**arrays)
    acquired=sum(e['samples'] for e in ix['episodes'])
    return dict(subject=subject,run=run,source_member=name,source_member_raw_bytes=len(raw),source_member_SHA256=hashlib.sha256(raw).hexdigest(),source_member_CRC=info.CRC,
        source_member_decodes=1,raw_rows=len(rows),decoded_accelerometer_values=int(len(rows)*9),window_count=len(wins),episodes=len(ix['episodes']),
        arrays=ev(out/'features.npz'),raw_arrays=ev(out/'raw_rows.npz'),power_arrays=aux,
        costs=dict(acquired_node_samples=acquired*3,acquired_axis_samples=acquired*9,scored_node_jobs=len(wins)*3,
                   warmup_node_samples=sum(e['warmup_samples'] for e in ix['episodes'])*3,tail_node_samples=sum(e['tail_samples'] for e in ix['episodes'])*3,
                   common=common,extra=extra,named_buffers_per_node=buffers,raw_int64_saved_bytes=rows.nbytes,
                   source_ingress_axis_values=acquired*9,source_ingress_dtype_unknown=True,
                   offline_common_feature_invocations=len(wins)*6,offline_spectral_feature_invocations=len(wins)*3,
                   scope='all-raw acquisition fixed; source values and heterogeneous reference operations, not cycles, physical memory or energy'),
        source_archive=ev(archive,'opaque source identity'),input_bindings=bindings())
def authenticated(path,stage,inputs,artifacts):
    r=load(path);need(r.get('complete') is True and r.get('stage')==stage,'complete '+stage+' upstream')
    need(r.get('config',{}).get('sha256')==sha(CONFIG),'same frozen config')
    binding_set(r.get('input_bindings'),inputs);binding_set(r.get('artifacts'),artifacts)
    return r
def prepared(subject,run,cfg=None):
    out=prepdir(subject,run);r=load(out/'result.json');n=r.get('window_count')
    need(isinstance(n,int) and not isinstance(n,bool) and 1<=n<=100000,'bounded prepared window count')
    paths=[out/'features.npz',out/'raw_rows.npz',out/'indices.json',out/'hann.npy']+[out/f'powers_{i:04d}.npz' for i in range((n+95)//96)]
    r=authenticated(out/'result.json','prepare',basepaths(),paths)
    need(r['subject']==subject and r['run']==run and r['source_member']==member(subject,run),'exact source member metadata')
    binding_set([r.get('arrays'),r.get('raw_arrays')]+r.get('power_arrays',[]),[out/'features.npz',out/'raw_rows.npz']+paths[4:])
    source=r.get('source_archive');need(isinstance(source,dict),'source identity binding')
    cfg=config() if cfg is None else cfg
    sourcepath=Path(cfg['source']['archive']);binding_set([source],[sourcepath]);need(source['sha256']==cfg['source']['archive_sha256'],'pinned source archive')
    return r
def load_inputs(profile):
    need(profile in ('cheap','full'),'profile');cfg=config();reports=[prepared(s,r,cfg) for s,r in records()] # ALL authentication before first array decode
    groups=[]
    for (s,r),report in zip(records(),reports,strict=True):
        a=loadnpz(prepdir(s,r)/'features.npz');n=report['window_count'];D=12 if profile=='cheap' else 24
        need(a[profile+'X'].dtype==np.float64 and a[profile+'X'].shape==(n,3,D) and np.isfinite(a[profile+'X']).all(),'finite fixed local features')
        need(a['labels'].shape==(n,) and a['labels'].dtype.kind in 'iu' and np.all((a['labels']==0)|(a['labels']==1)),'binary endpoint labels')
        need(a['train_selected'].dtype==bool and np.array_equal(a['train_selected'],a['windows']%8==0),'frozen unconditioned training selection')
        groups.append(dict(rawX=a[profile+'X'].reshape(-1,D),labels=np.repeat(a['labels'],3),nodes=np.tile(np.arange(3,dtype=np.int64),n),
                           subjects=np.full(n*3,s,np.int64),recordings=np.full(n*3,100*s+r,np.int64),starts=np.repeat(a['starts'],3),
                           segment_ids=np.repeat(a['segment_ids'],3),windows=np.repeat(a['windows'],3),source_clock=np.repeat(a['source_clock'],3),selected=np.repeat(a['train_selected'],3)))
    return {k:np.concatenate([g[k] for g in groups]) for k in groups[0]},reports
def fit_inputs(reports):return basepaths()+[prepdir(s,r)/'result.json' for s,r in records()]+[Path(r['arrays']['path']) for r in reports]
def fit_costs(reports,profile,D,q,model,n,train_rows,assess_rows):
    return dict(dimension=D,n_classes=2,all_rows=n,TRAIN_rows=train_rows,ASSESS_rows=assess_rows,head_MACs_per_job=2*D,bias_adds_per_job=2,
                standardization_per_job=dict(subtractions=D,divisions=2*D,clips=D),quantization_per_job=dict(divisions=D,RNE=D,clips=D),
                probability_per_job=dict(int32_to_float64_casts=2,logit_scale_multiplications=4,float_max_comparisons=1,float_exp=2,float_subtractions=2,float_additions=1,float_divisions=2,wire_multiplications=1,wire_RNE=1,wire_clips=1),
                INT8_parameter_bytes=q['W'].nbytes+q['bias'].nbytes,head_scale_bytes=16,scaler_float64_bytes=16*D,float_model_bytes=model['cost']['storage_bytes_float64'],
                all_raw_acquisition_identical=True,reference_preparations=[r['costs'] for r in reports],
                profile_uses_spectral_work=profile=='full',cheap_output_bytes_per_nodewindow=8,full_extra_output_bytes_per_permitted_nodewindow=8,
                scope='perception reference counts; no schedule or radio executed here, paid delivery uses qualified task; no physical cycles/energy/latency/peakRAM')
def fit(cfg,held,profile,out):
    need(held in range(1,7),'consumed subjects only');a,reports=load_inputs(profile);X=a['rawX'];y=a['labels'];train=(a['subjects']!=held)&a['selected'];assess=a['subjects']==held
    need(np.any(train) and np.any(assess) and not np.any(train&assess),'subject-isolated training')
    opts={k:cfg['models'][k] for k in ('ridge','maxiter','maxfun','gtol','ftol')}
    m=fit_convex(X[train],y[train],basis='linear',n_classes=2,**opts)
    write_exclusive_json(out/'optimization.json',plain({k:v for k,v in m.items() if k not in ('theta','mean','std','scaler','centers','width')}))
    np.savez_compressed(out/'float_model.npz',theta=m['theta'],mean=m['mean'],std=m['std'],class_weights=m['class_weights'])
    need(m['success'] and m['gap_upper_bound']<=1e-8,'optimizer gate, diagnostics retained')
    need(np.array_equal(m['mean'],X[train].mean(0)) and np.array_equal(m['std'],np.maximum(X[train].std(0),1e-6)),'TRAIN-only scaler')
    q=quantize_head(m['theta'],n_classes=2);phi=np.clip((X-m['mean'])/m['std'],-6,6)/6;qx=quantize_input(phi);acc=accumulate(q,qx)
    pf=predict_proba(m,X)[:,1];pi=softmax(dequantize_logits(q,acc))[:,1];wire=np.clip(np.rint(255*pi),0,255).astype(np.uint8);pw=wire.astype(np.float64)/255
    np.savez_compressed(out/'quantized_model.npz',W=q['W'],bias=q['bias'],input_scale=q['input_scale'],weight_scale=q['weight_scale'])
    (out/'qx.bin').write_bytes(qx.tobytes());write_c_header(q,out/'model.h');head,_=repository_state(ROOT)
    (out/'kernel.c').write_bytes(committed_bytes(ROOT/'src/autorole/models/int8_head.c',ROOT,head))
    execute(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(out),str(out/'kernel.c'),'-o',str(out/'int8_head')],out/'compile.json')
    execute([str(out/'int8_head'),str(out/'qx.bin'),str(out/'cacc.bin')],out/'execute.json');need((out/'cacc.bin').read_bytes()==acc.astype('<i4').tobytes(),'every C integer exact')
    arrays=dict(train_mask=train,assess_mask=assess,qx=qx,acc=acc,pfloat=pf,pint8=pi,wire=wire,**{k:v for k,v in a.items() if k!='rawX'})
    np.savez_compressed(out/'arrays.npz',**arrays)
    metrics={role:{kind:binary_score(y[ix],p[ix],a['nodes'][ix]) for kind,p in [('float',pf),('int8',pi),('wire',pw),('uniform',np.full(len(y),.5))]} for role,ix in [('TRAIN',train),('ASSESS',assess)]}
    guards={}
    for kind in ('int8','wire'):
        ref=metrics['ASSESS']['float'];got=metrics['ASSESS'][kind];dn=got['NLL_nats']-ref['NLL_nats'];df=ref['macroF1']-got['macroF1']
        guards[kind]=dict(NLL_increase_nats=dn,macroF1_loss=df,passed=bool(dn<=.01 and df<=.01))
    return dict(held_subject=held,profile=profile,dimension=X.shape[1],classifier_fits=1,train_rows=int(train.sum()),assess_rows=int(assess.sum()),all_rows=len(y),
                metrics=metrics,quantization_guards=guards,int8_guard_all=all(g['passed'] for g in guards.values()),optimization_gate=True,gap_upper_bound=m['gap_upper_bound'],
                C_accumulator_parity=True,C_accumulators_checked=int(acc.size),costs=fit_costs(reports,profile,X.shape[1],q,m,len(y),int(train.sum()),int(assess.sum())),
                input_bindings=[ev(p) for p in fit_inputs(reports)])
def fitted(s,profile,reports=None):
    if reports is None:
        cfg=config();reports=[prepared(a,b,cfg) for a,b in records()]
    out=BASE/f'fits/p{s}_{profile}'
    paths=[out/n for n in ('arrays.npz','float_model.npz','quantized_model.npz','optimization.json','qx.bin','model.h','kernel.c','int8_head','compile.json','execute.json','cacc.bin')]
    r=authenticated(out/'result.json','fit',fit_inputs(reports),paths)
    need(r['held_subject']==s and r['profile']==profile and r['optimization_gate'] and r['C_accumulator_parity'],'fixed successful head')
    return r
def review(cfg):
    preparations=[prepared(s,r,cfg) for s,r in records()];folds={};guards=[];inputs=[]
    for s in range(1,7):
        row={}
        for profile in ('cheap','full'):
            r=fitted(s,profile,preparations);row[profile]=r['metrics']['ASSESS']['wire'];guards.append(r['int8_guard_all']);inputs.append(ev(BASE/f'fits/p{s}_{profile}/result.json'))
        row['NLL_gain_nats']=row['cheap']['NLL_nats']-row['full']['NLL_nats'];row['macroF1_loss']=row['cheap']['macroF1']-row['full']['macroF1'];folds[str(s)]=row
    fn=np.asarray([r['full']['NLL_nats'] for r in folds.values()]);ff=np.asarray([r['full']['macroF1'] for r in folds.values()]);gain=np.asarray([r['NLL_gain_nats'] for r in folds.values()]);loss=np.asarray([r['macroF1_loss'] for r in folds.values()])
    summary=dict(full_NLL_mean_nats=float(fn.mean()),full_macroF1_mean=float(ff.mean()),NLL_gain_mean_nats=float(gain.mean()),NLL_gain_min=float(gain.min()),NLL_gain_max=float(gain.max()),positive_subjects=int((gain>0).sum()),macroF1_loss_mean=float(loss.mean()))
    flags=dict(full_macroF1_mean=bool(ff.mean()>=.60),full_NLL_mean=bool(fn.mean()<=np.log(2)-.02),mean_NLL_gain=bool(gain.mean()>=.02),positive_subjects=bool((gain>0).sum()>=5),each_subject_NLL_gain=bool(np.all(gain>=-.05)),macroF1_mean_loss=bool(loss.mean()<=.02),all12_quant_guards=all(guards))
    return dict(folds=folds,summary=summary,flags=flags,qualified=all(flags.values()),classifier_fits=12,input_bindings=inputs+bindings(),publication_goal_ACTIVE=True,
                decision='ORDINARY_LOCAL_PERCEPTION_ONLY_SEPARATE_MATCHED_POLICY_SPEC_REQUIRED' if all(flags.values()) else 'CLOSE_THIS_FIXED_NEW_TASK_PERCEPTION_OPPORTUNITY_NO_RESCUE')
def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('prepare');p.add_argument('subject',type=int,choices=range(1,7));p.add_argument('run',type=int,choices=(1,2,3))
    p=sub.add_parser('fit');p.add_argument('held',type=int,choices=range(1,7));p.add_argument('profile',choices=('cheap','full'));sub.add_parser('review');a=ap.parse_args()
    out=prepdir(a.subject,a.run) if a.stage=='prepare' else BASE/(f'fits/p{a.held}_{a.profile}' if a.stage=='fit' else 'review');out.mkdir(parents=True,exist_ok=False)
    head,dirty=repository_state(ROOT);start=time.monotonic();r=dict(schema='autorole.daphnet-delivered-local-result.v1',stage=a.stage,complete=False,config=ev(CONFIG),provenance=dict(commit=head,git_status=dirty.splitlines()),
        reserved_subject_values_opened=False,old_model_parameters_opened=0,new_network_requests=0,scope='consumed design only, float frontend/softmax and shared INT8 affine head; no actor, novelty, deployment or confirmation')
    try:
        cfg=config()
        if a.stage=='prepare':r.update(prepare(cfg,a.subject,a.run,out))
        elif a.stage=='fit':r.update(fit(cfg,a.held,a.profile,out))
        else:r.update(review(cfg))
        r['complete']=True
    except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
    r['elapsed_seconds']=time.monotonic()-start;r['artifacts']=[ev(p) for p in sorted(out.iterdir()) if p.is_file()]
    need(all(p['size_bytes']<8<<20 for p in r['artifacts']),'per-derived-file cap')
    write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('complete','stage','subject','run','held_subject','profile','qualified','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
