#!/usr/bin/env python3
"""Frozen three-unit consumed-design DSADS feature and shared INT8-head prerequisite."""
from __future__ import annotations
import argparse,binascii,hashlib,json,re,time,zipfile
from pathlib import Path
import numpy as np
import yaml
from autorole.data.dsads_window import features,parse_member,select_members
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.models.int8_linear import accumulate,dequantize_logits,quantize_head,quantize_input,write_c_header
from autorole.models.widar_perception import score
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json
from fit_widar_perception import execute,plain,softmax
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/dsads_three_unit_perception_v1'
CONFIG=ROOT/'configs/tasks/dsads_three_unit_perception_v1.yaml';UNITS=('T','RL','LL')
PARENT=ROOT/'outputs/p1r_activity/dsads_design_contract_v1/result.json'
CODE=('scripts/data/run_dsads_perception.py','scripts/data/replay_dsads_perception.py','scripts/data/fit_widar_perception.py','src/autorole/data/dsads_window.py',
 'src/autorole/models/convex_activity.py','src/autorole/models/int8_linear.py','src/autorole/models/int8_head.c','src/autorole/models/widar_perception.py','src/autorole/utils/provenance.py')
def req(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)
def load(p):return json.loads(Path(p).read_text())
def canonical(path):return Path(path).resolve()
def matching_evidence(record,actual):
    return isinstance(record,dict) and canonical(record.get('path',''))==canonical(actual['path']) and record.get('size_bytes')==actual['size_bytes'] and record.get('sha256')==actual['sha256']
def require_evidence_set(records,expected,label):
    req(isinstance(records,list) and len(records)==len(expected),label+' complete evidence set')
    req(len({canonical(r.get('path','')) for r in records if isinstance(r,dict)})==len(records),label+' duplicate evidence path')
    for record,actual in zip(records,expected):
        verify_file_evidence(record);req(matching_evidence(record,actual),label+' canonical SHA/size binding')
def authenticate_upstream_result(path,*,stage,required_bindings,required_artifact_paths):
    """Verify complete required evidence before an upstream result is consumed."""
    path=canonical(path);result=load(path)
    req(result.get('complete') is True and result.get('stage')==stage,'complete '+stage+' result')
    require_evidence_set(result.get('input_bindings'),required_bindings,stage+' input_bindings')
    artifacts=result.get('artifacts');req(isinstance(artifacts,list),'artifact evidence list')
    for record in artifacts:verify_file_evidence(record)
    for item in [ev(canonical(p),'required '+stage+' artifact') for p in required_artifact_paths]:
        req(any(matching_evidence(record,item) for record in artifacts),stage+' required artifact binding')
    return result
def verify_source_archive(record,source):
    archive=canonical(source['archive']);actual=ev(archive,'opaque source identity')
    req(matching_evidence(record,actual) and actual['size_bytes']==source['archive_bytes'] and actual['sha256']==source['archive_sha256'],'correct source archive record')
    verify_file_evidence(record);return archive
def load_config():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    req(cfg['schema']=='autorole.dsads-three-unit-perception.v1','config schema')
    for p in CODE:committed_bytes(ROOT/p,ROOT,head)
    req(sha(PARENT)=='3afc5c9806e23152b49ba4b7516aabc440f854359d71c067fb4d494f320a05f8','parent contract SHA')
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as f:
        for line in f:
            r=json.loads(line)
            if r['id']=='autorole-p1r-dsads-design-contract-v1-20261029':
                req(hashlib.sha256(line).hexdigest()=='72119e6eb8eb5af6d2c796675f6552df683482dba4e43c997804394809d08e43','parent indexed row');break
        else:raise ValueError('missing indexed contract')
    req(load(PARENT)['complete'] and load(PARENT)['reserved_subjects_6to8_closed'],'qualified metadata, reserved boundary')
    cfg['_sha256']=sha(CONFIG);return cfg
def source_roster(cfg):
    archive=Path(cfg['source']['archive']);req(archive.stat().st_size==cfg['source']['archive_bytes'] and sha(archive)==cfg['source']['archive_sha256'],'opaque source identity before directory/member access')
    with zipfile.ZipFile(archive) as z:
        names=[a.filename for a in z.infolist() if not a.is_dir() and re.fullmatch(r'(?:data/)?a\d{2}/p[1-8]/s\d{2}\.txt',a.filename)]
    members=select_members(names);req(len(members)==570 and all(1<=m['subject']<=5 for m in members),'exact570 design members only')
    return dict(archive=archive,members=members)
def bindings():
    return [ev(CONFIG,'frozen ordinary perception protocol'),ev(PARENT,'indexed metadata prerequisite')]+[ev(ROOT/p,'frozen instrument source') for p in CODE]
def metadata(subject,members):
    y=[];units=[];trials=[];activities=[];slices=[];ix=[]
    for i,m in enumerate(members):
        req(m['subject']==subject and 1<=m['activity']<=19 and m['slice'] in (1,11,21,31,41,51),'member identity')
        for u in UNITS:
            y.append(m['activity']-1);units.append(u);trials.append(f'p{subject}_a{m["activity"]:02d}_{u}');activities.append(m['activity']);slices.append(m['slice']);ix.append(i)
    return dict(labels=np.asarray(y,np.int64),subjects=np.full(342,subject,np.int8),units=np.asarray(units),trials=np.asarray(trials),
                activities=np.asarray(activities,np.int8),slices=np.asarray(slices,np.int8),member_ix=np.asarray(ix,np.int16))
def prepare(cfg,subject,out):
    req(subject in range(1,6),'reserved subjects rejected before source access')
    roster=source_roster(cfg);archive=roster['archive'];members=[m for m in roster['members'] if m['subject']==subject]
    req(len(members)==114,'exact114 source members')
    rawvalues=[];cheap=[];full=[];reports=[];common={};extra={};buffers=None
    with zipfile.ZipFile(archive) as z:
        for m in members:
            req(m['subject']==subject and f'/p{subject}/' in '/'+m['path'] and subject<=5,'identity before member open')
            info=z.getinfo(m['path']);req(info.file_size<=1048576 and not info.flag_bits&1,'bounded unencrypted source member')
            raw=z.read(info);req(len(raw)==info.file_size and binascii.crc32(raw)&0xffffffff==info.CRC,'full member EOF size CRC')
            v=parse_member(raw);rawvalues.append(v)
            reports.append(dict(**m,raw_sha256=hashlib.sha256(raw).hexdigest(),zip_CRC=info.CRC,raw_bytes=len(raw)))
            for u in range(3):
                c=features(v[:,u],profile='cheap');f=features(v[:,u],profile='full')
                req(np.array_equal(c['cheap'],f['cheap']) and c['full'] is None and c['costs']['extra']['rfft_128_transforms']==0,'executed cheap path excludes expensive work')
                cheap.append(c['cheap']);full.append(f['full'])
                for k,n in f['costs']['common'].items():common[k]=common.get(k,0)+n
                for k,n in f['costs']['extra'].items():extra[k]=extra.get(k,0)+n
                named=dict(cheap=c['costs']['buffers'],full=f['costs']['buffers'])
                if buffers is None:buffers=named
                req(named==buffers,'fixed named buffers')
    arrays=dict(raw_values=np.asarray(rawvalues,np.float64),cheapX=np.asarray(cheap,np.float64),fullX=np.asarray(full,np.float64),**metadata(subject,members))
    req(arrays['raw_values'].shape==(114,125,3,9) and arrays['cheapX'].shape==(342,36) and arrays['fullX'].shape==(342,72),'fixed array shape')
    np.savez_compressed(out/'arrays.npz',**arrays)
    costs=dict(node_jobs=342,common=common,extra=extra,named_buffers_per_node=buffers,offline_actual_common_invocations=684,offline_actual_spectral_invocations=342,reference_counts_not_CPU_or_peakRAM=True)
    return dict(subject=subject,archive=ev(archive,'opaque source identity'),members=reports,arrays=ev(out/'arrays.npz','selected three-unit numeric values and fixed features'),costs=costs,
        source_csv_bytes=sum(m['raw_bytes'] for m in reports),unique_members=114,selected_numeric_columns=27,selected_numeric_values=114*125*27,
        input_bindings=bindings(),source_member_decodes=114,reserved_subject_values_opened=False,source_hardware_scope='matched18gT_RL_LL_wiredharness;no measuredradio/availability/energy')
def prepared(subject):
    path=BASE/f'prepare/p{subject}/result.json'
    r=authenticate_upstream_result(path,stage='prepare',required_bindings=bindings(),required_artifact_paths=(BASE/f'prepare/p{subject}/arrays.npz',))
    req(r['complete'] and r['subject']==subject and r['config']['sha256']==sha(CONFIG),'complete same-protocol preparation')
    verify_source_archive(r.get('archive'),load_config()['source'])
    req(r['unique_members']==114 and not r['reserved_subject_values_opened'],'source preparation boundary')
    req(Path(r['arrays']['path']).resolve()==(BASE/f'prepare/p{subject}/arrays.npz').resolve(),'exact prepared array path')
    verify_file_evidence(r['arrays']);return r
def load_inputs(profile):
    reports=[prepared(s) for s in range(1,6)] # authenticate ALL five archives before first numeric-key access
    groups=[]
    for subject,r in enumerate(reports,1):
        keys=(profile+'X','labels','subjects','units','trials','activities','slices','member_ix')
        with np.load(r['arrays']['path'],allow_pickle=False) as z:g={k:z[k].copy() for k in keys}
        expect=metadata(subject,r['members'])
        for k,v in expect.items():req(np.array_equal(g[k],v),'prepared metadata '+k)
        req(g[profile+'X'].shape==(342,36 if profile=='cheap' else 72) and g[profile+'X'].dtype==np.float64 and np.isfinite(g[profile+'X']).all(),'finite fixed profile')
        groups.append(g)
    arrays={k:np.concatenate([g[k] for g in groups]) for k in ('labels','subjects','units','trials','activities','slices','member_ix')}
    arrays['rawX']=np.vstack([g[profile+'X'] for g in groups]);return arrays,reports
def fit_costs(reports,held,profile,D,model,q,out):
    byrole={}
    for role,predicate in [('TRAIN',lambda s:s!=held),('ASSESS',lambda s:s==held)]:
        rs=[r for r in reports if predicate(r['subject'])];common={};extra={}
        for r in rs:
            for k,v in r['costs']['common'].items():common[k]=common.get(k,0)+v
            for k,v in r['costs']['extra'].items():extra[k]=extra.get(k,0)+(v if profile=='full' else 0)
        n=342*len(rs)
        byrole[role]=dict(node_jobs=n,common=common,extra=extra,raw_numeric_values_reference=125*9*n,source_csv_bytes=sum(r['source_csv_bytes'] for r in rs))
    return dict(source_by_role=byrole,dimension=D,n_classes=19,classifier_MACs_per_readout=D*19,bias_adds_per_readout=19,
        **per_readout_costs(D),int8_parameter_bytes=q['W'].nbytes+q['bias'].nbytes,head_scale_parameter_bytes=16,
        scaler_float64_bytes=16*D,float_model_parameter_bytes=model['cost']['storage_bytes_float64'],
        named_buffers_per_node=reports[0]['costs']['named_buffers_per_node'][profile],host_C_executable_bytes=(out/'int8_head').stat().st_size,
        fixed_acquisition_all9axes_and_paidrawhistory=True,reference_counts_not_CPU_or_peakRAM=True,
        unknown=['physicalenergy','radio','physicalavailability/latency','peakMCURAM','FFTprimitivecycles','endtoendINT8'])
def per_readout_costs(D):
    req(isinstance(D,int) and not isinstance(D,bool) and D>0,'positive feature dimension')
    return dict(standardization_per_readout=dict(subtractions=D,divisions=2*D,clips=D),
        quantization_per_readout=dict(divisions=D,clips=D,RNE=D))
def fit(cfg,held,profile,out):
    arrays,reports=load_inputs(profile);X=arrays['rawX'];y=arrays['labels'];train=arrays['subjects']!=held;D=X.shape[1]
    req(X.shape==(1710,D) and int(train.sum())==1368 and int((~train).sum())==342,'fixed fold rows')
    opts={k:cfg['models'][k] for k in ('ridge','maxiter','maxfun','gtol','ftol')}
    model=fit_convex(X[train],y[train],basis='linear',n_classes=19,**opts)
    write_exclusive_json(out/'optimization.json',plain({k:v for k,v in model.items() if k not in ('theta','mean','std','scaler','centers','width')}))
    np.savez_compressed(out/'float_model.npz',theta=model['theta'],mean=model['mean'],std=model['std'],class_weights=model['class_weights'])
    req(model['success'] and model['gap_upper_bound']<=1e-8,'optimizer gate; diagnostics retained')
    req(np.array_equal(model['mean'],X[train].mean(0)) and np.array_equal(model['std'],np.maximum(X[train].std(0),1e-6)),'TRAIN-only scaler')
    q=quantize_head(model['theta'],n_classes=19);phi=np.clip((X-model['mean'])/model['std'],-6,6)/6
    qx=quantize_input(phi);acc=accumulate(q,qx);pf=predict_proba(model,X);pi=softmax(dequantize_logits(q,acc))
    np.savez_compressed(out/'quantized_model.npz',W=q['W'],bias=q['bias'],input_scale=q['input_scale'],weight_scale=q['weight_scale'])
    (out/'qx.bin').write_bytes(qx.tobytes());write_c_header(q,out/'model.h');head,_=repository_state(ROOT)
    (out/'kernel.c').write_bytes(committed_bytes(ROOT/'src/autorole/models/int8_head.c',ROOT,head))
    execute(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(out),str(out/'kernel.c'),'-o',str(out/'int8_head')],out/'compile.json')
    execute([str(out/'int8_head'),str(out/'qx.bin'),str(out/'cacc.bin')],out/'execute.json')
    req((out/'cacc.bin').read_bytes()==acc.astype('<i4').tobytes(),'all1710x19 C accumulator bytes exact')
    arrays.update(train_mask=train,qx=qx,acc=acc,pfloat=pf,pint8=pi);np.savez_compressed(out/'arrays.npz',**arrays)
    metrics={}
    for role,ix in [('TRAIN',train),('ASSESS',~train)]:
        metrics[role]={kind:score(y[ix],p[ix],arrays['trials'][ix],n_classes=19) for kind,p in [('float',pf),('int8',pi),('uniform',np.full_like(pf,1/19))]}
        metrics[role]['per_unit']={u:{kind:score(y[ix&(arrays['units']==u)],p[ix&(arrays['units']==u)],arrays['trials'][ix&(arrays['units']==u)],n_classes=19) for kind,p in [('float',pf),('int8',pi)]} for u in UNITS}
    m=metrics['ASSESS'];nll=m['int8']['trial_NLL_nats']-m['float']['trial_NLL_nats'];f1=m['float']['macroF1']-m['int8']['macroF1']
    return dict(held_subject=held,profile=profile,dimension=D,train_rows=1368,assess_rows=342,optimization_gate=True,gap_upper_bound=model['gap_upper_bound'],
        C_accumulator_parity=True,C_accumulators_checked=1710*19,classifier_fits=1,int8_guard=dict(NLL_increase_nats=nll,macroF1_loss=f1,passed=bool(nll<=.01 and f1<=.01)),metrics=metrics,
        costs=fit_costs(reports,held,profile,D,model,q,out),input_bindings=bindings()+[ev(BASE/f'prepare/p{s}/result.json','prepared source metadata') for s in range(1,6)]+[r['arrays'] for r in reports])
def fitted(subject,profile):
    preparations=[prepared(s) for s in range(1,6)]
    expected=bindings()+[ev(BASE/f'prepare/p{s}/result.json','prepared source metadata') for s in range(1,6)]+[r['arrays'] for r in preparations]
    return authenticate_upstream_result(BASE/f'fits/p{subject}_{profile}/result.json',stage='fit',required_bindings=expected,required_artifact_paths=(
        BASE/f'fits/p{subject}_{profile}/arrays.npz',BASE/f'fits/p{subject}_{profile}/float_model.npz',
        BASE/f'fits/p{subject}_{profile}/quantized_model.npz',BASE/f'fits/p{subject}_{profile}/optimization.json',
        BASE/f'fits/p{subject}_{profile}/cacc.bin'))
def review(cfg):
    folds={};guards=[];inputs=[]
    for s in range(1,6):
        row={}
        for profile in ('cheap','full'):
            p=BASE/f'fits/p{s}_{profile}/result.json';r=fitted(s,profile)
            req(r['complete'] and r['held_subject']==s and r['profile']==profile and r['config']['sha256']==sha(CONFIG),'complete same-config fit')
            req(r['optimization_gate'] and r['C_accumulator_parity'] and r['C_accumulators_checked']==32490,'fit guards')
            row[profile]=r['metrics']['ASSESS']['int8'];guards.append(r['int8_guard']['passed']);inputs.append(ev(p,'fixed new head result'))
        row['NLL_gain_nats']=row['cheap']['trial_NLL_nats']-row['full']['trial_NLL_nats'];row['macroF1_loss']=row['cheap']['macroF1']-row['full']['macroF1'];folds[str(s)]=row
    fn=np.asarray([r['full']['trial_NLL_nats'] for r in folds.values()]);ff=np.asarray([r['full']['macroF1'] for r in folds.values()]);gain=np.asarray([r['NLL_gain_nats'] for r in folds.values()]);loss=np.asarray([r['macroF1_loss'] for r in folds.values()])
    summary=dict(full_NLL_mean_nats=float(fn.mean()),full_macroF1_mean=float(ff.mean()),full_macroF1_min=float(ff.min()),NLL_gain_mean_nats=float(gain.mean()),NLL_gain_min=float(gain.min()),NLL_gain_positive_subjects=int((gain>0).sum()),macroF1_loss_mean=float(loss.mean()))
    flags=dict(full_macroF1_mean=bool(ff.mean()>=.4),full_macroF1_each_subject=bool(np.all(ff>=.25)),full_NLL_mean=bool(fn.mean()<=np.log(19)-.1),mean_NLL_gain=bool(gain.mean()>=.05),positive_subjects=bool((gain>0).sum()>=4),each_subject_NLL_gain=bool(np.all(gain>=-.05)),macroF1_mean_loss=bool(loss.mean()<=.02),all10_quant_guards=all(guards))
    return dict(folds=folds,summary=summary,flags=flags,qualified=all(flags.values()),classifier_fits=10,input_bindings=inputs+bindings(),independent_population_confirmation=False,publication_goal_ACTIVE=True,
        decision='ORDINARY5SEC_PERCEPTION_ONLY_SEPARATE_NEXT_STEP_REQUIRED' if all(flags.values()) else 'CLOSE_THIS_FIXED_FEATURE_LINEAR_HEAD_OPPORTUNITY_NO_RESCUE')
def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('prepare');p.add_argument('subject',type=int,choices=range(1,6))
    p=sub.add_parser('fit');p.add_argument('held',type=int,choices=range(1,6));p.add_argument('profile',choices=('cheap','full'));sub.add_parser('review');a=ap.parse_args()
    rel=f'prepare/p{a.subject}' if a.stage=='prepare' else (f'fits/p{a.held}_{a.profile}' if a.stage=='fit' else 'review')
    out=BASE/rel;out.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT);start=time.monotonic()
    r=dict(schema='autorole.dsads-three-unit-perception-result.v1',stage=a.stage,complete=False,config=ev(CONFIG,'frozen protocol'),provenance=dict(commit=head,git_status=dirty.splitlines()),
        old_model_parameter_archives_opened=0,reserved_subject_values_opened=False,new_network_requests=0,scope='Consumeddesignonly;floatfrontend,INT8affinehead;noactor/novelty/physicalclaim')
    try:
        cfg=load_config()
        if a.stage=='prepare':r.update(prepare(cfg,a.subject,out))
        elif a.stage=='fit':r.update(fit(cfg,a.held,a.profile,out))
        else:r.update(review(cfg))
        r['complete']=True
    except Exception as e:r['terminal_error']=type(e).__name__+': '+str(e)
    r['elapsed_seconds']=time.monotonic()-start;r['artifacts']=[ev(p,'instrument artifact') for p in sorted(out.iterdir()) if p.is_file()]
    req(sum(a['size_bytes'] for a in r['artifacts'])+len(json.dumps(plain(r)))<8<<20,'derived perstage output cap')
    write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('complete','stage','subject','held_subject','profile','qualified','terminal_error')}));return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
