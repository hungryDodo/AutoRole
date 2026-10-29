#!/usr/bin/env python3
"""Separate consumed-FIT matched coherent projection quality pilot, eight new heads."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import yaml
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.models.int8_linear import accumulate,dequantize_logits,quantize_head,quantize_input,write_c_header
from autorole.models.widar_perception import score
from autorole.models.widar_reference import reference_rows
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
from fit_widar_perception import plain,softmax,execute

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/tasks/widar_projection_quality_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/widar_projection_quality_v1'
SOURCE=ROOT/'outputs/p1r_activity/widar_projection_v1'
MODES=('incoherent','uniform','f12_pca','f21_pca');ARMS=('cheap','incoherent','uniform','pca')
def req(ok,message):
    if not ok:raise ValueError(message)
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)

def load_sources():
    """Authenticate selected 643 artifacts before decoding only cheap/heavy feature keys."""
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    req(cfg['schema']=='autorole.widar-projection-quality.v1','quality config')
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as stream:
        for line in stream:
            row=json.loads(line)
            if row['id']==cfg['parent']['id']:
                req(hashlib.sha256(line).hexdigest()==cfg['parent']['index_row_sha256_including_LF'],'indexed parent line including LF');break
        else:raise ValueError('missing indexed operator qualification')
    req(row['raw_result']==cfg['parent']['result'] and row['raw_result_sha256']==cfg['parent']['sha256'],'parent index result')
    indexed={a['path']:a for a in row['artifacts']};bindings=[ev(CONFIG,'frozen eight-fit protocol')]
    def authenticated(path,purpose):
        path=Path(path);rel=str(path.relative_to(ROOT));entry=indexed[rel]
        req(path.stat().st_size==entry['size_bytes'] and sha(path)==entry['sha256'],'indexed artifact '+rel)
        binding=ev(path,purpose);bindings.append(binding);return binding
    reports={}
    for rel in ('review/result.json','prepare/result.json','operators/rep1/result.json','operators/rep2/result.json','calibration/f12/result.json','calibration/f21/result.json'):
        p=SOURCE/rel;authenticated(p,'qualified operator metadata');reports[rel]=load(p)
        req(reports[rel]['complete'],'complete parent '+rel)
    req(reports['review/result.json']['operator_qualified'] and sha(SOURCE/'review/result.json')==cfg['parent']['sha256'],'qualified operator')
    repdata={}
    for rep in (1,2):
        prep=reports['prepare/result.json']['repetitions'][str(rep)];op=reports[f'operators/rep{rep}/result.json']
        req(tuple(op['mode_order'])==MODES and op['repetition']==rep and prep['units']==op['units'],'same ordered source units')
        for entry in (prep['arrays'],op['arrays']):
            bound=authenticated(entry['path'],'only cheap_i32 or heavy_i8 decoded')
            req(bound['sha256']==entry['sha256'] and bound['size_bytes']==entry['size_bytes'],'metadata array binding')
        repdata[rep]=dict(units=prep['units'],operators=op,prepare_array=prep['arrays']['path'],operator_array=op['arrays']['path'])
    calibrations={}
    for fold,rep in (('f12',1),('f21',2)):
        r=reports[f'calibration/{fold}/result.json']
        req(r['fold']==fold and r['training_repetition']==rep and r['training_units']==repdata[rep]['units'],'ownfold projector provenance')
        calibrations[fold]=r
    # All selected JSON and four numeric archives are authenticated above, before any key decode.
    for group in repdata.values():
        with np.load(group.pop('prepare_array'),allow_pickle=False) as z:group['cheap']=z['cheap_i32'].copy()
        with np.load(group.pop('operator_array'),allow_pickle=False) as z:group['heavy']=z['heavy_i8'].copy()
    return dict(config=cfg,repetitions=repdata,calibrations=calibrations,input_bindings=bindings,
                source_keys_decoded=dict(prepare=['cheap_i32'],operators=['heavy_i8']))

def build_rows(cheap_i32,heavy_i8,units,mode_order,fold,arm,split):
    """Use own-fold fixed operator and training prefix rows or assessment endpoint only."""
    req(fold in ('f12','f21') and arm in ARMS and split in ('train','assess'),'fixed fold arm split')
    req(tuple(mode_order)==MODES,'exact operator mode order')
    c=np.asarray(cheap_i32);h=np.asarray(heavy_i8)
    req(c.dtype==np.int32 and c.shape==(12,10,13) and h.dtype==np.int8 and h.shape==(4,12,10,16),'fixed source shapes and dtypes')
    rep=(1 if fold=='f12' else 2);rep=rep if split=='train' else 3-rep
    req(len(units)==12,'twelve source nodes')
    keys=[]
    for m in units:
        req(all(type(m[k]) is int for k in ('gesture','repetition','receiver')),'integer source metadata')
        g,r=m['gesture'],m['receiver']
        req(1<=g<=6 and r in (1,2) and m['repetition']==rep and m['trial_id']==f'g{g:02d}_d{rep:02d}','canonical unit metadata')
        keys.append((g,r))
    req(len(set(keys))==12 and set(keys)=={(g,r) for g in range(1,7) for r in (1,2)},'complete unique gesture receiver roster')
    mode={'incoherent':0,'uniform':1,'pca':2 if fold=='f12' else 3}.get(arm)
    rows=[];y=[];trials=[];reps=[];rx=[];whole=[];ends=[]
    for i,m in enumerate(units):
        X=reference_rows(c[i],None if arm=='cheap' else h[mode,i])['X']
        end=np.arange(4,11,dtype=np.int64)*100000
        if split=='assess':X=X[-1:];end=end[-1:]
        rows.append(X);n=len(X);y.extend([m['gesture']-1]*n);reps.extend([rep]*n);rx.extend([m['receiver']]*n)
        trials.extend([m['trial_id']+'_r'+str(m['receiver'])]*n);whole.extend([m['trial_id']]*n);ends.extend(end.tolist())
    result=dict(X=np.vstack(rows),y=np.asarray(y,np.int64),trials=np.asarray(trials),repetitions=np.asarray(reps,np.int8),
                receivers=np.asarray(rx,np.int8),whole_trials=np.asarray(whole),ends_us=np.asarray(ends,np.int64))
    req(result['X'].shape==((84 if split=='train' else 12),(60 if arm=='cheap' else 124)),'fixed role rows and dimensions')
    return result

def static_rows(group,fold,arm):
    """Compile endpoint dependence from last four windows plus already paid first reference."""
    mode={'incoherent':0,'uniform':1,'pca':2 if fold=='f12' else 3}.get(arm);rows=[]
    for i,c in enumerate(group['cheap']):
        part=c[-4:] if arm=='cheap' else np.concatenate((c[-4:],group['heavy'][mode,i,-4:]),axis=1)
        rows.append(np.concatenate((part.ravel(),c[0,[6,7,8,12]],(c[0,[3,4,5,0]]>0).astype(np.uint8))))
    return np.asarray(rows,np.float64)

def costs(data,fold,arm,dimension,model,q,out):
    groups={};mode={'pca':fold+'_pca'}.get(arm,arm)
    for role,rep in (('TRAIN',1 if fold=='f12' else 2),('ASSESS',2 if fold=='f12' else 1)):
        op=data['repetitions'][rep]['operators'];common=op['common_cost']
        shared={k:common[k] for k in ('captured_prefix_records','logged_prefix_bytes_reference','cheap_header_numeric_fields_reference','named_reference_bytes')}
        groups[role]=dict(repetition=rep,node_trials=12,whole_trials=6,common_reference_counts=shared,
            named_history_bytes=208+(0 if arm=='cheap' else 64),named_reference_bytes=20,
            legacy=dict(heavy_jobs=0,counts={}) if arm=='cheap' else op['costs'][mode]['legacy'],
            static_endpoint=dict(heavy_jobs=0,counts={}) if arm=='cheap' else op['costs'][mode]['static_endpoint'],
            legacy_head_readouts=84,static_endpoint_head_readouts=12,
            heavy_rawbuffer_capacity_reference_bytes=0 if arm=='cheap' else common['rawbuffer_capacity_bytes_reference'],
            heavy_fixed_tables_reference_bytes=0 if arm=='cheap' else common['fixed_tables_bytes'])
    calibration=data['calibrations'][fold]['calibration_cost'] if arm=='pca' else None
    return dict(source_by_role=groups,head_MACs_per_readout=dimension*6,bias_adds_per_readout=6,
        scaler_subtract_divide_clip_and_RNE_per_readout_each=dimension,
        named_reference_bytes=20,coefficient_payload_bytes=960 if arm=='pca' else (8 if arm=='uniform' else 0),
        int8_head_parameter_bytes=q['W'].nbytes+q['bias'].nbytes,head_scale_parameter_bytes=16,
        scaler_float64_bytes=model['mean'].nbytes+model['std'].nbytes,float_model_parameter_bytes=model['cost']['storage_bytes_float64'],
        host_C_executable_bytes=(out/'int8_head').stat().st_size,
        offline_projection_calibration_reference_cost=calibration,projection_artifact_reused_from643=arm=='pca',
        calibration_cache_reuse_is_not_zero_standalone_calibration_cost=True,reference_counts_not_measured_CPU_or_minimum_work=True,
        unknown=['physical acquisition','userspace availability','radio energy','physical CPU cycles and latency','MCU peak RAM','actor handover','end-to-end int8'])

def fit(data,fold,arm,out):
    cfg=data['config'];tr=cfg['folds'][fold]['train_repetition'];ar=3-tr
    a=build_rows(data['repetitions'][tr]['cheap'],data['repetitions'][tr]['heavy'],data['repetitions'][tr]['units'],MODES,fold,arm,'train')
    b=build_rows(data['repetitions'][ar]['cheap'],data['repetitions'][ar]['heavy'],data['repetitions'][ar]['units'],MODES,fold,arm,'assess')
    X=np.vstack((a['X'],b['X']));y=np.concatenate((a['y'],b['y']));mask=np.arange(96)<84
    opts={k:cfg['models'][k] for k in ('ridge','maxiter','maxfun','gtol','ftol')}
    model=fit_convex(a['X'],a['y'],basis='linear',n_classes=6,**opts)
    write_exclusive_json(out/'optimization.json',plain({k:v for k,v in model.items() if k not in ('theta','mean','std','scaler','centers','width')}))
    np.savez_compressed(out/'float_model.npz',theta=model['theta'],mean=model['mean'],std=model['std'],class_weights=model['class_weights'])
    req(model['success'] and model['gap_upper_bound']<=1e-8,'optimizer gate; diagnostic retained')
    req(np.array_equal(model['mean'],a['X'].mean(0)) and np.array_equal(model['std'],np.maximum(a['X'].std(0),1e-6)),'training-only scaler')
    q=quantize_head(model['theta'],n_classes=6);phi=np.clip((X-model['mean'])/model['std'],-6,6)/6
    qx=quantize_input(phi);acc=accumulate(q,qx);pfloat=predict_proba(model,X);pint8=softmax(dequantize_logits(q,acc))
    static=static_rows(data['repetitions'][ar],fold,arm);sq=quantize_input(np.clip((static-model['mean'])/model['std'],-6,6)/6);sa=accumulate(q,sq)
    req(np.array_equal(static,b['X']) and np.array_equal(sq,qx[~mask]) and np.array_equal(sa,acc[~mask]),'static last4 onehead endpoint parity')
    np.savez_compressed(out/'quantized_model.npz',W=q['W'],bias=q['bias'],input_scale=q['input_scale'],weight_scale=q['weight_scale'])
    (out/'qx.bin').write_bytes(qx.tobytes());write_c_header(q,out/'model.h')
    head,_=repository_state(ROOT);(out/'kernel.c').write_bytes(committed_bytes(ROOT/'src/autorole/models/int8_head.c',ROOT,head))
    execute(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(out),str(out/'kernel.c'),'-o',str(out/'int8_head')],out/'compile.json')
    execute([str(out/'int8_head'),str(out/'qx.bin'),str(out/'cacc.bin')],out/'execute.json')
    req((out/'cacc.bin').read_bytes()==acc.astype('<i4').tobytes(),'all C accumulator bytes exact')
    arrays=dict(rawX=X,labels=y,qx=qx,acc=acc,pfloat=pfloat,pint8=pint8,static_qx=sq,static_acc=sa)
    for key,src in (('trials','trials'),('repetitions','repetitions'),('receivers','receivers'),('whole_trials','whole_trials'),('window_ends_us','ends_us')):
        arrays[key]=np.concatenate((a[src],b[src]))
    np.savez_compressed(out/'arrays.npz',**arrays);metrics={}
    for role,ix in (('TRAIN',mask),('ASSESS',~mask)):
        metrics[role]={kind:score(y[ix],p[ix],arrays['trials'][ix]) for kind,p in (('float',pfloat),('int8',pint8),('uniform',np.full_like(pfloat,1/6)))}
        metrics[role]['per_receiver']={str(r):{kind:score(y[ix&(arrays['receivers']==r)],p[ix&(arrays['receivers']==r)],arrays['trials'][ix&(arrays['receivers']==r)])
            for kind,p in (('float',pfloat),('int8',pint8))} for r in (1,2)}
    assess=metrics['ASSESS'];nll=assess['int8']['trial_NLL_nats']-assess['float']['trial_NLL_nats'];f1=assess['float']['macroF1']-assess['int8']['macroF1']
    return dict(case=fold+'_'+arm,fold=fold,arm=arm,dimension=X.shape[1],train_rows=84,assess_rows=12,train_repetition=tr,assess_repetition=ar,
        optimization_gate=True,gap_upper_bound=model['gap_upper_bound'],C_accumulator_parity=True,static_endpoint_parity=True,
        int8_guard=dict(NLL_increase_nats=nll,macroF1_loss=f1,passed=bool(nll<=.01 and f1<=.01)),metrics=metrics,
        costs=costs(data,fold,arm,X.shape[1],model,q,out),input_bindings=data['input_bindings'],source_keys_decoded=data['source_keys_decoded'],
        classifier_fits=1,scope='Consumed FIT exploratory matched prefix training; no640rescue, actor, novelty, independent confirmation or physical cost claim.')

def review(cfg):
    folds={};bindings=[];guards=[]
    for fold in ('f12','f21'):
        results={}
        for arm in ARMS:
            p=BASE/f'fits/{fold}_{arm}/result.json';r=load(p)
            req(r['complete'] and r['config']['sha256']==sha(CONFIG) and r['case']==fold+'_'+arm,'complete fixed fit')
            req(r['optimization_gate'] and r['C_accumulator_parity'] and r['static_endpoint_parity'],'fit numerical guards')
            results[arm]=r;guards.append(r['int8_guard']['passed']);bindings.append(ev(p,'new matched fit'))
        arms={a:r['metrics']['ASSESS']['int8'] for a,r in results.items()};pca=arms['pca'];contrasts={};flags={}
        flags['PCA_macroF1']=pca['macroF1']>=.4
        for arm in ARMS[:-1]:
            c=arms[arm];gain=c['trial_NLL_nats']-pca['trial_NLL_nats'];loss=c['macroF1']-pca['macroF1'];pairs=[]
            ids=sorted({t.rsplit('_r',1)[0] for t in pca['per_node_trial']})
            req(len(ids)==6 and set(c['per_node_trial'])==set(pca['per_node_trial']),'all paired whole trials')
            for t in ids:
                cn=float(np.mean([c['per_node_trial'][t+'_r'+str(r)]['NLL_nats'] for r in (1,2)]))
                pn=float(np.mean([pca['per_node_trial'][t+'_r'+str(r)]['NLL_nats'] for r in (1,2)]))
                pairs.append(dict(whole_trial=t,control_NLL_nats=cn,pca_NLL_nats=pn,gain_nats=cn-pn))
            req(abs(np.mean([p['gain_nats'] for p in pairs])-gain)<=1e-12,'paired mean equals main contrast')
            contrasts[arm]=dict(NLL_gain_nats=gain,macroF1_loss=loss,paired_whole_trials=pairs)
            flags[arm+'_NLL_gain']=gain>=.05;flags[arm+'_F1_loss']=loss<=.02
        folds[fold]=dict(arms=arms,contrasts=contrasts,flags=flags)
    guard=all(guards);support=guard and all(all(x['flags'].values()) for x in folds.values())
    return dict(folds=folds,all8_int8_guard=guard,primary_support=support,input_bindings=bindings,classifier_fits=8,
        decision='EXPLORATORY_SUPPORT_ONLY_SEPARATE_DEVELOPMENT_JUSTIFICATION_REQUIRED' if support else 'CLOSE_THIS_COHERENT_PROJECTION_QUALITY_OPPORTUNITY_NO_RESCUE',
        assessment_node_trials_per_fold=12,assessment_whole_trials_per_fold=6,independent_population_confirmation=False,publication_goal_ACTIVE=True,
        limitations='Same consumed12wholetrials onecontext, no populationCI ornewheldout; newmatchedtraining differsfrom640; uniformsuccess cannotreplacefailedPCA.')

def main():
    ap=argparse.ArgumentParser(description=__doc__);sub=ap.add_subparsers(dest='stage',required=True)
    p=sub.add_parser('fit');p.add_argument('fold',choices=('f12','f21'));p.add_argument('arm',choices=ARMS);sub.add_parser('review');a=ap.parse_args()
    rel=f'fits/{a.fold}_{a.arm}' if a.stage=='fit' else 'review';out=BASE/rel;out.mkdir(parents=True,exist_ok=False)
    head,dirty=repository_state(ROOT);start=time.monotonic();r=dict(schema='autorole.widar-projection-quality-result.v1',complete=False,
        provenance=dict(commit=head,git_status=dirty.splitlines()),config=ev(CONFIG,'frozen matched quality protocol'),new_network_requests=0,
        new_raw_CSI_decodes=0,old_classifier_parameter_archives_opened=0,original_DEV_or_challenge_NPZ_opened=0)
    try:
        if a.stage=='fit':r.update(fit(load_sources(),a.fold,a.arm,out))
        else:
            cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head));r.update(review(cfg))
        r['complete']=True
    except Exception as error:r['terminal_error']=type(error).__name__+': '+str(error)
    r['elapsed_seconds']=time.monotonic()-start;r['artifacts']=[ev(p,'matched quality artifact') for p in sorted(out.iterdir()) if p.is_file()]
    req(sum(x['size_bytes'] for x in r['artifacts'])+len(json.dumps(plain(r)))<=8<<20,'derived output cap')
    write_exclusive_json(out/'result.json',plain(r));print(json.dumps({k:r.get(k) for k in ('complete','case','int8_guard','primary_support','terminal_error')}))
    return 0 if r['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
