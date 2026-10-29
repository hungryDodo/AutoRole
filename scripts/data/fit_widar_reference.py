#!/usr/bin/env python3
"""Fixed FIT-only crossfit of matched reference-aware raw and centered headers."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import yaml
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.models.int8_linear import accumulate,dequantize_logits,quantize_head,quantize_input,write_c_header
from autorole.models.widar_perception import score
from autorole.models.widar_reference import reference_rows,center_from_raw
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
from diagnose_widar_fit import load_fit_inputs
from fit_widar_perception import plain,softmax,execute
ROOT=Path(__file__).resolve().parents[2];CONFIG=ROOT/'configs/tasks/widar_header_reference_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/widar_header_reference_v1'
def require(ok,message):
    if not ok:raise ValueError(message)
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)
def load_reference_inputs():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    require(cfg['schema']=='autorole.widar-header-reference.v1','reference config')
    found=False
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as stream:
        for line in stream:
            row=json.loads(line)
            if row['id']==cfg['parent']['id']:
                require(hashlib.sha256(line.rstrip(b'\n')).hexdigest()==cfg['parent']['index_row_sha256'],'parent diagnosis index row')
                require(row['raw_result']==cfg['parent']['result'] and row['raw_result_sha256']==cfg['parent']['result_sha256'],'parent diagnosis result')
                found=True;break
    require(found,'indexed parent diagnosis')
    parent=ROOT/cfg['parent']['result'];require(ev(parent,'parent')['sha256']==cfg['parent']['result_sha256'],'diagnosis SHA')
    inputs=load_fit_inputs(load_models=False,source_keys=cfg['source']['allowed_NPZ_keys'])
    require(inputs['models']=={} and len(inputs['units'])==24,'only source FIT arrays, no pooled models')
    prepare=next(a for a in inputs['input_bindings'] if a['purpose']=='parent cohort metadata only')
    metadata=json.loads(Path(prepare['path']).read_text())
    work={(m['gesture'],m['repetition'],m['receiver']):m['work'] for m in metadata['members'] if m['split']=='FIT'}
    require(len(work)==24,'FIT cost metadata')
    return dict(config=cfg,units=inputs['units'],source_work=work,
                input_bindings=[ev(CONFIG,'frozen matched-reference crossfit'),ev(parent,'parent FIT diagnosis')]+inputs['input_bindings'])
def feature_matrices(inputs,profile,arm):
    require(profile in ('cheap','full') and arm in ('raw','centered'),'fixed profiles and arms')
    X=[];raw=[];compiled=[];labels=[];repetitions=[];receivers=[];trials=[];ends=[];unit_index=[];references=[];flags=[];unitcost=[]
    for i,u in enumerate(inputs['units']):
        m=u['meta'];z=u['arrays'];heavy=z['heavy_i8'] if profile=='full' else None
        r=reference_rows(z['cheap_i32'],heavy)
        actual=reference_rows(z['cheap_i32'],heavy,centered=True) if arm=='centered' else r
        c=center_from_raw(r['X'],profile=profile) if arm=='centered' else r['X'].copy()
        require(np.array_equal(c,actual['X']),'compiled candidate/identity feature parity')
        X.append(actual['X']);raw.append(r['X']);compiled.append(c);n=len(c)
        labels.extend([m['gesture']-1]*n);repetitions.extend([m['repetition']]*n);receivers.extend([m['receiver']]*n)
        trials.extend([m['trial_id']+'_r'+str(m['receiver'])]*n);ends.extend(z['window_ends_us'][3:].tolist());unit_index.extend([i]*n)
        references.append(r['reference_values']);flags.append(r['reference_valid'])
        unitcost.append(dict(**m,readouts=n,stream_centering_subtractions=actual['centering_subtractions'],
                             actual_host_direct_subtractions=actual['host_reconstruction_subtractions'],
                             actual_host_compiled_subtractions=actual['host_reconstruction_subtractions'] if arm=='centered' else 0))
    arrays=dict(rawX=np.vstack(X),rawReferenceX=np.vstack(raw),compiledX=np.vstack(compiled),
                labels=np.asarray(labels,np.int64),repetitions=np.asarray(repetitions,np.int8),
                receivers=np.asarray(receivers,np.int8),trials=np.asarray(trials),window_ends_us=np.asarray(ends,np.int64),
                row_unit=np.asarray(unit_index,np.int32),reference_values=np.stack(references),reference_valid=np.stack(flags))
    require(arrays['rawX'].shape==(366,inputs['config']['representation']['profiles'][profile]),'fixed reference feature shape')
    return arrays,unitcost
def fit_training_repetition(X,y,repetitions,train_repetition,options):
    require(train_repetition in (1,2) and set(np.unique(repetitions))=={1,2},'two declared repetitions')
    ix=repetitions==train_repetition
    return fit_convex(X[ix],y[ix],basis='linear',n_classes=6,**options)
def costs(inputs,profile,arm,dimension,unitcost,trainrep,out,model,q):
    groups={}
    for role,rep in [('TRAIN',trainrep),('ASSESS',3-trainrep)]:
        units=[u for u in unitcost if u['repetition']==rep]
        work=[inputs['source_work'][(u['gesture'],u['repetition'],u['receiver'])] for u in units]
        full=profile=='full'
        groups[role]=dict(node_trials=12,whole_trials=6,records=sum(w['observed_logged_records'] for w in work),
            logged_bytes=sum(w['logged_bytes'] for w in work),initial_records=sum(w['initial_record_count'] for w in work),
            terminal_partialwindow_records=sum(w['terminal_partialwindow_records'] for w in work),
            cheap_numeric_header_field_reads=sum(w['cheap_numeric_header_field_reads'] for w in work),
            closed_windows=sum(u['windows'] for u in units),readouts=sum(u['readouts'] for u in units),
            warmup_closed_windows=36,heavy_jobs=sum(w['heavy_jobs'] for w in work) if full else 0,
            heavy_decode_calls=sum(w['heavy_counts']['packet_decode_calls'] for w in work) if full else 0,
            seed_redecodes=sum(w['seed_redecode_calls'] for w in work) if full else 0,
            FFT_transforms=sum(w['heavy_counts']['FFT_transforms'] for w in work) if full else 0,
            FFT_API_invocations=sum(w['heavy_counts']['FFT_API_invocations'] for w in work) if full else 0,
            proposed_stream_centering_subtractions=sum(u['stream_centering_subtractions'] for u in units),
            actual_host_direct_reconstruction_subtractions=sum(u['actual_host_direct_subtractions'] for u in units),
            actual_host_compiled_reconstruction_subtractions=sum(u['actual_host_compiled_subtractions'] for u in units))
    return dict(source_by_role=groups,named_reference_state_bytes=20,reference_value_copies_once_per_trial=4,
        reference_validity_checks_once_per_trial=4,reference_tail_input_dimensions=8,
        named_recent_history_bytes=208+(64 if profile=='full' else 0),named_history_plus_reference_bytes=228+(64 if profile=='full' else 0),
        head_MACs_per_readout=dimension*6,bias_adds_per_readout=6,scaler_dimensions=dimension,
        scaler_subtract_divide_clip_and_RNE_per_readout_each=dimension,
        head_parameter_bytes=q['W'].nbytes+q['bias'].nbytes,scale_parameter_bytes=16,
        scaler_float64_bytes=model['mean'].nbytes+model['std'].nbytes,
        float_model_parameter_bytes=model['cost']['storage_bytes_float64'],host_C_executable_bytes=(out/'int8_head').stat().st_size,
        proposed_streaming_counts_are_not_actual_host_reconstruction=True,
        unknown_components=['physical acquisition','userspace availability','radio energy','MCU peakRAM','physical cycles/latency','actor/handover'])
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('profile',choices=('cheap','full'))
    ap.add_argument('arm',choices=('raw','centered'));ap.add_argument('fold',choices=('f12','f21'));a=ap.parse_args()
    name=a.fold+'_'+a.profile+'_'+a.arm;out=BASE/'fits'/name;out.mkdir(parents=True,exist_ok=False)
    head,dirty=repository_state(ROOT);start=time.monotonic()
    result=dict(schema='autorole.widar-header-reference-fit.v1',complete=False,case=name,profile=a.profile,arm=a.arm,fold=a.fold,
                provenance=dict(commit=head,git_status=dirty.splitlines()),original_DEV_numeric_files_opened=0,old_pooled_models_loaded=0,new_network_requests=0)
    try:
        inputs=load_reference_inputs();cfg=inputs['config'];arrays,unitcost=feature_matrices(inputs,a.profile,a.arm)
        X=arrays['rawX'];y=arrays['labels'];rep=arrays['repetitions'];trainrep=cfg['folds'][a.fold]['train_repetition'];fit=rep==trainrep
        opts={k:cfg['models'][k] for k in ('ridge','maxiter','maxfun','gtol','ftol')}
        model=fit_training_repetition(X,y,rep,trainrep,opts)
        diagnostics={k:v for k,v in model.items() if k not in ('theta','mean','std','scaler','centers','width')}
        write_exclusive_json(out/'optimization.json',plain(diagnostics))
        np.savez_compressed(out/'float_model.npz',theta=model['theta'],mean=model['mean'],std=model['std'],class_weights=model['class_weights'])
        result['optimization_gate']=bool(model['success'] and model['gap_upper_bound']<=1e-8)
        require(result['optimization_gate'],'optimizer gate failed; diagnostics retained')
        require(np.array_equal(model['mean'],X[fit].mean(0)) and np.array_equal(model['std'],np.maximum(X[fit].std(0),1e-6)),'fold TRAIN-only scaler')
        q=quantize_head(model['theta'],n_classes=6);phi=np.clip((X-model['mean'])/model['std'],-6,6)/6
        qx=quantize_input(phi);acc=accumulate(q,qx);pfloat=predict_proba(model,X);pint8=softmax(dequantize_logits(q,acc))
        cq=quantize_input(np.clip((arrays['compiledX']-model['mean'])/model['std'],-6,6)/6);cacc=accumulate(q,cq)
        require(np.array_equal(cq,qx) and np.array_equal(cacc,acc) and np.array_equal(cacc.argmax(1),acc.argmax(1)),'compiled centered/identity qinput accumulator parity')
        np.savez_compressed(out/'quantized_model.npz',W=q['W'],bias=q['bias'],input_scale=q['input_scale'],weight_scale=q['weight_scale'])
        (out/'qx.bin').write_bytes(qx.tobytes());write_c_header(q,out/'model.h')
        (out/'kernel.c').write_bytes(committed_bytes(ROOT/'src/autorole/models/int8_head.c',ROOT,head))
        execute(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(out),str(out/'kernel.c'),'-o',str(out/'int8_head')],out/'compile.json')
        execute([str(out/'int8_head'),str(out/'qx.bin'),str(out/'cacc.bin')],out/'execute.json')
        require((out/'cacc.bin').read_bytes()==acc.astype('<i4').tobytes(),'C accumulator bytes exact')
        arrays.update(qx=qx,acc=acc,compiled_qx=cq,compiled_acc=cacc,pfloat=pfloat,pint8=pint8)
        np.savez_compressed(out/'arrays.npz',**arrays)
        metrics={}
        for role,mask in [('TRAIN',fit),('ASSESS',~fit)]:
            metrics[role]={kind:score(y[mask],p[mask],arrays['trials'][mask]) for kind,p in [('float',pfloat),('int8',pint8),('uniform',np.full_like(pfloat,1/6))]}
            metrics[role]['per_receiver']={str(r):{kind:score(y[mask&(arrays['receivers']==r)],p[mask&(arrays['receivers']==r)],arrays['trials'][mask&(arrays['receivers']==r)])
                for kind,p in [('float',pfloat),('int8',pint8)]} for r in (1,2)}
            require(metrics[role]['int8']['node_trials']==12,'fixed12node-trial role denominator')
        nll=metrics['ASSESS']['int8']['trial_NLL_nats']-metrics['ASSESS']['float']['trial_NLL_nats']
        f1=metrics['ASSESS']['float']['macroF1']-metrics['ASSESS']['int8']['macroF1'];g=cfg['evaluation']['all8_int8_guards']
        result.update(complete=True,dimension=X.shape[1],train_repetition=trainrep,assess_repetition=3-trainrep,
            train_rows=int(fit.sum()),assess_rows=int((~fit).sum()),gap_upper_bound=model['gap_upper_bound'],
            C_accumulator_parity=True,compiled_candidate_or_identity_parity=True,
            int8_guard=dict(NLL_increase_nats=nll,macroF1_loss=f1,passed=bool(nll<=g['maximum_NLL_increase_vs_float_nats'] and f1<=g['maximum_macroF1_loss_vs_float'])),
            metrics=metrics,costs=costs(inputs,a.profile,a.arm,X.shape[1],unitcost,trainrep,out,model,q),
            unit_costs=unitcost,input_bindings=inputs['input_bindings'],
            scope='Consumed FIT development crossfit; integer affine head only; conditional centering changes scaling/regularization, not proof of additive offsets, roles or636failurecause.')
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result['elapsed_seconds']=time.monotonic()-start;result['artifacts']=[ev(p,'reference crossfit artifact') for p in sorted(out.iterdir()) if p.is_file()]
    require(sum(p['size_bytes'] for p in result['artifacts'])+len(json.dumps(plain(result)))<=8<<20,'derived output cap')
    write_exclusive_json(out/'result.json',plain(result));print(json.dumps({k:result.get(k) for k in ('complete','case','gap_upper_bound','int8_guard','terminal_error')}))
    return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
