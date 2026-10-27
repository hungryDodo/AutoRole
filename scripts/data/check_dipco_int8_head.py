#!/usr/bin/env python3
"""Compile shared integer classifier cores on the host; float frontends remain."""
from __future__ import annotations
import hashlib,json,resource,shutil,subprocess,sys,time
from pathlib import Path
import numpy as np
import yaml
import audit_dipco_acoustic_proxy as sources
import evaluate_dipco_convex_check as old_eval
import run_dipco_base_pilot as quality_parent
from autorole.models.int8_linear import accumulate,quantize_head,quantize_input,write_c_header
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=sources.ROOT;CONFIG=ROOT/'configs/tasks/dipco_int8_head_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_int8_head_v1'
MODULES=tuple(dict.fromkeys((*sources.MODULES,*old_eval.EVALUATION_MODULES,'src/autorole/models/int8_linear.py','src/autorole/models/int8_head.c','scripts/data/check_dipco_int8_head.py')))


def require(value,message):
    if not value:raise ValueError(message)


def cheap(paths,offset=0):
    columns=[]
    for path in paths:
        x=np.fromfile(path,dtype='<i2',offset=offset).reshape(180,16000)
        columns.append(np.column_stack((np.log1p(np.sqrt(np.mean(x.astype(np.float64)**2,axis=1))),np.mean(np.signbit(x[:,:-1])!=np.signbit(x[:,1:]),axis=1))))
    return np.stack(columns,axis=1)


def features():
    prefix=ROOT/'outputs/p1r_activity/dipco_signal_prefix_v1';tail=ROOT/'outputs/p1r_activity/dipco_fit_extension_v1';dev=ROOT/'outputs/p1r_activity/dipco_convex_check_v1'
    bands=[]
    for folder in (prefix,tail):
        with np.load(folder/'audit/diagnostic.npz',allow_pickle=False) as data:bands.append(data['features'].copy())
    fit_band=np.concatenate(bands);fit_cheap=np.concatenate([cheap([folder/n/'pcm.bin' for n in sources.NODES]) for folder in (prefix,tail)])
    dev_band,dev_cheap=old_eval._features(dev/'audit/diagnostic.npz',[dev/n/'prefix.wav' for n in sources.NODES])
    return {'band_linear':(fit_band,dev_band),'cheap_rbf':(fit_cheap,dev_cheap)}


def head_features(raw,parameters,basis):
    prepared=np.clip((raw.reshape(-1,len(parameters['mean']))-parameters['mean'])/parameters['std'],-6,6)/6
    if basis=='linear':return prepared
    width=float(parameters['width'])
    return np.exp(-np.sum((prepared[:,None,:]-parameters['centers'][None,:,:])**2,axis=2)/(2.0*width*width))


def posterior(phi,theta):
    logits=np.column_stack((phi,np.ones(len(phi))))@theta;logits-=logits.max(1,keepdims=True)
    values=np.exp(logits);return(values/values.sum(1,keepdims=True)).astype(np.float32)


def execute(command,record):
    start=time.monotonic();run=subprocess.run(command,cwd=ROOT,capture_output=True,text=True,timeout=8)
    result={'command':command,'returncode':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'elapsed_seconds':time.monotonic()-start}
    with record.open('x') as handle:json.dump(result,handle,sort_keys=True,indent=2)
    require(run.returncode==0,'host compiler or integer executable failure; output retained')
    return result


def main():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.int8-head.v1' and cfg['status']=='frozen_host_classifier_head_feasibility_not_end_to_end_INT8','frozen INT8 head feasibility')
    out=sources.headers.metadata.output_guard(BASE/'check');out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'schema':'autorole.dipco.int8-head-result.v1','complete':False,'head_core_only':True,'end_to_end_INT8_or_embedded_deployment_claim':False,
            'old_599_joint_gate_passed':False,'joint_policy_role_clock_or_energy_claim':False,'new_source_GETs':0,
            'provenance':{'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),
                          'argv':sys.argv,'python':sys.version,'numpy':np.__version__,
                          'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}}
    try:
        sources.headers.metadata.archive.establish_resources();report['resources']=sources.headers.metadata.archive.resource_gate()
        parents,bindings=sources.authenticate_reports(cfg['source']['reports']);report['input_bindings']=bindings
        require(parents['local_replay']['all_own_labels_match_old_benchmark'] and parents['local_replay']['old_599_joint_gate_remains_false'],'verified conditional local source')
        require([m['profile'] for m in parents['local_fit']['models']]==cfg['quantization']['profiles'],'both fixed classifier profiles required')
        compiler=shutil.which(cfg['compiler']['executable']);require(compiler is not None,'existing host compiler required')
        version=subprocess.run([compiler,'--version'],capture_output=True,text=True,timeout=3);require(version.returncode==0,'compiler version capture')
        report['compiler_version']=version.stdout;report['compiler_executable']=compiler
        local=ROOT/'outputs/p1r_activity/dipco_local_timeline_v1';matrices=features();ready=[]
        with np.load(local/'prepare/own_targets_private.npz',allow_pickle=False) as labels:fit_y=labels['S02_targets'].copy();dev_y=labels['S04_targets'].copy()
        for row in parents['local_fit']['models']:
            name=row['profile'];rawfit,rawdev=matrices[name]
            with np.load(row['artifact']['path'],allow_pickle=False) as model:
                theta=model['theta'].copy();parameters={k:model[k].copy() for k in ('mean','std')}
                if row['basis']=='rbf':parameters.update(centers=model['centers'].copy(),width=model['width'].copy())
                savedfit=model['FIT_wire_posteriors'].copy()
            fit_phi=head_features(rawfit,parameters,row['basis']);dev_phi=head_features(rawdev,parameters,row['basis'])
            require(fit_phi.shape==(1080,cfg['quantization']['dimensions'][name]) and dev_phi.shape==(540,fit_phi.shape[1]),'frozen head dimensions')
            require(np.array_equal(posterior(fit_phi,theta).reshape(360,3,3),savedfit),'float FIT reference exact before quantization')
            with np.load(local/'evaluate/predictions_private.npz',allow_pickle=False) as saved:
                devpost=saved[name+'_posteriors_float32'].copy()
            require(np.array_equal(posterior(dev_phi,theta).reshape(180,3,3),devpost),'float DEV reference exact before quantization')
            ready.append((row,theta,parameters,fit_phi,dev_phi,savedfit.argmax(2),devpost.argmax(2)))
        rows=[];quality_limit=cfg['analysis']['maximum_mean_macroF1_loss']
        for row,theta,parameters,fit_phi,dev_phi,float_fit_pred,float_dev_pred in ready:
            name=row['profile'];folder=out/name;folder.mkdir(exist_ok=False)
            model=quantize_head(theta);require(model['input_scale']==cfg['quantization']['input_scale'],'fixed input scale')
            phi=np.concatenate((fit_phi,dev_phi));qx=quantize_input(phi,model['input_scale']);reference=accumulate(model,qx)
            with (folder/'input_int8.bin').open('xb') as handle:handle.write(qx.tobytes(order='C'))
            write_c_header(model,folder/'model.h')
            with (folder/'kernel.c').open('xb') as handle:handle.write(committed_bytes(ROOT/cfg['compiler']['source'],ROOT,head))
            binary=folder/'int8_head';command=[compiler,*cfg['compiler']['flags'],'-I',str(folder),str(folder/'kernel.c'),'-o',str(binary)]
            execute(command,folder/'compile.json');execute([str(binary),str(folder/'input_int8.bin'),str(folder/'C_accumulators_le_i32.bin')],folder/'execute.json')
            cbytes=(folder/'C_accumulators_le_i32.bin').read_bytes();require(cbytes==reference.astype('<i4').tobytes(),'every C accumulator exact')
            cacc=np.frombuffer(cbytes,dtype='<i4').reshape(1620,3);prediction=cacc.argmax(1).astype(np.uint8)
            require(np.array_equal(prediction,reference.argmax(1)),'integer C and NumPy predictions exact')
            fit_pred=prediction[:1080].reshape(360,3);dev_pred=prediction[1080:].reshape(180,3)
            quality=[quality_parent.quality(dev_y[:,n],dev_pred[:,n]) for n in range(3)]
            mean_f1=float(np.mean([v['macroF1'] for v in quality]));float_f1=parents['local_evaluation']['models'][name]['mean_node_macroF1'];loss=float_f1-mean_f1
            state={k:model[k] for k in ('W','bias','input_scale','weight_scale')};state.update(parameters)
            np.savez_compressed(folder/'encoded_model.npz',**state)
            np.savez_compressed(folder/'reference_and_predictions.npz',accumulators=reference,FIT_predictions=fit_pred,DEV_predictions=dev_pred)
            bounds=np.abs(model['bias'].astype(np.int64))+127*np.abs(model['W'].astype(np.int64)).sum(0)
            rows.append({'profile':name,'dimension':model['dimension'],'C_rows':1620,'C_accumulator_values':4860,'C_integer_parity':True,
                         'float_reference_posteriors_exact':True,'per_output_abs_accumulator_bound':bounds.tolist(),'weight_scale':model['weight_scale'],'input_scale':model['input_scale'],
                         'FIT_class_disagreements':int(np.count_nonzero(fit_pred!=float_fit_pred)),'DEV_class_disagreements':int(np.count_nonzero(dev_pred!=float_dev_pred)),
                         'int8_DEV_per_node_quality':quality,'int8_DEV_per_node_class2_recall':[q['confusion'][2][2]/sum(q['confusion'][2]) for q in quality],
                         'float_DEV_mean_node_macroF1':float_f1,'int8_DEV_mean_node_macroF1':mean_f1,'mean_macroF1_loss_float_minus_int8':loss,
                         'quality_preserved':bool(loss<=quality_limit),'integer_head_MACs_excluding_bias':model['dimension']*3,'bias_adds':3,
                         'encoded_parameter_array_bytes':sum(np.asarray(v).nbytes for v in state.values()),
                         'encoded_head_W_bias_bytes':model['W'].nbytes+model['bias'].nbytes,
                         'unchanged_float_preprocessing':{'normalizer_dimensions':len(parameters['mean']),
                            'frontend':'32bandpowerFFT_length16000_then_log1p' if name=='band_linear' else '16000sample_RMS_log1p_and15999_ZCR_comparisons',
                            'approx_scalar_FFT_operations_per_node_window':1120000 if name=='band_linear' else 0,
                            'RBF_operations':row['diagnostic']['cost']['rbf_feature_operations'],'integer_frontend_claim':False},
                         'storage_scope':'parameter array payload only; not physical RAM, flash, executable size or frontend workspace'})
        report.update(complete=True,models=rows,feasibility_screen=all(r['C_integer_parity'] and r['float_reference_posteriors_exact'] and r['quality_preserved'] for r in rows),
                      input_rows_per_profile={'FIT_correlated_rows':1080,'consumedDEV_correlated_rows':540,'FIT_unique_ticks':360,'DEV_unique_ticks':180},
                      interpretation='Host INT8 classifier cores only. Frontend/scalers/RBF and scoring remain float; no end-to-end INT8, physical clock, joint policy, role, device latency or energy claim.')
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    files=[p for p in sorted(out.rglob('*')) if p.is_file()]
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,child_peak_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='host_INT8_core_build_and_numeric_evidence') for p in files])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();require(len(body)+sum(p.stat().st_size for p in files)<=8<<20,'stage output cap')
    sources.headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({k:report.get(k) for k in ('complete','feasibility_screen','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
