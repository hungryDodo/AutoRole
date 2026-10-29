#!/usr/bin/env python3
"""Frozen six-class FIT-only convex heads and exact host C int8 parity."""
from __future__ import annotations
import argparse,json,subprocess,sys,time
from pathlib import Path
import numpy as np
import yaml
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.models.int8_linear import accumulate,dequantize_logits,quantize_head,quantize_input,write_c_header
from autorole.models.widar_perception import history_rows,history_metadata,score
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/widar_perception_pilot_v1'
CONFIG=ROOT/'configs/tasks/widar_perception_pilot_v1.yaml'

def require(ok,message):
    if not ok:raise ValueError(message)
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    if isinstance(x,np.generic):return x.item()
    return x
def softmax(logits):
    p=np.exp(logits-logits.max(1,keepdims=True));return p/p.sum(1,keepdims=True)
def authenticate_members(manifest):
    require(manifest.get('complete') is True and len(manifest['members'])==48,'complete manifest48')
    members=manifest['members'];keys=[(m['gesture'],m['repetition'],m['receiver']) for m in members]
    require(len(set(keys))==48 and set(keys)=={(g,d,r) for g in range(1,7) for d in range(1,5) for r in (1,2)},'exact fixed cohort')
    for m in members:
        g,d,r=m['gesture'],m['repetition'],m['receiver']
        require(m['trial_id']==f'g{g:02d}_d{d:02d}' and m['split']==('FIT' if d in (1,2) else 'DEV'),'wholetrial frozen split')
        require(m['complete'] and m['full_DEFLATE_EOF_size_CRC'] and m['windows']>=4,'complete causal member')
        a=m['arrays'];p=Path(a['path']);actual=ev(p,'array identity before numeric read')
        require(actual['size_bytes']==a['size_bytes'] and actual['sha256']==a['sha256'],'array identity')
    return members
def fit_only(X,y,splits,options):
    require(set(np.unique(splits))=={'FIT','DEV'},'both explicit splits')
    fit=splits=='FIT'
    return fit_convex(X[fit],y[fit],basis='linear',n_classes=6,**options)
def execute(command,path):
    start=time.monotonic()
    r=subprocess.run(command,capture_output=True,text=True,timeout=8)
    write_exclusive_json(path,dict(command=command,returncode=r.returncode,stdout=r.stdout,stderr=r.stderr,elapsed_seconds=time.monotonic()-start))
    require(r.returncode==0,'C compiler/kernel failure retained')
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('profile',choices=('cheap','full'));args=ap.parse_args()
    out=BASE/'fit'/args.profile;out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    head,dirty=repository_state(ROOT)
    result=dict(schema='autorole.widar-perception-fit.v1',complete=False,profile=args.profile,
                provenance=dict(commit=head,git_status=dirty.splitlines(),argv=sys.argv))
    try:
        raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw);prep=BASE/'prepare/result.json'
        manifest=json.loads(prep.read_text());require(manifest['config']['sha256']==ev(CONFIG,'config')['sha256'],'prepare same config')
        members=authenticate_members(manifest);X=[];labels=[];splits=[];trials=[];receivers=[];ends=[]
        for m in members:
            with np.load(m['arrays']['path'],allow_pickle=False) as z:
                cheap=z['cheap_i32'];heavy=z['heavy_i8']
                require(cheap.dtype==np.int32 and heavy.dtype==np.int8 and cheap.shape==(m['windows'],13) and heavy.shape==(m['windows'],16),'feature types and shape')
                x=history_rows(cheap,heavy if args.profile=='full' else None)
                endpoint=history_metadata(z['window_ends_us'])
            X.append(x);labels.extend([m['gesture']-1]*len(x));splits.extend([m['split']]*len(x))
            trials.extend([m['trial_id']+'_r'+str(m['receiver'])]*len(x));receivers.extend([m['receiver']]*len(x));ends.extend(endpoint.tolist())
        X=np.vstack(X);y=np.asarray(labels,np.int64);splits=np.asarray(splits);trials=np.asarray(trials);receivers=np.asarray(receivers,np.int8)
        expected=cfg['models']['profiles'][args.profile]['dimension'];require(X.shape[1]==expected,'fixed profile dimension')
        options={k:cfg['models'][k] for k in ('ridge','maxiter','maxfun','gtol','ftol')}
        model=fit_only(X,y,splits,options)
        diagnostics={k:v for k,v in model.items() if k not in ('theta','mean','std','scaler','centers','width')}
        write_exclusive_json(out/'optimization.json',plain(diagnostics))
        np.savez_compressed(out/'float_model.npz',theta=model['theta'],mean=model['mean'],std=model['std'],class_weights=model['class_weights'])
        result['optimization_gate']=bool(model['success'] and model['gap_upper_bound']<=1e-8)
        require(result['optimization_gate'],'optimizer gate; diagnostics retained before assessment')
        fit=splits=='FIT';require(np.array_equal(model['mean'],X[fit].mean(0)) and np.array_equal(model['std'],np.maximum(X[fit].std(0),1e-6)),'FIT-only scaler')
        q=quantize_head(model['theta'],n_classes=6);phi=np.clip((X-model['mean'])/model['std'],-6,6)/6
        qx=quantize_input(phi);acc=accumulate(q,qx);pfloat=predict_proba(model,X);pint8=softmax(dequantize_logits(q,acc))
        np.savez_compressed(out/'quantized_model.npz',W=q['W'],bias=q['bias'],input_scale=q['input_scale'],weight_scale=q['weight_scale'])
        (out/'qx.bin').write_bytes(qx.tobytes());write_c_header(q,out/'model.h')
        source=committed_bytes(ROOT/'src/autorole/models/int8_head.c',ROOT,head);(out/'kernel.c').write_bytes(source)
        execute(['cc','-std=c11','-Wall','-Wextra','-Werror','-O2','-I',str(out),str(out/'kernel.c'),'-o',str(out/'int8_head')],out/'compile.json')
        execute([str(out/'int8_head'),str(out/'qx.bin'),str(out/'cacc.bin')],out/'execute.json')
        cbytes=(out/'cacc.bin').read_bytes();require(cbytes==acc.astype('<i4').tobytes(),'every C int32 accumulator exact')
        cacc=np.frombuffer(cbytes,dtype='<i4').reshape(acc.shape);require(np.array_equal(cacc.argmax(1),acc.argmax(1)),'C argmax parity')
        np.savez_compressed(out/'arrays.npz',rawX=X,qx=qx,acc=acc,pfloat=pfloat,pint8=pint8,labels=y,splits=splits,trials=trials,receivers=receivers,window_ends_us=np.asarray(ends,np.int64))
        metrics={}
        for split in ('FIT','DEV'):
            ix=splits==split
            metrics[split]={kind:score(y[ix],p[ix],trials[ix]) for kind,p in [('float',pfloat),('int8',pint8),('uniform',np.full_like(pfloat,1/6))]}
            metrics[split]['per_receiver']={str(r):{kind:score(y[ix&(receivers==r)],p[ix&(receivers==r)],trials[ix&(receivers==r)]) for kind,p in [('float',pfloat),('int8',pint8)]} for r in (1,2)}
            require(metrics[split]['int8']['node_trials']==24,'fixed24node-trial evaluation denominator')
        nll_increase=metrics['DEV']['int8']['trial_NLL_nats']-metrics['DEV']['float']['trial_NLL_nats']
        f1_loss=metrics['DEV']['float']['macroF1']-metrics['DEV']['int8']['macroF1']
        guard=cfg['evaluation']['int8_guard_each_profile']
        costs=dict(history_windows=4,history_payload_bytes=4*(13*4+(16 if args.profile=='full' else 0)),
            initial_warmup_windows_charged=3,readout_rows=int(len(X)),normalizer_dimensions=expected,
            scaler_reference_subtracts=expected,scaler_reference_divisions=expected,scaler_reference_clips=expected,
            head_reference_macs_per_readout=expected*6,bias_adds_per_readout=6,
            quantization_RNE_per_readout=expected,head_parameter_bytes=q['W'].nbytes+q['bias'].nbytes,
            scalar_scale_parameter_bytes=16,scaler_float64_parameter_bytes=model['mean'].nbytes+model['std'].nbytes,
            model_parameter_bytes_float64=model['cost']['storage_bytes_float64'],C_executable_bytes=(out/'int8_head').stat().st_size,
            total_head_reference_macs=int(len(X)*expected*6),
            acquisition_and_radio_energy_userspace_latency_UNKNOWN=True,
            full_frontend_jobs_charged=sum(m['windows'] for m in members) if args.profile=='full' else 0,
            offline_audit_CSI_decodes_not_free_deployed_cheap_inputs=True)
        result.update(complete=True,dimension=expected,FIT_rows=int(fit.sum()),DEV_rows=int((~fit).sum()),
            metrics=metrics,gap_upper_bound=model['gap_upper_bound'],C_accumulator_parity=True,C_argmax_parity=True,
            int8_guard=dict(NLL_increase_nats=nll_increase,macroF1_loss=f1_loss,
                passed=bool(nll_increase<=guard['maximum_NLL_increase_vs_float_nats'] and f1_loss<=guard['maximum_macroF1_loss_vs_float'])),
            costs=costs,scope='Host integer affine classifier only; float CSI frontend, FIT scaler and scoring. No physical timing, MCU, joint clock, role or population confirmation.',
            input_bindings=[ev(CONFIG,'frozen prospective config'),ev(prep,'complete fixed-cohort manifest')]+[m['arrays'] for m in members])
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result['elapsed_seconds']=time.monotonic()-started
    artifacts=[ev(p,'head fit parity and evaluation artifact') for p in sorted(out.iterdir()) if p.is_file()]
    result['artifacts']=artifacts
    require(sum(a['size_bytes'] for a in artifacts)+len(json.dumps(result))<=8<<20,'derived output cap')
    write_exclusive_json(out/'result.json',plain(result))
    print(json.dumps({k:result.get(k) for k in ('complete','profile','gap_upper_bound','int8_guard','terminal_error')}))
    return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
