#!/usr/bin/env python3
"""Evaluate four unchanged heads and audit the static endpoint compilation."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import prepare_widar_endpoint as prep
from fit_widar_perception import execute,plain,softmax
from autorole.models.int8_linear import accumulate,dequantize_logits,quantize_input
from autorole.models.convex_activity import predict_proba
from autorole.models.widar_reference import reference_rows
from autorole.models.widar_perception import score
from autorole.utils.provenance import repository_state,write_exclusive_json

ROOT=prep.ROOT;BASE=prep.BASE;CONFIG=prep.CONFIG
require=prep.require;load=prep.load;sha=prep.sha;ev=prep.binding
CASES=tuple(f'{fold}_{profile}_raw' for fold in ('f12','f21') for profile in ('cheap','full'))
CASE_ROOT=BASE/'cases_v2'  # Preserve failed pre-score attempt under cases/.

def members(cfg):
    manifest=load(BASE/'prepare/result.json');expected=prep.catalog(cfg)['members']
    require(manifest['complete'] and manifest['config']['sha256']==sha(CONFIG) and len(manifest['members'])==48,'fixed complete manifest')
    for m,e in zip(manifest['members'],expected):
        require(all(m[k]==v for k,v in e.items()),'exact manifest entry')
        a=m['arrays'];require(sha(a['path'])==a['sha256'] and Path(a['path']).stat().st_size==a['size_bytes'],'array SHA before values')
    return manifest['members']

def parameters(cfg,name):
    path=ROOT/cfg['models']['base']/name;pins=cfg['models'][name];bindings=[]
    for filename,key in [('float_model.npz','float'),('quantized_model.npz','quantized'),('model.h','header'),('int8_head','executable'),('kernel.c','kernel')]:
        p=path/filename;require(sha(p)==(cfg['models']['kernel_sha256'] if key=='kernel' else pins[key]),'frozen model '+name+'/'+filename)
        bindings.append(ev(p,'unchanged frozen model/scaler/kernel'))
    with np.load(path/'float_model.npz',allow_pickle=False) as z:
        floating={k:z[k].copy() for k in ('theta','mean','std')};floating.update(basis='linear',n_classes=6)
    with np.load(path/'quantized_model.npz',allow_pickle=False) as z:
        quant={k:z[k].copy() for k in ('W','bias')}
        quant.update(input_scale=float(z['input_scale']),weight_scale=float(z['weight_scale']),dimension=len(floating['mean']),n_classes=6)
    require(quant['input_scale']==1/127,'unchanged input scale')
    return path,floating,quant,bindings

def raw_rows(ms,profile):
    rows=[];staticrows=[];ys=[];trials=[];rx=[]
    for m in ms:
        with np.load(m['arrays']['path'],allow_pickle=False) as z:
            require(np.array_equal(z['window_ends_us'],np.arange(1,11)*100000),'ten explicit endpoints')
            c=z['cheap_i32'];h=z['heavy_i8'] if profile=='full' else None
            legacy=reference_rows(c,h)['X'][-1]
            # Earlier heavy state is deliberately absent from this transcript.
            sparse=z['static_heavy_i8'] if profile=='full' else None
            static=reference_rows(c,sparse)['X'][-1]
            require(np.array_equal(legacy,static),'final raw row static compilation parity')
            rows.append(legacy);staticrows.append(static)
        ys.append(m['gesture']-1);rx.append(m['receiver']);trials.append(m['trial_id']+'_r'+str(m['receiver']))
    return np.asarray(rows,np.float64),np.asarray(staticrows,np.float64),np.asarray(ys,np.int64),np.asarray(trials),np.asarray(rx,np.int8)

def quality(y,p,trials,rx):
    return dict(overall=score(y,p,trials),per_receiver={str(r):score(y[rx==r],p[rx==r],trials[rx==r]) for r in (1,2)})

def costs(ms,profile,dimension):
    common=dict(node_trials=48,whole_trials=24,observed_logged_records=sum(m['work']['observed_logged_records'] for m in ms),
        logged_prefix_bytes=sum(m['work']['logged_prefix_bytes'] for m in ms),
        cheap_numeric_header_field_reads=sum(m['work']['cheap_numeric_header_field_reads'] for m in ms),
        positive_energy_prefix_packets=sum(m['work']['positive_energy_prefix_packets'] for m in ms),
        zero_energy_prefix_packets=sum(m['work']['zero_energy_prefix_packets'] for m in ms),
        reference_bytes_pernode=20,history_bytes_pernode=208 if profile=='cheap' else 272,
        proposed_named_cheap_state_bytes=361,opaque_seed_bytes=215,selected_rawbuffer_capacity_bytes=110080,
        fixed_tables_bytes=920,quantized_head_parameter_bytes=dimension*6+24,scale_parameter_bytes=16,
        scaler_float64_parameter_bytes=dimension*16,physical_costs_UNKNOWN=True)
    schedules={}
    for name,nheads in [('legacy',7),('static_endpoint',1)]:
        heavy_counts={};jobs=seeds=0
        if profile=='full':
            for m in ms:
                c=m['work'][name];jobs+=c['heavy_jobs'];seeds+=c['seed_redecode_calls']
                for k,v in c['heavy_counts'].items():heavy_counts[k]=heavy_counts.get(k,0)+v
        schedules[name]=dict(heavy_jobs=jobs,heavy_counts=heavy_counts,seed_redecode_calls=seeds,
            head_calls=nheads*len(ms),head_reference_MACs=nheads*len(ms)*dimension*6,
            head_bias_adds=nheads*len(ms)*6,scaler_subtracts=nheads*len(ms)*dimension,
            scaler_divisions=nheads*len(ms)*dimension,scaler_clips=nheads*len(ms)*dimension,
            input_RNE=nheads*len(ms)*dimension)
    return dict(common=common,schedules=schedules,
        per_member=[dict(trial=m['trial_id'],receiver=m['receiver'],work=m['work']) for m in ms])

def evaluate(cfg,name,out):
    profile=name.split('_')[1];ms=members(cfg);path,f,q,bindings=parameters(cfg,name)
    X,S,y,t,r=raw_rows(ms,profile);phi=np.clip((X-f['mean'])/f['std'],-6,6)/6
    qx=quantize_input(phi);acc=accumulate(q,qx);p=softmax(dequantize_logits(q,acc));pf=predict_proba(f,X)
    sqx=quantize_input(np.clip((S-f['mean'])/f['std'],-6,6)/6);sacc=accumulate(q,sqx)
    require(np.array_equal(qx,sqx) and np.array_equal(acc,sacc),'static qinput accumulator parity')
    # Two actual C executions, including the independently constructed suffix transcript.
    for label,inputq,expected in [('legacy',qx,acc),('static',sqx,sacc)]:
        (out/(label+'_qx.bin')).write_bytes(inputq.tobytes())
        execute([str(path/'int8_head'),str(out/(label+'_qx.bin')),str(out/(label+'_cacc.bin'))],out/(label+'_execute.json'))
        require((out/(label+'_cacc.bin')).read_bytes()==expected.astype('<i4').tobytes(),'exact C accumulator '+label)
    require(np.array_equal(softmax(dequantize_logits(q,sacc)),p),'static final probability parity')
    qm=quality(y,p,t,r);fm=quality(y,pf,t,r);guard=cfg['evaluation']['int8_each_profile']
    dnll=qm['overall']['trial_NLL_nats']-fm['overall']['trial_NLL_nats'];df1=fm['overall']['macroF1']-qm['overall']['macroF1']
    np.savez_compressed(out/'arrays.npz',rawX=X,static_rawX=S,phi=phi,qx=qx,static_qx=sqx,acc=acc,static_acc=sacc,
        pint8=p,pfloat=pf,labels=y,trials=t,receivers=r)
    return dict(case=name,profile=profile,no_fit=True,node_trials=48,whole_trials=24,
        metrics=dict(int8=qm,float=fm),C_accumulator_parity=True,static_final_parity=True,
        int8_guard=dict(NLL_increase_nats=dnll,macroF1_loss=df1,
            passed=bool(dnll<=guard['maximum_NLL_increase_vs_float_nats'] and df1<=guard['maximum_F1_loss_vs_float'])),
        costs=costs(ms,profile,q['dimension']),artifacts=[ev(p,'fresh frozen-head outputs') for p in sorted(out.iterdir()) if p.is_file()],
        input_bindings=bindings+[ev(BASE/'prepare/result.json','all fixed members')])

def bootstrap(gains):
    # gains [model-set, gesture, repetition]; receivers already averaged inside trials.
    rng=np.random.default_rng(64020261029);indices=rng.integers(0,4,size=(10000,6,4))
    samples=np.empty((10000,2),np.float64)
    for model in range(2):
        samples[:,model]=gains[model,np.arange(6)[None,:,None],indices].mean(axis=(1,2))
    intervals=np.percentile(samples,[2.5,97.5],axis=0)
    return samples,intervals

def review(cfg,out):
    reports={name:load(CASE_ROOT/name/'result.json') for name in CASES}
    require(all(r['complete'] and r['config']['sha256']==sha(CONFIG) for r in reports.values()),'all four unchanged heads complete')
    gates={};paired={};gains=np.empty((2,6,4));allguards=True
    for i,fold in enumerate(('f12','f21')):
        cheap=reports[fold+'_cheap_raw'];full=reports[fold+'_full_raw']
        a=cheap['metrics']['int8']['overall'];b=full['metrics']['int8']['overall'];threshold=cfg['evaluation']['both_model_sets_required']
        gain=a['trial_NLL_nats']-b['trial_NLL_nats'];loss=a['macroF1']-b['macroF1']
        gates[fold]=dict(cheap_minus_full_NLL_nats=gain,full_F1_loss_vs_cheap=loss,full_macroF1=b['macroF1'],
            criteria=dict(NLL_gain=bool(gain>=threshold['minimum_cheap_minus_full_NLL_nats']),
            F1_noninferiority=bool(loss<=threshold['maximum_full_F1_loss_vs_cheap']),F1_floor=bool(b['macroF1']>=threshold['minimum_full_F1'])))
        paired[fold]=[]
        for g in range(1,7):
            for j,d in enumerate(range(5,9)):
                trial=f'g{g:02d}_d{d:02d}'
                cn=[a['per_node_trial'][trial+'_r'+str(r)]['NLL_nats'] for r in (1,2)]
                fn=[b['per_node_trial'][trial+'_r'+str(r)]['NLL_nats'] for r in (1,2)]
                v=float(np.mean(cn)-np.mean(fn));gains[i,g-1,j]=v
                paired[fold].append(dict(trial=trial,cheap_receiver_NLL_nats=cn,full_receiver_NLL_nats=fn,paired_gain_nats=v))
        allguards=allguards and cheap['int8_guard']['passed'] and full['int8_guard']['passed']
    samples,intervals=bootstrap(gains);np.savez_compressed(out/'paired_bootstrap.npz',paired_trial_gains=gains,samples=samples,percentile_intervals=intervals)
    uncertainty={fold:dict(paired_units=24,descriptive_only=True,mean_gain_nats=float(gains[i].mean()),
        percentile95_nats=intervals[:,i].tolist()) for i,fold in enumerate(('f12','f21'))}
    accepted=allguards and all(all(v['criteria'].values()) for v in gates.values())
    return dict(gates=gates,int8_guards_all_passed=allguards,challenge_passed=accepted,paired_trials=paired,uncertainty=uncertainty,
        C_accumulator_and_static_parity_all_passed=True,no_actor_or_paper_admission=True,
        decision='FROZEN_ENDPOINT_SUPPORTED_ONLY' if accepted else 'CLOSE_THIS_FROZEN_ENDPOINT_CHALLENGE_NO_RESCUE',
        input_bindings=[ev(CASE_ROOT/n/'result.json','all four frozen cases') for n in CASES])

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=(*CASES,'review'));a=ap.parse_args();cfg=prep.config()
    out=BASE/'review' if a.stage=='review' else CASE_ROOT/a.stage;out.mkdir(parents=True,exist_ok=False)
    head,dirty=repository_state(ROOT);result=dict(schema='autorole.widar-endpoint-audit.v1',complete=False,
        config=ev(CONFIG,'prospective frozen challenge'),provenance=dict(commit=head,git_status=dirty.splitlines()))
    try:result.update(review(cfg,out) if a.stage=='review' else evaluate(cfg,a.stage,out),complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result['artifacts']=[ev(p,'fresh endpoint audit output') for p in sorted(out.iterdir()) if p.is_file()]
    require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())+len(json.dumps(plain(result)))<=8<<20,'stage cap')
    write_exclusive_json(out/'result.json',plain(result))
    print(json.dumps({k:result.get(k) for k in ('complete','case','challenge_passed','int8_guard','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
