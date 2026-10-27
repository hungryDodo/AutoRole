#!/usr/bin/env python3
"""Conditional nominal-timeline opportunity screen; no physical clock admission."""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import yaml

import audit_dipco_acoustic_proxy as sources
import check_dipco_int8_head as integer
import evaluate_dipco_convex_check as old
import run_dipco_base_pilot as scoring
from autorole.data.paid_timeline import simulate
from autorole.data.timeline_wire import encode_decode
from autorole.models.convex_activity import predict_proba
from autorole.models.int8_linear import accumulate, dequantize_logits, quantize_input
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

ROOT=sources.ROOT; CONFIG=ROOT/'configs/tasks/dipco_paid_timeline_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dipco_paid_timeline_v1'
PROFILES=('band_int8','band_float','cheap_new_int8','cheap_new_float','cheap_old_float')
CHANNELS=('posterior_f32','hard_class','rawfeature_f32')
DIMS=('logical_waveform_samples_processed','abstract_scalar_work_proxy','special_function_calls',
      'uplink_TX_RX_bytes','control_TX_RX_bytes','membership_state_changes')
NONQUOTA_DIMS=DIMS[1:]
MODULES=tuple(dict.fromkeys((*integer.MODULES,'scripts/data/evaluate_dipco_paid_timeline.py',
          'src/autorole/data/paid_timeline.py','src/autorole/data/timeline_wire.py')))


def require(value,message):
    if not value: raise ValueError(message)


def load():
    head,dirty=repository_state(ROOT); raw=committed_bytes(CONFIG,ROOT,head); cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.paid-timeline.v1' and cfg['status']=='frozen_exploratory_conditional_nominal_timeline_opportunity','frozen nominal protocol')
    require(cfg['models']['profiles']==list(PROFILES) and cfg['wire']['channels']==list(CHANNELS),'fixed profile/packet roster')
    require(cfg['analysis']['minimum_gain']==.03 and cfg['costs']['dominance_dimensions']==list(DIMS),'fixed analysis')
    reports,bindings=sources.authenticate_reports(cfg['source']['reports'])
    require(reports['integer']['feasibility_screen'] and reports['integer_replay']['all9720_accumulators_Python_bigint_and_fresh_C_verified'],'INT8 prerequisite')
    provenance={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),
                'config_sha256':hashlib.sha256(raw).hexdigest(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,
                'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}
    return cfg,reports,bindings,provenance


def stage_input(stage,bindings,provenance):
    path=BASE/stage/'result.json'; report=json.loads(path.read_bytes())
    require(report['complete'],'complete '+stage)
    for key in ('commit','config_sha256','module_sha256'):
        require(report['provenance'][key]==provenance[key],stage+' frozen source')
    for item in report['artifacts']:
        q=Path(item['path']); require(q.is_file() and not q.is_symlink() and q.resolve().parent==(BASE/stage).resolve(),'stage artifact path')
        require(q.stat().st_size==item['size_bytes'] and hashlib.sha256(q.read_bytes()).hexdigest()==item['sha256'],'stage artifact digest')
    bindings.extend([file_evidence(path,purpose='nominal_parent_report'),*report['artifacts']])
    return report


def model_classifier(profile,parents):
    local=ROOT/'outputs/p1r_activity/dipco_local_timeline_v1'; use_int=profile.endswith('_int8')
    basis='linear' if profile.startswith('band') else 'rbf'
    name='band_linear' if basis=='linear' else 'cheap_rbf'
    if use_int:
        folder=ROOT/'outputs/p1r_activity/dipco_int8_head_v1/check'/name
        with np.load(folder/'encoded_model.npz',allow_pickle=False) as z: model={k:z[k].copy() for k in z.files}
        model['dimension']=int(model['W'].shape[0])
        def integer_accumulators(raw):
            phi=integer.head_features(raw,model,basis)
            return accumulate(model,quantize_input(phi,float(model['input_scale'])))
        def classify(raw):
            logits=dequantize_logits(model,integer_accumulators(raw))
            logits-=logits.max(1,keepdims=True); probability=np.exp(logits)
            return (probability/probability.sum(1,keepdims=True)).astype(np.float32)
        classify.integer_accumulators=integer_accumulators
        with np.load(folder/'reference_and_predictions.npz',allow_pickle=False) as z:
            reference={'accumulators':z['accumulators'][1080:].copy(),'predictions':z['DEV_predictions'].copy(),
                       'input_scale':float(model['input_scale']),'weight_scale':float(model['weight_scale'])}
    else:
        if profile=='cheap_old_float':
            path=next(Path(r['artifact']['path']) for r in parents['old_fit']['models'] if r['profile']==name)
        else: path=local/'fit'/f'{name}.npz'
        model=old._frozen_model(path,basis)
        def classify(raw): return predict_proba(model,raw).astype(np.float32)
        if profile=='cheap_old_float':
            with np.load(ROOT/'outputs/p1r_activity/dipco_convex_check_v1/evaluation/predictions.npz',allow_pickle=False) as z:
                reference=z[name+'_posteriors_float32_paid3payloads'].copy()
        else:
            with np.load(local/'evaluate/predictions_private.npz',allow_pickle=False) as z: reference=z[name+'_posteriors_float32'].copy()
    meta={'raw_dimensions':int(len(model['mean'])),'head_dimensions':int(model['W'].shape[0] if use_int else model['theta'].shape[0]-1),
          'int8_head':use_int,'RBF':basis=='rbf','float_frontend':True}
    return classify,reference,meta


def verify_native(classify,raw,reference):
    flat=raw.reshape(-1,raw.shape[-1]);native=classify(flat).reshape(raw.shape[:2]+(3,))
    if isinstance(reference,dict):
        computed=classify.integer_accumulators(flat)
        require(np.array_equal(computed,reference['accumulators']),'all native INT8 DEV accumulators exact')
        logits=reference['accumulators'].astype(np.float64)*reference['input_scale']*reference['weight_scale']
        shifted=logits-logits.max(1,keepdims=True);exponential=np.exp(shifted)
        expected=(exponential/exponential.sum(1,keepdims=True)).astype(np.float32).reshape(native.shape)
        require(np.array_equal(native,expected),'all native INT8 posterior confidences exact')
        require(np.array_equal(native.argmax(2),reference['predictions']),'native INT8 predictions exact')
    else:require(np.array_equal(native,reference),'native float32 posteriors exact')
    return native


def prepare(parents,out,report):
    # load() authenticates the entire parent graph, including all arrays, BEFORE any decode.
    local=ROOT/'outputs/p1r_activity/dipco_local_timeline_v1'
    with np.load(local/'prepare/own_targets_private.npz',allow_pickle=False) as z:
        fit=z['S02_targets'].copy(); y=z['S04_targets'].copy()
    require(fit.shape==(360,3) and y.shape==(180,3),'fixed own-node targets')
    require(np.array_equal(y,np.broadcast_to(y[:,:1],y.shape)) and np.array_equal(fit,np.broadcast_to(fit[:,:1],fit.shape)),'nominal common target prerequisite')
    prior=np.bincount(fit[:,0],minlength=3)/360
    dev=ROOT/'outputs/p1r_activity/dipco_convex_check_v1'
    band,cheap=old._features(dev/'audit/diagnostic.npz',[dev/n/'prefix.wav' for n in sources.NODES])
    arrays={'targets':y[:,0],'FIT_prior':prior}; meta={}; checks=[]
    for profile in PROFILES:
        classify,reference,description=model_classifier(profile,parents)
        raw=band if profile.startswith('band') else cheap; native=verify_native(classify,raw,reference)
        for channel in CHANNELS:
            packets,p,codec=encode_decode(raw,classify,channel)
            key=profile+'__'+channel
            arrays[key+'__packets']=packets;arrays[key+'__posteriors']=p
            meta[key]={**description,**codec,'native_parent_reference_exact':True,
                       'decoded_vs_native_class_disagreements':int(np.count_nonzero(p.argmax(2)!=native.argmax(2)))}
        checks.append(profile)
    np.savez_compressed(out/'prepared_private.npz',**arrays)
    report.update(complete=True,profiles=meta,native_reference_exact=checks,nominal_targets_all_nodes_equal=True,
                  interpretation='New conditional nominal timeline target; old599 physical joint gate remains false.')


def policy_specs(quota):
    for profile,channel,subset in itertools.product(PROFILES,CHANNELS,itertools.combinations(range(3),quota)):
        yield profile,channel,'static',subset
    if quota<3:
        for policy in ('history_confidence','value_cut'):
            yield 'band_int8','posterior_f32',policy,None
            for profile in ('cheap_new_int8','cheap_new_float','cheap_old_float'):
                yield profile,'rawfeature_f32',policy,None


def cost_accounting(trace,meta,channel,policy,ticks):
    facts=trace['cost']; n=facts['selected_windows']; r=meta['raw_dimensions']; d=meta['head_dimensions']
    spectral=r==32; hard=channel=='hard_class'; raw=channel=='rawfeature_f32'; quant=meta['int8_head']
    frontend=39525 if spectral else 79998
    fft=1120000*n if spectral else 0
    normalizer=5*r; rbf=6*d if meta['RBF'] else 0
    head_macs=3*d; quantizer=4*d if quant else 0
    classification=normalizer+rbf+2*head_macs+3+quantizer+10+(3 if quant else 0)+(2 if hard else 0)
    special=n*((32 if spectral else 2)+(d if meta['RBF'] else 0)+3)
    dynamic=policy=='history_confidence'; evaluations=max(0,ticks-int(np.ceil(3/(n//ticks)))) if dynamic else 0
    # A declared bookkeeping proxy, not a hardware instruction or timing measurement.
    online_selector=40*evaluations; special+=4*evaluations
    valid=(trace['cache_source_tick']>=0).sum(axis=1)
    readout=int(np.sum(np.where(valid>0,9*valid+1,2)))
    receiver=5*n+2*facts['unique_reports_delivered_by_lastdeadline']+readout
    commands=facts['membership_mask_change_epochs'] if dynamic else 0
    uplink=n*meta['payload_bytes_per_report']
    scalar=int(fft+n*(frontend+classification)+receiver+online_selector)
    return {**facts,'logical_waveform_samples_processed':16000*n,'approximate_FFT_scalar_operations':fft,
            'frontend_nonFFT_scalar_proxy':frontend*n,'normalizer_scalar_proxy':normalizer*n,'RBF_scalar_proxy':rbf*n,
            'logical_head_MACs':head_macs*n,'integer_head_MACs':head_macs*n if quant else 0,'float_head_MACs':0 if quant else head_macs*n,
            'head_bias_adds':3*n,'input_quantization_scalar_proxy':quantizer*n,'receiver_cache_readout_scalar_proxy':receiver,
            'online_selector_scalar_proxy':online_selector,'online_selector_evaluations':evaluations,
            'abstract_scalar_work_proxy':scalar,'special_function_calls':int(special),
            'uplink_TX_bytes':uplink,'receiver_RX_bytes':uplink,'uplink_TX_RX_bytes':2*uplink,
            'control_commands':commands,'control_TX_bytes':3*commands,'control_node_RX_bytes':9*commands,'control_TX_RX_bytes':12*commands,
            'on_node_classifier_jobs':0 if raw else n,'central_classifier_jobs_reserved':n if raw else 0,
            'common_receiver_cache_payload_bytes':78,'selection_count_state_bytes':12,
            'control_scope':'ideal reliable prewindow control; logical bytes only; static/value-cut schedules precompiled',
            'compute_scope':'declared abstract operation proxy; typed MACs and special calls retained; no energy conversion'}


def evaluate(quota,prepared,out,report):
    with np.load(BASE/'prepare/prepared_private.npz',allow_pickle=False) as z:
        y=z['targets'].copy(); prior=z['FIT_prior'].copy()
        post={k:z[k].copy() for k in z.files if k.endswith('__posteriors')}
    rows=[]; arrays={}
    for delay in itertools.product((0,1),repeat=3):
        for profile,channel,policy,subset in policy_specs(quota):
            key=profile+'__'+channel; p=post[key+'__posteriors']
            # Only the environment owns the counterfactual table. simulate selects before calling it.
            trace=simulate(lambda tick,ids:p[tick,list(ids)].copy(),180,quota,delay,policy=policy,subset=subset,prior=prior)
            identity=f'K{quota}_d{"".join(map(str,delay))}_{key}_{policy}'+('_'+''.join(map(str,subset)) if subset is not None else '')
            q=scoring.quality(y,trace['predictions']); confusion=q['confusion']
            row={'id':identity,'quota':quota,'delay':list(delay),'profile':profile,'channel':channel,'policy':policy,'subset':list(subset) if subset is not None else None,
                 'quality':q,'class2_recall':confusion[2][2]/sum(confusion[2]),'cost':cost_accounting(trace,prepared['profiles'][key],channel,policy,180)}
            rows.append(row)
            for field in ('action_mask','predictions','readout','cache_source_tick','decision_cache_source_tick','selection_count_snapshots','decision_confidence'):
                arrays[identity+'__'+field]=trace[field]
    np.savez_compressed(out/'trajectories_private.npz',**arrays)
    report.update(complete=True,quota=quota,runs=rows,eligible_runs=len(rows),excluded_runs=[],
                  interpretation='One consumed nominal recording; delays hypothetical, no physical alignment, role or confirmation claim.')


def dominates(control,candidate,dimensions=DIMS):
    a,b=control['cost'],candidate['cost']; qa,qb=control['quality']['macroF1'],candidate['quality']['macroF1']
    return qa>=qb and all(a[k]<=b[k] for k in dimensions) and (qa>qb or any(a[k]<b[k] for k in dimensions))


def summarize(rows,gain=.03):
    checks=[]
    for quota,delay in itertools.product((1,2),itertools.product((0,1),repeat=3)):
        group=[r for r in rows if r['delay']==list(delay)]
        candidate=next(r for r in group if r['quota']==quota and r['profile']=='band_int8' and r['channel']=='posterior_f32' and r['policy']=='history_confidence')
        cut=next(r for r in group if r['quota']==quota and r['profile']=='band_int8' and r['channel']=='posterior_f32' and r['policy']=='value_cut')
        eligible=[r for r in group if r['quota']<=quota and (r['policy']=='static' or r['profile'].startswith('cheap'))]
        best=max(eligible,key=lambda r:(r['quality']['macroF1'],r['id']))
        dominators=[r['id'] for r in group if r['id']!=candidate['id'] and dominates(r,candidate)]
        nonquota=[r['id'] for r in group if r['id']!=candidate['id'] and dominates(r,candidate,NONQUOTA_DIMS)]
        effect=candidate['quality']['macroF1']-cut['quality']['macroF1']; envelope=candidate['quality']['macroF1']-best['quality']['macroF1']
        checks.append({'quota':quota,'delay':list(delay),'candidate_id':candidate['id'],'candidate_macroF1':candidate['quality']['macroF1'],
                       'cut_id':cut['id'],'gain_over_cut':effect,'hindsight_envelope_id':best['id'],'envelope_macroF1':best['quality']['macroF1'],
                       'gain_over_hindsight_envelope':envelope,'dominator_ids_including_all_node_references':dominators,
                       'nonquota_dominator_ids_including_all_node_references':nonquota,
                       'pass':bool(effect>=gain and envelope>=gain and not dominators and not nonquota)})
    per_quota={str(k):all(r['pass'] for r in checks if r['quota']==k) for k in (1,2)}
    return {'checks':checks,'all_eight_delay_vectors_pass_by_quota':per_quota,'opportunity_gate':any(per_quota.values()),
            'all_node_cheap_rows':[{'id':r['id'],'macroF1':r['quality']['macroF1'],'cost':{k:r['cost'][k] for k in DIMS}}
                                  for r in rows if r['quota']==3 and r['profile'].startswith('cheap')],
            'hindsight_envelope_is_development_comparator_not_deployable_selection':True,
            'resource_frontier_scope':'Declared algorithmic work/calls and logical bytes only; not general or physical efficiency.'}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=('prepare','K1','K2','K3','summary')); stage=parser.parse_args().stage
    cfg,parents,bindings,provenance=load(); out=sources.headers.metadata.output_guard(BASE/stage);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.paid-timeline-result.v1','stage':stage,'complete':False,'provenance':provenance,'input_bindings':bindings,
            'old599_joint_gate_passed':False,'new_conditional_nominal_benchmark':True,'models_trained':False,'new_source_GETs':0,
            'physical_clock_role_energy_latency_or_confirmation_claim':False}
    try:
        sources.headers.metadata.archive.establish_resources();report['resources']=sources.headers.metadata.archive.resource_gate()
        if stage=='prepare':prepare(parents,out,report)
        elif stage.startswith('K'):
            prepared=stage_input('prepare',bindings,provenance);evaluate(int(stage[1]),prepared,out,report)
        else:
            allrows=[]
            for k in (1,2,3):allrows.extend(stage_input(f'K{k}',bindings,provenance)['runs'])
            report.update(complete=True,eligible_run_ids=[r['id'] for r in allrows],excluded_runs=[],
                          analysis=summarize(allrows,cfg['analysis']['minimum_gain']))
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    files=[p for p in sorted(out.iterdir()) if p.is_file()]
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  artifacts=[file_evidence(p,purpose='conditional_paid_timeline_evidence') for p in files],external_process_timeout_seconds=25)
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    require(len(body)+sum(p.stat().st_size for p in files)<=8<<20,'stage output cap')
    sources.headers.metadata.archive.exclusive(out/'result.json',body)
    print(json.dumps({k:report.get(k) for k in ('stage','complete','terminal_error')}));return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
