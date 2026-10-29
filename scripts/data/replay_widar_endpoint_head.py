#!/usr/bin/env python3
"""Independent literal replay of the four frozen Widar endpoint heads."""
from __future__ import annotations

import argparse, json, resource, sys, time
from pathlib import Path
import numpy as np

import prepare_widar_endpoint as prep
import audit_widar_endpoint as audit
from autorole.utils.provenance import file_evidence, verify_file_evidence, repository_state, write_exclusive_json

ROOT = prep.ROOT; BASE = prep.BASE; CASES = audit.CASES
VALUE = np.asarray((6, 7, 8, 12)); COUNT = np.asarray((3, 4, 5, 0))

def req(value, message):
    if not value: raise ValueError(message)

def plain(value):
    if isinstance(value, np.ndarray): return value.tolist()
    if isinstance(value, np.generic): return value.item()
    if isinstance(value, dict): return {str(k): plain(v) for k,v in value.items()}
    if isinstance(value, (list,tuple)): return [plain(v) for v in value]
    return value

def close(a,b,label):
    if isinstance(a,dict):
        req(isinstance(b,dict) and set(a)==set(b),label+' keys')
        for key in a: close(a[key],b[key],label+'.'+str(key))
    elif isinstance(a,(list,tuple)):
        req(isinstance(b,(list,tuple)) and len(a)==len(b),label+' length')
        for x,y in zip(a,b): close(x,y,label+'[]')
    elif isinstance(a,(float,np.floating)) or isinstance(b,(float,np.floating)):
        req(abs(float(a)-float(b))<=1e-12,label)
    else: req(a==b,label)

def softmax(logits):
    shifted=logits-logits.max(1,keepdims=True);value=np.exp(shifted);return value/value.sum(1,keepdims=True)

def rows(member_arrays, profile):
    cheap=np.asarray(member_arrays['cheap_i32']);heavy=np.asarray(member_arrays['heavy_i8']) if profile=='full' else None
    static=np.asarray(member_arrays['static_heavy_i8']) if profile=='full' else None
    req(cheap.dtype==np.int32 and cheap.shape==(10,13),'ten cheap windows')
    values=cheap[0,VALUE].astype(np.float64);flags=(cheap[0,COUNT]>0).astype(np.float64)
    tail=cheap[-4:].astype(np.float64) if heavy is None else np.concatenate((cheap[-4:],heavy[-4:]),axis=1).astype(np.float64)
    static_tail=tail.copy() if static is None else np.concatenate((cheap[-4:],static[-4:]),axis=1).astype(np.float64)
    raw=np.r_[tail.reshape(-1),values,flags];sraw=np.r_[static_tail.reshape(-1),values,flags]
    req(raw.shape==(60 if profile=='cheap' else 124,) and np.array_equal(raw,sraw),'static final row parity')
    return raw,sraw

def quantize(theta, phi):
    weights=theta[:-1];maximum=float(np.abs(weights).max());weight_scale=maximum/127 if maximum else 1/127;input_scale=1/127
    qx=np.rint(np.clip(phi,-1,1)/input_scale).astype(np.int8);qweights=np.clip(np.rint(weights/weight_scale),-127,127).astype(np.int8)
    bias=np.rint(theta[-1]/(input_scale*weight_scale)).astype(np.int32);bound=np.abs(bias.astype(np.int64))+127*np.abs(qweights.astype(np.int64)).sum(0)
    req(np.all(bound<=np.iinfo(np.int32).max),'accumulator bound')
    acc64=qx.astype(np.int64)@qweights.astype(np.int64)+bias.astype(np.int64);req(np.all((acc64>=np.iinfo(np.int32).min)&(acc64<=np.iinfo(np.int32).max)),'int32 accumulators')
    return qx,qweights,bias,input_scale,weight_scale,acc64.astype(np.int32)

def score(y,p,trials):
    cm=np.zeros((6,6));values=[];units={}
    for trial in sorted(set(trials.tolist())):
        ix=trials==trial;label=y[ix];prob=p[ix];req(len(label)==1 and len(np.unique(label))==1,'one node trial')
        nll=float(-np.log(max(float(prob[0,label[0]]),1e-12)));values.append(nll);cm[label[0],int(prob.argmax(1)[0])]+=1
        units[str(trial)]=dict(NLL_nats=nll,rows=1,label=int(label[0]))
    denominator=cm.sum(0)+cm.sum(1);f1=np.divide(2*np.diag(cm),denominator,out=np.zeros(6),where=denominator>0)
    return dict(trial_NLL_nats=float(np.mean(values)),macroF1=float(f1.mean()),confusion=cm.tolist(),node_trials=len(values),per_node_trial=units)

def quality(y,p,trials,receivers):
    return dict(overall=score(y,p,trials),per_receiver={str(r):score(y[receivers==r],p[receivers==r],trials[receivers==r]) for r in (1,2)})

def costs(members,profile,dimension):
    common=dict(node_trials=48,whole_trials=24,observed_logged_records=sum(m['work']['observed_logged_records'] for m in members),
        logged_prefix_bytes=sum(m['work']['logged_prefix_bytes'] for m in members),cheap_numeric_header_field_reads=sum(m['work']['cheap_numeric_header_field_reads'] for m in members),
        positive_energy_prefix_packets=sum(m['work']['positive_energy_prefix_packets'] for m in members),zero_energy_prefix_packets=sum(m['work']['zero_energy_prefix_packets'] for m in members),
        reference_bytes_pernode=20,history_bytes_pernode=208 if profile=='cheap' else 272,proposed_named_cheap_state_bytes=361,opaque_seed_bytes=215,
        selected_rawbuffer_capacity_bytes=110080,fixed_tables_bytes=920,quantized_head_parameter_bytes=dimension*6+24,scale_parameter_bytes=16,
        scaler_float64_parameter_bytes=dimension*16,physical_costs_UNKNOWN=True)
    schedules={}
    for name,nheads in (('legacy',7),('static_endpoint',1)):
        counts={};jobs=seeds=0
        if profile=='full':
            for member in members:
                work=member['work'][name];jobs+=work['heavy_jobs'];seeds+=work['seed_redecode_calls']
                for key,value in work['heavy_counts'].items():counts[key]=counts.get(key,0)+value
        schedules[name]=dict(heavy_jobs=jobs,heavy_counts=counts,seed_redecode_calls=seeds,head_calls=nheads*len(members),
            head_reference_MACs=nheads*len(members)*dimension*6,head_bias_adds=nheads*len(members)*6,
            scaler_subtracts=nheads*len(members)*dimension,scaler_divisions=nheads*len(members)*dimension,
            scaler_clips=nheads*len(members)*dimension,input_RNE=nheads*len(members)*dimension)
    return dict(common=common,schedules=schedules,per_member=[dict(trial=m['trial_id'],receiver=m['receiver'],work=m['work']) for m in members])

def bootstrap(gains):
    rng=np.random.default_rng(64020261029);indices=rng.integers(0,4,size=(10000,6,4));samples=np.empty((10000,2),np.float64)
    for model in range(2): samples[:,model]=gains[model,np.arange(6)[None,:,None],indices].mean(axis=(1,2))
    return samples,np.percentile(samples,[2.5,97.5],axis=0),indices

def authenticated_members():
    report=json.loads((BASE/'prepare/result.json').read_text());req(report.get('complete') is True and len(report.get('members',()))==48,'complete endpoint prepare')
    members=report['members']; wanted={(g,d,r) for g in range(1,7) for d in range(5,9) for r in (1,2)}
    req({(m['gesture'],m['repetition'],m['receiver']) for m in members}==wanted,'fixed endpoint roster')
    for member in members:
        req(member['trial_id']==f"g{member['gesture']:02d}_d{member['repetition']:02d}" and member['complete'],'member identity')
        verify_file_evidence(member['arrays'])
    return members

def replay_case(cfg,name,members,bindings):
    folder=audit.CASE_ROOT/name; report=json.loads((folder/'result.json').read_text());bindings.append(file_evidence(folder/'result.json',purpose='frozen endpoint case report'))
    req(report.get('complete') is True and report.get('case')==name and report.get('no_fit') is True,'frozen case')
    for item in report.get('input_bindings',()):verify_file_evidence(item)
    artifacts={Path(item['path']).name:item for item in report.get('artifacts',())};req({'arrays.npz','legacy_cacc.bin','static_cacc.bin'}<=set(artifacts),'case artifacts')
    for item in artifacts.values(): verify_file_evidence(item)
    array_evidence=artifacts['arrays.npz'];legacy_evidence=artifacts['legacy_cacc.bin'];static_evidence=artifacts['static_cacc.bin']
    bindings.append(file_evidence(array_evidence['path'],purpose='authenticated endpoint case arrays'))
    bindings.extend((file_evidence(legacy_evidence['path'],purpose='authenticated legacy C accumulator'),file_evidence(static_evidence['path'],purpose='authenticated static C accumulator')))
    profile=name.split('_')[1];path,floating,quant,model_bindings=audit.parameters(cfg,name);bindings.extend(model_bindings)
    raw=[];static=[];labels=[];trials=[];receivers=[]
    for member in members:
        with np.load(member['arrays']['path'],allow_pickle=False) as archive:
            arrays={key:archive[key].copy() for key in ('cheap_i32','heavy_i8','static_heavy_i8','window_ends_us')}
        req(np.array_equal(arrays['window_ends_us'],np.arange(1,11)*100000),'explicit endpoints')
        row,srow=rows(arrays,profile);raw.append(row);static.append(srow);labels.append(member['gesture']-1);trials.append(member['trial_id']+'_r'+str(member['receiver']));receivers.append(member['receiver'])
    X=np.asarray(raw,np.float64);S=np.asarray(static,np.float64);y=np.asarray(labels,np.int64);t=np.asarray(trials);rx=np.asarray(receivers,np.int8)
    theta=np.asarray(floating['theta'],np.float64);mean=np.asarray(floating['mean'],np.float64);std=np.asarray(floating['std'],np.float64)
    req(theta.shape==(X.shape[1]+1,6) and np.all(std>=1e-6),'frozen scaler/head shape')
    phi=np.clip((X-mean)/std,-6,6)/6;sphi=np.clip((S-mean)/std,-6,6)/6
    qx,W,bias,ins,ws,acc=quantize(theta,phi);sqx,sW,sbias,sins,sws,sacc=quantize(theta,sphi)
    req(np.array_equal(W,np.asarray(quant['W'])) and np.array_equal(bias,np.asarray(quant['bias'])) and ins==quant['input_scale'] and ws==quant['weight_scale'],'saved quantized tensors')
    req(np.array_equal(qx,sqx) and np.array_equal(acc,sacc),'static qinput/accumulator parity')
    pfloat=softmax(np.column_stack((phi,np.ones(len(phi))))@theta);pint8=softmax(acc.astype(np.float64)*ins*ws)
    with np.load(array_evidence['path'],allow_pickle=False) as archive: saved={key:archive[key].copy() for key in archive.files}
    for key,value in dict(rawX=X,static_rawX=S,phi=phi,qx=qx,static_qx=sqx,acc=acc,static_acc=sacc,pint8=pint8,pfloat=pfloat,labels=y,trials=t,receivers=rx).items():
        req(key in saved and value.shape==saved[key].shape and value.dtype==saved[key].dtype and (np.allclose(value,saved[key],rtol=0,atol=1e-12) if value.dtype.kind=='f' else np.array_equal(value,saved[key])),'case array '+key)
    req(Path(legacy_evidence['path']).read_bytes()==acc.astype('<i4').tobytes() and Path(static_evidence['path']).read_bytes()==sacc.astype('<i4').tobytes(),'C bytes exact')
    qm=quality(y,pint8,t,rx);fm=quality(y,pfloat,t,rx);guard=cfg['evaluation']['int8_each_profile']
    own_guard=dict(NLL_increase_nats=qm['overall']['trial_NLL_nats']-fm['overall']['trial_NLL_nats'],macroF1_loss=fm['overall']['macroF1']-qm['overall']['macroF1'])
    own_guard['passed']=bool(own_guard['NLL_increase_nats']<=guard['maximum_NLL_increase_vs_float_nats'] and own_guard['macroF1_loss']<=guard['maximum_F1_loss_vs_float'])
    own=dict(case=name,profile=profile,no_fit=True,node_trials=48,whole_trials=24,metrics=dict(int8=qm,float=fm),C_accumulator_parity=True,static_final_parity=True,int8_guard=own_guard,costs=costs(members,profile,X.shape[1]))
    for key in ('metrics','C_accumulator_parity','static_final_parity','int8_guard','costs'):close(own[key],report[key],'case '+name+' '+key)
    return own

def review(cfg,reports):
    gates={};paired={};gains=np.empty((2,6,4));guards=True
    for index,fold in enumerate(('f12','f21')):
        cheap=reports[fold+'_cheap_raw'];full=reports[fold+'_full_raw'];a=cheap['metrics']['int8']['overall'];b=full['metrics']['int8']['overall'];threshold=cfg['evaluation']['both_model_sets_required']
        gain=a['trial_NLL_nats']-b['trial_NLL_nats'];loss=a['macroF1']-b['macroF1']
        gates[fold]=dict(cheap_minus_full_NLL_nats=gain,full_F1_loss_vs_cheap=loss,full_macroF1=b['macroF1'],criteria=dict(NLL_gain=bool(gain>=threshold['minimum_cheap_minus_full_NLL_nats']),F1_noninferiority=bool(loss<=threshold['maximum_full_F1_loss_vs_cheap']),F1_floor=bool(b['macroF1']>=threshold['minimum_full_F1'])))
        paired[fold]=[]
        for gesture in range(1,7):
            for j,repetition in enumerate(range(5,9)):
                trial=f'g{gesture:02d}_d{repetition:02d}';cn=[a['per_node_trial'][trial+f'_r{r}']['NLL_nats'] for r in (1,2)];fn=[b['per_node_trial'][trial+f'_r{r}']['NLL_nats'] for r in (1,2)]
                value=float(np.mean(cn)-np.mean(fn));gains[index,gesture-1,j]=value;paired[fold].append(dict(trial=trial,cheap_receiver_NLL_nats=cn,full_receiver_NLL_nats=fn,paired_gain_nats=value))
        guards=guards and cheap['int8_guard']['passed'] and full['int8_guard']['passed']
    samples,intervals,indices=bootstrap(gains);uncertainty={fold:dict(paired_units=24,descriptive_only=True,mean_gain_nats=float(gains[index].mean()),percentile95_nats=intervals[:,index].tolist()) for index,fold in enumerate(('f12','f21'))}
    accepted=guards and all(all(row['criteria'].values()) for row in gates.values())
    return dict(gates=gates,int8_guards_all_passed=guards,challenge_passed=accepted,paired_trials=paired,uncertainty=uncertainty,C_accumulator_and_static_parity_all_passed=True,no_actor_or_paper_admission=True,decision='FROZEN_ENDPOINT_SUPPORTED_ONLY' if accepted else 'CLOSE_THIS_FROZEN_ENDPOINT_CHALLENGE_NO_RESCUE'),gains,samples,intervals,indices

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.parse_args();out=BASE/'replay';req(not out.exists(),'append-only replay');out.mkdir(parents=True)
    started=time.monotonic();head,dirty=repository_state(ROOT);bindings=[]
    result=dict(schema='autorole.widar-endpoint-independent-head-replay.v1',stage='replay',complete=False,all_required_proofs_complete=False,
        original_DEV_numeric_files_opened=0,centered_archives_opened=0,parameter_archives_opened=8,new_fits=0,new_network_requests=0,
        source_bindings=bindings,provenance=dict(commit=head,git_status=dirty.splitlines(),argv=sys.argv))
    try:
        cfg=prep.config();bindings.append(file_evidence(prep.CONFIG,purpose='frozen endpoint config'))
        prepare_path=BASE/'prepare/result.json';bindings.append(file_evidence(prepare_path,purpose='authenticated endpoint prepare'))
        members=authenticated_members();reports={name:replay_case(cfg,name,members,bindings) for name in CASES}
        primary_review_path=BASE/'review/result.json';bindings.append(file_evidence(primary_review_path,purpose='frozen endpoint review'))
        primary=json.loads(primary_review_path.read_text());req(primary.get('complete') is True,'complete primary review')
        for item in primary.get('input_bindings',()):verify_file_evidence(item)
        own,gains,samples,intervals,indices=review(cfg,reports)
        for key in ('gates','int8_guards_all_passed','challenge_passed','paired_trials','uncertainty','C_accumulator_and_static_parity_all_passed','no_actor_or_paper_admission','decision'):close(own[key],primary[key],'review '+key)
        artifacts={Path(item['path']).name:item for item in primary.get('artifacts',())};req('paired_bootstrap.npz' in artifacts,'bootstrap artifact binding')
        verify_file_evidence(artifacts['paired_bootstrap.npz'])
        with np.load(artifacts['paired_bootstrap.npz']['path'],allow_pickle=False) as archive:
            saved={key:archive[key].copy() for key in archive.files}
        req(np.array_equal(saved['paired_trial_gains'],gains) and np.array_equal(saved['samples'],samples) and np.array_equal(saved['percentile_intervals'],intervals),'bootstrap arrays')
        result.update(complete=True,all_required_proofs_complete=True,cases=reports,review=own,
            flags=dict(final_raw_rows_exact=True,static_last_four_parity_exact=True,scaler_quantizer_int64_accumulator_exact=True,
                float_int8_probabilities_abs_error_le_1e_minus_12=True,C_accumulator_bytes_exact=True,trial_metrics_perreceiver_exact=True,
                paired_trials_bootstrap_review_gates_exact=True,costs_exact=True,no_actor_admission=True),
            scope='Shared authentication plus independent endpoint feature/head/metric/cost replay; no native optimizer, role, population, physical energy, latency, or RAM claim.')
    except Exception as error: result['terminal_error']=type(error).__name__+': '+str(error)
    result.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if result['elapsed_seconds']>25:result.update(complete=False,all_required_proofs_complete=False,terminal_error='StageBudgetExceeded')
    req(len(json.dumps(plain(result)))<=8<<20,'derived output cap');write_exclusive_json(out/'result.json',plain(result))
    print(json.dumps({key:result.get(key) for key in ('complete','terminal_error')}));return 0 if result['complete'] else 1

if __name__=='__main__':raise SystemExit(main())
