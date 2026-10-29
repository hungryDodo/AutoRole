#!/usr/bin/env python3
"""Train-only shared projection: prefix math and cost qualification, no quality fit."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import yaml
import diagnose_widar_fit as source
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,verify_file_evidence,write_exclusive_json

ROOT=Path(__file__).resolve().parents[2];BASE=ROOT/'outputs/p1r_activity/widar_projection_v1'
CONFIG=ROOT/'configs/tasks/widar_projection_v1.yaml'
MODES=('incoherent','uniform','f12_pca','f21_pca');ENDS=np.arange(1,11,dtype=np.int64)*100000
def req(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)
def plain(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:plain(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [plain(x) for x in v]
    return v

def config():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    req(cfg['schema']=='autorole.widar-projection.v1','projection config')
    req(sha(ROOT/cfg['parent']['result'])==cfg['parent']['sha256'],'parent source review SHA')
    req(sha(ROOT/cfg['source']['existing_loader_config'])==cfg['source']['existing_loader_config_sha256'],'existing FIT scope unchanged')
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as f:
        for line in f:
            row=json.loads(line)
            if row['id']==cfg['parent']['id']:
                req(hashlib.sha256(line).hexdigest()==cfg['parent']['index_row_sha256_including_LF'],'parent indexed line with LF');break
        else:raise ValueError('missing indexed source review')
    return cfg

def load_sources():
    """Shared authentication only; projectors and numerical replay remain separate."""
    config();data=source.load_fit_inputs(load_models=False,source_keys=('canonical_i8','elapsed_us','cheap_i32','heavy_i8','window_ends_us','grid_valid'))
    units=[]
    for item in data['units']:
        z=item['arrays'];c=z['canonical_i8'];t=z['elapsed_us']
        req(c.dtype==np.int8 and c.shape==(item['meta']['records'],3,30,2)
            and t.dtype==np.int64 and t.shape==(len(c),) and t[0]==0 and np.all(np.diff(t)>=0) and t[-1]>=1000000,'qualified full oldFIT source')
        req(np.array_equal(z['window_ends_us'][:10],ENDS),'all ten endpoint windows')
        n=int(np.searchsorted(t,1000000,side='right'))
        units.append(dict(meta={k:item['meta'][k] for k in ('gesture','repetition','receiver','trial_id')},
            canonical_i8=c[:n].copy(),elapsed_us=t[:n].copy(),cheap_i32=z['cheap_i32'][:10].copy(),
            heavy_i8=z['heavy_i8'][:10].copy(),grid_valid=z['grid_valid'][:10].copy()))
    keys=[(u['meta']['gesture'],u['meta']['repetition'],u['meta']['receiver']) for u in units]
    req(len(keys)==24 and len(set(keys))==24 and set(keys)=={(g,d,r) for g in range(1,7) for d in (1,2) for r in (1,2)},'exact24FIT scope')
    return dict(units=units,input_bindings=data['input_bindings'])

def prepare(cfg,out):
    from autorole.data.widar_projection import window_samples,operator,covariance
    data=load_sources();reports={};total=0
    for rep in (1,2):
        units=[u for u in data['units'] if u['meta']['repetition']==rep]
        req(len(units)==12,'all12nodes each training repetition')
        canon=[];times=[];offsets=[0];covs=[];cheap=[];heavy=[];masks=[];valid_counts=[];metadata=[]
        for u in units:
            windows=[window_samples(u['canonical_i8'],u['elapsed_us'],int(t)) for t in ENDS]
            features=np.asarray([operator(w,'incoherent')['heavy_i8'] for w in windows],np.int8)
            valid=np.asarray([w['grid_valid'] for w in windows],np.uint8)
            req(np.array_equal(features,u['heavy_i8']) and np.array_equal(valid,u['grid_valid']),'all baseline features/masks exact before calibration')
            C=covariance(windows);req(C.shape==(60,60) and C.dtype==np.complex128,'node covariance contract')
            n=len(u['elapsed_us']);initial=int((u['elapsed_us']==0).sum())
            req(int(u['cheap_i32'][:,0].sum())+initial==n,'every prefix observation charged')
            canon.append(u['canonical_i8']);times.append(u['elapsed_us']);offsets.append(offsets[-1]+n);covs.append(C)
            cheap.append(u['cheap_i32']);heavy.append(features);masks.append(valid);valid_counts.append(valid.sum(1))
            metadata.append(dict(**u['meta'],prefix_records=n,initial_records=initial,
                window_packet_counts=[w['counts'] for w in windows]))
        path=out/f'inputs_rep{rep}.npz'
        np.savez_compressed(path,canonical_i8=np.concatenate(canon),elapsed_us=np.concatenate(times),unit_offsets=np.asarray(offsets,np.int32),
            covariances=np.asarray(covs,np.complex128),cheap_i32=np.asarray(cheap,np.int32),baseline_heavy_i8=np.asarray(heavy,np.int8),
            reference_grid_valid=np.asarray(masks,np.uint8),valid_counts=np.asarray(valid_counts,np.int64))
        reports[str(rep)]=dict(arrays=ev(path,'only this repetition prefix inputs and node covariances'),units=metadata)
        total+=offsets[-1]
    return dict(repetitions=reports,prefix_records=total,node_trials=24,whole_trials=12,
        input_bindings=data['input_bindings'],baseline_windows_exact=240,no_modelparameter_archives_or_originalDEV=True,
        oldFIT_full_precomputed_keys_loaded_then_prefixslice=True,no_new_CSI_decode=True)

def prepared(rep):
    req(rep in (1,2),'only two frozen FIT repetitions')
    report=load(BASE/'prepare/result.json');req(report['complete'] and report['config']['sha256']==sha(CONFIG),'same complete preparation')
    group=report['repetitions'][str(rep)];verify_file_evidence(group['arrays'])
    return group

def calibrate(cfg,fold,out):
    from autorole.data.widar_projection import fit_projection
    req(fold in ('f12','f21'),'only two frozen calibration folds')
    rep=1 if fold=='f12' else 2;group=prepared(rep)
    req(len(group['units'])==12 and all(u['repetition']==rep for u in group['units']),'training repetition before numeric load')
    with np.load(group['arrays']['path'],allow_pickle=False) as z:covs=z['covariances'];valid=z['valid_counts']
    C=covs.mean(axis=0);fit=fit_projection(C)
    np.savez_compressed(out/'arrays.npz',covariance=C,vector=fit['vector'],eigenvalues=fit['eigenvalues'])
    n=int(valid.sum());nonempty=int((valid>0).sum());sum_terms=int(np.maximum(valid-1,0).sum())
    calibration_cost=dict(training_node_trials=12,whole_trials=6,windows=120,valid_grid_contributions=n,
        complex_Gram_scalar_products=3600*n,complex_Gram_reduction_additions=3600*sum_terms,
        Gram_reference_real_multiplications=4*3600*n,Gram_reference_real_additions=2*3600*(n+sum_terms),
        window_covariance_real_divisions=7200*nonempty,empty_window_zero_terms=120-nonempty,
        node_covariance_complex_matrix_means_10terms=12,fold_covariance_complex_matrix_mean_12terms=1,
        Hermitian_eigendecompositions_60x60=1,eigensolver_primitive_operations_UNKNOWN=True,
        named_covariance_bytes=57600,coefficient_bytes=960,fit_uses_no_numeric_labels=True)
    packet_work={}
    for u in group['units']:
        for w in u['window_packet_counts']:
            for k,v in w.items():packet_work[k]=packet_work.get(k,0)+v
    calibration_cost.update(prefix_records=sum(u['prefix_records'] for u in group['units']),
        window_packet_reference_work=packet_work,
        centering_real_addsubtract=int(np.sum(120*(2*valid+np.maximum(valid-1,0)))),
        centering_real_divisions=120*nonempty,FFT_for_calibration=0)
    return dict(fold=fold,training_repetition=rep,training_units=group['units'],
        diagnostics={k:v for k,v in fit.items() if k not in ('vector','eigenvalues')},calibration_cost=calibration_cost,
        arrays=ev(out/'arrays.npz','frozen shared training-only projector'),input_bindings=[group['arrays']],
        projection_calibrations=1,classifier_fits=0,label_free_on_label_balanced_cohort=True)

def vectors():
    result={}
    for fold in ('f12','f21'):
        p=BASE/f'calibration/{fold}/result.json';r=load(p)
        req(r['complete'] and r['config']['sha256']==sha(CONFIG) and r['training_repetition']==(1 if fold=='f12' else 2),'exact fold-bound projector')
        verify_file_evidence(r['arrays'])
        with np.load(r['arrays']['path'],allow_pickle=False) as z:result[fold+'_pca']=z['vector'].copy()
    return result

def operators(cfg,rep,out):
    from autorole.data.widar_projection import window_samples,operator
    from autorole.data.widar_frontend import HANN,FREQUENCY_INDICES
    group=prepared(rep);vs=vectors();heavy=np.empty((4,12,10,16),np.int8);power=np.empty((4,12,10,15),np.float64)
    masks=np.empty((12,10,100),np.uint8)
    costs={m:dict(legacy=dict(heavy_jobs=120,counts={}),static_endpoint=dict(heavy_jobs=48,counts={}),
        coefficient_payload_bytes=0 if m=='incoherent' else 8 if m=='uniform' else 960) for m in MODES}
    perwindow=[];maxdiff=0.;checks=dict(prefix=0,uniform_compilation=0,linearity=0,static_suffix=0)
    with np.load(group['arrays']['path'],allow_pickle=False) as z:
        canon=z['canonical_i8'];times=z['elapsed_us'];offset=z['unit_offsets'];baseline=z['baseline_heavy_i8'];expected_masks=z['reference_grid_valid']
    for u in range(12):
        c=canon[offset[u]:offset[u+1]];t=times[offset[u]:offset[u+1]]
        for k,end in enumerate(ENDS):
            mode_counts={}
            sample=window_samples(c,t,int(end));n=int(np.searchsorted(t,end,side='right'));prefix=window_samples(c[:n],t[:n],int(end))
            req(np.array_equal(sample['centered'],prefix['centered']) and sample['counts']==prefix['counts'],'centered packet prefix invariance')
            masks[u,k]=sample['grid_valid'];basefreq=np.fft.fft(sample['centered'].T*HANN[None,:],n=128,axis=1)[:,FREQUENCY_INDICES]
            for mi,mode in enumerate(MODES):
                kind='pca' if mode.endswith('_pca') else mode;w=vs.get(mode)
                actual=operator(sample,kind,w);other=operator(prefix,kind,w)
                for key in ('heavy_i8','power15'):req(np.array_equal(actual[key],other[key]),'all-mode exact frozen-vector prefix '+key)
                checks['prefix']+=1;heavy[mi,u,k]=actual['heavy_i8'];power[mi,u,k]=actual['power15']
                if kind!='incoherent':
                    vector=np.ones(60,np.complex128)/np.sqrt(60) if kind=='uniform' else w
                    mixed=basefreq.T@vector;reference=mixed.real*mixed.real+mixed.imag*mixed.imag
                    delta=float(np.max(np.abs(reference-actual['power15'])));maxdiff=max(maxdiff,delta);req(delta<=1e-10,'projection FFT linearity')
                    q=np.zeros(16,np.int8);total=float(reference.sum())
                    if total>0:q[:15]=np.rint(127*reference/total).astype(np.int8)
                    q[15]=actual['heavy_i8'][15];req(np.array_equal(q,actual['heavy_i8']),'linearity final int8 exact');checks['linearity']+=1
                if kind=='uniform':
                    dense=operator(sample,'pca',np.ones(60,np.complex128)/np.sqrt(60))
                    req(np.array_equal(dense['heavy_i8'],actual['heavy_i8']) and np.max(np.abs(dense['power15']-actual['power15']))<=1e-10,'compiled uniform exact int8')
                    checks['uniform_compilation']+=1
                mode_counts[mode]=actual['counts']
                for schedule in ('legacy','static_endpoint'):
                    if schedule=='static_endpoint' and k<6:continue
                    for name,value in actual['counts'].items():
                        if name!='FFT_length':costs[mode][schedule]['counts'][name]=costs[mode][schedule]['counts'].get(name,0)+value
            perwindow.append(dict(unit=u,end_us=int(end),packet_counts=sample['counts'],mode_counts=mode_counts))
            req(np.array_equal(heavy[0,u,k],baseline[u,k]) and np.array_equal(masks[u,k],expected_masks[u,k]),'baseline unchanged')
        # An independent invocation of just the last four jobs keeps final feature history.
        for mode_index,mode in enumerate(MODES):
            kind='pca' if mode.endswith('_pca') else mode
            for k in range(6,10):
                value=operator(window_samples(c,t,int(ENDS[k])),kind,vs.get(mode))
                req(np.array_equal(value['heavy_i8'],heavy[mode_index,u,k]),'static suffix history parity')
            checks['static_suffix']+=1
    np.savez_compressed(out/'arrays.npz',heavy_i8=heavy,power15=power,grid_valid=masks)
    return dict(repetition=rep,mode_order=list(MODES),units=group['units'],checks=checks,max_linearity_power_abs_error=maxdiff,
        costs=costs,window_packet_work=perwindow,all_baseline_windows_exact=120,
        common_cost=dict(captured_prefix_records=int(len(canon)),logged_prefix_bytes_reference=215*int(len(canon)),
            cheap_header_numeric_fields_reference=6*int(len(canon)),named_reference_bytes=20,history_bytes_full=272,
            rawbuffer_capacity_bytes_reference=110080,fixed_tables_bytes=920,centering_order_is_unoptimized_reference_not_minimum_work=True,
            packet_decode_calls_are_required_bitcodec_charges_not_new_raw_bitdecode_benchmark=True),
        arrays=ev(out/'arrays.npz','all four frozen operators on complete repetition'),
        input_bindings=[group['arrays']]+[ev(BASE/f'calibration/{f}/result.json','fold-bound frozen coefficients') for f in ('f12','f21')],
        no_classifier_fit_or_quality_prediction=True,conditional_frozen_model_prefix_invariance=True)

def review(cfg):
    reports=[load(BASE/f'operators/rep{r}/result.json') for r in (1,2)]
    req(all(r['complete'] and r['config']['sha256']==sha(CONFIG) for r in reports),'both complete repetitions')
    independent=[load(BASE/f'replay/{stage}/result.json') for stage in ('calibration','rep1','rep2')]
    req(all(r['complete'] and r['all_required_proofs_complete'] for r in independent),'independent calibration,features,costs before qualification')
    return dict(operator_qualified=True,node_trials=24,whole_trials=12,windows=240,mode_windows=960,
        checks={k:sum(r['checks'][k] for r in reports) for k in reports[0]['checks']},
        projection_calibrations=2,classifier_fits=0,new_network_requests=0,no_new_units_or_quality_claim=True,
        independent_calibration_features_and_costs_passed=True,
        decision='ORDINARY_CAUSAL_OPERATOR_QUALIFIED_ONLY_SEPARATE_MATCHED_QUALITY_PROTOCOL_REQUIRED',publication_goal_ACTIVE=True,
        input_bindings=[ev(BASE/f'operators/rep{r}/result.json','all operator windows') for r in (1,2)])

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','calibrate','operators','review'));p.add_argument('case',nargs='?');a=p.parse_args();cfg=config()
    name='calibration/'+a.case if a.stage=='calibrate' else 'operators/rep'+a.case if a.stage=='operators' else a.stage
    out=BASE/name;out.mkdir(parents=True,exist_ok=False);head,dirty=repository_state(ROOT)
    result=dict(schema='autorole.widar-projection-qualification.v1',complete=False,config=ev(CONFIG,'frozen operator and cost contract'),provenance=dict(commit=head,git_status=dirty.splitlines()))
    try:
        value=prepare(cfg,out) if a.stage=='prepare' else calibrate(cfg,a.case,out) if a.stage=='calibrate' else operators(cfg,int(a.case),out) if a.stage=='operators' else review(cfg)
        result.update(value,complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    req(len(json.dumps(plain(result)))+sum(p.stat().st_size for p in out.rglob('*') if p.is_file())<=8<<20,'derived stage cap')
    write_exclusive_json(out/'result.json',plain(result));print(json.dumps({k:result.get(k) for k in ('complete','fold','repetition','operator_qualified','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
