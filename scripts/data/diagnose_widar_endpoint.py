#!/usr/bin/env python3
"""Consumed fixed endpoint geometry, with authenticated source/scaler boundaries."""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import yaml
import diagnose_widar_fit as oldfit
import prepare_widar_endpoint as challenge
from autorole.models.widar_reference import reference_rows
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'outputs/p1r_activity/widar_endpoint_diagnosis_v1'
CONFIG=ROOT/'configs/tasks/widar_endpoint_diagnosis_v1.yaml'
CASES=('f12_cheap_raw','f12_full_raw','f21_cheap_raw','f21_full_raw')

def req(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def ev(p,purpose):return file_evidence(Path(p),purpose=purpose)
def plain(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [plain(v) for v in x]
    return x

def config():
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    req(cfg['schema']=='autorole.widar-endpoint-diagnosis.v1','diagnostic config schema')
    for path,key in [('result','sha256'),('frozen_config','config_sha256')]:
        req(sha(ROOT/cfg['parent'][path])==cfg['parent'][key],'parent '+path+' SHA')
    return cfg

def parent_row(cfg):
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as stream:
        for line in stream:
            row=json.loads(line)
            if row['id']==cfg['parent']['id']:
                req(hashlib.sha256(line).hexdigest()==cfg['parent']['index_row_sha256_including_LF'],'exact indexed parent line with LF')
                req(row['raw_result']==cfg['parent']['result'] and row['raw_result_sha256']==cfg['parent']['sha256'],'parent indexed review')
                return row
    raise ValueError('missing indexed parent')

def endpoint_unit(meta,cheap,heavy,ends):
    # Old FIT arrays were already consumed in full; no later window enters this analysis.
    req(cheap.dtype==np.int32 and heavy.dtype==np.int8 and ends.dtype==np.int64,'feature source dtypes')
    hit=np.flatnonzero(ends==1000000);req(len(hit)==1 and int(hit[0])==9,'exact source one-second endpoint')
    req(np.array_equal(ends[:10],np.arange(1,11)*100000),'first ten source endpoints')
    req(cheap.ndim==2 and cheap.shape[1]==13 and heavy.shape==(len(cheap),16)
        and ends.shape==(len(cheap),),'source feature shape')
    return dict(meta={k:meta[k] for k in ('gesture','repetition','receiver','trial_id')},
        cheap_i32=cheap[:10].copy(),heavy_i8=heavy[:10].copy())

def load_sources():
    """Shared authentication/selection only; callers own all numerical diagnostics."""
    cfg=config();parent=parent_row(cfg);table={a['path']:a for a in parent['artifacts']}
    bindings=[ev(CONFIG,'frozen consumed endpoint diagnostic'),ev(ROOT/cfg['parent']['result'],'negative challenge review')]
    def verified(path,purpose):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        relative=str(path.relative_to(ROOT));req(relative in table,'indexed challenge input')
        actual=ev(path,purpose);expected=table[relative]
        req(actual['sha256']==expected['sha256'] and actual['size_bytes']==expected['size_bytes'],'challenge size/SHA before values')
        bindings.append(actual);return path
    # The existing loader rejects original DEV before opening any NPZ.
    fit=oldfit.load_fit_inputs(load_models=False,source_keys=('cheap_i32','heavy_i8','window_ends_us'))
    bindings.extend(fit['input_bindings']);units=[]
    for unit in fit['units']:
        a=unit['arrays'];units.append(endpoint_unit(unit['meta'],a['cheap_i32'],a['heavy_i8'],a['window_ends_us']))
    manifest_path=verified(challenge.BASE/'prepare/result.json','all48 consumed challenge metadata')
    manifest=load(manifest_path);parentcfg=challenge.config();expected=challenge.catalog(parentcfg)['members']
    req(manifest['complete'] and len(manifest['members'])==48 and manifest['config']['sha256']==sha(challenge.CONFIG),'complete pinned challenge manifest')
    for m,e in zip(manifest['members'],expected):
        req(all(m[k]==v for k,v in e.items()),'exact challenge selector before NPZ')
        req(m['complete'] and m['full_DEFLATE_EOF_size_CRC'] and m['windows']==10,'complete prefix member')
        path=verified(m['arrays']['path'],'consumed challenge prefix features')
        req(sha(path)==m['arrays']['sha256'],'same manifest/source SHA')
        with np.load(path,allow_pickle=False) as z:
            unit=endpoint_unit(m,z['cheap_i32'],z['heavy_i8'],z['window_ends_us'])
        units.append(unit)
    actual=[(u['meta']['gesture'],u['meta']['repetition'],u['meta']['receiver']) for u in units]
    wanted={(g,d,r) for g in range(1,7) for d in (1,2,5,6,7,8) for r in (1,2)}
    req(len(actual)==72 and len(set(actual))==72 and set(actual)==wanted,'all72 exact node-trials')
    scalers={}
    for case in CASES:
        path=ROOT/parentcfg['models']['base']/case/'float_model.npz'
        req(sha(path)==parentcfg['models'][case]['float'],'unchanged RAW scaler archive SHA')
        bindings.append(ev(path,'ONLYmean_std keys from unchanged RAW archive'))
        with np.load(path,allow_pickle=False) as z:scalers[case]={k:z[k].copy() for k in ('mean','std')}
        d=60 if '_cheap_' in case else 124
        req(all(v.dtype==np.float64 and v.shape==(d,) and np.isfinite(v).all() for v in scalers[case].values())
            and np.all(scalers[case]['std']>=1e-6),'frozen scaler contract')
    return dict(units=units,scalers=scalers,input_bindings=bindings)

def raw_rows(units,profile):
    return np.asarray([reference_rows(u['cheap_i32'],u['heavy_i8'] if profile=='full' else None)['X'][-1] for u in units],np.float64)

def primary(cfg,case,out):
    from autorole.models.widar_endpoint_diagnosis import endpoint_diagnosis
    data=load_sources();profile=case.split('_')[1];X=raw_rows(data['units'],profile)
    stats=endpoint_diagnosis(X,[u['meta'] for u in data['units']],**data['scalers'][case],profile=profile)
    np.savez_compressed(out/'arrays.npz',rawX=X,**stats['arrays'])
    return dict(case=case,profile=profile,blocks=stats['blocks'],groups=stats['groups'],clipping=stats['clipping'],
        unit_metadata=[u['meta'] for u in data['units']],
        node_trials=72,whole_trials=36,FIT_node_trials=24,CHALLENGE_node_trials=48,
        input_bindings=data['input_bindings'],no_fit=True,no_new_predictions=True,
        source_NPZ_key_scope='onlycheap_heavy_ends_andmodelmean_std_no_theta_quantized_originalDEV_orfutureCSI',
        arrays=ev(out/'arrays.npz','rawendpoint rows and complete paired geometry'))

def decision(cfg,reports):
    eps=cfg['decision']['sign_epsilon_MSE'];contrasts={}
    for fold in ('f12','f21'):
        report=reports[fold+'_full_raw'];contrasts[fold]={}
        for rx in (1,2):
            selected={g['comparison']:g for g in report['groups'] if g['receiver']==rx and g['space']=='phi' and g['block']=='all'}
            fit=selected['FIT_FIT'];cross=selected['CHALLENGE_FIT'];within=selected['CHALLENGE_CHALLENGE']
            displacement=cross['mean_same_MSE']-fit['mean_same_MSE']
            flags=dict(cross_class_gap=bool(cross['between_minus_same_MSE']>eps),
                within_challenge_class_gap=bool(within['between_minus_same_MSE']>eps),displacement=bool(displacement>eps))
            contrasts[fold][str(rx)]=dict(FIT_same_MSE=fit['mean_same_MSE'],CHALLENGE_FIT_same_MSE=cross['mean_same_MSE'],
                cross_class_gap_MSE=cross['between_minus_same_MSE'],within_challenge_class_gap_MSE=within['between_minus_same_MSE'],
                displacement_MSE=displacement,flags=flags)
    compatible=all(all(r['flags'].values()) for f in contrasts.values() for r in f.values())
    return dict(contrasts=contrasts,training_diversity_compatible=compatible,
        decision='DIRECTIONAL_GEOMETRY_COMPATIBLE_ONLY' if compatible else 'MIXED_GEOMETRY_REDIRECT_ENCODER_TASK_EVIDENCE',
        no_causal_drift_insufficient_training_or_feature_absence_proof=True,no_actor_or640_rescue=True,publication_goal_ACTIVE=True)

def review(cfg):
    reports={case:load(BASE/f'primary/{case}/result.json') for case in CASES}
    req(all(r['complete'] and r['config']['sha256']==sha(CONFIG) for r in reports.values()),'all4 primary results')
    return {**decision(cfg,reports), 'input_bindings':[ev(BASE/f'primary/{case}/result.json','all4 diagnostic cases') for case in CASES]}

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('stage',choices=(*CASES,'review'));a=ap.parse_args();cfg=config()
    out=BASE/('review' if a.stage=='review' else 'primary/'+a.stage);out.mkdir(parents=True,exist_ok=False)
    head,dirty=repository_state(ROOT);result=dict(schema='autorole.widar-endpoint-diagnosis.v1',complete=False,
        config=ev(CONFIG,'prospective consumed-data analysis plan'),provenance=dict(commit=head,git_status=dirty.splitlines()))
    try:result.update(review(cfg) if a.stage=='review' else primary(cfg,a.stage,out),complete=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    req(len(json.dumps(plain(result)))+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'derived stage cap')
    write_exclusive_json(out/'result.json',plain(result))
    print(json.dumps({k:result.get(k) for k in ('complete','case','training_diversity_compatible','terminal_error')}));return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
