#!/usr/bin/env python3
"""Two frozen post-hoc diagnostics, opening only the 24 existing FIT members."""
from __future__ import annotations
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import yaml
from autorole.models.widar_fit_diagnostics import pair_statistics,factorial_logits,error_summary
from autorole.models.widar_perception import history_rows
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state,write_exclusive_json
ROOT=Path(__file__).resolve().parents[2];CONFIG=ROOT/'configs/tasks/widar_fit_diagnosis_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/widar_fit_diagnosis_v1'

def require(ok,message):
    if not ok:raise ValueError(message)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p,purpose):return file_evidence(Path(p),purpose=purpose)
def load_fit_inputs(*,load_models=True,source_keys=None):
    head,_=repository_state(ROOT);cfg=yaml.safe_load(committed_bytes(CONFIG,ROOT,head))
    require(cfg['schema']=='autorole.widar-fit-diagnosis.v1','frozen diagnosis config')
    require(type(load_models) is bool,'explicit model-loading flag')
    permitted=cfg['information']['FIT_NPZ_keys']
    numeric_keys=permitted if source_keys is None else tuple(source_keys)
    require(len(numeric_keys)==len(set(numeric_keys)) and set(numeric_keys)<=set(permitted)
            and {'cheap_i32','heavy_i8','window_ends_us'}<=set(numeric_keys),'source key allowlist subset')
    parent=None
    with (ROOT/'EXPERIMENT_INDEX.jsonl').open('rb') as stream:
        for line in stream:
            row=json.loads(line)
            if row['id']==cfg['parent']['id']:
                require(hashlib.sha256(line.rstrip(b'\n')).hexdigest()==cfg['parent']['index_row_sha256'],'immutable parent index row')
                parent=row;break
    require(parent is not None,'indexed parent')
    require(parent['raw_result']==cfg['parent']['result'] and parent['raw_result_sha256']==cfg['parent']['result_sha256'],'parent result binding')
    require(sha(ROOT/cfg['parent']['result'])==cfg['parent']['result_sha256'],'parent review SHA')
    table={a['path']:a for a in parent['artifacts']}
    bindings=[bind(CONFIG,'frozen posthoc FIT-only diagnostic'),bind(ROOT/cfg['parent']['result'],'parent negative review bytes only')]
    def verified(path,purpose):
        path=Path(path);path=path if path.is_absolute() else ROOT/path
        relative=str(path.relative_to(ROOT));require(relative in table,'indexed numeric input')
        expected=table[relative];actual=bind(path,purpose)
        require(actual['size_bytes']==expected['size_bytes'] and actual['sha256']==expected['sha256'],'numeric input size/SHA before load')
        bindings.append(actual);return path
    prep=verified(cfg['parent']['prepare'],'parent cohort metadata only')
    require(sha(prep)==cfg['parent']['prepare_sha256'],'prepare pin')
    manifest=json.loads(prep.read_text());members=manifest['members']
    require(manifest['complete'] and len(members)==48,'fixed parent metadata48')
    keys=[(m['gesture'],m['repetition'],m['receiver']) for m in members]
    require(len(set(keys))==48 and set(keys)=={(g,d,r) for g in range(1,7) for d in range(1,5) for r in (1,2)},'exact metadata48')
    for m in members:
        require(m['split']==('FIT' if m['repetition'] in (1,2) else 'DEV') and m['trial_id']==f"g{m['gesture']:02d}_d{m['repetition']:02d}",'split identity')
    selected=[m for m in members if m['split']=='FIT']
    require(len(selected)==24 and all(m['repetition'] in (1,2) for m in selected),'filter FIT before any NPZ open')
    units=[]
    for m in selected:
        path=verified(m['arrays']['path'],'FIT member arrays')
        require(sha(path)==m['arrays']['sha256'],'manifest/index same FIT array')
        with np.load(path,allow_pickle=False) as z:arrays={k:z[k].copy() for k in numeric_keys}
        require(arrays['cheap_i32'].shape==(m['windows'],13) and arrays['heavy_i8'].shape==(m['windows'],16) and m['windows']>=4,'FIT complete windows')
        units.append(dict(meta={k:m[k] for k in ('gesture','repetition','receiver','trial_id','records','windows')},arrays=arrays))
    models={}
    if load_models:
        for profile in ('cheap','full'):
            models[profile]={}
            for kind in ('float','quantized'):
                path=verified(ROOT/cfg['parent']['model_base']/profile/(kind+'_model.npz'),'unchanged FIT model')
                with np.load(path,allow_pickle=False) as z:models[profile][kind]={k:z[k].copy() for k in cfg['information'][kind+'_model_NPZ_keys']}
    return dict(config=cfg,units=units,models=models,input_bindings=bindings)

def diagnose_profile(profile,inputs,out):
    units=inputs['units'];model=inputs['models'][profile]['float'];q=inputs['models'][profile]['quantized']
    raw=[];unit_index=[];ends=[]
    for i,u in enumerate(units):
        z=u['arrays'];x=history_rows(z['cheap_i32'],z['heavy_i8'] if profile=='full' else None)
        raw.append(x);unit_index.extend([i]*len(x));ends.extend(z['window_ends_us'][3:].tolist())
    X=np.vstack(raw);unit_index=np.asarray(unit_index,np.int32);mean=model['mean'];std=model['std']
    require(X.shape==(366,inputs['config']['information']['profiles'][profile]),'fixed FIT readouts366')
    require(np.array_equal(mean,X.mean(0)) and np.array_equal(std,np.maximum(X.std(0),1e-6)),'unchanged FIT scaler')
    standardized=(X-mean)/std;phi=np.clip(standardized,-6,6)/6;centroids=np.stack([phi[unit_index==i].mean(0) for i in range(24)])
    meta=[u['meta'] for u in units]
    blocks={'all':np.arange(X.shape[1])}
    if profile=='full':
        blocks.update(cheap=np.asarray([29*t+c for t in range(4) for c in range(13)]),
                      spectral=np.asarray([29*t+c for t in range(4) for c in range(13,28)]),
                      validity=np.asarray([29*t+28 for t in range(4)]))
    distances={name:pair_statistics(centroids[:,indices],meta) for name,indices in blocks.items()}
    a=factorial_logits(phi,model['theta'],q);perunit=[]
    for i,u in enumerate(units):
        ix=unit_index==i;z=u['arrays'];canonical=z['canonical_i8'];valid=z['grid_valid'].astype(bool)
        require(canonical.shape==(u['meta']['records'],3,30,2),'canonical FIT source shape')
        zero=np.all(canonical==0,axis=(1,2,3));times=z['elapsed_us']
        grid=z['window_ends_us'][:,None]-99000+np.arange(100,dtype=np.int64)*1000
        hold=np.searchsorted(times,grid,side='right')-1;no_past=hold<0;safe=np.maximum(hold,0)
        stale=(~no_past)&(grid-times[safe]>5000)
        zero_grid=(~no_past)&(~stale)&zero[safe]
        require(np.array_equal(valid,~(no_past|stale|zero_grid)),'grid invalidity reasons partition')
        perunit.append(dict(**u['meta'],readouts=int(ix.sum()),
            zero_energy_packets=int(zero.sum()),no_past_grid_points=int(no_past.sum()),
            stale_grid_points=int(stale.sum()),zero_energy_grid_points=int(zero_grid.sum()),
            grid_points=int(valid.size),grid_valid_points=int(valid.sum()),invalid_grid_points=int((~valid).sum()),
            grid_valid_fraction=float(valid.mean()),standardized_clipped_coordinates=int(np.count_nonzero(np.abs(standardized[ix])>6)),
            standardized_total_coordinates=int(standardized[ix].size),errors=error_summary({k:v[ix] for k,v in a.items()})))
    arrays=dict(rawX=X,phi=phi,row_unit=unit_index,readout_ends_us=np.asarray(ends,np.int64),centroids=centroids,**a)
    out.mkdir(parents=True,exist_ok=False);np.savez_compressed(out/'arrays.npz',**arrays)
    report=dict(schema='autorole.widar-FIT-diagnostic-profile.v1',complete=True,profile=profile,rows=len(X),node_trials=24,
                dimension=X.shape[1],units=perunit,distances=distances,rounding=error_summary(a),
                arrays=bind(out/'arrays.npz','FIT diagnostic centroids perrow factorial arrays'))
    write_exclusive_json(out/'result.json',report);return report
def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.parse_args();out=BASE/'primary';out.mkdir(parents=True,exist_ok=False)
    head,dirty=repository_state(ROOT);started=time.monotonic()
    result=dict(schema='autorole.widar-fit-diagnosis-primary.v1',complete=False,
                provenance=dict(commit=head,git_status=dirty.splitlines()),DEV_numeric_files_opened=0,new_fits=0,new_network_requests=0)
    try:
        inputs=load_fit_inputs();profiles={p:diagnose_profile(p,inputs,out/p) for p in ('cheap','full')}
        result.update(profiles=profiles,input_bindings=inputs['input_bindings'],complete=True,
                      parent_opportunity_stays_FALSE=True,publication_goal_ACTIVE=True)
    except Exception as error:result['terminal_error']=type(error).__name__+': '+str(error)
    result['elapsed_seconds']=time.monotonic()-started
    require(sum(p.stat().st_size for p in out.rglob('*') if p.is_file())+len(json.dumps(result))<=8<<20,'derived output cap')
    write_exclusive_json(out/'result.json',result)
    print(json.dumps({k:result.get(k) for k in ('complete','DEV_numeric_files_opened','new_fits','terminal_error')}))
    return 0 if result['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
