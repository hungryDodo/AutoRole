#!/usr/bin/env python3
"""Posthoc diagnosis on already consumed FIT/S04 data; no training or acquisition."""
from __future__ import annotations
import hashlib,json,resource,subprocess,sys,time
from pathlib import Path
import numpy as np
import yaml
import run_dipco_base_pilot as fit_parent
import evaluate_dipco_convex_check as dev_parent
from autorole.data.activity_diagnostics import nearest_support,occupancy_diagnostics
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=fit_parent.ROOT;CONFIG=ROOT/'configs/tasks/dipco_error_audit_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_error_audit_v1'
MODULES=tuple(dict.fromkeys((*fit_parent.MODULES,*dev_parent.EVALUATION_MODULES,'src/autorole/data/activity_diagnostics.py','scripts/data/audit_dipco_errors.py')))


def require(value,message):
    if not value:raise ValueError(message)


def authenticate(cfg):
    bindings={};seen=set();roots={}
    def bind(item):
        path=Path(item['path']);path=path if path.is_absolute() else ROOT/path
        require(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(ROOT),'safe cached binding')
        identity=(item['size_bytes'],item['sha256'])
        if str(path) not in bindings:
            require(path.stat().st_size==identity[0] and hashlib.sha256(path.read_bytes()).hexdigest()==identity[1],'entire source graph before numerical decode')
            bindings[str(path)]=file_evidence(path,purpose='authenticated_consumed_source')
        else:require((bindings[str(path)]['size_bytes'],bindings[str(path)]['sha256'])==identity,'consistent graph binding')
        return path
    def walk(path):
        if path in seen:return
        seen.add(path);report=json.loads(path.read_bytes())
        for item in report.get('input_bindings',[])+report.get('artifacts',[]):
            child=bind(item)
            if child.name=='result.json' and (ROOT/'outputs') in child.resolve().parents:walk(child)
    for key in ('convex_fit_result','S04_result','S04_replay'):
        path=ROOT/cfg['source'][key];bind({'path':str(path),'size_bytes':path.stat().st_size,'sha256':cfg['source'][key+'_sha256']})
        roots[key]=json.loads(path.read_bytes());require(roots[key]['complete'],'complete parent')
        walk(path)
    for key in ('convex_fit_result','S04_result'):
        p=roots[key]['provenance']
        for module,digest in p['module_sha256'].items():
            raw=subprocess.check_output(['git','show',f"{p['commit']}:{module}"],cwd=ROOT)
            require(hashlib.sha256(raw).hexdigest()==digest,'historical producer code pins')
    require(roots['convex_fit_result']['all_optimization_certified'] and roots['S04_result']['exploratory_screen'] is False,'preserve accurate FIT and negative S04')
    return roots,list(bindings.values())


def normalized_rows(path,session,blob):
    raw=path.read_bytes();require(hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==blob,'fine source Git blob')
    rows=json.loads(raw);require(all(r['session_id']==session for r in rows),'fixed source session')
    return [{'speaker':r['speaker_id'],'start':r['start_time']['close-talk'],'end':r['end_time']['close-talk']} for r in rows]


def detailed(y,prediction):
    confusion=np.zeros((3,3),np.int64);np.add.at(confusion,(y,prediction),1);classes=[]
    for c in range(3):
        tp=int(confusion[c,c]);truth=int(confusion[c].sum());pred=int(confusion[:,c].sum())
        classes.append({'class':c,'truth_ticks':truth,'predicted_ticks':pred,'recall':tp/truth if truth else None,
                        'precision':tp/pred if pred else 0.,'F1':2*tp/(truth+pred) if truth+pred else 0.})
    return {'unique_ticks':len(y),'confusion':confusion.tolist(),'class_metrics':classes,
            'accuracy':float(np.trace(confusion)/len(y)) if len(y) else None,
            'macroF1':float(np.mean([r['F1'] for r in classes])) if len(y) else None,
            'error_count':int(len(y)-np.trace(confusion))}


def audit(cfg,out,report,parents):
    sources={
        'FIT':('S02',ROOT/'outputs/p1r_activity/dipco_base_pilot_v1/reference/S02.json',('P05','P06','P07','P08'),'38a7dd376aa6f5966e33902e13f8746f38a01051'),
        'DEV':('S04',ROOT/'outputs/p1r_activity/dipco_convex_check_v1/reference/S04.json',('P13','P14','P15','P16'),'e234d0713eee4350232a201b11efabf2c98bec4e')}
    occupancy={};arrays={}
    for split,(session,path,speakers,blob) in sources.items():
        data=occupancy_diagnostics(normalized_rows(path,session,blob),speakers=speakers)
        prefix='outputs/p1r_activity/dipco_base_pilot_v1' if split=='FIT' else 'outputs/p1r_activity/dipco_convex_check_v1'
        with np.load(ROOT/prefix/'reference/reference.npz',allow_pickle=False) as saved:
            require(np.array_equal(data['target_ids'],saved['target_ids']) and np.array_equal(data['reference_counts'],saved['reference_count']),'whole original targets unchanged')
        for key in ('target_ids','reference_counts','changing_window_mask'):arrays[f'{split}_{key}']=data.pop(key)
        occupancy[split]=data
    fit_audit=json.loads((ROOT/'outputs/p1r_activity/dipco_signal_prefix_v1/audit/result.json').read_bytes())
    fit_band,fit_cheap=fit_parent.verified_features(fit_audit)
    dev_base=ROOT/'outputs/p1r_activity/dipco_convex_check_v1'
    dev_band,dev_cheap=dev_parent._features(dev_base/'audit/diagnostic.npz',[dev_base/n/'prefix.wav' for n in ('U01','U02','U03')])
    models={};supports={}
    with np.load(dev_base/'evaluation/predictions.npz',allow_pickle=False) as prediction_archive:
        dev_predictions={p:prediction_archive[p+'_predictions'].copy() for p in ('band_linear','cheap_rbf')}
    for model_row in parents['convex_fit_result']['models']:
        profile=model_row['profile'];fi,de=(fit_band,dev_band) if profile=='band_linear' else (fit_cheap,dev_cheap)
        with np.load(model_row['artifact']['path'],allow_pickle=False) as model:
            fit_prediction=model['FIT_wire_posteriors'].argmax(axis=2)
            mean,std=model['mean'].copy(),model['std'].copy()
        prepare=lambda x:np.clip((x.reshape(540,-1)-mean)/std,-6,6)/6
        support=nearest_support(prepare(fi),prepare(de),np.repeat(np.arange(180),3),quantile=cfg['audit']['support_quantile'])
        supports[profile]={key:value for key,value in support.items() if not isinstance(value,np.ndarray)}
        for key,value in support.items():
            if isinstance(value,np.ndarray):arrays[f'{profile}_{key}']=value
        quality={}
        for split,pred in (('FIT',fit_prediction),('DEV',dev_predictions[profile])):
            y=arrays[f'{split}_target_ids'];change=arrays[f'{split}_changing_window_mask']
            quality[split]={}
            for stratum,mask in (('all',np.ones(180,bool)),('constant',~change),('changing',change)):
                quality[split][stratum]=[detailed(y[mask],pred[mask,node]) for node in range(3)]
            expected=(model_row['FIT_resubstitution_quality_only'] if split=='FIT' else parents['S04_result']['models'][profile]['per_node_quality'])
            require(all(q['confusion']==e['confusion'] and np.isclose(q['macroF1'],e['macroF1'],atol=1e-12) for q,e in zip(quality[split]['all'],expected)),'original whole-sample scores retained')
        dev_y=np.repeat(arrays['DEV_target_ids'],3);dev_change=np.repeat(arrays['DEV_changing_window_mask'],3)
        support_groups={}
        for label,mask in [('all',np.ones(540,bool)),*((f'class{c}',dev_y==c) for c in range(3)),('constant',~dev_change),('changing',dev_change)]:
            distance=support['DEV_distance'][mask]
            support_groups[label]={'correlated_node_rows':len(distance),'median_distance':float(np.median(distance)) if len(distance) else None,
                                   'outside_fraction':float(np.mean(support['DEV_outside_mask'][mask])) if len(distance) else None}
        supports[profile]['DEV_groups']=support_groups;models[profile]=quality
    np.savez_compressed(out/'diagnostic_arrays.npz',**arrays)
    report.update(complete=True,occupancy=occupancy,models=models,support=supports,
                  original_S04_primary_screen=False,original_S04_scores_changed=False,no_model_fitted=True,no_new_source_values_opened=True,
                  diagnosis_is_posthoc_not_causal_attribution=True,correlated_nodes_and_windows_not_population_repetitions=True)


def main():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.error-audit.v1' and cfg['status']=='frozen_posthoc_diagnosis_of_consumed_FIT_and_S04','frozen posthoc audit')
    out=fit_parent.headers.metadata.output_guard(BASE/'audit');out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'schema':'autorole.dipco.error-audit-result.v1','complete':False,'provenance':{'commit':head,'git_status':dirty.splitlines(),
            'config':str(CONFIG.relative_to(ROOT)),'config_sha256':hashlib.sha256(raw).hexdigest(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,
            'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}}
    try:
        fit_parent.headers.metadata.archive.establish_resources();report['resources']=fit_parent.headers.metadata.archive.resource_gate()
        parents,bindings=authenticate(cfg);report['input_bindings']=bindings;audit(cfg,out,report,parents)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='posthoc_error_decomposition') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    require(len(body)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'output cap')
    fit_parent.headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({k:report.get(k) for k in ('complete','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
