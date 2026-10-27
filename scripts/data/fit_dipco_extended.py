#!/usr/bin/env python3
"""One FIT-data extension and an explicitly consumed-development comparison."""
from __future__ import annotations
import argparse,json,resource,sys,time
from pathlib import Path
import numpy as np
import yaml
import collect_dipco_fit_extension as collector
import audit_dipco_errors as history
import evaluate_dipco_convex_check as old_eval
from autorole.models.convex_activity import fit_convex,predict_proba
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=collector.ROOT;BASE=collector.BASE;MODULES=tuple(dict.fromkeys((*collector.MODULES,*history.MODULES,'scripts/data/fit_dipco_extended.py')))


def require(x,message):
    if not x:raise ValueError(message)


def load():
    cfg,pcfg,prov,bindings=collector.load();source=cfg['source']
    aliases={'convex_fit_result':'old_fit_result','S04_result':'old_DEV_result','S04_replay':'old_DEV_replay'}
    inherited={'source':{k:source[v] for k,v in aliases.items()}}
    inherited['source'].update({k+'_sha256':source[v+'_sha256'] for k,v in aliases.items()})
    parents,oldbindings=history.authenticate(inherited);bindings.extend(oldbindings)
    audit_path=BASE/'audit/result.json';audit=json.loads(audit_path.read_bytes())
    require(audit['complete'] and audit['gate']['coarse_source_consistency_eligible'] and collector._stable(audit['provenance'])==collector._stable(prov),'complete eligible tail with frozen provenance')
    for item in audit['input_bindings']+audit['artifacts']:
        p=Path(item['path']);require(p.is_file() and not p.is_symlink() and p.stat().st_size==item['size_bytes'] and collector.signal.headers.metadata.sha(p.read_bytes())==item['sha256'],'all tail inputs before numerical decode')
    bindings.extend(audit['input_bindings']+audit['artifacts']+[file_evidence(audit_path,purpose='eligible_FIT_tail_audit')])
    coverage=json.loads((ROOT/source['coverage_result']).read_bytes())
    provenance=dict(prov,module_sha256={p:collector.signal.headers.metadata.sha(committed_bytes(ROOT/p,ROOT,prov['commit'])) for p in MODULES})
    return cfg,provenance,bindings,parents,coverage


def fit(cfg,out,report,parents,coverage):
    old_audit=json.loads((ROOT/'outputs/p1r_activity/dipco_signal_prefix_v1/audit/result.json').read_bytes())
    band0,cheap0=history.fit_parent.verified_features(old_audit)
    with np.load(BASE/'audit/diagnostic.npz',allow_pickle=False) as data:band1=data['features'].copy()
    cheap1=np.empty((180,3,2))
    for node,name in enumerate(collector.NODES):
        pcm=np.fromfile(BASE/name/'pcm.bin',dtype='<i2').reshape(180,16000)
        cheap1[:,node,0]=np.log1p(np.sqrt(np.mean(pcm.astype(np.float64)**2,axis=1)))
        cheap1[:,node,1]=np.mean(np.signbit(pcm[:,:-1])!=np.signbit(pcm[:,1:]),axis=1)
    reference=next(Path(item['path']) for item in coverage['artifacts'] if Path(item['path']).name=='reference360_private.npz')
    with np.load(reference,allow_pickle=False) as data:y=data['target_ids'].copy()
    require(y.shape==(360,) and np.bincount(y,minlength=3).tolist()==[95,234,31],'fixed combined FIT labels')
    options={key:cfg['fit'][key] for key in ('ridge','n_centers','width_factor','maxiter','maxfun','gtol','ftol')}
    rows=[]
    for name,features,basis in (('band_linear',np.concatenate((band0,band1)),'linear'),('cheap_rbf',np.concatenate((cheap0,cheap1)),'rbf')):
        model=fit_convex(features.reshape(1080,-1),np.repeat(y,3),basis=basis,**options)
        posterior=predict_proba(model,features.reshape(1080,-1)).astype(np.float32).reshape(360,3,3)
        arrays={k:model[k] for k in ('theta','mean','std','class_weights')}
        if basis=='rbf':arrays.update(centers=model['centers'],width=np.array(model['width']))
        arrays['FIT_wire_posteriors']=posterior;saved=out/f'{name}.npz';np.savez_compressed(saved,**arrays)
        diagnostic={k:v for k,v in model.items() if k not in ('theta','mean','std','scaler','centers','class_weights')}
        adequate=bool(np.isfinite(model['gap_upper_bound']) and np.isfinite(model['final_objective']) and model['gap_upper_bound']<=cfg['fit']['gap_bound_max'] and model['final_objective']<=model['initial_objective']-.01)
        rows.append({'profile':name,'basis':basis,'coefficient_count':int(model['theta'].size),'diagnostic':diagnostic,'optimization_accuracy_met':adequate,
                     'FIT_resubstitution_quality_only':[history.fit_parent.quality(y,posterior[:,n].argmax(1)) for n in range(3)],'artifact':file_evidence(saved,purpose='one_fixed_expanded_FIT_model')})
    report.update(complete=True,models=rows,all_optimization_certified=all(r['optimization_accuracy_met'] for r in rows),training_unique_ticks=360,
                  training_correlated_rows=1080,class_counts=np.bincount(y,minlength=3).tolist(),new_S04_scores_computed=False)


def consumed(cfg,out,report,parents):
    path=BASE/'fit/result.json';fit_report=json.loads(path.read_bytes())
    require(fit_report['complete'] and fit_report['all_optimization_certified'],'both expanded models accurate before consumedDEV score')
    require(fit_report['provenance']['config_sha256']==report['provenance']['config_sha256'] and fit_report['provenance']['module_sha256']==report['provenance']['module_sha256'],'frozen fit module/config identity')
    for model in fit_report['models']:
        p=Path(model['artifact']['path']);require(not p.is_symlink() and p.resolve().parent==(BASE/'fit').resolve() and p.stat().st_size==model['artifact']['size_bytes'] and collector.signal.headers.metadata.sha(p.read_bytes())==model['artifact']['sha256'],'all models authenticate before evaluation arrays')
    dev=ROOT/'outputs/p1r_activity/dipco_convex_check_v1';band,cheap=old_eval._features(dev/'audit/diagnostic.npz',[dev/n/'prefix.wav' for n in collector.NODES])
    with np.load(dev/'reference/reference.npz',allow_pickle=False) as data:y=data['target_ids'].copy()
    rows={};arrays={}
    for row in fit_report['models']:
        name=row['profile'];model=old_eval._frozen_model(row['artifact']['path'],row['basis']);features=band if name=='band_linear' else cheap
        q=predict_proba(model,features.reshape(540,-1)).astype(np.float32).reshape(180,3,3)
        quality=[history.fit_parent.quality(y,q[:,n].argmax(1)) for n in range(3)];mean=float(np.mean([v['macroF1'] for v in quality]))
        old=parents['S04_result']['models'][name]['mean_node_macroF1']
        rows[name]={'per_node_quality':quality,'mean_node_macroF1':mean,'old_saved_mean_node_macroF1':old,'difference_new_minus_old_mean_node_macroF1':mean-old,
                    'paid3posterior_fusion_quality':history.fit_parent.quality(y,q.mean(1).argmax(1)),'cost':row['diagnostic']['cost']}
        arrays[name+'_posteriors_float32']=q
    np.savez_compressed(out/'predictions.npz',**arrays)
    report['input_bindings'].extend([file_evidence(path,purpose='expanded_FIT_model_report'),*[r['artifact'] for r in fit_report['models']]])
    report.update(complete=True,models=rows,new_band_minus_new_cheap_mean_node_macroF1=rows['band_linear']['mean_node_macroF1']-rows['cheap_rbf']['mean_node_macroF1'],
                  original_S04_primary_screen=False,original_S04_scores_changed=False,new_formal_gate_or_fresh_confirmation=False,
                  causal_isolated_overlap_coverage_effect_claim=False,interpretation='Consumed-development feedback only; extra training changes data/scaler/classweights/RBFbasis; not independent confirmation.')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('fit','consumedDEV'));args=parser.parse_args()
    cfg,prov,bindings,parents,coverage=load();out=collector.signal.headers.metadata.output_guard(BASE/args.stage);out.mkdir(parents=True,exist_ok=False);started=time.monotonic()
    report={'schema':'autorole.dipco.expanded-fit-result.v1','stage':args.stage,'complete':False,'provenance':prov,'input_bindings':bindings,
            'S04_already_consumed_development':True,'held_or_other_new_values_opened':False,'old_primary_gate_relabelled':False}
    try:
        collector.signal.headers.metadata.archive.establish_resources();report['resources']=collector.signal.headers.metadata.archive.resource_gate()
        if args.stage=='fit':fit(cfg,out,report,parents,coverage)
        else:consumed(cfg,out,report,parents)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-started,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,
                  artifacts=[file_evidence(p,purpose='expanded_FIT_or_consumedDEV') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();require(len(body)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'output cap')
    collector.signal.headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({k:report.get(k) for k in ('stage','complete','all_optimization_certified','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
