#!/usr/bin/env python3
"""Fit all S02 prefix data and freeze weights before fresh S04 development."""
from __future__ import annotations

import json
import resource
import sys
import time

import numpy as np
import yaml
import run_dipco_base_pilot as parent
from autorole.models.compact_activity import fit_model,predict_proba
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=parent.ROOT;CONFIG=ROOT/'configs/tasks/dipco_transfer_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_transfer_v1'
MODULES=(*parent.MODULES,'scripts/data/fit_dipco_transfer.py')


def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.dipco.transfer.v1' or cfg['status']!='frozen_allS02_fit_then_independent_S04_development_check':raise ValueError('frozen transfer protocol required')
    source=cfg['source'];bindings=[]
    for key in ('parent_pilot_config','reference_result','reference_arrays','reference_replay','waveform_manifest','annotation_manifest'):
        path=parent.read_binding(source[key],source[key+'_sha256']);bindings.append(file_evidence(path,purpose='frozen_transfer_input'))
    _,_,source_inputs,audit=parent.load();bindings.extend(source_inputs)
    reference=json.loads((ROOT/source['reference_result']).read_bytes());replay=json.loads((ROOT/source['reference_replay']).read_bytes())
    if not reference['complete'] or not replay['complete']:raise ValueError('private reference or independent proof incomplete')
    if reference['reference']['max_abs_node_delta_seconds']>.2:raise ValueError('inherited annotation clock eligibility failed')
    if cfg['fit']['minimum_ticks_per_class']!=5:raise ValueError('unchanged minimum class count required')
    provenance={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':parent.headers.metadata.sha(raw),
                'module_sha256':{p:parent.headers.metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'argv':sys.argv,
                'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__}
    return cfg,provenance,bindings,audit


def main():
    cfg,prov,bindings,audit=load();out=parent.headers.metadata.output_guard(BASE/'fit');out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.transfer-fit-result.v1','complete':False,'provenance':prov,'input_bindings':bindings,
            'S04_waveforms_or_annotations_opened':False,'held_selection_originalEval_R3_opened':False,
            'role_int8_independent_confirmation_or_generalization_claim':False,'models':[]}
    try:
        parent.headers.metadata.archive.establish_resources();report['resources']=parent.headers.metadata.archive.resource_gate()
        with np.load(ROOT/cfg['source']['reference_arrays'],allow_pickle=False) as labels:y=labels['target_ids'].copy()
        counts=np.bincount(y,minlength=3)
        if y.shape!=(180,) or counts.shape!=(3,) or np.any(counts<5):raise ValueError('full FIT prefix lacks unchanged minimum5 per class')
        band,cheap=parent.verified_features(audit);yt=np.repeat(y,3)
        for name,features,hidden in (('band_mlp',band,16),('energy_mlp',cheap,96),('band_linear',band,None)):
            for seed in (81731,81732,81733):
                model=fit_model(features.reshape(540,-1),yt,hidden=hidden,seed=seed)
                posteriors=predict_proba(model,features.reshape(540,-1)).astype(np.float32).reshape(180,3,3)
                label=f'{name}_{seed}';arrays={f'parameter_{i}':p for i,p in enumerate(model['params'])}
                arrays.update(mean=model['mean'],std=model['std'],class_weights=model['class_weights'],FIT_wire_posteriors=posteriors)
                path=out/f'{label}.npz';np.savez_compressed(path,**arrays)
                adequate=bool(model['final_objective']<=model['initial_objective']-.01 and model['gradient_norm']<=.05)
                fit_quality=[parent.quality(y,posteriors[:,node].argmax(axis=1)) for node in range(3)]
                report['models'].append({'profile':name,'seed':seed,'hidden':hidden,'parameter_count':model['parameter_count'],
                                         'dense_MACs_forward':model['macs_forward'],'initial_objective':model['initial_objective'],
                                         'final_objective':model['final_objective'],'gradient_norm':model['gradient_norm'],
                                         'loss_log':model['loss_log_every_50'],'runtime_counts':model['runtime_counts'],
                                         'training_adequate':adequate,'FIT_resubstitution_quality_only':fit_quality,
                                         'artifact':file_evidence(path,purpose='frozen_S02_model_before_S04')})
        report.update(complete=True,all_training_adequate=all(m['training_adequate'] for m in report['models']),
                      unique_training_ticks=180,correlated_training_node_rows=540,class_counts=counts.tolist(),
                      source_recordings=1,participant_groups=1,evaluation_scores_computed=False)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='frozen_transfer_model') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('stage output cap')
    parent.headers.metadata.archive.exclusive(out/'result.json',raw)
    print(json.dumps({k:report.get(k) for k in ('complete','all_training_adequate','class_counts','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
