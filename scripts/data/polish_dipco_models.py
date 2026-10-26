#!/usr/bin/env python3
"""Common FIT-only model polishing before any fresh S04 observation."""
from __future__ import annotations

import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import scipy
import yaml
import fit_dipco_transfer as transfer
from autorole.models.compact_activity import predict_proba
from autorole.models.compact_optimization import polish_model
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=transfer.ROOT;CONFIG=ROOT/'configs/tasks/dipco_optimizer_polish_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_optimizer_polish_v1'
MODULES=(*transfer.MODULES,'src/autorole/models/compact_optimization.py','scripts/data/polish_dipco_models.py')


def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.dipco.optimizer-polish.v1' or cfg['status']!='frozen_FIT_only_common_optimizer_diagnosis_before_S04':raise ValueError('frozen FIT polish required')
    if scipy.__version__!='1.16.2':raise ValueError('frozen installed SciPy version')
    source=cfg['source'];bindings=[]
    for key in ('transfer_config','original_fit_result'):
        path=transfer.parent.read_binding(source[key],source[key+'_sha256']);bindings.append(file_evidence(path,purpose='frozen_prepolish_input'))
    fit=json.loads((ROOT/source['original_fit_result']).read_bytes())
    if not fit['complete'] or fit['S04_waveforms_or_annotations_opened'] or fit['evaluation_scores_computed'] or fit['provenance']['commit']!=source['original_fit_commit']:raise ValueError('must precede all S04 values/scores')
    if len(fit['models'])!=9:raise ValueError('all9source models required')
    for model in fit['models']:
        item=model['artifact'];p=Path(item['path'])
        if p.is_symlink() or p.resolve().parent!=(transfer.BASE/'fit').resolve() or p.stat().st_size!=item['size_bytes'] or transfer.parent.headers.metadata.sha(p.read_bytes())!=item['sha256']:raise ValueError('all9model artifacts must authenticate before decoding')
        bindings.append(file_evidence(p,purpose='exact_Adam400_starting_model'))
    _,_,parents,audit=transfer.load();bindings.extend(parents)
    prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':transfer.parent.headers.metadata.sha(raw),
          'module_sha256':{p:transfer.parent.headers.metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'argv':sys.argv,
          'python':sys.version,'numpy':np.__version__,'scipy':scipy.__version__}
    return cfg,prov,bindings,fit,audit


def main():
    cfg,prov,bindings,fit,audit=load();out=transfer.parent.headers.metadata.output_guard(BASE/'polish');out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.optimizer-polish-result.v1','complete':False,'provenance':prov,'input_bindings':bindings,
            'S04_or_other_session_values_opened':False,'evaluation_scores_computed':False,'global_optimum_or_role_int8_confirmation_claim':False,'models':[]}
    try:
        transfer.parent.headers.metadata.archive.establish_resources();report['resources']=transfer.parent.headers.metadata.archive.resource_gate()
        transfer_cfg=yaml.safe_load((ROOT/cfg['source']['transfer_config']).read_bytes())
        with np.load(ROOT/transfer_cfg['source']['reference_arrays'],allow_pickle=False) as reference:y=reference['target_ids'].copy()
        band,cheap=transfer.parent.verified_features(audit);yt=np.repeat(y,3)
        options={key:cfg['optimization'][key] for key in ('maxiter','maxfun','maxcor','maxls','gtol','ftol')}
        for row in fit['models']:
            path=Path(row['artifact']['path'])
            with np.load(path,allow_pickle=False) as saved:
                params=tuple(saved[key].copy() for key in sorted(k for k in saved.files if k.startswith('parameter_')))
                model={'params':params,'mean':saved['mean'].copy(),'std':saved['std'].copy(),'class_weights':saved['class_weights'].copy()}
            features=cheap if row['profile']=='energy_mlp' else band
            polished=polish_model(model,features.reshape(540,-1),yt,**options);diagnostic=polished['polish']
            if not np.isclose(diagnostic['start_objective'],row['final_objective'],rtol=1e-10,atol=1e-10):raise ValueError('polish objective differs from immutable starting model')
            posteriors=predict_proba(polished,features.reshape(540,-1)).astype(np.float32).reshape(180,3,3)
            arrays={f'parameter_{i}':p for i,p in enumerate(polished['params'])}
            arrays.update(mean=polished['mean'],std=polished['std'],class_weights=polished['class_weights'],FIT_wire_posteriors=posteriors)
            label=f"{row['profile']}_{row['seed']}";saved=out/f'{label}.npz';np.savez_compressed(saved,**arrays)
            adequate=bool(diagnostic['final_objective']<=row['final_objective']+1e-12 and diagnostic['final_objective']<=row['initial_objective']-.01 and diagnostic['gradient_norm']<=.05)
            model_report={'profile':row['profile'],'seed':row['seed'],'initial_Adam400_objective':row['final_objective'],
                          'initial_Adam400_gradient_norm':row['gradient_norm'],'diagnostic':diagnostic,'training_adequate':adequate,
                          'artifact':file_evidence(saved,purpose='polished_model_before_S04')}
            transfer.parent.headers.metadata.archive.exclusive(out/f'{label}.json',(json.dumps(model_report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
            report['models'].append(model_report)
        report.update(complete=True,all_training_adequate=all(row['training_adequate'] for row in report['models']),training_unique_ticks=180,training_correlated_node_rows=540)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='FIT_common_optimizer_polish') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('stage output cap')
    transfer.parent.headers.metadata.archive.exclusive(out/'result.json',raw)
    print(json.dumps({k:report.get(k) for k in ('complete','all_training_adequate','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
