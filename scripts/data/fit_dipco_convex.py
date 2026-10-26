#!/usr/bin/env python3
"""FIT-only frozen-basis convex controls; never acquire fresh recordings."""
from __future__ import annotations

import json
import resource
import sys
import time

import numpy as np
import scipy
import yaml
import fit_dipco_transfer as transfer
from autorole.models.convex_activity import fit_convex, predict_proba
from autorole.utils.provenance import committed_bytes, file_evidence, repository_state

ROOT=transfer.ROOT
CONFIG=ROOT/'configs/tasks/dipco_convex_fit_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dipco_convex_fit_v1'
MODULES=(*transfer.MODULES,'src/autorole/models/convex_activity.py','scripts/data/fit_dipco_convex.py')


def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.dipco.convex-fit.v1' or cfg['status']!='frozen_FIT_only_convex_control_before_any_S04_values':
        raise ValueError('frozen convex FIT protocol required')
    if scipy.__version__!='1.16.2':raise ValueError('frozen SciPy version')
    bindings=[]
    for key in ('transfer_config','negative_polish_result'):
        path=transfer.parent.read_binding(cfg['source'][key],cfg['source'][key+'_sha256'])
        bindings.append(file_evidence(path,purpose='frozen_convex_control_parent'))
    negative=json.loads((ROOT/cfg['source']['negative_polish_result']).read_bytes())
    if not negative['complete'] or negative['all_training_adequate'] or negative['S04_or_other_session_values_opened']:
        raise ValueError('preserve negative predecessor and unopened S04')
    source_cfg,_,parents,audit=transfer.load();bindings.extend(parents)
    prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),
          'config_sha256':transfer.parent.headers.metadata.sha(raw),'argv':sys.argv,'python':sys.version,
          'numpy':np.__version__,'scipy':scipy.__version__,
          'module_sha256':{p:transfer.parent.headers.metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES}}
    return cfg,source_cfg,prov,bindings,audit


def main():
    cfg,source,prov,bindings,audit=load();out=transfer.parent.headers.metadata.output_guard(BASE/'fit')
    out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.convex-fit-result.v1','complete':False,'provenance':prov,'input_bindings':bindings,
            'S04_or_other_session_values_opened':False,'evaluation_scores_computed':False,
            'old_nine_model_gate_passed':False,'models':[]}
    try:
        transfer.parent.headers.metadata.archive.establish_resources()
        report['resources']=transfer.parent.headers.metadata.archive.resource_gate()
        with np.load(ROOT/source['source']['reference_arrays'],allow_pickle=False) as ref:y=ref['target_ids'].copy()
        counts=np.bincount(y,minlength=3)
        if y.shape!=(180,) or len(counts)!=3 or np.any(counts<5):raise ValueError('unchanged FIT minimum5 per class')
        band,cheap=transfer.parent.verified_features(audit);yt=np.repeat(y,3);fit=cfg['fit']
        options={key:fit[key] for key in ('ridge','maxiter','maxfun','gtol','ftol','width_factor')}
        for profile,features,basis in (('band_linear',band,'linear'),('cheap_rbf',cheap,'rbf')):
            model=fit_convex(features.reshape(540,-1),yt,basis=basis,n_centers=fit['rbf_centers'],**options)
            posteriors=predict_proba(model,features.reshape(540,-1)).astype(np.float32).reshape(180,3,3)
            arrays={key:model[key] for key in ('theta','mean','std','class_weights')}
            if basis=='rbf':arrays.update(centers=model['centers'],width=np.array(model['width']))
            arrays['FIT_wire_posteriors']=posteriors
            saved=out/f'{profile}.npz';np.savez_compressed(saved,**arrays)
            accuracy=bool(np.isfinite(model['final_objective']) and np.isfinite(model['gap_upper_bound'])
                          and model['final_objective']<=model['initial_objective']-.01
                          and model['gap_upper_bound']<=fit['gap_bound_max'])
            diagnostic={key:value for key,value in model.items() if key not in ('theta','mean','std','scaler','centers','class_weights')}
            row={'profile':profile,'basis':basis,'coefficient_count':int(model['theta'].size),
                 'diagnostic':diagnostic,'optimization_accuracy_met':accuracy,
                 'gap_scope':fit['certificate_scope'],'artifact':file_evidence(saved,purpose='frozen_FIT_convex_model_before_S04'),
                 'FIT_resubstitution_quality_only':[transfer.parent.quality(y,posteriors[:,node].argmax(axis=1)) for node in range(3)]}
            transfer.parent.headers.metadata.archive.exclusive(out/f'{profile}.json',(json.dumps(row,sort_keys=True,indent=2,allow_nan=False)+'\n').encode())
            report['models'].append(row)
        report.update(complete=True,all_optimization_certified=all(row['optimization_accuracy_met'] for row in report['models']),
                      certificate_interpretation=fit['certificate_scope'],training_unique_ticks=180,
                      training_correlated_node_rows=540,class_counts=counts.tolist())
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,
                  artifacts=[file_evidence(p,purpose='FIT_convex_control') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    if len(raw)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('stage output cap')
    transfer.parent.headers.metadata.archive.exclusive(out/'result.json',raw)
    print(json.dumps({k:report.get(k) for k in ('complete','all_optimization_certified','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
