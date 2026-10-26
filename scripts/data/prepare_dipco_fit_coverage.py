#!/usr/bin/env python3
"""Inspect label coverage of one fixed FIT extension without reading new PCM."""
from __future__ import annotations
import hashlib,json,resource,sys,time
import numpy as np
import yaml
import run_dipco_base_pilot as parent
from autorole.data.activity_diagnostics import occupancy_diagnostics
from autorole.data.dipco_annotations import prepare_reference_intervals
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=parent.ROOT;CONFIG=ROOT/'configs/tasks/dipco_fit_coverage_v1.yaml';BASE=ROOT/'outputs/p1r_activity/dipco_fit_coverage_v1'
MODULES=(*parent.MODULES,'src/autorole/data/activity_diagnostics.py','scripts/data/prepare_dipco_fit_coverage.py')


def require(value,message):
    if not value:raise ValueError(message)


def main():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.fit-coverage.v1' and cfg['status']=='frozen_label_only_coverage_screen_before_new_PCM','frozen coverage protocol')
    require(cfg['coverage']['additional_interval_seconds']==[180,360] and cfg['coverage']['combined_seconds']==360,'one fixed interval')
    out=parent.headers.metadata.output_guard(BASE/'prepare');out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.fit-coverage-result.v1','complete':False,'new_source_GETs':0,'new_PCM_values_opened':False,
            'models_fitted_or_S04_scores_recomputed':False,'provenance':{'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),
            'config_sha256':hashlib.sha256(raw).hexdigest(),'argv':sys.argv,'python':sys.version,'numpy':np.__version__,
            'module_sha256':{p:hashlib.sha256(committed_bytes(ROOT/p,ROOT,head)).hexdigest() for p in MODULES}}}
    try:
        parent.headers.metadata.archive.establish_resources();report['resources']=parent.headers.metadata.archive.resource_gate();source=cfg['source'];bindings=[]
        for key in ('S02_JSON','original_reference','posthoc_audit'):
            path=ROOT/source[key];require(path.is_file() and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest()==source[key+'_sha256'],'all inputs authenticate before labels')
            bindings.append(file_evidence(path,purpose='frozen_coverage_input'))
        report['input_bindings']=bindings;blob=(ROOT/source['S02_JSON']).read_bytes()
        require(len(blob)==source['S02_JSON_size_bytes'] and hashlib.sha1(f'blob {len(blob)}\0'.encode()+blob).hexdigest()==source['S02_git_blob_SHA1'],'fine Git blob before JSON')
        require(json.loads((ROOT/source['posthoc_audit']).read_bytes())['complete'],'completed parent diagnosis')
        records=parent.provider_rows(blob);data=occupancy_diagnostics(records,speakers=('P05','P06','P07','P08'),seconds=360)
        reference=prepare_reference_intervals(records,seconds=360)
        require(np.array_equal(data['target_ids'],reference['target_ids']) and np.array_equal(data['reference_counts'],reference['reference_count']),'coverage target agrees unchanged provider target')
        with np.load(ROOT/source['original_reference'],allow_pickle=False) as old:
            require(np.array_equal(data['target_ids'][:180],old['target_ids']) and np.array_equal(data['reference_counts'][:180],old['reference_count']),'original180 targets unchanged')
        tail_stable2=int(np.count_nonzero((data['target_ids'][180:]==2)&~data['changing_window_mask'][180:]))
        new_episodes=[e for e in data['continuous_overlap_episodes'] if e['start_half_microseconds']>=360000000 and any(k>=180 for k in e['close_tick_indices'])]
        clock=reference['metadata']['max_abs_node_delta_seconds']<=.2
        eligible=bool(clock and tail_stable2>=cfg['coverage']['minimum_new_stable_class2_ticks'] and len(new_episodes)>=cfg['coverage']['minimum_new_sampled_overlap_episodes'])
        np.savez_compressed(out/'reference360_private.npz',target_ids=data['target_ids'],reference_count=data['reference_counts'],changing_window_mask=data['changing_window_mask'])
        report.update(complete=True,combined_reference_metadata=reference['metadata'],combined_class_counts=data['class_counts'],
                      tail_class_counts={str(c):int(np.count_nonzero(data['target_ids'][180:]==c)) for c in range(3)},
                      new_stable_class2_ticks=tail_stable2,new_sampled_overlap_episodes=len(new_episodes),new_episode_details=new_episodes,
                      annotation_clock_eligible=clock,additional_PCM_resource_eligible=eligible,old180_targets_unchanged=True,
                      interpretation='Already consumed whole FIT annotation; label-coverage resource screen only, not generalization or a changed prediction gate.')
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,
                  artifacts=[file_evidence(p,purpose='FIT_label_coverage_private') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    body=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
    require(len(body)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'output cap')
    parent.headers.metadata.archive.exclusive(out/'result.json',body);print(json.dumps({k:report.get(k) for k in ('complete','additional_PCM_resource_eligible','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
