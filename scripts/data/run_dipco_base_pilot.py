#!/usr/bin/env python3
"""Provided-interval FIT pilot; no held-session values or role training."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import urllib.request

import numpy as np
import yaml
import inspect_dipco_headers as headers
from autorole.data.bounded_http import hf_range_to_file
from autorole.data.dipco_annotations import prepare_reference_intervals
from autorole.models.compact_activity import fit_model,predict_proba
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state

ROOT=headers.ROOT;CONFIG=ROOT/'configs/tasks/dipco_base_pilot_v1.yaml'
BASE=ROOT/'outputs/p1r_activity/dipco_base_pilot_v1';SIGNAL=ROOT/'outputs/p1r_activity/dipco_signal_prefix_v1'
NODES=('U01','U02','U03');MODULES=(*headers.MODULES,'scripts/data/run_dipco_base_pilot.py','src/autorole/data/bounded_http.py',
                               'src/autorole/data/dipco_annotations.py','src/autorole/models/compact_activity.py')


def read_binding(path,digest):
    p=ROOT/path
    if p.stat().st_size>8<<20 or headers.metadata.sha(p.read_bytes())!=digest:raise ValueError('frozen parent binding')
    return p


def load():
    head,dirty=repository_state(ROOT);raw=committed_bytes(CONFIG,ROOT,head);cfg=yaml.safe_load(raw)
    if cfg['schema']!='autorole.dipco.base-pilot.v1' or cfg['status']!='frozen_internalFIT_provided_interval_and_classifier_pilot_no_held_selection':raise ValueError('frozen base pilot required')
    source=cfg['source'];inputs=[]
    for path_key,sha_key in [('waveform_config','waveform_config_sha256'),('audit_result','audit_sha256'),('replay_result','replay_sha256'),('annotation_manifest','annotation_manifest_sha256')]:
        inputs.append(file_evidence(read_binding(source[path_key],source[sha_key]),purpose='frozen_source_parent'))
    audit=json.loads((ROOT/source['audit_result']).read_bytes());replay=json.loads((ROOT/source['replay_result']).read_bytes())
    if not audit['complete'] or not replay['complete'] or not audit['gate']['coarse_source_consistency_eligible']:raise ValueError('source consistency/replay incomplete')
    manifest=json.loads((ROOT/source['annotation_manifest']).read_bytes());entry=[f for f in manifest if f['path']==source['annotation_path']]
    if len(entry)!=1 or entry[0]['size']!=233422 or entry[0]['oid']!='38a7dd376aa6f5966e33902e13f8746f38a01051' or source['annotation_size_bytes']!=233422:raise ValueError('exact S02 annotation identity')
    if source['mirror_commit']!='e2b29d3d0d88692c744feb15e290f7316b68014e' or cfg['pilot']['seeds']!=[81731,81732,81733]:raise ValueError('fixed source/seeds')
    provenance={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':headers.metadata.sha(raw),
                'module_sha256':{p:headers.metadata.sha(committed_bytes(ROOT/p,ROOT,head)) for p in MODULES},'argv':sys.argv,
                'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__}
    return cfg,provenance,inputs,audit


def provider_rows(raw):
    decoded=json.loads(raw)
    if not isinstance(decoded,list):raise ValueError('provider annotation list required')
    rows=[]
    for row in decoded:
        if row['session_id']!='S02':raise ValueError('foreign session')
        normalized={'speaker':row['speaker_id'],'start':row['start_time']['close-talk'],'end':row['end_time']['close-talk']}
        for node in NODES:normalized[node]={'start':row['start_time'][node],'end':row['end_time'][node]}
        rows.append(normalized)
    return rows


def reference(cfg,prov,inputs,out,report):
    source=cfg['source'];url=f"https://huggingface.co/datasets/huckiyang/DiPCo/resolve/{source['mirror_commit']}/{source['annotation_path']}"
    request=hf_range_to_file(urllib.request.build_opener(headers.NoRedirect()).open,url,0,233421,233422,out/'S02.json',allow_whole_file_response=True)
    report['request']=request
    headers.metadata.archive.exclusive(out/'request.json',(json.dumps(request,sort_keys=True,indent=2)+'\n').encode())
    report['source_exposure']['whole_originalDev_S02_fine_JSON_acquired']=request['size_bytes']>0
    if not request['complete']:raise ValueError('fine annotation transfer failed; no retry')
    raw=(out/'S02.json').read_bytes();digest=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
    if digest!=source['annotation_git_blob_sha1']:raise ValueError('whole Git blob identity before JSON')
    report['annotation_Git_blob_SHA1_verified']=True;report['source_exposure']['whole_originalDev_S02_fine_JSON_interpreted']=True
    rows=provider_rows(raw);data=prepare_reference_intervals(rows)
    np.savez_compressed(out/'reference.npz',reference_count=data['reference_count'],target_ids=data['target_ids'])
    train_counts=np.bincount(data['target_ids'][:120],minlength=3)
    eligible=bool(np.all(train_counts>=5) and data['metadata']['max_abs_node_delta_seconds']<=.2)
    report.update(complete=True,reference=data['metadata'],provider_rows=len(rows),train_class_counts=train_counts.tolist(),
                  training_workload_eligible=eligible,internal_train_ticks=120,internal_check_ticks=60)


def quality(y,prediction):
    confusion=np.zeros((3,3),np.int64);np.add.at(confusion,(y,prediction),1);f1=[]
    for c in range(3):
        tp=int(confusion[c,c]);den=int(confusion[c,:].sum()+confusion[:,c].sum());f1.append(2*tp/den if den else 0.)
    return {'macroF1':float(np.mean(f1)),'accuracy':float(np.trace(confusion)/len(y)),'confusion':confusion.tolist()}


def verified_features(audit):
    # Authenticate all cached raw and feature artifacts before any numerical read.
    paths=[];parents={item['path']:item for item in audit['input_bindings']}
    for node in NODES:
        folder=SIGNAL/node
        for path in (folder/'result.json',folder/'pcm.bin'):
            binding=parents.get(str(path))
            if binding is None or path.stat().st_size!=binding['size_bytes'] or headers.metadata.sha(path.read_bytes())!=binding['sha256']:
                raise ValueError('raw source changed from pinned audit')
        record=json.loads((folder/'result.json').read_bytes())
        if not record['complete'] or record['stage']!=node:raise ValueError('source PCM stage incomplete')
        for item in record['artifacts']:
            p=Path(item['path'])
            if p.is_symlink() or p.resolve().parent!=folder.resolve() or p.stat().st_size!=item['size_bytes'] or headers.metadata.sha(p.read_bytes())!=item['sha256']:raise ValueError('PCM artifact identity')
        if headers.metadata.sha((folder/'pcm.bin').read_bytes())!=record['request']['sha256']:raise ValueError('PCM digest')
        paths.append(folder/'pcm.bin')
    feature=SIGNAL/'audit/diagnostic.npz';binding=next(b for b in audit['artifacts'] if b['path']==str(feature))
    if feature.stat().st_size!=binding['size_bytes'] or headers.metadata.sha(feature.read_bytes())!=binding['sha256']:raise ValueError('feature digest')
    with np.load(feature,allow_pickle=False) as data:band=data['features'].copy()
    cheap=np.empty((180,3,2))
    for node,path in enumerate(paths):
        pcm=np.fromfile(path,dtype='<i2').reshape(180,16000)
        cheap[:,node,0]=np.log1p(np.sqrt(np.mean(pcm.astype(np.float64)**2,axis=1)))
        cheap[:,node,1]=np.mean(np.signbit(pcm[:,:-1])!=np.signbit(pcm[:,1:]),axis=1)
    return band,cheap


def models(cfg,prov,inputs,audit,out,report):
    parent=BASE/'reference/result.json';reference_report=json.loads(parent.read_bytes())
    stable=lambda p:{k:v for k,v in p.items() if k not in ('argv','git_status')}
    if not reference_report['complete'] or stable(reference_report['provenance'])!=stable(prov) or not reference_report['training_workload_eligible']:raise ValueError('frozen reference ineligible')
    binding=next(b for b in reference_report['artifacts'] if b['path']==str(BASE/'reference/reference.npz'))
    path=Path(binding['path'])
    if path.stat().st_size!=binding['size_bytes'] or headers.metadata.sha(path.read_bytes())!=binding['sha256']:raise ValueError('private target identity')
    with np.load(path,allow_pickle=False) as data:y=data['target_ids'].copy()
    band,cheap=verified_features(audit);profiles=(('band_mlp',band,16),('energy_mlp',cheap,96),('band_linear',band,None))
    majority=int(np.argmax(np.bincount(y[:120],minlength=3)));majority_quality=quality(y[120:],np.full(60,majority))
    inputs.extend([file_evidence(parent,purpose='frozen_private_reference'),file_evidence(path,purpose='private_target_array')])
    rows=[];yt=np.repeat(y[:120],3)
    for name,features,hidden in profiles:
        for seed in cfg['pilot']['seeds']:
            model=fit_model(features[:120].reshape(360,-1),yt,hidden=hidden,seed=seed)
            probs=predict_proba(model,features.reshape(540,-1)).astype(np.float32).reshape(180,3,3)
            score=[quality(y[120:],probs[120:,node].argmax(axis=1)) for node in range(3)]
            label=f'{name}_{seed}';arrays={f'parameter_{i}':p for i,p in enumerate(model['params'])}
            arrays.update(mean=model['mean'],std=model['std'],class_weights=model['class_weights'],wire_posteriors=probs)
            np.savez_compressed(out/f'{label}.npz',**arrays)
            adequate=bool(model['final_objective']<=model['initial_objective']-.01 and model['gradient_norm']<=.05)
            rows.append({'profile':name,'seed':seed,'parameter_count':model['parameter_count'],'dense_MACs_forward':model['macs_forward'],
                         'initial_objective':model['initial_objective'],'final_objective':model['final_objective'],'gradient_norm':model['gradient_norm'],
                         'loss_log':model['loss_log_every_50'],'runtime_counts':model['runtime_counts'],'training_adequate':adequate,
                         'node_check_quality':score,'mean_node_check_macroF1':float(np.mean([q['macroF1'] for q in score]))})
    medians={name:float(np.median([r['mean_node_check_macroF1'] for r in rows if r['profile']==name])) for name,_,_ in profiles}
    all_adequate=all(r['training_adequate'] for r in rows)
    screen=all_adequate and medians['band_mlp']>=medians['energy_mlp']+.03 and medians['band_mlp']>=majority_quality['macroF1']+.05
    report.update(complete=True,models=rows,median_seed_node_macroF1=medians,majority_class=majority,majority_check_quality=majority_quality,
                  all_training_adequate=all_adequate,withinFIT_semantic_screen=screen,
                  effective_units={'recordings':1,'check_unique_source_ticks':60,'correlated_node_outputs':180,'independent_confirmation':False},
                  logical_payloads_per_node_window=cfg['costs']['logical_payloads_per_node_window'],cost_interpretation=cfg['costs']['exclusions'])


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('stage',choices=('reference','models'));args=parser.parse_args()
    cfg,prov,inputs,audit=load();out=headers.metadata.output_guard(BASE/args.stage);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.base-pilot-result.v1','stage':args.stage,'complete':False,'provenance':prov,'input_bindings':inputs,
            'source_exposure':{'whole_originalDev_S02_fine_JSON_acquired':False,'whole_originalDev_S02_fine_JSON_interpreted':False,
                               'internalheldS09S10_or_other_originalDev_or_originalEval_or_R3_opened':False},'role_or_int8_or_confirmation_claim':False}
    try:
        headers.metadata.archive.establish_resources();report['resources']=headers.metadata.archive.resource_gate()
        if args.stage=='reference':reference(cfg,prov,inputs,out,report)
        else:models(cfg,prov,inputs,audit,out,report)
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='provided_labels_or_frozen_classifier') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n').encode()
    if len(raw)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())>8<<20:raise ValueError('stage output cap')
    headers.metadata.archive.exclusive(out/'result.json',raw)
    print(json.dumps({k:report.get(k) for k in ('stage','complete','training_workload_eligible','withinFIT_semantic_screen','terminal_error')}))
    return 0 if report['complete'] else 1


if __name__=='__main__':raise SystemExit(main())
