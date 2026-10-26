#!/usr/bin/env python3
"""Frozen S04 staged collection for a separately certified convex comparison."""
from __future__ import annotations
import argparse, hashlib, json, resource, sys, time, urllib.request
from pathlib import Path
import numpy as np, yaml
import inspect_dipco_headers as headers
from autorole.data.bounded_http import hf_range_to_file
from autorole.data.dipco_signal import audit_mono_pcm16
from autorole.data.dipco_annotations import prepare_reference_intervals
from autorole.utils.provenance import committed_bytes,file_evidence,repository_state
import collect_dipco_signal as signal

ROOT=headers.ROOT; CONFIG=ROOT/'configs/tasks/dipco_convex_check_v1.yaml'; BASE=ROOT/'outputs/p1r_activity/dipco_convex_check_v1'; NODES=('U01','U02','U03')
MODULES=(*headers.MODULES,'scripts/data/collect_dipco_signal.py','scripts/data/collect_dipco_convex_check.py','src/autorole/data/bounded_http.py','src/autorole/data/dipco_signal.py','src/autorole/data/dipco_annotations.py')

def _bind(path,digest):
    p=ROOT/path; require(p.is_file() and not p.is_symlink() and p.stat().st_size<=8<<20 and headers.metadata.sha(p.read_bytes())==digest,'frozen binding'); return p
def require(ok,message):
    if not ok: raise ValueError(message)
def _url(commit,path): return f'https://huggingface.co/datasets/huckiyang/DiPCo/resolve/{commit}/{path}?download=true'
def _stable(p): return {k:v for k,v in p.items() if k not in ('argv','git_status')}

def load():
    head,dirty=repository_state(ROOT); raw=committed_bytes(CONFIG,ROOT,head); cfg=yaml.safe_load(raw)
    require(cfg['schema']=='autorole.dipco.convex-check.v1' and cfg['status']=='frozen_new_development_comparison','frozen convex config')
    src=cfg['source']; transfer=_bind(src['transfer_config'],src['transfer_config_sha256']); convex=_bind(src['convex_fit_result'],src['convex_fit_result_sha256'])
    tcfg=yaml.safe_load(transfer.read_bytes()); creport=json.loads(convex.read_bytes())
    require(tcfg['schema']=='autorole.dipco.transfer.v1' and creport['complete'] and creport['all_optimization_certified'] is True and creport['S04_or_other_session_values_opened'] is False,'certified frozen predecessor')
    require([m['profile'] for m in creport['models']]==['band_linear','cheap_rbf'] and all(m['optimization_accuracy_met'] for m in creport['models']),'both fixed convex profiles')
    for artifact in creport['artifacts']:
        p=Path(artifact['path']); require(p.is_file() and not p.is_symlink() and p.resolve().parent==(ROOT/'outputs/p1r_activity/dipco_convex_fit_v1/fit').resolve() and p.stat().st_size==artifact['size_bytes'] and headers.metadata.sha(p.read_bytes())==artifact['sha256'],'certified model artifact')
    proofp=_bind(src['convex_fit_replay'],src['convex_fit_replay_sha256']);proof=json.loads(proofp.read_bytes())
    require(proof['complete'] and proof['S04_or_other_session_values_opened'] is False and proof['optimizer_retraining_claimed'] is False,'frozen-weight arithmetic replay required')
    require(src['mirror_commit']==tcfg['source']['mirror_commit'] and src['S04_waveforms']==tcfg['source']['S04_waveforms'] and src['S04_annotation']==tcfg['source']['S04_annotation'],'transfer source metadata drift')
    prov={'commit':head,'git_status':dirty.splitlines(),'config':str(CONFIG.relative_to(ROOT)),'config_sha256':headers.metadata.sha(raw),'module_sha256':{x:headers.metadata.sha(committed_bytes(ROOT/x,ROOT,head)) for x in MODULES},'argv':sys.argv,'python':sys.version,'numpy':np.__version__,'pyyaml':yaml.__version__}
    return cfg,prov,[file_evidence(transfer,purpose='frozen_transfer_config'),file_evidence(convex,purpose='certified_convex_fit'),file_evidence(proofp,purpose='independent_frozen_weight_replay')]

def collect(cfg,node,out,report):
    src=cfg['source']; entry=src['S04_waveforms'][node]; url=_url(src['mirror_commit'],entry['path']); req=hf_range_to_file(urllib.request.build_opener(headers.NoRedirect()).open,url,0,5760043,entry['size_bytes'],out/'prefix.wav')
    headers.metadata.archive.exclusive(out/'request.json',(json.dumps(req,sort_keys=True,indent=2)+'\n').encode()); report['request']=req; report.update(complete=req['complete'],entry=entry,waveform_samples_numerically_decoded=False)
    report['source_exposure']['S04_waveform_prefix_bytes_acquired']=req['size_bytes']>0
    if not req['complete']:raise ValueError('exact S04 prefix transfer failed; no retry')

def audit(cfg,prov,bindings,out,report):
    src=cfg['source']; bodies=[]
    for node in NODES:
        folder=BASE/node; rp=folder/'result.json'; body=folder/'prefix.wav'; record=json.loads(rp.read_bytes()); entry=src['S04_waveforms'][node]; req=record['request']
        require(record['complete'] and record['stage']==node and _stable(record['provenance'])==_stable(prov) and record['entry']==entry,'stage provenance/node identity')
        for artifact in record['artifacts']:
            p=Path(artifact['path']); require(not p.is_symlink() and p.resolve().parent==folder.resolve() and p.stat().st_size==artifact['size_bytes'] and headers.metadata.sha(p.read_bytes())==artifact['sha256'],'stage artifact')
        require(req==json.loads((folder/'request.json').read_bytes()) and req['url']==_url(src['mirror_commit'],entry['path']) and req['complete'] and req['status']==206 and req['range']=='bytes=0-5760043' and req['content_range']==f"bytes 0-5760043/{entry['size_bytes']}" and req['content_length']=='5760044' and req['size_bytes']==5760044 and body.stat().st_size==5760044 and headers.metadata.sha(body.read_bytes())==req['sha256'],'strict prefix HTTP identity')
        bodies.append((body,entry)); bindings.extend([file_evidence(rp,purpose='S04_PCM_stage'),file_evidence(body,purpose='S04_prefix_with_header')])
    # Validate every cached stage and every header before interpreting any PCM.
    parsed=[]
    for body,entry in bodies:
        with body.open('rb') as stream:header=headers.parse_header(stream.read(44),entry['size_bytes'])
        require(header['sample_rate_hz']==16000 and header['channels']==1 and header['sample_bits']==16 and header['sample_frames']>=2880000,'canonical sufficient WAV')
        parsed.append(header)
    report['source_exposure'].update(S04_waveform_prefix_bytes_acquired=True,S04_PCM_numerically_interpreted=True)
    channels=[np.frombuffer(body.read_bytes(),dtype='<i2',offset=44) for body,_ in bodies]
    diagnostic=audit_mono_pcm16(np.column_stack(channels)); gate=signal.timing_gate(diagnostic); envelope=diagnostic['envelope']; frontend=diagnostic['shared_frontend']
    np.savez_compressed(out/'diagnostic.npz',rms_envelope=envelope.pop('rms'),log1p_envelope=envelope.pop('log1p'),features=frontend.pop('features'))
    report.update(complete=True,diagnostic=diagnostic,gate=gate,headers=parsed,input_bindings=bindings,decoded_nodes=list(NODES),source_PCM_bytes=3*5760000,scope='S04 frozen development comparison only; gross source consistency is not measured alignment, task quality, or confirmation.')

def _rows(raw):
    decoded=json.loads(raw); require(isinstance(decoded,list),'annotation list')
    rows=[]
    for x in decoded:
        require(x['session_id']=='S04','foreign session')
        row={'speaker':x['speaker_id'],'start':x['start_time']['close-talk'],'end':x['end_time']['close-talk']}
        for n in NODES:row[n]={'start':x['start_time'][n],'end':x['end_time'][n]}
        rows.append(row)
    return rows

def reference(cfg,prov,bindings,out,report):
    auditp=BASE/'audit/result.json'; audit=json.loads(auditp.read_bytes()); require(audit['complete'] and audit['stage']=='audit' and _stable(audit['provenance'])==_stable(prov) and audit['gate']['coarse_source_consistency_eligible'],'S04 audit gate')
    for binding in audit['input_bindings']:
        p=Path(binding['path']); require(p.is_file() and not p.is_symlink() and p.stat().st_size==binding['size_bytes'] and headers.metadata.sha(p.read_bytes())==binding['sha256'],'audit input identity before annotation')
    for artifact in audit['artifacts']:
        p=Path(artifact['path']); require(p.is_file() and not p.is_symlink() and p.resolve().parent==(BASE/'audit').resolve() and p.stat().st_size==artifact['size_bytes'] and headers.metadata.sha(p.read_bytes())==artifact['sha256'],'audit artifact')
    src=cfg['source']; ann=src['S04_annotation']; url=_url(src['mirror_commit'],ann['path']); req=hf_range_to_file(urllib.request.build_opener(headers.NoRedirect()).open,url,0,ann['size_bytes']-1,ann['size_bytes'],out/'S04.json',allow_whole_file_response=True)
    headers.metadata.archive.exclusive(out/'request.json',(json.dumps(req,sort_keys=True,indent=2)+'\n').encode()); report['request']=req
    report['source_exposure']['whole_S04_fine_JSON_bytes_acquired']=req['size_bytes']>0
    require(req['complete'],'whole annotation transfer'); raw=(out/'S04.json').read_bytes(); blob=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest(); require(blob==ann['git_blob_SHA1'],'Git blob before JSON')
    report['source_exposure']['whole_S04_fine_JSON_interpreted']=True
    data=prepare_reference_intervals(_rows(raw),speakers=('P13','P14','P15','P16')); require(data['metadata']['max_abs_node_delta_seconds']<=.2,'node endpoint delta')
    np.savez_compressed(out/'reference.npz',reference_count=data['reference_count'],target_ids=data['target_ids']); bindings.extend([file_evidence(auditp,purpose='authenticated_S04_audit')]); report.update(complete=True,reference=data['metadata'],class_counts=data['metadata']['class_counts'],input_bindings=bindings,whole_S04_fine_JSON_opened=True,P13_noise_rows_excluded=False,fixed_threeclass_F1_computed=False,no_minimum5_S04_class_gate=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=(*NODES,'audit','reference'));args=parser.parse_args(); cfg,prov,bindings=load();out=headers.metadata.output_guard(BASE/args.stage);out.mkdir(parents=True,exist_ok=False);start=time.monotonic()
    report={'schema':'autorole.dipco.convex-check-result.v1','stage':args.stage,'complete':False,'provenance':prov,'input_bindings':bindings,'S04_waveforms_or_annotations_opened':False,'other_values_or_labels_opened':False,'models_or_scores_computed':False,
            'source_exposure':{'S04_waveform_prefix_bytes_acquired':False,'S04_PCM_numerically_interpreted':False,'whole_S04_fine_JSON_bytes_acquired':False,'whole_S04_fine_JSON_interpreted':False}}
    try:
        headers.metadata.archive.establish_resources();report['resources']=headers.metadata.archive.resource_gate()
        if args.stage in NODES:collect(cfg,args.stage,out,report)
        elif args.stage=='audit':audit(cfg,prov,bindings,out,report);report['S04_waveforms_or_annotations_opened']=True
        else:reference(cfg,prov,bindings,out,report);report['S04_waveforms_or_annotations_opened']=True
    except Exception as error:report['terminal_error']=f'{type(error).__name__}: {error}'
    report.update(elapsed_seconds=time.monotonic()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,external_process_timeout_seconds=25,artifacts=[file_evidence(p,purpose='S04_prefix_or_reference') for p in sorted(out.iterdir()) if p.is_file()])
    if report['elapsed_seconds']>25:report.update(complete=False,terminal_error='StageBudgetExceeded')
    raw=(json.dumps(report,sort_keys=True,indent=2,allow_nan=False)+'\n').encode(); require(len(raw)+sum(p.stat().st_size for p in out.iterdir() if p.is_file())<=8<<20,'output cap'); headers.metadata.archive.exclusive(out/'result.json',raw); print(json.dumps({x:report.get(x) for x in ('stage','complete','terminal_error')}));return 0 if report['complete'] else 1
if __name__=='__main__':raise SystemExit(main())
