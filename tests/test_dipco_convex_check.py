from pathlib import Path
import json
import hashlib
import sys
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/data'))
import collect_dipco_convex_check as runner


def test_load_uses_actual_fit_exposure_field_and_requires_both_profiles(tmp_path,monkeypatch):
    source={'mirror_commit':'frozen','S04_waveforms':{},'S04_annotation':{}}
    transfer=tmp_path/'transfer.yaml';transfer.write_text(yaml.safe_dump({'schema':'autorole.dipco.transfer.v1','source':source}))
    fit=tmp_path/'fit.json'
    report={'complete':True,'all_optimization_certified':True,'S04_or_other_session_values_opened':False,
            'models':[{'profile':p,'optimization_accuracy_met':True} for p in ('band_linear','cheap_rbf')],'artifacts':[]}
    fit.write_text(json.dumps(report))
    proof=tmp_path/'proof.json';proof.write_text(json.dumps({'complete':True,'S04_or_other_session_values_opened':False,'optimizer_retraining_claimed':False}))
    cfg={'schema':'autorole.dipco.convex-check.v1','status':'frozen_new_development_comparison',
         'source':dict(source,transfer_config='transfer.yaml',transfer_config_sha256=hashlib.sha256(transfer.read_bytes()).hexdigest(),
                       convex_fit_result='fit.json',convex_fit_result_sha256=hashlib.sha256(fit.read_bytes()).hexdigest(),
                       convex_fit_replay='proof.json',convex_fit_replay_sha256=hashlib.sha256(proof.read_bytes()).hexdigest())}
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    monkeypatch.setattr(runner,'CONFIG',tmp_path/'config.yaml')
    monkeypatch.setattr(runner,'repository_state',lambda root:('frozen',''))
    monkeypatch.setattr(runner,'committed_bytes',lambda *a:yaml.safe_dump(cfg).encode())
    assert runner.load()[0]==cfg
    report['models'][1]['optimization_accuracy_met']=False;fit.write_text(json.dumps(report))
    cfg['source']['convex_fit_result_sha256']=hashlib.sha256(fit.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='both fixed'):runner.load()


def test_provider_row_adapter_keeps_only_clock_and_speaker_fields_without_network():
    source={'session_id':'S04','speaker_id':'P13','words':'ignored','gender':'ignored',
            'start_time':{'close-talk':'00:00:00',**{n:'00:00:00' for n in runner.NODES}},
            'end_time':{'close-talk':'00:00:01',**{n:'00:00:01' for n in runner.NODES}}}
    row=runner._rows(json.dumps([source]).encode())[0]
    assert row['speaker']=='P13' and row['start']=='00:00:00' and 'words' not in row


def test_collection_uses_mocked_range_function_not_network(tmp_path, monkeypatch):
    def fake_range(_opener, _url, _begin, _end, _total, path):
        path.write_bytes(b'partial'); return {'complete':False,'size_bytes':7}
    monkeypatch.setattr(runner, 'hf_range_to_file', fake_range)
    cfg={'source':{'mirror_commit':'frozen','S04_waveforms':{'U01':{'path':'audio/dev/S04_U01.CH1.wav','size_bytes':88168044}}}}
    with __import__('pytest').raises(ValueError, match='no retry'):
        runner.collect(cfg, 'U01', tmp_path, {'source_exposure':{}})


def test_corrupt_last_stage_prevents_all_header_and_pcm_interpretation(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'BASE',tmp_path);cfg={'source':{'mirror_commit':'frozen','S04_waveforms':{}}};prov={'commit':'frozen'}
    for node in runner.NODES:
        folder=tmp_path/node;folder.mkdir();body=folder/'prefix.wav'
        with body.open('wb') as f:f.truncate(5760044)
        entry={'path':f'audio/dev/S04_{node}.CH1.wav','size_bytes':88168044};cfg['source']['S04_waveforms'][node]=entry
        request={'complete':True,'url':runner._url('frozen',entry['path']),'status':206,'range':'bytes=0-5760043',
                 'content_range':'bytes 0-5760043/88168044','content_length':'5760044','size_bytes':5760044,
                 'sha256':hashlib.sha256(body.read_bytes()).hexdigest()}
        (folder/'request.json').write_text(json.dumps(request))
        record={'complete':True,'stage':node,'entry':entry,'provenance':prov,'request':request,
                'artifacts':[runner.file_evidence(p) for p in (body,folder/'request.json')]}
        if node=='U03':record['provenance']={'commit':'changed'}
        (folder/'result.json').write_text(json.dumps(record))
    calls=[]
    monkeypatch.setattr(runner.headers,'parse_header',lambda *a:calls.append('header'))
    monkeypatch.setattr(runner.np,'frombuffer',lambda *a,**kw:calls.append('PCM'))
    with pytest.raises(ValueError,match='provenance'):runner.audit(cfg,prov,[],tmp_path/'audit',{'source_exposure':{}})
    assert calls==[]
