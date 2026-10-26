from pathlib import Path
import hashlib
import json
import sys

import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
from collect_dipco_signal import timing_gate
import collect_dipco_signal as runner


def diagnostic(score=.8,lag=0):
    return {'pcm':{'channels':[{'rms':2,'rail_fraction':0} for _ in range(3)],
                   'exact_duplicate_flags':{'ch0_ch1':False,'ch0_ch2':False,'ch1_ch2':False}},
            'envelope':{'blocks_60s_pair_stats':[{p:{'best_lag':{'valid':True,'score':score,'lag_10ms_bins':lag}}
                                                for p in ('ch0_ch1','ch0_ch2','ch1_ch2')} for _ in range(3)]}}


def test_consistent_envelopes_do_not_claim_sample_alignment():
    result=timing_gate(diagnostic(lag=20))
    assert result['coarse_source_consistency_eligible'] and not result['measured_sample_alignment_proven']


def test_gross_lag_and_weak_information_are_distinct_failures():
    lag=timing_gate(diagnostic(lag=21));weak=timing_gate(diagnostic(score=.4999))
    assert not lag['coarse_source_consistency_eligible'] and not weak['coarse_source_consistency_eligible']
    assert lag['pairs']['ch0_ch1']['sufficient_informative_blocks']
    assert not weak['pairs']['ch0_ch1']['sufficient_informative_blocks']


def test_source_gate_cannot_erase_bad_channels_or_outlier_blocks():
    duplicate=diagnostic();duplicate['pcm']['exact_duplicate_flags']['ch0_ch1']=True
    assert not timing_gate(duplicate)['coarse_source_consistency_eligible']
    rail=diagnostic();rail['pcm']['channels'][0]['rail_fraction']=.01
    assert not timing_gate(rail)['coarse_source_consistency_eligible']
    quiet=diagnostic();quiet['pcm']['channels'][0]['rms']=1
    assert not timing_gate(quiet)['coarse_source_consistency_eligible']
    outlier=diagnostic();outlier['envelope']['blocks_60s_pair_stats'][2]['ch1_ch2']['best_lag']['lag_10ms_bins']=21
    assert not timing_gate(outlier)['coarse_source_consistency_eligible']


def test_corrupt_last_node_is_rejected_before_any_PCM_decoding(tmp_path,monkeypatch):
    monkeypatch.setattr(runner,'BASE',tmp_path)
    cfg={'source':{'mirror_commit':'frozen'}};prov={'commit':'test'}
    for node in runner.NODES:
        folder=tmp_path/node;folder.mkdir();body=folder/'pcm.bin'
        with body.open('wb') as f:f.truncate(5760000)
        request={'complete':True,'url':runner.source_url(cfg,node),'status':206,'range':'bytes=44-5760043',
                 'content_range':'bytes 44-5760043/57618044','content_length':'5760000','size_bytes':5760000,
                 'sha256':hashlib.sha256(body.read_bytes()).hexdigest()}
        (folder/'request.json').write_text(json.dumps(request))
        artifacts=[runner.file_evidence(p) for p in (body,folder/'request.json')]
        record={'complete':True,'stage':node,'entry':{'path':f'audio/dev/S02_{node}.CH1.wav'},'provenance':prov,'artifacts':artifacts,'request':request}
        if node=='U03':record['provenance']={'commit':'corrupt'}
        (folder/'result.json').write_text(json.dumps(record))
    calls=[]
    monkeypatch.setattr(runner.np,'fromfile',lambda *args,**kwargs:calls.append(args))
    with pytest.raises(ValueError,match='provenance'):
        runner.audit(cfg,prov,[],tmp_path/'audit',{'source_exposure':{}})
    assert calls==[]
