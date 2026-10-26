from pathlib import Path
import json
import sys

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import run_dipco_base_pilot as runner


def test_provider_adapter_keeps_reference_times_and_excludes_word_demographics():
    raw={'session_id':'S02','speaker_id':'P05','words':'[noise] ignored','gender':'ignored',
         'start_time':{'close-talk':'00:00:00',**{n:'00:00:00' for n in runner.NODES}},
         'end_time':{'close-talk':'00:00:01',**{n:'00:00:01' for n in runner.NODES}}}
    adapted=runner.provider_rows(json.dumps([raw]))
    assert adapted[0]['speaker']=='P05' and 'words' not in adapted[0] and 'gender' not in adapted[0]
    assert runner.prepare_reference_intervals(adapted)['target_ids'][0]==1
    raw['session_id']='S09'
    with pytest.raises(ValueError,match='foreign session'):runner.provider_rows(json.dumps([raw]))


def test_whole_blob_identity_precedes_any_JSON_interpretation(tmp_path,monkeypatch):
    def fake_transfer(*args,**kwargs):
        (tmp_path/'S02.json').write_bytes(b'not the pinned source JSON')
        return {'complete':True,'size_bytes':len(b'not the pinned source JSON')}
    monkeypatch.setattr(runner,'hf_range_to_file',fake_transfer)
    calls=[];monkeypatch.setattr(runner,'provider_rows',lambda raw:calls.append(raw))
    cfg={'source':{'mirror_commit':'frozen','annotation_path':'transcriptions/dev/S02.json','annotation_git_blob_sha1':'0'*40}}
    with pytest.raises(ValueError,match='Git blob identity'):
        runner.reference(cfg,{},[],tmp_path,{'source_exposure':{}})
    assert calls==[]


def test_quality_uses_fixed_three_classes_and_retains_confusion():
    result=runner.quality(np.array([0,1,2]),np.array([0,1,2]))
    assert result['macroF1']==1 and result['accuracy']==1 and result['confusion']==np.eye(3,dtype=int).tolist()
    assert runner.quality(np.zeros(2,dtype=int),np.zeros(2,dtype=int))['macroF1']==pytest.approx(1/3)
