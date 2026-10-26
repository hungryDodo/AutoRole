from pathlib import Path
import json
import sys

import pytest
import yaml

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import fit_dipco_transfer as transfer


def test_complete_reference_with_excess_annotation_delta_fails_before_any_fit(tmp_path,monkeypatch):
    keys=('parent_pilot_config','reference_result','reference_arrays','reference_replay','waveform_manifest','annotation_manifest')
    source={}
    for key in keys:
        source[key]=key+'.json';source[key+'_sha256']='0'*64
        (tmp_path/source[key]).write_text('{}')
    (tmp_path/source['reference_result']).write_text(json.dumps({'complete':True,'reference':{'max_abs_node_delta_seconds':.200001}}))
    (tmp_path/source['reference_replay']).write_text(json.dumps({'complete':True}))
    cfg={'schema':'autorole.dipco.transfer.v1','status':'frozen_allS02_fit_then_independent_S04_development_check','source':source,'fit':{'minimum_ticks_per_class':5}}
    monkeypatch.setattr(transfer,'ROOT',tmp_path)
    monkeypatch.setattr(transfer,'repository_state',lambda root:('fake',''))
    monkeypatch.setattr(transfer,'committed_bytes',lambda *args:yaml.safe_dump(cfg).encode())
    monkeypatch.setattr(transfer.parent,'read_binding',lambda path,digest:tmp_path/path)
    monkeypatch.setattr(transfer.parent,'load',lambda:({}, {}, [], {}))
    calls=[];monkeypatch.setattr(transfer,'fit_model',lambda *args,**kwargs:calls.append(True))
    with pytest.raises(ValueError,match='annotation clock'):
        transfer.main()
    assert calls==[]
