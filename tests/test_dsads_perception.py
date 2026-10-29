"""Source-free 19-class scoring and split contracts for the DSADS instrument."""
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
import pytest
from autorole.models.widar_perception import score

_SCRIPT=Path(__file__).parents[1]/'scripts/data/run_dsads_perception.py'
sys.path.insert(0,str(_SCRIPT.parent))
_SPEC=importlib.util.spec_from_file_location('dsads_producer_test',_SCRIPT)
producer=importlib.util.module_from_spec(_SPEC);_SPEC.loader.exec_module(producer)


def test_nineteen_class_score_weights_record_groups_not_correlated_rows():
    labels=np.arange(19,dtype=np.int64)
    probabilities=np.full((19,19),.5/18);probabilities[np.arange(19),labels]=.5
    probabilities[-1]=.1/18;probabilities[-1,-1]=.1;probabilities[-1,0]+=.8
    trials=np.asarray([f'record{c}' for c in range(19)])
    labels=np.concatenate((labels,np.repeat(labels[-1],5)))
    probabilities=np.vstack((probabilities,np.repeat(probabilities[-1:],5,axis=0)))
    trials=np.concatenate((trials,np.repeat(trials[-1],5)))
    result=score(labels,probabilities,trials,n_classes=19)
    assert result['node_trials']==19
    assert result['trial_NLL_nats']==pytest.approx((18*-np.log(.5)-np.log(.1))/19)
    assert result['macroF1']==pytest.approx((17+2/3)/19)
    assert result['per_node_trial']['record18']['rows']==6


def test_nineteen_class_score_rejects_wrong_probability_width():
    with pytest.raises(ValueError):score(np.asarray([18]),np.full((1,6),1/6),np.asarray(['r']),n_classes=19)


def test_upstream_authentication_requires_canonical_complete_evidence_sets(tmp_path):
    binding=tmp_path/'binding';artifact=tmp_path/'arrays.npz';result=tmp_path/'result.json'
    binding.write_bytes(b'binding');artifact.write_bytes(b'arrays')
    payload=dict(complete=True,stage='prepare',input_bindings=[producer.ev(binding,'input')],artifacts=[producer.ev(artifact,'artifact')])
    result.write_text(json.dumps(payload))
    assert producer.authenticate_upstream_result(result,stage='prepare',required_bindings=[producer.ev(binding,'input')],required_artifact_paths=[artifact])['complete']
    payload['input_bindings'].append(producer.ev(artifact,'unexpected'));result.write_text(json.dumps(payload))
    with pytest.raises(ValueError): producer.authenticate_upstream_result(result,stage='prepare',required_bindings=[producer.ev(binding,'input')],required_artifact_paths=[artifact])


def test_source_archive_binding_and_literal_reference_costs_are_strict(tmp_path):
    archive=tmp_path/'source.zip';archive.write_bytes(b'opaque archive identity')
    source=dict(archive=str(archive),archive_bytes=archive.stat().st_size,archive_sha256=producer.sha(archive))
    assert producer.verify_source_archive(producer.ev(archive,'opaque source identity'),source)==archive.resolve()
    with pytest.raises(ValueError): producer.verify_source_archive(producer.ev(archive,'opaque source identity'),dict(source,archive_sha256='0'*64))
    assert producer.per_readout_costs(36)==dict(standardization_per_readout=dict(subtractions=36,divisions=72,clips=36),
        quantization_per_readout=dict(divisions=36,clips=36,RNE=36))
