"""Endpoint proof handles sparse/missing windows without accessing future CSI."""
import copy
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
import prepare_widar_endpoint as prep
import replay_widar_endpoint as proof
from test_widar_frontend import deflated,record


@pytest.mark.parametrize('last',[1000000,1001000])
def test_independent_explicit_endpoint_with_sparse_windows_and_opaque_tail(last):
    times=[0,100000,500000,900000,last]
    raw=b''.join(record(t,i,zero=(i%2==0)) for i,t in enumerate(times))
    blob,entry,digest=deflated(raw)
    stream=prep.parse_stream(prep.inflate_member(blob,entry,digest),cutoff_us=1000000)
    arrays,jobs=prep.endpoint_arrays(stream,1000000)
    report=proof.prove_member(blob,entry,arrays,jobs)
    assert all(report['flags'].values()) and report['counts']['zero_energy_packets']>0
    assert len(arrays['window_ends_us'])==10
    tampered=copy.deepcopy(arrays);tampered['heavy_i8'][9,15]^=1
    with pytest.raises(ValueError,match='heavy_i8'):
        proof.prove_member(blob,entry,tampered,jobs)


def test_static_endpoint_inputs_ignore_all_six_earlier_heavy_windows():
    from autorole.models.widar_reference import reference_rows
    cheap=np.arange(130,dtype=np.int32).reshape(10,13);heavy=np.arange(160,dtype=np.int8).reshape(10,16)
    other=heavy.copy();other[:6]=0
    assert np.array_equal(reference_rows(cheap,heavy)['X'][-1],reference_rows(cheap,other)['X'][-1])
    other[6,0]^=1
    assert not np.array_equal(reference_rows(cheap,heavy)['X'][-1],reference_rows(cheap,other)['X'][-1])


def test_bootstrap_keeps_receiver_pair_and_model_sets_together():
    from audit_widar_endpoint import bootstrap
    trial=np.arange(24,dtype=float).reshape(6,4);gains=np.stack([trial,trial+3])
    samples,intervals=bootstrap(gains)
    assert samples.shape==(10000,2) and intervals.shape==(2,2)
    assert np.allclose(samples[:,1]-samples[:,0],3,rtol=0,atol=1e-14)


def test_frozen_model_loader_keeps_six_class_inference_contract(tmp_path):
    from audit_widar_endpoint import parameters
    from autorole.models.convex_activity import predict_proba
    folder=tmp_path/'f12_cheap_raw';folder.mkdir()
    np.savez(folder/'float_model.npz',theta=np.zeros((61,6)),mean=np.zeros(60),std=np.ones(60))
    np.savez(folder/'quantized_model.npz',W=np.zeros((60,6),np.int8),bias=np.zeros(6,np.int32),input_scale=1/127,weight_scale=1/127)
    for name in ('model.h','int8_head','kernel.c'):(folder/name).write_bytes(b'synthetic')
    cfg={'models':{'base':str(tmp_path),'kernel_sha256':prep.sha(folder/'kernel.c'),
        'f12_cheap_raw':{key:prep.sha(folder/name) for name,key in [('float_model.npz','float'),('quantized_model.npz','quantized'),('model.h','header'),('int8_head','executable')]}}}
    _,floating,_,_=parameters(cfg,'f12_cheap_raw')
    probabilities=predict_proba(floating,np.zeros((2,60)))
    assert probabilities.shape==(2,6) and np.array_equal(probabilities,np.full((2,6),1/6))


def test_independent_scores_keep_six_classes_and_absolute_tolerance():
    from replay_widar_endpoint_head import score,close
    labels=np.asarray([0,1]);p=np.eye(6)[labels];trials=np.asarray(['g1_r1','g2_r1'])
    metrics=score(labels,p,trials)
    assert metrics['trial_NLL_nats']==0 and metrics['macroF1']==1/3
    assert metrics['node_trials']==2 and len(metrics['confusion'])==6
    with pytest.raises(ValueError):close(1000000.,1000000.+1e-8,'absolute tolerance')
