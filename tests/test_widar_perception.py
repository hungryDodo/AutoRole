import numpy as np
from autorole.models.widar_perception import history_rows,trial_weights
def test_history_is_oldest_to_newest_and_resets_per_trial():
 x=np.arange(20).reshape(5,4);out=history_rows(x);assert out.shape==(2,16);assert np.array_equal(out[0],x[:4].ravel())
def test_trial_weight_not_window_weight():assert np.allclose(trial_weights([1,1,1]),[1/3]*3)
def test_future_row_cannot_change_earlier_history():
 x=np.arange(20).reshape(5,4);assert np.array_equal(history_rows(x)[0],history_rows(np.vstack((x[:4],x[4]+99)))[0])

def test_trial_equal_NLL_is_not_pooled_window_NLL():
    from autorole.models.widar_perception import score
    y=np.zeros(10,dtype=np.int64);p=np.full((10,6),.02);p[:,0]=.9
    p[-1]=[.1,.18,.18,.18,.18,.18]
    report=score(y,p,np.asarray(['long']*9+['short']))
    expected=(-np.log(.9)-np.log(.1))/2
    assert abs(report['trial_NLL_nats']-expected)<1e-12
    assert abs(report['trial_NLL_nats']+np.log(p[:,0]).mean())>.1
    assert abs(np.asarray(report['confusion']).sum()-2)<1e-12


def test_zero_readout_and_bad_probabilities_rejected():
    import pytest
    from autorole.models.widar_perception import score,history_metadata
    with pytest.raises(ValueError):history_rows(np.zeros((3,13)))
    with pytest.raises(ValueError):history_metadata(np.asarray([100000,200000,300000,500000]))
    with pytest.raises(ValueError):score(np.asarray([0]),np.zeros((1,6)),np.asarray(['one']))


def test_DEV_poisoning_does_not_change_shared_FIT_parameters():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from fit_widar_perception import fit_only
    X=np.vstack([np.eye(6),1.1*np.eye(6),100*np.eye(6)])
    y=np.tile(np.arange(6,dtype=np.int64),3);splits=np.asarray(['FIT']*12+['DEV']*6)
    opts=dict(ridge=.001,maxiter=1000,maxfun=2000,gtol=1e-8,ftol=1e-14)
    before=fit_only(X,y,splits,opts);X[12:]=999;y[12:]=5-y[12:]
    after=fit_only(X,y,splits,opts)
    for key in ('mean','std','theta','class_weights'):
        assert np.array_equal(before[key],after[key]),key


def test_manifest_split_violation_rejected_before_array_read():
    import sys,pytest
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from fit_widar_perception import authenticate_members
    members=[dict(gesture=g,repetition=d,receiver=r,trial_id=f'g{g:02d}_d{d:02d}',
                  split='DEV') for g in range(1,7) for d in range(1,5) for r in (1,2)]
    with pytest.raises(ValueError,match='frozen split'):
        authenticate_members(dict(complete=True,members=members))


def test_corrupt_cohort_metadata_rejected_before_any_payload_request(tmp_path,monkeypatch):
    import sys,pytest,copy
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import prepare_widar_perception as prepare
    expected=[dict(gesture=1,repetition=1,receiver=r,entry=dict(local_offset=r*100)) for r in (1,2)]
    changed=copy.deepcopy(expected);changed[0]['entry']['local_offset']=999
    monkeypatch.setattr(prepare,'catalog',lambda cfg:dict(members=expected))
    monkeypatch.setattr(prepare,'sha',lambda path:'same_config')
    monkeypatch.setattr(prepare,'load',lambda path:dict(complete=True,config=dict(sha256='same_config'),members=changed))
    def forbidden(*args,**kwargs):raise AssertionError('payload request before metadata authentication')
    monkeypatch.setattr(prepare,'request',forbidden)
    with pytest.raises(ValueError,match='pinned directory'):
        prepare.pair({},1,1,tmp_path)


def test_independent_sixclass_integer_accumulator_and_trial_denominator():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import replay_widar_perception as independent
    theta=np.vstack((np.eye(6),np.zeros(6)))
    qx,W,bias,ins,ws,acc=independent.quant(theta,np.asarray([[1.]*6,[-1.]*6]))
    assert qx.dtype==np.int8 and acc.dtype==np.int32
    assert np.array_equal(acc,np.asarray([[16129]*6,[-16129]*6],np.int32))
    y=np.zeros(10,np.int64);p=np.full((10,6),.02);p[:,0]=.9;p[-1]=[.1,.18,.18,.18,.18,.18]
    r=independent.score(y,p,np.asarray(['long']*9+['short']))
    assert abs(r['trial_NLL_nats']-(-np.log(.9)-np.log(.1))/2)<1e-12
