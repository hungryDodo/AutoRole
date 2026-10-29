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

def test_diagnostic_repeatability_and_zero_denominator_are_explicit():
    from autorole.models.widar_fit_diagnostics import pair_statistics
    meta=[dict(gesture=g,repetition=d,receiver=r) for g in range(1,7) for d in (1,2) for r in (1,2)]
    centers=np.asarray([[m['gesture'],0.] for m in meta])
    report=pair_statistics(centers,meta)
    assert len(report['cross_repetition'])==72 and len(report['cross_receiver'])==12
    for r in ('1','2'):
        assert report['receivers'][r]['same_mean_distance']==0
        assert report['receivers'][r]['different_over_same'] is None
        assert report['receivers'][r]['nearest_correct']==6
    assert report['cross_repetition'][0]['distance']==0
    assert report['cross_repetition'][1]['distance']==.5


def test_diagnostic_quantization_factorial_is_additive_and_tie_safe():
    from autorole.models.widar_fit_diagnostics import factorial_logits
    theta=np.zeros((3,6));theta[:2,:2]=[[1,0],[0,1]]
    model=dict(W=(theta[:-1]*127).astype(np.int8),bias=np.zeros(6,np.int32),
               input_scale=1/127,weight_scale=1/127)
    a=factorial_logits(np.asarray([[1.,0.],[.003,0.],[0.,0.]]),theta,model)
    np.testing.assert_allclose(a['input_error']+a['weight_error']+a['interaction'],a['total_error'],atol=1e-12)
    assert np.all(a['pred00']==0) and a['margin00'][-1]==0
    assert not (a['pred11']!=a['pred00']).any()


def test_diagnostic_cross_terms_cannot_be_omitted():
    from autorole.models.widar_fit_diagnostics import factorial_logits
    theta=np.arange(18,dtype=float).reshape(3,6)*.037
    weights=np.rint(theta[:-1]*20).astype(np.int8);bias=np.rint(theta[-1]*127*0.05).astype(np.int32)
    model=dict(W=weights,bias=bias,input_scale=1/127,weight_scale=.05)
    a=factorial_logits(np.asarray([[.0031,-.0071],[.211,.833]]),theta,model)
    assert np.max(np.abs(a['interaction']))>0
    np.testing.assert_allclose(a['interaction'],a['expected_interaction'],rtol=0,atol=1e-12)

def test_FIT_loader_never_opens_missing_DEV_archives(tmp_path,monkeypatch):
    import hashlib,json,sys,yaml
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import diagnose_widar_fit as diagnosis
    cfg=yaml.safe_load(diagnosis.CONFIG.read_text())
    def artifact(path):
        return dict(path=str(path.relative_to(tmp_path)),size_bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    root=tmp_path/'parent';root.mkdir();feature=root/'FIT.npz'
    np.savez(feature,canonical_i8=np.zeros((4,3,30,2),np.int8),
             elapsed_us=np.arange(4,dtype=np.int64)*100000,
             window_ends_us=np.arange(1,5,dtype=np.int64)*100000,
             cheap_i32=np.zeros((4,13),np.int32),heavy_i8=np.zeros((4,16),np.int8),
             grid_valid=np.ones((4,100),np.uint8))
    feature_binding={**artifact(feature),'path':str(feature)}
    members=[]
    for g in range(1,7):
        for d in range(1,5):
            for r in (1,2):
                members.append(dict(gesture=g,repetition=d,receiver=r,trial_id=f'g{g:02d}_d{d:02d}',
                    split='FIT' if d<=2 else 'DEV',windows=4,records=4,
                    arrays=feature_binding if d<=2 else dict(path=str(root/'MISSING_DEV.npz'),size_bytes=1,sha256='0'*64)))
    prepare=root/'prepare.json';prepare.write_text(json.dumps(dict(complete=True,members=members)))
    review=root/'review.json';review.write_text('{}')
    artifacts=[artifact(feature),artifact(prepare)]
    for profile,dim in [('cheap',52),('full',116)]:
        folder=root/'fit'/profile;folder.mkdir(parents=True)
        f=folder/'float_model.npz';q=folder/'quantized_model.npz'
        np.savez(f,theta=np.zeros((dim+1,6)),mean=np.zeros(dim),std=np.ones(dim),class_weights=np.ones(6))
        np.savez(q,W=np.zeros((dim,6),np.int8),bias=np.zeros(6,np.int32),input_scale=1/127,weight_scale=1/127)
        artifacts.extend([artifact(f),artifact(q)])
    row=dict(id=cfg['parent']['id'],raw_result='parent/review.json',
             raw_result_sha256=artifact(review)['sha256'],artifacts=artifacts)
    line=json.dumps(row).encode();(tmp_path/'EXPERIMENT_INDEX.jsonl').write_bytes(line+b'\n')
    cfg['parent'].update(index_row_sha256=hashlib.sha256(line).hexdigest(),result='parent/review.json',
        result_sha256=artifact(review)['sha256'],prepare='parent/prepare.json',
        prepare_sha256=artifact(prepare)['sha256'],model_base='parent/fit')
    monkeypatch.setattr(diagnosis,'ROOT',tmp_path)
    monkeypatch.setattr(diagnosis,'repository_state',lambda root:('synthetic',''))
    monkeypatch.setattr(diagnosis,'committed_bytes',lambda *args:yaml.safe_dump(cfg).encode())
    loaded=diagnosis.load_fit_inputs()
    assert len(loaded['units'])==24
    assert all(u['meta']['repetition']<=2 for u in loaded['units'])
    assert not (root/'MISSING_DEV.npz').exists()
    source_keys=('cheap_i32','heavy_i8','window_ends_us')
    restricted=diagnosis.load_fit_inputs(load_models=False,source_keys=source_keys)
    assert restricted['models']=={}
    assert all(set(u['arrays'])==set(source_keys) for u in restricted['units'])
    assert sum(x['path'].endswith('.npz') for x in restricted['input_bindings'])==24


def test_independent_diagnostic_grid_reasons_have_correct_shape_and_denominators():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import replay_widar_fit_diagnosis as proof
    times=np.asarray([t for t in range(0,201000,1000) if not 10000<=t<=20000],np.int64)
    canonical=np.ones((len(times),3,30,2),np.int8);canonical[times==5000]=0
    valid=np.ones(200,bool);valid[4]=False;valid[14:20]=False
    report=proof.grid_counts(canonical,times,valid.reshape(2,100))
    assert report==dict(zero_energy_packets=1,no_past_grid_points=0,stale_grid_points=6,zero_energy_grid_points=1)
    theta=np.zeros((3,6));theta[:2,:2]=np.eye(2)
    q=dict(W=(theta[:-1]*127).astype(np.int8),bias=np.zeros(6,np.int32),input_scale=1/127,weight_scale=1/127)
    result=proof.factorial(np.asarray([[1.,0.]]),theta,q)
    assert result['integer'][0,0]==16129 and result['margin00'][0]==1
