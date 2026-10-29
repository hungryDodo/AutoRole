import numpy as np
from autorole.models.widar_reference import center_from_raw,reference_rows


def fixture(w=6):
    cheap=np.arange(w*13,dtype=np.int32).reshape(w,13);cheap[:,(0,3,4,5)]=2
    heavy=(np.arange(w*16,dtype=np.int16).reshape(w,16)%17-8).astype(np.int8)
    return cheap,heavy


def test_cheap_and_full_dimensions_and_named_reference_state():
    cheap,heavy=fixture();a=reference_rows(cheap);b=reference_rows(cheap,heavy)
    assert a['X'].shape==(3,60) and b['X'].shape==(3,124)
    assert a['reference_values'].dtype==np.int32 and a['reference_valid'].dtype==np.uint8
    assert np.array_equal(a['X'][:,-8:-4],np.broadcast_to(a['reference_values'],(3,4)))


def test_current_or_reference_invalid_masks_prevent_only_that_subtraction():
    cheap,heavy=fixture();cheap[0,3]=0;cheap[2,4]=0
    raw=reference_rows(cheap,heavy);centered=reference_rows(cheap,heavy,centered=True)
    assert raw['reference_valid'][0]==0
    assert centered['X'][0,2*29+7]==raw['X'][0,2*29+7]  # current count index4 is zero


def test_first_window_reference_centers_itself_when_valid():
    cheap,_=fixture();raw=reference_rows(cheap);got=reference_rows(cheap,centered=True)
    for value in (6,7,8,12):assert got['X'][0,value]==0
    assert np.array_equal(raw['X'][:,-8:],got['X'][:,-8:])


def test_future_poison_does_not_change_existing_prefix_or_trial_reset_reference():
    cheap,heavy=fixture();before=reference_rows(cheap,heavy,centered=True);poison_cheap=np.vstack((cheap,np.full((2,13),999999,np.int32)));poison_heavy=np.vstack((heavy,np.full((2,16),127,np.int8)))
    after=reference_rows(poison_cheap,poison_heavy,centered=True)
    assert np.array_equal(before['X'],after['X'][:len(before['X'])])
    reset=reference_rows(cheap[1:],heavy[1:]);assert not np.array_equal(before['reference_values'],reset['reference_values'])


def test_inputs_are_not_mutated_and_nonreference_coordinates_stay_identical():
    cheap,heavy=fixture();c,h=cheap.copy(),heavy.copy();raw=reference_rows(cheap,heavy);centered=reference_rows(cheap,heavy,centered=True)
    assert np.array_equal(cheap,c) and np.array_equal(heavy,h)
    assert np.array_equal(raw['X'][:,13:29],centered['X'][:,13:29])


def test_compiled_control_matches_direct_centering_on_integer_fixtures():
    rng=np.random.default_rng(7)
    for full in (False,True):
        cheap=rng.integers(-20,30,size=(9,13),dtype=np.int32);cheap[:,(0,3,4,5)]=rng.integers(0,4,size=(9,4),dtype=np.int32);heavy=rng.integers(-127,128,size=(9,16),dtype=np.int8) if full else None
        raw=reference_rows(cheap,heavy);direct=reference_rows(cheap,heavy,centered=True)
        assert np.array_equal(center_from_raw(raw['X'],profile='full' if full else 'cheap'),direct['X'])


def test_streaming_and_actual_host_subtractions_are_distinct_and_raw_does_none():
    import pytest
    cheap,_=fixture()
    raw=reference_rows(cheap);direct=reference_rows(cheap,centered=True)
    assert raw['centering_subtractions']==raw['host_reconstruction_subtractions']==0
    assert direct['centering_subtractions']==6*4
    assert direct['host_reconstruction_subtractions']==3*4*4
    for flag in (-1.,1.5,256.):
        bad=raw['X'].copy();bad[0,-1]=flag
        with pytest.raises(ValueError,match='reference flags'):
            center_from_raw(bad,profile='cheap')


def test_fold_training_never_uses_other_repetition_features_or_labels():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from fit_widar_reference import fit_training_repetition
    X=np.vstack((np.eye(6),1.1*np.eye(6),np.eye(6)*9));y=np.tile(np.arange(6,dtype=np.int64),3)
    repetitions=np.asarray([1]*12+[2]*6)
    opts=dict(ridge=.001,maxiter=1000,maxfun=2000,gtol=1e-8,ftol=1e-14)
    for train in (1,2):
        before=fit_training_repetition(X,y,repetitions,train,opts)
        changed=X.copy();targets=y.copy();held=repetitions!=train
        changed[held]=999;targets[held]=5-targets[held]
        after=fit_training_repetition(changed,targets,repetitions,train,opts)
        for key in ('theta','mean','std','class_weights'):
            assert np.array_equal(before[key],after[key])


def test_independent_reference_history_objective_and_integer_golden_values():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import replay_widar_reference as proof
    cheap,heavy=fixture()
    raw,*_=proof.literal_rows(cheap,heavy,'full','raw')
    centered,refs,flags,stream,host=proof.literal_rows(cheap,heavy,'full','centered')
    assert np.array_equal(centered,proof.compiled_from_raw(raw,'full'))
    assert centered.shape==(3,124) and stream==24 and host==48
    assert np.array_equal(centered[0,[6,7,8,12]],np.zeros(4))
    theta=np.vstack((np.eye(6),np.zeros(6)))
    qx,W,bias,sx,sw,acc=proof.quantize(theta,np.ones((1,6)))
    assert np.array_equal(acc,np.full((1,6),16129,np.int32))
    loss,gradient=proof.objective(np.zeros((3,6)),np.zeros((6,2)),np.arange(6),np.ones(6),.001)
    assert abs(loss-np.log(6))<1e-12 and np.linalg.norm(gradient)<1e-12

def test_readout_point_requires_every_held_trial_and_exact_time():
    import pytest
    from autorole.models.widar_readout_position import point_indices
    rows=[(g,d,r,t) for g in range(1,7) for d in (1,2) for r in (1,2) for t in (400000,700000,1000000)]
    a=dict(labels=np.asarray([g-1 for g,d,r,t in rows],np.int64),
           repetitions=np.asarray([d for g,d,r,t in rows],np.int8),receivers=np.asarray([r for g,d,r,t in rows],np.int8),
           trials=np.asarray([f'g{g:02d}_d{d:02d}_r{r}' for g,d,r,t in rows]),
           window_ends_us=np.asarray([t for g,d,r,t in rows],np.int64))
    ix=point_indices(a,'f12',700000)
    assert len(ix)==12 and np.all(a['repetitions'][ix]==2)
    broken={k:v.copy() for k,v in a.items()};broken['window_ends_us'][ix[0]]=600000
    with pytest.raises(ValueError,match='all12'):point_indices(broken,'f12',700000)


def test_readout_prefix_cost_charges_initial_warmup_and_all_earlier_heads():
    from autorole.models.widar_readout_position import prefix_cost
    cheap=np.zeros((10,13),np.int32);cheap[:,0]=100
    source=dict(meta=dict(records=1001,windows=10),work=dict(logged_bytes=1001*215),
                arrays=dict(cheap_i32=cheap,elapsed_us=np.arange(1001,dtype=np.int64)*1000,
                            window_ends_us=np.arange(1,11,dtype=np.int64)*100000))
    full=prefix_cost(source,'full',1000000)
    assert full['captured_records']==1001 and full['initial_records']==1
    assert full['heavy_jobs']==10 and full['heavy_packet_decode_calls']==1010 and full['seed_redecodes']==9
    assert full['FFT_transforms']==600 and full['scheduled_head_readouts']==7
    assert full['head_MACs']==124*6*7
    early=prefix_cost(source,'full',400000)
    assert early['captured_records']==401 and early['heavy_packet_decode_calls']==404 and early['scheduled_head_readouts']==1
    cheap_cost=prefix_cost(source,'cheap',1000000)
    assert cheap_cost['captured_records']==1001 and cheap_cost['heavy_jobs']==cheap_cost['heavy_packet_decode_calls']==0
    assert cheap_cost['head_MACs']==60*6*7
    future=dict(meta=dict(records=1101,windows=11),work=dict(logged_bytes=1101*215),
                arrays=dict(cheap_i32=np.vstack((cheap,cheap[:1])),elapsed_us=np.arange(1101,dtype=np.int64)*1000,
                            window_ends_us=np.arange(1,12,dtype=np.int64)*100000))
    assert prefix_cost(future,'full',400000)==early


def test_readout_support_cannot_pool_away_one_failed_direction():
    from autorole.models.widar_readout_position import compare_groups
    groups=[]
    for fold in ('f12','f21'):
        rep=2 if fold=='f12' else 1
        for profile in ('cheap','full'):
            for t in (400000,700000,1000000):
                nll=({400000:2.,700000:1.5,1000000:1.}[t] if profile=='full' else 2.)
                f1=.6 if t==1000000 and profile=='full' else .4
                units={f'g{g:02d}_d{rep:02d}_r{r}':dict(NLL_nats=nll) for g in range(1,7) for r in (1,2)}
                groups.append(dict(fold=fold,profile=profile,deadline_us=t,
                                   quality=dict(overall=dict(trial_NLL_nats=nll,macroF1=f1,per_node_trial=units))))
    thresholds=dict(minimum_full_NLL_gain_t04_to_t10_nats=.05,maximum_full_F1_loss_t04_to_t10=.02,
        minimum_cheap_minus_full_NLL_at_t10_nats=.05,maximum_full_F1_loss_vs_cheap_t10=.02,minimum_full_F1_t10=.4)
    assert all(x['support'] for x in compare_groups(groups,thresholds).values())
    bad=next(g for g in groups if (g['fold'],g['profile'],g['deadline_us'])==('f21','full',1000000))
    bad['quality']['overall']['trial_NLL_nats']=2.1
    assert not compare_groups(groups,thresholds)['f21']['support']


def test_independent_readout_scores_and_cumulative_cost_golden_values():
    import sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts/data'))
    import replay_widar_readout_position as proof
    cheap=np.zeros((10,13),np.int32);cheap[:,0]=100
    source=dict(meta=dict(records=1001,windows=10),work=dict(logged_bytes=215215),
                arrays=dict(cheap_i32=cheap,elapsed_us=np.arange(1001,dtype=np.int64)*1000,
                            window_ends_us=np.arange(1,11,dtype=np.int64)*100000))
    c=proof.prefix_cost(source,'full',1000000)
    assert c['captured_records']==1001 and c['heavy_packet_decode_calls']==1010
    assert c['scheduled_head_readouts']==7 and c['head_MACs']==5208 and c['seed_redecodes']==9
    y=np.repeat(np.arange(6,dtype=np.int64),2);p=np.full((12,6),1/6)
    score=proof.score(y,p,np.asarray([f'unit{i}' for i in range(12)]))
    assert abs(score['trial_NLL_nats']-np.log(6))<1e-12
    assert abs(score['macroF1']-1/21)<1e-12
