import numpy as np
import pytest


def test_risk_features_are_origin_order_invariant_and_empty_safe():
    from autorole.data.local_risk import risk_features
    from autorole.data.local_receipt_history import LocalReceiptHistory
    h = LocalReceiptHistory(2, 2)
    empty = risk_features(h.decision_view(0))
    assert empty.shape == (11,) and np.isfinite(empty).all()
    h.advance(0, [1., 2.], [('x', [3., 4.]), ('y', [5., 6.])])
    a = h.decision_view(3)
    b = h.decision_view(3)
    b.peer_tokens[:] = b.peer_tokens[::-1]
    np.testing.assert_array_equal(risk_features(a), risk_features(b))


def test_summary_loses_payload_age_pairing_not_just_origin_order():
    """A source-free information-loss witness, not native utility attribution.

    Independent zero-mean AR(1) peers with known coefficient 1/2 have conditional
    mean payload * (1/2)**age. Swapping which value is old changes this forecast,
    although the existing aggregate features are identical. No current truth is
    needed to distinguish the original legal local receipt states.
    """
    from autorole.data.local_risk import risk_features
    from autorole.data.local_receipt_history import LocalReceiptHistory
    views=[]
    for sign in (-1.,1.):
        h=LocalReceiptHistory(2,2)
        h.advance(0,[0.,0.],[('old',[sign,sign])])
        h.advance(9,[0.,0.],[('recent',[-sign,-sign])])
        views.append(h.decision_view(10))
    np.testing.assert_array_equal(risk_features(views[0]),risk_features(views[1]))
    predicted=[]
    for view in views:
        tokens=view.peer_tokens
        predicted.append((tokens[:,:2] * (0.5**tokens[:,-1,None])).mean(0))
    np.testing.assert_array_equal(predicted[0],-predicted[1])
    np.testing.assert_array_equal(predicted[0],[0.24951171875,0.24951171875])
    assert not np.array_equal(views[0].peer_tokens,views[1].peer_tokens)


def test_pair_moments_distinguish_collision_with_matched_marginal_control():
    from autorole.data.local_window_utility import age_pair_features
    row=dict(features=[0.]*11,width=3,peer_tokens=[[-1.,-1.,10.],[1.,1.,1.]])
    swapped={**row,'peer_tokens':[[-1.,-1.,1.],[1.,1.,10.]]}
    assert age_pair_features(row).shape==(18,)
    assert not np.array_equal(age_pair_features(row),age_pair_features(swapped))
    np.testing.assert_array_equal(age_pair_features(row,paired=False),age_pair_features(swapped,paired=False))
    np.testing.assert_array_equal(age_pair_features(row),age_pair_features({**row,'peer_tokens':row['peer_tokens'][::-1]}))
    assert np.isfinite(age_pair_features({**row,'peer_tokens':[]})).all()
    with pytest.raises(ValueError):age_pair_features({**row,'peer_tokens':[[1.,2.,-1.]]})


def test_history_contexts_respect_paid_observations_and_predecision_cut():
    from autorole.data.local_history_context import window_contexts
    values=np.arange(30.).reshape(5,3,2)
    actions=np.array([[1,1,1],[1,0,1],[0,1,0],[0,0,1],[1,1,1]],bool)
    graph=np.array([[0,1,0],[1,0,1],[0,1,0]],bool)
    request=[dict(step=3,actor=0)]
    a=window_contexts(values,actions,graph,request,history_steps=4)
    assert a['local'].shape==(1,3,4,3)
    assert not a['local'][0,2].any()  # Remote node never visible locally.
    assert a['causal_global'][0,2,2,-1]==1  # Remote paid observation at t=1.
    assert not a['local'][0,1,1].any()  # No bootstrap peer receipt.
    changed=values.copy();changed[~actions]+=1000;changed[3:]+=2000
    b=window_contexts(changed,actions,graph,request,history_steps=4)
    for k in a:np.testing.assert_array_equal(a[k],b[k])
    changed=values.copy();changed[1,2]+=1000
    b=window_contexts(changed,actions,graph,request,history_steps=4)
    np.testing.assert_array_equal(a['local'],b['local'])
    assert not np.array_equal(a['causal_global'],b['causal_global'])


def test_history_contexts_node_permutation_and_unknown_zero_mask():
    from autorole.data.local_history_context import window_contexts
    values=np.zeros((4,3,2));actions=np.ones((4,3),bool)
    graph=np.array([[0,1,0],[1,0,1],[0,1,0]],bool);p=np.array([2,0,1])
    a=window_contexts(values,actions,graph,[dict(step=2,actor=0)],history_steps=3)
    b=window_contexts(values[:,p],actions[:,p],graph[np.ix_(p,p)],
                      [dict(step=2,actor=1)],history_steps=3)
    for k in a:np.testing.assert_array_equal(b[k],a[k][:,p])
    assert a['local'][0,0,-1,-1]==1 and a['local'][0,2,-1,-1]==0
    with pytest.raises(ValueError):window_contexts(values,actions,graph,[dict(step=4,actor=0)])


def test_history_set_model_permutation_mask_and_parameter_count():
    import torch
    from autorole.data.local_history_model import HistorySetRegressor
    torch.manual_seed(4);model=HistorySetRegressor().eval()
    h=torch.zeros(2,3,26,3);h[:,0,:,2]=1;h[:,0,:,0]=1
    actor=torch.tensor([[1,0,0],[0,1,0]],dtype=torch.bool)
    graph=torch.tensor([[0,1,0],[1,0,1]],dtype=torch.bool);w=torch.tensor([2.,3.])
    first=model(h,actor,graph,w);p=[2,0,1]
    torch.testing.assert_close(first,model(h[:,p],actor[:,p],graph[:,p],w))
    changed=h.clone();changed[:,1:,:,:2]=1000
    torch.testing.assert_close(first,model(changed,actor,graph,w),rtol=0,atol=0)
    assert sum(p.numel() for p in model.parameters())==4770


def test_history_fit_masks_illegal_targets_and_is_reproducible():
    from autorole.data.local_history_model import fit_history_model,predict_history
    rng=np.random.default_rng(8);h=rng.normal(size=(12,3,26,3));h[:,:,:,2]=1
    actor=np.tile([True,False,False],(12,1));graph=np.tile([False,True,False],(12,1))
    w=np.tile([1,2,3],4);y=rng.normal(size=(12,2))
    model,norm=fit_history_model(h,actor,graph,w,y,seed=1,updates=5,batch_size=12)
    modified=y.copy();modified[w==1]=999;modified[w==2,1]=-999
    other,norm2=fit_history_model(h,actor,graph,w,modified,seed=1,updates=5,batch_size=12)
    assert norm==norm2
    np.testing.assert_array_equal(predict_history(model,norm,h,actor,graph,w),
                                  predict_history(other,norm2,h,actor,graph,w))
    assert norm['offset_support']==[8,4] and len(norm['losses'])==5


def test_history_training_learns_sourcefree_signed_local_signal():
    from autorole.data.local_history_model import fit_history_model,predict_history
    x=np.linspace(-2,2,64);h=np.zeros((64,1,26,3));h[:,:,:,2]=1;h[:,0,-1,0]=x
    actor=np.ones((64,1),bool);graph=np.zeros((64,1),bool);w=np.full(64,3)
    y=np.c_[x,-x]
    model,norm=fit_history_model(h,actor,graph,w,y,seed=3,updates=100,batch_size=64)
    prediction=predict_history(model,norm,h,actor,graph,w)
    assert np.mean((prediction-y)**2)<.1*np.var(y)
    assert len(norm['losses'])==100


def test_history_runner_fit_cannot_consume_calibration_targets(monkeypatch):
    from pathlib import Path
    from copy import deepcopy
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_local_history_ladder import train_and_score,main
    rng=np.random.default_rng(5);h=np.zeros((12,3,26,3));h[:,:,:,2]=1
    arrays=dict(local=h,causal_global=h.copy(),is_actor=np.tile([True,False,False],(12,1)),
        one_hop=np.tile([False,True,False],(12,1)),widths=np.full(12,3),steps=np.arange(1,13),
        actors=np.zeros(12,int),rosters=np.ones(12,int),fit=np.arange(12)<8,
        calibration=np.arange(12)>=8,targets=rng.normal(size=(12,2)))
    rows=[dict(step=i+1,actor=0,width=3,cumulative_mse=[1.,2.,3.]) for i in range(12)]
    parent={'result':{'panels':{'1':{'peer':{'windows':rows}}},'prediction':{
        'constants':{'3':0},'calibration':{'1_peer':{'means':dict(early=1.,late=3.,constant=1.,oracle=1.)}}}}}
    cfg=dict(modes=['local','causal_global'],seeds=[1],updates=2,batch_size=12,learning_rate=.001)
    first=train_and_score(arrays,parent,cfg)
    changed=deepcopy(arrays);changed['targets'][8:]+=10000
    second=train_and_score(changed,parent,cfg)
    for k in first:
        assert first[k]['weights']==second[k]['weights']
        assert first[k]['normalization']==second[k]['normalization']
    assert first['local_1']['weights']==first['causal_global_1']['weights']
    assert main([])==0


def test_regime_score_paid_sample_gap_and_training_only_edges(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from audit_indoor_history_regimes import change_score,assign_regimes
    h=np.zeros((5,2,5,3));actor=np.tile([True,False],(5,1))
    for i in range(5):h[i,0,1]=[0,0,1];h[i,0,4]=[3*i,6*i,1]
    scores,support=change_score(h,actor)
    np.testing.assert_array_equal(scores,2.5*np.arange(5)**2)
    changed=h.copy();changed[:,1]+=999;changed[:,0,2,:2]+=999
    np.testing.assert_array_equal(change_score(changed,actor)[0],scores)
    fit=np.array([1,1,1,0,0],bool);edges,_=assign_regimes(scores,support,fit)
    modified=scores.copy();modified[3:]+=1000
    np.testing.assert_array_equal(assign_regimes(modified,support,fit)[0],edges)
    h[0,0,1,-1]=0
    assert not change_score(h,actor)[1][0]


def test_ridge_fit_is_training_only_and_scores_are_finite():
    from autorole.data.local_risk import fit_risk
    x = np.random.default_rng(3).normal(size=(100, 11))
    y = np.square(x[:, 0]) + 2
    model = fit_risk(x, y, alpha=.001)
    assert model.predict(x).shape == (100,)
    assert np.isfinite(model.predict(x)).all() and (model.predict(x) >= 0).all()
    np.testing.assert_array_equal(model.mean, x.mean(0))
    with pytest.raises(ValueError):
        fit_risk(x, y[:-1], alpha=.001)
    with pytest.raises(ValueError):
        fit_risk(x, y * np.nan, alpha=.001)


def test_signed_utility_fit_retains_harm_without_changing_old_risk():
    from autorole.data.local_risk import fit_risk, fit_signed_utility
    x = np.arange(-4., 5.)[:, None]
    y = 2 * x[:, 0] - 1
    model = fit_signed_utility(x, y, alpha=.001)
    assert model.predict(x)[0] < 0 < model.predict(x)[-1]
    np.testing.assert_allclose(model.predict(x), y, atol=.01)
    assert model.to_dict()['nonnegative'] is False
    with pytest.raises(ValueError): fit_risk(x, y, alpha=.001)
    old = fit_risk(x, y + 10, alpha=.001)
    assert set(old.to_dict()) == {'mean', 'scale', 'weights'}
    assert old.predict([[-100.]])[0] == 0


def test_quadratic_capacity_manual_terms_and_fit_only_transform(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_local_utility_capacity import quadratic, evaluate
    x=np.random.default_rng(1).normal(size=(160,11)); y=x[:,0]**2 - 2*x[:,1]*x[:,2]
    q=quadratic(x)
    assert q.shape==(160,77)
    np.testing.assert_array_equal(q[:,:11],x)
    np.testing.assert_array_equal(q[:,11],x[:,0]**2)
    np.testing.assert_array_equal(q[:,12],x[:,0]*x[:,1])
    first=evaluate(x,y,120,.001)
    assert first['calibration_mse']<.01 and first['coefficients']==78
    changed=y.copy();changed[120:]+=100
    second=evaluate(x,changed,120,.001)
    assert first['model']==second['model']
    with pytest.raises(ValueError):quadratic(np.full((2,11),1e200))
def test_fixed_exchange_audit_separates_hindsight_and_temporal_failure(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    from audit_indoor_exchange_static import analyze, main
    assert main([]) == 0
    rows = [dict(step=step, masks=[[True, False, False], [False, True, False], [False, False, True]],
                 feasible=[True, True, True], cumulative_mse=[10., a, b])
            for step, a, b in [(1, 0., 9.), (10, 0., 9.), (20, 20., 0.), (30, 20., 0.)]]
    result = analyze({'samples': rows})
    assert result['first_two_selected_pair'] == (0, 1)
    assert result['best_fixed_pair'] == (0, 2)
    assert result['last_two_gain'] == -10.
    assert result['fixed_hindsight_capture_fraction'] == .55
    rows[0]['feasible'][2] = False
    rows[0]['cumulative_mse'][2] = None
    result = analyze({'samples': rows})
    rule = next(r for r in result['rules'] if r['pair'] == (0, 2))
    assert rule['losses'][0] == 10. and not rule['applicable'][0]
    for row in rows:
        row['feasible'] = [True, False, False]
        row['cumulative_mse'] = [10., None, None]
    result = analyze({'samples': rows})
    assert result['best_fixed_pair'] is None and result['fixed_hindsight_capture_fraction'] is None
def test_exchange_reachability_restricts_opportunity_and_preserves_baseline(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    from audit_indoor_exchange_reachability import distances, restrict, main
    assert main([]) == 0
    d = distances(4, [[0,1], [1,2], [2,3], [3,0]])
    assert d[0,2] == 2 and d[0,1] == 1
    panel = {'samples': [dict(step=1, masks=[[1,0,0,0],[0,1,0,0],[0,0,1,0]],
        feasible=[True,True,True], cumulative_mse=[10.,8.,2.])]}
    result = restrict(panel, d)
    assert result['mean_gains'] == {'onehop':2., 'twohop':8., 'unrestricted':8.}
    assert result['retained_fraction']['onehop'] == .25
    panel['samples'][0]['feasible'][1:] = [False,False]
    result = restrict(panel,d)
    assert result['mean_gains']['onehop'] == 0 and result['retained_fraction']['onehop'] is None
