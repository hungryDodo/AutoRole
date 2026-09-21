import numpy as np
import pytest
from autorole.data.local_receipt_history import LocalReceiptHistory


def test_action_audit_discards_future_policy_actions_but_preserves_spent_prefix(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_replay_action_audit import prefix_reserved_plan
    baseline=np.array([[1,1],[1,0],[0,1],[1,0]],bool)
    actual=np.array([[1,1],[0,1],[1,0],[0,1]],bool)
    work=prefix_reserved_plan(actual,baseline,2)
    np.testing.assert_array_equal(work[:2],actual[:2])
    np.testing.assert_array_equal(work[2:],baseline[2:])
    work[0]=False
    assert actual[0].all() and baseline[0].all()
    with pytest.raises(ValueError):prefix_reserved_plan(actual,baseline,True)


def test_sequential_predictive_decision_cannot_see_current_or_future_values(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_predictive_replay import sequential_actions
    from autorole.data.conditional_trajectory import fit_training_dynamics
    rng=np.random.default_rng(913);values=rng.normal(size=(24,2,1))
    fits=[fit_training_dynamics(values[:12,:,0])]
    actions=np.ones((24,2),bool);graph=~np.eye(2,dtype=bool)
    def sampler(beliefs,fits,step,horizon,draws,seed):
        mu,_=beliefs[0].decision_view(step)
        return np.broadcast_to(mu[:2,None],(3,horizon,2,1)).copy()
    def predict(rows):return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    args=dict(horizon=2,assignment_steps=1,draws=2,seed=1,
        budget=dict(credit_period=1,credit_refill=1,credit_capacity=1),sampler=sampler)
    plan,trace=sequential_actions(values,actions,graph,predict,fits,[15,18],**args)
    changed=values.copy();changed[15:]+=100
    other,second=sequential_actions(changed,actions,graph,predict,fits,[15,18],**args)
    assert trace[0]==second[0]
    assert trace[1]['forecast_paths']!=second[1]['forecast_paths']
    np.testing.assert_array_equal(plan[:16],other[:16])


def test_predictive_transfer_carries_prefix_and_rejects_future_credit_failure():
    from autorole.data.persistent_reporting import select_predictive_transfer
    histories=[LocalReceiptHistory(1,1) for _ in range(2)]
    for n,h in enumerate(histories):h.advance(0,[10.*n],[])
    actions=np.array([[1,1],[1,0],[1,0],[0,1],[0,1]],bool)
    graph=~np.eye(2,dtype=bool)
    paths=np.broadcast_to([[[0.],[10.]],[[0.],[10.]]],(3,2,2,1)).copy()
    def predict(rows):return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    plan,trace=select_predictive_transfer(histories,1,paths,actions,graph,predict,
        assignment_steps=1,credit_period=1,credit_refill=0,credit_capacity=3)
    assert trace['feasible']==[True,False,True]
    assert trace['selected']==0 and trace['mean_sample_losses'][1] is None
    np.testing.assert_array_equal(plan,actions)
    for n,h in enumerate(histories):np.testing.assert_array_equal(h.decision_view(1).own_value,[10.*n])


def test_block_forecast_matched_initial_samples_mean_and_nested_chunks(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_block_predictive import block_forecast
    from run_indoor_predictive_assignment import forecast
    from autorole.data.conditional_trajectory import fit_training_dynamics,ReceivedGaussianPrior
    rng=np.random.default_rng(11);fits=[fit_training_dynamics(rng.normal(size=(60,2))) for _ in range(2)]
    beliefs=[ReceivedGaussianPrior(**{k:f[k] for k in ('mean','covariance','transition','process_covariance','measurement_variance')}) for f in fits]
    residuals=[rng.normal(size=(57,2)) for _ in fits]
    paths,indices=block_forecast(beliefs,fits,residuals,0,8,4,51)
    shuffled,permuted=block_forecast(beliefs,fits,residuals,0,8,4,51,shuffle=True)
    longer,_=block_forecast(beliefs,fits,residuals,0,8,8,51)
    original=forecast(beliefs,fits,0,8,4,51)
    np.testing.assert_array_equal(paths[0],original[0])
    np.testing.assert_array_equal(paths[:,0],original[:,0])
    np.testing.assert_array_equal(paths[:,0],shuffled[:,0])
    np.testing.assert_array_equal(paths,longer[:5])
    for a,b in zip(indices,permuted):
        np.testing.assert_array_equal(np.sort(b['indices'],axis=1),a['indices'])
    assert np.any(paths[1:,1:]!=shuffled[1:,1:])


def test_residual_block_paths_preserve_order_and_match_permuted_control():
    from autorole.data.conditional_trajectory import residual_block_paths,residual_block_indices
    ordered_ix,shuffled_ix=residual_block_indices(492,51,16,77)
    np.testing.assert_array_equal(np.diff(ordered_ix,axis=1),1)
    np.testing.assert_array_equal(np.sort(shuffled_ix,axis=1),ordered_ix)
    assert ordered_ix.min()>=0 and ordered_ix.max()<492
    with pytest.raises(ValueError):residual_block_indices(20,51,4,1)
    # x'=x+e, same multiset of innovations, different intermediate path.
    args=(np.array([2.]),np.zeros((1,1)),np.eye(1),np.eye(1),
          np.zeros((1,1)),np.array([[1.],[3.],[-2.]]),np.array([[0,1,2]]),np.eye(1))
    ordered=residual_block_paths(*args)
    permuted=residual_block_paths(*args[:6],np.array([[2,0,1]]),args[7])
    np.testing.assert_array_equal(ordered.ravel(),[2,3,6,4])
    np.testing.assert_array_equal(permuted.ravel(),[2,0,1,4])
    with pytest.raises(ValueError):residual_block_paths(*args[:6],np.array([[0,3,1]]),args[7])
    with pytest.raises(ValueError):residual_block_paths(*args[:6],np.array([[0.,1.,2.]]),args[7])


def test_masked_analogs_are_train_bounded_and_ignore_unreported_values():
    from autorole.data.conditional_trajectory import masked_analog_paths
    train=np.arange(12*2,dtype=float).reshape(12,2,1)
    query=np.array([[[4.],[999.]],[[6.],[np.nan]]])
    mask=np.array([[1,0],[1,0]],bool)
    paths,meta=masked_analog_paths(train,query,mask,horizon=3,count=2)
    changed=query.copy();changed[:,1,0]=[-1e30,1e30]
    other,other_meta=masked_analog_paths(train,changed,mask,horizon=3,count=2)
    np.testing.assert_array_equal(paths,other)
    np.testing.assert_array_equal(meta['anchors'],other_meta['anchors'])
    np.testing.assert_array_equal(paths[0],train[4:7])
    assert meta['anchors'].max()+3<=len(train)
    assert meta['observed_node_steps']==2 and meta['observed_cells']==2
    assert meta['minimum_anchor_gap'] is not None and meta['nonoverlapping_interval_count']>=1
    assert np.isclose(meta['weights'].sum(),1) and 1<=meta['effective_sample_size']<=2


def test_masked_analogs_reject_current_future_or_unsupported_queries():
    from autorole.data.conditional_trajectory import masked_analog_paths
    train=np.zeros((8,2,1));query=np.ones((3,2,1));mask=np.ones((3,2),bool)
    with pytest.raises(ValueError,match='too few'):
        masked_analog_paths(train,query,mask,horizon=4,count=3)
    with pytest.raises(ValueError,match='finite'):
        masked_analog_paths(train,np.full_like(query,np.nan),mask,horizon=1,count=1)
    with pytest.raises(ValueError,match='nonempty'):
        masked_analog_paths(train,query,np.zeros_like(mask),horizon=1,count=1)
    with pytest.raises(ValueError):masked_analog_paths(train,query,mask,horizon=True,count=1)


def test_causal_analog_slice_excludes_current_and_future(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_conditional_analog_action import causal_analog_paths
    rng=np.random.default_rng(31);values=rng.normal(size=(24,3,2));actions=rng.random((24,3))<.5
    args=dict(cut=12,step=17,history=4,horizon=3,count=3)
    paths,meta=causal_analog_paths(values,actions,**args)
    changed=values.copy();changed[17:]+=1e9
    hidden=~actions[13:17]
    changed[13:17][hidden]+=1e8
    other,other_meta=causal_analog_paths(changed,actions,**args)
    np.testing.assert_array_equal(paths,other)
    np.testing.assert_array_equal(meta['anchors'],other_meta['anchors'])
    with pytest.raises(ValueError,match='separate'):
        causal_analog_paths(values,actions,cut=15,step=17,history=4,horizon=2,count=1)


def test_analog_weighted_scores_preserve_infeasible_nulls(monkeypatch):
    import json
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_conditional_analog_action import _optional,_rank,_score
    losses=[[np.array([3.,1.]),None,np.array([1.,1.])],
            [np.array([1.,1.]),None,np.array([4.,2.])]]
    scores,aggregate,selected=_score(losses,[True,False,True],[.75,.25])
    assert selected==2 and np.isnan(aggregate[1])
    assert _optional(scores)[0][1] is None and _optional(aggregate)[1] is None
    json.dumps(dict(scores=_optional(scores),aggregate=_optional(aggregate)),allow_nan=False)
    rank=_rank([3.,None,1.],[True,False,True],0)
    assert type(rank) is int and rank==2
    json.dumps(dict(rank=rank),allow_nan=False)
    with pytest.raises(ValueError,match='weights'):_score(losses,[True,False,True],[1.,-1.])


def test_level_ar_prior_preserves_offset_and_constant_coordinates():
    from autorole.data.conditional_trajectory import fit_level_dynamics, ReceivedGaussianPrior
    rng=np.random.default_rng(192);x=rng.normal(size=(60,2))+[3.,-4.]
    fit=fit_level_dynamics(x);shift=fit_level_dynamics(x+[7.,-2.])
    np.testing.assert_allclose(fit['coefficients'],shift['coefficients'],atol=1e-12)
    np.testing.assert_allclose(fit['process_covariance'],shift['process_covariance'],atol=1e-12)
    f=np.asarray(fit['transition']);mu=np.asarray(fit['mean'])
    np.testing.assert_allclose(f@mu,mu,atol=1e-12)
    prior=ReceivedGaussianPrior(**{k:fit[k] for k in ('mean','covariance','transition','process_covariance','measurement_variance')})
    prior.advance_receipts(0,[0],[5.])
    mean,cov=prior.decision_view(1)
    np.testing.assert_allclose(mean[-2:],1,atol=1e-12)
    np.testing.assert_allclose(cov[-2:],0,atol=1e-12)
    coeff=np.asarray(fit['coefficients']);center=x-x.mean(0)
    residual=center[2:]-coeff[0]*center[1:-1]-coeff[1]*center[:-2]
    np.testing.assert_allclose(np.asarray(fit['process_covariance'])[:2,:2],residual.T@residual/58)


def test_dynamics_pooling_residuals_target_cut_and_node_coefficients():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/data/audit_indoor_dynamics_pooling.py'
    spec=importlib.util.spec_from_file_location('pooling_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    values=np.array([[0,0],[1,2],[3,6],[6,12],[10,20]])
    np.testing.assert_array_equal(module.residuals(values,[[1,0],[0,1]]),[[1,4],[1,4]])
    np.testing.assert_array_equal(module.residuals(values,[0,0]),[[3,6],[4,8]])
    with pytest.raises(ValueError):module.residuals(values,[1])


def test_predictive_field_audit_excludes_mean_path_from_variance():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/data/audit_indoor_predictive_fields.py'
    spec=importlib.util.spec_from_file_location('field_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.field_statistics(np.array([10.,1.,3.]).reshape(3,1,1,1),np.ones((1,1,1)))
    assert result['mean_error'].item()==9
    assert result['squared_error'].item()==81
    assert result['sample_variance'].item()==2
    assert result['sample_mean_error'].item()==1
    with pytest.raises(ValueError):module.field_statistics(np.zeros((2,1,1,1)),np.zeros((1,1,1)))


def test_predictive_score_audit_uses_paired_gain_and_preserves_sign_reversal():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'scripts/data/audit_indoor_predictive_scores.py'
    spec=importlib.util.spec_from_file_location('score_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    # Common-mode sample variability cancels from the paired contrast.
    rows=module.contrasts([[10,9,12],[20,19,22]],[2,3,1])
    assert rows[1]['predicted_gain']==1 and rows[1]['actual_gain']==-1
    assert rows[1]['paired_sample_se']==0 and rows[1]['sign_disagrees']
    assert rows[2]['actual_rank']==1 and rows[2]['predicted_rank']==3
    with pytest.raises(ValueError):module.contrasts([[1,2]],[1,2])
    with pytest.raises(ValueError):module.contrasts([[1,2],[1,np.nan]],[1,2])


def test_batched_draw_candidates_match_scalar_and_preserve_histories():
    from autorole.data.local_action_utility import batched_schedule_losses, _schedule_losses
    rng=np.random.default_rng(41)
    values=rng.normal(size=(3,5,3,2));actions=rng.random((4,5,3))<.4
    graph=np.array([[0,1,0],[1,0,1],[0,1,0]],bool)
    histories=[LocalReceiptHistory(2,2) for _ in range(3)]
    for i,h in enumerate(histories):h.advance(0,[float(i),-float(i)],[])
    def predict(rows):
        return np.array([r.own_current_value if r.own_current_known else
            r.own_prior_value+.1*np.asarray(r.received_tokens)[:r.received_count,:2].sum(0) for r in rows])
    expected=np.array([[_schedule_losses(histories,1,v,a,graph,predict) for a in actions] for v in values])
    actual=batched_schedule_losses(histories,1,values,actions,graph,predict)
    np.testing.assert_array_equal(actual,expected)
    for i,h in enumerate(histories):np.testing.assert_array_equal(h.decision_view(1).own_value,[i,-i])
    changed=values.copy();changed[0]+=100
    other=batched_schedule_losses(histories,1,changed,actions,graph,predict)
    np.testing.assert_array_equal(other[1:],actual[1:])
    for bad in (values.astype(complex),np.full_like(values,np.nan)):
        with pytest.raises(ValueError):batched_schedule_losses(histories,1,bad,actions,graph,predict)
    with pytest.raises(ValueError):batched_schedule_losses(histories,1,values,actions[:,:4],graph,predict)
    with pytest.raises(ValueError):batched_schedule_losses(histories,0,values,actions,graph,predict)


def test_batched_actual_neural_decoder_matches_scalar():
    import torch
    from autorole.data.local_set_decoder import LocalSetDecoder,snapshot_batch
    from autorole.data.local_action_utility import batched_schedule_losses,_schedule_losses
    torch.manual_seed(8)
    model=LocalSetDecoder(2,4,mode='direct',prediction_mode='hold_residual').eval()
    rng=np.random.default_rng(5);values=rng.normal(size=(2,4,3,2));actions=rng.random((3,4,3))<.5
    graph=~np.eye(3,dtype=bool);histories=[LocalReceiptHistory(2,2) for _ in range(3)]
    for h in histories:h.advance(0,[0.,0.],[])
    def predict(rows):
        with torch.no_grad():return model(snapshot_batch(rows,2,2))[0].numpy()
    scalar=np.array([[_schedule_losses(histories,1,v,a,graph,predict) for a in actions] for v in values])
    batched=batched_schedule_losses(histories,1,values,actions,graph,predict)
    # GEMM batch shape can change float32 reduction order; no bitwise claim.
    np.testing.assert_allclose(batched,scalar,rtol=2e-6,atol=2e-6)


def test_persistent_batch_preserves_infeasible_candidates_and_scalar_values():
    from autorole.data.persistent_reporting import persistent_losses,persistent_draw_losses
    histories=[LocalReceiptHistory(1,1) for _ in range(2)]
    for h in histories:h.advance(0,[0.],[])
    a=np.array([[1,1],[1,0],[0,1],[1,0],[0,1]],bool)
    g=~np.eye(2,dtype=bool);v=np.random.default_rng(4).normal(size=(3,4,2,1))
    budget=dict(credit_period=1,credit_refill=0,credit_capacity=3)
    def predict(rows):return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    pairs,valid,losses=persistent_draw_losses(histories,1,v,a,g,predict,assignment_steps=4,**budget)
    assert valid==[True,False,False]
    for draw,actual in zip(v,losses):
        p,ok,expected=persistent_losses(histories,1,draw,a,g,predict,assignment_steps=4,**budget)
        assert pairs==p and valid==ok
        for x,y in zip(actual,expected):
            if x is None:assert y is None
            else:np.testing.assert_array_equal(x,y)


def test_nested_forecasts_preserve_original_draw_prefix(monkeypatch):
    from pathlib import Path
    from autorole.data.conditional_trajectory import ReceivedGaussianPrior,fit_training_dynamics
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_predictive_assignment import forecast,nested_forecast
    from run_indoor_predictive_convergence import main
    assert main([])==0
    fit=fit_training_dynamics(np.random.default_rng(2).normal(size=(20,2)))
    b=ReceivedGaussianPrior(**{k:fit[k] for k in ('mean','covariance','transition','process_covariance','measurement_variance')})
    original=forecast([b],[fit],0,3,4,5)
    eight=nested_forecast([b],[fit],0,3,8,5)
    sixteen=nested_forecast([b],[fit],0,3,16,5)
    np.testing.assert_array_equal(original,eight[:5])
    np.testing.assert_array_equal(eight,sixteen[:9])
    with pytest.raises(ValueError):nested_forecast([b],[fit],0,3,7,5)
