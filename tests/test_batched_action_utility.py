import numpy as np
import pytest
from autorole.data.local_receipt_history import LocalReceiptHistory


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
