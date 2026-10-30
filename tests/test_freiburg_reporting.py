"""Frozen reporting policy causal cuts, quotas, state and paid-information tests."""
import struct
import numpy as np
import pytest
from autorole.models.int8_affine import export_affine
from autorole.models.freiburg_reporting import ARMS,COSTS,calibrate,replay_reporting,_quantile

def fixture(H=40):
    t=np.arange(H,dtype=float)
    values=np.column_stack((8+.012*t+np.sin(t/5),9+.011*t+np.cos(t/7),7+.009*t,6+.013*t))
    observed=np.ones(values.shape,dtype=bool)
    curve=dict(codes=[0]*24,float=[0.]*24)
    models={}
    for name,w in (("OWN5",[.2,-.1,.1,.1,.2]),("CURRENT_PEER",[.1,.1,.1,.1,.3])):
        models[name]=dict(weights=w,bias=.01,integer=export_affine(w,.01))
    return values,observed,np.array([1,0,1,2]),curve,models,dict(current=3,history=10)

def run(data):return replay_reporting(*data)

def test_exact_equal_node_cdf_and_support():
    # One node crosses 75% only at 10; equal-node CDF at 0 is exactly75%.
    assert _quantile([{0:128},{0:64,10:64}])==0
    with pytest.raises(ValueError,match="128"):_quantile([{0:127},{0:128}])
    v,o,route,curve,models,thresholds=fixture(220)
    q=calibrate(v,o,curve)
    assert q["counts_current"]==[219]*4 and q["counts_history"]==[216]*4

def test_reference_fraction_numerators_are_unbounded_Python_integers():
    from scripts.experiments.freiburg_reporting_reference import _quantile as reference_quantile
    rows=[[0]*(64+i)+[10]*(64+i%5) for i in range(41)]
    assert reference_quantile(rows)==10

def test_budget_reset_compiled_state_and_every_cost_tie():
    trace=run(fixture())
    for i in range(9):
        np.testing.assert_array_equal(trace["actions"][:,:,i].reshape(10,4,4).sum(axis=1),np.ones((10,4)))
    a,b=ARMS.index("EPOCH_PRIORITY"),ARMS.index("COMPILED_EPOCH")
    for key in ("actions","packets","received","presence","state","codes","head","predictions",
                "shadow","residual_predictions","accumulators","costs","feature_clips"):
        np.testing.assert_equal(trace[key][:,:,a],trace[key][:,:,b],err_msg=key)
    assert trace["state"].shape[-1]==70
    assert np.any(trace["state"][:,:,:,30:40])

def test_absence_invalid_frame_and_last_anchor():
    data=list(fixture());data[1][0:9,1]=False
    trace=run(data);static0=ARMS.index("STATIC0");allreport=ARMS.index("ALL_REPORT")
    assert not trace["presence"][1,:,static0].any()
    assert np.all(trace["received"][1,:,static0]==0)
    frame=bytes(trace["packets"][4,1,static0])
    assert struct.unpack("<HIbB",frame)==(1,4,0,0)
    assert np.isnan(trace["predictions"][:9,1,allreport]).all()
    assert (trace['head'][:9,1,allreport]==-1).all()
    assert (trace['head'][:5,0,allreport]==0).all()
    assert not trace["ready"][:5].any()
    np.testing.assert_equal(trace["predictions"][9:14,1,allreport],np.rint(data[0][9:14,1]*1000)/1000)

def test_no_report_frontier_and_fanout():
    trace=run(fixture())
    for name in ("LOCAL_MATCHED","LOCAL_ECONOMICAL"):
        a=ARMS.index(name)
        assert not trace["actions"][:,:,a].any()
        assert not trace["presence"][:,:,a].any()
        for field in ("listen_slots","publications","edge_deliveries","payload_bytes_published",
                      "payload_bytes_delivered","cache_writes"):
            assert trace["costs"][:,:,a,COSTS.index(field)].sum()==0
    local=ARMS.index("LOCAL_ECONOMICAL")
    assert not trace["state"][:,:,local,40:].any()
    assert trace["costs"][:,:,local,COSTS.index("qhistwrites")].sum()==0
    a=ARMS.index("ALL_REPORT")
    assert trace["costs"][:,:,a,COSTS.index("publications")].sum()==160
    assert trace["costs"][:,:,a,COSTS.index("edge_deliveries")].sum()==160

def test_future_inputs_do_not_change_prefix_and_FP_is_true_shadow():
    data=fixture();base=run(data)
    altered=list(data);altered[0]=data[0].copy();altered[1]=data[1].copy()
    altered[0][20:]+=20;altered[1][20:,1]=False
    other=run(altered)
    for key in ("actions","packets","received","state","codes","predictions","shadow","costs"):
        np.testing.assert_equal(base[key][:20],other[key][:20],err_msg=key)
    a=ARMS.index("LOCAL_ECONOMICAL");t=8;n=2
    w=np.asarray(data[4]["OWN5"]["weights"])
    raw=np.diff(data[0][t-5:t+1,n])
    expected=data[0][t,n]+raw@w+.01
    assert abs(base["shadow"][t,n,a]-expected)<1e-12

def test_paid_zero_keeps_paid_head_mode_and_changes_only_peer_feature():
    trace=run(fixture());a=ARMS.index("EPOCH_PRIORITY");b=ARMS.index("PAID_ZERO")
    for key in ("actions","packets","received","presence","head","state","costs"):
        np.testing.assert_equal(trace[key][:,:,a],trace[key][:,:,b],err_msg=key)
    selected=trace["head"][:,:,b]==2
    assert selected.any()
    assert (trace["codes"][:,:,b,4][selected]==0).all()

def test_zero_error_evaluator_has_no_improvement_opportunity():
    from autorole.models.freiburg_reporting_eval import evaluate_block,aggregate_blocks
    data=list(fixture(168));data[0][:]=10
    for name in data[4]:
        data[4][name]=dict(weights=[0.]*5,bias=0.,integer=export_affine([0.]*5,0.))
    trace=run(data);report=evaluate_block(data[0],data[1],data[2],trace)
    result=aggregate_blocks([report]*4)
    assert result['primary']['relative_RMSE_reduction'] is None
    assert result['primary']['RMSE_reduction_degC']==0
    assert result['gates']['quality'] is False
