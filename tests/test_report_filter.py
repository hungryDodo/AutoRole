import numpy as np
import pytest

from autorole.models.report_filter import fit_report_model, replay_report_decoder


def _model():
    return {"T":np.array([[.8,.15,.05],[.1,.7,.2],[.25,.25,.5]]),"C":np.array([[.8,.1,.1],[.1,.8,.1],[.2,.2,.6]]),"prior":np.array([.4,.4,.2])}


def test_smoothed_counts_and_no_zero_rows():
    model=fit_report_model(np.zeros(180,int),np.zeros((180,3),int))
    assert model["transition_counts"].sum()==188 and model["emission_counts"].sum()==549
    assert np.all(model["T"]>0) and np.all(model["C"]>0)


def test_lag_one_updates_previous_then_predicts_not_current_likelihood():
    reports=np.array([[2,0,0],[0,0,0]]); mask=np.array([[True,True,False],[True,False,True]])
    result=replay_report_decoder(reports,mask,[1,1,1],_model(),"filter")
    old=_model()["prior"]*_model()["C"][:,2]; old/=old.sum(); expected=old@_model()["T"]
    assert np.allclose(result["per_node_beliefs"][1,0],expected)
    assert not np.allclose(expected,_model()["prior"]@_model()["T"]*_model()["C"][:,2])


def test_latest_duplicate_cache_not_reassimilated_and_correlated_nodes_pool():
    reports=np.array([[1,1,0],[1,1,0]]); mask=np.array([[True,True,False],[True,False,True]])
    result=replay_report_decoder(reports,mask,[0,0,1],_model(),"latest")
    one=_model()["prior"]*_model()["C"][:,1]; one/=one.sum()
    assert np.allclose(result["probabilities"][0],one)
    assert result["costs"]["pending"]==1


def test_identity_filter_single_update_parity_then_new_packet_accumulates():
    model={"T":np.eye(3),"C":np.eye(3)*.8+.2/3,"prior":np.array([1/3]*3)}
    reports=np.array([[0,1,2],[0,1,2]]); mask=np.array([[True,True,False],[True,False,True]])
    filtered=replay_report_decoder(reports,mask,[0,0,1],model,"filter")
    latest=replay_report_decoder(reports,mask,[0,0,1],model,"latest")
    assert np.allclose(filtered["probabilities"][0],latest["probabilities"][0])
    repeated=model["prior"]*model["C"][:,0]**2; repeated/=repeated.sum()
    assert np.allclose(filtered["per_node_beliefs"][1,0],repeated)
    assert not np.allclose(filtered["probabilities"][1],latest["probabilities"][1])
    with pytest.raises(ValueError): replay_report_decoder(reports,mask.astype(int),[0,0,1],model)


def test_held_cache_is_not_reassimilated_and_inputs_are_unchanged():
    reports=np.array([[1,2,0],[1,2,0],[1,2,0]]); mask=np.array([[True,True,False],[False,True,True],[False,True,True]])
    model=_model(); reports_before,mask_before=reports.copy(),mask.copy()
    result=replay_report_decoder(reports,mask,[0,0,0],model,"filter")
    assert result["assimilations"][:,0].tolist()==[True,False,False]
    assert np.allclose(result["per_node_beliefs"][2,0],result["per_node_beliefs"][1,0]@model["T"],atol=1e-12,rtol=0)
    assert np.array_equal(reports,reports_before) and np.array_equal(mask,mask_before)
