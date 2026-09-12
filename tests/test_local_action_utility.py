import numpy as np
import pytest

from autorole.data.local_receipt_history import LocalReceiptHistory
from autorole.data.local_action_utility import immediate_action_effects


def setup():
    histories = [LocalReceiptHistory(1, 2) for _ in range(3)]
    for h in histories: h.advance(0, [0.])
    graph = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=bool)
    return histories, graph


def decoder(s):
    if s.own_current_known: return s.own_current_value
    if s.received_count: return s.received_tokens[:, :1].mean(0)
    return s.own_prior_value


def test_own_error_reduction_can_harm_team_and_branches_leave_history_unchanged():
    h, g = setup(); values = np.array([[10.], [-10.], [0.]])
    effect = immediate_action_effects(h, 1, values, np.zeros(3, bool), g, decoder)
    np.testing.assert_array_equal(effect[0, :, 0], [100., -300., 0.])
    assert effect[0].mean() < 0  # Clipping at zero would erase the harm label.
    for history in h:
        view = history.decision_view(1)
        assert view.own_age == 1 and view.peer_count == 0
        np.testing.assert_array_equal(view.own_value, [0.])


def test_node_permutation_equivariance_and_unchanged_other_actions():
    h, g = setup(); values = np.array([[3.], [2.], [1.]])
    actions = np.array([False, True, False]); p = np.array([2, 0, 1])
    original = immediate_action_effects(h, 1, values, actions, g, decoder)
    permuted = immediate_action_effects([h[i] for i in p], 1, values[p], actions[p], g[np.ix_(p,p)], decoder)
    np.testing.assert_array_equal(permuted, original[p][:, p])
    assert original[0, 1, 0] == 0  # Receiver already senses: current copy exact.
    assert original[0, 2, 0] == 0  # Outside one hop.


def test_shape_clock_and_nonfinite_guards():
    h, g = setup(); values = np.zeros((3, 1)); actions = np.zeros(3, bool)
    with pytest.raises(ValueError): immediate_action_effects(h, 0, values, actions, g, decoder)
    with pytest.raises(ValueError): immediate_action_effects(h, 1, values + np.nan, actions, g, decoder)
    with pytest.raises(ValueError): immediate_action_effects(h, 1, values, actions.astype(int), g, decoder)
    with pytest.raises(ValueError): immediate_action_effects(h, 1, values, actions, g, lambda _: [np.nan])


def test_batched_frozen_direct_decoder_matches_individual_rows():
    import torch
    from autorole.data.local_set_decoder import LocalSetDecoder, snapshot_batch
    h, g = setup(); values = np.array([[3.], [-2.], [1.]])
    torch.manual_seed(11)
    model = LocalSetDecoder(1, 4, mode='direct', prediction_mode='hold_residual').eval()
    def batch(snapshots):
        with torch.no_grad(): return model(snapshot_batch(snapshots, 1, 2))[0].numpy()
    args = (h, 1, values, np.array([False, True, False]), g)
    scalar = immediate_action_effects(*args, lambda s: batch([s])[0])
    batched = immediate_action_effects(*args, predict_batch=batch)
    np.testing.assert_allclose(scalar, batched, rtol=1e-6, atol=1e-6)


def runner(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_utility_diagnostic
    return run_indoor_local_utility_diagnostic


def test_collector_current_and_future_labels_do_not_enter_predecision_features(monkeypatch):
    import torch
    from autorole.data.local_set_decoder import LocalSetDecoder
    m=runner(monkeypatch);torch.manual_seed(1)
    models={'peer':LocalSetDecoder(1,4,mode='direct').eval()}
    _,g=setup(); values=np.arange(12,dtype=float).reshape(4,3,1)
    actions=np.ones((4,3),bool)
    first=m.collect(values,actions,g,models)
    changed=values.copy();changed[2:]+=100
    second=m.collect(changed,actions,g,models)
    np.testing.assert_array_equal(first[0][:2],second[0][:2])
    assert not np.array_equal(first[2]['peer'][1],second[2]['peer'][1])


def test_calibration_labels_do_not_change_any_fit(monkeypatch):
    m=runner(monkeypatch);rng=np.random.default_rng(4)
    x=rng.normal(size=(8,3,2));own=x[:,:,0]**2
    effects=rng.normal(size=(8,3,3,1))
    first=m.score(x,own,effects,5,.001)
    changed=effects.copy();changed[4:]+=100
    second=m.score(x,own,changed,5,.001)
    for key in ('model','ownrisk_model','ownrisk_mapping'):
        assert first[key]==second[key]
    assert first['fit_rows']==12 and first['calibration_rows']==12


def test_utility_cost_refusal_prevents_native_access(monkeypatch,tmp_path):
    import json
    import autorole.data.indoor_spatial_patterns_loader as loader
    m=runner(monkeypatch)
    monkeypatch.setattr(loader,'load_development_campaign',lambda *_:pytest.fail('native opened'))
    assert m.main([])==0
    cfg,*_=m.load_config()
    assert m.projected_seconds(2,cfg)==pytest.approx(1.25*2*858/104)
    monkeypatch.setattr(m,'matrix',lambda *_:({},{ }))
    monkeypatch.setattr(m,'projected_seconds',lambda *_:601.)
    monkeypatch.setattr(m,'_inside_output',lambda p:tmp_path/p.name)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):monkeypatch.setenv(key,'1')
    assert m.main(['--allow-source-check'])==0
    result=json.loads((tmp_path/'indoor_local_utility_diagnostic_v1.json').read_text())['result']
    assert result['status']=='SOURCEFREE_COST_EXCEEDED' and not result['rows']


def test_rank_control_shared_fit_pools_all_contexts_without_calibration_labels(monkeypatch):
    runner(monkeypatch)
    import run_indoor_local_rank_control as m
    cfg,*_=m.load_config();rng=np.random.default_rng(2);arrays={};rows={}
    for i in range(4):
        arrays[f'x{i}']=rng.normal(size=(858,13,11))
        models={}
        for j in range(2):
            key=f'y{i}_{j}';arrays[key]=rng.normal(size=(858,13,13,2))
            models[str(j)]={'effects':{'array_key':key}}
        rows[str(i)]={'features':{'array_key':f'x{i}'},'models':models}
    parent={'result':{'rows':rows}}
    first,threshold,summary=m.fit_shared(parent,arrays,cfg)
    assert summary['fit_rows']==33800 and summary['calibration_rows']==10816
    for key in arrays:
        if key.startswith('y'): arrays[key][650:]+=100
    second,threshold2,_=m.fit_shared(parent,arrays,cfg)
    assert first.to_dict()==second.to_dict() and threshold==threshold2


def test_rank_control_sourcefree_costs_and_no_native_readiness(monkeypatch):
    import torch
    from autorole.data.local_risk import fit_signed_utility
    from autorole.data.local_set_decoder import LocalSetDecoder
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    runner(monkeypatch)
    import run_indoor_local_rank_control as m
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader,'load_development_campaign',lambda *_:pytest.fail('native opened'))
    assert m.main([])==0
    cfg,tc,pc,_,_=m.load_config()
    model=fit_signed_utility(np.zeros((2,77)),np.zeros(2),alpha=.001)
    torch.manual_seed(1)
    decoder=LocalSetDecoder(2,4,mode='direct',prediction_mode='hold_residual').eval()
    models={'direct_peer_seed1':decoder,'direct_nopeer_seed1':decoder}
    mesh,_=geometry_connected_radius(np.eye(13))
    values=np.random.default_rng(3).normal(size=(27,13,2))
    result=m.evaluate(values,mesh,models,model,0.,pc['roster_seeds'][0],pc,tc)
    a=result['arms']['quota_utility']
    np.testing.assert_array_equal(a['sensing_actions'][1:].sum(0),6)
    assert a['costs']['sense_count']==91 and a['score_calls']>0
    assert set(result['comparisons'])=={'static_pair','periodic_staggered'}
    assert m.projected_seconds(2,cfg)==pytest.approx(1.25*2*858/104)


def test_reserved_runner_restores_controller_and_matches_early_alias(monkeypatch):
    import json
    import torch
    from autorole.data.local_set_decoder import LocalSetDecoder
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    runner(monkeypatch)
    import run_indoor_local_reserved_control as m
    cfg,tc,pc,_,_=m.load_config()
    model,threshold,fit=m.restore_controller(None,None,cfg)
    old=json.loads((m.ROOT/cfg['controller_result']).read_text())['result']['fit']
    assert model.to_dict()==old['model'] and threshold==old['threshold']
    assert fit['controller_training_executed'] is False
    torch.manual_seed(7);decoder=LocalSetDecoder(2,4,mode='direct').eval()
    mesh,_=geometry_connected_radius(np.eye(13))
    panel=m.evaluate(np.random.default_rng(1).normal(size=(27,13,2)),mesh,
                     {'peer':decoder},model,threshold,pc['roster_seeds'][0],pc,tc)
    assert panel['early_alias_exact']
    assert set(panel['arms'])==set(cfg['arms'])
    for n in ('reserved_learned','reserved_late'):
        assert panel['arms'][n]['max_sensing_gap']<=7
    assert panel['arms']['reserved_late']['forced_count']==78


def test_reserved_runner_cost_refusal_stops_before_native(monkeypatch,tmp_path):
    import json
    import autorole.data.indoor_spatial_patterns_loader as loader
    runner(monkeypatch)
    import run_indoor_local_reserved_control as m
    import run_indoor_local_rank_control as shared
    monkeypatch.setattr(loader,'load_development_campaign',lambda *_:pytest.fail('native opened'))
    assert m.main([])==0
    monkeypatch.setattr(shared,'projected_seconds',lambda *_:601.)
    monkeypatch.setattr(shared,'_inside_output',lambda p:tmp_path/p.name)
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):monkeypatch.setenv(key,'1')
    assert m.main(['--allow-source-check'])==0
    r=json.loads((tmp_path/'indoor_local_reserved_control_v1.json').read_text())['result']
    assert r['status']=='SOURCEFREE_COST_EXCEEDED' and not r['rosters']
