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
