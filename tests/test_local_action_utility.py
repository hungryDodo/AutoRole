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


def test_report_schedule_credit_replay_matches_control_exhaustively():
    from itertools import product
    from autorole.data.local_action_utility import report_schedule_feasible
    from autorole.data.local_control_loop import LocalAction, run_local_control
    class Mesh:
        node_count = 2
        def nodes_within_hops(self, node, hops): return []
    for bits in product((False, True), repeat=8):
        actions = np.array(bits).reshape(4, 2)
        policies = [lambda view, sense, report, node=node:
                    LocalAction(bool(actions[view.step, node]), bool(actions[view.step, node]), True)
                    for node in range(2)]
        budgets = dict(credit_period=3, credit_refill=1, credit_capacity=4)
        try:
            run_local_control(np.zeros((4, 2, 1)), policies, Mesh(), **budgets)
            actual = True
        except ValueError as error:
            assert 'exceeds credit' in str(error)
            actual = False
        assert report_schedule_feasible(actions, **budgets) == actual


def test_exchange_horizon_retains_infeasible_and_rejects_invalid_baseline():
    from autorole.data.local_action_utility import reporter_exchange_losses
    histories = [LocalReceiptHistory(1, 1) for _ in range(2)]
    histories[0].advance(0)
    histories[1].advance(0, [0.])
    kwargs = dict(preceding_actions=np.array([[0, 1]], bool),
                  credit_period=2, credit_refill=1, credit_capacity=2)
    values = np.array([[1., 10.], [1., 10.]])[:, :, None]
    actions = np.array([[1, 0], [0, 1]], bool)
    calls = []
    def batch(rows):
        calls.append(1)
        return np.array([decoder(s) for s in rows])
    masks, feasible, loss = reporter_exchange_losses(histories, 1, values, actions,
                          np.zeros((2, 2), bool), batch, **kwargs)
    np.testing.assert_array_equal(feasible, [True, False])
    np.testing.assert_array_equal(loss[0, :, :, 0], [[0, 100], [0, 0]])
    assert np.isnan(loss[1]).all() and len(calls) == 2
    assert not histories[0].decision_view(1).own_known
    with pytest.raises(ValueError, match='baseline'):
        reporter_exchange_losses(histories, 1, values, actions[:, ::-1],
                                 np.zeros((2, 2), bool), batch, **kwargs)
    assert len(calls) == 2  # reject before decoding
    kwargs['credit_capacity'] = 12
    actions[1] = False
    _, feasible, loss = reporter_exchange_losses(histories, 1, values, actions,
                                np.zeros((2, 2), bool), batch, **kwargs)
    assert feasible.all()
    np.testing.assert_array_equal(loss[:, :, :, 0], [[[0, 100], [0, 100]], [[1, 0], [1, 0]]])
    changed = values.copy(); changed[1] += 20
    _, _, later = reporter_exchange_losses(histories, 1, changed, actions,
                                np.zeros((2, 2), bool), batch, **kwargs)
    np.testing.assert_array_equal(later[:, 0], loss[:, 0])
    # Both candidates can pay now, but the swap steals the next report's credit.
    histories = [LocalReceiptHistory(1, 1) for _ in range(2)]
    for history in histories: history.advance(0)
    kwargs.update(preceding_actions=np.zeros((1, 2), bool), credit_capacity=2)
    actions[1] = [False, True]
    _, feasible, loss = reporter_exchange_losses(histories, 1, values, actions,
                                np.zeros((2, 2), bool), batch, **kwargs)
    np.testing.assert_array_equal(feasible, [True, False])
    assert np.isnan(loss[1]).all()


def test_reporter_exchange_matches_actual_directed_delivery_costs():
    from autorole.data.local_action_utility import matched_reporter_exchanges
    from autorole.data.local_control_loop import LocalAction, run_local_control
    # Incoming row sums differ from sender fanout; 0 and 2 have equal fanout.
    graph = np.array([[0, 1, 1, 0], [1, 0, 0, 0],
                      [0, 1, 0, 0], [0, 0, 0, 0]], dtype=bool)
    baseline = np.array([1, 0, 0, 0], bool)
    candidates = matched_reporter_exchanges(baseline, graph)
    np.testing.assert_array_equal(candidates, [[1, 0, 0, 0], [0, 0, 1, 0]])

    class Mesh:
        node_count = 4
        def nodes_within_hops(self, node, hops):
            assert hops == 1
            return np.flatnonzero(graph[node])

    def costs(mask):
        policies = [lambda view, sense, report, chosen=bool(x):
                    LocalAction(chosen, chosen, True) for x in mask]
        return run_local_control(np.ones((1, 4, 2)), policies, Mesh()).costs

    assert costs(candidates[0]) == costs(candidates[1])
    assert costs(candidates[0]).rx_bytes == 17
    # Same K is not sufficient: node 1 sends to two receivers.
    assert costs(np.array([0, 1, 0, 0], bool)).rx_bytes == 34
    np.testing.assert_array_equal(baseline, [1, 0, 0, 0])
    candidates[0, 0] = False
    assert baseline[0]  # no writable alias to caller's baseline


def test_reporter_exchange_complete_unique_and_permutation_equivariant():
    from autorole.data.local_action_utility import matched_reporter_exchanges
    graph = ~np.eye(4, dtype=bool)
    baseline = np.array([1, 0, 1, 0], bool)
    candidates = matched_reporter_exchanges(baseline, graph)
    assert len(candidates) == 5
    assert len({tuple(x) for x in candidates}) == 5
    assert np.all(candidates.sum(1) == 2)
    np.testing.assert_array_equal(np.count_nonzero(candidates[1:] != baseline, axis=1), 2)
    permutation = np.array([3, 1, 0, 2])
    remapped = matched_reporter_exchanges(baseline[permutation], graph[np.ix_(permutation, permutation)])
    assert {tuple(x) for x in remapped} == {tuple(x[permutation]) for x in candidates}
    for mask in (np.zeros(4, bool), np.ones(4, bool)):
        np.testing.assert_array_equal(matched_reporter_exchanges(mask, graph), mask[None])


@pytest.mark.parametrize('mask,graph', [
    ([1, 0], np.zeros((2, 2), bool)),
    (np.zeros(2, bool), np.zeros((2, 2), int)),
    (np.zeros(2, bool), np.eye(2, dtype=bool)),
    (np.zeros(2, bool), np.zeros((3, 3), bool)),
    (np.zeros(0, bool), np.zeros((0, 0), bool)),
])
def test_reporter_exchange_rejects_invalid_inputs(mask, graph):
    from autorole.data.local_action_utility import matched_reporter_exchanges
    with pytest.raises(ValueError):
        matched_reporter_exchanges(mask, graph)


def test_window_timing_cumulative_reversal_and_branch_restoration():
    from autorole.data.local_action_utility import window_timing_losses
    h = [LocalReceiptHistory(1, 0)]
    h[0].advance(0, [0.])
    values = np.array([1., 10., 10., 10.]).reshape(4, 1, 1)
    actions = np.array([[1], [0], [0], [0]], dtype=bool)
    def batch(rows): return np.array([decoder(s) for s in rows])
    losses = window_timing_losses(h, 1, values, actions, np.zeros((1, 1), bool),
                                 0, 3, batch)
    # Earliest wins the first step; waiting one step wins cumulative loss.
    np.testing.assert_array_equal(losses[:, :, 0, 0],
                                  [[0, 81, 81, 81], [1, 0, 0, 0], [1, 100, 0, 0]])
    assert losses[:, 0].sum((1, 2)).argmin() == 0
    assert losses.sum((1, 2, 3)).argmin() == 1
    assert h[0].decision_view(1).own_age == 1
    np.testing.assert_array_equal(h[0].decision_view(1).own_value, [0.])
    changed = values.copy(); changed[3] = -100
    other = window_timing_losses(h, 1, changed, actions, np.zeros((1, 1), bool),
                                0, 3, batch)
    np.testing.assert_array_equal(losses[:, :3], other[:, :3])


def test_window_timing_fixes_other_actions_and_outside_window():
    from autorole.data.local_action_utility import window_timing_losses
    h, g = setup()
    values = np.arange(12.).reshape(4, 3, 1)
    actions = np.array([[1, 0, 1], [0, 1, 0], [0, 0, 1], [1, 1, 0]], bool)
    seen = []
    def batch(rows):
        seen.append([s.own_current_known for s in rows])
        return np.array([decoder(s) for s in rows])
    window_timing_losses(h, 1, values, actions, g, 0, 3, batch)
    for offset, branch in enumerate(np.array(seen).reshape(3, 4, 3)):
        np.testing.assert_array_equal(branch[:, 1:], actions[:, 1:])
        np.testing.assert_array_equal(branch[3:], actions[3:])
        assert branch[:3, 0].sum() == 1 and branch[offset, 0]
    with pytest.raises(ValueError):
        window_timing_losses(h, 1, values, np.zeros_like(actions), g, 0, 3, batch)
    with pytest.raises(ValueError):
        window_timing_losses(h, 1, values, actions, g, 0, 5, batch)


def test_window_baseline_matches_independent_replay_and_node_permutation():
    from copy import deepcopy
    from autorole.data.local_action_utility import window_timing_losses
    h, g = setup()
    values = np.arange(15.).reshape(5, 3, 1)
    actions = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1],
                        [1, 1, 0], [0, 0, 1]], bool)
    def batch(rows): return np.array([decoder(s) for s in rows])
    losses = window_timing_losses(h, 1, values, actions, g, 0, 3, batch)
    replay = deepcopy(h)
    expected = []
    for t in range(5):
        predictions = []
        for receiver in range(3):
            receipts = [(s, values[t, s]) for s in range(3)
                        if g[receiver, s] and actions[t, s]]
            snap = replay[receiver].advance(t + 1,
                values[t, receiver] if actions[t, receiver] else None, receipts)
            predictions.append(decoder(snap))
        expected.append((np.array(predictions) - values[t]) ** 2)
    np.testing.assert_array_equal(losses[1], expected)
    p = np.array([2, 0, 1])
    permuted = window_timing_losses([h[i] for i in p], 1, values[:, p],
        actions[:, p], g[np.ix_(p, p)], 1, 3, batch)
    np.testing.assert_array_equal(permuted, losses[:, :, p])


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


def test_window_runner_sampling_and_readiness(monkeypatch, capsys):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_window_opportunity as m
    cfg, tc, pc, _, _ = m.load_config()
    actions = m.schedules(105, pc['roster_seeds'][0], pc, tc)['periodic_staggered']
    values = np.random.default_rng(8).normal(size=(105, 13, 1))
    graph = np.zeros((13, 13), bool)
    result = m.collect(values, actions, graph,
                       lambda rows: np.array([decoder(s) for s in rows]), cfg)
    assert result['count'] == 156
    assert sum(r['width'] < 3 for r in result['windows']) > 0
    assert all(27 <= r['step'] <= 78 for r in result['windows'])
    assert all(r['absolute_gain'] >= 0 for r in result['windows'])
    assert m.main([]) == 0
    assert '"opens_source": false' in capsys.readouterr().out


def test_window_panel_converts_native_mesh_to_onehop_boolean_graph(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_window_opportunity as m
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    cfg, tc, pc, _, _ = m.load_config()
    mesh, _ = geometry_connected_radius(np.eye(13))
    def fake_collect(values, actions, graph, predict, cfg):
        np.testing.assert_array_equal(graph, ~np.eye(13, dtype=bool))
        return {'count':156}
    monkeypatch.setattr(m, 'collect', fake_collect)
    models = {'direct_peer_seed1':object(), 'direct_peer_seed2':object()}
    assert len(m.panel(np.zeros((105,13,2)), mesh, models, cfg, tc, pc)) == 4


def test_window_features_ignore_current_future_labels_and_old_output_is_unchanged(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_window_opportunity as m
    cfg, tc, pc, _, _ = m.load_config()
    actions=m.schedules(105,pc['roster_seeds'][0],pc,tc)['periodic_staggered']
    values=np.random.default_rng(12).normal(size=(105,13,2))
    graph=np.zeros((13,13),bool)
    def own(rows): return np.array([s.own_current_value if s.own_current_known
                                    else s.own_prior_value for s in rows])
    original=m.collect(values,actions,graph,own,cfg)
    featured=m.collect(values,actions,graph,own,cfg,include_features=True)
    stripped={**featured,'windows':[{k:v for k,v in r.items() if k!='features'}
                                  for r in featured['windows']]}
    assert original==stripped
    changed=values.copy();changed[40:]+=100
    other=m.collect(changed,actions,graph,own,cfg,include_features=True)
    for a,b in zip(featured['windows'],other['windows']):
        if a['step']<=40: assert a['features']==b['features']
    assert any(a['cumulative_mse']!=b['cumulative_mse'] for a,b in
               zip(featured['windows'],other['windows']) if a['step']<=40)


def test_window_policy_temporal_embargo_and_calibration_label_invariance():
    from copy import deepcopy
    from autorole.data.local_window_utility import (
        temporal_partition,fit_window_policy,choose_offset,evaluate_window_policy)
    rng=np.random.default_rng(2)
    rows=[dict(step=t,actor=0,width=2+t%2,features=rng.normal(size=11).tolist(),
               cumulative_mse=(1+rng.random(2+t%2)).tolist()) for t in range(1,61)]
    train,cal,excluded=temporal_partition(rows,cut=40,horizon=8)
    assert max(r['step']+7 for r in train)==39
    assert [r['step'] for r in excluded]==list(range(33,40))
    assert min(r['step'] for r in cal)==40
    models,constants=fit_window_policy(train,alpha=.001)
    altered=deepcopy(rows)
    for r in altered:
        if r['step']>=40:r['cumulative_mse']=[999.]*r['width']
    train2,cal2,_=temporal_partition(altered,cut=40,horizon=8)
    models2,constants2=fit_window_policy(train2,alpha=.001)
    assert constants==constants2
    assert {k:v.to_dict() for k,v in models.items()}=={k:v.to_dict() for k,v in models2.items()}
    assert [choose_offset(r,models) for r in cal]==[choose_offset(r,models2) for r in cal2]
    decisions=evaluate_window_policy(cal,models,constants)['decisions']
    assert len(decisions)==21
    assert choose_offset({'features':cal[0]['features'],'width':1},models)==0


def test_window_prediction_pooled_fit_ignores_calibration_and_rejects_misalignment(monkeypatch):
    from copy import deepcopy
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_window_prediction as m
    rng=np.random.default_rng(4)
    rows=[dict(step=t,actor=0,width=2+t%2,features=rng.normal(size=11).tolist(),
        cumulative_mse=(1+rng.random(2+t%2)).tolist()) for t in range(1,61)]
    panels={seed:{model:{'windows':deepcopy(rows)} for model in ('peer1','peer2')}
            for seed in ('seed1','seed2')}
    cfg=dict(fit_cut=40,horizon=8,ridge_alpha=.001)
    result=m.score(panels,cfg)
    assert result['pooled_fit_rows']==64  # Two roster copies, not four decoder copies.
    changed=deepcopy(panels)
    for models in changed.values():
        for model in models.values():
            for r in model['windows']:
                if r['step']>=40:r['cumulative_mse']=[10.]*r['width']
    other=m.score(changed,cfg)
    assert result['models']==other['models'] and result['constants']==other['constants']
    for key in result['calibration']:
        assert [r['selected_offset'] for r in result['calibration'][key]['decisions']]==[
            r['selected_offset'] for r in other['calibration'][key]['decisions']]
    changed['seed1']['peer2']['windows'][0]['actor']=1
    with pytest.raises(ValueError,match='order differ'):m.score(changed,cfg)
    assert m.main([])==0


def test_window_prediction_cost_refusal_does_not_open_native_source(monkeypatch, tmp_path):
    from pathlib import Path
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_window_prediction as m
    import run_indoor_local_window_opportunity as base
    import autorole.data.indoor_spatial_patterns_loader as loader
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):monkeypatch.setenv(key,'1')
    def forbidden(*args,**kwargs):raise AssertionError('native source opened after cost refusal')
    monkeypatch.setattr(loader,'load_development_campaign',forbidden)
    monkeypatch.setattr(base,'restore_models',lambda parent:{})
    monkeypatch.setattr(base,'_inside_output',lambda path:tmp_path/'cost_refusal.json')
    ticks=iter([0.,0.,1000.,1001.])
    monkeypatch.setattr(base,'time',SimpleNamespace(perf_counter=lambda:next(ticks)))
    saved=[]
    monkeypatch.setattr(base,'_exclusive_json',lambda path,data:saved.append(data))
    def probe(values,mesh,models,cfg,tc,pc):
        assert cfg['cycles']==[1,2] and cfg['fit_cut']==60
        return {}
    assert base.main(['--allow-source-check'],design_loader=m.load_config,
                     evaluator=probe,finalize=lambda panel,cfg:panel)==0
    assert saved[0]['result']['status']=='SOURCEFREE_COST_EXCEEDED'
    assert saved[0]['result']['projected_seconds']==23250.


def test_prediction_probe_partition_has_all_training_widths(monkeypatch):
    from pathlib import Path
    from autorole.data.local_window_utility import temporal_partition
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/data'))
    import run_indoor_local_window_prediction as m
    cfg,tc,pc,_,_=m.load_config()
    for seed in pc['roster_seeds']:
        a=m.schedules(105,seed,pc,tc)['periodic_staggered']
        rows=[dict(step=t,width=min(3,26-(t-1)%26)) for t in range(27,79)
              for node in np.flatnonzero(a[t])]
        old,_,_=temporal_partition(rows,cut=53,horizon=8)
        assert 2 not in {r['width'] for r in old}  # Observed sourcefree failure.
        fit,cal,_=temporal_partition(rows,cut=60,horizon=8)
        assert {r['width'] for r in fit}=={1,2,3} and cal


def test_window_receipt_recovery_matches_summary_and_ignores_unobserved_values():
    from autorole.data.local_window_utility import recover_window_receipts
    values=np.arange(30.,dtype=float).reshape(5,3,2)
    actions=np.array([[1,1,1],[1,0,0],[0,1,0],[0,0,1],[1,0,0]],bool)
    graph=np.array([[0,1,0],[1,0,1],[0,1,0]],bool)
    requests=[dict(step=2,actor=0),dict(step=4,actor=1)]
    recovered=recover_window_receipts(values,actions,graph,requests)
    assert len(recovered)==2 and recovered[0]['peer_tokens']==[]  # Paid own-only bootstrap.
    assert recovered[1]['peer_tokens']==[[6.,7.,3.],[22.,23.,1.]]
    legacy=recover_window_receipts(values,actions,graph,requests,bootstrap_receipts=True)
    assert legacy[0]['peer_tokens']==[[2.,3.,2.]]
    changed=values.copy();changed[~actions]+=10000
    assert recovered==recover_window_receipts(changed,actions,graph,requests)
    changed=values.copy();changed[2:]+=10000
    assert recovered[0]==recover_window_receipts(changed,actions,graph,requests)[0]
    assert recovered==recover_window_receipts(values,actions,graph,recovered)
    bad=[{**recovered[0],'features':[999.]*11}]
    with pytest.raises(ValueError,match='summary mismatch'):
        recover_window_receipts(values,actions,graph,bad)
    with pytest.raises(ValueError,match='duplicate'):
        recover_window_receipts(values,actions,graph,requests+requests)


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


def test_reporter_exchange_runner_sourcefree_replay_and_readiness(monkeypatch):
    import json
    import torch
    from autorole.data.local_set_decoder import LocalSetDecoder
    from autorole.data.indoor_spatial_finitehop import geometry_connected_radius
    runner(monkeypatch)
    import run_indoor_reporter_exchange as m
    import autorole.data.indoor_spatial_patterns_loader as loader
    monkeypatch.setattr(loader, 'load_development_campaign', lambda *_: pytest.fail('native opened'))
    assert m.main([]) == 0
    cfg, tc, pc, _, _ = m.load_config()
    torch.manual_seed(8)
    model = LocalSetDecoder(2, 4, mode='direct', prediction_mode='hold_residual').eval()
    mesh, _ = geometry_connected_radius(np.eye(13))
    values = np.random.default_rng(8).normal(size=(105, 13, 2))
    actions = m.schedules(105, pc['roster_seeds'][0], pc, tc)['static_pair']
    result = m.collect(values, actions, mesh, model, cfg, tc)
    assert result['count'] == 4 and result['relative_gain_percent'] >= 0
    assert result['feasible_count'] <= result['candidate_count']
    for row in result['samples']:
        assert row['baseline_exact_control_replay'] and row['feasible'][0]
        assert row['switching_delta'][0] == 0
        assert row['feasible'][row['best_candidate']]
    json.dumps(result, allow_nan=False)
