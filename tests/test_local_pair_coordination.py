import numpy as np
import pytest

from autorole.data.local_pair_coordination import coordinate_pairs
from autorole.data.local_receipt_history import LocalReceiptHistory


def inputs(values=(1., 2.)):
    histories = [LocalReceiptHistory(1, len(values)-1) for _ in values]
    for h, v in zip(histories, values): h.advance(0, [v])
    return [h.decision_view(1) for h in histories]


def test_paid_exchange_and_retain_control_match_wire_costs():
    views = inputs(); mask = np.array([1, 0], bool); graph = ~np.eye(2, dtype=bool)
    args = (views, mask, graph, [(0, 1)], np.ones(2, bool), lambda v: v.own_value[0])
    adaptive = coordinate_pairs(*args); static = coordinate_pairs(*args, mode='retain')
    np.testing.assert_array_equal(adaptive.selected, [0, 1])
    np.testing.assert_array_equal(static.selected, mask)
    assert adaptive.frames == static.frames and adaptive.costs == static.costs
    assert adaptive.costs == dict(coordination_frames=2, tx_bytes=28, rx_bytes=28,
                                 listening_node_slots=2, control_slots=2, score_evaluations=2)
    assert all(len(frame[2]) == 5 for frame in adaptive.frames)
    assert views[0].own_value[0] == 1 and mask[0]


def test_wire_quantization_tie_and_recipient_credit_retain_donor():
    mask = np.array([1,0], bool); graph = ~np.eye(2, dtype=bool)
    def score(v): return v.own_value[0]
    # Difference exists in float64, not in the transmitted float32 payload.
    r = coordinate_pairs(inputs((1.,1.+1e-8)), mask, graph, [(0,1)], np.ones(2,bool), score)
    np.testing.assert_array_equal(r.selected, mask)
    r = coordinate_pairs(inputs(), mask, graph, [(0,1)], np.array([1,0],bool), score)
    np.testing.assert_array_equal(r.selected, mask)
    assert r.costs['coordination_frames'] == 2


def test_conflict_and_nonlocal_pairs_rejected_before_scoring():
    views = inputs((1.,2.,3.,4.)); mask = np.array([1,0,1,0], bool)
    graph = ~np.eye(4, dtype=bool)
    def forbidden(_): pytest.fail('invalid scope called score')
    for pairs in ([(0,1),(2,1)], [(0,0)], [(4,1)], [(1,0)]):
        with pytest.raises(ValueError): coordinate_pairs(views,mask,graph,pairs,np.ones(4,bool),forbidden)
    graph[0,1] = False
    with pytest.raises(ValueError): coordinate_pairs(views,mask,graph,[(0,1)],np.ones(4,bool),forbidden)


def test_disjoint_pairs_and_callback_mutation_do_not_share_state():
    views = inputs((1.,2.,3.,4.)); mask = np.array([1,0,1,0], bool)
    def score(v):
        result = v.own_value[0]; v.own_value[0] = 99
        return result
    r = coordinate_pairs(views,mask,~np.eye(4,dtype=bool),[(0,1),(2,3)],np.ones(4,bool),score)
    np.testing.assert_array_equal(r.selected, [0,1,0,1])
    assert [v.own_value[0] for v in views] == [1.,2.,3.,4.]
    assert r.costs['tx_bytes'] == 56
    for value in (float('nan'), float('inf'), 1e100):
        with pytest.raises(ValueError):
            coordinate_pairs(views,mask,~np.eye(4,dtype=bool),[(0,1)],np.ones(4,bool),lambda _:value)


def test_node_permutation_changes_only_bookkeeping_and_rejects_mixed_cuts():
    views = inputs((1.,2.,4.,3.)); mask = np.array([1,0,1,0], bool)
    graph = ~np.eye(4,dtype=bool); allowed = np.ones(4,bool)
    score = lambda v: v.own_value[0]
    first = coordinate_pairs(views,mask,graph,[(0,1),(2,3)],allowed,score)
    order = np.array([3,1,0,2]); inverse = np.argsort(order)
    second = coordinate_pairs([views[i] for i in order],mask[order],graph[np.ix_(order,order)],
        [(int(inverse[a]),int(inverse[b])) for a,b in [(0,1),(2,3)]],allowed[order],score)
    np.testing.assert_array_equal(second.selected,first.selected[order])
    assert second.costs == first.costs
    from dataclasses import replace
    views[0] = replace(views[0],step=2)
    with pytest.raises(ValueError,match='common decision cut'):
        coordinate_pairs(views,mask,graph,[(0,1)],allowed,score)
def test_loop_coordination_before_sensing_and_total_costs():
    from autorole.data.local_pair_coordination import PairCoordinationPlan
    from autorole.data.local_control_loop import LocalAction, run_local_control
    class Mesh:
        node_count = 2
        def nodes_within_hops(self,node,hops): return [1-node]
    values = np.array([[[1.],[2.]], [[10.],[20.]], [[30.],[40.]]])
    def policies():
        return [lambda v,s,r,node=node: LocalAction(v.step==0 or node==0,
            v.step==0 or node==0,v.step>0) for node in range(2)]
    plan = PairCoordinationPlan({1:[(0,1)]},lambda v:v.own_value[0],28)
    kwargs = dict(credit_capacity=100, pair_coordination=plan)
    adaptive = run_local_control(values,policies(),Mesh(),**kwargs)
    np.testing.assert_array_equal(adaptive.report, [[1,1],[0,1],[1,0]])
    changed = values.copy(); changed[1:] *= -100
    other = run_local_control(changed,policies(),Mesh(),**kwargs)
    np.testing.assert_array_equal(adaptive.report[1],other.report[1])
    assert adaptive.coordination[0][1].frames == other.coordination[0][1].frames
    plain = run_local_control(values,policies(),Mesh(),credit_capacity=100)
    from dataclasses import replace
    retain = run_local_control(values,policies(),Mesh(),credit_capacity=100,
                              pair_coordination=replace(plan,mode='retain'))
    np.testing.assert_array_equal(retain.report,plain.report)
    np.testing.assert_array_equal(retain.receipt_edges,plain.receipt_edges)
    assert adaptive.costs.tx_bytes == retain.costs.tx_bytes == plain.costs.tx_bytes+28
    assert adaptive.costs.rx_bytes == retain.costs.rx_bytes == plain.costs.rx_bytes+28
    assert retain.costs.receive_count == plain.costs.receive_count+2
    assert retain.costs.listening_node_slots == plain.costs.listening_node_slots+2
    assert retain.costs.coordination_frames == 2
    assert retain.snapshots[0][1].received_count == plain.snapshots[0][1].received_count
    def forbidden(_): pytest.fail('unfunded plan called scorer')
    with pytest.raises(ValueError,match='budget'):
        run_local_control(values,policies(),Mesh(),pair_coordination=replace(plan,score=forbidden,budget_bytes=27))
    repeated = replace(plan,pairs_by_step={1:[(0,1)],2:[(0,1)]},mode='retain',budget_bytes=56)
    twice = run_local_control(values,policies(),Mesh(),credit_capacity=100,pair_coordination=repeated)
    assert twice.costs.tx_bytes == plain.costs.tx_bytes+56
    assert twice.costs.coordination_frames == 4 and len(twice.coordination) == 2
    with pytest.raises(ValueError,match='budget'):
        run_local_control(values,policies(),Mesh(),pair_coordination=replace(repeated,budget_bytes=55,score=forbidden))
    with pytest.raises(ValueError,match='bootstrap'):
        run_local_control(values,policies(),Mesh(),pair_coordination=replace(plan,pairs_by_step={0:[(0,1)]}))
def test_reserved_credit_blocks_swap_that_starves_next_fixed_report():
    from autorole.data.local_pair_coordination import PairCoordinationPlan, minimum_schedule_credits
    from autorole.data.local_control_loop import LocalAction, run_local_control
    from dataclasses import replace
    class Mesh:
        node_count = 2
        def nodes_within_hops(self,node,hops): return [1-node]
    actions = np.array([[0,0],[1,0],[0,1]],bool)
    def policies():
        return [lambda v,s,r,n=n: LocalAction(bool(actions[v.step,n]),bool(actions[v.step,n]),v.step>0)
                for n in range(2)]
    # Equal local histories; choose recipient by deterministic callback call tape
    # only for this feasibility test, not a deployable scorer.
    calls = iter([0.,1.])
    plan = PairCoordinationPlan({1:[(0,1)]},lambda _:next(calls),28)
    values = np.ones((3,2,1)); budget=dict(credit_period=2,credit_refill=1,credit_capacity=2)
    with pytest.raises(ValueError,match='exceeds credit'):
        run_local_control(values,policies(),Mesh(),pair_coordination=plan,**budget)
    calls = iter([0.,1.])
    guarded = run_local_control(values,policies(),Mesh(),
        pair_coordination=replace(plan,reserved_actions=actions),**budget)
    np.testing.assert_array_equal(guarded.report,actions)
    np.testing.assert_array_equal(minimum_schedule_credits(actions,period=2,refill=1,capacity=2),
                                  [[1,0],[2,1],[0,2]])
    assert guarded.coordination[0][1].frames[1][2][-1] == 0  # cannot spend future reservation
    assert guarded.costs.coordination_frames == 2
def test_minimum_reserved_credit_matches_exhaustive_suffix_simulation():
    from itertools import product
    from autorole.data.local_pair_coordination import minimum_schedule_credits
    def works(tape, credit):
        for t, action in enumerate(tape):
            if t: credit=min(4,credit+1)
            if action:
                if credit<3: return False
                credit-=3
        return True
    for bits in product((False,True),repeat=4):
        actions=np.array(bits,bool)[:,None]
        expected=[]
        for t in range(4):
            feasible=[c for c in range(5) if works(bits[t:],c)]
            expected.append(min(feasible) if feasible else None)
        if None in expected:
            with pytest.raises(ValueError,match='capacity'):
                minimum_schedule_credits(actions,period=3,refill=1,capacity=4)
        else:
            np.testing.assert_array_equal(minimum_schedule_credits(actions,period=3,refill=1,capacity=4)[:,0],expected)
def test_persistent_reporting_preserves_system_counts_not_individual_budget():
    import numpy as np
    from autorole.data.persistent_reporting import transfer_reporting, reporting_budget_audit
    graph=~np.eye(2,dtype=bool)
    base=np.zeros((7,2),bool);base[0]=True
    for t in range(1,7):base[t,t%2]=True
    out=transfer_reporting(base,graph,0,1,1,7)
    np.testing.assert_array_equal(out.sum(1),base.sum(1))
    np.testing.assert_array_equal(base.sum(0),[4,4])
    np.testing.assert_array_equal(out.sum(0),[1,7])
    budget=dict(credit_period=1,credit_refill=0,credit_capacity=4)
    assert reporting_budget_audit(base,**budget)['per_node_feasible']
    changed=reporting_budget_audit(out,**budget)
    assert not changed['per_node_feasible'] and changed['pooled_feasible']
    np.testing.assert_array_equal(out[0],base[0])


def test_persistent_budget_matches_existing_per_node_credit_engine():
    import numpy as np
    from autorole.data.persistent_reporting import reporting_budget_audit
    from autorole.data.local_action_utility import report_schedule_feasible
    rng=np.random.default_rng(56)
    budget=dict(credit_period=13,credit_refill=3,credit_capacity=123)
    for probability in (.05,.2,.5,1.):
        for _ in range(5):
            a=rng.random((105,4))<probability
            audit=reporting_budget_audit(a,**budget)
            assert audit['per_node_feasible']==report_schedule_feasible(a,**budget)
            if audit['per_node_feasible']:assert audit['pooled_feasible']
def test_persistent_horizon_quality_keeps_original_history_and_budget_boundary():
    import numpy as np
    from autorole.data.persistent_reporting import persistent_losses
    from autorole.data.local_receipt_history import LocalReceiptHistory
    graph=~np.eye(2,dtype=bool);base=np.zeros((7,2),bool);base[0]=True
    for t in range(1,7):base[t,t%2]=True
    histories=[LocalReceiptHistory(1,1) for _ in range(2)]
    for h in histories:h.advance(0,[0.],[])
    values=np.zeros((6,2,1));values[:,1,0]=np.arange(1,7)
    def predict(rows):return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    pairs,valid,loss=persistent_losses(histories,1,values,base,graph,predict,
        credit_period=1,credit_refill=1,credit_capacity=1)
    assert all(valid) and pairs==[None,(0,1),(1,0)]
    assert loss[0].mean()==.25 and loss[1].mean()==0
    assert loss[2].mean()>loss[0].mean()
    for h in histories:np.testing.assert_array_equal(h.decision_view(1).own_value,[0.])


def test_persistent_static_choice_uses_training_blocks_only(monkeypatch):
    from pathlib import Path
    from copy import deepcopy
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_persistent_opportunity import main,summarize
    assert main([])==0
    p={f'one_direct_{seed}':dict(samples=[dict(step=c*26+1,cycle=c,means=[1.,.5] if c==1 else [.1,10.],
        feasible=[True,True]) for c in (1,21)]) for seed in (1,2)}
    out=summarize(deepcopy(p),[1]);assert all(x['static_choice']==1 for x in out.values())
    for x in p.values():x['samples'][1]['means']=[100.,0.]
    other=summarize(p,[1]);assert all(x['static_choice']==1 for x in other.values())
def test_sequential_guard_keeps_spent_credits_and_rejects_second_block():
    import numpy as np
    from autorole.data.persistent_reporting import guarded_transfer,transfer_reporting,reporting_budget_audit
    base=np.zeros((105,2),bool);base[0]=True;offsets=[0,4,8,13,17,21]
    for n in range(2):base[1:,n]=np.isin((np.arange(104)-2*n)%26,offsets)
    graph=~np.eye(2,dtype=bool);budget=dict(credit_period=13,credit_refill=3,credit_capacity=123)
    first,ok=guarded_transfer(base,graph,0,1,27,53,**budget);assert ok
    alone,ok=guarded_transfer(base,graph,0,1,53,79,**budget);assert ok
    unsafe=transfer_reporting(first,graph,0,1,53,79)
    assert reporting_budget_audit(unsafe,**budget)['first_node_failure']==61
    safe,ok=guarded_transfer(first,graph,0,1,53,79,**budget)
    assert not ok and reporting_budget_audit(safe,**budget)['per_node_feasible']
    np.testing.assert_array_equal(safe,first)
    np.testing.assert_array_equal(first[:27],base[:27])
def test_assignment_tail_can_reverse_short_window_gain():
    from autorole.data.persistent_reporting import persistent_losses
    histories = [LocalReceiptHistory(1, 1) for _ in range(2)]
    for h in histories:
        h.advance(0, [0.], [])
    actions = np.array([[1, 1], [1, 0], [1, 0]], bool)
    graph = ~np.eye(2, dtype=bool)
    values = np.array([[[1.], [2.]], [[1.], [0.]]])
    def predict(rows):
        return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    budget = dict(credit_period=1, credit_refill=1, credit_capacity=1)
    pairs, feasible, loss = persistent_losses(histories, 1, values, actions, graph,
        predict, assignment_steps=1, **budget)
    assert pairs == [None, (0, 1), (1, 0)] and all(feasible)
    # Moving the first report helps immediately (4 -> 1 squared-error sum),
    # but its stale own-history hurts after assignment ends (0 -> 4).
    np.testing.assert_array_equal(loss[0].sum((1, 2)), [4., 0.])
    np.testing.assert_array_equal(loss[1].sum((1, 2)), [1., 4.])
    assert loss[1][0].mean() < loss[0][0].mean()
    assert loss[1].mean() > loss[0].mean()
    _, _, legacy = persistent_losses(histories, 1, values, actions, graph, predict, **budget)
    _, _, explicit = persistent_losses(histories, 1, values, actions, graph,
        predict, assignment_steps=2, **budget)
    np.testing.assert_array_equal(legacy, explicit)
    np.testing.assert_array_equal(legacy[1].sum((1, 2)), [1., 1.])
    for invalid in (0, 3, True, 1.5):
        with pytest.raises(ValueError, match='assignment'):
            persistent_losses(histories, 1, values, actions, graph, predict,
                assignment_steps=invalid, **budget)
    for h in histories:
        np.testing.assert_array_equal(h.decision_view(1).own_value, [0.])


def test_persistent_training_inputs_precede_outcomes_and_include_spent_credit(monkeypatch):
    from pathlib import Path
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_persistent_training_labels import main
    from run_indoor_persistent_opportunity import collect
    assert main([]) == 0  # readiness only; never opens native values
    graph = np.zeros((13, 13), bool)
    for a, b in [(0,11),(1,9),(1,5),(1,2),(2,8),(2,7),(3,4),(4,12),
                 (4,6),(5,6),(5,7),(5,12),(6,9),(7,11),(9,10),(11,12)]:
        graph[a,b] = graph[b,a] = True
    values = np.arange(105*13*2, dtype=float).reshape(105,13,2)/1000
    actions = np.zeros((105,13), bool)
    actions[0] = True
    actions[np.arange(1,105), np.arange(1,105)%13] = True
    def predict(rows):
        return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    cfg = dict(cycles=[1], horizon=52, assignment_steps=26, capture_decision_state=True)
    before = collect(values, actions, graph, predict, cfg, 123)['samples'][0]
    changed = values.copy(); changed[27:] *= -3
    after = collect(changed, actions, graph, predict, cfg, 123)['samples'][0]
    for field in ('features', 'credits', 'planned_actions', 'pairs', 'feasible'):
        assert before[field] == after[field]
    assert before['means'] != after['means']
    credit = np.full(13,123)
    for t in range(27):
        if t: credit = np.minimum(123,credit+3)
        credit -= actions[t]*13
    expected = np.minimum(123,credit+3)
    np.testing.assert_array_equal(before['credits'], expected)
    np.testing.assert_array_equal(np.array(before['features'])[:,-1], expected/123)
    np.testing.assert_array_equal(before['planned_actions'], actions[27:53])
    assert np.array(before['features']).shape == (13,12)
    assert np.array(before['losses'][0]).shape == (52,13,2)


@pytest.mark.parametrize('feature_mode', ['global','global_padded','endpoint_conditioned'])
def test_persistent_reference_fits_no_calibration_targets(monkeypatch, feature_mode):
    from pathlib import Path
    from copy import deepcopy
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_persistent_reference import analyze, features
    rows = []
    for cycle in [1,3,21]:
        rows.append(dict(cycle=cycle,step=1+26*cycle,features=np.full((13,12),cycle/30).tolist(),
            planned_actions=np.zeros((26,13),bool).tolist(),pairs=[None,[0,1],[1,0]],
            feasible=[True]*3,means=[1.,.8+cycle/100,1.1]))
    parent = dict(config=dict(fit_cycles=[1,3]),result=dict(panels={
        f'context_direct_{s}':dict(samples=deepcopy(rows),static_choice=1) for s in (1,2)}))
    cfg = dict(alpha=.001,seeds=[7],updates=2,batch_size=4,feature_mode=feature_mode)
    first = analyze(parent,cfg)
    for p in parent['result']['panels'].values():p['samples'][-1]['means']=[9.,7.,3.]
    second = analyze(parent,cfg)
    for key in first:
        assert first[key]['model'] == second[key]['model']
        assert first[key]['fit_rows'] == 4
        assert first[key]['train_mse'] == second[key]['train_mse']
        a=first[key]['calibration']['context_direct_1']['decisions'][0]
        b=second[key]['calibration']['context_direct_1']['decisions'][0]
        assert a['predictions'] == b['predictions'] and a['choice'] == b['choice']
        assert a['loss'] != b['loss']
    changed=deepcopy(rows[0]);changed['means']=[999.,0.,1.]
    np.testing.assert_array_equal(features(rows[0],0,1),features(changed,0,1))


def test_candidate_state_conditioning_allows_ranking_reversal(monkeypatch):
    from pathlib import Path
    from copy import deepcopy
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_persistent_reference import features
    row=dict(features=np.zeros((13,12)).tolist(),planned_actions=np.zeros((26,13),bool).tolist())
    row['features'][0][0]=1.;row['features'][1][0]=2.
    other=deepcopy(row);other['features'][0][0]=3.
    # For any global linear coefficients, the candidate difference cancels
    # the entire shared state; adding endpoint-selected state breaks this limit.
    def diff(r,mode):return features(r,0,1,mode)-features(r,1,0,mode)
    np.testing.assert_array_equal(diff(row,'global_padded'),diff(other,'global_padded'))
    weights=np.zeros(544);weights[532]=1.;weights[520]=-1.
    assert diff(row,'endpoint_conditioned')@weights > 0
    assert diff(other,'endpoint_conditioned')@weights < 0
    for mode in ('global_padded','endpoint_conditioned'):
        assert features(row,0,1,mode).shape==(544,)
        np.testing.assert_array_equal(features(row,0,1,mode)[:520],features(row,0,1))
    with pytest.raises(ValueError,match='mode'):features(row,0,1,'unknown')


def test_conditional_trajectory_prior_cut_and_exact_noise_moments():
    from autorole.data.conditional_trajectory import sample_prior_trajectories
    # Independent balanced initial/process signs give exact Gaussian second
    # moments here; these four paths are a test quadrature, not native evidence.
    initial=np.array([[-1.],[-1.],[1.],[1.]])
    noise=np.array([[[-1.]],[[1.]],[[-1.]],[[1.]]])
    args=([1.],[[4.]],[[2.]],[[9.]],[[1.]],initial,noise)
    paths=sample_prior_trajectories(*args)
    assert paths.shape==(4,2,1)
    np.testing.assert_array_equal(paths[:,0,0],[-1.,-1.,3.,3.])
    np.testing.assert_allclose(paths.mean(0)[:,0],[1.,2.])
    np.testing.assert_allclose(paths.var(0)[:,0],[4.,25.])
    np.testing.assert_allclose(np.mean((paths[:,0,0]-1)*(paths[:,1,0]-2)),8.)
    np.testing.assert_array_equal(sample_prior_trajectories(*args),paths)
    np.testing.assert_array_equal(initial,[[-1.],[-1.],[1.],[1.]])
    one=sample_prior_trajectories([3.],[[0.]],[[2.]],[[0.]],[[1.]],
        np.zeros((2,1)),np.zeros((2,0,1)))
    np.testing.assert_array_equal(one,np.full((2,1,1),3.))
    for bad in ([[-1e-20]],[[1j]],[[float('nan')]]):
        with pytest.raises(ValueError):
            sample_prior_trajectories([0.],bad,[[1.]],[[0.]],[[1.]],initial,noise)
    with pytest.raises(ValueError):
        sample_prior_trajectories([0.],[[1.]],[[1.]],[[0.]],[[1.]],initial,noise[:2])


def test_predictive_distribution_not_just_mean_controls_sensing_value():
    from autorole.data.conditional_trajectory import sample_prior_trajectories
    from autorole.data.persistent_reporting import persistent_losses
    histories=[LocalReceiptHistory(1,1) for _ in range(2)]
    for h in histories:h.advance(0,[0.],[])
    normals=np.sqrt(2)*np.array([[1.,0.],[-1.,0.],[0.,1.],[0.,-1.]])
    paths=sample_prior_trajectories([0.,0.],[[0.,0.],[0.,4.]],np.eye(2),
        np.zeros((2,2)),np.eye(2),normals,np.zeros((4,0,2)))
    actions=np.array([[1,1],[1,0]],bool);graph=~np.eye(2,dtype=bool)
    def predict(rows):
        return np.array([r.own_current_value if r.own_current_known else r.own_prior_value for r in rows])
    def score(values):
        _,valid,loss=persistent_losses(histories,1,values,actions,graph,predict,
            credit_period=1,credit_refill=1,credit_capacity=1)
        assert all(valid)
        return np.array([x.mean() for x in loss])
    expected=np.mean([score(path[...,None]) for path in paths],0)
    np.testing.assert_allclose(expected,[2.,0.,2.],atol=1e-14)
    assert int(expected.argmin())==1  # spend on uncertain node, not deterministic donor
    mean_path=score(paths.mean(0)[...,None])
    np.testing.assert_array_equal(mean_path,[0.,0.,0.])
    assert int(mean_path.argmin())==0  # baseline wins the false certainty tie
    for h in histories:np.testing.assert_array_equal(h.decision_view(1).own_value,[0.])


def test_received_prior_sparse_bootstrap_clock_and_gaussian_oracle():
    from autorole.data.conditional_trajectory import ReceivedGaussianPrior
    initial=np.zeros(2);cov=np.array([[2.,1.],[1.,2.]])
    belief=ReceivedGaussianPrior(initial,cov,np.diag([2.,1.]),np.diag([.5,.25]),np.ones(2))
    initial[:]=99;cov[:]=99
    np.testing.assert_array_equal(belief.decision_view(0)[0],[0.,0.])
    with pytest.raises(ValueError,match='step'):belief.decision_view(1)
    with pytest.raises(ValueError):belief.advance_receipts(0,[0,0],[3.,4.])
    np.testing.assert_array_equal(belief.decision_view(0)[0],[0.,0.])
    # Only node0 was read: node1 is inferred by covariance, never copied from a full frame.
    belief.advance_receipts(0,[0],[3.])
    mean,p=belief.decision_view(1)
    np.testing.assert_allclose(mean,[4.,1.],atol=1e-14)
    np.testing.assert_allclose(p,[[19/6,2/3],[2/3,23/12]],atol=1e-14)
    with pytest.raises(ValueError,match='step'):belief.advance_receipts(0,[1],[100.])
    mean[:]=100;p[:]=100
    np.testing.assert_allclose(belief.decision_view(1)[0],[4.,1.],atol=1e-14)
    before=belief.decision_view(1)
    belief.advance_receipts(1,[],[])
    next_mean,next_cov=belief.decision_view(2)
    f=np.diag([2.,1.])
    np.testing.assert_allclose(next_mean,f@before[0],atol=1e-14)
    np.testing.assert_allclose(next_cov,f@before[1]@f.T+np.diag([.5,.25]),atol=1e-14)


def test_conditional_measurement_noise_is_not_persistent_latent_uncertainty():
    from autorole.data.conditional_trajectory import sample_prior_trajectories
    measurement=np.array([[-1.,-1.],[-1.,1.],[1.,-1.],[1.,1.]])[...,None]
    args=([0.],[[0.]],[[1.]],[[0.]],[[1.]],np.zeros((4,1)),np.zeros((4,1,1)))
    paths=sample_prior_trajectories(*args,observation_covariance=[[4.]],observation_normals=measurement)
    np.testing.assert_array_equal(paths,2*measurement)
    np.testing.assert_array_equal(paths.var(0),[[4.],[4.]])
    assert np.mean(paths[:,0,0]*paths[:,1,0])==0
    np.testing.assert_array_equal(sample_prior_trajectories(*args),np.zeros((4,2,1)))
    with pytest.raises(ValueError,match='together'):
        sample_prior_trajectories(*args,observation_covariance=[[4.]])
    with pytest.raises(ValueError,match='shape'):
        sample_prior_trajectories(*args,observation_covariance=[[4.]],observation_normals=measurement[:2])


def test_training_dynamics_matches_pooled_ar2_and_ignores_future_after_slice():
    from autorole.data.conditional_trajectory import fit_training_dynamics
    rng=np.random.default_rng(43)
    full=rng.normal(size=(60,3)).cumsum(0)
    fitted=fit_training_dynamics(full[:40])
    full[40:]=1e6
    assert fit_training_dynamics(full[:40])==fitted
    d=np.diff(full[:40],axis=0)
    design=np.stack([d[1:-1].ravel(),d[:-2].ravel()],axis=1)
    expected=np.linalg.lstsq(design,d[2:].ravel(),rcond=None)[0]
    np.testing.assert_allclose(fitted['coefficients'],expected,atol=1e-14)
    residual=d[2:]-expected[0]*d[1:-1]-expected[1]*d[:-2]
    q=residual.T@residual/len(residual)
    np.testing.assert_allclose(np.array(fitted['process_covariance'])[:3,:3],q,atol=1e-14)
    assert fitted['train_rows']==40
    assert np.array(fitted['covariance']).shape==(9,9)
    assert np.linalg.eigvalsh(fitted['covariance']).min()>-1e-12
    with pytest.raises(ValueError):fit_training_dynamics(full[:3])


def test_predictive_runner_forecasts_are_seeded_and_do_not_advance_beliefs(monkeypatch):
    from pathlib import Path
    from autorole.data.conditional_trajectory import ReceivedGaussianPrior, fit_training_dynamics
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_predictive_assignment import forecast, main
    assert main([])==0
    x=np.random.default_rng(12).normal(size=(40,2))
    fits=[fit_training_dynamics(x),fit_training_dynamics(x*2)]
    beliefs=[ReceivedGaussianPrior(**{k:f[k] for k in ('mean','covariance','transition',
        'process_covariance','measurement_variance')}) for f in fits]
    before=[b.decision_view(0) for b in beliefs]
    paths=forecast(beliefs,fits,0,4,4,12)
    assert paths.shape==(5,4,2,2) and np.isfinite(paths).all()
    np.testing.assert_array_equal(paths,forecast(beliefs,fits,0,4,4,12))
    other=forecast(beliefs,fits,0,4,4,13)
    np.testing.assert_array_equal(paths[0],other[0])
    assert not np.array_equal(paths[1:],other[1:])
    for i,b in enumerate(beliefs):
        for a,z in zip(before[i],b.decision_view(0)):np.testing.assert_array_equal(a,z)
        state=before[i][0].copy()
        for t in range(4):
            np.testing.assert_allclose(paths[0,t,:,i],np.array(fits[i]['observation'])@state,atol=1e-14)
            state=np.array(fits[i]['transition'])@state


def test_value_blind_rotation_does_not_read_calibration_losses(monkeypatch):
    from pathlib import Path
    from copy import deepcopy
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'scripts/data'))
    from run_indoor_persistent_replay import request_pairs,main
    assert main([])==0
    parent=dict(static_choice=1,samples=[dict(step=27,pairs=[None,[0,1],[1,0]],feasible=[True]*3,means=[1.,2.,0.])],
                calibration=[dict(step=27)])
    before=request_pairs(parent,'alternating_pair',4)
    changed=deepcopy(parent);changed['samples'][0]['means']=[99.,-99.,99.]
    assert before==request_pairs(changed,'alternating_pair',4)==[[0,1],[1,0],[0,1],[1,0]]
    assert request_pairs(parent,'illegal_requests',1)==[[1,0]]
    assert request_pairs(changed,'illegal_requests',1)==[[0,1]]
