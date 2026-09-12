from __future__ import annotations

import numpy as np
import pytest

from autorole.data.local_control_loop import LocalAction, run_local_control
from autorole.sim.causal_mesh import CausalMeshSimulator
from autorole.sim.received_reports import report_receive_mask
from autorole.data.local_observer_sequence import observer_snapshots
from autorole.graph.topology import radius_topology


def _line() -> CausalMeshSimulator:
    return CausalMeshSimulator(node_count=3, topology="line", seed=1)


def test_ideal_tdma_line_receipts_budgets_and_costs() -> None:
    values = np.arange(3 * 3, dtype=float).reshape(3, 3, 1)
    plans = [
        (LocalAction(True, True, True), LocalAction(True, False, True), LocalAction(True, True, True)),
        (LocalAction(False, False, True),) * 3,
        (LocalAction(True, True, False), LocalAction(True, True, True), LocalAction(False, False, True)),
    ]
    calls = [0]
    def policy(_view, sense_ok, report_ok):
        node = calls[0] % 3
        step = calls[0] // 3
        calls[0] += 1
        assert sense_ok
        return plans[step][node]

    result = run_local_control(values, [policy] * 3, _line(), credit_period=2,
                               credit_refill=2, credit_capacity=2)
    assert result.receipt_edges.shape == (3, 3, 3)
    assert result.receipt_edges[0].tolist() == [[False, False, False], [True, False, True], [False, False, False]]
    assert not result.receipt_edges[1].any()
    assert result.receipt_edges[2].tolist() == [[False, False, False], [True, False, False], [False, True, False]]
    assert result.snapshots[1][0].received_count == 2
    assert result.costs.sense_count == 5
    assert result.costs.report_count == 4
    assert result.costs.receive_count == 4
    assert result.costs.tx_bytes == 52 and result.costs.rx_bytes == 52
    assert result.costs.listening_node_slots == 21
    assert result.costs.action_switches == 10
    assert result.costs.policy_evaluations == 9
    assert result.costs.coordination_frames == 0


def test_actions_are_past_only_and_unsensed_nan_is_inert() -> None:
    values = np.array([[[1.0], [np.nan], [3.0]], [[4.0], [5.0], [6.0]]])
    seen = []
    def policy(view, *_):
        seen.append((view.step, view.own_known, view.peer_count))
        return LocalAction(view.step == 1, False, False)
    result = run_local_control(values, [policy] * 3, _line())
    assert seen[:3] == [(0, False, 0)] * 3
    assert result.costs.sense_count == 3
    assert not result.snapshots[0][0].own_current_known


def test_overbudget_and_malformed_requests_fail() -> None:
    values = np.ones((2, 3, 1))
    with pytest.raises(ValueError, match="credit"):
        run_local_control(values, [lambda *_: LocalAction(True, False, False)] * 3,
                          _line(), credit_period=2, credit_capacity=2, credit_refill=0)
    with pytest.raises(ValueError):
        LocalAction(1, False, False)
    with pytest.raises(ValueError):
        run_local_control(values, [] * 3, _line())
    with pytest.raises(ValueError):
        run_local_control(values, [lambda *_: LocalAction(False, True, False)] * 3, _line())
    with pytest.raises(ValueError):
        run_local_control(values, [lambda *_: object()] * 3, _line())


def test_graph_bounds_local_feedback_and_future_changes_leave_past_actions() -> None:
    base = np.array([[[0.0], [2.0], [4.0]], [[1.0], [1.0], [1.0]]])
    altered = base.copy()
    altered[1] = 999.0
    def policy(view, *_):
        return (LocalAction(True, False, True) if not view.own_known
                else LocalAction(bool(view.own_value[0] >= 2.0), False, False))
    first = run_local_control(base, [policy] * 3, _line(), credit_period=1,
                              credit_refill=1, credit_capacity=1)
    second = run_local_control(altered, [policy] * 3, _line(), credit_period=1,
                               credit_refill=1, credit_capacity=1)
    np.testing.assert_array_equal(first.sense, second.sense)
    np.testing.assert_array_equal(first.report, second.report)
    assert first.sense[0].tolist() == [True, True, True]
    assert first.sense[1].tolist() == [False, True, True]
    assert not np.diagonal(first.receipt_edges[0]).any()
    assert not first.receipt_edges[0].any()


@pytest.mark.parametrize('topology', ['line', 'ring', 'disconnected'])
def test_fixed_schedule_matches_existing_receipts_and_decoder_snapshots(topology):
    values = np.arange(7 * 4 * 2, dtype=float).reshape(7, 4, 2)
    schedule = np.array([[t % 4, (t + 1) % 4] for t in range(7)])
    if topology == 'disconnected':
        graph = radius_topology(np.array([[0., 0.], [1., 0.], [10., 0.], [11., 0.]]), 1.1, 3)
        mesh = CausalMeshSimulator(node_count=4, topology=None, exact_topology=graph,
                                   allow_disconnected=True)
    else:
        mesh = CausalMeshSimulator(node_count=4, topology=topology)
    # Node-indexed static comparator, not a shared learned policy.
    policies = [lambda view, s, r, n=n: LocalAction(
        n in schedule[view.step], n in schedule[view.step], True) for n in range(4)]
    result = run_local_control(values, policies, mesh, credit_period=1,
                               credit_refill=1, credit_capacity=1)
    for observer in range(4):
        visibility = report_receive_mask(mesh, schedule, observer=observer, horizon=1)
        delivery = np.zeros((7, 4), bool)
        for t in range(7):
            delivery[t, schedule[t]] = visibility[t]
        expected = delivery.copy()
        expected[:, observer] = False
        np.testing.assert_array_equal(result.receipt_edges[:, observer], expected)
        frames = observer_snapshots(values, result.sense, delivery,
                                     observer=observer, max_sources=3)
        for got, want in zip(result.snapshots[observer], frames):
            for field in ('own_prior_value', 'own_current_value', 'received_tokens'):
                np.testing.assert_array_equal(getattr(got, field), getattr(want, field))
            assert (got.own_prior_age, got.received_count) == (want.own_prior_age, want.received_count)
    assert mesh.routes == ()  # Information/cost abstraction, not backend packet execution.


def test_credit_refill_and_reset_charge_bootstrap_and_silent_policy_compute():
    def policy(view, sense_ok, report_ok):
        return LocalAction(sense_ok, report_ok, False)
    values = np.ones((11, 3, 1))
    first = run_local_control(values, [policy] * 3, _line())
    again = run_local_control(values, [policy] * 3, _line())
    np.testing.assert_array_equal(np.flatnonzero(first.sense[:, 0]), [0, 5, 10])
    np.testing.assert_array_equal(first.sense, again.sense)
    assert first.costs.sense_count == first.costs.report_count == 9
    assert first.costs.policy_evaluations == 33
    assert first.costs.receive_count == first.costs.listening_node_slots == 0


@pytest.mark.parametrize('kwargs', [
    {'credit_period': True}, {'credit_refill': -1}, {'credit_refill': 14},
    {'credit_capacity': 12}, {'credit_capacity': 2**63 - 1}, {'payload_bytes': True},
])
def test_invalid_credit_and_packet_sizes_are_rejected(kwargs):
    with pytest.raises(ValueError):
        run_local_control(np.ones((1, 3, 1)), [lambda *_: LocalAction(False, False, False)] * 3,
                          _line(), **kwargs)


def test_quota_boundary_deficit_and_exact_counts():
    from autorole.data.local_control_loop import QuotaSensingPolicy
    # Late six, then early six: twelve consecutive reports cross a block boundary.
    def score(view):
        return 1. if (view.step - 1) // 26 % 2 else -1.
    values = np.ones((105, 3, 1))
    def policies():
        return [QuotaSensingPolicy(score, threshold=0.) for _ in range(3)]
    with pytest.raises(ValueError, match='credit'):
        run_local_control(values, policies(), _line(), credit_capacity=122)
    result = run_local_control(values, policies(), _line(), credit_capacity=123)
    np.testing.assert_array_equal(result.sense[1:].reshape(4, 26, 3).sum(1), 6)
    assert result.sense[0].all() and not result.listen[0].any()
    assert result.listen[1:].all()
    assert result.costs.sense_count == result.costs.report_count == 75
    np.testing.assert_array_equal(np.flatnonzero(result.sense[:53, 0]),
                                  np.r_[0, np.arange(21, 33)])


def test_retained_pair_schedule_is_feasible_without_13step_quota():
    from autorole.data.indoor_spatial_pair_observation import _trimmed_pair_schedule
    mesh = CausalMeshSimulator(node_count=13, topology='ring')
    for seed in (2026090801, 2026090802):
        trace, _ = _trimmed_pair_schedule(859, 'pair_balanced_13',
                                         roster=np.random.default_rng(seed).permutation(13))
        actions = trace.actions
        policies = [lambda view, s, r, n=n: LocalAction(
            bool(actions[view.step, n]), bool(actions[view.step, n]), view.step > 0)
                    for n in range(13)]
        for capacity in (13, 47):
            with pytest.raises(ValueError, match='credit'):
                run_local_control(np.zeros((859, 13, 1)), policies, mesh,
                                  credit_capacity=capacity)
        result = run_local_control(np.zeros((859, 13, 1)), policies, mesh, credit_capacity=48)
        np.testing.assert_array_equal(result.sense, actions)
        np.testing.assert_array_equal(result.sense.sum(0), 199)
        np.testing.assert_array_equal(actions[1:].reshape(33, 26, 13).sum(1), 6)
        assert set(np.unique(actions[1:].reshape(66, 13, 13).sum(1))) == {1, 2, 3, 4, 5}


def test_quota_rejects_invalid_scores_clock_and_parameters():
    from autorole.data.local_control_loop import QuotaSensingPolicy
    from autorole.data.local_receipt_history import LocalReceiptHistory
    history = LocalReceiptHistory(1, 0)
    for kwargs in ({'quota': 0}, {'quota': 27}, {'block_steps': True}, {'threshold': np.nan}):
        with pytest.raises(ValueError):
            QuotaSensingPolicy(lambda v: 0., **kwargs)
    for invalid in (np.nan, np.inf, 1j, [1.], 'bad', None):
        policy = QuotaSensingPolicy(lambda v: invalid)
        policy(history.decision_view(0), True, True)
        with pytest.raises(ValueError, match='score'):
            policy(history.decision_view(1), True, True)
    policy = QuotaSensingPolicy(lambda v: 0.)
    with pytest.raises(ValueError, match='consecutive'):
        policy(history.decision_view(1), True, True)


def test_reserved_windows_match_earliest_static_and_bound_adversarial_gaps():
    from autorole.data.local_control_loop import ReservedSensingPolicy
    from autorole.data.local_receipt_history import LocalReceiptHistory
    offsets=np.array([0,4,8,13,17,21])
    for phase in range(26):
        slots=sorted((offsets+phase)%26)
        for mode in ('early','late','alternating'):
            score=lambda view: 1. if mode=='early' or (mode=='alternating' and ((view.step-1)//26)%2) else -1.
            policy=ReservedSensingPolicy(score,slots=slots,threshold=0.,width=3)
            h=LocalReceiptHistory(1,0);actions=[]
            for step in range(1+26*4):
                action=policy(h.decision_view(step),True,True)
                actions.append(action.sense)
                h.advance(step,[0.] if action.sense else None)
            a=np.array(actions)
            np.testing.assert_array_equal(a[1:].reshape(4,26).sum(1),6)
            assert np.diff(np.flatnonzero(a)).max()<=7
            if mode=='early':
                np.testing.assert_array_equal(np.flatnonzero(a[1:27]),slots)


def test_reserved_windows_validate_overlap_and_preserve_credit_refusal_state():
    from autorole.data.local_control_loop import ReservedSensingPolicy
    from autorole.data.local_receipt_history import LocalReceiptHistory
    slots=[0,4,8,13,17,21];h=LocalReceiptHistory(1,0)
    with pytest.raises(ValueError):ReservedSensingPolicy(lambda _:0,slots=[0,1,8,13,17,21],width=3)
    with pytest.raises(ValueError):ReservedSensingPolicy(lambda _:0,slots=slots,width=0)
    p=ReservedSensingPolicy(lambda _:1,slots=slots)
    p(h.decision_view(0),True,True)
    with pytest.raises(ValueError):p(h.decision_view(1),False,True)
    assert p(h.decision_view(1),True,True).sense


def test_reserved_gap_bound_for_every_adjacent_window_choice():
    from autorole.data.local_control_loop import ReservedSensingPolicy
    for phase in range(26):
        slots=sorted((np.array([0,4,8,13,17,21])+phase)%26)
        p=ReservedSensingPolicy(lambda _:0,slots=slots)
        windows=list(p.windows)+[(p.windows[0][0]+26,p.windows[0][1]+26)]
        for first,second in zip(windows,windows[1:]):
            # Latest possible next choice minus earliest current choice.
            assert second[1]-1-first[0]<=7


def test_reserved_live_loop_credit_and_future_blindness():
    from autorole.data.local_control_loop import ReservedSensingPolicy
    values=np.random.default_rng(12).normal(size=(105,3,1))
    def execute(source):
        policies=[ReservedSensingPolicy(lambda v:float(v.own_value[0]),
                  slots=sorted((np.array([0,4,8,13,17,21])+2*n)%26)) for n in range(3)]
        return run_local_control(source,policies,_line(),credit_capacity=123)
    original=execute(values);altered=values.copy();altered[54:]+=100
    changed=execute(altered)
    # All decisions at t54 precede sensing at t54.
    np.testing.assert_array_equal(original.sense[:55],changed.sense[:55])
    np.testing.assert_array_equal(original.sense[1:].reshape(4,26,3).sum(1),6)
    assert original.costs.sense_count==75 and original.costs.report_count==75
    assert original.costs.coordination_frames==0  # Phase provisioning is excluded, not measured.
    for n in range(3):assert np.diff(np.flatnonzero(original.sense[:,n])).max()<=7
