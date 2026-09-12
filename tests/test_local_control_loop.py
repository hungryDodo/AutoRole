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
