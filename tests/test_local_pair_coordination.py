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
