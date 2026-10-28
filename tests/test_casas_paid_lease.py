"""Calendar, paid information, and branch-state guards for the new instrument."""
import numpy as np
import pytest

from autorole.data.casas_context import receiver_features
from autorole.data.casas_paid_lease import LeaseNetwork
from autorole.data.casas_lease_receiver import decode_control


def rows(on=0, off=0):
    return np.full(31, on, np.uint16), np.full(31, off, np.uint16)


def test_boundary_control_replaces_queries_and_does_not_imply_absence():
    network = LeaseNetwork((2, 8), tick_offset=43)
    before = receiver_features(network.snapshot()).copy()
    result = network.step(*rows(1), mode=1)
    assert result['jobs'] == [] and decode_control(result['control']) == (43, 1)
    assert result['costs']['TX_bytes'] == 6 and result['costs']['RX_bytes'] == 186
    assert result['costs']['data_queries'] == 0 and result['costs']['all_node_history_updates'] == 31
    assert not result['observation']['current_known'].any()
    np.testing.assert_array_equal(before, receiver_features(network.snapshot()))
    result = network.step(*rows())
    assert [j[0] for j in result['jobs']] == [2, 8]
    assert all(j[9] for j in result['jobs'])  # the skipped tick's positives remain pending
    assert result['costs']['TX_bytes'] == 12 and result['costs']['control_TX_bytes'] == 0


def test_unforced_controls_and_no_free_mode_changes():
    network = LeaseNetwork((2, 8), paid=False, mode=1)
    result = network.step(*rows(65535))
    assert [j[0] for j in result['jobs']] == [2, 8]
    assert result['costs']['TX_bytes'] == 18 and result['costs']['B12_overflows'] == 1
    assert not result['control']
    with pytest.raises(ValueError, match='paid boundary'):
        network.step(*rows(), mode=0)
    assert network.next_tick == 1


def test_boundary_input_validation_is_atomic_and_clone_isolated():
    network = LeaseNetwork((2, 8))
    with pytest.raises(ValueError):
        network.step(np.full(31, -1), rows()[1], mode=1)
    assert network.next_tick == 0 and network.mode == 0 and network.steps == 0
    with pytest.raises(ValueError):
        network.step(*rows())
    assert network.next_tick == 0
    network.step(*rows(1), mode=0)
    fork = network.clone()
    fork.step(*rows())
    assert network.next_tick == 1 and fork.next_tick == 2
    assert network.sender.snapshot() != fork.sender.snapshot()


def test_public_calendar_controls_and_future_source_cannot_change_past_context():
    first, second = LeaseNetwork((2, 8)), LeaseNetwork((2, 8))
    contexts = []
    for tick in range(61):
        x1, x2 = rows(0), rows(0 if tick < 45 else 1)
        if tick < 45:
            np.testing.assert_array_equal(receiver_features(first.snapshot()), receiver_features(second.snapshot()))
        mode = (tick // 30) % 2 if first.boundary else None
        a, b = first.step(*x1, mode=mode), second.step(*x2, mode=mode)
        assert bool(a['control']) == (tick % 30 == 0)
        assert bool(b['control']) == (tick % 30 == 0)
        assert a['costs']['data_queries'] == (0 if tick % 30 == 0 else 2)
        contexts.append(a['costs']['control_TX_bytes'])
    assert sum(contexts) == 18
