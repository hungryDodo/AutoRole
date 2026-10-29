import numpy as np
import importlib.util
from pathlib import Path
import struct
import sys

from autorole.data.metr_peer import PACKET_DTYPE, arrival_cache, build_context, build_packets, feature_batch, nearest_peers, packet_audit


def test_nearest_peer_ties_choose_column_order():
    peers = nearest_peers(np.array([[0., 0.], [0., 1.], [0., -1.]]))
    np.testing.assert_array_equal(peers, [1, 0, 0])


def test_wire_packet_is_exact_12_bytes_and_invalid_is_mandatory():
    q = np.array([[0, 9], [5, 8]], dtype=np.int8); valid = np.array([[False, True], [True, True]])
    packets = build_packets(q, valid, np.array([1, 0]), 100, 1)
    assert packets.dtype == PACKET_DTYPE and PACKET_DTYPE.itemsize == 12
    assert tuple(packets[0]) == (1, 0, 100, 100, 9, 1)
    assert packets[0].tobytes() == struct.pack('<HHIHBB', 1, 0, 100, 100, 9, 1)
    assert tuple(packets[1]) == (0, 1, 100, 100, 0, 0)
    assert packet_audit(packets, partition_stop=102)["rx_bytes"] == 24


def test_arrival_delay_end_drop_and_partition_reset():
    q = np.array([[7, 9], [8, 10]], dtype=np.int8); valid = np.ones_like(q, dtype=bool)
    packets = build_packets(q, valid, np.array([1, 0]), 20, 1)
    cache = arrival_cache(packets, 2, 2, 20)
    np.testing.assert_array_equal(cache["valid"][0], [0, 0])
    np.testing.assert_array_equal(cache["q"][1], [9, 7])
    assert packet_audit(packets, partition_stop=22)["delivered_packets"] == 2
    assert packet_audit(packets, partition_stop=22)["tx_bytes"] == 48


def test_context_ema_clock_and_peer_causality():
    q = np.zeros((14, 2), dtype=np.int8); q[:, 0] = np.arange(14); q[:, 1] = 1
    valid = np.ones_like(q, dtype=bool); valid[0, 0] = False
    context = build_context(q, valid, fallback=59, global_start=286)
    # Invalid first value holds fallback; q=1 then gives round-half-up (7*59+1)/8 = 52.
    assert tuple(context["ema"][0, 0]) == (59, 59) and context["ema"][1, 0, 0] == 52
    peer = feature_batch(q, valid, np.array([12]), np.array([1, 0]), 12, "peer", 286, context=context)
    local = feature_batch(q, valid, np.array([12]), np.array([1, 0]), 12, "local", 286, context=context)
    assert peer.shape == (1, 2, 84) and peer[0, 0, 24 + 1] == 127 and peer[0, 0, 24 + 49] == 127
    # At raw tick 298 no period-12 send has arrived since the partition-local start send at 288.
    assert tuple(peer[0, 0, -3:]) == (1, 127, 10)
    assert tuple(local[0, 0, -3:]) == (0, 0, 0)


def test_peer_cache_excludes_current_poison_and_can_outlive_history():
    q = np.zeros((30, 2), dtype=np.int8); q[:, 0] = 50 + np.arange(30); q[:, 1] = np.arange(30)
    valid = np.ones_like(q, dtype=bool); peers = np.array([1, 0])
    before = feature_batch(q, valid, np.array([12]), peers, 1, "peer", 0)
    poisoned = q.copy(); poisoned[12, 1] = 127
    after = feature_batch(poisoned, valid, np.array([12]), peers, 1, "peer", 0)
    # The packet available at anchor 12 was sent at 11; peer q at 12 is future information.
    assert before[0, 0, -3] == after[0, 0, -3] == 11
    sparse = feature_batch(q, valid, np.array([23]), peers, 12, "peer", 1)
    self_sparse = feature_batch(q, valid, np.array([23]), peers, 12, "self", 1)
    # At raw tick24 the send at24 has not arrived. The cache retains raw12,
    # which is one tick older than this prediction's 12-tick own history.
    assert tuple(sparse[0, 0, -3:]) == (11, 127, 12)
    assert tuple(self_sparse[0, 0, -3:]) == (61, 127, 12)


def test_driver_costs_charge_warmup_terminal_sends_and_routing_storage():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('metr_peer_driver', root / 'scripts/data/evaluate_metr_paid_peer.py')
    driver = importlib.util.module_from_spec(spec); spec.loader.exec_module(driver)
    data = {'peers': np.roll(np.arange(207), 1), 'dev_valid': np.ones((4032, 207), dtype=bool)}
    fast = driver.costs(data, 'peer', 1)
    slow = driver.costs(data, 'self', 12)
    local = driver.costs(data, 'local', 12)
    assert (fast['sent_packets'], fast['delivered_packets']) == (834624, 834417)
    assert (slow['sent_packets'], slow['delivered_packets']) == (69552, 69552)
    assert fast['TX_bytes'] - fast['RX_bytes'] == 207 * 12
    assert fast['DEV_prediction_MAC'] == 831726 * 84
    assert fast['logical_route_bytes_per_node'] == [6] * 207
    assert fast['sender_inflight_bytes_per_node'] == [12] * 207
    assert local['TX_bytes'] == local['RX_bytes'] == 0
    assert local['receiver_cache_bytes_each_node'] == 0


def test_independent_closed_form_cache_matches_parsed_wire_features(monkeypatch):
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / 'scripts/data'))
    spec = importlib.util.spec_from_file_location('metr_peer_replay', root / 'scripts/data/replay_metr_paid_peer.py')
    replay = importlib.util.module_from_spec(spec); spec.loader.exec_module(replay)
    monkeypatch.setattr(replay, 'NODES', 2)
    q = np.arange(60, dtype=np.int8).reshape(30, 2)
    valid = np.ones_like(q, dtype=bool); valid[7, 1] = False; q[7, 1] = 0
    peers = np.array([1, 0]); rows = np.array([11, 12, 23, 29]); states = replay.ema(q, valid)
    for period in [1, 12]:
        packets = build_packets(q, valid, peers, 1, period)
        assert replay.wire_audit(q, valid, peers, 1, period, 31) == packet_audit(packets, partition_stop=31)
        for mode in ['local', 'age', 'self', 'peer']:
            independent = replay.features(q, valid, rows, peers, period, mode, 1, states)
            primary = feature_batch(q, valid, rows, peers, period, mode, 1)
            np.testing.assert_array_equal(independent, primary)
